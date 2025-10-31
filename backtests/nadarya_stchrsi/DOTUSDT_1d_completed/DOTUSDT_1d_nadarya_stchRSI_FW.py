#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward Tester (Paper Trading) — Nadaraya–Watson + StochRSI
- Exchange: ccxt (public OHLCV)
- Reads signals on CLOSED bar; executes at NEXT bar OPEN (exact parity with backtest)
- Commission PER SIDE = 0.002 (0.2%) and applied like in your backtest cost-multiplier
- Risk sizing: pnl = equity * RISK_FRACTION * return
- Heartbeat every 10s; full metrics every 5 minutes
- Closed trades are appended to CSV: "NW_StochRSI_<SYMBOL>_<TIMEFRAME>_trades.csv"

This script mirrors the same logic you used in the backtest:
  FLAT:
    * LONG if (NW buy) OR (StochRSI <= oversold)
    * SHORT if (NW sell) OR (StochRSI >= overbought)
  IN POSITION:
    * If LONG: exit when (NW sell) OR (StochRSI >= overbought) has hit >= 2 times since entry
    * If SHORT: exit when (NW buy)  OR (StochRSI <= oversold)  has hit >= 2 times since entry
All entries/exists execute on the *next bar's open* with the same cost application as your backtest.
"""

from __future__ import annotations
import os, sys, time, math, csv, signal
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import ccxt
from dataclasses import dataclass, field


# ===================== USER CONFIG =====================
EXCHANGE_ID      = "binance"         # any ccxt id that supports fetch_ohlcv
SYMBOL           = "DOT/USDT"        # same asset you backtested
TIMEFRAME        = "1d"              # e.g., "15m", "1h", "4h", "1d"
LOOKBACK_BARS    = 600               # initial bars to compute indicators
POLL_INTERVAL_S  = 10                # heartbeat cadence
METRICS_EVERY_S  = 5 * 60            # print full stats every 5 minutes
CSV_DIR          = "./trades_logs"   # where to write the trade CSV

# Strategy params — match your posted best-config defaults
INIT_CAPITAL     = 10_000.0
RISK_FRACTION    = 0.5               # identical risk knob
RSI_WINDOW       = 7
RSI_OVERSOLD     = 10.0
RSI_OVERBOUGHT   = 60.0
NW_WINDOW        = 20
NW_BANDWIDTH     = 3.0
COMMISSION       = 0.002             # per-side (0.002 = 0.2%)
SLIPPAGE         = 0.0               # per-side

# Optionally restrict when NEW entries are allowed (inclusive UTC ranges)
INCLUDE_PERIODS: List[Tuple[str, str]] = []  # e.g. [("2023-10-01", "2024-03-31")]

# ===================== UTILS / INDICATORS =====================
def ensure_cols_live(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw ccxt OHLCV into your normalized schema."""
    df = df.copy()
    df.columns = ["datetime","open","high","low","close","volume"]
    df["datetime"] = pd.to_datetime(df["datetime"], unit="ms", utc=True)
    return df

def parse_periods(periods: List[Tuple[str, str]]) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    out = []
    for s, e in periods:
        s_ts = pd.Timestamp(s, tz="UTC")
        e_ts = pd.Timestamp(e, tz="UTC")
        if e_ts < s_ts:
            s_ts, e_ts = e_ts, s_ts
        out.append((s_ts, e_ts))
    return out

def build_entry_mask(dates: pd.Series, periods: List[Tuple[pd.Timestamp, pd.Timestamp]]) -> pd.Series:
    if not periods:
        return pd.Series(True, index=dates.index)
    mask = pd.Series(False, index=dates.index)
    for (s, e) in periods:
        mask |= (dates >= s) & (dates <= e)
    return mask

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/period, adjust=False).mean()
    roll_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)

def stoch_rsi(close: pd.Series, rsi_period: int = 14, stoch_period: int = 14) -> pd.Series:
    r = rsi(close, rsi_period)
    lo = r.rolling(stoch_period).min()
    hi = r.rolling(stoch_period).max()
    srsi = 100 * (r - lo) / (hi - lo)
    return srsi.clip(0, 100).fillna(50.0)

def nadaraya_watson(y: pd.Series, window: int = 50, bandwidth: float = 8.0) -> pd.Series:
    vals = y.values.astype(float)
    n = len(vals)
    out = np.full(n, np.nan)
    for i in range(n):
        start = max(0, i - window + 1)
        x = np.arange(start, i + 1, dtype=float)
        w = np.exp(-0.5 * ((x - x[-1]) / max(1e-9, bandwidth)) ** 2)
        ws = w.sum()
        out[i] = (w @ vals[start:i+1]) / ws if ws else np.nan
    return pd.Series(out, index=y.index)

def nw_signals(close: pd.Series, nw_line: pd.Series) -> pd.DataFrame:
    above = (close > nw_line).astype(bool)
    prev_above = above.shift(1, fill_value=False)
    cross_up = above & (~prev_above)
    cross_dn = (~above) & prev_above
    slope = nw_line.diff()
    buy = cross_up & (slope >= 0)
    sell = cross_dn & (slope <= 0)
    return pd.DataFrame({
        "nadarya_buy_signal": buy.astype(bool),
        "nadarya_sell_signal": sell.astype(bool),
    })

def cost_multiplier(commission: float, slippage: float) -> float:
    """Same as backtest: per-side costs compress returns."""
    per_side = (commission + slippage)
    return 1.0 - per_side

# ===================== METRICS (parity with backtester + TtR) =====================
def compute_metrics(eq: pd.Series, trades: List[dict], init_capital: float) -> dict:
    total_return = (eq.iloc[-1] / init_capital) - 1.0 if len(eq) else np.nan

    if len(eq) >= 2:
        secs = (eq.index[-1] - eq.index[0]).total_seconds()
        years = secs / (365.25*24*3600)
        cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0 if years > 0 else np.nan
    else:
        cagr = np.nan

    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan

    # Time to Recover MaxDD (duration from max drawdown trough to full recovery; NaN if never recovered)
    ttr = np.nan
    if len(eq) >= 2 and np.isfinite(max_dd) and max_dd < 0:
        trough_idx = dd.idxmin()
        # Find first time equity regains or exceeds prior peak after trough
        prior_peak_time = roll_max[roll_max.index <= trough_idx].idxmax()
        prior_peak_val = eq.loc[prior_peak_time]
        after = eq[eq.index > trough_idx]
        recovered = after[after >= prior_peak_val]
        if len(recovered):
            ttr = (recovered.index[0] - trough_idx)
        else:
            # not yet recovered; show elapsed since trough as a "running" recovery time
            ttr = (eq.index[-1] - trough_idx)

    if len(eq) >= 2:
        rets = eq.pct_change().dropna()
        median_step = np.median(np.diff(rets.index.view('i8'))) / 1e9
        periods_per_year = (365.25*24*3600) / median_step if median_step > 0 else np.nan
        downside = rets.copy(); downside[downside > 0] = 0
        downside_std = downside.std(ddof=1)
        mean_ret = rets.mean()
        sortino = ((mean_ret * periods_per_year) /
                   (downside_std * math.sqrt(periods_per_year))) if (pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year)) else np.nan
    else:
        sortino = np.nan

    closed = [t for t in trades if 'ret' in t]
    n_trades = len(closed)
    if n_trades:
        winrets = [t['ret'] for t in closed if t['ret'] > 0]
        losrets = [-t['ret'] for t in closed if t['ret'] < 0]
        winrate = len(winrets) / n_trades
        gross_profit = sum(max(0, t.get('pnl', 0.0)) for t in closed)
        gross_loss   = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        # Keep expectancy calculation consistent with your backtest
        expectancy_R = (np.mean([t['ret']/np.mean(losrets) for t in closed]) if len(losrets) > 0 else np.nan)
    else:
        winrate = np.nan; profit_factor = np.nan; expectancy_R = np.nan

    calmar = (cagr / abs(max_dd)) if (pd.notna(cagr) and pd.notna(max_dd) and max_dd < 0) else np.nan

    return {
        "Total Return [%]": 100*total_return if pd.notna(total_return) else np.nan,
        "CAGR [%]": 100*cagr if pd.notna(cagr) else np.nan,
        "Max Drawdown [%]": 100*max_dd if pd.notna(max_dd) else np.nan,
        "Calmar Ratio": calmar,
        "Sortino (ann.)": sortino,
        "Profit Factor": profit_factor,
        "Expectancy [R/trade]": expectancy_R,
        "Win Rate [%]": 100*winrate if pd.notna(winrate) else np.nan,
        "Number of Trades": n_trades,
        "Time to Recover MaxDD": ttr,  # timedelta or NaN
    }

# ===================== FORWARD TEST CORE =====================
@dataclass
class State:
    equity: float = INIT_CAPITAL
    in_position: bool = False
    long_pos: bool = False
    entry_px: float = np.nan
    oversold_hits: int = 0
    overbought_hits: int = 0
    eq_series: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # <-- factory
    trades: list[dict] = field(default_factory=list)                              # <-- factory
    last_processed_close: Optional[pd.Timestamp] = None
    pending_entry_from_bar: Optional[pd.Timestamp] = None
    pending_exit_from_bar: Optional[pd.Timestamp] = None

def make_trades_csv_path() -> Path:
    fn = f"NW_StochRSI_{SYMBOL.replace('/','')}_{TIMEFRAME}_trades.csv"
    Path(CSV_DIR).mkdir(parents=True, exist_ok=True)
    return Path(CSV_DIR) / fn

def append_trade_to_csv(trade: dict, csv_path: Path):
    file_exists = csv_path.exists()
    cols = ["strategy","symbol","timeframe","side","entry_time","entry_px","exit_time","exit_px","ret","pnl"]
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if not file_exists:
            w.writeheader()
        row = {
            "strategy": "Nadaraya+StochRSI",
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
            **{k: trade.get(k, "") for k in ["side","entry_time","entry_px","exit_time","exit_px","ret","pnl"]}
        }
        w.writerow(row)

def fetch_ohlcv_df(exchange, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    raw = exchange.fetch_ohlcv(symbol=symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["datetime","open","high","low","close","volume"])
    return ensure_cols_live(df)

def update_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["stoch_rsi"] = stoch_rsi(d["close"], RSI_WINDOW, RSI_WINDOW)
    d["nw"] = nadaraya_watson(d["close"], NW_WINDOW, NW_BANDWIDTH)
    sig = nw_signals(d["close"], d["nw"])
    d = pd.concat([d, sig], axis=1)
    return d

def allowed_entry_mask_for_df(d: pd.DataFrame) -> pd.Series:
    periods = parse_periods(INCLUDE_PERIODS)
    return build_entry_mask(d["datetime"], periods)

def apply_costs_for_entry(price_open_next: float, long_entry: bool) -> float:
    cmult = cost_multiplier(COMMISSION, SLIPPAGE)
    return (price_open_next / cmult) if long_entry else (price_open_next * cmult)

def apply_costs_for_exit(price_open_next: float, long_exit: bool) -> float:
    cmult = cost_multiplier(COMMISSION, SLIPPAGE)
    return (price_open_next * cmult) if long_exit else (price_open_next / cmult)

def maybe_execute_pending_orders(d: pd.DataFrame, st: State, allow_mask: pd.Series):
    """
    If we set a pending entry/exit at bar T (based on T close),
    execute it on the *next* bar's OPEN (bar T+1 open) once that bar exists.
    """
    if (st.pending_entry_from_bar is None) and (st.pending_exit_from_bar is None):
        return

    # We need the next bar after the pending signal bar
    for pending_attr, is_entry in [("pending_entry_from_bar", True), ("pending_exit_from_bar", False)]:
        ts = getattr(st, pending_attr)
        if ts is None:
            continue
        # find index of bar with datetime == ts, then i+1 is execution bar if exists
        idx = d.index[d["datetime"] == ts]
        if len(idx) == 0:
            continue
        i = int(idx[0])
        if i+1 >= len(d):
            continue  # next bar not yet formed

        next_open = float(d.loc[i+1, "open"])
        next_open_time = pd.to_datetime(d.loc[i+1, "datetime"])
        # Enforce allowed-entry windows for NEW entries only
        if is_entry:
            if not bool(allow_mask.iloc[i+1]):
                # Skip entry if not allowed; clear the pending entry
                setattr(st, pending_attr, None)
                continue

        if is_entry and (not st.in_position):
            long_entry = bool(d.loc[i, "nadarya_buy_signal"] | (d.loc[i, "stoch_rsi"] <= RSI_OVERSOLD))
            short_entry = bool(d.loc[i, "nadarya_sell_signal"] | (d.loc[i, "stoch_rsi"] >= RSI_OVERBOUGHT))
            if long_entry or short_entry:
                st.in_position = True
                st.long_pos = long_entry
                st.entry_px = apply_costs_for_entry(next_open, long_entry=True) if long_entry \
                              else apply_costs_for_entry(next_open, long_entry=False)
                # reset hit counters; seed with current bar condition at signal time
                st.oversold_hits = int(d.loc[i, "stoch_rsi"] <= RSI_OVERSOLD)
                st.overbought_hits = int(d.loc[i, "stoch_rsi"] >= RSI_OVERBOUGHT)
                if st.trades is None:
                    st.trades = []
                st.trades.append({
                    "side": "LONG" if st.long_pos else "SHORT",
                    "entry_time": next_open_time,
                    "entry_px": st.entry_px
                })
        elif (not is_entry) and st.in_position:
            # Exit at next open using rules from the bar that triggered exit
            exit_open_px = apply_costs_for_exit(next_open, long_exit=st.long_pos)
            if st.long_pos:
                ret = (exit_open_px / st.entry_px) - 1.0
            else:
                ret = (st.entry_px / exit_open_px) - 1.0
            pnl = st.equity * RISK_FRACTION * ret
            st.equity += pnl
            # Complete the last trade
            st.trades[-1].update({
                "exit_time": next_open_time,
                "exit_px": exit_open_px,
                "ret": ret,
                "pnl": pnl
            })
            # Append to CSV immediately
            append_trade_to_csv(st.trades[-1], make_trades_csv_path())

            # Reset state
            st.in_position = False
            st.long_pos = False
            st.entry_px = np.nan
            st.oversold_hits = 0
            st.overbought_hits = 0

        # Clear the pending flag after handling
        setattr(st, pending_attr, None)

def on_new_closed_bar(d: pd.DataFrame, st: State, allow_mask: pd.Series):
    """
    Called when a *new* closed bar appears. We:
      - Update hit counters
      - If flat, possibly schedule entry for NEXT bar open
      - If in position, possibly schedule exit for NEXT bar open
    Note: actual fills occur in maybe_execute_pending_orders() when the T+1 bar arrives.
    """
    i = len(d) - 2  # index of the latest CLOSED bar (second last row)
    row = d.loc[i]
    ts = pd.to_datetime(row["datetime"])

    # Keep equity curve in sync with closed bars timeline
    if st.eq_series.empty:
        st.eq_series = pd.Series([st.equity], index=[ts])
    else:
        st.eq_series.loc[ts] = st.equity

    srsi = float(row["stoch_rsi"])
    n_buy = bool(row["nadarya_buy_signal"])
    n_sell = bool(row["nadarya_sell_signal"])

    is_over = srsi >= RSI_OVERBOUGHT
    is_under = srsi <= RSI_OVERSOLD

    # Update hit counters each *closed* bar
    st.oversold_hits += int(is_under)
    st.overbought_hits += int(is_over)

    # If flat, consider scheduling an entry on the next bar open
    if not st.in_position:
        if bool(allow_mask.iloc[i+1]):  # entry only allowed if NEXT bar is inside allowed window
            if n_buy or is_under:
                st.pending_entry_from_bar = ts
            elif n_sell or is_over:
                st.pending_entry_from_bar = ts
    else:
        # If in position, consider scheduling exit on next bar open
        exit_now = False
        if st.long_pos:
            if n_sell or (st.overbought_hits >= 2):
                exit_now = True
        else:
            if n_buy or (st.oversold_hits >= 2):
                exit_now = True
        if exit_now:
            st.pending_exit_from_bar = ts

    st.last_processed_close = ts

def heartbeat_log(d: pd.DataFrame, st: State):
    last_closed_ts = pd.to_datetime(d.loc[len(d)-2, "datetime"]) if len(d) >= 2 else None
    pos = "LONG" if (st.in_position and st.long_pos) else ("SHORT" if st.in_position else "FLAT")
    print(f"[HEARTBEAT {pd.Timestamp.utcnow()}] Last closed bar: {last_closed_ts} | "
          f"Position: {pos} | Equity: {st.equity:,.2f}", flush=True)

def print_metrics(st: State):
    if st.eq_series is None or len(st.eq_series) < 2:
        print("[Metrics] Not enough data yet.")
        return
    eq = st.eq_series.sort_index()
    m = compute_metrics(eq, st.trades or [], INIT_CAPITAL)

    print("\n--- Forward Test Metrics ---")
    for k, v in m.items():
        if isinstance(v, pd.Timedelta):
            # Show human-friendly duration
            secs = int(v.total_seconds())
            days, rem = divmod(secs, 86400)
            hours, rem = divmod(rem, 3600)
            minutes, _ = divmod(rem, 60)
            print(f"{k}: {days}d {hours}h {minutes}m")
        elif isinstance(v, (int, np.integer)):
            print(f"{k}: {v}")
        elif isinstance(v, float) and not pd.isna(v):
            if " [%]" in k:
                print(f"{k}: {v:,.2f}")
            elif k in ("Calmar Ratio","Sortino (ann.)","Profit Factor","Expectancy [R/trade]"):
                print(f"{k}: {v:,.4f}")
            else:
                print(f"{k}: {v:,.6f}")
        else:
            print(f"{k}: {v}")
    print("-----------------------------\n", flush=True)

# ===================== MAIN LOOP =====================
def main():
    ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    # Some exchanges need this for consistent OHLCV lengths
    if ex.has.get("fetchOHLCV", False) is not True:
        print(f"{EXCHANGE_ID} does not support fetch_ohlcv", file=sys.stderr)
        sys.exit(2)

    st = State(equity=INIT_CAPITAL, trades=[], eq_series=pd.Series(dtype=float))
    csv_path = make_trades_csv_path()

    # graceful shutdown
    stop = {"flag": False}
    def _sig(_sig, _frm):
        stop["flag"] = True
        print("\n[Signal] Stopping after current iteration…", flush=True)
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    last_metrics_time = 0.0

    allow_mask = None
    d = None

    while not stop["flag"]:
        try:
            # 1) Pull latest candles (we need at least 2 rows to have a closed bar)
            df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, limit=LOOKBACK_BARS)
            if len(df) < 3:
                time.sleep(POLL_INTERVAL_S); continue

            # 2) Calculate indicators/signals
            d = update_indicators(df)

            # 3) Build allowed-entry mask (cached per batch)
            allow_mask = allowed_entry_mask_for_df(d)

            # 4) Execute any pending orders if the next bar for them has arrived
            maybe_execute_pending_orders(d, st, allow_mask)

            # 5) Detect if a *new* closed bar appeared; if so, drive the state machine
            latest_closed_ts = pd.to_datetime(d.loc[len(d)-2, "datetime"])
            if st.last_processed_close is None or latest_closed_ts > st.last_processed_close:
                on_new_closed_bar(d, st, allow_mask)

            # 6) Heartbeat
            heartbeat_log(d, st)

            # 7) Periodic full metrics
            now = time.time()
            if now - last_metrics_time >= METRICS_EVERY_S:
                print_metrics(st)
                last_metrics_time = now

            time.sleep(POLL_INTERVAL_S)

        except ccxt.BaseError as e:
            print(f"[ccxt error] {type(e).__name__}: {e}", flush=True)
            time.sleep(POLL_INTERVAL_S)
        except Exception as e:
            print(f"[runtime error] {type(e).__name__}: {e}", flush=True)
            time.sleep(POLL_INTERVAL_S)

    # Final metrics on exit
    print_metrics(st)
    print("Forward test stopped gracefully.")

if __name__ == "__main__":
    main()
