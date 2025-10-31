#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Forward Tester (Paper Trading) — Nadaraya-Watson + StochRSI (DOGE/USDT, 15m)

- Symbol is hard-locked to DOGE/USDT
- Timeframe is hard-locked to 15m
- Signals computed on CLOSED bar; entries executed at NEXT bar's OPEN (mirrors your backtest)
- Entry windows: ONLY enter during profitable 2h windows (UTC) provided; exits allowed anytime
- Commission = 0.002 per side (default) + optional slippage
- Risk knob: fraction of equity per trade (0.2 default). Scales trade P&L (paper) like the backtest
- Heartbeat every 10 seconds; full statistics every 5 minutes
- Saves closed trades to CSV: <Strategy>_<SYMBOL>_<TIMEFRAME>_trades.csv
- Uses ccxt async REST polling for OHLCV

Requirements:
  pip install ccxt pandas numpy

Note:
- This is PAPER forward testing. No real orders are sent.
- Timestamps from ccxt are UTC. Entry windows are interpreted in UTC.
"""

import asyncio
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np

# Use async ccxt (REST polling)
import ccxt.async_support as ccxt

# -------------------------- Hard Locks (as requested) --------------------------
SYMBOL = "DOGE/USDT"
TIMEFRAME = "15m"
EXCHANGE_ID = "binance"  # change if needed (still honored)
STRAT_NAME = "NadarayaStochRSI_FW"

# -------------------------- Strategy Fixed Params ------------------------------
FIX_RSI_WINDOW       = 20
FIX_OVERSOLD         = 20.0     # supports 0..100 (or 0..1 auto-scale)
FIX_OVERBOUGHT       = 90.0
FIX_NW_WINDOW        = 10
FIX_NW_BANDWIDTH     = 12.0
DEFAULT_COMMISSION   = 0.002    # per side (0.2%)
DEFAULT_SLIPPAGE     = 0.0      # per side (0.0 = off)
DEFAULT_RISK         = 0.20     # fraction of equity deployed per trade
INIT_CAPITAL         = 10_000.0
LOOKBACK_CANDLES     = 2000     # initial candles to pull
POLL_SEC             = 5        # polling cadence to check for new bar
HEARTBEAT_SEC        = 10       # heartbeat frequency
STATS_EVERY_SEC      = 300      # 5 minutes

# Profitable 2h windows (UTC) — entries only inside these windows; exits anytime
PROFITABLE_WINDOWS: List[Tuple[int, int]] = [
    (0, 2),
    (2, 4),
    (12, 14),
    (14, 16),
    (16, 18),
    (18, 20),
    (20, 22),
    (22, 24),
]

# -------------------------- Utilities: Indicators ------------------------------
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
        'nadarya_buy_signal': buy.astype(bool),
        'nadarya_sell_signal': sell.astype(bool),
    })

# -------------------------- Risk / Costs ------------------------------
def cost_multiplier(commission: float, slippage: float) -> float:
    # per-side combined as costs that reduce effective fill for longs (entry divide, exit multiply)
    # mirror your backtest behavior
    per_side = float(commission) + float(slippage)
    return 1.0 - per_side

def scale_thresholds(oversold: float, overbought: float) -> Tuple[float, float]:
    os, ob = oversold, overbought
    if os <= 1.0 and ob <= 1.0:
        os *= 100.0
        ob *= 100.0
    return os, ob

# -------------------------- Entry Window Predicate ------------------------------
def make_entry_predicate(windows: List[Tuple[int, int]]):
    def _inside(ts_utc: pd.Timestamp) -> bool:
        h = int(pd.Timestamp(ts_utc).hour)
        for s, e in windows:
            if e > s:
                if s <= h < e:
                    return True
            else:  # wrap (e.g., 22..24 or 22..0)
                if (h >= s) or (h < e):
                    return True
        return False
    return _inside

# -------------------------- Metrics -----------------------------------
def compute_metrics(eq: pd.Series, trades: List[Dict], init_capital: float) -> Dict[str, float]:
    if len(eq) == 0:
        return {k: np.nan for k in [
            "Total Return [%]", "CAGR [%]", "Max Drawdown [%]", "Calmar Ratio",
            "Sortino (ann.)", "Profit Factor", "Expectancy [R/trade]",
            "Win Rate [%]", "Number of Trades", "Time to Recover MaxDD"
        ]}

    total_return = (eq.iloc[-1] / init_capital) - 1.0

    if len(eq) >= 2:
        secs = (eq.index[-1] - eq.index[0]).total_seconds()
        years = secs / (365.25*24*3600)
        cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0 if years > 0 else np.nan
    else:
        cagr = np.nan

    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan

    # Time to Recover MaxDD: time from peak before the deepest trough to first full recovery >= that peak
    ttr = np.nan
    if len(eq) >= 2 and np.isfinite(max_dd):
        # identify peak before max drawdown trough
        trough_idx = dd.idxmin()
        # peak before trough
        pre_mask = eq.index <= trough_idx
        pre_roll_max = eq[pre_mask].cummax()
        pre_peaks = eq[pre_mask][eq[pre_mask] == pre_roll_max]
        if len(pre_peaks) > 0:
            peak_time = pre_peaks.index[-1]
            peak_value = eq.loc[peak_time]
            # find first time after trough when equity >= peak_value
            post_mask = eq.index > trough_idx
            recov = eq[post_mask][eq[post_mask] >= peak_value]
            if len(recov) > 0:
                ttr_delta = recov.index[0] - peak_time
                ttr = str(ttr_delta).split('.')[0]

    # Sortino (annualized) using per-step mean/stdev of downside returns
    if len(eq) >= 3:
        rets = eq.pct_change().dropna()
        median_step = np.median(np.diff(rets.index.view('i8'))) / 1e9
        periods_per_year = (365.25*24*3600) / median_step if median_step > 0 else np.nan
        downside = rets.copy()
        downside[downside > 0] = 0
        downside_std = downside.std(ddof=1)
        mean_ret = rets.mean()
        sortino = ((mean_ret * periods_per_year) / (downside_std * math.sqrt(periods_per_year))) if (pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year)) else np.nan
    else:
        sortino = np.nan

    closed = [t for t in trades if 'ret' in t]
    n_trades = len(closed)
    if n_trades:
        winrets = [t['ret'] for t in closed if t['ret'] > 0]
        losrets = [-t['ret'] for t in closed if t['ret'] < 0]
        winrate = len(winrets) / n_trades * 100.0
        gross_profit = sum(max(0.0, t.get('pnl', 0.0)) for t in closed)
        gross_loss = -sum(min(0.0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        expectancy_R = (np.mean([t['ret']/np.mean(losrets) for t in closed]) if len(losrets) > 0 else np.nan)
    else:
        winrate = np.nan; profit_factor = np.nan; expectancy_R = np.nan

    calmar = (cagr / abs(max_dd)) if (pd.notna(cagr) and pd.notna(max_dd) and max_dd < 0) else np.nan

    return {
        "Total Return [%]": 100.0 * total_return if pd.notna(total_return) else np.nan,
        "CAGR [%]": 100.0 * cagr if pd.notna(cagr) else np.nan,
        "Max Drawdown [%]": 100.0 * max_dd if pd.notna(max_dd) else np.nan,
        "Calmar Ratio": calmar,
        "Sortino (ann.)": sortino,
        "Profit Factor": profit_factor,
        "Expectancy [R/trade]": expectancy_R,
        "Win Rate [%]": winrate,
        "Number of Trades": n_trades,
        "Time to Recover MaxDD": ttr if ttr == ttr else "N/A",
    }

def print_metrics(metrics: Dict):
    ordered = [
        "Total Return [%]", "CAGR [%]", "Max Drawdown [%]", "Calmar Ratio",
        "Sortino (ann.)", "Profit Factor", "Expectancy [R/trade]",
        "Win Rate [%]", "Number of Trades", "Time to Recover MaxDD"
    ]
    row = []
    for k in ordered:
        v = metrics.get(k, np.nan)
        if isinstance(v, (int, np.integer)):
            row.append(f"{v:d}")
        elif isinstance(v, (float, np.floating)):
            if " [%]" in k:
                row.append(f"{v:,.2f}")
            elif k in ("Calmar Ratio", "Sortino (ann.)", "Profit Factor", "Expectancy [R/trade]"):
                row.append(f"{v:,.4f}" if v == v else "nan")
            else:
                row.append(f"{v:,.6f}" if v == v else "nan")
        else:
            row.append(str(v))
    header = " | ".join(ordered)
    print(header)
    print(" | ".join(row))

# -------------------------- Forward Tester State ------------------------------
@dataclass
class TradeState:
    in_position: bool = False
    long_pos: bool = False
    entry_px: float = np.nan
    oversold_hits: int = 0
    overbought_hits: int = 0
    risk: float = DEFAULT_RISK

# -------------------------- Core Forward Tester -------------------------------
async def forward_tester():
    commission = DEFAULT_COMMISSION
    slippage = DEFAULT_SLIPPAGE
    risk = max(0.0, float(DEFAULT_RISK))
    os_th, ob_th = scale_thresholds(FIX_OVERSOLD, FIX_OVERBOUGHT)
    c_mult = cost_multiplier(commission, slippage)
    entry_allowed = make_entry_predicate(PROFITABLE_WINDOWS)

    csv_name = f"{STRAT_NAME}_{SYMBOL.replace('/','')}_{TIMEFRAME}_trades.csv"
    csv_path = Path(csv_name).resolve()

    # Prepare exchange and market
    exchange_class = getattr(ccxt, EXCHANGE_ID)
    exchange = exchange_class({"enableRateLimit": True})

    try:
        await exchange.load_markets()
        if SYMBOL not in exchange.markets:
            raise RuntimeError(f"{SYMBOL} not in {EXCHANGE_ID} markets")

        # Pull initial OHLCV
        ohlcv = await exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=LOOKBACK_CANDLES)
        if not ohlcv or len(ohlcv[0]) < 6:
            raise RuntimeError("fetch_ohlcv returned no/invalid data")

        df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df[["datetime","open","high","low","close","volume"]].copy()

        # Equity & trades
        equity = INIT_CAPITAL
        equity_curve = [equity]
        eq_time = [df["datetime"].iloc[-1]]  # initialize with last known bar time
        trades: List[Dict] = []

        state = TradeState(in_position=False, long_pos=False, entry_px=np.nan,
                           oversold_hits=0, overbought_hits=0, risk=risk)

        pending_entry: Optional[Dict] = None  # {"side": "LONG"/"SHORT"} to execute at next open

        last_closed_ts: Optional[pd.Timestamp] = df["datetime"].iloc[-1]  # last closed bar

        start_time = time.time()
        last_stats_print = 0.0
        last_heartbeat = 0.0

        print("="*68)
        print("FORWARD TEST (Paper) — Nadaraya-Watson + StochRSI")
        print(f"Exchange.....: {EXCHANGE_ID}")
        print(f"Symbol.......: {SYMBOL} (locked)")
        print(f"Timeframe....: {TIMEFRAME} (locked)")
        print(f"Commission...: {commission:.4f} per side")
        print(f"Slippage.....: {slippage:.4f} per side")
        print(f"Risk knob....: {risk:.3f} (fraction of equity per trade)")
        print(f"Trades CSV...: {csv_path}")
        print("Entry windows: " + ", ".join([f"{s:02d}:00–{(e%24):02d}:00" for s, e in PROFITABLE_WINDOWS]) + " (UTC)")
        print("="*68)

        # Main loop
        while True:
            now = time.time()

            # Heartbeat
            if now - last_heartbeat >= HEARTBEAT_SEC:
                hb_ts = pd.Timestamp.utcnow()
                position_str = "FLAT"
                if state.in_position:
                    position_str = "LONG" if state.long_pos else "SHORT"
                print(f"[HEARTBEAT {hb_ts}] Last closed bar: {last_closed_ts} | Position: {position_str} | Equity: {equity:,.2f}")
                last_heartbeat = now

            # Check if a new CLOSED bar appeared; re-fetch small window to update
            new_ohlcv = await exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=200)
            nd = pd.DataFrame(new_ohlcv, columns=["timestamp","open","high","low","close","volume"])
            nd["datetime"] = pd.to_datetime(nd["timestamp"], unit="ms", utc=True)
            nd = nd[["datetime","open","high","low","close","volume"]].copy()

            newest_closed_ts = nd["datetime"].iloc[-1]
            if last_closed_ts is None or newest_closed_ts > last_closed_ts:
                # We have a fresh CLOSED bar; update df
                df = pd.concat([df, nd[nd["datetime"] > df["datetime"].iloc[-1]]], ignore_index=True)
                df = df.drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True)

                # Recompute indicators on CLOSED prices
                d = df.copy()
                d["stoch_rsi"] = stoch_rsi(d["close"], FIX_RSI_WINDOW, FIX_RSI_WINDOW)
                d["nw"] = nadaraya_watson(d["close"], FIX_NW_WINDOW, FIX_NW_BANDWIDTH)
                sig = nw_signals(d["close"], d["nw"])
                d = pd.concat([d, sig], axis=1)

                # Work on the *just closed* bar i, and we will execute at next bar open (i+1)
                i = len(d) - 2  # index of the newly closed bar
                if i >= 1:
                    row = d.loc[i]
                    bar_time = pd.Timestamp(row["datetime"])  # UTC
                    next_open = float(d.loc[i+1, "open"]) if (i+1) < len(d) else float(d.loc[i, "close"])  # safety

                    srsi = float(row["stoch_rsi"])
                    n_buy = bool(row["nadarya_buy_signal"])
                    n_sell = bool(row["nadarya_sell_signal"])

                    is_over  = srsi >= ob_th
                    is_under = srsi <= os_th

                    # --- EXECUTE any pending entry at the next open (from prior bar's signal) ---
                    if pending_entry is not None:
                        side = pending_entry["side"]
                        if not state.in_position:
                            if side == "LONG":
                                state.in_position = True
                                state.long_pos = True
                                state.entry_px = next_open / c_mult
                                state.oversold_hits = int(is_under)  # reset hits relative to current conditions
                                state.overbought_hits = 0
                                trades.append({
                                    "side": "LONG",
                                    "entry_time": d.loc[i+1, "datetime"],
                                    "entry_px": state.entry_px,
                                    "risk_exposure": state.risk
                                })
                            elif side == "SHORT":
                                state.in_position = True
                                state.long_pos = False
                                state.entry_px = next_open * c_mult
                                state.overbought_hits = int(is_over)
                                state.oversold_hits = 0
                                trades.append({
                                    "side": "SHORT",
                                    "entry_time": d.loc[i+1, "datetime"],
                                    "entry_px": state.entry_px,
                                    "risk_exposure": state.risk
                                })
                        pending_entry = None  # reset after execution

                    # --- While in position: evaluate exits on CLOSED bar; exit at next open ---
                    if state.in_position:
                        state.oversold_hits += int(is_under)
                        state.overbought_hits += int(is_over)
                        exit_now = False
                        if state.long_pos:
                            if n_sell or (state.overbought_hits >= 2):
                                exit_now = True
                        else:
                            if n_buy or (state.oversold_hits >= 2):
                                exit_now = True

                        if exit_now:
                            exit_px_raw = next_open
                            if state.long_pos:
                                exit_px = exit_px_raw * c_mult
                                ret = (exit_px / state.entry_px) - 1.0
                            else:
                                exit_px = exit_px_raw / c_mult
                                ret = (state.entry_px / exit_px) - 1.0

                            pnl = equity * ret * state.risk
                            equity += pnl
                            # update last open trade
                            trades[-1].update({
                                "exit_time": d.loc[i+1, "datetime"],
                                "exit_px": exit_px,
                                "ret": ret,
                                "pnl": pnl
                            })
                            # append/flush to CSV immediately
                            _save_trade_append(csv_path, trades[-1])

                            # reset position
                            state.in_position = False
                            state.long_pos = False
                            state.entry_px = np.nan
                            state.oversold_hits = 0
                            state.overbought_hits = 0

                    # --- If FLAT: decide on entries only if inside profitable window on the CLOSED bar ---
                    if not state.in_position and pending_entry is None:
                        can_enter_now = entry_allowed(bar_time)
                        if can_enter_now:
                            if n_buy or is_under:
                                pending_entry = {"side": "LONG"}   # to be executed at next open
                            elif n_sell or is_over:
                                pending_entry = {"side": "SHORT"}  # to be executed at next open

                    # Update equity curve at the CLOSED bar time
                    equity_curve.append(equity)
                    eq_time.append(d.loc[i, "datetime"])

                last_closed_ts = newest_closed_ts

            # Print stats every STATS_EVERY_SEC
            if now - last_stats_print >= STATS_EVERY_SEC:
                eq_series = pd.Series(equity_curve, index=pd.to_datetime(eq_time)).sort_index()
                metrics = compute_metrics(eq_series, trades, INIT_CAPITAL)
                print("\n=== Account Statistics ===")
                print_metrics(metrics)
                print("==========================\n")
                last_stats_print = now

            # Small sleep to avoid hammering
            await asyncio.sleep(POLL_SEC)

    except Exception as e:
        print(f"[ERROR] {e}")
    finally:
        try:
            await exchange.close()
        except Exception:
            pass

# -------------------------- CSV Helpers ---------------------------------------
def _save_trade_append(csv_path: Path, trade: Dict):
    cols = ["side","entry_time","entry_px","exit_time","exit_px","ret","pnl","risk_exposure"]
    df = pd.DataFrame([trade], columns=cols)
    # name contains strategy, symbol, timeframe already
    header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", header=header, index=False)

# -------------------------- Entrypoint -----------------------------------------
if __name__ == "__main__":
    try:
        asyncio.run(forward_tester())
    except KeyboardInterrupt:
        print("Interrupted by user")
