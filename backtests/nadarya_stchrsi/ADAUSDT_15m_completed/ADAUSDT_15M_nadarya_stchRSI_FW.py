#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Forward Test — NW + StochRSI (Fixed Params + Risk Knob) using ccxt live candles
- Symbol/timeframe via args (default: ADA/USDT 15m on Binance)
- Exact same entry/exit logic as your backtest:
    * Compute signals on bar close
    * Execute fills at the *next* bar's open (long/short with cost multiplier handling)
    * Exit on opposite NW cross with slope OR (>=2) stoch hits across threshold (same counters)
- Commission: 0.002 per side (20 bps). Applied exactly as backtest's c_mult logic.
- Saves every filled trade to CSV:  forwardtrades_NW+StochRSI_<SYMBOL>_<TIMEFRAME>.csv
- Heartbeat: every 10 seconds.
- Stats snapshot: every 5 minutes prints:
    Total Return [%], CAGR [%], Max Drawdown [%], Calmar Ratio, Sortino (ann.),
    Profit Factor, Expectancy [R/trade], Win Rate [%], Number of Trades, Time to Recover MaxDD

INSTALL:
    pip install ccxt pandas numpy

#!/usr/bin/env python3
# -*- coding: utf-8 -*-


Single-CSV Backtest (Fixed Params + Risk Knob): Nadaraya + StochRSI

Runs ONE backtest on a single CSV using your best parameters and a simple *risk knob*:

  risk_exposure  ∈  [0, +∞)   (default: 1.0)
    - Interpreted as the FRACTION of equity deployed per trade (e.g., 0.25 = 25% of equity).
    - P&L per trade is scaled by this factor. 0 disables trading P&L; 1.0 matches previous behavior.
    - Values >1.0 simulate leverage (use with care).

Best params (from your post):
  RSI_window     = 7
  Oversold       = 10
  Overbought     = 90
  NW_window      = 30
  NW_bandwidth   = 6.0
  Commission_bps = 0.0
  Slippage_bps   = 0.0

  
=== Backtest: Nadaraya + StochRSI (Fixed Best Params + Risk Knob) ===
File: binance_ADAUSDT_15m_52w.csv
Period: 2024-10-24 18:15:00+00:00  →  2025-10-23 18:30:00+00:00  (bars: 34946)

Parameters:
  RSI_window=7, Oversold=10.0, Overbought=90.0
  NW_window=30, NW_bandwidth=6.0
  Commission_bps=0.0, Slippage_bps=0.0
  Init Capital=10,000.00
  Risk Exposure=0.180 (fraction of equity per trade)

 Total Return [%]   CAGR [%]  Max Drawdown [%]  Calmar Ratio  Sortino (ann.)  Profit Factor  Expectancy [R/trade]  Win Rate [%]  Number of Trades
       119.512682 120.101198         -5.096863     23.563750        6.981784       1.247876              0.117085     53.545394              4527
"""

import asyncio
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import math
import sys
import csv
import ccxt
import numpy as np
import pandas as pd

# ===================== STRATEGY PARAMS (same as your best) =====================
RSI_WINDOW       = 7
OVERSOLD         = 10.0
OVERBOUGHT       = 90.0
NW_WINDOW        = 30
NW_BANDWIDTH     = 6.0
COMMISSION_PER_SIDE = 0.002   # <-- 0.002 per side exactly as requested
SLIPPAGE_BPS     = 0.0        # keep 0.0 to match your posted backtest run

INIT_CAPITAL     = 10_000.0
RISK_EXPOSURE    = 0.18       # same default you used in your last run

STRATEGY_NAME    = "NW+StochRSI"

# Runtime cadence
HEARTBEAT_SEC    = 10         # heartbeat every 10 seconds
STATS_EVERY_SEC  = 300        # stats every 5 minutes
# =============================================================================


# ---------------------------- Indicators ----------------------------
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


# ---------------------------- Metrics ----------------------------
def compute_metrics(eq: pd.Series, trades: list, init_capital: float):
    total_return = (eq.iloc[-1] / init_capital) - 1.0 if len(eq) else np.nan

    # annualization by time between first and last equity points
    if len(eq) >= 2:
        secs = (eq.index[-1] - eq.index[0]).total_seconds()
        years = secs / (365.25*24*3600)
        cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0 if years > 0 else np.nan
    else:
        cagr = np.nan

    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan

    # Time to Recover MaxDD (TTR): from trough of max DD to the next time equity reaches prior peak
    ttr_str = "N/A"
    if len(eq) >= 3 and np.isfinite(max_dd):
        dd_vals = dd.values
        trough_idx = int(np.argmin(dd_vals))
        prior_peak_val = float(roll_max.iloc[trough_idx])
        trough_time = eq.index[trough_idx]
        recovery_time = None
        for t, v in zip(eq.index[trough_idx:], eq.values[trough_idx:]):
            if v >= prior_peak_val:
                recovery_time = t
                break
        if recovery_time is not None:
            ttr = recovery_time - trough_time
            ttr_str = str(ttr).split('.')[0]
        else:
            ttr = eq.index[-1] - trough_time
            ttr_str = f"ongoing ({str(ttr).split('.')[0]})"

    # Sortino (annualized) using period inference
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
        gross_loss = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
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
        "TTR MaxDD": ttr_str,
    }


# ---------------------------- Forward Tester ----------------------------
@dataclass
class State:
    in_position: bool = False
    long_pos: bool = False
    entry_px: float = np.nan
    oversold_hits: int = 0
    overbought_hits: int = 0
    pending_action: str = ""  # "", "ENTER_LONG", "ENTER_SHORT", "EXIT"

def cost_multiplier() -> float:
    # Same structure as backtest: equity-side effects are applied via c_mult
    per_side = COMMISSION_PER_SIDE + SLIPPAGE_BPS/10000.0
    return 1.0 - per_side

def append_trade_csv(csv_path: Path, trade_row: dict):
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trade_row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(trade_row)

async def forward_test(
    exchange_id: str = "binance",
    symbol: str = "ADA/USDT",
    timeframe: str = "15m",
    lookback: int = 800,
    poll_sec: int = HEARTBEAT_SEC
):
    ex_class = getattr(ccxt, exchange_id)
    exchange = ex_class({"enableRateLimit": True})
    await asyncio.sleep(0)  # yield

    # Prepare CSV name
    csv_name = f"forwardtrades_{STRATEGY_NAME}_{symbol.replace('/','-')}_{timeframe}.csv"
    csv_path = Path(csv_name).resolve()
    print(f"[INFO] Trades CSV -> {csv_path}")

    # State & equity curve
    st = State()
    risk = max(0.0, float(RISK_EXPOSURE))
    c_mult = cost_multiplier()
    equity = INIT_CAPITAL
    equity_curve = []
    eq_times = []
    trades = []

    last_bar_ts = None
    last_stats_t = time.time()  # stats every 5 minutes

    def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["stoch_rsi"] = stoch_rsi(df["close"], RSI_WINDOW, RSI_WINDOW)
        df["nw"] = nadaraya_watson(df["close"], NW_WINDOW, NW_BANDWIDTH)
        sig = nw_signals(df["close"], df["nw"])
        return pd.concat([df, sig], axis=1)

    async def fetch_df():
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=lookback)
        # columns: [timestamp, open, high, low, close, volume]
        df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return df[["datetime","open","high","low","close","volume"]]

    # Initial warmup
    df = await fetch_df()
    df = compute_indicators(df)
    if len(df) < max(60, NW_WINDOW + 5):
        print("[WARN] Not enough history to warm up indicators yet.")
    print(f"[INFO] Warmed up with {len(df)} candles.")

    def heartbeat(msg: str):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"[HEARTBEAT {now}] {msg}")

    def print_stats(eq_series: pd.Series, trades_list: list, last_px: float):
        m = compute_metrics(eq_series, trades_list, INIT_CAPITAL)
        print(
            "\n[STATS SNAPSHOT] "
            f"TRet={m['Total Return [%]']:.3f}% | CAGR={m['CAGR [%]']:.3f}% | "
            f"MaxDD={m['Max Drawdown [%]']:.3f}% | Calmar={m['Calmar Ratio'] if m['Calmar Ratio'] is not None else np.nan:.4f} | "
            f"Sortino={m['Sortino (ann.)'] if m['Sortino (ann.)'] is not None else np.nan:.4f} | "
            f"PF={m['Profit Factor'] if m['Profit Factor'] is not None else np.nan:.4f} | "
            f"ExpR={m['Expectancy [R/trade]'] if m['Expectancy [R/trade]'] is not None else np.nan:.6f} | "
            f"WR={m['Win Rate [%]']:.2f}% | n={m['Number of Trades']} | TTR={m['TTR MaxDD']} | "
            f"Equity={equity:.2f} | LastPx={last_px:.6f}\n"
        )

    while True:
        try:
            new_df = await fetch_df()
            if new_df.empty:
                heartbeat("No data fetched. Retrying…")
                await asyncio.sleep(poll_sec)
                continue

            # detect if a *new bar* has closed
            new_last_ts = new_df["datetime"].iloc[-1]
            new_open_ts = new_df["datetime"].iloc[-2] if len(new_df) >= 2 else None

            # Always recompute indicators on whole (small) window for correctness
            new_df = compute_indicators(new_df)

            # When a *new bar* appears, we execute pending actions at *this* bar's open,
            # then compute signals on the *previous* bar to decide next pending action.
            if last_bar_ts is None:
                last_bar_ts = new_last_ts

            stats_due = (time.time() - last_stats_t) >= STATS_EVERY_SEC

            if new_last_ts != last_bar_ts and new_open_ts is not None:
                # 1) EXECUTE pending at this new bar open
                new_open_price = float(new_df["open"].iloc[-1])  # open of the *new* bar
                open_time = new_df["datetime"].iloc[-1]

                if st.pending_action:
                    if st.pending_action == "ENTER_LONG" and not st.in_position:
                        st.in_position = True
                        st.long_pos = True
                        st.entry_px = new_open_price / c_mult
                        st.oversold_hits = 1 if float(new_df["stoch_rsi"].iloc[-2]) <= OVERSOLD else 0
                        st.overbought_hits = 0
                        trades.append({"side":"LONG","entry_time":open_time, "entry_px":st.entry_px})
                        heartbeat(f"ENTER LONG @ next open: {st.entry_px:.6f}")
                    elif st.pending_action == "ENTER_SHORT" and not st.in_position:
                        st.in_position = True
                        st.long_pos = False
                        st.entry_px = new_open_price * c_mult
                        st.overbought_hits = 1 if float(new_df["stoch_rsi"].iloc[-2]) >= OVERBOUGHT else 0
                        st.oversold_hits = 0
                        trades.append({"side":"SHORT","entry_time":open_time, "entry_px":st.entry_px})
                        heartbeat(f"ENTER SHORT @ next open: {st.entry_px:.6f}")
                    elif st.pending_action == "EXIT" and st.in_position:
                        # exit at the new open
                        exit_px_raw = new_open_price
                        if st.long_pos:
                            exit_px = exit_px_raw * c_mult
                            ret = (exit_px / st.entry_px) - 1.0
                        else:
                            exit_px = exit_px_raw / c_mult
                            ret = (st.entry_px / exit_px) - 1.0
                        pnl = equity * ret * risk
                        equity += pnl
                        trades[-1].update({
                            "exit_time": open_time,
                            "exit_px": exit_px,
                            "ret": ret,
                            "pnl": pnl
                        })
                        append_trade_csv(csv_path, {
                            "strategy": STRATEGY_NAME,
                            "symbol": symbol,
                            "timeframe": timeframe,
                            "entry_time": trades[-1]["entry_time"],
                            "exit_time": open_time,
                            "side": "LONG" if st.long_pos else "SHORT",
                            "entry_px": trades[-1]["entry_px"],
                            "exit_px": exit_px,
                            "ret": ret,
                            "pnl": pnl
                        })
                        st.in_position = False
                        st.long_pos = False
                        st.entry_px = np.nan
                        st.oversold_hits = 0
                        st.overbought_hits = 0
                        heartbeat(f"EXIT @ next open: {exit_px:.6f} | ret={ret:.6f} | equity={equity:.2f}")

                    st.pending_action = ""  # clear after executing

                # 2) UPDATE equity curve with the *previous* closed bar time
                equity_curve.append(equity)
                eq_times.append(new_df["datetime"].iloc[-2])
                eq_series = pd.Series(equity_curve, index=pd.to_datetime(eq_times))

                # 3) COMPUTE signal on the *last closed* bar (index -2)
                row = new_df.iloc[-2]
                srsi = float(row["stoch_rsi"])
                n_buy = bool(row["nadarya_buy_signal"])
                n_sell = bool(row["nadarya_sell_signal"])
                is_over = srsi >= OVERBOUGHT
                is_under = srsi <= OVERSOLD

                # Update hit counters while in position (on closed bar)
                if st.in_position:
                    st.oversold_hits += int(is_under)
                    st.overbought_hits += int(is_over)

                # Decide next pending action (to be filled at the NEXT bar open)
                if not st.in_position:
                    if n_buy or is_under:
                        st.pending_action = "ENTER_LONG"
                    elif n_sell or is_over:
                        st.pending_action = "ENTER_SHORT"
                    else:
                        st.pending_action = ""
                else:
                    exit_now = False
                    if st.long_pos:
                        if n_sell or (st.overbought_hits >= 2):
                            exit_now = True
                    else:
                        if n_buy or (st.oversold_hits >= 2):
                            exit_now = True
                    st.pending_action = "EXIT" if exit_now else ""

                # 4) Heartbeat with metrics on new bar
                metrics = compute_metrics(eq_series, trades, INIT_CAPITAL)
                last_close = float(new_df["close"].iloc[-2])
                hb = (
                    f"BarClose={row['datetime']} | Px={last_close:.6f} | "
                    f"Pos={'LONG' if (st.in_position and st.long_pos) else ('SHORT' if st.in_position else 'FLAT')} | "
                    f"Equity={equity:.2f} | NextAction={st.pending_action or '—'} || "
                    f"TRet={metrics['Total Return [%]']:.3f}% | CAGR={metrics['CAGR [%]']:.3f}% | "
                    f"MaxDD={metrics['Max Drawdown [%]']:.3f}% | Calmar={metrics['Calmar Ratio'] if metrics['Calmar Ratio'] is not None else np.nan:.4f} | "
                    f"Sortino={metrics['Sortino (ann.)'] if metrics['Sortino (ann.)'] is not None else np.nan:.4f} | "
                    f"PF={metrics['Profit Factor'] if metrics['Profit Factor'] is not None else np.nan:.4f} | "
                    f"ExpR={metrics['Expectancy [R/trade]'] if metrics['Expectancy [R/trade]'] is not None else np.nan:.6f} | "
                    f"WR={metrics['Win Rate [%]']:.2f}% | n={metrics['Number of Trades']} | "
                    f"TTR={metrics['TTR MaxDD']}"
                )
                heartbeat(hb)

                # 5) Periodic stats snapshot every 5 minutes (based on time, not bars)
                if stats_due:
                    print_stats(eq_series, trades, last_close)
                    last_stats_t = time.time()

                # mark we've processed this last bar
                last_bar_ts = new_last_ts

            else:
                # No new closed bar: lightweight heartbeat every 10s
                lp = float(new_df["close"].iloc[-1])
                hb = f"Waiting… last ts={new_last_ts} | last_px={lp:.6f} | state={'LONG' if (st.in_position and st.long_pos) else ('SHORT' if st.in_position else 'FLAT')} | equity={equity:.2f}"
                heartbeat(hb)

                # If 5-minute boundary hits without a new bar, still post stats using the latest known equity curve
                if equity_curve and (time.time() - last_stats_t) >= STATS_EVERY_SEC:
                    eq_series = pd.Series(equity_curve, index=pd.to_datetime(eq_times))
                    print_stats(eq_series, trades, lp)
                    last_stats_t = time.time()

            await asyncio.sleep(poll_sec)

        except Exception as e:
            heartbeat(f"Error: {e}. Retrying in {poll_sec}s…")
            await asyncio.sleep(poll_sec)


# ---------------------------- CLI ----------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Forward Test — NW + StochRSI (paper) with ccxt live candles")
    ap.add_argument("--exchange", type=str, default="binance", help="ccxt exchange id (default: binance)")
    ap.add_argument("--symbol", type=str, default="ADA/USDT", help="symbol (default: ADA/USDT)")
    ap.add_argument("--timeframe", type=str, default="15m", help="timeframe (default: 15m)")
    ap.add_argument("--lookback", type=int, default=800, help="number of candles to keep (default: 800)")
    ap.add_argument("--poll", type=int, default=HEARTBEAT_SEC, help="poll seconds between OHLCV fetches (default: 10)")
    args = ap.parse_args()

    try:
        asyncio.run(forward_test(
            exchange_id=args.exchange,
            symbol=args.symbol,
            timeframe=args.timeframe,
            lookback=args.lookback,
            poll_sec=args.poll
        ))
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
