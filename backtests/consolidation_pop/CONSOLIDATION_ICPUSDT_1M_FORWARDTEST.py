#!/usr/bin/env python3
"""
Forward Test (Paper) — Consolidation Bounce (ICP/USDT, 1m, ccxt live feed)

BEST PARAMS:
  lookback=14, quiet_thresh=0.01, tp=0.002, sl=0.0025

What this does:
- Streams 1m candles from ccxt (polling REST) and paper-trades the strategy
- NEW entries ONLY during profitable 2h UTC windows (excludes 22:00–24:00)
- TP/SL management on every bar (24/7)
- Accounts commission of 0.002 (0.2%) **per side**
- Prints live stats (equity, PnL, DD, trades, win rate, PF, etc.)
- Saves completed trades to CSV: forward_trades_<StrategyName>_<Timeframe>.csv

IMPORTANT:
- This is a forward *test* (no orders placed). Adjust as needed for live trading.

Total Return:         106.1941%
Max Drawdown:          -5.0963%
Return/DD Ratio:       20.8376
Sharpe Ratio:           0.1271
Number of Trades:        54551
Win Rate:                55.64%
Profit Factor:          1.0582
Avg Win:            $     6.36
Avg Loss:           $    -7.54
Avg Bars Held:            6.74
Final Capital:      $ 20619.41
"""

import os
import csv
import time
import math
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID       = "binance"
SYMBOL            = "ICP/USDT"
TIMEFRAME         = "1m"
STRATEGY_NAME     = "ConsolidationBounce_ICPUSDT"
INITIAL_CAPITAL   = 10_000.0
POSITION_SIZE     = 0.16           # fraction of capital per trade (same style as backtests)
COMMISSION        = 0.002          # 0.20% per side (entry + exit will be applied)
RISK_MULTIPLIER   = 1.0            # risk knob; 1.0 = base, 0.5 = half, 2.0 = double
EFFECTIVE_POS_SZ  = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)

# ======= STRATEGY PARAMS (BEST) =======
LOOKBACK         = 14
QUIET_THRESH     = 0.01   # TR/price < 1.0%
TP               = 0.002  # +0.20% take profit
SL               = 0.0025 # -0.25% stop loss
# =====================================

# ======= PROFITABLE ENTRY WINDOWS (UTC) =======
# From your 2h breakdown: keep positive windows, exclude 22–24 (+~1%) and negatives 02–04, 06–08
# Kept: 00–02, 04–06, 08–10, 10–12, 12–14, 14–16, 16–18, 18–20, 20–22
PROFITABLE_WINDOWS_UTC: List[Tuple[int, int]] = [
    (0,2), (4,6), (8,10), (10,12), (12,14), (14,16), (16,18), (18,20), (20,22)
]
ALLOWED_UTC_HOURS = {h for a,b in PROFITABLE_WINDOWS_UTC for h in range(a, b)}
# ==============================================

# Output trades CSV
CSV_NAME = f"forward_trades_{STRATEGY_NAME}_{TIMEFRAME}.csv"
CSV_HEADERS = [
    "timestamp","symbol","direction","entry_time","exit_time",
    "entry_price","exit_price","bars_held","pnl","pnl_pct","exit_reason",
    "equity_after","trade_id"
]

# ================
# Helper functions
# ================
def utcnow_ms() -> int:
    return int(time.time() * 1000)

def ts_to_utc_str(ts_ms: int) -> str:
    return datetime.utcfromtimestamp(ts_ms/1000.0).replace(tzinfo=timezone.utc).isoformat()

def true_range(prev_close: float, high: float, low: float) -> float:
    tr1 = high - low
    tr2 = abs(high - prev_close) if prev_close is not None else 0.0
    tr3 = abs(low - prev_close) if prev_close is not None else 0.0
    return max(tr1, tr2, tr3)

def band_position(price: float, low: float, high: float) -> str:
    rng = high - low
    if rng <= 0:
        return "middle"
    lower_top = low + rng / 3.0
    upper_bot = high - rng / 3.0
    if price <= lower_top:
        return "lower"
    if price >= upper_bot:
        return "upper"
    return "middle"

def compute_drawdown(equity_curve: List[float]) -> float:
    if not equity_curve:
        return 0.0
    arr = np.array(equity_curve, dtype=float)
    run_max = np.maximum.accumulate(arr)
    dd = (arr - run_max) / run_max
    return float(dd.min()) if len(dd) else 0.0  # negative value

def profit_factor(wins: List[float], losses: List[float]) -> float:
    s_win = sum([w for w in wins if w > 0])
    s_loss = sum([l for l in losses if l <= 0])
    if s_loss == 0.0:
        return float("inf") if s_win > 0 else 0.0
    return abs(s_win / s_loss)

def ensure_csv(path: str, headers: List[str]) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(headers)

def append_trade(path: str, row: List) -> None:
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow(row)

# ===================
# Core forward tester
# ===================
class ForwardTester:
    def __init__(self):
        self.exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
        self.symbol = SYMBOL
        self.timeframe = TIMEFRAME

        self.capital = INITIAL_CAPITAL
        self.pos = None        # "long" | "short" | None
        self.entry_price = 0.0
        self.entry_bar_ts = None
        self.entry_trade_equity = None
        self.bars_held = 0
        self.trade_id = 0

        self.equity_curve = [self.capital]
        self.closed_pnls: List[float] = []
        self.wins: List[float] = []
        self.losses: List[float] = []

        ensure_csv(CSV_NAME, CSV_HEADERS)

    def fetch_candles_df(self, limit: int = 2000) -> pd.DataFrame:
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=limit)
        # columns: [timestamp, open, high, low, close, volume]
        df = pd.DataFrame(ohlcv, columns=["ts","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        return df

    def allowed_to_enter(self, dt: datetime) -> bool:
        hour = dt.hour  # UTC
        return (hour in ALLOWED_UTC_HOURS)

    def run(self):
        print(f"Starting forward test | {STRATEGY_NAME} | {SYMBOL} {TIMEFRAME}")
        print(f"Params: lookback={LOOKBACK} quiet_thresh={QUIET_THRESH} tp={TP} sl={SL}")
        print(f"Entry hours (UTC): {sorted(ALLOWED_UTC_HOURS)}")
        print(f"Capital: {self.capital:.2f} | PosSize: {EFFECTIVE_POS_SZ:.3f} | Commission/side: {COMMISSION:.4f}")
        print(f"Trades CSV: {CSV_NAME}")
        print("-"*80)

        # Warm-up candles
        df = self.fetch_candles_df(limit=max(LOOKBACK+100, 200))
        last_seen_ts = int(df["ts"].iloc[-1]) if len(df) else None

        while True:
            try:
                candles = self.fetch_candles_df(limit=max(LOOKBACK+5, 100))
                if not len(candles):
                    time.sleep(1.5)
                    continue

                last_ts = int(candles["ts"].iloc[-1])
                if last_seen_ts is not None and last_ts == last_seen_ts:
                    # No new closed bar yet
                    time.sleep(1.5)
                    continue

                # We have a new closed bar
                last_seen_ts = last_ts

                # Work on the *last closed bar* (iloc[-1]) and its lookback frame
                if len(candles) < LOOKBACK + 1:
                    time.sleep(1.0)
                    continue

                # Use all closed bars up to the last one
                dt = candles["datetime"].iloc[-1].to_pydatetime()
                close = float(candles["close"].iloc[-1])
                high = float(candles["high"].iloc[-1])
                low  = float(candles["low"].iloc[-1])
                prev_close = float(candles["close"].iloc[-2])

                # True Range & quiet check (Wilder)
                tr = true_range(prev_close, high, low)
                quiet = (close > 0) and ((tr / close) < QUIET_THRESH)

                # Consolidation band on lookback (inclusive)
                look = candles.iloc[-LOOKBACK:]
                band_low = float(look["low"].min())
                band_high = float(look["high"].max())
                band_pos = band_position(close, band_low, band_high)

                # 1) Manage an open position on the new close
                if self.pos is not None:
                    self.bars_held += 1

                    if self.pos == "long":
                        profit_pct = (close - self.entry_price) / self.entry_price
                        hit_tp = profit_pct >= TP
                        hit_sl = profit_pct <= -SL
                    else:  # short
                        profit_pct = (self.entry_price - close) / self.entry_price
                        hit_tp = profit_pct >= TP
                        hit_sl = profit_pct <= -SL

                    exit_reason = None
                    if hit_tp:
                        exit_reason = "TP"
                    elif hit_sl:
                        exit_reason = "SL"

                    if exit_reason is not None:
                        # PnL calc identical to backtester, with commission
                        notional = self.capital * EFFECTIVE_POS_SZ
                        pnl_before_fees = profit_pct * notional
                        fees = 2.0 * notional * COMMISSION  # entry + exit
                        pnl = pnl_before_fees - fees
                        pnl_pct_ref = (pnl / notional) * 100.0 if notional > 0 else 0.0

                        self.capital += pnl
                        self.equity_curve.append(self.capital)
                        self.closed_pnls.append(pnl)
                        (self.wins if pnl > 0 else self.losses).append(pnl)

                        # log
                        self.trade_id += 1
                        append_trade(CSV_NAME, [
                            ts_to_utc_str(self.entry_bar_ts) if self.entry_bar_ts else "",
                            self.symbol,
                            self.pos,
                            ts_to_utc_str(self.entry_bar_ts) if self.entry_bar_ts else "",
                            ts_to_utc_str(last_ts),
                            f"{self.entry_price:.6f}",
                            f"{close:.6f}",
                            self.bars_held,
                            f"{pnl:.2f}",
                            f"{pnl_pct_ref:.4f}",
                            exit_reason,
                            f"{self.capital:.2f}",
                            self.trade_id
                        ])

                        # reset state
                        self.pos = None
                        self.entry_price = 0.0
                        self.entry_bar_ts = None
                        self.entry_trade_equity = None
                        self.bars_held = 0

                # 2) Flat → evaluate new entry (ONLY allowed hours + quiet market)
                if self.pos is None:
                    if quiet and self.allowed_to_enter(dt):
                        if band_pos == "lower":
                            self.pos = "long"
                            self.entry_price = close
                            self.entry_bar_ts = last_ts
                            self.entry_trade_equity = self.capital
                            self.bars_held = 0
                        elif band_pos == "upper":
                            self.pos = "short"
                            self.entry_price = close
                            self.entry_bar_ts = last_ts
                            self.entry_trade_equity = self.capital
                            self.bars_held = 0

                # 3) Print live stats
                dd = compute_drawdown(self.equity_curve)  # negative
                trd = len(self.closed_pnls)
                wins = sum(1 for p in self.closed_pnls if p > 0)
                wr   = (100.0 * wins / trd) if trd > 0 else 0.0
                pf   = profit_factor(self.wins, self.losses)
                ret  = ((self.capital / INITIAL_CAPITAL) - 1.0) * 100.0

                print(
                    f"[{ts_to_utc_str(last_ts)}] eq={self.capital:,.2f} "
                    f"ret={ret:.2f}% dd={dd*100:.2f}% trades={trd} wr={wr:.2f}% pf={pf:.3f} "
                    f"pos={self.pos or '-'} cp={close:.6f} band={band_pos} quiet={quiet}"
                )

                # Small pause to stay friendly with rate limits
                time.sleep(0.8)

            except KeyboardInterrupt:
                print("\nUser stopped. Writing summary…")
                break
            except ccxt.NetworkError as e:
                print(f"Network error: {e}. Retrying in 3s…")
                time.sleep(3.0)
            except ccxt.ExchangeError as e:
                print(f"Exchange error: {e}. Retrying in 5s…")
                time.sleep(5.0)
            except Exception as e:
                print(f"Unexpected error: {repr(e)}. Sleeping 5s and continuing…")
                time.sleep(5.0)

        # Final summary
        dd = compute_drawdown(self.equity_curve)  # negative
        trd = len(self.closed_pnls)
        wins = sum(1 for p in self.closed_pnls if p > 0)
        wr   = (100.0 * wins / trd) if trd > 0 else 0.0
        pf   = profit_factor(self.wins, self.losses)
        ret  = ((self.capital / INITIAL_CAPITAL) - 1.0) * 100.0
        print("-"*80)
        print("FORWARD TEST SUMMARY")
        print(f"Final Equity:       {self.capital:,.2f}")
        print(f"Total Return:       {ret:.2f}%")
        print(f"Max Drawdown:       {dd*100:.2f}%")
        print(f"Trades:             {trd}")
        print(f"Win Rate:           {wr:.2f}%")
        print(f"Profit Factor:      {pf:.3f}")
        print(f"CSV saved:          {CSV_NAME}")


if __name__ == "__main__":
    ForwardTester().run()
