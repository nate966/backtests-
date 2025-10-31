#!/usr/bin/env python3
"""
Forward Test (Paper Trading) — Consolidation Bounce — LINK/USDT (Binance via ccxt)

- Mirrors your backtest:
    lookback=20, quiet_thresh=0.007, tp=0.002, sl=0.0025
    Entries only during profitable UTC windows: 00–03, 06–18, 21–24
    => allowed hours = {0,1,2, 6..17, 21,22,23}
    Decisions and TP/SL are evaluated at *candle close* (no intrabar fills).

- Risk knob:
    EFFECTIVE_POS_SZ = POSITION_SIZE * RISK_MULTIPLIER
    PnL sizing: pnl_cash = profit_pct * equity_at_entry * EFFECTIVE_POS_SZ
    Fees: commission applied on both entry and exit: fee = 0.002 * notional per side

- Prints live stats (equity, PnL, drawdown, etc) each closed candle and
  appends trades to CSV named: trades_ConsolidationBounce_LINKUSDT_5m.csv

- Paper only: No live orders are placed. Uses live OHLCV polling from ccxt.

Requirements:
    pip install ccxt pandas numpy pytz

IMPORTANT:
    - Binance free tier via ccxt is polling-based (no websockets here).
    - Keep TIMEFRAME consistent with your backtest data resolution.

Total Return:         154.8003%
Max Drawdown:          -5.4635%
Return/DD Ratio:       28.3337
Sharpe Ratio:           0.2486
Number of Trades:        19830
Win Rate:                55.82%
Profit Factor:          1.0808
Avg Win:            $     18.7
Avg Loss:           $   -21.87
Avg Bars Held:            2.69
Final Capital:      $ 25480.03
"""

import time
import math
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID        = "binance"
SYMBOL             = "LINK/USDT"     # match your backtest symbol
TIMEFRAME          = "5m"            # match your backtest timeframe
LOOKBACK           = 20
QUIET_THRESH       = 0.007    # TR/price
TP                 = 0.002    # +0.20%
SL                 = 0.0025   # -0.25%
COMMISSION         = 0.002    # per side (0.2%)
INITIAL_EQUITY     = 10_000.0

# Base fraction of equity at entry (backtest-style sizing)
POSITION_SIZE      = 0.30
RISK_MULTIPLIER    = 1.00
EFFECTIVE_POS_SZ   = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)

# Entry-hour filter (UTC): 00–03, 06–18, 21–24
PROFIT_WINDOWS_UTC = [(0,3), (6,18), (21,24)]
ALLOWED_UTC_HOURS  = {h for a,b in PROFIT_WINDOWS_UTC for h in range(a,b)}

# CSV output
STRATEGY_NAME      = "ConsolidationBounce"
CSV_NAME           = f"trades_{STRATEGY_NAME}_LINKUSDT_{TIMEFRAME}.csv"

# Polling / window
FETCH_LIMIT        = 600   # enough to cover lookback + buffer
SLEEP_SEC          = 5     # polling interval; keep under exchange rate limits

# =========================
# ====== UTILITIES ========
# =========================

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def wilder_true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    close_prev = close.shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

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

def within_profitable_hours(ts_utc: pd.Timestamp) -> bool:
    return int(ts_utc.hour) in ALLOWED_UTC_HOURS

def commission_cost(notional: float) -> float:
    return COMMISSION * notional

def ensure_csv(path: Path):
    if not path.exists():
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "entry_time", "exit_time", "symbol", "timeframe",
                "side", "entry_price", "exit_price",
                "equity_at_entry", "pos_frac", "qty_quote",
                "pnl_cash", "pnl_pct", "exit_reason", "bars_held",
                "equity_after"
            ])

# =========================
# === FORWARD TEST LOOP ===
# =========================

def main():
    print("="*88)
    print(f"Starting forward test (paper) — {STRATEGY_NAME} on {SYMBOL} {TIMEFRAME}")
    print(f"Params: lookback={LOOKBACK}, quiet={QUIET_THRESH}, tp={TP}, sl={SL}, commission={COMMISSION}")
    print(f"Risk: POSITION_SIZE={POSITION_SIZE}, RISK_MULTIPLIER={RISK_MULTIPLIER}, EFFECTIVE_POS_SZ={EFFECTIVE_POS_SZ}")
    print(f"Profitable UTC hours: {sorted(ALLOWED_UTC_HOURS)} (windows: " +
          ", ".join([f"{a:02d}-{b:02d}" for a,b in PROFIT_WINDOWS_UTC]) + ")")
    print("="*88)

    out_path = Path(CSV_NAME)
    ensure_csv(out_path)

    # Exchange
    ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
    ex.load_markets()

    # State
    equity            = INITIAL_EQUITY
    peak_equity       = INITIAL_EQUITY
    eq_curve: List[float] = [INITIAL_EQUITY]

    position: Optional[str] = None   # "long" | "short" | None
    entry_price: float       = 0.0
    entry_equity: float      = 0.0
    entry_time: pd.Timestamp = None
    bars_held: int           = 0
    qty_quote: float         = 0.0   # quote currency notionally "used"

    last_closed_ts: Optional[pd.Timestamp] = None

    # Rolling DataFrame for indicators
    df = pd.DataFrame(columns=["timestamp","open","high","low","close","volume"])

    while True:
        try:
            ohlcv = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=FETCH_LIMIT)
        except Exception as e:
            print(f"[{utc_now().isoformat()}] fetch_ohlcv error: {e}")
            time.sleep(SLEEP_SEC)
            continue

        # Build a fresh DF and compute TR
        new_df = pd.DataFrame(ohlcv, columns=["ts","open","high","low","close","volume"])
        # convert ms to UTC datetime
        new_df["timestamp"] = pd.to_datetime(new_df["ts"], unit="ms", utc=True)
        new_df = new_df[["timestamp","open","high","low","close","volume"]].reset_index(drop=True)

        # If no new closed candle yet, wait
        if len(new_df) < LOOKBACK + 2:
            time.sleep(SLEEP_SEC)
            continue

        # Compare last closed bar time
        current_closed = new_df.iloc[-2]["timestamp"]  # last fully-closed candle
        if last_closed_ts is not None and current_closed == last_closed_ts:
            # no new candle yet
            time.sleep(SLEEP_SEC)
            continue

        # We have a new closed bar; update rolling df with full history chunk for consistent TR calc
        df = new_df.copy()
        df["open"]  = df["open"].astype(float)
        df["high"]  = df["high"].astype(float)
        df["low"]   = df["low"].astype(float)
        df["close"] = df["close"].astype(float)
        df["volume"]= df["volume"].astype(float)

        # Indicators
        df["true_range"] = wilder_true_range(df["high"], df["low"], df["close"])

        i = len(df) - 2  # index of last closed bar
        row = df.iloc[i]
        price = float(row["close"])
        tr    = float(row["true_range"])
        ts    = row["timestamp"]  # UTC
        hour  = int(ts.hour)

        # --- Manage open position (TP/SL at close) ---
        if position is not None:
            pnl_cash = 0.0
            exit_reason = None

            if position == "long":
                profit_pct = (price - entry_price) / entry_price
                if profit_pct >= TP:
                    exit_reason = "TP"
                elif profit_pct <= -SL:
                    exit_reason = "SL"
            else:  # short
                profit_pct = (entry_price - price) / entry_price
                if profit_pct >= TP:
                    exit_reason = "TP"
                elif profit_pct <= -SL:
                    exit_reason = "SL"

            if exit_reason:
                # Notional (quote) we "used" at entry
                notional_entry = entry_equity * EFFECTIVE_POS_SZ
                entry_fee      = commission_cost(notional_entry)
                # Assume exit notional equals entry notional for fee calc
                exit_fee       = commission_cost(notional_entry)

                pnl_cash = profit_pct * notional_entry - (entry_fee + exit_fee)
                equity  += pnl_cash
                eq_curve.append(equity)
                peak_equity = max(peak_equity, equity)

                # Write trade
                with open(out_path, "a", newline="") as f:
                    w = csv.writer(f)
                    w.writerow([
                        entry_time.isoformat(), ts.isoformat(), SYMBOL, TIMEFRAME,
                        position, round(entry_price, 10), round(price, 10),
                        round(entry_equity, 2), EFFECTIVE_POS_SZ, round(notional_entry, 2),
                        round(pnl_cash, 2),
                        round(100.0 * pnl_cash / max(1e-9, entry_equity), 4),
                        exit_reason, bars_held, round(equity, 2)
                    ])

                print(f"[{ts.isoformat()}] EXIT {position.upper()} | price={price:.6f} "
                      f"| reason={exit_reason} | pnl=${pnl_cash:.2f} | equity=${equity:.2f}")

                # Reset
                position    = None
                entry_price = 0.0
                entry_equity= 0.0
                entry_time  = None
                bars_held   = 0
                qty_quote   = 0.0

        # --- Flat: evaluate new entry (only allowed UTC hours & quiet market) ---
        if position is None:
            # Quiet market?
            quiet = price > 0 and (tr / price) < QUIET_THRESH

            # Entry window?
            in_window = within_profitable_hours(ts)

            if quiet and in_window:
                # Build band over lookback (inclusive of current closed bar)
                start_idx = i - LOOKBACK + 1
                if start_idx < 0:
                    start_idx = 0
                seg = df.iloc[start_idx:i+1]
                band_low  = float(seg["low"].min())
                band_high = float(seg["high"].max())
                band_pos  = band_position(price, band_low, band_high)

                if band_pos == "lower":
                    position     = "long"
                    entry_price  = price
                    entry_equity = equity  # snapshot equity at entry (backtest parity)
                    entry_time   = ts
                    bars_held    = 0
                    qty_quote    = entry_equity * EFFECTIVE_POS_SZ  # notional used (paper)
                    # Deduct entry fee immediately to mirror cost at entry time
                    fee = commission_cost(qty_quote)
                    equity -= fee
                    eq_curve.append(equity)
                    peak_equity = max(peak_equity, equity)
                    print(f"[{ts.isoformat()}] ENTER LONG  @ {entry_price:.6f} | fee=${fee:.2f} | equity=${equity:.2f}")

                elif band_pos == "upper":
                    position     = "short"
                    entry_price  = price
                    entry_equity = equity
                    entry_time   = ts
                    bars_held    = 0
                    qty_quote    = entry_equity * EFFECTIVE_POS_SZ
                    fee = commission_cost(qty_quote)
                    equity -= fee
                    eq_curve.append(equity)
                    peak_equity = max(peak_equity, equity)
                    print(f"[{ts.isoformat()}] ENTER SHORT @ {entry_price:.6f} | fee=${fee:.2f} | equity=${equity:.2f}")

        # Update stats & bookkeeping per closed bar
        bars_held = (bars_held + 1) if position is not None else 0

        # Drawdown stats
        peak_equity = max(peak_equity, equity)
        dd = 100.0 * (equity - peak_equity) / (peak_equity if peak_equity > 0 else 1)
        total_return = 100.0 * (equity / INITIAL_EQUITY - 1.0)

        print(f"[{ts.isoformat()}] close={price:.6f} hour={hour:02d} "
              f"| quiet={(tr/price if price>0 else np.nan):.4f} "
              f"| pos={position or '-':>5} | eq=${equity:,.2f} | DD={dd:.2f}% | Ret={total_return:.2f}%")

        last_closed_ts = current_closed
        time.sleep(SLEEP_SEC)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped by user.")
