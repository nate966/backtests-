"""
XRP 2h Turtle-Style Breakout — Weekday-Gated + Buy & Hold Baseline

(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_2h_xrp_finished.py
==== ACTIVE TRADING DAYS (weekday gating) ====
Timezone for weekday calc: UTC
Days: Thu, Fri, Sat, Sun
Only entries on these days are allowed; exits are always active.

Processing timeframe: 2h
=== Running XRPUSDT | timeframe: 2h ===
Performance (selected weekdays merged):
  Total trades: 74
  Wins: 40  Losses: 34
  Win rate: 54.05%
  Gross profit: 157542.16 | Gross loss: -71737.54 | Net: 85804.62
  Profit factor: 2.196
  Max drawdown: -6.86%
  Final equity: 185804.62

=== Buy & Hold baseline ===
  Period: 2024-10-17 12:00 UTC → 2025-10-16 10:00 UTC (4368 bars, ~363 days)
  Entry (first open): 0.552500 | Exit (last close): 2.439300
  Final equity: 441502.26 | P&L: 341502.26 (341.50%)
  Max drawdown: -49.92% | CAGR: 343.91%
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime, timedelta

# ---------------------- USER INPUT ----------------------
LOOKBACK = 40
ATR_PERIOD = 14
RISK_PCT = 0.014             # 1.4% risk per trade
INITIAL_BALANCE = 100000.0   # starting equity for sizing calculations
MAX_HOLD_BARS = 200          # if neither TP/SL hit, close after this many bars

# Configurable Take-Profit in R (risk multiples). Set to None or <=0 to disable TP.
TP_R_MULT = 2.0              # e.g., 2.0 = take profit at 2R; None/<=0 disables TP

# Timeframes to process
TIMEFRAMES = ["2h"]

# Base path pattern for CSV files
CSV_BASE_PATH = '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/xrp_data/binance_XRPUSDT_2h_52w.csv'

# Weekday gating: entries allowed only on these days (in SESSION_TZ).
SESSION_TZ = 'UTC'
SELECTED_DAYS = ['Thu', 'Fri', 'Sat', 'Sun']   # entries allowed only on these days
# ------------------------------------------------------

def load_csv(path):
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    for required in ['timestamp', 'open', 'high', 'low', 'close', 'volume']:
        if required not in cols:
            raise ValueError(f'CSV missing required column: {required} (case-insensitive)')
    df = df.rename(columns={
        cols['timestamp']: 'timestamp',
        cols['open']: 'open',
        cols['high']: 'high',
        cols['low']: 'low',
        cols['close']: 'close',
        cols['volume']: 'volume'
    })
    # Parse as UTC to ensure consistent weekday gating
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

def atr(df, period=14):
    """Simple ATR implementation (SMA of True Range)."""
    high, low, close = df['high'], df['low'], df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()

def generate_signals(df):
    """
    Classic Turtle breakout:
      - LONG when current bar breaks above prior LOOKBACK high.
      - SHORT when current bar breaks below prior LOOKBACK low.
    """
    df['ATR'] = atr(df, ATR_PERIOD)

    # Donchian channel levels (exclude current bar with shift(1))
    df['prev_high'] = df['high'].shift(1).rolling(LOOKBACK).max()
    df['prev_low']  = df['low'].shift(1).rolling(LOOKBACK).min()

    # Breakout conditions
    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['broke_below_prev_low']  = df['low']  < df['prev_low']

    df['long_setup']  = df['broke_above_prev_high']
    df['short_setup'] = df['broke_below_prev_low']

    return df

# ---------- Weekday helpers ----------
DOW_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
DOW_NAME_TO_IDX = {name: idx for idx, name in enumerate(DOW_NAMES)}

def _entry_weekday(ts, tz_name):
    """
    Return weekday as int: Monday=0 ... Sunday=6 for the given timestamp in tz_name.
    """
    if pd.isna(ts):
        return None
    t = pd.to_datetime(ts, utc=True, errors='coerce')
    if t is pd.NaT:
        return None
    try:
        t_local = t.tz_convert(tz_name)
    except Exception:
        t_local = t  # fallback to UTC if tz invalid
    return int(t_local.weekday())

# ---------- Backtest with weekday gating ----------
def backtest(df, allowed_dows=None):
    """
    If allowed_dows is a set of ints in [0..6], ONLY OPEN positions when the entry bar's weekday ∈ allowed_dows
    according to SESSION_TZ. Exits (SL/TP/time) remain active at all times.
    """
    balance = INITIAL_BALANCE
    equity_curve = [balance]
    trades = []
    i, n = 0, len(df)

    while i < n - 1:
        row = df.iloc[i]

        # LONG setup (buy breakout)
        if (not np.isnan(row['prev_low'])) and bool(row.get('long_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            # Weekday gate
            if allowed_dows is not None and len(allowed_dows) > 0:
                ts_entry = df.iloc[entry_idx]['timestamp']
                dow = _entry_weekday(ts_entry, SESSION_TZ)
                if dow is None or dow not in allowed_dows:
                    i += 1
                    continue

            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_low = float(row['low'])
            atr_val = float(row['ATR'])
            sl_price = breakout_low - atr_val  # ATR stop anchored to breakout bar low
            stop_distance = entry_price - sl_price
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            # TP at TP_R_MULT * R if enabled
            tp_price = None
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price + TP_R_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                low_j, high_j = float(df.iloc[j]['low']), float(df.iloc[j]['high'])
                if low_j <= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and high_j >= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + MAX_HOLD_BARS - 1)
                exit_price, exit_type = float(df.iloc[exit_idx]['close']), 'CLOSE'

            pnl = (exit_price - entry_price) * qty
            balance += pnl
            equity_curve.append(balance)

            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'LONG',
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'rr_used': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                'pnl': pnl,
                'balance_after': balance
            })

            i = exit_idx + 1
            continue

        # SHORT setup (sell breakout)
        if (not np.isnan(row['prev_high'])) and bool(row.get('short_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            # Weekday gate
            if allowed_dows is not None and len(allowed_dows) > 0:
                ts_entry = df.iloc[entry_idx]['timestamp']
                dow = _entry_weekday(ts_entry, SESSION_TZ)
                if dow is None or dow not in allowed_dows:
                    i += 1
                    continue

            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_high = float(row['high'])
            atr_val = float(row['ATR'])
            sl_price = breakout_high + atr_val  # ATR stop anchored to breakout bar high
            stop_distance = sl_price - entry_price
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            # TP at TP_R_MULT * R if enabled
            tp_price = None
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price - TP_R_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                low_j, high_j = float(df.iloc[j]['low']), float(df.iloc[j]['high'])
                if high_j >= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and low_j <= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + MAX_HOLD_BARS - 1)
                exit_price, exit_type = float(df.iloc[exit_idx]['close']), 'CLOSE'

            pnl = (entry_price - exit_price) * qty
            balance += pnl
            equity_curve.append(balance)

            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'SHORT',
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'rr_used': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                'pnl': pnl,
                'balance_after': balance
            })

            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity = pd.Series(equity_curve, name="equity")
    return trades_df, equity

# ---------- Performance ----------
def performance(trades_df, equity, quiet=False):
    if trades_df.empty:
        if not quiet:
            print("No trades executed.\n")
        final_eq = float(equity.iloc[-1]) if len(equity) else INITIAL_BALANCE
        return {
            "total": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "gross_profit": 0.0, "gross_loss": 0.0, "net": 0.0,
            "profit_factor": float('nan'), "max_drawdown": float('nan'),
            "final_equity": final_eq
        }

    total = len(trades_df)
    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] <= 0]
    gross_profit = float(wins['pnl'].sum())
    gross_loss   = float(losses['pnl'].sum())
    net          = float(trades_df['pnl'].sum())
    win_rate     = float(len(wins) / total * 100.0) if total > 0 else 0.0
    pf           = float(gross_profit / abs(gross_loss)) if gross_loss < 0 else (float('inf') if gross_profit > 0 else 0.0)

    cum_max = equity.cummax()
    drawdown = (equity - cum_max) / cum_max
    max_dd = float(drawdown.min()) if len(drawdown) else float('nan')
    final_eq = float(equity.iloc[-1])

    if not quiet:
        print(f"  Total trades: {total}")
        print(f"  Wins: {len(wins)}  Losses: {len(losses)}")
        print(f"  Win rate: {win_rate:.2f}%")
        print(f"  Gross profit: {gross_profit:.2f} | Gross loss: {gross_loss:.2f} | Net: {net:.2f}")
        pf_str = 'Infinity' if pf == float('inf') else f"{pf:.3f}"
        print(f"  Profit factor: {pf_str}")
        print(f"  Max drawdown: {max_dd:.2%}")
        print(f"  Final equity: {final_eq:.2f}\n")

    return {
        "total": int(total),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": win_rate,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net": net,
        "profit_factor": pf,
        "max_drawdown": max_dd,
        "final_equity": final_eq
    }

# ---------- Buy & Hold baseline ----------
def buy_and_hold_stats(df, initial_balance=INITIAL_BALANCE):
    """
    Invest 100% of initial_balance at the FIRST bar's OPEN, hold to LAST bar's CLOSE.
    Returns dict with Final equity, P&L %, Max DD, and CAGR over the data period.
    """
    if df.empty or len(df) < 2:
        return {
            "entry_time": None, "exit_time": None,
            "entry_price": float('nan'), "exit_price": float('nan'),
            "final_equity": initial_balance, "net": 0.0, "return_pct": 0.0,
            "max_drawdown": float('nan'), "cagr": float('nan'),
            "n_bars": len(df), "period_days": 0.0
        }

    t0 = pd.to_datetime(df['timestamp'].iloc[0], utc=True)
    t1 = pd.to_datetime(df['timestamp'].iloc[-1], utc=True)
    entry_price = float(df['open'].iloc[0])
    exit_price  = float(df['close'].iloc[-1])

    qty = (initial_balance / entry_price) if entry_price > 0 else 0.0

    # equity series uses first OPEN (entry) then subsequent CLOSEs
    price_series = df['close'].astype(float).copy()
    price_series.iloc[0] = entry_price
    equity_series = qty * price_series

    final_equity = qty * exit_price
    net = final_equity - initial_balance
    ret_pct = (final_equity / initial_balance - 1.0) * 100.0

    cummax = equity_series.cummax()
    dd = (equity_series - cummax) / cummax
    max_dd = float(dd.min())

    years = max((t1 - t0).total_seconds() / (365.25 * 24 * 3600), 1e-9)
    cagr = (final_equity / initial_balance) ** (1.0 / years) - 1.0

    return {
        "entry_time": t0, "exit_time": t1,
        "entry_price": entry_price, "exit_price": exit_price,
        "final_equity": float(final_equity), "net": float(net),
        "return_pct": float(ret_pct), "max_drawdown": max_dd,
        "cagr": cagr, "n_bars": int(len(df)),
        "period_days": float((t1 - t0).days)
    }

def print_buy_and_hold(stats):
    t0 = stats["entry_time"]
    t1 = stats["exit_time"]
    t0s = t0.tz_convert('UTC').strftime('%Y-%m-%d %H:%M %Z') if t0 is not None else "n/a"
    t1s = t1.tz_convert('UTC').strftime('%Y-%m-%d %H:%M %Z') if t1 is not None else "n/a"
    print("=== Buy & Hold baseline ===")
    print(f"  Period: {t0s} → {t1s} ({stats['n_bars']} bars, ~{int(stats['period_days'])} days)")
    print(f"  Entry (first open): {stats['entry_price']:.6f} | Exit (last close): {stats['exit_price']:.6f}")
    print(f"  Final equity: {stats['final_equity']:.2f} | P&L: {stats['net']:.2f} ({stats['return_pct']:.2f}%)")
    print(f"  Max drawdown: {stats['max_drawdown']:.2%} | CAGR: {stats['cagr']:.2%}\n")

# --- Helper to infer a clean symbol label from the path ---
def infer_symbol_from_template(template: str) -> str:
    base = os.path.basename(template)
    m = re.search(r'([A-Z0-9]+(?:USDT|USD|USDC|BTC|ETH))', base)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]

if __name__ == '__main__':
    # Build allowed weekdays set from SELECTED_DAYS
    invalid = [d for d in SELECTED_DAYS if d not in DOW_NAME_TO_IDX]
    if invalid:
        raise ValueError(f"Bad SELECTED_DAYS entries: {invalid}. Valid: {DOW_NAMES}")
    allowed_dows = {DOW_NAME_TO_IDX[d] for d in SELECTED_DAYS}

    print("==== ACTIVE TRADING DAYS (weekday gating) ====")
    print(f"Timezone for weekday calc: {SESSION_TZ}")
    print(f"Days: {', '.join(SELECTED_DAYS)}")
    print("Only entries on these days are allowed; exits are always active.\n")

    for tf in TIMEFRAMES:
        print(f"Processing timeframe: {tf}")
        CSV_PATH = CSV_BASE_PATH.format(tf=tf)  # safe even if {tf} not present
        try:
            df_base = load_csv(CSV_PATH)
        except FileNotFoundError:
            print(f"CSV file for timeframe {tf} not found. Skipping.")
            continue

        df = generate_signals(df_base.copy())
        symbol_label = infer_symbol_from_template(CSV_PATH)

        print(f"=== Running {symbol_label} | timeframe: {tf} ===")
        trades_df, equity = backtest(df, allowed_dows=allowed_dows)

        print("Performance (selected weekdays merged):")
        perf = performance(trades_df, equity, quiet=False)

        # --- Buy & Hold baseline on the same dataset ---
        bh = buy_and_hold_stats(df_base)
        print_buy_and_hold(bh)

    print("\nBacktest complete.")
