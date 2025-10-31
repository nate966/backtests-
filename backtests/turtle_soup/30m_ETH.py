"""
Performance for 30m:
Total trades: 247
Wins: 108, Losses: 139
Win rate: 43.72%
Gross profit: 316195.90 | Gross loss: -214785.71 | Net: 101410.19
Profit factor: 1.472
Max drawdown: -6.74%

LOOKBACK = 30
ATR_PERIOD = 14
RISK_PCT = 0.01
INITIAL_BALANCE = 100000.0
MAX_HOLD_BARS = 200
"""
import pandas as pd
import numpy as np
import math
import os
from datetime import datetime, time

# ---------------------- USER INPUT ----------------------
LOOKBACK = 30
ATR_PERIOD = 14
RISK_PCT = 0.01
INITIAL_BALANCE = 100000.0
MAX_HOLD_BARS = 125

# List of timeframes to process
TIMEFRAMES = ["30m"] #"1m", "5m", "15m", "30m"

# Base path pattern for CSV files
CSV_BASE_PATH = '/eth_data/binance_ETHUSDT_{tf}_52w.csv'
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

    # Ensure datetime is timezone-aware
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df['timestamp'] = df['timestamp'].dt.tz_convert('America/New_York')

    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def atr(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def generate_signals(df):
    df['ATR'] = atr(df, ATR_PERIOD)
    df['prev_high'] = df['high'].shift(1).rolling(LOOKBACK).max()
    df['prev_low'] = df['low'].shift(1).rolling(LOOKBACK).min()

    df['broke_below_prev_low'] = df['low'] < df['prev_low']
    df['closed_above_prev_low'] = df['close'] > df['prev_low']
    df['long_setup'] = df['broke_below_prev_low'] & df['closed_above_prev_low']

    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['closed_below_prev_high'] = df['close'] < df['prev_high']
    df['short_setup'] = df['broke_above_prev_high'] & df['closed_below_prev_high']
    return df


def in_ny_session(ts):
    """Return True if timestamp is between 9:30 AM and 4:00 PM New York time."""
    t = ts.time()
    return time(9, 30) <= t <= time(16, 0)


def backtest(df):
    balance = INITIAL_BALANCE
    equity_curve = [balance]
    trades = []

    i = 0
    n = len(df)

    while i < n - 1:
        row = df.iloc[i]
        if not in_ny_session(row['timestamp']):
            i += 1
            continue

        # LONG setup
        if (not np.isnan(row['prev_low'])) and row.get('long_setup', False):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            if not in_ny_session(df.iloc[entry_idx]['timestamp']):
                i += 1
                continue

            entry_price = df.iloc[entry_idx]['open']
            breakout_low = row['low']
            atr_val = row['ATR']
            sl_price = breakout_low - atr_val
            stop_distance = entry_price - sl_price
            if stop_distance <= 0:
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance
            tp_price = entry_price + 2 * stop_distance

            exit_type = None
            exit_price = None
            exit_idx = None

            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                ts_j = df.iloc[j]['timestamp']
                if not in_ny_session(ts_j):
                    continue

                low_j, high_j = df.iloc[j]['low'], df.iloc[j]['high']
                if low_j <= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if high_j >= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break

            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + MAX_HOLD_BARS - 1)
                exit_price = df.iloc[exit_idx]['close']
                exit_type = 'CLOSE'

            pnl = (exit_price - entry_price) * qty
            balance += pnl
            equity_curve.append(balance)
            trades.append({
                'side': 'LONG',
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'pnl': pnl,
                'balance_after': balance
            })
            i = exit_idx + 1
            continue

        # SHORT setup
        if (not np.isnan(row['prev_high'])) and row.get('short_setup', False):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            if not in_ny_session(df.iloc[entry_idx]['timestamp']):
                i += 1
                continue

            entry_price = df.iloc[entry_idx]['open']
            breakout_high = row['high']
            atr_val = row['ATR']
            sl_price = breakout_high + atr_val
            stop_distance = sl_price - entry_price
            if stop_distance <= 0:
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance
            tp_price = entry_price - 2 * stop_distance

            exit_type = None
            exit_price = None
            exit_idx = None

            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                ts_j = df.iloc[j]['timestamp']
                if not in_ny_session(ts_j):
                    continue

                low_j, high_j = df.iloc[j]['low'], df.iloc[j]['high']
                if high_j >= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if low_j <= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break

            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + MAX_HOLD_BARS - 1)
                exit_price = df.iloc[exit_idx]['close']
                exit_type = 'CLOSE'

            pnl = (entry_price - exit_price) * qty
            balance += pnl
            equity_curve.append(balance)
            trades.append({
                'side': 'SHORT',
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'pnl': pnl,
                'balance_after': balance
            })
            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity = pd.Series(equity_curve)
    return trades_df, equity


def performance(trades_df, equity):
    if trades_df.empty:
        print("No trades executed.")
        return

    total = len(trades_df)
    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] <= 0]
    gross_profit = wins['pnl'].sum()
    gross_loss = losses['pnl'].sum()
    net = trades_df['pnl'].sum()
    win_rate = len(wins) / total * 100 if total > 0 else 0
    pf = (gross_profit / abs(gross_loss)) if gross_loss < 0 else float('inf')

    cum_max = equity.cummax()
    drawdown = (equity - cum_max) / cum_max
    max_dd = drawdown.min()

    print(f"Total trades: {total}")
    print(f"Wins: {len(wins)}, Losses: {len(losses)}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Gross profit: {gross_profit:.2f} | Gross loss: {gross_loss:.2f} | Net: {net:.2f}")
    print(f"Profit factor: {pf:.3f}")
    print(f"Max drawdown: {max_dd:.2%}")


if __name__ == '__main__':
    for tf in TIMEFRAMES:
        print(f"\nProcessing timeframe: {tf}")
        CSV_PATH = CSV_BASE_PATH.format(tf=tf)

        try:
            df = load_csv(CSV_PATH)
        except FileNotFoundError:
            print(f"CSV not found for {tf}, skipping.")
            continue

        df = generate_signals(df)
        trades_df, equity = backtest(df)

        print(f"\nPerformance for {tf}:")
        performance(trades_df, equity)

    print("\nBacktest complete for all timeframes.")
