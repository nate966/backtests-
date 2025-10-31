"""
XRP 15m Turtle Breakout — Configurable TP Risk/Reward (RR)

• TP_R_MULT controls the take-profit distance in R (risk units).
  - Example: TP_R_MULT = 3.0 -> TP at 3R
  - Set TP_R_MULT <= 0 or None to DISABLE the TP (use only SL/time exit)

Also prints a Buy & Hold benchmark over the same data window.




(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_15m_xrp_finished.py

Processing timeframe: 15m
Performance for 15m:
  Total trades: 537
  Wins: 159  Losses: 378
  Win rate: 29.61%
  Gross profit: 223096.39 | Gross loss: -156580.44 | Net: 66515.95
  Profit factor: 1.425
  Max drawdown: -6.97%
  Final equity: 166515.95

----- BUY & HOLD (benchmark) -----
Final equity: 441782.93 | Total return: 341.78%
CAGR: 344.02% | Sharpe: 1.991 | Sortino: 3.444 | Ann Vol: 99.34%
Max drawdown: -51.05%
Strategy vs B&H (final equity): -62.31%
----------------------------------

Backtest complete.
(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % 


"""

import pandas as pd
import numpy as np
import math
import os
from datetime import datetime

# ---------------------- USER INPUT ----------------------
LOOKBACK = 55
ATR_PERIOD = 14
RISK_PCT = 0.0033                 # 0.3% risk per trade
INITIAL_BALANCE = 100000.0       # starting equity for sizing calculations
MAX_HOLD_BARS = 200              # if neither TP/SL hit, close after this many bars

# Take-profit multiple in R. Example: 2.0 => TP at 2R. <=0 or None disables TP.
TP_R_MULT = 4.0

# List of timeframes to process (CSV path below already points to 15m)
TIMEFRAMES = ["15m"]

# CSV path (adjust to your file)
CSV_BASE_PATH = '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/xrp_data/binance_XRPUSDT_15m_52w.csv'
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
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
    return df

def atr(df, period=14):
    """Simple ATR implementation (SMA of True Range)."""
    high, low, close = df['high'].astype(float), df['low'].astype(float), df['close'].astype(float)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()

def generate_signals(df):
    """
    Classic Turtle breakout:
      - LONG when current bar breaks above prior LOOKBACK high (excl. current).
      - SHORT when current bar breaks below prior LOOKBACK low (excl. current).
    """
    df = df.copy()
    df['ATR'] = atr(df, ATR_PERIOD)

    # Donchian channel levels (exclude current bar with shift(1))
    df['prev_high'] = df['high'].shift(1).rolling(LOOKBACK).max()
    df['prev_low']  = df['low'].shift(1).rolling(LOOKBACK).min()

    # Breakout conditions
    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['broke_below_prev_low']  = df['low']  < df['prev_low']

    # Turtle (trend-following) setups
    df['long_setup']  = df['broke_above_prev_high']
    df['short_setup'] = df['broke_below_prev_low']

    return df

def backtest(df):
    balance = INITIAL_BALANCE
    equity_curve = [balance]
    trades = []
    i, n = 0, len(df)

    while i < n - 1:
        row = df.iloc[i]

        # LONG setup
        if (not np.isnan(row['prev_low'])) and bool(row.get('long_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_low = float(row['low'])
            atr_val = float(row['ATR'])
            sl_price = breakout_low - atr_val       # ATR stop anchored to breakout bar low
            stop_distance = entry_price - sl_price  # this is R
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            # TP at TP_R_MULT * R (if enabled)
            tp_price = None
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price + TP_R_MULT * stop_distance

            exit_type = exit_price = exit_idx = None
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
                'entry_price': float(entry_price),
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': float(exit_price),
                'exit_type': exit_type,
                'tp_r_mult': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                'pnl': float(pnl),
                'balance_after': float(balance)
            })

            i = exit_idx + 1
            continue

        # SHORT setup
        if (not np.isnan(row['prev_high'])) and bool(row.get('short_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_high = float(row['high'])
            atr_val = float(row['ATR'])
            sl_price = breakout_high + atr_val      # ATR stop anchored to breakout bar high
            stop_distance = sl_price - entry_price  # this is R
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            tp_price = None
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price - TP_R_MULT * stop_distance

            exit_type = exit_price = exit_idx = None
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
                'entry_price': float(entry_price),
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': float(exit_price),
                'exit_type': exit_type,
                'tp_r_mult': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                'pnl': float(pnl),
                'balance_after': float(balance)
            })

            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity = pd.Series(equity_curve, name="equity")
    return trades_df, equity

def performance(trades_df, equity, quiet=False):
    """Return dict of stats and optionally print them."""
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
    win_rate     = (len(wins) / total * 100.0) if total > 0 else 0.0
    pf           = (gross_profit / abs(gross_loss)) if gross_loss < 0 else float('inf')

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
        "win_rate": float(win_rate),
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
        "net": float(net),
        "profit_factor": float(pf),
        "max_drawdown": float(max_dd),
        "final_equity": final_eq
    }

# --------- Buy & Hold benchmark ----------
def buy_and_hold_benchmark(df):
    """
    Invest INITIAL_BALANCE at first close; hold to end.
    Returns a dict with final_equity, total_return, CAGR, Sharpe, Sortino, Ann Vol, Max DD.
    """
    if df.empty:
        return {k: float('nan') for k in
                ['final_equity','total_return','cagr','sharpe','sortino','vol_ann','max_drawdown']}

    closes = df.set_index('timestamp')['close'].astype(float)
    closes = closes.sort_index()
    units = INITIAL_BALANCE / closes.iloc[0]
    eq = (closes * units).rename('bh_equity')

    # daily sampling for risk metrics
    eq_daily = eq.resample('1D').last().ffill()
    rets = eq_daily.pct_change().dropna()

    if len(rets) == 0:
        sharpe = sortino = vol_ann = float('nan')
    else:
        mean = rets.mean()
        std = rets.std(ddof=1)
        dstd = rets[rets < 0].std(ddof=1)
        ann = np.sqrt(365)
        sharpe = float(mean / std * ann) if (std and np.isfinite(std) and std > 0) else float('nan')
        sortino = float(mean / dstd * ann) if (dstd and np.isfinite(dstd) and dstd > 0) else float('nan')
        vol_ann = float(std * ann) if (std and np.isfinite(std)) else float('nan')

    years = (eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 24 * 3600)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1/years) - 1) if years > 0 else float('nan')
    dd = (eq / eq.cummax()) - 1.0
    max_dd = float(dd.min()) if not dd.empty else float('nan')
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)

    return {
        'final_equity': float(eq.iloc[-1]),
        'total_return': total_return,
        'cagr': cagr,
        'sharpe': sharpe,
        'sortino': sortino,
        'vol_ann': vol_ann,
        'max_drawdown': max_dd
    }

if __name__ == '__main__':
    for tf in TIMEFRAMES:
        print(f"\nProcessing timeframe: {tf}")
        CSV_PATH = CSV_BASE_PATH  # path already points to 15m file
        try:
            df = load_csv(CSV_PATH)
        except FileNotFoundError:
            print(f"CSV file for timeframe {tf} not found. Skipping.")
            continue
        except Exception as e:
            print(f"Error loading CSV: {e}")
            continue

        df = generate_signals(df)
        trades_df, equity = backtest(df)

        print(f"Performance for {tf}:")
        strat = performance(trades_df, equity, quiet=False)

        # ---- Buy & Hold benchmark over the same window ----
        bh = buy_and_hold_benchmark(df)
        print("----- BUY & HOLD (benchmark) -----")
        print(f"Final equity: {bh['final_equity']:.2f} | Total return: {bh['total_return']*100:.2f}%")
        print(f"CAGR: {bh['cagr']:.2%} | Sharpe: {bh['sharpe']:.3f} | Sortino: {bh['sortino']:.3f} | Ann Vol: {bh['vol_ann']:.2%}")
        print(f"Max drawdown: {bh['max_drawdown']:.2%}")
        try:
            rel = (strat['final_equity'] / bh['final_equity'] - 1.0) if np.isfinite(bh['final_equity']) and bh['final_equity'] > 0 else np.nan
            print(f"Strategy vs B&H (final equity): {rel*100:.2f}%")
        except Exception:
            pass
        print("----------------------------------")

    print("\nBacktest complete.")
