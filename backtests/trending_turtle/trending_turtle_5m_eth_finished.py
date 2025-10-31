"""
(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_5m_eth_finished.py

=== Running ETHUSDT | timeframe: 5m ===
  Total trades: 2060
  Wins: 527  Losses: 1533
  Win rate: 25.58%
  Gross profit: 420703.41 | Gross loss: -356691.19 | Net: 64012.23
  Profit factor: 1.179
  Max drawdown: -7.92%
  Final equity: 164012.23

----- EXTRA STATS (strategy) -----
Sharpe (daily): 3.283 | Sortino: 6.502 | Ann Vol: 15.65%
CAGR: 64.29% | Calmar: 8.122 | SQN: 2.785
Avg trade: 31.07 | Median: -209.46 | Payoff: 3.431 | Expectancy: 31.07
Avg hold (bars): 33.13 | Median hold (bars): 17
----------------------------------

----- BUY & HOLD (benchmark) -----
Final equity: 155135.69 | Total return: 55.14%
CAGR: 55.37% | Sharpe: 0.951 | Sortino: 1.512 | Ann Vol: 76.53%
Max drawdown: -65.83%
Strategy vs B&H (final equity): 5.72%
----------------------------------

not going to run this one to keep within 10% drawdown, such little risk must be used, not worth it 
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

# ---------------------- USER INPUT ----------------------
RISK_PCT = 0.0017          # fraction of balance risked per trade (example here: 0.25%)
INITIAL_BALANCE = 100000.0

# Core strategy params (single pass; no optimization)
LOOKBACK = 50
ATR_PERIOD = 55
MAX_HOLD_BARS = 100

# Take-profit multiple in R. Example: 5.0 => TP at 5R. Set None / <=0 to disable.
TP_R_MULT = 5.0

# Timeframes to process
TIMEFRAMES = ["5m"]  # add/remove as needed

# CSV path options (each must contain "{tf}")
CSV_BASE_PATHS = [
    '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/eth_data/binance_ETHUSDT_5m_52w.csv'
]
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
    df['timestamp'] = pd.to_datetime(df['timestamp'])  # naive ok
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

def atr(df, period=14):
    """Simple ATR (SMA of True Range)."""
    high, low, close = df['high'], df['low'], df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()

def generate_signals(df, lookback, atr_period):
    """
    Classic Turtle breakout:
      - LONG when current bar breaks above prior lookback high (excluding current)
      - SHORT when current bar breaks below prior lookback low (excluding current)
    """
    df['ATR'] = atr(df, atr_period)
    df['prev_high'] = df['high'].shift(1).rolling(lookback, min_periods=lookback).max()
    df['prev_low']  = df['low'].shift(1).rolling(lookback, min_periods=lookback).min()
    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['broke_below_prev_low']  = df['low']  < df['prev_low']
    df['long_setup']  = df['broke_above_prev_high']
    df['short_setup'] = df['broke_below_prev_low']
    return df

def backtest(df, max_hold_bars, tp_r_mult=None):
    """
    Entries at next-bar OPEN after a signal.
    TP is placed at (entry ± tp_r_mult * R) when tp_r_mult > 0; otherwise disabled.
    """
    balance = INITIAL_BALANCE
    equity_curve = [balance]
    trades = []
    i, n = 0, len(df)

    while i < n - 1:
        row = df.iloc[i]

        # LONG
        if (not np.isnan(row['prev_low'])) and bool(row.get('long_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break
            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_low = float(row['low'])
            atr_val = float(row['ATR'])
            sl_price = breakout_low - atr_val
            stop_distance = entry_price - sl_price
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            tp_price = None
            if tp_r_mult is not None and tp_r_mult > 0:
                tp_price = entry_price + tp_r_mult * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + max_hold_bars)):
                low_j, high_j = float(df.iloc[j]['low']), float(df.iloc[j]['high'])
                if low_j <= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and high_j >= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + max_hold_bars - 1)
                exit_price, exit_type = float(df.iloc[exit_idx]['close']), 'CLOSE'

            pnl = (exit_price - entry_price) * qty
            balance += pnl
            equity_curve.append(balance)
            bars_held = int(exit_idx - entry_idx + 1)
            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'LONG',
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'tp_r_mult': (float(tp_r_mult) if (tp_r_mult is not None and tp_r_mult > 0) else None),
                'qty': float(qty),
                'pnl': float(pnl),
                'bars_held': bars_held,
                'balance_after': float(balance)
            })
            i = exit_idx + 1
            continue

        # SHORT
        if (not np.isnan(row['prev_high'])) and bool(row.get('short_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break
            entry_price = float(df.iloc[entry_idx]['open'])
            breakout_high = float(row['high'])
            atr_val = float(row['ATR'])
            sl_price = breakout_high + atr_val
            stop_distance = sl_price - entry_price
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            qty = risk_amount / stop_distance

            tp_price = None
            if tp_r_mult is not None and tp_r_mult > 0:
                tp_price = entry_price - tp_r_mult * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + max_hold_bars)):
                low_j, high_j = float(df.iloc[j]['low']), float(df.iloc[j]['high'])
                if high_j >= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and low_j <= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + max_hold_bars - 1)
                exit_price, exit_type = float(df.iloc[exit_idx]['close']), 'CLOSE'

            pnl = (entry_price - exit_price) * qty
            balance += pnl
            equity_curve.append(balance)
            bars_held = int(exit_idx - entry_idx + 1)
            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'SHORT',
                'entry_price': entry_price,
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': exit_price,
                'exit_type': exit_type,
                'tp_r_mult': (float(tp_r_mult) if (tp_r_mult is not None and tp_r_mult > 0) else None),
                'qty': float(qty),
                'pnl': float(pnl),
                'bars_held': bars_held,
                'balance_after': float(balance)
            })
            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity = pd.Series(equity_curve, name='equity_legacy')  # trade-close equity
    return trades_df, equity

# ---------- Stats helpers ----------
def _build_equity_timeseries(df, trades_df):
    """Bar-level equity by ffill between trade exits."""
    if df.empty:
        return pd.Series(dtype=float)
    idx = pd.DatetimeIndex(df['timestamp']).unique().sort_values()
    eq = pd.Series(index=idx, dtype=float)
    eq.iloc[0] = INITIAL_BALANCE
    if not trades_df.empty:
        balances = trades_df[['exit_time','balance_after']].dropna().copy()
        balances = balances.drop_duplicates(subset=['exit_time'], keep='last').sort_values('exit_time')
        balances = balances.set_index('exit_time')['balance_after']
        align_idx = balances.index.intersection(eq.index)
        eq.loc[align_idx] = balances.loc[align_idx].values
    return eq.ffill()

def _extra_stats(eq_ts, trades_df):
    """Daily Sharpe/Sortino/vol, CAGR/Calmar, trade-level extras, SQN."""
    out = {}
    if eq_ts is None or eq_ts.empty:
        keys = ['sharpe','sortino','vol_ann','cagr','calmar','avg_trade','median_trade',
                'avg_win','avg_loss','payoff','expectancy','sqn','avg_hold_bars','median_hold_bars','num_trades']
        return {k: float('nan') for k in keys}

    eq_daily = eq_ts.resample('1D').last().ffill()
    rets = eq_daily.pct_change().dropna()
    if rets.empty:
        sharpe = sortino = vol_ann = np.nan
    else:
        mean = rets.mean()
        std = rets.std(ddof=1)
        dstd = rets[rets < 0].std(ddof=1)
        ann = np.sqrt(365)
        sharpe = (mean / std * ann) if std and np.isfinite(std) and std > 0 else np.nan
        sortino = (mean / dstd * ann) if dstd and np.isfinite(dstd) and dstd > 0 else np.nan
        vol_ann = std * ann if std and np.isfinite(std) else np.nan

    # CAGR / Calmar
    start, end = eq_ts.index[0], eq_ts.index[-1]
    years = (end - start).total_seconds() / (365.25 * 24 * 3600)
    cagr = (eq_ts.iloc[-1] / eq_ts.iloc[0]) ** (1/years) - 1 if years > 0 else np.nan
    drawdown = (eq_ts / eq_ts.cummax()) - 1.0
    max_dd = drawdown.min() if not drawdown.empty else np.nan
    calmar = (cagr / abs(max_dd)) if (np.isfinite(cagr) and np.isfinite(max_dd) and max_dd < 0) else np.nan

    # Trade-level
    if trades_df is None or trades_df.empty:
        avg_trade = median_trade = avg_win = avg_loss = payoff = expectancy = np.nan
        sqn = np.nan
        avg_hold_bars = median_hold_bars = np.nan
        ntr = 0
    else:
        pnl = trades_df['pnl']
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        avg_trade = pnl.mean()
        median_trade = pnl.median()
        avg_win = wins.mean() if len(wins) else np.nan
        avg_loss = losses.mean() if len(losses) else np.nan
        payoff = (avg_win / abs(avg_loss)) if (np.isfinite(avg_win) and np.isfinite(avg_loss) and avg_loss < 0) else np.nan
        expectancy = avg_trade
        ntr = len(pnl)
        std_pnl = pnl.std(ddof=1)
        sqn = (pnl.mean() / std_pnl * np.sqrt(ntr)) if (ntr >= 30 and std_pnl and np.isfinite(std_pnl) and std_pnl > 0) else np.nan
        if 'bars_held' in trades_df.columns:
            avg_hold_bars = trades_df['bars_held'].mean()
            median_hold_bars = trades_df['bars_held'].median()
        else:
            avg_hold_bars = median_hold_bars = np.nan

    out.update({
        'sharpe': float(sharpe), 'sortino': float(sortino), 'vol_ann': float(vol_ann),
        'cagr': float(cagr), 'calmar': float(calmar),
        'avg_trade': float(avg_trade), 'median_trade': float(median_trade),
        'avg_win': float(avg_win), 'avg_loss': float(avg_loss),
        'payoff': float(payoff), 'expectancy': float(expectancy),
        'sqn': float(sqn), 'avg_hold_bars': float(avg_hold_bars) if np.isfinite(avg_hold_bars) else np.nan,
        'median_hold_bars': float(median_hold_bars) if np.isfinite(median_hold_bars) else np.nan,
        'num_trades': int(ntr)
    })
    return out

def _buy_and_hold_benchmark(df):
    """Invest INITIAL_BALANCE at first close; hold to end. Daily stats for comparability."""
    if df.empty:
        return {'final_equity': np.nan, 'total_return': np.nan, 'cagr': np.nan,
                'sharpe': np.nan, 'sortino': np.nan, 'vol_ann': np.nan,
                'max_drawdown': np.nan}
    closes = df.set_index('timestamp')['close'].astype(float)
    units = INITIAL_BALANCE / closes.iloc[0]
    eq = (closes * units).rename('bh_equity')
    # daily sampling
    eq_daily = eq.resample('1D').last().ffill()
    rets = eq_daily.pct_change().dropna()
    if rets.empty:
        sharpe = sortino = vol_ann = np.nan
    else:
        mean = rets.mean()
        std = rets.std(ddof=1)
        dstd = rets[rets < 0].std(ddof=1)
        ann = np.sqrt(365)
        sharpe = (mean / std * ann) if std and np.isfinite(std) and std > 0 else np.nan
        sortino = (mean / dstd * ann) if dstd and np.isfinite(dstd) and dstd > 0 else np.nan
        vol_ann = std * ann if std and np.isfinite(std) else np.nan
    years = (eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 24 * 3600)
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1/years) - 1 if years > 0 else np.nan
    dd = (eq / eq.cummax()) - 1.0
    max_dd = dd.min() if not dd.empty else np.nan
    total_return = (eq.iloc[-1] / eq.iloc[0]) - 1.0
    return {
        'final_equity': float(eq.iloc[-1]),
        'total_return': float(total_return),
        'cagr': float(cagr),
        'sharpe': float(sharpe),
        'sortino': float(sortino),
        'vol_ann': float(vol_ann),
        'max_drawdown': float(max_dd)
    }

def performance(trades_df, equity, quiet=False):
    if trades_df.empty:
        if not quiet:
            print("No trades executed.\n")
        final_eq = equity.iloc[-1] if len(equity) else INITIAL_BALANCE
        return {
            "total": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "gross_profit": 0.0, "gross_loss": 0.0, "net": 0.0,
            "profit_factor": float('nan'), "max_drawdown": float('nan'),
            "final_equity": float(final_eq)
        }

    total = len(trades_df)
    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] <= 0]
    gross_profit = wins['pnl'].sum()
    gross_loss = losses['pnl'].sum()
    net = trades_df['pnl'].sum()
    win_rate = (len(wins) / total * 100) if total > 0 else 0.0
    pf = (gross_profit / abs(gross_loss)) if gross_loss < 0 else float('inf')

    # drawdown from legacy equity (trade-close points)
    cum_max = equity.cummax()
    drawdown = (equity - cum_max) / cum_max
    max_dd = drawdown.min()

    if not quiet:
        print(f"  Total trades: {total}")
        print(f"  Wins: {len(wins)}  Losses: {len(losses)}")
        print(f"  Win rate: {win_rate:.2f}%")
        print(f"  Gross profit: {gross_profit:.2f} | Gross loss: {gross_loss:.2f} | Net: {net:.2f}")
        pf_str = 'Infinity' if pf == float('inf') else f"{pf:.3f}"
        print(f"  Profit factor: {pf_str}")
        print(f"  Max drawdown: {max_dd:.2%}")
        print(f"  Final equity: {equity.iloc[-1]:.2f}\n")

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
        "final_equity": float(equity.iloc[-1])
    }

# --- Helper to infer a clean symbol label from a template path ---
def infer_symbol_from_template(template: str) -> str:
    base = os.path.basename(template)
    m = re.search(r'([A-Z0-9]+(?:USDT|USD|USDC|BTC|ETH))', base)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]

if __name__ == '__main__':
    summary_rows = []

    for base in CSV_BASE_PATHS:
        symbol_label = infer_symbol_from_template(base)

        for tf in TIMEFRAMES:
            csv_path = base.format(tf=tf)
            try:
                df_base = load_csv(csv_path)
            except FileNotFoundError:
                print(f"CSV not found -> {csv_path}. Skipping {symbol_label} {tf}.")
                continue
            except Exception as e:
                print(f"Error loading {csv_path}: {e}. Skipping {symbol_label} {tf}.")
                continue

            print(f"\n=== Running {symbol_label} | timeframe: {tf} ===")
            df = df_base.copy()
            df = generate_signals(df, lookback=LOOKBACK, atr_period=ATR_PERIOD)

            trades_df, equity_legacy = backtest(df, max_hold_bars=MAX_HOLD_BARS, tp_r_mult=TP_R_MULT)
            metrics = performance(trades_df, equity_legacy, quiet=False)

            # Build time-indexed equity for richer daily stats
            equity_ts = _build_equity_timeseries(df, trades_df)
            extra = _extra_stats(equity_ts, trades_df)

            # Buy & Hold benchmark (same data window)
            bh = _buy_and_hold_benchmark(df)

            # Print extra stats block
            print("----- EXTRA STATS (strategy) -----")
            print(f"Sharpe (daily): {extra['sharpe']:.3f} | Sortino: {extra['sortino']:.3f} | Ann Vol: {extra['vol_ann']:.2%}")
            print(f"CAGR: {extra['cagr']:.2%} | Calmar: {extra['calmar']:.3f} | SQN: {extra['sqn']:.3f}")
            print(f"Avg trade: {extra['avg_trade']:.2f} | Median: {extra['median_trade']:.2f} | Payoff: {extra['payoff']:.3f} | Expectancy: {extra['expectancy']:.2f}")
            if np.isfinite(extra['avg_hold_bars']) and np.isfinite(extra['median_hold_bars']):
                print(f"Avg hold (bars): {extra['avg_hold_bars']:.2f} | Median hold (bars): {extra['median_hold_bars']:.0f}")
            print("----------------------------------\n")

            # Print buy & hold comparison
            print("----- BUY & HOLD (benchmark) -----")
            print(f"Final equity: {bh['final_equity']:.2f} | Total return: {bh['total_return']*100:.2f}%")
            print(f"CAGR: {bh['cagr']:.2%} | Sharpe: {bh['sharpe']:.3f} | Sortino: {bh['sortino']:.3f} | Ann Vol: {bh['vol_ann']:.2%}")
            print(f"Max drawdown: {bh['max_drawdown']:.2%}")
            # Relative outperformance
            try:
                rel = (metrics['final_equity'] / bh['final_equity'] - 1.0) if np.isfinite(bh['final_equity']) and bh['final_equity'] > 0 else np.nan
                print(f"Strategy vs B&H (final equity): {rel*100:.2f}%")
            except Exception:
                pass
            print("----------------------------------\n")

            # Row for summary table
            row = {
                "symbol": symbol_label,
                "timeframe": tf,
                "lookback": LOOKBACK,
                "atr_period": ATR_PERIOD,
                "max_hold_bars": MAX_HOLD_BARS,
                "tp_r_mult": (TP_R_MULT if (TP_R_MULT is not None and TP_R_MULT > 0) else None),
                **metrics
            }
            dd = row["max_drawdown"]
            row["dd_abs"] = abs(dd) if np.isfinite(dd) else np.inf
            summary_rows.append(row)

    # Consolidated summary (unchanged)
    if not summary_rows:
        print("\nNo results to summarize.")
    else:
        summary_df = pd.DataFrame(summary_rows)
        summary_df["max_drawdown_pct"] = summary_df["max_drawdown"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )
        cols_key = [
            "symbol", "timeframe", "lookback", "atr_period", "max_hold_bars", "tp_r_mult",
            "net", "max_drawdown_pct", "profit_factor", "win_rate",
            "final_equity", "total"
        ]
        overall_sorted = summary_df.sort_values(by=["net", "dd_abs"], ascending=[False, True])
        print("\n===== SUMMARY (ranked by Net desc, then least |DD|) =====")
        print(overall_sorted[cols_key].to_string(index=False))
