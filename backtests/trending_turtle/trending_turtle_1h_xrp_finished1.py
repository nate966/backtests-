'''
Timezone: UTC
Sessions: 04-16, 20-24
Only entries inside these windows are allowed; exits are always active.

Processing timeframe: 1h
=== Running XRPUSDT | timeframe: 1h ===
  Total trades: 124
  Wins: 44  Losses: 80
  Win rate: 35.48%
  Gross profit: 114053.28 | Gross loss: -59544.17 | Net: 54509.12
  Profit factor: 1.915
  Max drawdown: -5.97%
  Final equity: 154509.12

----- TOTAL STATS (merged <=10% DD sessions) -----
Sharpe (daily): 3.064 | Sortino: 24.947 | Ann Vol: 14.59%
CAGR: 54.75% | Calmar: 9.169
Avg trade PnL: 439.59 | Median: -629.82
Avg win: 2592.12 | Avg loss: -744.30 | Payoff: 3.483
Expectancy (PnL/trade): 439.59 | N trades: 124
---------------------------------------------------

----- BUY & HOLD (benchmark) -----
Final equity: 438014.01 | Total return: 338.01%
CAGR: 340.32% | Sharpe: 1.992 | Sortino: 3.445 | Ann Vol: 99.34%
Max drawdown: -51.05%
Strategy vs B&H (final equity): -64.73%
----------------------------------
'''


import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

# ---------------------- USER INPUT ----------------------
LOOKBACK = 60
ATR_PERIOD = 30
RISK_PCT = 0.0055            # 0.55% risk per trade
INITIAL_BALANCE = 100000.0   # starting equity for sizing calculations
MAX_HOLD_BARS = 200          # if neither TP/SL hit, close after this many bars

# Take-profit R multiple (e.g., 4 = take profit at 4R). Set to None or <=0 to disable.
TP_R_MULT = 4

# Timeframes to process
TIMEFRAMES = ["1h"]

# CSV (fixed 1h file is fine even with format call)
CSV_BASE_PATH = '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/xrp_data/binance_XRPUSDT_1h_52w.csv'

# Session timezone (how to interpret hours-of-day for gating)
SESSION_TZ = 'UTC'

# Keep only sessions with max DD <= 10% from your summary, then merge adjacents:
# Kept raw: 04-08, 08-12, 12-16, 20-24  --> Merged => 04-16, 20-24
SELECTED_SESSIONS_STRINGS = ['04-08', '08-12', '12-16', '20-24']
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
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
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
    """
    Turtle breakout:
      LONG if current high > prior LOOKBACK highs (excluding current).
      SHORT if current low  < prior LOOKBACK lows  (excluding current).
    """
    df['ATR'] = atr(df, ATR_PERIOD)
    df['prev_high'] = df['high'].shift(1).rolling(LOOKBACK).max()
    df['prev_low']  = df['low'].shift(1).rolling(LOOKBACK).min()
    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['broke_below_prev_low']  = df['low']  < df['prev_low']
    df['long_setup']  = df['broke_above_prev_high']
    df['short_setup'] = df['broke_below_prev_low']
    return df

# ---------- Session helpers ----------
def _parse_session_str(s):
    m = re.match(r'^\s*(\d{2})\s*-\s*(\d{2})\s*$', s)
    if not m:
        raise ValueError(f"Bad session string: {s}")
    a, b = int(m.group(1)), int(m.group(2))
    if not (0 <= a <= 24 and 0 <= b <= 24):
        raise ValueError(f"Session hours out of range: {s}")
    return (a % 24, b % 24 if b != 24 else 24)

def _normalize_sessions(session_list):
    """
    Convert possibly wrapping sessions into non-wrapping by splitting wrap.
    e.g., (22, 2) -> [(22, 24), (0, 2)]
    Returns list of (start, end) with 0 <= start < end <= 24
    """
    out = []
    for (a, b) in session_list:
        if a == b:
            return [(0, 24)]  # 00-00 means full day
        if a < b:
            out.append((a, b))
        else:
            out.append((a, 24))
            out.append((0, b))
    return out

def _merge_intervals(intervals):
    if not intervals:
        return []
    iv = sorted(intervals, key=lambda x: x[0])
    merged = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= merged[-1][1]:  # overlap or touch
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]

def _merge_sessions(session_list):
    """
    Merge on a 24h clock. May return a wrap session like (22, 2).
    """
    norm = _normalize_sessions(session_list)
    merged = _merge_intervals(norm)
    # Circular join: (x,24) + (0,y) -> (x,y)
    if merged and merged[0][0] == 0 and merged[-1][1] == 24 and len(merged) > 1:
        wrap = (merged[-1][0], merged[0][1])
        merged = [wrap] + merged[1:-1]
    return merged

def _session_label(h0, h1):
    end = 24 if h1 == 24 else h1
    return f"{h0:02d}-{end:02d}"

def _is_in_session(ts, start_hour, end_hour, tz_name):
    """
    True if timestamp (ts) local hour ∈ [start_hour, end_hour) in tz_name.
    Handles wrap (e.g., 22->02).
    """
    if pd.isna(ts):
        return False
    t = pd.to_datetime(ts, utc=True, errors='coerce')
    if t is pd.NaT:
        return False
    try:
        t_local = t.tz_convert(tz_name)
    except Exception:
        t_local = t
    h = t_local.hour
    if start_hour <= end_hour:
        return start_hour <= h < end_hour
    else:
        return (h >= start_hour) or (h < end_hour)

def _is_in_any_session(ts, merged_sessions, tz_name):
    if not merged_sessions:
        return True
    for h0, h1 in merged_sessions:
        if _is_in_session(ts, h0, h1, tz_name):
            return True
    return False

def _labels_from_merged_sessions(merged):
    return ', '.join(_session_label(a, b) for (a, b) in merged)

# ---------- Backtest (with session gating) ----------
def backtest(df, merged_sessions=None):
    """
    Only OPEN new positions when the entry bar's local hour is inside ANY merged session.
    Exits (SL/TP/time) remain active at all times.
    """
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

            if merged_sessions is not None:
                ts_entry = df.iloc[entry_idx]['timestamp']
                if not _is_in_any_session(ts_entry, merged_sessions, SESSION_TZ):
                    i += 1
                    continue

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
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price + TP_R_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                low_j  = float(df.iloc[j]['low'])
                high_j = float(df.iloc[j]['high'])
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
                'rr_used': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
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

            if merged_sessions is not None:
                ts_entry = df.iloc[entry_idx]['timestamp']
                if not _is_in_any_session(ts_entry, merged_sessions, SESSION_TZ):
                    i += 1
                    continue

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
            if TP_R_MULT is not None and TP_R_MULT > 0:
                tp_price = entry_price - TP_R_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + MAX_HOLD_BARS)):
                low_j  = float(df.iloc[j]['low'])
                high_j = float(df.iloc[j]['high'])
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
                'rr_used': float(TP_R_MULT) if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                'pnl': float(pnl),
                'balance_after': float(balance)
            })
            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity_legacy = pd.Series(equity_curve, name="equity_legacy")
    return trades_df, equity_legacy

# ---------- Extra stats (daily Sharpe/Sortino/etc.) ----------
def _build_equity_timeseries(df, trades_df):
    if df.empty:
        return pd.Series(dtype=float)

    idx = pd.DatetimeIndex(df['timestamp']).unique().sort_values()
    eq = pd.Series(index=idx, dtype=float)
    eq.iloc[0] = INITIAL_BALANCE

    if not trades_df.empty:
        balances = trades_df[['exit_time', 'balance_after']].dropna().sort_values('exit_time')
        balances = balances.drop_duplicates(subset=['exit_time'], keep='last').set_index('exit_time')['balance_after']
        common = balances.index.intersection(eq.index)
        eq.loc[common] = balances.loc[common].values

    return eq.ffill()

def _extra_stats(eq_ts, trades_df):
    out = {}
    if eq_ts is None or eq_ts.empty:
        keys = ['sharpe', 'sortino', 'vol_ann', 'cagr', 'calmar',
                'avg_trade', 'median_trade', 'avg_win', 'avg_loss',
                'payoff', 'expectancy', 'num_trades']
        return {k: float('nan') for k in keys}

    eq_daily = eq_ts.resample('1D').last().ffill()
    rets = eq_daily.pct_change().dropna()

    if rets.empty:
        sharpe = sortino = vol_ann = float('nan')
    else:
        mean = rets.mean()
        std = rets.std(ddof=1)
        dstd = rets[rets < 0].std(ddof=1) if (rets < 0).any() else np.nan
        ann = np.sqrt(365)
        sharpe = (mean / std * ann) if (std and np.isfinite(std) and std > 0) else float('nan')
        sortino = (mean / dstd * ann) if (dstd and np.isfinite(dstd) and dstd > 0) else float('nan')
        vol_ann = std * ann if (std and np.isfinite(std)) else float('nan')

    start, end = eq_ts.index[0], eq_ts.index[-1]
    years = (end - start).total_seconds() / (365.25 * 24 * 3600)
    cagr = (eq_ts.iloc[-1] / eq_ts.iloc[0]) ** (1 / years) - 1 if years > 0 else float('nan')

    cummax = eq_ts.cummax()
    dd = (eq_ts - cummax) / cummax
    max_dd = dd.min() if not dd.empty else float('nan')
    calmar = (cagr / abs(max_dd)) if (max_dd is not None and np.isfinite(max_dd) and max_dd < 0) else float('nan')

    if trades_df is None or trades_df.empty:
        avg_trade = median_trade = avg_win = avg_loss = payoff = expectancy = float('nan')
        num_trades = 0
    else:
        pnl = trades_df['pnl']
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        avg_trade = pnl.mean() if len(pnl) else float('nan')
        median_trade = pnl.median() if len(pnl) else float('nan')
        avg_win = wins.mean() if len(wins) else float('nan')
        avg_loss = losses.mean() if len(losses) else float('nan')
        payoff = (avg_win / abs(avg_loss)) if (np.isfinite(avg_win) and np.isfinite(avg_loss) and avg_loss < 0) else float('nan')
        expectancy = avg_trade
        num_trades = int(len(pnl))

    out.update({
        'sharpe': float(sharpe), 'sortino': float(sortino), 'vol_ann': float(vol_ann),
        'cagr': float(cagr), 'calmar': float(calmar),
        'avg_trade': float(avg_trade), 'median_trade': float(median_trade),
        'avg_win': float(avg_win), 'avg_loss': float(avg_loss),
        'payoff': float(payoff), 'expectancy': float(expectancy),
        'num_trades': num_trades
    })
    return out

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
    Returns: final_equity, total_return, CAGR, Sharpe, Sortino, Ann Vol, Max DD.
    """
    if df.empty:
        return {k: float('nan') for k in
                ['final_equity','total_return','cagr','sharpe','sortino','vol_ann','max_drawdown']}

    closes = df.set_index('timestamp')['close'].astype(float).sort_index()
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
        sharpe  = float(mean / std * ann)   if (std and np.isfinite(std) and std > 0) else float('nan')
        sortino = float(mean / dstd * ann)  if (dstd and np.isfinite(dstd) and dstd > 0) else float('nan')
        vol_ann = float(std * ann)          if (std and np.isfinite(std)) else float('nan')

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

# --- Helper to infer a clean symbol label from the path ---
def infer_symbol_from_template(template: str) -> str:
    base = os.path.basename(template)
    m = re.search(r'([A-Z0-9]+(?:USDT|USD|USDC|BTC|ETH))', base)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]

if __name__ == '__main__':
    # Parse + merge the retained sessions (<=10% DD): ['04-08','08-12','12-16','20-24'] -> ['04-16','20-24']
    raw_sessions = [_parse_session_str(s) for s in SELECTED_SESSIONS_STRINGS]
    merged_sessions = _merge_sessions(raw_sessions)
    merged_text = _labels_from_merged_sessions(merged_sessions)

    print("==== ACTIVE TRADING SESSIONS (merged, DD≤10%) ====")
    print(f"Timezone: {SESSION_TZ}")
    print(f"Sessions: {merged_text}")
    print("Only entries inside these windows are allowed; exits are always active.\n")

    summary_rows = []

    for tf in TIMEFRAMES:
        print(f"Processing timeframe: {tf}")
        CSV_PATH = CSV_BASE_PATH.format(tf=tf)  # works even if {tf} not in the string

        try:
            df_base = load_csv(CSV_PATH)
        except FileNotFoundError:
            print(f"CSV file for timeframe {tf} not found. Skipping.")
            continue

        df = generate_signals(df_base.copy())
        symbol_label = infer_symbol_from_template(CSV_PATH)

        print(f"=== Running {symbol_label} | timeframe: {tf} ===")
        trades_df, equity_legacy = backtest(df, merged_sessions=merged_sessions)

        # Strategy performance
        metrics = performance(trades_df, equity_legacy, quiet=False)

        # Daily stats from bar-level equity
        equity_ts = _build_equity_timeseries(df, trades_df)
        extra = _extra_stats(equity_ts, trades_df)

        # Enhanced totals
        print("----- TOTAL STATS (merged <=10% DD sessions) -----")
        print(f"Sharpe (daily): {extra['sharpe']:.3f} | Sortino: {extra['sortino']:.3f} | Ann Vol: {extra['vol_ann']:.2%}")
        print(f"CAGR: {extra['cagr']:.2%} | Calmar: {extra['calmar']:.3f}")
        print(f"Avg trade PnL: {extra['avg_trade']:.2f} | Median: {extra['median_trade']:.2f}")
        print(f"Avg win: {extra['avg_win']:.2f} | Avg loss: {extra['avg_loss']:.2f} | Payoff: {extra['payoff']:.3f}")
        print(f"Expectancy (PnL/trade): {extra['expectancy']:.2f} | N trades: {extra['num_trades']}")
        print("---------------------------------------------------\n")

        # ---- Buy & Hold benchmark over same window ----
        bh = buy_and_hold_benchmark(df_base)
        print("----- BUY & HOLD (benchmark) -----")
        print(f"Final equity: {bh['final_equity']:.2f} | Total return: {bh['total_return']*100:.2f}%")
        print(f"CAGR: {bh['cagr']:.2%} | Sharpe: {bh['sharpe']:.3f} | Sortino: {bh['sortino']:.3f} | Ann Vol: {bh['vol_ann']:.2%}")
        print(f"Max drawdown: {bh['max_drawdown']:.2%}")
        try:
            rel = (metrics['final_equity'] / bh['final_equity'] - 1.0) if np.isfinite(bh['final_equity']) and bh['final_equity'] > 0 else np.nan
            print(f"Strategy vs B&H (final equity): {rel*100:.2f}%")
        except Exception:
            pass
        print("----------------------------------\n")

        # Collect for summary
        row = {
            "symbol": symbol_label,
            "timeframe": tf,
            "sessions": merged_text,
            "session_tz": SESSION_TZ,
            "lookback": LOOKBACK,
            "atr_period": ATR_PERIOD,
            "max_hold_bars": MAX_HOLD_BARS,
            "tp_r_mult": TP_R_MULT,
            **metrics,
            **{f"extra_{k}": v for k, v in extra.items()}
        }
        dd = row["max_drawdown"]
        row["dd_abs"] = abs(dd) if np.isfinite(dd) else np.inf
        summary_rows.append(row)

    # Summary
    if not summary_rows:
        print("\nNo results to summarize.")
    else:
        summary_df = pd.DataFrame(summary_rows)
        summary_df["max_drawdown_pct"] = summary_df["max_drawdown"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )
        cols_key = [
            "symbol", "timeframe", "sessions", "session_tz",
            "lookback", "atr_period", "max_hold_bars", "tp_r_mult",
            "net", "max_drawdown_pct", "profit_factor", "win_rate",
            "final_equity", "total",
            "extra_sharpe", "extra_sortino", "extra_vol_ann", "extra_cagr", "extra_calmar"
        ]
        overall_sorted = summary_df.sort_values(by=["net", "dd_abs"], ascending=[False, True])
        print("\n===== SUMMARY (merged <=10% DD sessions; ranked by Net desc, then least |DD|) =====")
        print(overall_sorted[cols_key].to_string(index=False))
