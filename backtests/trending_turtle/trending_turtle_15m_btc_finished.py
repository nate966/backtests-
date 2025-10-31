"""
BTC 15m Turtle Breakout — Positive-ROI Sessions (merged) × Allowed Weekdays + Configurable TP (RR)

What this does
--------------
• Entries are allowed only when BOTH are true:
    1) Local hour is inside the merged positive-ROI session windows (UTC): 02–08, 10–12, 22–24
    2) Local weekday is one of: Thu, Sun, Mon, Fri, Tue
• Exits (SL/TP/time) remain active 24/7 (open trades can play out after windows close).
• TP_R_MULT controls take-profit in R (≤0 or None disables TP).

Also prints a Buy & Hold benchmark over the same data window.





(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_15m_btc_finished.py
==== ACTIVE ENTRY FILTERS ====
Timezone: UTC
Sessions (merged): 02-08, 10-12, 22-24
Allowed weekdays: Thu, Sun, Mon, Fri, Tue
Only entries inside these hours AND on these days are allowed; exits always active.


=== Running BTCUSDT | timeframe: 15m ===
  Total trades: 428
  Wins: 174  Losses: 254
  Win rate: 40.65%
  Gross profit: 213370.16 | Gross loss: -160112.42 | Net: 53257.74
  Profit factor: 1.333
  Max drawdown: -5.78%
  Final equity: 153257.74

----- BUY & HOLD (benchmark) -----
Final equity: 163811.41 | Total return: 63.81%
CAGR: 64.09% | Sharpe: 1.347 | Sortino: 2.082 | Ann Vol: 44.23%
Max drawdown: -31.46%
Strategy vs B&H (final equity): -6.44%
----------------------------------

"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

# ---------------------- USER INPUT ----------------------
RISK_PCT = 0.005            # 1% risk per trade
INITIAL_BALANCE = 100000.0

# Core strategy params
LOOKBACK = 40
ATR_PERIOD = 20
MAX_HOLD_BARS = 100

# Take-profit multiple in R. Example: 2.0 => TP at 2R. <=0 or None disables TP.
TP_R_MULT = 2.0

# Timeframes to process
TIMEFRAMES = ["15m"]

# CSV path options (each must contain "{tf}")
CSV_BASE_PATHS = [
    '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/btc_data/BTCUSDT-15m-52wks_data.csv'
]

# Session timezone for interpreting hours-of-day gates and weekdays
SESSION_TZ = 'UTC'

# === Use only POSITIVE-ROI windows from your sweep and merge adjacents ===
# Raw positive windows (UTC): 02-04, 04-06, 06-08, 10-12, 22-24  -> merged => 02-08, 10-12, 22-24
SELECTED_SESSIONS_STRINGS = ['02-04', '04-06', '06-08', '10-12', '22-24']

# === Allow entries only on these weekdays (Mon=0..Sun=6) ===
# From your weekday summary (positive ROI): Thu, Sun, Mon, Fri, Tue
ALLOWED_WEEKDAYS_STRINGS = ['Thu', 'Sun', 'Mon', 'Fri', 'Tue']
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
    """Simple ATR implementation (SMA of True Range)."""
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
      - LONG when current bar breaks above prior lookback high (excl. current).
      - SHORT when current bar breaks below prior lookback low (excl. current).
    """
    df['ATR'] = atr(df, atr_period)
    df['prev_high'] = df['high'].shift(1).rolling(lookback).max()
    df['prev_low']  = df['low'].shift(1).rolling(lookback).min()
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
    """Split wrap-around sessions into non-wrapping intervals."""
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
    """Merge on a 24h clock; may return a wrap session like (22, 2)."""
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
    """True if timestamp's local hour ∈ [start_hour, end_hour) in tz_name (handles wrap)."""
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

# ---------- Weekday helpers ----------
DOW_MAP = {'mon':0, 'tue':1, 'wed':2, 'thu':3, 'fri':4, 'sat':5, 'sun':6}
def _parse_allowed_weekdays(day_list):
    out = set()
    for s in day_list or []:
        k = s.strip().lower()[:3]
        if k not in DOW_MAP:
            raise ValueError(f"Bad weekday '{s}'. Use Mon..Sun.")
        out.add(DOW_MAP[k])
    return out

def _is_allowed_weekday(ts, allowed_dow_set, tz_name):
    if not allowed_dow_set:
        return True
    t = pd.to_datetime(ts, utc=True, errors='coerce')
    if t is pd.NaT:
        return False
    try:
        t_local = t.tz_convert(tz_name)
    except Exception:
        t_local = t
    return t_local.weekday() in allowed_dow_set

# ---------- Buy & Hold benchmark ----------
def _buy_and_hold_benchmark(df):
    """
    Invest INITIAL_BALANCE at first close; hold to end.
    Returns final_equity, total_return, CAGR, Sharpe, Sortino, annualized vol, max drawdown.
    """
    if df.empty:
        return {'final_equity': np.nan, 'total_return': np.nan, 'cagr': np.nan,
                'sharpe': np.nan, 'sortino': np.nan, 'vol_ann': np.nan, 'max_drawdown': np.nan}

    closes = df.set_index('timestamp')['close'].astype(float)
    units = INITIAL_BALANCE / closes.iloc[0]
    eq = (closes * units).rename('bh_equity')

    # daily sampling for risk metrics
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

# ---------- Backtest (entries gated by sessions AND weekdays; exits always active) ----------
def backtest(df, max_hold_bars, merged_sessions=None, allowed_dow=None):
    """
    Only OPEN new positions when BOTH conditions hold for the entry bar:
      1) Local hour ∈ any merged session
      2) Local weekday ∈ allowed_dow (if provided; Mon=0..Sun=6)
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

            ts_entry = df.iloc[entry_idx]['timestamp']
            if merged_sessions is not None and not _is_in_any_session(ts_entry, merged_sessions, SESSION_TZ):
                i += 1
                continue
            if allowed_dow is not None and not _is_allowed_weekday(ts_entry, allowed_dow, SESSION_TZ):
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

            ts_entry = df.iloc[entry_idx]['timestamp']
            if merged_sessions is not None and not _is_in_any_session(ts_entry, merged_sessions, SESSION_TZ):
                i += 1
                continue
            if allowed_dow is not None and not _is_allowed_weekday(ts_entry, allowed_dow, SESSION_TZ):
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

# --- Helper to infer a clean symbol label from a template path ---
def infer_symbol_from_template(template: str) -> str:
    base = os.path.basename(template)
    m = re.search(r'([A-Z0-9]+(?:USDT|USD|USDC|BTC|ETH))', base)
    if m:
        return m.group(1)
    return os.path.splitext(base)[0]

if __name__ == '__main__':
    # Parse + merge the positive-ROI sessions
    raw_sessions = [_parse_session_str(s) for s in SELECTED_SESSIONS_STRINGS]
    merged_sessions = _merge_sessions(raw_sessions)
    merged_text = _labels_from_merged_sessions(merged_sessions)

    # Parse allowed weekdays
    allowed_dow = _parse_allowed_weekdays(ALLOWED_WEEKDAYS_STRINGS)
    allowed_dow_text = ', '.join(ALLOWED_WEEKDAYS_STRINGS)

    print("==== ACTIVE ENTRY FILTERS ====")
    print(f"Timezone: {SESSION_TZ}")
    print(f"Sessions (merged): {merged_text}")
    print(f"Allowed weekdays: {allowed_dow_text}")
    print("Only entries inside these hours AND on these days are allowed; exits always active.\n")

    summary_rows = []

    # Loop all coins/templates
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
            df = generate_signals(df_base.copy(), lookback=LOOKBACK, atr_period=ATR_PERIOD)

            trades_df, equity = backtest(
                df,
                max_hold_bars=MAX_HOLD_BARS,
                merged_sessions=merged_sessions,
                allowed_dow=allowed_dow
            )
            metrics = performance(trades_df, equity, quiet=False)

            # ---- Buy & Hold benchmark ----
            bh = _buy_and_hold_benchmark(df)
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

            row = {
                "symbol": symbol_label,
                "timeframe": tf,
                "sessions": merged_text,
                "session_tz": SESSION_TZ,
                "allowed_weekdays": allowed_dow_text,
                "lookback": LOOKBACK,
                "atr_period": ATR_PERIOD,
                "max_hold_bars": MAX_HOLD_BARS,
                "tp_r_mult": TP_R_MULT if (TP_R_MULT is not None and TP_R_MULT > 0) else None,
                **metrics
            }
            dd = row["max_drawdown"]
            row["dd_abs"] = abs(dd) if np.isfinite(dd) else np.inf
            summary_rows.append(row)

    # Print a consolidated summary (usually one row here)
    if not summary_rows:
        print("\nNo results to summarize.")
    else:
        summary_df = pd.DataFrame(summary_rows)
        summary_df["max_drawdown_pct"] = summary_df["max_drawdown"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )

        cols_key = [
            "symbol", "timeframe", "sessions", "allowed_weekdays", "session_tz",
            "lookback", "atr_period", "max_hold_bars", "tp_r_mult",
            "net", "max_drawdown_pct", "profit_factor", "win_rate",
            "final_equity", "total"
        ]

        overall_sorted = summary_df.sort_values(by=["net", "dd_abs"], ascending=[False, True])
        print("\n===== SUMMARY (ALLOWED WEEKDAYS × merged sessions; ranked by Net desc, then least |DD|) =====")
        print(overall_sorted[cols_key].to_string(index=False))
