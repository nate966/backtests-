"""
TURTLE-STYLE BREAKOUT STRATEGY 1M BNB (SESSION-GATED) — REFERENCE 

What it does
------------
• Donchian breakout entries:
  - LONG when current bar’s high > max(high) of the previous LOOKBACK bars (excluding current).
  - SHORT when current bar’s low  < min(low)  of the previous LOOKBACK bars (excluding current).

• Risk-based position sizing:
  - ATR-based stop is anchored to the breakout bar:
      * Long:  SL = breakout_low  - ATR
      * Short: SL = breakout_high + ATR
  - Stop distance R = |entry_price - SL|.
  - Quantity: qty = (balance * RISK_PCT) / R, then capped by affordability MAX_NOTIONAL_PCT.

• Take-profit (optional):
  - If TP_MULT > 0, take profit at entry ± TP_MULT * R (TP disabled if TP_MULT <= 0).
  - Time-based exit: if neither SL nor TP hit within MAX_HOLD_BARS, close at that bar’s close.

• Trades only during selected sessions (hour-of-day) in SESSION_TZ:
  - Provide sessions as strings "HH-HH" (e.g., "00-02", "02-04", "06-08"...).
  - Adjacent or overlapping windows are MERGED automatically, including wrap-around (e.g., "22-02").
  - **Entry gating only**: new positions open only if the entry bar’s local hour ∈ merged sessions.
    Exits (SL/TP/time) are always processed at all hours.

• Execution realism:
  - Optional SLIPPAGE_BPS per side and FEE_RATE per side are applied symmetrically on entry/exit.
  - Affordability cap: notional ≤ balance * MAX_NOTIONAL_PCT.

• Reporting:
  - Standard trade stats per run: trades, win rate, gross P/L, net, profit factor, max drawdown, final equity.
  - “TOTAL STATS” (merged sessions): daily Sharpe, Sortino, annualized volatility, CAGR, Calmar,
    average/median trade, average win/loss, payoff, expectancy.
  - Equity for daily stats is reconstructed at bar-level by forward-filling balances between trade exits.

Key Parameters
--------------
LOOKBACK        : Donchian channel lookback (bars).
ATR_PERIOD      : ATR smoothing period for stop sizing.
RISK_PCT        : Fraction of current balance risked per trade (e.g., 0.01 = 1%).
TP_MULT         : Take-profit multiple in R units (e.g., 3.0 => TP at 3R). Set ≤ 0 to disable TP.
MAX_HOLD_BARS   : Maximum bars to hold if SL/TP not hit.
MAX_NOTIONAL_PCT: Max fraction of balance allowed as position notional (e.g., 1.0 = all-in).
FEE_RATE        : Per-side fee rate (e.g., 0.0006 = 6 bps).
SLIPPAGE_BPS    : Per-side slippage in basis points (e.g., 2 = 0.02%).
SESSION_TZ      : Timezone used to interpret session hours (e.g., "UTC" or "Australia/Melbourne").
SELECTED_SESSIONS_STRINGS:
                 List of "HH-HH" strings; they are parsed and merged (e.g., ["00-02","02-04","06-08","08-10","14-16","20-22"]
                 merges to "00-04, 06-10, 14-16, 20-22" in SESSION_TZ).

Data Requirements
-----------------
CSV must include columns (case-insensitive): timestamp, open, high, low, close, volume.
Timestamps may be ISO strings or epochs; they are parsed to UTC and sorted ascending.

Notes / Tips
------------
• To test different hours, edit SELECTED_SESSIONS_STRINGS; merging is automatic.
• If you want “no TP, let winners run,” set TP_MULT = 0 or negative.
• Validate any session or parameter change with out-of-sample tests and fee/slippage ON.
• For non-UTC session logic, set SESSION_TZ to your local market timezone.

Disclaimer
----------
This backtest is simplified (no partial fills, latency, or funding/borrow costs). Results are hypothetical.
Use walk-forward validation and robust risk controls before deploying to live trading.


(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_1m_bnb_finished1.py
==== ACTIVE TRADING SESSIONS (merged) ====
Timezone: UTC
Sessions: 00-04, 06-10, 14-16, 20-22
Only entries inside these windows are allowed; exits are always active.


=== Running BNBUSDT | timeframe: 1m ===
  Total trades: 12704
  Wins: 3850  Losses: 8854
  Win rate: 30.31%
  Gross profit: 5119701.88 | Gross loss: -4235643.68 | Net: 884058.20
  Profit factor: 1.209
  Max drawdown: -9.82%
  Final equity: 984058.20

----- TOTAL STATS (merged sessions) -----
Sharpe (daily): 6.415 | Sortino: 14.988 | Ann Vol: 36.91%
CAGR: 891.75% | Calmar: 90.811
Avg trade PnL: 69.59 | Median: -200.66
Avg win: 1329.79 | Avg loss: -478.39 | Payoff: 2.780
Expectancy (PnL/trade): 69.59 | N trades: 12704
Strategy % gain: 884.06%

-----------------------------------------
----- BUY & HOLD (baseline) -----
Return: 98.48% | Final equity: 198484.44
CAGR: 98.95% | Max DD: -36.33%
---------------------------------







.14% risk (below 6.84% max DD)
(backtesting) nathan@Nathans-MacBook-Air trending_turtle*** % /opt/anaconda3/envs/backtesting/bin/python /Users/nathan/Documents/Quant/backtesting_env/bac
ktesting/trending_turtle***/trending_turtle_1m_bnb_finished1.py
==== ACTIVE TRADING SESSIONS (merged) ====
Timezone: UTC
Sessions: 00-04, 06-10, 14-16, 20-22
Only entries inside these windows are allowed; exits are always active.


=== Running BNBUSDT | timeframe: 1m ===
  Total trades: 12704
  Wins: 3850  Losses: 8854
  Win rate: 30.31%
  Gross profit: 2121212.02 | Gross loss: -1826936.03 | Net: 294275.99
  Profit factor: 1.161
  Max drawdown: -6.84%
  Final equity: 394275.99

----- TOTAL STATS (merged sessions) -----
Sharpe (daily): 6.864 | Sortino: 14.121 | Ann Vol: 20.38%
CAGR: 296.12% | Calmar: 43.310
Avg trade PnL: 23.16 | Median: -138.69
Avg win: 550.96 | Avg loss: -206.34 | Payoff: 2.670
Expectancy (PnL/trade): 23.16 | N trades: 12704
Strategy % gain: 294.28%

-----------------------------------------
----- BUY & HOLD (baseline) -----
Return: 98.48% | Final equity: 198484.44
CAGR: 98.95% | Max DD: -36.33%
---------------------------------
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime

# ---------------------- USER INPUT ----------------------
RISK_PCT = 0.0014          # 0.14(%DD) - 1% risk per trade
INITIAL_BALANCE = 100000.0

# Core strategy params (single pass; no optimization)
LOOKBACK = 12
ATR_PERIOD = 24
MAX_HOLD_BARS = 65

# Take-profit multiple (RR). Example: 2.0 = take profit at 2R. Set <= 0 to disable TP.
TP_MULT = 3.0

# Timeframes to process
TIMEFRAMES = ["1m"]

# CSV path options (each must contain "{tf}" ideally; a fixed path without {tf} is fine too)
CSV_BASE_PATHS = [
    '/Users/nathan/Documents/Quant/backtesting_env/backtesting/trending_turtle***/bnb_data/binance_BNBUSDT_1m_52w.csv'
]

# --- Execution realism controls ---
MAX_NOTIONAL_PCT = 1.00   # cap position notional to ≤ this fraction of balance (1.0 = all-in)
FEE_RATE = 0.0            # set e.g. 0.0006 (0.06%) per side
SLIPPAGE_BPS = 0          # basis points of slippage per side (e.g. 2 = 0.02%)

# --- Session filtering (only trade during these hours) ---
# Provide your chosen sessions (HH-HH) in SESSION_TZ; overlapping/adjacent will be merged.
SESSION_TZ = 'UTC'  # change to 'Australia/Melbourne' if you want local clock sessions
SELECTED_SESSIONS_STRINGS = [
    '00-02', '02-04', '06-08', '08-10', '14-16', '20-22'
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

    # Robust datetime parsing (handles ISO or numeric epochs)
    ts = df['timestamp']
    if np.issubdtype(ts.dtype, np.number):
        unit = 'ms' if ts.abs().median() > 1e11 else 's'
        df['timestamp'] = pd.to_datetime(ts, unit=unit, utc=True)
    else:
        df['timestamp'] = pd.to_datetime(ts, utc=True, errors='coerce')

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
      - LONG when current bar breaks above prior lookback high.
      - SHORT when current bar breaks below prior lookback low.
    """
    df['ATR'] = atr(df, atr_period)
    # prior window excludes the current bar via shift(1)
    df['prev_high'] = df['high'].shift(1).rolling(lookback, min_periods=lookback).max()
    df['prev_low']  = df['low'].shift(1).rolling(lookback, min_periods=lookback).min()
    df['broke_above_prev_high'] = df['high'] > df['prev_high']
    df['broke_below_prev_low']  = df['low']  < df['prev_low']
    df['long_setup']  = df['broke_above_prev_high']
    df['short_setup'] = df['broke_below_prev_low']
    return df

def _apply_fees_and_slippage(entry_price, exit_price, qty, side):
    """Apply fees and slippage symmetrically."""
    if SLIPPAGE_BPS and SLIPPAGE_BPS > 0:
        slip = SLIPPAGE_BPS / 10000.0
        if side == 'LONG':
            entry_price = entry_price * (1 + slip)
            exit_price  = exit_price  * (1 - slip)
        else:  # SHORT
            entry_price = entry_price * (1 - slip)
            exit_price  = exit_price  * (1 + slip)

    gross = (exit_price - entry_price) * qty if side == 'LONG' else (entry_price - exit_price) * qty
    fees = 0.0
    if FEE_RATE and FEE_RATE > 0:
        fees = (entry_price * abs(qty) * FEE_RATE) + (exit_price * abs(qty) * FEE_RATE)
    return gross - fees

def _cap_qty_by_affordability(balance, entry_price, raw_qty):
    """Cannot buy/sell more notional than allowed by balance * MAX_NOTIONAL_PCT."""
    max_notional = balance * MAX_NOTIONAL_PCT
    max_affordable_qty = max_notional / entry_price if entry_price > 0 else 0.0
    return np.sign(raw_qty) * min(abs(raw_qty), max_affordable_qty)

# ---------- Session utilities ----------
def _parse_session_str(s):
    m = re.match(r'^\s*(\d{2})\s*-\s*(\d{2})\s*$', s)
    if not m:
        raise ValueError(f"Bad session string: {s}")
    a, b = int(m.group(1)), int(m.group(2))
    if not (0 <= a <= 24 and 0 <= b <= 24):
        raise ValueError(f"Session hours out of range: {s}")
    return (a % 24, b % 24)

def _normalize_sessions(session_list):
    """
    Convert possibly wrapping sessions into non-wrapping intervals by splitting wrap.
    e.g., (22, 02) -> [(22, 24), (0, 2)]
    Returns list of (start, end) with 0 <= start < end <= 24
    """
    out = []
    for (a, b) in session_list:
        if a == b:
            # 00-00 would be full day; treat as 24h
            return [(0, 24)]
        if a < b:
            out.append((a, b))
        else:
            out.append((a, 24))
            out.append((0, b))
    return out

def _merge_intervals(intervals):
    """Merge overlapping or touching intervals on [0,24]."""
    if not intervals:
        return []
    iv = sorted(intervals, key=lambda x: x[0])
    merged = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= merged[-1][1]:           # overlap or touch (<=)
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [tuple(x) for x in merged]

def _merge_sessions(session_list):
    """
    Merge a list of sessions on a circular 24h clock.
    Returns a list of merged sessions, possibly with a single wrap-around session.
    """
    norm = _normalize_sessions(session_list)
    merged = _merge_intervals(norm)
    # circular join: if first starts at 0 and last ends at 24, merge into wrap
    if merged and merged[0][0] == 0 and merged[-1][1] == 24 and len(merged) > 1:
        wrap = (merged[-1][0], merged[0][1])  # e.g., (22, 24) + (0, 2) -> (22, 2)
        merged = [wrap] + merged[1:-1]  # put wrap first (ordering doesn't matter)
    return merged

def _session_label(h0, h1):
    return f"{h0:02d}-{h1:02d}"

def _is_in_session(ts, start_hour, end_hour, tz_name):
    """
    True if timestamp's local hour is within [start_hour, end_hour) in tz_name.
    Handles wrap (e.g., 22->0).
    """
    if pd.isna(ts):
        return False
    t = pd.to_datetime(ts, utc=True, errors='coerce')
    if t is pd.NaT:
        return False
    if t.tzinfo is None:
        t = t.tz_localize('UTC')
    try:
        t_local = t.tz_convert(tz_name)
    except Exception:
        t_local = t  # fallback to UTC if tz invalid
    h = t_local.hour
    if start_hour <= end_hour:
        return start_hour <= h < end_hour
    else:
        # wrap-around case (e.g., 22-02)
        return (h >= start_hour) or (h < end_hour)

def _is_in_any_session(ts, merged_sessions, tz_name):
    if not merged_sessions:
        return True
    for h0, h1 in merged_sessions:
        if _is_in_session(ts, h0, h1, tz_name):
            return True
    return False

# ---------- Backtest ----------
def backtest(df, max_hold_bars, merged_sessions=None):
    """
    Backtest with session gating.
    Only OPEN new positions when the entry bar's local hour falls in any merged session.
    Exits (SL/TP/time) remain active at all times.
    """
    balance = INITIAL_BALANCE
    equity_curve = [balance]  # balances at each trade close (legacy)
    trades = []
    i, n = 0, len(df)

    while i < n - 1:
        row = df.iloc[i]
        atr_val = row['ATR']

        # Skip bad rows
        if not np.isfinite(atr_val):
            i += 1
            continue

        # LONG setup
        if (not np.isnan(row['prev_low'])) and bool(row.get('long_setup', False)):
            entry_idx = i + 1
            if entry_idx >= n:
                break

            # Session gate
            if merged_sessions is not None:
                if not _is_in_any_session(df.iloc[entry_idx]['timestamp'], merged_sessions, SESSION_TZ):
                    i += 1
                    continue

            entry_open = df.iloc[entry_idx]['open']
            if not np.isfinite(entry_open) or entry_open <= 0:
                i += 1
                continue

            breakout_low = row['low']
            sl_price = breakout_low - atr_val   # ATR stop anchored to breakout bar low
            stop_distance = entry_open - sl_price
            if not np.isfinite(stop_distance) or stop_distance <= 0:
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            raw_qty = risk_amount / stop_distance
            qty = _cap_qty_by_affordability(balance, entry_open, raw_qty)
            if qty <= 0:
                i += 1
                continue

            # TP at TP_MULT * R (if TP_MULT <= 0, TP disabled)
            tp_price = None
            if TP_MULT and TP_MULT > 0:
                tp_price = entry_open + TP_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + max_hold_bars)):
                low_j, high_j = df.iloc[j]['low'], df.iloc[j]['high']
                if low_j <= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and high_j >= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + max_hold_bars - 1)
                exit_price, exit_type = df.iloc[exit_idx]['close'], 'CLOSE'

            pnl = _apply_fees_and_slippage(entry_open, exit_price, qty, side='LONG')
            balance += pnl
            equity_curve.append(balance)

            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'LONG',
                'entry_price': float(entry_open),
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': float(exit_price),
                'exit_type': exit_type,
                'qty': float(qty),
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

            # Session gate
            if merged_sessions is not None:
                if not _is_in_any_session(df.iloc[entry_idx]['timestamp'], merged_sessions, SESSION_TZ):
                    i += 1
                    continue

            entry_open = df.iloc[entry_idx]['open']
            if not np.isfinite(entry_open) or entry_open <= 0:
                i += 1
                continue

            breakout_high = row['high']
            sl_price = breakout_high + atr_val  # ATR stop anchored to breakout bar high
            stop_distance = sl_price - entry_open
            if not np.isfinite(stop_distance) or stop_distance <= 0:
                i += 1
                continue

            risk_amount = balance * RISK_PCT
            raw_qty = risk_amount / stop_distance
            qty = _cap_qty_by_affordability(balance, entry_open, raw_qty)
            if qty <= 0:
                i += 1
                continue

            tp_price = None
            if TP_MULT and TP_MULT > 0:
                tp_price = entry_open - TP_MULT * stop_distance

            exit_type, exit_price, exit_idx = None, None, None
            for j in range(entry_idx, min(n, entry_idx + max_hold_bars)):
                low_j, high_j = df.iloc[j]['low'], df.iloc[j]['high']
                if high_j >= sl_price:
                    exit_type, exit_price, exit_idx = 'SL', sl_price, j
                    break
                if tp_price is not None and low_j <= tp_price:
                    exit_type, exit_price, exit_idx = 'TP', tp_price, j
                    break
            if exit_type is None:
                exit_idx = min(n - 1, entry_idx + max_hold_bars - 1)
                exit_price, exit_type = df.iloc[exit_idx]['close'], 'CLOSE'

            pnl = _apply_fees_and_slippage(entry_open, exit_price, qty, side='SHORT')
            balance += pnl
            equity_curve.append(balance)

            trades.append({
                'entry_time': df.iloc[entry_idx]['timestamp'],
                'side': 'SHORT',
                'entry_price': float(entry_open),
                'exit_time': df.iloc[exit_idx]['timestamp'],
                'exit_price': float(exit_price),
                'exit_type': exit_type,
                'qty': float(qty),
                'pnl': float(pnl),
                'balance_after': float(balance)
            })
            i = exit_idx + 1
            continue

        i += 1

    trades_df = pd.DataFrame(trades)
    equity_legacy = pd.Series(equity_curve, name="equity_legacy")
    return trades_df, equity_legacy

# ---------- Stats ----------
def _build_equity_timeseries(df, trades_df):
    """
    Build a bar-level equity time series by forward-filling balance between trade exits.
    """
    if df.empty:
        return pd.Series(dtype=float)

    idx = pd.DatetimeIndex(df['timestamp']).unique().sort_values()
    eq = pd.Series(index=idx, dtype=float)

    # set initial balance at first timestamp
    eq.iloc[0] = INITIAL_BALANCE

    if not trades_df.empty:
        balances = trades_df[['exit_time', 'balance_after']].copy()
        balances = balances.dropna().sort_values('exit_time')
        # if multiple trades exit on same timestamp, keep the last balance
        balances = balances.drop_duplicates(subset=['exit_time'], keep='last').set_index('exit_time')['balance_after']
        # align to bar timestamps; exit_time should match bar times
        eq.loc[balances.index.intersection(eq.index)] = balances.loc[balances.index.intersection(eq.index)].values

    eq = eq.ffill()
    return eq

def _extra_stats(eq_ts, trades_df):
    """
    Compute additional stats from a time-indexed equity series (daily sampling).
    Returns a dict of metrics.
    """
    out = {}
    if eq_ts is None or eq_ts.empty:
        # default NaNs
        keys = ['sharpe', 'sortino', 'vol_ann', 'cagr', 'calmar', 'avg_trade', 'median_trade',
                'avg_win', 'avg_loss', 'payoff', 'expectancy', 'num_trades']
        return {k: float('nan') for k in keys}

    eq_daily = eq_ts.resample('1D').last().ffill()
    rets = eq_daily.pct_change().dropna()
    if rets.empty:
        out.update({'sharpe': float('nan'), 'sortino': float('nan'), 'vol_ann': float('nan')})
    else:
        mean = rets.mean()
        std = rets.std(ddof=1)
        downside = rets[rets < 0]
        dstd = downside.std(ddof=1) if len(downside) > 0 else np.nan
        ann = np.sqrt(365)
        sharpe = (mean / std * ann) if std and np.isfinite(std) and std > 0 else float('nan')
        sortino = (mean / dstd * ann) if dstd and np.isfinite(dstd) and dstd > 0 else float('nan')
        vol_ann = std * ann if std and np.isfinite(std) else float('nan')
        out.update({'sharpe': float(sharpe), 'sortino': float(sortino), 'vol_ann': float(vol_ann)})

    # CAGR & Calmar
    start, end = eq_ts.index[0], eq_ts.index[-1]
    years = (end - start).total_seconds() / (365.25 * 24 * 3600)
    if years > 0:
        cagr = (eq_ts.iloc[-1] / eq_ts.iloc[0]) ** (1 / years) - 1
    else:
        cagr = float('nan')
    cummax = eq_ts.cummax()
    dd = (eq_ts - cummax) / cummax
    max_dd = dd.min() if not dd.empty else float('nan')
    calmar = (cagr / abs(max_dd)) if (max_dd is not None and np.isfinite(max_dd) and max_dd < 0) else float('nan')
    out.update({'cagr': float(cagr), 'calmar': float(calmar)})

    # Trade-level extras
    if trades_df is None or trades_df.empty:
        out.update({'avg_trade': float('nan'), 'median_trade': float('nan'), 'avg_win': float('nan'),
                    'avg_loss': float('nan'), 'payoff': float('nan'), 'expectancy': float('nan'),
                    'num_trades': 0})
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
        out.update({'avg_trade': float(avg_trade), 'median_trade': float(median_trade), 'avg_win': float(avg_win),
                    'avg_loss': float(avg_loss), 'payoff': float(payoff), 'expectancy': float(expectancy),
                    'num_trades': int(len(pnl))})
    return out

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
    pf = float('inf') if gross_loss == 0 else (gross_profit / abs(gross_loss))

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

def _labels_from_merged_sessions(merged):
    # return label strings like '00-04, 06-10, 14-16'
    labels = []
    for a, b in merged:
        labels.append(_session_label(a % 24, b % 24 if b != 24 else 0))
    # normalize 0 to 24 for nicer display where needed
    pretty = []
    for lab in labels:
        s, e = lab.split('-')
        s_i, e_i = int(s), int(e)
        if s_i == 0 and e_i == 0:
            pretty.append('00-24')
        else:
            pretty.append(f"{s_i:02d}-{e_i:02d}")
    return ', '.join(pretty)

# --- Buy & Hold baseline ---------------------------------
def buy_and_hold_stats(df: pd.DataFrame):
    """Buy & Hold from first close to last close (ignores sessions, fees, slippage)."""
    if df.empty:
        return {
            "bh_return": float('nan'),
            "bh_cagr": float('nan'),
            "bh_max_dd": float('nan'),
            "bh_final_equity": float('nan')
        }
    start_price = float(df['close'].iloc[0])
    end_price   = float(df['close'].iloc[-1])

    bh_ret = (end_price / start_price) - 1.0
    # Equity path while holding 1x the asset with INITIAL_BALANCE notional
    eq_bh = INITIAL_BALANCE * (df['close'] / start_price)

    # Time-based CAGR on full sample
    start_ts, end_ts = df['timestamp'].iloc[0], df['timestamp'].iloc[-1]
    years = (end_ts - start_ts).total_seconds() / (365.25 * 24 * 3600)
    bh_cagr = (1.0 + bh_ret) ** (1.0 / years) - 1.0 if years > 0 else float('nan')

    # Max drawdown of the BH equity curve
    cummax = eq_bh.cummax()
    dd = (eq_bh - cummax) / cummax
    bh_max_dd = float(dd.min()) if not dd.empty else float('nan')

    return {
        "bh_return": float(bh_ret),
        "bh_cagr": float(bh_cagr),
        "bh_max_dd": float(bh_max_dd),
        "bh_final_equity": float(eq_bh.iloc[-1])
    }

if __name__ == '__main__':
    # Parse and merge selected sessions
    raw_sessions = [_parse_session_str(s) for s in SELECTED_SESSIONS_STRINGS]
    merged_linear = _merge_sessions(raw_sessions)

    # For gating logic, if we get a wrap session like (22, 2), keep as-is.
    merged_sessions = merged_linear

    # Print active sessions info at the top
    merged_text = _labels_from_merged_sessions(merged_sessions)
    print("==== ACTIVE TRADING SESSIONS (merged) ====")
    print(f"Timezone: {SESSION_TZ}")
    print(f"Sessions: {merged_text}")
    print("Only entries inside these windows are allowed; exits are always active.\n")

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
            df = df_base.copy()
            df = generate_signals(df, lookback=LOOKBACK, atr_period=ATR_PERIOD)

            trades_df, equity_legacy = backtest(df, max_hold_bars=MAX_HOLD_BARS, merged_sessions=merged_sessions)

            # Standard performance (trade-close equity)
            metrics = performance(trades_df, equity_legacy, quiet=False)

            # Time-indexed equity for daily stats
            equity_ts = _build_equity_timeseries(df, trades_df)
            extra = _extra_stats(equity_ts, trades_df)

            # Get % of return
            strategy_return = (metrics['final_equity'] / INITIAL_BALANCE) - 1.0

            # Print TOTAL STATS (combined sessions)
            print("----- TOTAL STATS (merged sessions) -----")
            pf_str = 'Infinity' if np.isinf(metrics['profit_factor']) else f"{metrics['profit_factor']:.3f}"
            print(f"Sharpe (daily): {extra['sharpe']:.3f} | Sortino: {extra['sortino']:.3f} | Ann Vol: {extra['vol_ann']:.2%}")
            print(f"CAGR: {extra['cagr']:.2%} | Calmar: {extra['calmar']:.3f}")
            print(f"Avg trade PnL: {extra['avg_trade']:.2f} | Median: {extra['median_trade']:.2f}")
            print(f"Avg win: {extra['avg_win']:.2f} | Avg loss: {extra['avg_loss']:.2f} | Payoff: {extra['payoff']:.3f}")
            print(f"Expectancy (PnL/trade): {extra['expectancy']:.2f} | N trades: {extra['num_trades']}")
            print(f"Strategy % gain: {strategy_return:.2%}\n")
            print("-----------------------------------------")


            # --- Buy & Hold baseline (close-to-close on full sample) ---
            bh = buy_and_hold_stats(df_base)  # use raw df, not session-gated
            print("----- BUY & HOLD (baseline) -----")
            print(f"Return: {bh['bh_return']:.2%} | Final equity: {bh['bh_final_equity']:.2f}")
            print(f"CAGR: {bh['bh_cagr']:.2%} | Max DD: {bh['bh_max_dd']:.2%}")
            print("---------------------------------\n")

            # Summary row
            row = {
                "symbol": symbol_label,
                "timeframe": tf,
                "sessions": merged_text,
                "session_tz": SESSION_TZ,
                "lookback": LOOKBACK,
                "atr_period": ATR_PERIOD,
                "max_hold_bars": MAX_HOLD_BARS,
                "tp_mult": TP_MULT,
                **metrics,
                **{f"extra_{k}": v for k, v in extra.items()},
                # Add Strategy & BH fields
                "strategy_return": strategy_return,
                "bh_return": bh["bh_return"],
                "bh_final_equity": bh["bh_final_equity"],
                "bh_cagr": bh["bh_cagr"],
                "bh_max_dd": bh["bh_max_dd"],
            }
            dd = row["max_drawdown"]
            row["dd_abs"] = abs(dd) if np.isfinite(dd) else np.inf
            summary_rows.append(row)

    # Print a consolidated summary across all runs
    if not summary_rows:
        print("\nNo results to summarize.")
    else:
        summary_df = pd.DataFrame(summary_rows)

        # Display formatted percentages
        summary_df["max_drawdown_pct"] = summary_df["max_drawdown"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )
        summary_df["strategy_return_pct"] = summary_df["strategy_return"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )
        summary_df["bh_return_pct"] = summary_df["bh_return"].apply(
            lambda x: f"{x:.2%}" if np.isfinite(x) else "NaN"
        )

        cols_key = [
            "symbol", "timeframe", "sessions", "session_tz",
            "lookback", "atr_period", "max_hold_bars", "tp_mult",
            "net", "max_drawdown_pct", "profit_factor", "win_rate",
            "final_equity", "total",
            "extra_sharpe", "extra_sortino", "extra_vol_ann", "extra_cagr", "extra_calmar",
            # New: show Strategy & BH
            "strategy_return_pct", "bh_final_equity", "bh_return_pct"
        ]

        overall_sorted = summary_df.sort_values(by=["net", "dd_abs"], ascending=[False, True])

        print("\n===== SUMMARY (merged sessions; ranked by Net desc, then least |DD|) =====")
        print(overall_sorted[cols_key].to_string(index=False))
