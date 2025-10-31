#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-CSV Backtester & Wide-Grid Optimizer (PARALLEL): Nadaraya + StochRSI
- Reads signals on CLOSE; executes at NEXT bar OPEN
- Runs a WIDE parameter grid (now in PARALLEL via joblib)
- Ranks by: Total Return [%] (DESC), then Max Drawdown magnitude (ASC)
- Prints Top 10 row-by-row
- Then backtests the BEST config and plots:
    * Close price
    * Account equity (secondary axis)
    * Trade segments (green = win, red = loss, with entry/exit markers)
- Final best-config backtest shows a robust progress bar (TTY-safe)

NEW:
- RISK_FRACTION: scales PnL by the fraction of equity risked per trade (0.10 = 10%)
- INCLUDE_PERIODS: list of (start, end) ISO dates; entries only allowed inside these windows

=== Best Config (Re-run with plot) ===
RSI_window: 7.0
Oversold: 10.0
Overbought: 60.0
NW_window: 20.0
NW_bandwidth: 3.0
Commission_bps: 2.0
Slippage_bps: 0.0
Risk_Fraction: 0.5
Entry periods: 0 window(s)

--- Backtest Metrics (Best Config) ---
Total Return [%]: 299.10
CAGR [%]: 58.94
Max Drawdown [%]: -26.75
Calmar Ratio: 2.2035
Sortino (ann.): 2.6758
Profit Factor: 1.6001
Expectancy [R/trade]: 0.3176
Win Rate [%]: 59.17
Number of Trades: 169
(base) nathan@Nathans-MacBook-Air 4_nadarya_watson_algo % 

not return to max drawdown
"""

from dataclasses import dataclass
from pathlib import Path
import sys, math, itertools, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== CONFIG =====================
DATA_CSV = r"DOTUSDT_1d/binance_DOTUSDT_1d_156w.csv"
INIT_CAPITAL = 10_000.0

# Risk knob (0.0–1.0). Example: 0.10 = 10% of equity per trade (no leverage).
RISK_FRACTION = 0.5

# Only open NEW positions during these date ranges (inclusive).
# Fill with your best-performing windows, e.g.:
# INCLUDE_PERIODS = [("2023-10-01","2024-03-31"), ("2021-01-01","2021-05-31")]
INCLUDE_PERIODS = []  # [] means allow entries at all times

# -------- WIDE Optimization Grid --------
RANGE_RSI_WINDOW      = [7]
RANGE_OVERSOLD        = [10]                 # 0–100
RANGE_OVERBOUGHT      = [60]         # 0–100
RANGE_NW_WINDOW       = [20]
RANGE_NW_BANDWIDTH    = [3.0]
COMMISSION_BPS        = [2.0]                 # per-side, in basis points (2.0 bps = 0.02% per side)
SLIPPAGE_BPS          = [0.0]                 # per-side, in basis points
TOPK_PRINT            = 10
MIN_GAP_OB_OS         = 20                    # enforce Overbought >= Oversold + MIN_GAP_OB_OS
MIN_TRADES            = 0
MAX_DD_CAP            = None                  # optional cap on |MaxDD| in %, e.g., 25 -> <= 25%
SAVE_ALL_RESULTS_CSV  = ""                    # path to save full results ('' to skip)
PROGRESS_EVERY        = 5000
# ==================================================

# === Parallelization knobs ===
N_JOBS = -1   # -1 = use all cores. Set to a positive int to limit (e.g., 8)
try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except Exception:
    _HAS_JOBLIB = False

# ---------------------------- Utilities ----------------------------
def ensure_cols(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    req = ['datetime','open','high','low','close','volume']
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True, errors='coerce')
    df = df.dropna(subset=['datetime','open','high','low','close']).reset_index(drop=True)
    return df

def parse_periods(periods):
    """Return list[(TimestampUTC start, TimestampUTC end)], or [] if none."""
    out = []
    for (s, e) in periods:
        s_ts = pd.Timestamp(s, tz="UTC")
        e_ts = pd.Timestamp(e, tz="UTC")
        if e_ts < s_ts:
            s_ts, e_ts = e_ts, s_ts
        out.append((s_ts, e_ts))
    return out

def build_entry_mask(dates: pd.Series, periods):
    """Vectorized boolean mask of when NEW entries are allowed."""
    if not periods:
        return pd.Series(True, index=dates.index)
    mask = pd.Series(False, index=dates.index)
    for (s, e) in periods:
        mask |= (dates >= s) & (dates <= e)
    return mask

# ---------------------------- Indicators ---------------------------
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
    """
    Nadaraya buy/sell via close↔NW crossover with slope confirmation:
      - buy:  close crosses above NW AND NW slope >= 0
      - sell: close crosses below NW AND NW slope <= 0
    """
    above = (close > nw_line).astype(bool)
    prev_above = above.shift(1, fill_value=False)
    cross_up = above & (~prev_above)
    cross_dn = (~above) & prev_above
    slope = nw_line.diff()
    buy = cross_up & (slope >= 0)
    sell = cross_dn & (slope <= 0)
    return pd.DataFrame({
        'nadarya_buy_signal': buy.astype(bool),   # kept name for backward-compat
        'nadarya_sell_signal': sell.astype(bool),
    })

# ---------------------------- Console Progress (robust) ----------------------------
def _render_progress_line(i: int, total_steps: int, t0: float, prefix: str, is_tty: bool):
    i = max(0, min(i, total_steps))
    pct = (i / total_steps) * 100.0 if total_steps > 0 else 0.0
    elapsed = time.time() - t0
    rate = i / elapsed if elapsed > 0 else 0.0
    remaining = (total_steps - i) / rate if rate > 0 else float('inf')
    bar_len = 30
    filled = int(bar_len * pct / 100.0)
    bar = "█" * filled + "…" * (bar_len - filled)
    line = f"{prefix} [{bar}] {pct:6.2f}% | {i:,}/{total_steps:,} bars | {rate:,.1f} bars/s | ETA {remaining/60:,.1f}m"
    if is_tty:
        sys.stdout.write("\r" + line)
        sys.stdout.flush()
    else:
        print(line, flush=True)

# ---------------------------- Backtest Core ------------------------
@dataclass
class Config:
    init_capital: float = INIT_CAPITAL
    rsi_window: int = 14
    rsi_oversold: float = 20.0   # or 0.2 -> auto-scales to 20
    rsi_overbought: float = 80.0 # or 0.8 -> auto-scales to 80
    nw_window: int = 50
    nw_bandwidth: float = 8.0
    commission_bp: float = 0.0   # per side (bps)
    slippage_bp: float = 0.0     # per side (bps)
    risk_fraction: float = RISK_FRACTION
    allowed_entry_periods: list | None = None  # list[(TimestampUTC start, TimestampUTC end)]

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold  *= 100.0
        cfg.rsi_overbought*= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_bp + cfg.slippage_bp) / 10000.0
    return 1.0 - per_side

def backtest_df(df: pd.DataFrame,
                cfg: Config,
                srsi_cache: dict | None = None,
                nw_cache: dict | None = None,
                sig_cache: dict | None = None,
                show_progress: bool = False,
                progress_every: int = 1000,
                progress_min_interval: float = 0.5,
                progress_prefix: str = "Backtest"):
    """
    If caches provided, re-use precomputed series:
      - srsi_cache[rsi_window] -> pd.Series
      - nw_cache[(nw_window, nw_bandwidth)] -> pd.Series
      - sig_cache[(nw_window, nw_bandwidth)] -> pd.DataFrame with buy/sell bools

    Entries are only opened when 'allowed_entry_periods' contains the bar's time (entry at next bar OPEN).
    """
    _scale_thresholds(cfg)
    c_mult = _cost_multiplier(cfg)

    d = df.copy().sort_values('datetime').reset_index(drop=True)
    d['datetime'] = pd.to_datetime(d['datetime'], utc=True)

    # Allowed-entry mask (vectorized)
    periods = cfg.allowed_entry_periods or []
    allow_entry_mask = build_entry_mask(d['datetime'], periods)

    # Reuse cached indicators if available
    if srsi_cache is not None and cfg.rsi_window in srsi_cache:
        d['stoch_rsi'] = srsi_cache[cfg.rsi_window]
    else:
        d['stoch_rsi'] = stoch_rsi(d['close'], cfg.rsi_window, cfg.rsi_window)

    nw_key = (int(cfg.nw_window), float(cfg.nw_bandwidth))
    if nw_cache is not None and nw_key in nw_cache:
        d['nw'] = nw_cache[nw_key]
    else:
        d['nw'] = nadaraya_watson(d['close'], cfg.nw_window, cfg.nw_bandwidth)

    if sig_cache is not None and nw_key in sig_cache:
        sig = sig_cache[nw_key]
    else:
        sig = nw_signals(d['close'], d['nw'])

    d = pd.concat([d, sig], axis=1)

    # State
    in_position = False
    long_pos = False
    entry_px = np.nan
    oversold_hits = 0
    overbought_hits = 0

    equity = cfg.init_capital
    equity_curve = [equity]
    eq_time = [d.loc[0, 'datetime'] if len(d) else None]
    trades = []  # {'side','entry_time','entry_px','exit_time','exit_px','ret','pnl'}

    total_steps = max(0, len(d) - 2)  # bars where we can look at next_open
    t0 = time.time()
    last_update_time = t0
    is_tty = sys.stdout.isatty()

    # Iterate bars, execute at NEXT bar open
    for i in range(1, len(d)-1):
        if show_progress:
            now = time.time()
            if ((i % max(1, progress_every) == 0) or (now - last_update_time >= progress_min_interval) or (i == len(d)-2)):
                _render_progress_line(i-1, total_steps, t0, progress_prefix, is_tty)
                last_update_time = now

        row = d.loc[i]
        next_open = float(d.loc[i+1, 'open'])

        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= cfg.rsi_overbought
        is_under = srsi <= cfg.rsi_oversold

        # Entry only if next bar's timestamp is inside allowed periods
        next_time_allowed = bool(allow_entry_mask.iloc[i+1]) if len(allow_entry_mask) > i+1 else True

        if not in_position:
            if next_time_allowed and (n_buy or is_under):
                in_position = True
                long_pos = True
                entry_px = next_open / c_mult  # long entry cost
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':d.loc[i+1,'datetime'],'entry_px':entry_px})
            elif next_time_allowed and (n_sell or is_over):
                in_position = True
                long_pos = False
                entry_px = next_open * c_mult  # short entry cost
                overbought_hits = int(is_over)
                oversold_hits = 0
                trades.append({'side':'SHORT','entry_time':d.loc[i+1,'datetime'],'entry_px':entry_px})
        else:
            oversold_hits += int(is_under)
            overbought_hits += int(is_over)

            exit_now = False
            if long_pos:
                if n_sell or (overbought_hits >= 2):
                    exit_now = True
            else:
                if n_buy or (oversold_hits >= 2):
                    exit_now = True

            if exit_now:
                exit_px_raw = next_open
                if long_pos:
                    exit_px = exit_px_raw * c_mult  # long exit cost
                    ret = (exit_px / entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / c_mult  # short exit cost
                    ret = (entry_px / exit_px) - 1.0

                # >>> Risk knob applied here <<<
                pnl = equity * cfg.risk_fraction * ret
                equity += pnl
                trades[-1].update({'exit_time':d.loc[i+1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

                in_position = False
                long_pos = False
                entry_px = np.nan
                oversold_hits = 0
                overbought_hits = 0

        equity_curve.append(equity)
        eq_time.append(d.loc[i, 'datetime'])

    # Liquidate at last bar if open (append to equity curve)
    if in_position and len(d):
        last_close = float(d.loc[len(d)-1, 'close'])
        if long_pos:
            exit_px = last_close * c_mult
            ret = (exit_px / entry_px) - 1.0
        else:
            exit_px = last_close / c_mult
            ret = (entry_px / exit_px) - 1.0
        pnl = equity * cfg.risk_fraction * ret
        equity += pnl
        trades[-1].update({'exit_time':d.loc[len(d)-1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

        equity_curve.append(equity)
        eq_time.append(d.loc[len(d)-1, 'datetime'])

    if show_progress:
        _render_progress_line(total_steps, total_steps, t0, progress_prefix, is_tty)
        if is_tty:
            sys.stdout.write("\n")
            sys.stdout.flush()

    eq = pd.Series(equity_curve, index=pd.to_datetime(eq_time)).sort_index()
    eq = eq[eq.notna()]
    return equity, eq, trades, d

# ---------------------------- Metrics ----------------------------
def compute_metrics(eq: pd.Series, trades: list, init_capital: float):
    total_return = (eq.iloc[-1] / init_capital) - 1.0 if len(eq) else np.nan

    if len(eq) >= 2:
        secs = (eq.index[-1] - eq.index[0]).total_seconds()
        years = secs / (365.25*24*3600)
        cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0 if years > 0 else np.nan
    else:
        cagr = np.nan

    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan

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
        gross_loss   = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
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
    }

# ---------------------------- Parallel eval helper ----------------------------
def _evaluate_cfg(base_df, cfg, srsi_cache, nw_cache, sig_cache):
    """Run one configuration; return (metrics_dict, error_str_or_None)."""
    try:
        _, eq, trades, _ = backtest_df(
            base_df, cfg,
            srsi_cache=srsi_cache,
            nw_cache=nw_cache,
            sig_cache=sig_cache,
            show_progress=False
        )
        metrics = compute_metrics(eq, trades, cfg.init_capital)
        return metrics, None
    except Exception as e:
        return None, str(e)

# ---------------------------- Optimization (PARALLEL) ----------------------------
def run_optimization(base_df: pd.DataFrame,
                     init_capital: float = INIT_CAPITAL,
                     topk: int = TOPK_PRINT,
                     min_gap: int = MIN_GAP_OB_OS,
                     min_trades: int = MIN_TRADES,
                     max_dd_cap: float | None = MAX_DD_CAP,
                     save_path: str = SAVE_ALL_RESULTS_CSV):

    # Build filtered grid (respect OB >= OS + gap)
    grid_params = [
        (rsi_win, os, ob, nw_win, nw_bw, comm_bp, slip_bp)
        for rsi_win, os, ob, nw_win, nw_bw, comm_bp, slip_bp in itertools.product(
            RANGE_RSI_WINDOW, RANGE_OVERSOLD, RANGE_OVERBOUGHT,
            RANGE_NW_WINDOW, RANGE_NW_BANDWIDTH, COMMISSION_BPS, SLIPPAGE_BPS
        )
        if ob >= os + min_gap
    ]
    total = len(grid_params)
    if total == 0:
        print("No parameter combinations after applying OB/OS gap filter.")
        return pd.DataFrame()

    close = base_df['close']

    # -------- Precompute caches (shared across workers) --------
    srsi_cache: dict[int, pd.Series] = {}
    for w in sorted(set(r for (r, *_ ) in grid_params)):
        srsi_cache[w] = stoch_rsi(close, w, w)

    nw_cache: dict[tuple[int, float], pd.Series] = {}
    sig_cache: dict[tuple[int, float], pd.DataFrame] = {}
    nw_keys = sorted(set((nw_win, float(nw_bw)) for (*_, nw_win, nw_bw, __, ___) in grid_params))
    for (nw_win, nw_bw) in nw_keys:
        nw_line = nadaraya_watson(close, nw_win, nw_bw)
        nw_cache[(nw_win, nw_bw)] = nw_line
        sig_cache[(nw_win, nw_bw)] = nw_signals(close, nw_line)

    # Make Configs
    def make_cfg(item):
        (rsi_win, os, ob, nw_win, nw_bw, comm_bp, slip_bp) = item
        return Config(
            init_capital=init_capital,
            rsi_window=int(rsi_win),
            rsi_oversold=float(os),
            rsi_overbought=float(ob),
            nw_window=int(nw_win),
            nw_bandwidth=float(nw_bw),
            commission_bp=float(comm_bp),
            slippage_bp=float(slip_bp),
            risk_fraction=RISK_FRACTION,
            allowed_entry_periods=parse_periods(INCLUDE_PERIODS),
        )

    cfgs = [make_cfg(t) for t in grid_params]

    # -------- Parallel evaluation --------
    t0 = time.time()
    if _HAS_JOBLIB:
        results = Parallel(n_jobs=N_JOBS, batch_size=128, prefer="processes")(
            delayed(_evaluate_cfg)(base_df, cfg, srsi_cache, nw_cache, sig_cache) for cfg in cfgs
        )
    else:
        print("[WARN] joblib not available—running serially.")
        results = [_evaluate_cfg(base_df, cfg, srsi_cache, nw_cache, sig_cache) for cfg in cfgs]

    # Package results
    rows = []
    for (params, (metrics, err)) in zip(grid_params, results):
        (rsi_win, os, ob, nw_win, nw_bw, comm_bp, slip_bp) = params
        row = {
            "RSI_window": rsi_win,
            "Oversold": os,
            "Overbought": ob,
            "NW_window": nw_win,
            "NW_bandwidth": nw_bw,
            "Commission_bps": comm_bp,
            "Slippage_bps": slip_bp,
        }
        if metrics is not None:
            row.update(metrics)
        else:
            row["error"] = err
        rows.append(row)

    dfres = pd.DataFrame(rows)

    # Optional filters
    if min_trades and "Number of Trades" in dfres:
        dfres = dfres[dfres["Number of Trades"] >= min_trades]

    # Interpret max_dd_cap as a magnitude in percent (e.g., 25 => |MaxDD| <= 25%)
    if (max_dd_cap is not None) and ("Max Drawdown [%]" in dfres):
        dfres = dfres[dfres["Max Drawdown [%]"].abs() <= float(max_dd_cap)]

    # Sort: highest Total Return first, then smallest drawdown magnitude
    if {"Max Drawdown [%]", "Total Return [%]"}.issubset(dfres.columns):
        dfres = dfres.copy()
        dfres["MaxDD_mag"] = dfres["Max Drawdown [%]"].abs()
        dfres_sorted = dfres.sort_values(
            by=["Total Return [%]", "MaxDD_mag"],
            ascending=[False, True]
        ).drop(columns=["MaxDD_mag"]).reset_index(drop=True)
    else:
        dfres_sorted = dfres.copy()

    if save_path:
        dfres_sorted.to_csv(save_path, index=False)
        print(f"\nSaved optimization results to: {Path(save_path).resolve()}")

    # Print Top-K
    print(f"\n=== Optimization Top {topk} (sorted by Return desc, MaxDD magnitude asc) ===")
    cols_params = ["RSI_window","Oversold","Overbought","NW_window","NW_bandwidth","Commission_bps","Slippage_bps"]
    cols_stats  = ["Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
                   "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades"]
    topN = min(topk, len(dfres_sorted))
    for i in range(topN):
        row = dfres_sorted.loc[i]
        print(f"\n--- Config #{i+1} ---")
        for c in cols_params:
            if c in row:
                print(f"{c}: {row[c]}")
        for c in cols_stats:
            if c in row:
                v = row[c]
                if isinstance(v, float) and not pd.isna(v):
                    if c.endswith("[%]"):
                        print(f"{c}: {v:,.2f}")
                    elif c in ("Calmar Ratio","Sortino (ann.)","Profit Factor","Expectancy [R/trade]"):
                        print(f"{c}: {v:,.4f}")
                    else:
                        print(f"{c}: {v:,.6f}")
                else:
                    print(f"{c}: {v}")

    elapsed = time.time() - t0
    print(f"\nParallel optimization finished in {elapsed/60:.1f} minutes "
          f"({total:,} configs; N_JOBS={N_JOBS}).")

    return dfres_sorted

# ---------------------------- Plotting (best config) ----------------------------
def plot_backtest_with_trades(df_out: pd.DataFrame, eq: pd.Series, trades: list, title: str = ""):
    price_ts = df_out.set_index(pd.to_datetime(df_out['datetime']))['close']
    eq_ts = eq

    fig, ax1 = plt.subplots(figsize=(13, 6))
    ax1.plot(price_ts.index, price_ts.values, label="Close Price", linewidth=1.2)
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Close Price")

    ax2 = ax1.twinx()
    ax2.plot(eq_ts.index, eq_ts.values, label="Equity", linewidth=1.2, alpha=0.9)
    ax2.set_ylabel("Account Equity")

    for t in trades:
        if 'exit_time' not in t:
            continue
        etime = pd.to_datetime(t['entry_time'])
        xtime = pd.to_datetime(t['exit_time'])
        epx   = float(t['entry_px'])
        xpx   = float(t['exit_px'])
        ret   = float(t.get('ret', 0.0))
        color = 'green' if ret > 0 else ('red' if ret < 0 else 'gray')

        ax1.plot([etime, xtime], [epx, xpx], color=color, linewidth=1.6, alpha=0.9, zorder=5)
        marker_entry = '^' if t['side'] == 'LONG' else 'v'
        ax1.scatter([etime], [epx], marker=marker_entry, color=color,
                    edgecolors='black', linewidths=0.5, s=40, zorder=6)
        ax1.scatter([xtime], [xpx], marker='x', color=color, linewidths=1.2, s=50, zorder=6)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.title(title or "Close Price vs Account Equity (+ Trades)")
    plt.tight_layout()
    plt.show()

# ---------------------------- Main ----------------------------
def main():
    fpath = Path(DATA_CSV).expanduser()
    if not fpath.is_file():
        print(f"CSV not found: {fpath}", file=sys.stderr)
        sys.exit(2)

    try:
        df = ensure_cols(pd.read_csv(fpath), fpath)
    except Exception as e:
        print(f"Failed to load/validate CSV: {e}", file=sys.stderr)
        sys.exit(1)

    df_sorted = run_optimization(
        base_df=df,
        init_capital=INIT_CAPITAL,
        topk=TOPK_PRINT,
        min_gap=MIN_GAP_OB_OS,
        min_trades=MIN_TRADES,
        max_dd_cap=MAX_DD_CAP,
        save_path=SAVE_ALL_RESULTS_CSV
    )
    if df_sorted is None or df_sorted.empty:
        return

    best = df_sorted.iloc[0]
    cfg = Config(
        init_capital=INIT_CAPITAL,
        rsi_window=int(best["RSI_window"]),
        rsi_oversold=float(best["Oversold"]),
        rsi_overbought=float(best["Overbought"]),
        nw_window=int(best["NW_window"]),
        nw_bandwidth=float(best["NW_bandwidth"]),
        commission_bp=float(best["Commission_bps"]),
        slippage_bp=float(best["Slippage_bps"]),
        risk_fraction=RISK_FRACTION,
        allowed_entry_periods=parse_periods(INCLUDE_PERIODS),
    )

    print("\n=== Best Config (Re-run with plot) ===")
    for k in ["RSI_window","Oversold","Overbought","NW_window","NW_bandwidth","Commission_bps","Slippage_bps"]:
        print(f"{k}: {best[k]}")
    print(f"Risk_Fraction: {cfg.risk_fraction}")
    print(f"Entry periods: {len(cfg.allowed_entry_periods or [])} window(s)")

    print("\nRunning best-config backtest with progress…", flush=True)
    # Reuse the same NW line for both cache and signals to avoid double compute
    srsi_best = stoch_rsi(df['close'], cfg.rsi_window, cfg.rsi_window)
    nw_best   = nadaraya_watson(df['close'], cfg.nw_window, cfg.nw_bandwidth)
    sig_best  = nw_signals(df['close'], nw_best)

    equity_final, eq, trades, df_out = backtest_df(
        df, cfg,
        srsi_cache={cfg.rsi_window: srsi_best},
        nw_cache={(cfg.nw_window, cfg.nw_bandwidth): nw_best},
        sig_cache={(cfg.nw_window, cfg.nw_bandwidth): sig_best},
        show_progress=True,
        progress_every=1000,       # step-based cadence
        progress_min_interval=0.5, # time-based cadence
        progress_prefix="Backtest (Best)"
    )

    metrics = compute_metrics(eq, trades, cfg.init_capital)

    print("\n--- Backtest Metrics (Best Config) ---")
    for k, v in metrics.items():
        if isinstance(v, (int, np.integer)):
            print(f"{k}: {v}")
        elif isinstance(v, float) and not pd.isna(v):
            if " [%]" in k:
                print(f"{k}: {v:,.2f}")
            elif k in ("Calmar Ratio","Sortino (ann.)","Profit Factor","Expectancy [R/trade]"):
                print(f"{k}: {v:,.4f}")
            else:
                print(f"{k}: {v:,.6f}")
        else:
            print(f"{k}: {v}")

    try:
        title = "Best Config — Close vs Equity (+ Trades)"
        plot_backtest_with_trades(df_out, eq, trades, title=title)
    except Exception as e:
        print(f"[Plotting skipped due to error: {e}]")

if __name__ == "__main__":
    main()
