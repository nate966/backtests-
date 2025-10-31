#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-CSV Backtester + (Optional) Optimizer: Nadaraya + StochRSI

- Entries allowed ONLY inside chosen profitable 2-hour windows (exits always allowed).
- NEW: No entries on Thursdays.
- Strategy logic otherwise unchanged.
- Ranking (if optimization is used): Total Return [%] (DESC), Max Drawdown magnitude (ASC), Sortino (DESC).

Signals read on CLOSE; orders execute at NEXT bar OPEN.
Strategy (exact to your pseudocode):
- If not in_position:
    - LONG if (nadarya_buy_signal) OR (StochRSI <= oversold)  [once]
    - SHORT if (nadarya_sell_signal) OR (StochRSI >= overbought) [once]
- If in_position:
    - If long:  exit if (nadarya_sell_signal) OR (StochRSI >= overbought) occurred >= 2 times since entry
    - If short: exit if (nadarya_buy_signal)  OR (StochRSI <= oversold)  occurred >= 2 times since entry

    
    
    
=== Backtest Report ===
File: binance_XRPUSDT_15m_52w.csv
Bars: 34,946
From: 2024-10-24 18:15:00+00:00  To: 2025-10-23 18:15:00+00:00
Risk Exposure (fraction of equity per trade): 0.200
Entry gating: profitable 2h windows -> [02-04, 10-12, 12-14, 14-16, 16-18, 18-20, 20-22, 22-24] (exits allowed anytime)
Day gating: entries blocked on [Thu]
Total Return [%]: 93.71
CAGR [%]: 94.15
Max Drawdown [%]: -4.69
Calmar Ratio: 20.0782
Sortino (ann.): 7.9757
Profit Factor: 1.4194
Expectancy [R/trade]: 0.2179
Win Rate [%]: 51.77
Number of Trades: 1918
Time to Recover MaxDD: 13 days 12:30:00    
    
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, sys, math, itertools
from typing import Callable, Optional, List, Tuple
import numpy as np
import pandas as pd

# ===================== USER PANEL =====================
# 1) Set your CSV (or pass --csv on CLI)
DATA_CSV = r"/Users/nathan/Documents/Quant/backtesting_env/lab/4_nadarya_watson_algo/XRPUSDT_15m_completed/binance_XRPUSDT_15m_52w.csv"

# 2) Toggle optimization (False = single backtest with the defaults/CLI)
RUN_OPTIMIZATION = False

# 2b) RISK KNOB (fraction of equity deployed per trade); e.g., 0.25, 1.0, 2.0
RISK_EXPOSURE = 0.20

# 3) Optimization ranges (only used if RUN_OPTIMIZATION=True)
#    Single values (your best-found base) used as the grid.
OPT_RANGE_RSI_WINDOW    = [14]
OPT_RANGE_OVERSOLD      = [10]     # accepts 10..90; if <=1 it will auto-scale to %
OPT_RANGE_OVERBOUGHT    = [100]
OPT_RANGE_NW_WINDOW     = [10]
OPT_RANGE_NW_BANDWIDTH  = [14.0]
OPT_RANGE_COMMISSION_BP = [2.0]    # per side (bps)
OPT_RANGE_SLIPPAGE_BP   = [0.0]    # per side (bps)

# 4) How many top rows to print in the leaderboard (optimization mode):
OPT_TOP_N = 10

# 5) PROFITABLE 2-hour sessions (inclusive start hour, exclusive end hour)
#    From your results: keep only positive-return windows.
PROFITABLE_SESSIONS_2H: List[Tuple[int, int]] = [
    (2, 4),   # 02-04
    (10, 12), # 10-12
    (12, 14), # 12-14
    (14, 16), # 14-16
    (16, 18), # 16-18
    (18, 20), # 18-20
    (20, 22), # 20-22
    (22, 24), # 22-24
]

# 6) Weekdays to block entries on (0=Mon..6=Sun). Here: Thursday only.
BLOCKED_WEEKDAYS = {3}
# =====================================================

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
    """Gaussian Nadaraya–Watson regression over a rolling window."""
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
        'nadarya_buy_signal': buy.astype(bool),
        'nadarya_sell_signal': sell.astype(bool),
    })

# ---------------------------- Backtest Core ------------------------
@dataclass
class Config:
    init_capital: float = 10000.0
    # Base defaults: your best picks
    rsi_window: int = 14
    rsi_oversold: float = 10.0
    rsi_overbought: float = 100.0
    nw_window: int = 10
    nw_bandwidth: float = 14.0
    commission_bp: float = 2.0   # per side (bps)
    slippage_bp: float = 0.0     # per side (bps)
    risk_exposure: float = RISK_EXPOSURE  # fraction of equity per trade (0..∞, 1.0 = 100%)

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold *= 100.0
        cfg.rsi_overbought *= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_bp + cfg.slippage_bp) / 10000.0
    return 1.0 - per_side

def backtest_df(df: pd.DataFrame, cfg: Config,
                allow_entry_fn: Optional[Callable[[pd.Timestamp], bool]] = None):
    """
    If allow_entry_fn is provided, entries are only permitted when allow_entry_fn(signal_bar_time) is True.
    Exits/management are always allowed (even outside the session/weekday window).
    """
    _scale_thresholds(cfg)
    c_mult = _cost_multiplier(cfg)
    risk_k = max(0.0, float(cfg.risk_exposure))  # clamp to >= 0

    df = df.copy().sort_values('datetime').reset_index(drop=True)

    # Indicators
    df['stoch_rsi'] = stoch_rsi(df['close'], cfg.rsi_window, cfg.rsi_window)
    df['nw'] = nadaraya_watson(df['close'], cfg.nw_window, cfg.nw_bandwidth)
    sig = nw_signals(df['close'], df['nw'])
    df = pd.concat([df, sig], axis=1)

    # State
    in_position = False
    long_pos = False
    entry_px = np.nan
    oversold_hits = 0
    overbought_hits = 0

    equity = cfg.init_capital
    equity_curve = [equity]
    eq_time = [df.loc[0, 'datetime'] if len(df) else None]

    trades: List[dict] = []

    # Iterate bars, execute at NEXT bar open
    for i in range(1, len(df)-1):
        row = df.loc[i]
        ts = pd.Timestamp(row['datetime'])
        next_open = float(df.loc[i+1, 'open'])

        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= cfg.rsi_overbought
        is_under = srsi <= cfg.rsi_oversold

        if not in_position:
            allowed = True if allow_entry_fn is None else bool(allow_entry_fn(ts))
            if allowed and (n_buy or is_under):
                in_position = True
                long_pos = True
                entry_px = next_open / c_mult  # entry cost (long)
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
            elif allowed and (n_sell or is_over):
                in_position = True
                long_pos = False
                entry_px = next_open * c_mult  # entry cost (short)
                overbought_hits = int(is_over)
                oversold_hits = 0
                trades.append({'side':'SHORT','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
        else:
            # UPDATE counters while in position
            oversold_hits += int(is_under)
            overbought_hits += int(is_over)

            exit_now = (n_sell or (overbought_hits >= 2)) if long_pos else (n_buy or (oversold_hits >= 2))
            if exit_now:
                exit_px_raw = next_open
                if long_pos:
                    exit_px = exit_px_raw * c_mult  # exit cost (long)
                    ret = (exit_px / entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / c_mult  # exit cost (short)
                    ret = (entry_px / exit_px) - 1.0

                # Risk knob scales P&L by fraction of equity deployed
                pnl = equity * ret * risk_k
                equity += pnl
                trades[-1].update({'exit_time':df.loc[i+1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

                # reset state
                in_position = False
                long_pos = False
                entry_px = np.nan
                oversold_hits = 0
                overbought_hits = 0

        equity_curve.append(equity)
        eq_time.append(df.loc[i, 'datetime'])

    # Liquidate at final close if still open
    if in_position and len(df):
        last_close = float(df.loc[len(df)-1, 'close'])
        if long_pos:
            exit_px = last_close * c_mult
            ret = (exit_px / entry_px) - 1.0
        else:
            exit_px = last_close / c_mult
            ret = (entry_px / exit_px) - 1.0
        pnl = equity * ret * risk_k
        equity += pnl
        trades[-1].update({'exit_time':df.loc[len(df)-1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

    # Build equity series
    eq = pd.Series(equity_curve, index=pd.to_datetime(eq_time)).sort_index()
    eq = eq[eq.notna()]

    return equity, eq, trades

# ---------------------------- Metrics ----------------------------
def compute_metrics(eq: pd.Series, trades: list, init_capital: float):
    # Total Return
    total_return = (eq.iloc[-1] / init_capital) - 1.0 if len(eq) else np.nan

    # Duration & CAGR
    if len(eq) >= 2:
        secs = (eq.index[-1] - eq.index[0]).total_seconds()
        years = secs / (365.25*24*3600)
        cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0 if years > 0 else np.nan
    else:
        cagr = np.nan

    # Max Drawdown and Time to Recover
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan
    ttr = None
    if len(eq):
        trough_idx = dd.idxmin() if dd.notna().any() else None
        if trough_idx is not None:
            prior_peak = roll_max.loc[trough_idx]
            after = eq[eq.index > trough_idx]
            recovered = after[after >= prior_peak]
            ttr = (recovered.index[0] - trough_idx) if len(recovered) else pd.NaT

    # Returns per bar for Sortino
    if len(eq) >= 2:
        rets = eq.pct_change().dropna()
        median_step = np.median(np.diff(rets.index.view('i8'))) / 1e9  # seconds
        periods_per_year = (365.25*24*3600) / median_step if median_step > 0 else np.nan
        downside = rets.copy(); downside[downside > 0] = 0
        downside_std = downside.std(ddof=1)
        mean_ret = rets.mean()
        sortino = ((mean_ret * periods_per_year) / (downside_std * math.sqrt(periods_per_year))
                   if pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year) else np.nan)
    else:
        sortino = np.nan

    # Trades-based stats
    closed = [t for t in trades if 'ret' in t]
    n_trades = len(closed)
    if n_trades:
        winrets = [t['ret'] for t in closed if t['ret'] > 0]
        losrets = [-t['ret'] for t in closed if t['ret'] < 0]  # absolute losses
        winrate = len(winrets) / n_trades if n_trades else np.nan
        gross_profit = sum(max(0, t.get('pnl', 0.0)) for t in closed)
        gross_loss = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        if len(losrets) > 0:
            avg_loss_R = np.mean(losrets)
            expectancy_R = np.mean([t['ret']/avg_loss_R for t in closed])
        else:
            expectancy_R = np.nan
    else:
        winrate = np.nan
        profit_factor = np.nan
        expectancy_R = np.nan

    calmar = (cagr / abs(max_dd)) if (pd.notna(cagr) and pd.notna(max_dd) and max_dd < 0) else np.nan

    return {
        "Total Return [%]": 100*((eq.iloc[-1] / init_capital) - 1.0) if len(eq) else np.nan,
        "CAGR [%]": 100*cagr if pd.notna(cagr) else np.nan,
        "Max Drawdown [%]": 100*max_dd if pd.notna(max_dd) else np.nan,
        "Calmar Ratio": calmar,
        "Sortino (ann.)": sortino,
        "Profit Factor": profit_factor,
        "Expectancy [R/trade]": expectancy_R,
        "Win Rate [%]": 100*winrate if pd.notna(winrate) else np.nan,
        "Number of Trades": n_trades,
        "Time to Recover MaxDD": str(ttr) if ttr is not None else "N/A",
    }

# ---------------------------- Optimization ----------------------------
def param_grid():
    """Yield parameter dicts for every combo in the OPT_RANGE_* lists."""
    for (rsi_w, os, ob, nw_w, nw_bw, com_bp, slip_bp) in itertools.product(
        OPT_RANGE_RSI_WINDOW,
        OPT_RANGE_OVERSOLD,
        OPT_RANGE_OVERBOUGHT,
        OPT_RANGE_NW_WINDOW,
        OPT_RANGE_NW_BANDWIDTH,
        OPT_RANGE_COMMISSION_BP,
        OPT_RANGE_SLIPPAGE_BP,
    ):
        yield {
            "rsi_window": int(rsi_w),
            "rsi_oversold": float(os),
            "rsi_overbought": float(ob),
            "nw_window": int(nw_w),
            "nw_bandwidth": float(nw_bw),
            "commission_bp": float(com_bp),
            "slippage_bp": float(slip_bp),
        }

def rank_key(row):
    """
    Sort by:
      1) Total Return [%] (DESC)
      2) Max Drawdown magnitude (ASC)
      3) Sortino (ann.) (DESC)
    """
    tr = row.get("Total Return [%]");   tr = -1e18 if pd.isna(tr) else tr
    dd = row.get("Max Drawdown [%]");   dd =  1e18 if pd.isna(dd) else dd
    so = row.get("Sortino (ann.)");     so = -1e18 if pd.isna(so) else so
    return (-tr, dd, -so)

# ---------------------------- Gates & Reporting ----------------------------
def make_multi_session_gate_with_day_block(sessions: List[Tuple[int, int]], blocked_weekdays: set) -> Callable[[pd.Timestamp], bool]:
    """Allow entries if hour within any session AND weekday not blocked."""
    ranges = list(sessions)
    blocked = set(blocked_weekdays)
    def _ok(ts: pd.Timestamp) -> bool:
        if ts.weekday() in blocked:
            return False
        h = int(ts.hour)
        for s, e in ranges:
            if (h >= s) and (h < e):
                return True
        return False
    return _ok

def print_report(metrics: dict, fpath: Path, df: pd.DataFrame, eq: pd.Series,
                 risk_exposure: float | None = None, sessions: List[Tuple[int,int]] = None,
                 blocked_weekdays: set = None):
    print("\n=== Backtest Report ===")
    print(f"File: {fpath.name}")
    print(f"Bars: {len(df):,}")
    if len(eq):
        print(f"From: {eq.index[0]}  To: {eq.index[-1]}")
    if risk_exposure is not None:
        print(f"Risk Exposure (fraction of equity per trade): {risk_exposure:.3f}")
    if sessions:
        lab = ", ".join(f"{s:02d}-{e:02d}" for s, e in sessions)
        print(f"Entry gating: profitable 2h windows -> [{lab}] (exits allowed anytime)")
    if blocked_weekdays:
        names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        blocked_str = ", ".join(names[i] for i in sorted(blocked_weekdays))
        print(f"Day gating: entries blocked on [{blocked_str}]")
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

# ---------------------------- Runner ---------------------------
def main():
    p = argparse.ArgumentParser(description="Single-CSV backtest (and optional optimizer): Nadaraya + StochRSI")
    p.add_argument("--csv", type=str, help="Path to CSV with columns datetime,open,high,low,close,volume")
    p.add_argument("--init_capital", type=float, default=10000.0)
    # CLI defaults mirror your base parameters:
    p.add_argument("--rsi_window", type=int, default=14)
    p.add_argument("--oversold", type=float, default=10.0)
    p.add_argument("--overbought", type=float, default=100.0)
    p.add_argument("--nw_window", type=int, default=10)
    p.add_argument("--nw_bandwidth", type=float, default=14.0)
    p.add_argument("--commission_bp", type=float, default=2.0)
    p.add_argument("--slippage_bp", type=float, default=0.0)
    # Risk knob exposed on CLI as well; default pulled from USER PANEL
    p.add_argument("--risk", type=float, default=RISK_EXPOSURE, help="Fraction of equity deployed per trade (e.g., 0.25, 1.0, 2.0)")
    p.add_argument("--opt", action="store_true", help="Run optimization using the USER PANEL ranges")
    args = p.parse_args()

    csv_path = (DATA_CSV or "").strip() or (args.csv or "").strip()
    if not csv_path:
        print("Please set DATA_CSV at the top OR pass --csv /path/file.csv", file=sys.stderr)
        sys.exit(2)

    fpath = Path(csv_path).expanduser()
    if not fpath.is_file():
        print(f"CSV not found: {fpath}", file=sys.stderr)
        sys.exit(2)

    try:
        df = ensure_cols(pd.read_csv(fpath), fpath)
    except Exception as e:
        print(f"Failed to load/validate CSV: {e}", file=sys.stderr)
        sys.exit(1)

    do_opt = args.opt or RUN_OPTIMIZATION
    risk_k = max(0.0, float(args.risk))
    entry_gate = make_multi_session_gate_with_day_block(PROFITABLE_SESSIONS_2H, BLOCKED_WEEKDAYS)

    if not do_opt:
        cfg = Config(
            init_capital=args.init_capital,
            rsi_window=args.rsi_window,
            rsi_oversold=args.oversold,
            rsi_overbought=args.overbought,
            nw_window=args.nw_window,
            nw_bandwidth=args.nw_bandwidth,
            commission_bp=args.commission_bp,
            slippage_bp=args.slippage_bp,
            risk_exposure=risk_k,
        )
        # Combined (all allowed days) — entries allowed only in profitable sessions AND not on blocked weekdays
        _, eq, trades = backtest_df(df, cfg, allow_entry_fn=entry_gate)
        metrics = compute_metrics(eq, trades, cfg.init_capital)
        print_report(metrics, fpath, df, eq,
                     risk_exposure=cfg.risk_exposure,
                     sessions=PROFITABLE_SESSIONS_2H,
                     blocked_weekdays=BLOCKED_WEEKDAYS)
        return

    # ----------------- Optimization mode (uses SAME entry gating) -----------------
    results = []
    combos = list(param_grid())
    total = len(combos)
    print(f"\n[Optimization] Testing {total:,} combinations (risk fixed at {risk_k:.3f}; entries gated to profitable 2h windows, Thursdays blocked)...")

    for idx, prm in enumerate(combos, 1):
        cfg = Config(
            init_capital=args.init_capital,
            rsi_window=prm["rsi_window"],
            rsi_oversold=prm["rsi_oversold"],
            rsi_overbought=prm["rsi_overbought"],
            nw_window=prm["nw_window"],
            nw_bandwidth=prm["nw_bandwidth"],
            commission_bp=prm["commission_bp"],
            slippage_bp=prm["slippage_bp"],
            risk_exposure=risk_k,   # keep risk fixed across grid
        )
        _, eq, trades = backtest_df(df, cfg, allow_entry_fn=entry_gate)
        m = compute_metrics(eq, trades, cfg.init_capital)
        row = {
            "RSI_window": cfg.rsi_window,
            "Oversold": cfg.rsi_oversold,
            "Overbought": cfg.rsi_overbought,
            "NW_window": cfg.nw_window,
            "NW_bandwidth": cfg.nw_bandwidth,
            "Commission_bps": cfg.commission_bp,
            "Slippage_bps": cfg.slippage_bp,
            "Risk": cfg.risk_exposure,
        }
        row.update(m)
        results.append(row)

        if idx % max(1, total // 20) == 0:
            print(f"  ... {idx}/{total} ({idx/total:.0%})")

    res_df = pd.DataFrame(results)
    res_df["_rk"] = res_df.apply(rank_key, axis=1)
    res_sorted = res_df.sort_values("_rk").drop(columns=["_rk"]).reset_index(drop=True)

    print(f"\n=== Optimization Top {min(OPT_TOP_N, len(res_sorted))} (by Return↓, MaxDD↑, Sortino↓) ===")
    for i in range(min(OPT_TOP_N, len(res_sorted))):
        r = res_sorted.iloc[i].to_dict()
        print(f"\n--- Rank #{i+1} ---")
        print("Parameters:")
        print(f"  RSI_window: {int(r['RSI_window'])}")
        print(f"  Oversold: {r['Oversold']}")
        print(f"  Overbought: {r['Overbought']}")
        print(f"  NW_window: {int(r['NW_window'])}")
        print(f"  NW_bandwidth: {float(r['NW_bandwidth'])}")
        print(f"  Commission_bps: {float(r['Commission_bps'])}")
        print(f"  Slippage_bps: {float(r['Slippage_bps'])}")
        print(f"  Risk (fraction of equity): {float(r['Risk']):.3f}")
        print("Metrics:")
        for k in ["Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
                  "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"]:
            v = r[k]
            if isinstance(v, (int, np.integer)):
                print(f"  {k}: {v}")
            elif isinstance(v, float) and not pd.isna(v):
                if " [%]" in k:
                    print(f"  {k}: {v:,.2f}")
                elif k in ("Calmar Ratio","Sortino (ann.)","Profit Factor","Expectancy [R/trade]"):
                    print(f"  {k}: {v:,.4f}")
                else:
                    print(f"  {k}: {v:,.6f}")
            else:
                print(f"  {k}: {v}")

    if len(res_sorted):
        best = res_sorted.iloc[0]
        print("\n=== Best Config (copy/paste into single-run args if you want) ===")
        print(f"RSI_window: {int(best['RSI_window'])}")
        print(f"Oversold: {best['Oversold']}")
        print(f"Overbought: {best['Overbought']}")
        print(f"NW_window: {int(best['NW_window'])}")
        print(f"NW_bandwidth: {float(best['NW_bandWIDTH'])}")
        print(f"Commission_bps: {float(best['Commission_bps'])}")
        print(f"Slippage_bps: {float(best['Slippage_bps'])}")
        print(f"Risk: {float(best['Risk']):.3f}")

if __name__ == "__main__":
    main()
