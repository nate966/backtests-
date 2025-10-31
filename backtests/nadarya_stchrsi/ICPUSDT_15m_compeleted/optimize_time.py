#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-CSV Backtester — Nadaraya + StochRSI
(24/7 entries; no hourly gating) + Auto Weekday Reports

Strategy logic unchanged:
- Enter LONG if (NW buy) OR (StochRSI <= oversold)
- Enter SHORT if (NW sell) OR (StochRSI >= overbought)
- While in position: exit when the opposite NW signal OR 2 hits of the opposite StochRSI threshold occur.
- Signals read on CLOSE; orders execute at NEXT bar OPEN.

Automatic outputs (no flags needed):
- Baseline (all days)
- Per-weekday runs (Mon..Sun), gating NEW entries by weekday of the signal bar; exits always allowed.
- Ranked summary table of weekdays by performance.
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, sys, math
import numpy as np
import pandas as pd

# ===================== USER PANEL =====================
DATA_CSV = r"/Users/nathan/Documents/Quant/backtesting_env/lab/4_nadarya_watson_algo/ICPUSDT_15m/binance_ICPUSDT_15m_52w.csv"

# Fixed best parameters you provided
BEST_RSI_WINDOW     = 14
BEST_OVERSOLD       = 10.0
BEST_OVERBOUGHT     = 70.0
BEST_NW_WINDOW      = 20
BEST_NW_BANDWIDTH   = 9.0
BEST_COMMISSION_BP  = 2.0
BEST_SLIPPAGE_BP    = 0.0

# ===== Risk knob (linear exposure scaler) =====
RISK_MULT = 0.15   # >= 0.0; 1.0 = current behavior, 0.5 = half size, 2.0 = 2x exposure
# =============================================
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
    rsi_window: int = BEST_RSI_WINDOW
    rsi_oversold: float = BEST_OVERSOLD
    rsi_overbought: float = BEST_OVERBOUGHT
    nw_window: int = BEST_NW_WINDOW
    nw_bandwidth: float = BEST_NW_BANDWIDTH
    commission_bp: float = BEST_COMMISSION_BP
    slippage_bp: float = BEST_SLIPPAGE_BP
    risk_mult: float = RISK_MULT   # exposure scaler (>= 0.0)

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold *= 100.0
        cfg.rsi_overbought *= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_bp + cfg.slippage_bp) / 10000.0
    return 1.0 - per_side

def backtest_df(df: pd.DataFrame, cfg: Config, allowed_entry_weekdays: set[int] | None = None):
    """
    24/7 entries by default (no gating). If allowed_entry_weekdays is provided,
    NEW entries are only opened when the *signal bar's* weekday (0=Mon..6=Sun) is in the set.
    Exits are always allowed.
    """
    _scale_thresholds(cfg)
    c_mult = _cost_multiplier(cfg)
    risk_k = max(0.0, float(cfg.risk_mult))  # guard against negatives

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

    trades = []

    # Iterate bars, execute at NEXT bar open
    for i in range(1, len(df)-1):
        row = df.loc[i]
        next_open = float(df.loc[i+1, 'open'])

        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= cfg.rsi_overbought
        is_under = srsi <= cfg.rsi_oversold

        # Weekday gate for entries (based on the *signal* bar's weekday)
        day_ok = True
        if allowed_entry_weekdays is not None:
            day_ok = int(pd.Timestamp(row['datetime']).weekday()) in allowed_entry_weekdays

        if not in_position:
            if day_ok and (n_buy or is_under):
                in_position = True
                long_pos = True
                entry_px = next_open / c_mult
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
            elif day_ok and (n_sell or is_over):
                in_position = True
                long_pos = False
                entry_px = next_open * c_mult
                overbought_hits = int(is_over)
                oversold_hits = 0
                trades.append({'side':'SHORT','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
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
                    exit_px = exit_px_raw * c_mult
                    ret = (exit_px / entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / c_mult
                    ret = (entry_px / exit_px) - 1.0

                # Apply risk multiplier to realized return
                pnl = equity * (ret * risk_k)
                equity += pnl
                trades[-1].update({'exit_time':df.loc[i+1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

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
        pnl = equity * (ret * risk_k)   # Apply risk on the final leg too
        equity += pnl
        trades[-1].update({'exit_time':df.loc[len(df)-1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

    eq = pd.Series(equity_curve, index=pd.to_datetime(eq_time)).sort_index()
    eq = eq[eq.notna()]
    return equity, eq, trades

# ---------------------------- Metrics & Printing ----------------------------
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

    ttr = None
    if len(eq):
        trough_idx = dd.idxmin() if dd.notna().any() else None
        if trough_idx is not None:
            prior_peak = roll_max.loc[trough_idx]
            after = eq[eq.index > trough_idx]
            recovered = after[after >= prior_peak]
            ttr = (recovered.index[0] - trough_idx) if len(recovered) else pd.NaT

    if len(eq) >= 2:
        rets = eq.pct_change().dropna()
        median_step = np.median(np.diff(rets.index.view('i8'))) / 1e9
        periods_per_year = (365.25*24*3600) / median_step if median_step > 0 else np.nan
        downside = rets.copy(); downside[downside > 0] = 0
        downside_std = downside.std(ddof=1)
        mean_ret = rets.mean()
        sortino = (mean_ret * periods_per_year) / (downside_std * math.sqrt(periods_per_year)) \
                  if pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year) else np.nan
    else:
        sortino = np.nan

    closed = [t for t in trades if 'ret' in t]
    n_trades = len(closed)
    if n_trades:
        winrets = [t['ret'] for t in closed if t['ret'] > 0]
        losrets = [-t['ret'] for t in closed if t['ret'] < 0]
        winrate = len(winrets) / n_trades if n_trades else np.nan
        gross_profit = sum(max(0, t.get('pnl', 0.0)) for t in closed)
        gross_loss = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        expectancy_R = (np.mean([t['ret']/np.mean(losrets) for t in closed])
                        if len(losrets) > 0 else np.nan)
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

def print_report(metrics: dict, fpath: Path, df: pd.DataFrame, eq: pd.Series, header: str | None = None):
    if header:
        print(header)
    print("\n=== Backtest Report ===")
    print(f"File: {fpath.name}")
    print(f"Bars: {len(df):,}")
    if len(eq):
        print(f"From: {eq.index[0]}  To: {eq.index[-1]}")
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

# ---------------------------- Runner ----------------------------
def main():
    p = argparse.ArgumentParser(description="Backtest — 24/7 entries + automatic weekday runs")
    p.add_argument("--csv", type=str, help="CSV with columns datetime,open,high,low,close,volume")
    p.add_argument("--init_capital", type=float, default=10000.0)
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

    cfg = Config(init_capital=args.init_capital)

    # Baseline: all days (no day gate)
    _, eq_all, trades_all = backtest_df(df, cfg, allowed_entry_weekdays=None)
    m_all = compute_metrics(eq_all, trades_all, cfg.init_capital)
    print_report(m_all, fpath, df, eq_all, header="--- Backtest (All days / baseline) ---")

    # Per-weekday tests (0=Mon ... 6=Sun)
    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    perday_rows = []
    for wd in range(7):
        _, eq_d, trades_d = backtest_df(df, cfg, allowed_entry_weekdays={wd})
        m_d = compute_metrics(eq_d, trades_d, cfg.init_capital)
        print_report(m_d, fpath, df, eq_d, header=f"--- Backtest (Only entries on {weekday_names[wd]}) ---")
        row = {"Weekday": weekday_names[wd]}
        row.update(m_d)
        perday_rows.append(row)

    # Rank by Total Return [%] (desc), then Max Drawdown (less negative is better), then Sortino (desc)
    def rank_key(row):
        tr = row.get("Total Return [%]"); tr = -1e18 if pd.isna(tr) else tr
        dd = row.get("Max Drawdown [%]"); dd =  1e18 if pd.isna(dd) else dd
        so = row.get("Sortino (ann.)");   so = -1e18 if pd.isna(so) else so
        return (-tr, dd, -so)

    res_df = pd.DataFrame(perday_rows)
    res_df["_rk"] = res_df.apply(rank_key, axis=1)
    res_sorted = res_df.sort_values("_rk").drop(columns=["_rk"]).reset_index(drop=True)

    # Pretty print summary table
    print("\n=== Weekday Optimization — Ranked Summary (best at top) ===")
    cols = ["Weekday","Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
            "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"]
    cols = [c for c in cols if c in res_sorted.columns]
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(res_sorted[cols].to_string(index=False))

    if len(res_sorted):
        best_row = res_sorted.iloc[0].to_dict()
        print("\n=== Best Weekday (Entries-Only) ===")
        print(f"Weekday: {best_row['Weekday']}")
        for k in cols[1:]:
            v = best_row.get(k)
            print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
