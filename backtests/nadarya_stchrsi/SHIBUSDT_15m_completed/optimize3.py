#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-CSV Backtester: Nadaraya–Watson + StochRSI
Entries allowed ONLY in profitable 3h windows AND on profitable weekdays (Tue–Sat); exits allowed anytime.
Also prints per-weekday results for the allowed set.

Signals read on CLOSE; orders execute at NEXT bar OPEN.

ENTRY/EXIT (exact to your pseudocode):
- If not in_position:
    - go LONG if (nadarya_buy_signal) OR (StochRSI <= oversold) [once]
    - else go SHORT if (nadarya_sell_signal) OR (StochRSI >= overbought) [once]
- If in_position:
    - If long:  exit if (nadarya_sell_signal) OR (StochRSI >= overbought) occurred >= 2 times since entry
    - If short: exit if (nadarya_buy_signal)  OR (StochRSI <= oversold)  occurred >= 2 times since entry

    
    
    
    === Backtest Report (Entries limited to profitable weekdays & 3h sessions; exits anytime) ===
File: binance_SHIBUSDT_15m_52w.csv
Bars: 34,949
From: 2024-10-24 18:15:00+00:00  To: 2025-10-23 19:00:00+00:00
Allowed weekdays: [Tue, Wed, Thu, Fri, Sat]
Entry windows:    [00-03, 06-09, 12-15, 15-18, 18-21, 21-24]

Parameters:
  RSI_window=7, oversold=15.0, overbought=100.0
  NW_window=30, NW_bandwidth=14.0
  Commission_bps=2.0, Slippage_bps=0.0
  Risk (fraction of equity per trade)=0.225

Metrics:
Total Return [%]: 67.02
CAGR [%]: 67.31
Max Drawdown [%]: -5.09
Calmar Ratio: 13.2151
Sortino (ann.): 5.4626
Profit Factor: 1.2667
Expectancy [R/trade]: 0.1198
Win Rate [%]: 55.67
Number of Trades: 2238
Time to Recover MaxDD: 0 days 01:45:00
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, sys, math
from typing import Optional, List, Callable, Tuple, Set
import numpy as np
import pandas as pd

# ===================== USER PANEL =====================
# Set your CSV here (or pass --csv on CLI)
DATA_CSV = r"/Users/nathan/Documents/Quant/backtesting_env/lab/4_nadarya_watson_algo/SHIBUSDT_15m/binance_SHIBUSDT_15m_52w.csv"

# Default parameters — your Rank #1 combo
DEFAULT_INIT_CAPITAL  = 10_000.0
DEFAULT_RSI_WINDOW    = 7
DEFAULT_OVERSOLD      = 15.0     # if <=1 it will auto-scale to %
DEFAULT_OVERBOUGHT    = 100.0    # if <=1 it will auto-scale to %
DEFAULT_NW_WINDOW     = 30
DEFAULT_NW_BANDWIDTH  = 14.0
DEFAULT_COMMISSION_BP = 2.0      # per-side (bps)
DEFAULT_SLIPPAGE_BP   = 0.0      # per-side (bps)
DEFAULT_RISK_FRACTION = 0.225      # fraction of equity deployed per trade

# Profitable 3h sessions from your report:
# 00-03, 06-09, 12-15, 15-18, 18-21, 21-24
PROFITABLE_SESSIONS_3H: List[Tuple[int, int]] = [
    (0, 3), (6, 9), (12, 15), (15, 18), (18, 21), (21, 24)
]

# Remove unprofitable weekdays: keep Tue–Sat only (0=Mon .. 6=Sun)
ALLOWED_WEEKDAYS: Set[int] = {1, 2, 3, 4, 5}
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
    init_capital: float = DEFAULT_INIT_CAPITAL
    rsi_window: int = DEFAULT_RSI_WINDOW
    rsi_oversold: float = DEFAULT_OVERSOLD   # or 0.2 -> auto-scales to 20
    rsi_overbought: float = DEFAULT_OVERBOUGHT # or 0.8 -> auto-scales to 80
    nw_window: int = DEFAULT_NW_WINDOW
    nw_bandwidth: float = DEFAULT_NW_BANDWIDTH
    commission_bp: float = DEFAULT_COMMISSION_BP   # per side (bps)
    slippage_bp: float = DEFAULT_SLIPPAGE_BP       # per side (bps)
    risk_exposure: float = DEFAULT_RISK_FRACTION   # fraction of equity per trade (0..∞, 1.0 = 100%)

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold *= 100.0
        cfg.rsi_overbought *= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_bp + cfg.slippage_bp) / 10000.0
    return 1.0 - per_side

def backtest_df(
    df: pd.DataFrame,
    cfg: Config,
    allow_entry_fn: Optional[Callable[[pd.Timestamp], bool]] = None
):
    """
    Signals read at bar i close; orders filled at bar i+1 open.
    If allow_entry_fn is provided, entries are ONLY allowed when allow_entry_fn(bar_close_time) is True.
    Exits/management are always allowed.
    """
    _scale_thresholds(cfg)
    c_mult = _cost_multiplier(cfg)
    risk_k = max(0.0, float(cfg.risk_exposure))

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
                entry_px = next_open / c_mult  # long entry cost
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
            elif allowed and (n_sell or is_over):
                in_position = True
                long_pos = False
                entry_px = next_open * c_mult  # short entry cost
                overbought_hits = int(is_over)
                oversold_hits = 0
                trades.append({'side':'SHORT','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
        else:
            # Update counters while in position
            oversold_hits += int(is_under)
            overbought_hits += int(is_over)

            exit_now = (n_sell or (overbought_hits >= 2)) if long_pos else (n_buy or (oversold_hits >= 2))
            if exit_now:
                exit_px_raw = next_open
                if long_pos:
                    exit_px = exit_px_raw * c_mult  # long exit cost
                    ret = (exit_px / entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / c_mult  # short exit cost
                    ret = (entry_px / exit_px) - 1.0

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

    # Equity series
    eq = pd.Series(equity_curve, index=pd.to_datetime(eq_time)).sort_index()
    eq = eq[eq.notna()]
    return equity, eq, trades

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
        sortino = ((mean_ret * periods_per_year) / (downside_std * math.sqrt(periods_per_year))
                   if pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year) else np.nan)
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

# ---------------------------- Gates & Printing ----------------------------
def make_weekdayset_and_session_gate(allowed_days: Set[int], sessions: List[Tuple[int, int]]) -> Callable[[pd.Timestamp], bool]:
    """Entries allowed only if weekday in allowed_days AND hour inside any session [start,end)."""
    allowed = set(int(d) for d in allowed_days)
    ranges = [(int(s), int(e)) for s, e in sessions]
    def _ok(ts: pd.Timestamp) -> bool:
        if ts.weekday() not in allowed:
            return False
        h = int(ts.hour)
        for s, e in ranges:
            if (h >= s) and (h < e):
                return True
        return False
    return _ok

def print_combined_report(df: pd.DataFrame, cfg: Config, sessions: List[Tuple[int,int]], allowed_days: Set[int], fpath: Path):
    gate = make_weekdayset_and_session_gate(allowed_days, sessions)
    _, eq, trades = backtest_df(df, cfg, allow_entry_fn=gate)
    m = compute_metrics(eq, trades, cfg.init_capital)

    print("\n=== Backtest Report (Entries limited to profitable weekdays & 3h sessions; exits anytime) ===")
    print(f"File: {fpath.name}")
    print(f"Bars: {len(df):,}")
    if len(eq):
        print(f"From: {eq.index[0]}  To: {eq.index[-1]}")
    lab = ", ".join(f"{s:02d}-{e:02d}" for s, e in sessions)
    names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    days_lab = ", ".join(names[d] for d in sorted(allowed_days))
    print(f"Allowed weekdays: [{days_lab}]")
    print(f"Entry windows:    [{lab}]")
    print("\nParameters:")
    print(f"  RSI_window={cfg.rsi_window}, oversold={cfg.rsi_oversold}, overbought={cfg.rsi_overbought}")
    print(f"  NW_window={cfg.nw_window}, NW_bandwidth={cfg.nw_bandwidth}")
    print(f"  Commission_bps={cfg.commission_bp}, Slippage_bps={cfg.slippage_bp}")
    print(f"  Risk (fraction of equity per trade)={cfg.risk_exposure:.3f}")
    print("\nMetrics:")
    for k, v in m.items():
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

def print_weekday_table(df: pd.DataFrame, cfg: Config, sessions: List[Tuple[int,int]], allowed_days: Set[int]):
    names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    rows = []
    for d in sorted(allowed_days):
        gate = make_weekdayset_and_session_gate({d}, sessions)
        _, eq_d, trades_d = backtest_df(df, cfg, allow_entry_fn=gate)
        m = compute_metrics(eq_d, trades_d, cfg.init_capital)
        rows.append({
            "Day": names[d],
            "Total Return [%]": m["Total Return [%]"],
            "CAGR [%]": m["CAGR [%]"],
            "Max Drawdown [%]": m["Max Drawdown [%]"],
            "Sortino (ann.)": m["Sortino (ann.)"],
            "Win Rate [%]": m["Win Rate [%]"],
            "Number of Trades": m["Number of Trades"],
        })
    tbl = pd.DataFrame(rows)
    pd.set_option('display.width', 140)
    print("\n=== Per-Weekday Results (Only profitable weekdays; entries also gated to profitable 3h sessions; exits anytime) ===")
    print(tbl.to_string(index=False))

# ---------------------------- Runner ---------------------------
def main():
    p = argparse.ArgumentParser(description="Single-CSV backtest: NW + StochRSI (profitable weekdays & 3h sessions)")
    p.add_argument("--csv", type=str, help="Path to CSV with columns datetime,open,high,low,close,volume")
    p.add_argument("--init_capital", type=float, default=DEFAULT_INIT_CAPITAL)
    p.add_argument("--rsi_window", type=int, default=DEFAULT_RSI_WINDOW)
    p.add_argument("--oversold", type=float, default=DEFAULT_OVERSOLD)
    p.add_argument("--overbought", type=float, default=DEFAULT_OVERBOUGHT)
    p.add_argument("--nw_window", type=int, default=DEFAULT_NW_WINDOW)
    p.add_argument("--nw_bandwidth", type=float, default=DEFAULT_NW_BANDWIDTH)
    p.add_argument("--commission_bp", type=float, default=DEFAULT_COMMISSION_BP)
    p.add_argument("--slippage_bp", type=float, default=DEFAULT_SLIPPAGE_BP)
    p.add_argument("--risk", type=float, default=DEFAULT_RISK_FRACTION, help="Fraction of equity deployed per trade (e.g., 0.25, 1.0, 2.0)")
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

    cfg = Config(
        init_capital=args.init_capital,
        rsi_window=args.rsi_window,
        rsi_oversold=args.oversold,
        rsi_overbought=args.overbought,
        nw_window=args.nw_window,
        nw_bandwidth=args.nw_bandwidth,
        commission_bp=args.commission_bp,
        slippage_bp=args.slippage_bp,
        risk_exposure=max(0.0, float(args.risk)),
    )

    # Combined report with entries restricted to profitable weekdays & sessions
    print_combined_report(df, cfg, PROFITABLE_SESSIONS_3H, ALLOWED_WEEKDAYS, fpath)

    # Per-weekday breakdown for the allowed days only
    print_weekday_table(df, cfg, PROFITABLE_SESSIONS_3H, ALLOWED_WEEKDAYS)

if __name__ == "__main__":
    main()
