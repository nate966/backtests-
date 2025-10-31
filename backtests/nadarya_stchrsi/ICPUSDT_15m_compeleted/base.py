#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-CSV Backtester: Nadaraya + StochRSI
Signals read on CLOSE; orders execute at NEXT bar OPEN.
Strategy (exact to your pseudocode):
- If not in_position:
    - LONG if (nadarya_buy_signal) OR (StochRSI <= oversold)  [once]
    - SHORT if (nadarya_sell_signal) OR (StochRSI >= overbought) [once]
- If in_position:
    - If long:  exit if (nadarya_sell_signal) OR (StochRSI >= overbought) occurred >= 2 times since entry
    - If short: exit if (nadarya_buy_signal)  OR (StochRSI <= oversold)  occurred >= 2 times since entry
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, sys, math
import numpy as np
import pandas as pd

# ===================== CONFIG (PASTE HERE) =====================
# PASTE YOUR SINGLE CSV FILE PATH BETWEEN THE QUOTES:
DATA_CSV = r"/Users/nathan/Documents/Quant/backtesting_env/lab/4_nadarya_watson_algo/ICPUSDT_15m/binance_ICPUSDT_15m_52w.csv"  # e.g., r"/Users/nathan/Documents/…/ADAUSDT_15m.csv"
# If left empty "", pass --csv on the command line.
# ===============================================================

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
    """
    Gaussian Nadaraya–Watson regression over a rolling window.
    """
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
    Warning-safe: explicit booleans, no .fillna on object arrays.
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
    rsi_window: int = 14
    rsi_oversold: float = 20.0   # or 0.2 -> auto-scales to 20
    rsi_overbought: float = 80.0 # or 0.8 -> auto-scales to 80
    nw_window: int = 50
    nw_bandwidth: float = 8.0
    commission_bp: float = 0.0   # per side (bps)
    slippage_bp: float = 0.0     # per side (bps)

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold *= 100.0
        cfg.rsi_overbought *= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_bp + cfg.slippage_bp) / 10000.0
    return 1.0 - per_side

def backtest_df(df: pd.DataFrame, cfg: Config):
    _scale_thresholds(cfg)
    c_mult = _cost_multiplier(cfg)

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

    trades = []  # each: {'side','entry_time','entry_px','exit_time','exit_px','ret','pnl'}

    # Iterate bars, execute at NEXT bar open
    for i in range(1, len(df)-1):
        row = df.loc[i]
        next_open = float(df.loc[i+1, 'open'])

        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= cfg.rsi_overbought
        is_under = srsi <= cfg.rsi_oversold

        if not in_position:
            # ENTER
            if n_buy or is_under:
                in_position = True
                long_pos = True
                entry_px = next_open / c_mult  # entry cost (long)
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':df.loc[i+1,'datetime'],'entry_px':entry_px})
            elif n_sell or is_over:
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
                    exit_px = exit_px_raw * c_mult  # exit cost (long)
                    ret = (exit_px / entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / c_mult  # exit cost (short)
                    ret = (entry_px / exit_px) - 1.0

                pnl = equity * ret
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
        pnl = equity * ret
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
        if years > 0:
            cagr = (eq.iloc[-1] / init_capital) ** (1/years) - 1.0
        else:
            cagr = np.nan
    else:
        cagr = np.nan

    # Max Drawdown and Time to Recover
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max.replace(0, np.nan)
    max_dd = float(dd.min()) if len(dd) else np.nan
    # TTR: from trough at max DD to first time equity recovers prior peak
    ttr = None
    if len(eq):
        trough_idx = dd.idxmin() if dd.notna().any() else None
        if trough_idx is not None:
            # previous peak value
            prior_peak = roll_max.loc[trough_idx]
            # find first time after trough where eq >= prior_peak
            after = eq[eq.index > trough_idx]
            recovered = after[after >= prior_peak]
            if len(recovered):
                ttr_delta = recovered.index[0] - trough_idx
                ttr = ttr_delta
            else:
                ttr = pd.NaT

    # Returns per bar for Sortino
    if len(eq) >= 2:
        rets = eq.pct_change().dropna()
        # infer bar frequency to annualize
        median_step = np.median(np.diff(rets.index.view('i8'))) / 1e9  # seconds
        if median_step <= 0:
            periods_per_year = np.nan
        else:
            periods_per_year = (365.25*24*3600) / median_step
        downside = rets.copy()
        downside[downside > 0] = 0
        downside_std = downside.std(ddof=1)
        mean_ret = rets.mean()
        if pd.notna(downside_std) and downside_std > 0 and pd.notna(periods_per_year):
            sortino = (mean_ret * periods_per_year) / (downside_std * math.sqrt(periods_per_year))
        else:
            sortino = np.nan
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

        # Expectancy in R/trade (R = average absolute loss return)
        if len(losrets) > 0:
            avg_loss_R = np.mean(losrets)  # average loss magnitude in return space
            expectancy_R = np.mean([t['ret']/avg_loss_R for t in closed])  # mean of normalized returns
        else:
            expectancy_R = np.nan
    else:
        winrate = np.nan
        profit_factor = np.nan
        expectancy_R = np.nan

    # Calmar = CAGR / |MaxDD|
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
        "Time to Recover MaxDD": str(ttr) if ttr is not None else "N/A",
    }

# ---------------------------- Runner ---------------------------
def main():
    p = argparse.ArgumentParser(description="Single-CSV backtest: Nadaraya + StochRSI")
    p.add_argument("--csv", type=str, help="Path to CSV with columns datetime,open,high,low,close,volume")
    p.add_argument("--init_capital", type=float, default=10000.0)
    p.add_argument("--rsi_window", type=int, default=14)
    p.add_argument("--oversold", type=float, default=20.0)
    p.add_argument("--overbought", type=float, default=80.0)
    p.add_argument("--nw_window", type=int, default=50)
    p.add_argument("--nw_bandwidth", type=float, default=8.0)
    p.add_argument("--commission_bp", type=float, default=0.0)
    p.add_argument("--slippage_bp", type=float, default=0.0)
    args = p.parse_args()

    csv_path = DATA_CSV.strip() or (args.csv or "").strip()
    if not csv_path:
        print("Please set DATA_CSV at the top OR pass --csv /path/file.csv", file=sys.stderr)
        sys.exit(2)

    fpath = Path(csv_path).expanduser()
    if not fpath.is_file():
        print(f"CSV not found: {fpath}", file=sys.stderr)
        sys.exit(2)

    cfg = Config(
        init_capital=args.init_capital,
        rsi_window=args.rsi_window,
        rsi_oversold=args.oversold,
        rsi_overbought=args.overbought,
        nw_window=args.nw_window,
        nw_bandwidth=args.nw_bandwidth,
        commission_bp=args.commission_bp,
        slippage_bp=args.slippage_bp,
    )

    try:
        df = ensure_cols(pd.read_csv(fpath), fpath)
    except Exception as e:
        print(f"Failed to load/validate CSV: {e}", file=sys.stderr)
        sys.exit(1)

    equity_final, eq, trades = backtest_df(df, cfg)
    metrics = compute_metrics(eq, trades, cfg.init_capital)

    # -------- Print report --------
    print("\n=== Backtest Report ===")
    print(f"File: {fpath.name}")
    print(f"Bars: {len(df):,}")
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

if __name__ == "__main__":
    main()
