#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Single-CSV Backtest (Fixed Params + Risk Knob): Nadaraya + StochRSI

Runs ONE backtest on a single CSV using your best parameters and a simple *risk knob*:

  risk_exposure  ∈  [0, +∞)   (default: 1.0)
    - Interpreted as the FRACTION of equity deployed per trade (e.g., 0.25 = 25% of equity).
    - P&L per trade is scaled by this factor. 0 disables trading P&L; 1.0 matches previous behavior.
    - Values >1.0 simulate leverage (use with care).

Best params (from your post):
  RSI_window     = 7
  Oversold       = 10
  Overbought     = 90
  NW_window      = 30
  NW_bandwidth   = 6.0
  Commission_bps = 0.0
  Slippage_bps   = 0.0

  
=== Backtest: Nadaraya + StochRSI (Fixed Best Params + Risk Knob) ===
File: binance_ADAUSDT_15m_52w.csv
Period: 2024-10-24 18:15:00+00:00  →  2025-10-23 18:30:00+00:00  (bars: 34946)

Parameters:
  RSI_window=7, Oversold=10.0, Overbought=90.0
  NW_window=30, NW_bandwidth=6.0
  Commission_bps=0.0, Slippage_bps=0.0
  Init Capital=10,000.00
  Risk Exposure=0.180 (fraction of equity per trade)

 Total Return [%]   CAGR [%]  Max Drawdown [%]  Calmar Ratio  Sortino (ann.)  Profit Factor  Expectancy [R/trade]  Win Rate [%]  Number of Trades
       119.512682 120.101198         -5.096863     23.563750        6.981784       1.247876              0.117085     53.545394              4527
"""

from dataclasses import dataclass
from pathlib import Path
import argparse, sys, math
import numpy as np
import pandas as pd

# ===================== CONFIG (EDIT HERE IF NEEDED) =====================
DATA_CSV = r"ADAUSDT_15m/binance_ADAUSDT_15m_52w.csv"
INIT_CAPITAL = 10_000.0
DEFAULT_RISK_EXPOSURE = 0.18  # 1.0 = 100% of equity per trade (previous behavior)
# =======================================================================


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
    init_capital: float = INIT_CAPITAL
    rsi_window: int = 7
    rsi_oversold: float = 10.0   # or 0.10 -> auto-scales to 10
    rsi_overbought: float = 90.0 # or 0.90 -> auto-scales to 90
    nw_window: int = 30
    nw_bandwidth: float = 6.0
    commission_bp: float = 0.0   # per side (bps)
    slippage_bp: float = 0.0     # per side (bps)
    risk_exposure: float = DEFAULT_RISK_EXPOSURE  # FRACTION of equity deployed per trade (can be >1 for leverage)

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

    d = df.copy().sort_values('datetime').reset_index(drop=True)

    d['stoch_rsi'] = stoch_rsi(d['close'], cfg.rsi_window, cfg.rsi_window)
    d['nw'] = nadaraya_watson(d['close'], cfg.nw_window, cfg.nw_bandwidth)
    sig = nw_signals(d['close'], d['nw'])
    d = pd.concat([d, sig], axis=1)

    in_position = False
    long_pos = False
    entry_px = np.nan
    oversold_hits = 0
    overbought_hits = 0

    equity = cfg.init_capital
    equity_curve = [equity]
    eq_time = [d.loc[0, 'datetime'] if len(d) else None]

    trades = []

    # clamp risk_exposure to non-negative
    risk = max(0.0, float(cfg.risk_exposure))

    for i in range(1, len(d)-1):
        row = d.loc[i]
        next_open = float(d.loc[i+1, 'open'])

        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= cfg.rsi_overbought
        is_under = srsi <= cfg.rsi_oversold

        if not in_position:
            if n_buy or is_under:
                in_position = True
                long_pos = True
                entry_px = next_open / c_mult
                oversold_hits = int(is_under)
                overbought_hits = 0
                trades.append({'side':'LONG','entry_time':d.loc[i+1,'datetime'],'entry_px':entry_px, 'risk_exposure': risk})
            elif n_sell or is_over:
                in_position = True
                long_pos = False
                entry_px = next_open * c_mult
                overbought_hits = int(is_over)
                oversold_hits = 0
                trades.append({'side':'SHORT','entry_time':d.loc[i+1,'datetime'],'entry_px':entry_px, 'risk_exposure': risk})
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

                # --- RISK KNOB: scale the P&L impact by risk_exposure (fraction of equity deployed) ---
                pnl = equity * ret * risk
                equity += pnl
                trades[-1].update({'exit_time':d.loc[i+1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

                in_position = False
                long_pos = False
                entry_px = np.nan
                oversold_hits = 0
                overbought_hits = 0

        equity_curve.append(equity)
        eq_time.append(d.loc[i, 'datetime'])

    # Liquidate at end if still in position
    if in_position and len(d):
        last_close = float(d.loc[len(d)-1, 'close'])
        if long_pos:
            exit_px = last_close * c_mult
            ret = (exit_px / entry_px) - 1.0
        else:
            exit_px = last_close / c_mult
            ret = (entry_px / exit_px) - 1.0
        pnl = equity * ret * risk
        equity += pnl
        trades[-1].update({'exit_time':d.loc[len(d)-1,'datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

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
        gross_loss = -sum(min(0, t.get('pnl', 0.0)) for t in closed)
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
        expectancy_R = (np.mean([t['ret']/np.mean(losrets) for t in closed]) if len(losrets) > 0 else np.nan)
    else:
        winrate = np.nan; profit_factor = np.nan; expectancy_R = np.nan

    calmar = (cagr / abs(max_dd)) if (pd.notna(cagr) and pd.notna(max_dd) and max_dd < 0) else np.nan

    return {
        "Total Return [%]": 100*total_return if pd.notna(total_return) else np.nan,
        "CAGR [%]": 100*cagr if pd.notna(cagr) else np.nan,
        "Max Drawdown [%]": 100*max_dd if pd.notna(max_dd) else np.nan,  # negative (e.g., -25.6)
        "Calmar Ratio": calmar,
        "Sortino (ann.)": sortino,
        "Profit Factor": profit_factor,
        "Expectancy [R/trade]": expectancy_R,
        "Win Rate [%]": 100*winrate if pd.notna(winrate) else np.nan,
        "Number of Trades": n_trades,
    }

# ---------------------------- Runner (Fixed Params) ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Single-CSV Backtest (Fixed Params + Risk Knob): Nadaraya + StochRSI")
    ap.add_argument("--csv", type=str, help="Path to CSV (overrides DATA_CSV)")
    ap.add_argument("--init_capital", type=float, default=INIT_CAPITAL)
    ap.add_argument("--risk", type=float, default=DEFAULT_RISK_EXPOSURE,
                    help="Fraction of equity deployed per trade (e.g., 0.25=25%%, 1.0=100%%, >1.0=leverage).")
    args = ap.parse_args()

    csv_path = (args.csv or DATA_CSV).strip()
    if not csv_path:
        print("Please set DATA_CSV at top or pass --csv /path/file.csv", file=sys.stderr); sys.exit(2)
    fpath = Path(csv_path).expanduser()
    if not fpath.is_file():
        print(f"CSV not found: {fpath}", file=sys.stderr); sys.exit(2)

    try:
        base_df = ensure_cols(pd.read_csv(fpath), fpath)
    except Exception as e:
        print(f"Failed to load CSV: {e}", file=sys.stderr); sys.exit(1)

    # sanitize risk (allow 0..10; clamp negative to 0)
    risk = max(0.0, float(args.risk))
    if risk > 10.0:
        print("Warning: risk > 10 detected; clamping to 10x.", file=sys.stderr)
        risk = 10.0

    cfg = Config(init_capital=float(args.init_capital), risk_exposure=risk)  # uses fixed best params above

    _, eq, trades = backtest_df(base_df, cfg)
    metrics = compute_metrics(eq, trades, cfg.init_capital)

    # ----------- Report -----------
    start_ts = eq.index[0] if len(eq) else None
    end_ts = eq.index[-1] if len(eq) else None

    print("\n=== Backtest: Nadaraya + StochRSI (Fixed Best Params + Risk Knob) ===")
    print(f"File: {fpath.name}")
    if start_ts and end_ts:
        print(f"Period: {start_ts}  →  {end_ts}  (bars: {len(eq)})")
    print("\nParameters:")
    print(f"  RSI_window={cfg.rsi_window}, Oversold={cfg.rsi_oversold}, Overbought={cfg.rsi_overbought}")
    print(f"  NW_window={cfg.nw_window}, NW_bandwidth={cfg.nw_bandwidth}")
    print(f"  Commission_bps={cfg.commission_bp}, Slippage_bps={cfg.slippage_bp}")
    print(f"  Init Capital={cfg.init_capital:,.2f}")
    print(f"  Risk Exposure={cfg.risk_exposure:.3f} (fraction of equity per trade)\n")

    cols_print = [
        "Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio",
        "Sortino (ann.)","Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades"
    ]
    df_metrics = pd.DataFrame([metrics], columns=cols_print)
    with pd.option_context('display.max_columns', None, 'display.width', 160, 'display.float_format', '{:,.6f}'.format):
        print(df_metrics.to_string(index=False))

if __name__ == "__main__":
    main()
