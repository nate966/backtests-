#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward-Tester (Paper Trading) for NW + StochRSI Strategy

- Uses ccxt to fetch live OHLCV
- Mirrors your backtest logic EXACTLY:
  * Signals read on CLOSE; orders execute at NEXT bar OPEN
  * Commission per side applied via cost multiplier (same math as backtest)
  * Risk knob scales P&L by fraction of equity deployed per trade
  * Entry gating: profitable 2h windows only, and NO entries on Thursdays
  * Exits/management allowed anytime
- Heartbeat: every 10s
- Prints full metrics every 5 minutes
- Saves closed trades to CSV

RUN:
  python forward_tester.py --exchange binance --symbol XRP/USDT --timeframe 15m

  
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

import os, sys, time, math, csv, argparse, traceback
from dataclasses import dataclass
from typing import List, Optional, Callable, Tuple

import numpy as np
import pandas as pd
import ccxt

# ===================== USER PANEL =====================
# Commission per side (as decimal); e.g., 0.002 = 0.2% = 20 bps
COMMISSION_PER_SIDE = 0.002

# Risk knob (fraction of equity deployed per trade): e.g., 0.25, 1.0, 2.0
RISK_EXPOSURE = 0.20

# Profitable 2h sessions you selected (inclusive start hour, exclusive end hour)
PROFITABLE_SESSIONS_2H: List[Tuple[int, int]] = [
    (2, 4), (10, 12), (12, 14), (14, 16),
    (16, 18), (18, 20), (20, 22), (22, 24),
]

# Block entries on these weekdays (0=Mon .. 6=Sun). Thursday=3
BLOCKED_WEEKDAYS = {3}

# How many historical candles to load initially (enough to warm indicators)
HIST_LIMIT = 2000

# Heartbeat (seconds) and full-metrics cadence
HEARTBEAT_SEC = 10
PRINT_METRICS_EVERY_SEC = 300  # 5 minutes

STRATEGY_NAME = "NW_StochRSI"
# =====================================================


# ---------------------------- Indicators ----------------------------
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

def nadaraya_watson(y: pd.Series, window: int = 10, bandwidth: float = 14.0) -> pd.Series:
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


# ---------------------------- Gating ----------------------------
def make_multi_session_gate_with_day_block(
    sessions: List[Tuple[int, int]],
    blocked_weekdays: set
) -> Callable[[pd.Timestamp], bool]:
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


# ---------------------------- Data & Metrics ----------------------------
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


# ---------------------------- Strategy Core (Live) ----------------------------
@dataclass
class Config:
    init_capital: float = 10000.0
    rsi_window: int = 14
    rsi_oversold: float = 10.0
    rsi_overbought: float = 100.0
    nw_window: int = 10
    nw_bandwidth: float = 14.0
    commission: float = COMMISSION_PER_SIDE
    slippage: float = 0.0   # kept for parity; not used in live fetch
    risk_exposure: float = RISK_EXPOSURE

def _scale_thresholds(cfg: Config):
    if cfg.rsi_oversold <= 1 and cfg.rsi_overbought <= 1:
        cfg.rsi_oversold *= 100.0
        cfg.rsi_overbought *= 100.0

def _cost_multiplier(cfg: Config) -> float:
    per_side = cfg.commission + cfg.slippage
    return 1.0 - float(per_side)

class PaperEngine:
    """
    Maintains paper account state, mirrors backtest order fill math:
    - Signals read at bar i (CLOSE)
    - Fills occur at bar i+1 (OPEN) with cost multiplier per side
    - Risk knob scales P&L by fraction of *current* equity
    """
    def __init__(self, cfg: Config, entry_gate: Optional[Callable[[pd.Timestamp], bool]] = None):
        self.cfg = cfg
        _scale_thresholds(self.cfg)
        self.c_mult = _cost_multiplier(self.cfg)
        self.entry_gate = entry_gate

        # Position state
        self.in_position = False
        self.long_pos = False
        self.entry_px = np.nan
        self.oversold_hits = 0
        self.overbought_hits = 0

        # Account
        self.equity = cfg.init_capital
        self.equity_times: List[pd.Timestamp] = []
        self.equity_values: List[float] = []

        # Trades
        self.trades: List[dict] = []

    def on_bar(self, df: pd.DataFrame, i: int):
        """
        Process logic for the *closed* bar at index i; fills at (i+1) open.
        Caller ensures i+1 exists (i.e., we call this at the moment a new bar begins).
        """
        row = df.iloc[i]
        ts: pd.Timestamp = pd.Timestamp(row['datetime'])
        srsi = float(row['stoch_rsi'])
        n_buy = bool(row['nadarya_buy_signal'])
        n_sell = bool(row['nadarya_sell_signal'])

        is_over = srsi >= self.cfg.rsi_overbought
        is_under = srsi <= self.cfg.rsi_oversold

        # Next bar open is our fill price
        next_open = float(df.iloc[i+1]['open'])

        if not self.in_position:
            allowed = True if self.entry_gate is None else bool(self.entry_gate(ts))
            if allowed and (n_buy or is_under):
                self.in_position = True
                self.long_pos = True
                self.entry_px = next_open / self.c_mult   # entry cost (long)
                self.oversold_hits = int(is_under)
                self.overbought_hits = 0
                self.trades.append({'side':'LONG','entry_time':df.iloc[i+1]['datetime'],'entry_px':self.entry_px})
            elif allowed and (n_sell or is_over):
                self.in_position = True
                self.long_pos = False
                self.entry_px = next_open * self.c_mult   # entry cost (short)
                self.overbought_hits = int(is_over)
                self.oversold_hits = 0
                self.trades.append({'side':'SHORT','entry_time':df.iloc[i+1]['datetime'],'entry_px':self.entry_px})
        else:
            # Update counters while in position
            self.oversold_hits += int(is_under)
            self.overbought_hits += int(is_over)

            exit_now = (n_sell or (self.overbought_hits >= 2)) if self.long_pos else (n_buy or (self.oversold_hits >= 2))
            if exit_now:
                exit_px_raw = next_open
                if self.long_pos:
                    exit_px = exit_px_raw * self.c_mult
                    ret = (exit_px / self.entry_px) - 1.0
                else:
                    exit_px = exit_px_raw / self.c_mult
                    ret = (self.entry_px / exit_px) - 1.0
                pnl = self.equity * ret * max(0.0, float(self.cfg.risk_exposure))
                self.equity += pnl
                self.trades[-1].update({'exit_time':df.iloc[i+1]['datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})

                # Reset state
                self.in_position = False
                self.long_pos = False
                self.entry_px = np.nan
                self.oversold_hits = 0
                self.overbought_hits = 0

        # Track equity at this closed bar time
        self.equity_times.append(ts)
        self.equity_values.append(self.equity)

    def liquidate_at_last_close(self, df: pd.DataFrame):
        """Optional: liquidate on the last available close if still in position."""
        if self.in_position and len(df):
            last_close = float(df.iloc[-1]['close'])
            if self.long_pos:
                exit_px = last_close * self.c_mult
                ret = (exit_px / self.entry_px) - 1.0
            else:
                exit_px = last_close / self.c_mult
                ret = (self.entry_px / exit_px) - 1.0
            pnl = self.equity * ret * max(0.0, float(self.cfg.risk_exposure))
            self.equity += pnl
            self.trades[-1].update({'exit_time':df.iloc[-1]['datetime'],'exit_px':exit_px,'ret':ret,'pnl':pnl})
            self.in_position = False
            self.long_pos = False
            self.entry_px = np.nan
            self.oversold_hits = 0
            self.overbought_hits = 0

    def equity_series(self) -> pd.Series:
        if not self.equity_times:
            return pd.Series([], dtype=float)
        idx = pd.to_datetime(self.equity_times)
        return pd.Series(self.equity_values, index=idx).sort_index()


# ---------------------------- Helpers ----------------------------
def filename_for_trades(symbol: str, timeframe: str) -> str:
    sym = symbol.replace('/', '')
    return f"{STRATEGY_NAME}_{sym}_{timeframe}_trades.csv"

def ensure_trades_csv(path: str):
    if not os.path.isfile(path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "side","entry_time","entry_px","exit_time","exit_px","ret","pnl"
            ])

def append_closed_trades(path: str, trades: List[dict], already_written: int) -> int:
    """
    Append trades that have 'ret' (closed) beyond already_written.
    Returns new count of closed trades written.
    """
    closed = [t for t in trades if 'ret' in t]
    to_write = closed[already_written:]
    if not to_write:
        return already_written
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        for t in to_write:
            w.writerow([
                t.get("side",""),
                str(t.get("entry_time","")),
                float(t.get("entry_px", float('nan'))),
                str(t.get("exit_time","")),
                float(t.get("exit_px", float('nan'))),
                float(t.get("ret", float('nan'))),
                float(t.get("pnl", float('nan'))),
            ])
    return already_written + len(to_write)


def build_df_from_ohlcv(ohlcv: List[List[float]]) -> pd.DataFrame:
    # ccxt OHLCV: [timestamp, open, high, low, close, volume]
    if not ohlcv:
        return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])
    df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df[["datetime","open","high","low","close","volume"]].copy()
    return df


def compute_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compute indicators and signals on the provided OHLCV frame."""
    out = df.copy()
    out['stoch_rsi'] = stoch_rsi(out['close'], cfg.rsi_window, cfg.rsi_window)
    out['nw'] = nadaraya_watson(out['close'], cfg.nw_window, cfg.nw_bandwidth)
    sig = nw_signals(out['close'], out['nw'])
    out = pd.concat([out, sig], axis=1)
    return out


# ---------------------------- Runner (Live Loop) ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Forward tester for NW + StochRSI (paper trading)")
    parser.add_argument("--exchange", type=str, default="binance")
    parser.add_argument("--symbol", type=str, default="XRP/USDT")
    parser.add_argument("--timeframe", type=str, default="15m")
    parser.add_argument("--init_capital", type=float, default=10000.0)
    parser.add_argument("--rsi_window", type=int, default=14)
    parser.add_argument("--oversold", type=float, default=10.0)
    parser.add_argument("--overbought", type=float, default=100.0)
    parser.add_argument("--nw_window", type=int, default=10)
    parser.add_argument("--nw_bandwidth", type=float, default=14.0)
    parser.add_argument("--commission", type=float, default=COMMISSION_PER_SIDE)
    parser.add_argument("--risk", type=float, default=RISK_EXPOSURE)
    parser.add_argument("--sessions", type=str, default="", help="Optional override for sessions, e.g. '02-04,10-12'")
    parser.add_argument("--block_thursday", action="store_true", default=True, help="Block entries on Thursdays")
    args = parser.parse_args()

    # Sessions override parsing (optional)
    sessions = PROFITABLE_SESSIONS_2H
    if args.sessions.strip():
        parsed = []
        for token in args.sessions.split(","):
            token = token.strip()
            if not token:
                continue
            parts = token.split("-")
            if len(parts) != 2:
                continue
            s, e = int(parts[0]), int(parts[1])
            parsed.append((s, e))
        if parsed:
            sessions = parsed

    blocked_weekdays = set(BLOCKED_WEEKDAYS)
    if not args.block_thursday and 3 in blocked_weekdays:
        blocked_weekdays.remove(3)

    cfg = Config(
        init_capital=args.init_capital,
        rsi_window=args.rsi_window,
        rsi_oversold=args.oversold,
        rsi_overbought=args.overbought,
        nw_window=args.nw_window,
        nw_bandwidth=args.nw_bandwidth,
        commission=args.commission,
        slippage=0.0,
        risk_exposure=max(0.0, float(args.risk)),
    )

    entry_gate = make_multi_session_gate_with_day_block(sessions, blocked_weekdays)
    engine = PaperEngine(cfg, entry_gate=entry_gate)

    # Exchange (no keys needed—paper mode)
    ex_cls = getattr(ccxt, args.exchange)
    exchange = ex_cls({"enableRateLimit": True})

    # Prepare CSV
    trades_path = filename_for_trades(args.symbol, args.timeframe)
    ensure_trades_csv(trades_path)
    written_closed = 0

    # Initial history
    print(f"[Init] Fetching {HIST_LIMIT} candles of {args.symbol} {args.timeframe} from {args.exchange} ...")
    ohlcv = exchange.fetch_ohlcv(args.symbol, timeframe=args.timeframe, limit=HIST_LIMIT)
    df = compute_indicators(build_df_from_ohlcv(ohlcv), cfg)

    if len(df) < (cfg.nw_window + 5):
        print("Not enough data to warm indicators; waiting for more bars...")
    last_bar_time = df['datetime'].iloc[-1] if len(df) else None

    # To print metrics every 5 minutes
    last_metrics_ts = time.time()

    print(f"[Ready] Paper-trading {STRATEGY_NAME} on {args.symbol} {args.timeframe}")
    print("Entry gating:", ", ".join(f"{s:02d}-{e:02d}" for s, e in sessions),
          "| Blocked weekdays:", ",".join(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][i] for i in sorted(blocked_weekdays)))
    print(f"Risk exposure: {cfg.risk_exposure:.3f} | Commission/side: {cfg.commission:.4f}")

    while True:
        try:
            # Fetch a small recent window to detect new bar
            ohlcv_new = exchange.fetch_ohlcv(args.symbol, timeframe=args.timeframe, limit=max(100, cfg.nw_window*3))
            df_new = compute_indicators(build_df_from_ohlcv(ohlcv_new), cfg)

            if len(df_new) >= 2:
                # A "new bar" is detected if the last timestamp changed vs our last reference
                new_last_time = df_new['datetime'].iloc[-1]
                if (last_bar_time is None) or (new_last_time > last_bar_time):
                    # Process the CLOSED bar at index -2 and fill at the OPEN of index -1
                    i = len(df_new) - 2
                    engine.on_bar(df_new, i)
                    last_bar_time = new_last_time

                    # Append new equity point (done inside on_bar) & try flush trades to CSV
                    written_closed = append_closed_trades(trades_path, engine.trades, written_closed)

            # Periodic metrics
            now = time.time()
            if now - last_metrics_ts >= PRINT_METRICS_EVERY_SEC:
                eq = engine.equity_series()
                m = compute_metrics(eq, engine.trades, cfg.init_capital)
                print("\n=== Forward Test Metrics ===")
                print(f"Bars tracked: {len(eq)}")
                if len(eq):
                    print(f"From: {eq.index[0]}  To: {eq.index[-1]}")
                print(f"Equity: {engine.equity:,.2f}  (Init: {cfg.init_capital:,.2f})  Risk: {cfg.risk_exposure:.3f}")
                for k in ["Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
                          "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"]:
                    v = m[k]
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
                last_metrics_ts = now

        except KeyboardInterrupt:
            print("\n[Exit] Ctrl+C received. Liquidating (paper) and saving...")
            # Optional liquidation at last close for clean P&L
            engine.liquidate_at_last_close(df_new if len(df_new) else df)
            written_closed = append_closed_trades(trades_path, engine.trades, written_closed)
            break
        except Exception as e:
            print("[Error] ", e)
            traceback.print_exc()

        time.sleep(HEARTBEAT_SEC)


if __name__ == "__main__":
    main()
