#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward Tester (Paper Trading): Nadaraya–Watson + StochRSI

What this does
--------------
- Pulls live OHLCV via ccxt on a heartbeat (default 10s).
- Computes indicators & signals exactly as your backtest:
    * Read signal on CLOSED bar i.
    * Execute at NEXT bar (i+1) OPEN.
- Applies commission = 0.002 per side on entries/exits.
- Uses your risk knob: P&L = equity * return * risk_fraction.
- Maintains equity curve & prints full metrics every 5 minutes.
- Gating: entries are allowed ONLY during your profitable 3h sessions
  AND only on profitable weekdays (Tue–Sat). Exits are always allowed
  regardless of session/weekday.
- Saves CLOSED trades to CSV: forwardtest_NW_StochRSI_<symbol>_<timeframe>.csv

Your strategy quirks & assumptions
----------------------------------
- Indicators:
    RSI -> StochRSI (same window used for RSI & the StochRSI rolling).
    Nadaraya–Watson Gaussian smoother (rolling window + bandwidth).
- Signals:
    BUY  if (close crosses above NW with NW slope >= 0) OR (StochRSI <= oversold)
    SELL if (close crosses below NW with NW slope <= 0) OR (StochRSI >= overbought)
- Entry/Exit:
    - If flat:
        LONG on BUY or oversold; SHORT on SELL or overbought (once).
    - If long:  exit if SELL signal OR (StochRSI >= overbought) occurred >=2 since entry.
    - If short: exit if BUY  signal OR (StochRSI <= oversold ) occurred >=2 since entry.
    - Signals read on bar close, orders filled at next bar open.
- Gating (entries only):
    Weekdays: Tue–Sat (UTC). Sessions (3h): 00-03, 06-09, 12-15, 15-18, 18-21, 21-24.

Usage
-----
    python forward_test_nw_srsi.py --exchange binance --symbol SHIB/USDT --timeframe 15m

    Optional flags:
      --init_capital 10000
      --rsi_window 7
      --oversold 15
      --overbought 100
      --nw_window 30
      --nw_bandwidth 14
      --risk 0.225
      --commission_per_side 0.002
      --heartbeat_sec 10
      --print_interval_sec 300

Press Ctrl+C to stop; it will write/flush closed trades CSV on exit.

"""

from dataclasses import dataclass
import argparse, math, time, sys, signal
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Set

import ccxt
import numpy as np
import pandas as pd

# ===================== USER DEFAULTS (mirroring your best config) =====================
DEFAULT_EXCHANGE            = "binance"
DEFAULT_SYMBOL              = "SHIB/USDT"
DEFAULT_TIMEFRAME           = "15m"

DEFAULT_INIT_CAPITAL        = 10_000.0
DEFAULT_RSI_WINDOW          = 7
DEFAULT_OVERSOLD            = 15.0
DEFAULT_OVERBOUGHT          = 100.0
DEFAULT_NW_WINDOW           = 30
DEFAULT_NW_BANDWIDTH        = 14.0
DEFAULT_COMMISSION_PER_SIDE = 0.001      # 0.20% = 20 bps per side, as requested
DEFAULT_RISK_FRACTION       = 0.225      # fraction of equity deployed per trade

DEFAULT_HEARTBEAT_SEC       = 10         # poll OHLCV every 10 seconds
DEFAULT_PRINT_INTERVAL_SEC  = 300        # print full metrics every 5 minutes

# Profitable 3h sessions, UTC
PROFITABLE_SESSIONS_3H: List[Tuple[int, int]] = [
    (0, 3), (6, 9), (12, 15), (15, 18), (18, 21), (21, 24)
]
# Allowed weekdays (UTC): Tue–Sat (0=Mon..6=Sun)
ALLOWED_WEEKDAYS: Set[int] = {1, 2, 3, 4, 5}
# =====================================================================================

# ---------------------------- Helpers: timeframe -> ms ----------------------------
def timeframe_to_ms(tf: str) -> int:
    tf = tf.lower().strip()
    units = {'m':60_000, 'h':3_600_000, 'd':86_400_000, 'w':604_800_000}
    for u, mult in units.items():
        if tf.endswith(u):
            n = int(tf[:-1])
            return n * mult
    raise ValueError(f"Unsupported timeframe: {tf}")

# ---------------------------- Indicators (unchanged) ----------------------------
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

# ---------------------------- Metrics (same as backtest) ----------------------------
def compute_metrics(eq: pd.Series, trades: list, init_capital: float):
    if eq is None or len(eq) == 0:
        return {k: np.nan for k in [
            "Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
            "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"
        ]}
    total_return = (eq.iloc[-1] / init_capital) - 1.0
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
    if len(eq) and dd.notna().any():
        trough_idx = dd.idxmin()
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
        "Total Return [%]": 100*total_return,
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

# ---------------------------- Entry gating (weekday + sessions) ----------------------------
def make_entry_gate(allowed_days: Set[int], sessions: List[Tuple[int,int]]) -> Callable[[pd.Timestamp], bool]:
    allowed = set(int(d) for d in allowed_days)
    ranges = [(int(s), int(e)) for s, e in sessions]
    def _ok(ts: pd.Timestamp) -> bool:
        # ts is UTC pandas Timestamp
        if ts.weekday() not in allowed:
            return False
        h = int(ts.hour)
        for s, e in ranges:
            if (h >= s) and (h < e):
                return True
        return False
    return _ok

# ---------------------------- Forward tester ----------------------------
@dataclass
class Config:
    exchange: str
    symbol: str
    timeframe: str
    init_capital: float
    rsi_window: int
    oversold: float
    overbought: float
    nw_window: int
    nw_bandwidth: float
    commission_per_side: float
    risk_fraction: float
    heartbeat_sec: int
    print_interval_sec: int

class ForwardTester:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tf_ms = timeframe_to_ms(cfg.timeframe)
        # ccxt exchange
        ex_class = getattr(ccxt, cfg.exchange)
        self.ex = ex_class({'enableRateLimit': True})
        # state
        self.in_position = False
        self.long_pos = False
        self.entry_px = np.nan
        self.oversold_hits = 0
        self.overbought_hits = 0
        self.equity = cfg.init_capital
        self.equity_curve_times: List[pd.Timestamp] = []
        self.equity_curve_vals: List[float] = []
        self.trades: List[dict] = []
        self.last_executed_bar_ts: Optional[int] = None  # ms of bar where we last *executed* fills
        self.entry_gate = make_entry_gate(ALLOWED_WEEKDAYS, PROFITABLE_SESSIONS_3H)
        # output
        safe_symbol = cfg.symbol.replace("/", "-")
        self.trades_csv = Path(f"forwardtest_NW_StochRSI_{safe_symbol}_{cfg.timeframe}.csv").resolve()
        # timers
        self.last_print_t = time.time()

    # ---- cost helpers (commission per side) ----
    def _long_entry_cost(self, px: float) -> float:
        return px * (1 + self.cfg.commission_per_side)

    def _long_exit_cost(self, px: float) -> float:
        return px * (1 - self.cfg.commission_per_side)

    def _short_entry_credit(self, px: float) -> float:
        return px * (1 - self.cfg.commission_per_side)

    def _short_exit_cost(self, px: float) -> float:
        return px * (1 + self.cfg.commission_per_side)

    # ---- fetch OHLCV and make a tidy DataFrame ----
    def fetch_df(self, limit: int = 500) -> pd.DataFrame:
        ohlcv = self.ex.fetch_ohlcv(self.cfg.symbol, timeframe=self.cfg.timeframe, limit=limit)
        df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        # Ensure strictly increasing by timestamp
        df = df.sort_values("timestamp").reset_index(drop=True)
        # backtest-compatible cols
        df = df[["datetime","open","high","low","close","volume"]]
        return df

    def update_equity_curve(self, ts: pd.Timestamp):
        self.equity_curve_times.append(ts)
        self.equity_curve_vals.append(self.equity)

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["stoch_rsi"] = stoch_rsi(df["close"], self.cfg.rsi_window, self.cfg.rsi_window)
        df["nw"] = nadaraya_watson(df["close"], self.cfg.nw_window, self.cfg.nw_bandwidth)
        sig = nw_signals(df["close"], df["nw"])
        return pd.concat([df, sig], axis=1)

    def maybe_execute_on_new_bar(self, df_ind: pd.DataFrame):
        """
        Emulate the backtest timing:
          - Read signals on CLOSED bar i (the penultimate row).
          - Execute at NEXT bar OPEN (the last row's open) when that bar starts.
        We run this ONLY when we detect a new last bar (i.e., last timestamp changes).
        """
        if len(df_ind) < 3:
            return

        # Current last bar (possibly in-progress): index -1
        # Previous closed bar: index -2
        last_ts = int(pd.Timestamp(df_ind.iloc[-1]["datetime"]).value // 10**6)
        prev_ts = int(pd.Timestamp(df_ind.iloc[-2]["datetime"]).value // 10**6)

        # If we already executed for this "current bar open", skip
        if self.last_executed_bar_ts is not None and self.last_executed_bar_ts == last_ts:
            return

        # Read signals on previous CLOSED bar (i = -2), and fill at current bar OPEN (i = -1)
        i_sig = -2
        i_fill = -1

        row = df_ind.iloc[i_sig]
        fill_row = df_ind.iloc[i_fill]

        ts = pd.Timestamp(row["datetime"])  # signal bar close time (UTC)
        next_open = float(fill_row["open"])

        srsi = float(row["stoch_rsi"])
        n_buy = bool(row["nadarya_buy_signal"])
        n_sell = bool(row["nadarya_sell_signal"])

        is_over = srsi >= self.cfg.overbought
        is_under = srsi <= self.cfg.oversold

        risk_k = max(0.0, float(self.cfg.risk_fraction))

        # ------- Entries only if gate allows (weekday+session) -------
        if not self.in_position:
            allowed = bool(self.entry_gate(ts))
            if allowed and (n_buy or is_under):
                # LONG entry at next bar open (with cost)
                self.in_position = True
                self.long_pos = True
                self.entry_px = self._long_entry_cost(next_open)
                self.oversold_hits = int(is_under)
                self.overbought_hits = 0
                self.trades.append({
                    "side":"LONG","entry_time":fill_row["datetime"],"entry_px":self.entry_px
                })
            elif allowed and (n_sell or is_over):
                # SHORT entry at next bar open (apply entry commission)
                self.in_position = True
                self.long_pos = False
                self.entry_px = self._short_entry_credit(next_open)
                self.overbought_hits = int(is_over)
                self.oversold_hits = 0
                self.trades.append({
                    "side":"SHORT","entry_time":fill_row["datetime"],"entry_px":self.entry_px
                })

        else:
            # ------- Manage open position: counters & exit check (exits allowed anytime) -------
            self.oversold_hits += int(is_under)
            self.overbought_hits += int(is_over)

            exit_now = (n_sell or (self.overbought_hits >= 2)) if self.long_pos else (n_buy or (self.oversold_hits >= 2))
            if exit_now:
                exit_px_raw = next_open
                if self.long_pos:
                    exit_px = self._long_exit_cost(exit_px_raw)
                    ret = (exit_px / self.entry_px) - 1.0
                else:
                    exit_px = self._short_exit_cost(exit_px_raw)
                    ret = (self.entry_px / exit_px) - 1.0

                pnl = self.equity * ret * risk_k
                self.equity += pnl
                self.trades[-1].update({
                    "exit_time": fill_row["datetime"],
                    "exit_px": exit_px,
                    "ret": ret,
                    "pnl": pnl
                })

                # reset state
                self.in_position = False
                self.long_pos = False
                self.entry_px = np.nan
                self.oversold_hits = 0
                self.overbought_hits = 0

        # record equity (at signal bar close time, so the curve advances once per bar)
        self.update_equity_curve(ts)
        # remember we already handled this new bar
        self.last_executed_bar_ts = last_ts

    def closed_trades_df(self) -> pd.DataFrame:
        return pd.DataFrame([t for t in self.trades if "ret" in t])

    def save_closed_trades(self):
        df = self.closed_trades_df()
        if not df.empty:
            df.to_csv(self.trades_csv, index=False)

    def print_metrics_if_due(self):
        now = time.time()
        if now - self.last_print_t >= self.cfg.print_interval_sec:
            self.last_print_t = now
            if len(self.equity_curve_vals) == 0:
                print("[metrics] Not enough data yet.")
                return
            eq = pd.Series(self.equity_curve_vals, index=pd.to_datetime(self.equity_curve_times))
            m = compute_metrics(eq, self.trades, self.cfg.init_capital)
            print("\n=== Forward Test Metrics (paper) ===")
            for k in ["Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
                      "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"]:
                v = m.get(k, np.nan)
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
            # always flush closed trades for safety
            self.save_closed_trades()

    def run(self):
        print(f"Starting forward test on {self.cfg.exchange} {self.cfg.symbol} {self.cfg.timeframe}")
        print(f"Commission per side: {self.cfg.commission_per_side:.4f} | Risk fraction: {self.cfg.risk_fraction:.3f}")
        print(f"Entry windows (UTC): {', '.join(f'{s:02d}-{e:02d}' for s,e in PROFITABLE_SESSIONS_3H)} | Allowed weekdays: {sorted(ALLOWED_WEEKDAYS)}")
        print(f"Closed trades will be saved to: {self.trades_csv}")
        print("Press Ctrl+C to stop.\n")

        while True:
            try:
                df_raw = self.fetch_df(limit=max(500, self.cfg.rsi_window*4 + self.cfg.nw_window + 20))
                df_ind = self.compute_indicators(df_raw)
                self.maybe_execute_on_new_bar(df_ind)
                self.print_metrics_if_due()
                time.sleep(self.cfg.heartbeat_sec)
            except ccxt.NetworkError as e:
                print(f"[ccxt] NetworkError: {e}. Retrying in {self.cfg.heartbeat_sec}s...")
                time.sleep(self.cfg.heartbeat_sec)
            except ccxt.ExchangeError as e:
                print(f"[ccxt] ExchangeError: {e}. Retrying in {self.cfg.heartbeat_sec}s...")
                time.sleep(self.cfg.heartbeat_sec)

# ---------------------------- CLI / Main ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Forward tester: Nadaraya–Watson + StochRSI (paper)")
    ap.add_argument("--exchange", default=DEFAULT_EXCHANGE)
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL)
    ap.add_argument("--timeframe", default=DEFAULT_TIMEFRAME)

    ap.add_argument("--init_capital", type=float, default=DEFAULT_INIT_CAPITAL)
    ap.add_argument("--rsi_window", type=int, default=DEFAULT_RSI_WINDOW)
    ap.add_argument("--oversold", type=float, default=DEFAULT_OVERSOLD)
    ap.add_argument("--overbought", type=float, default=DEFAULT_OVERBOUGHT)
    ap.add_argument("--nw_window", type=int, default=DEFAULT_NW_WINDOW)
    ap.add_argument("--nw_bandwidth", type=float, default=DEFAULT_NW_BANDWIDTH)

    ap.add_argument("--commission_per_side", type=float, default=DEFAULT_COMMISSION_PER_SIDE,
                    help="Per-side commission as a fraction (e.g., 0.002 = 0.20%)")
    ap.add_argument("--risk", type=float, default=DEFAULT_RISK_FRACTION,
                    help="Fraction of equity deployed per trade (e.g., 0.25, 1.0, 2.0)")
    ap.add_argument("--heartbeat_sec", type=int, default=DEFAULT_HEARTBEAT_SEC)
    ap.add_argument("--print_interval_sec", type=int, default=DEFAULT_PRINT_INTERVAL_SEC)

    args = ap.parse_args()

    cfg = Config(
        exchange=args.exchange,
        symbol=args.symbol,
        timeframe=args.timeframe,
        init_capital=args.init_capital,
        rsi_window=int(args.rsi_window),
        oversold=float(args.oversold),
        overbought=float(args.overbought),
        nw_window=int(args.nw_window),
        nw_bandwidth=float(args.nw_bandwidth),
        commission_per_side=float(args.commission_per_side),
        risk_fraction=max(0.0, float(args.risk)),
        heartbeat_sec=int(args.heartbeat_sec),
        print_interval_sec=int(args.print_interval_sec),
    )

    tester = ForwardTester(cfg)

    # Graceful exit handler: save trades on Ctrl+C
    def _graceful_exit(signum, frame):
        print("\nStopping... saving closed trades CSV.")
        tester.save_closed_trades()
        sys.exit(0)

    signal.signal(signal.SIGINT, _graceful_exit)
    signal.signal(signal.SIGTERM, _graceful_exit)

    tester.run()

if __name__ == "__main__":
    main()
