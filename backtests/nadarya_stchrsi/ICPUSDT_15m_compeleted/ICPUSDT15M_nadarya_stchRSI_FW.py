#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Forward Tester (Paper) — Nadaraya-Watson + StochRSI
---------------------------------------------------
- Data source: ccxt live OHLCV polling
- Strategy logic: EXACT match to backtest
    * Signals read on candle CLOSE
    * Orders execute at NEXT bar OPEN (using the next candle's open)
    * Enter LONG if (NW buy) OR (StochRSI <= oversold)
    * Enter SHORT if (NW sell) OR (StochRSI >= overbought)
    * While in position:
        - If long:  exit if (NW sell) OR (StochRSI >= overbought) occurred >= 2 times since entry
        - If short: exit if (NW buy)  OR (StochRSI <= oversold)  occurred >= 2 times since entry
- Trading calendar: entries allowed every day EXCEPT Saturday (UTC weekday==5); exits always allowed
- Costs: commission_per_side = 0.002 (0.2%) ; slippage = 0.0
- Risk: linear exposure scaler applied to per-trade return (same as backtest risk knob)
- Paper account: equity curve, closed trades CSV, metrics every 5 minutes, heartbeat every 10 seconds

=== Backtest Report ===
File: binance_ICPUSDT_15m_52w.csv
Bars: 34,950
From: 2024-10-24 18:15:00+00:00  To: 2025-10-23 19:15:00+00:00
Total Return [%]: 66.32
CAGR [%]: 66.60
Max Drawdown [%]: -5.16
Calmar Ratio: 12.8986
Sortino (ann.): 5.5171
Profit Factor: 1.2374
Expectancy [R/trade]: 0.1111
Win Rate [%]: 54.32
Number of Trades: 2837
Time to Recover MaxDD: 7 days 07:00:00
"""

import os, sys, time, math, signal, argparse
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import ccxt

# ===================== USER PANEL (defaults; override via CLI) =====================
EXCHANGE_ID         = "binance"       # any ccxt id you have access to
SYMBOL              = "ICP/USDT"      # same market as your backtest
TIMEFRAME           = "15m"           # same as backtest
HISTORY_BARS        = 1000            # how many candles to fetch for indicators
POLL_INTERVAL_SEC   = 10              # heartbeat
PRINT_EVERY_SEC     = 300             # full metrics cadence (5 minutes)
TRADES_DIR          = "./forward_trades"  # where to save CSVs

# Strategy params (your best set)
BEST_RSI_WINDOW     = 14
BEST_OVERSOLD       = 10.0
BEST_OVERBOUGHT     = 70.0
BEST_NW_WINDOW      = 20
BEST_NW_BANDWIDTH   = 9.0

# Paper account & costs
INIT_CAPITAL        = 10_000.0
COMMISSION_PER_SIDE = 0.002   # ← 0.2% per side (requirement)
SLIPPAGE_PER_SIDE   = 0.0
RISK_MULT           = 0.17    # same “risk knob” as backtest (linear scaling on returns)
# ===================================================================================

# ----------------------- Indicators (same implementation as backtest) -----------------------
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

# ----------------------- Paper config/state -----------------------
@dataclass
class Config:
    rsi_window: int = BEST_RSI_WINDOW
    rsi_oversold: float = BEST_OVERSOLD
    rsi_overbought: float = BEST_OVERBOUGHT
    nw_window: int = BEST_NW_WINDOW
    nw_bandwidth: float = BEST_NW_BANDWIDTH
    commission_side: float = COMMISSION_PER_SIDE
    slippage_side: float = SLIPPAGE_PER_SIDE
    init_capital: float = INIT_CAPITAL
    risk_mult: float = RISK_MULT

def _cost_multiplier(cfg: Config) -> float:
    per_side = (cfg.commission_side + cfg.slippage_side)
    # In the backtest we modeled long entry price as open / (1 - per_side) (i.e., cost multiplier on fills)
    # Here we achieve the SAME EFFECT by adjusting realized exit/entry returns via price cost equivalents.
    # Simpler and identical to the backtest’s pnl formula: we’ll mirror the same math below.
    return 1.0 - per_side

# ----------------------- Metrics (same as backtest) -----------------------
def compute_metrics(eq: pd.Series, trades: list, init_capital: float):
    if eq is None or len(eq) == 0:
        return {}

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

def print_metrics(metrics: dict):
    if not metrics:
        print("[metrics] Not enough data yet.")
        return
    print("\n=== Forward-Test Metrics ===")
    for k in ["Total Return [%]","CAGR [%]","Max Drawdown [%]","Calmar Ratio","Sortino (ann.)",
              "Profit Factor","Expectancy [R/trade]","Win Rate [%]","Number of Trades","Time to Recover MaxDD"]:
        v = metrics.get(k)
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

# ----------------------- Helpers -----------------------
def utcnow():
    return datetime.now(timezone.utc)

def timeframe_to_millis(tf: str) -> int:
    unit = tf[-1]
    n = int(tf[:-1])
    if unit == 'm':
        return n * 60_000
    if unit == 'h':
        return n * 60 * 60_000
    if unit == 'd':
        return n * 24 * 60 * 60_000
    raise ValueError(f"Unsupported timeframe: {tf}")

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def save_closed_trade_csv(trade: dict, out_path: Path):
    df = pd.DataFrame([trade])
    header = not out_path.exists()
    df.to_csv(out_path, mode='a', header=header, index=False)

# ----------------------- Live forward tester -----------------------
class ForwardTester:
    def __init__(self, exchange_id: str, symbol: str, timeframe: str, cfg: Config,
                 history_bars: int, poll_sec: int, print_every_sec: int, trades_dir: Path):
        self.cfg = cfg
        self.symbol = symbol
        self.timeframe = timeframe
        self.poll_sec = poll_sec
        self.print_every_sec = print_every_sec
        self.trades_dir = trades_dir
        ensure_dir(self.trades_dir)
        self.trades_csv = self.trades_dir / f"NW_StochRSI__{symbol.replace('/','-')}__{timeframe}.csv"

        self.exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
        # State (paper)
        self.in_position = False
        self.long_pos = False
        self.entry_px = np.nan
        self.oversold_hits = 0
        self.overbought_hits = 0
        self.pending_order = None   # dict with {'type': 'entry'/'exit', 'side': 'LONG'/'SHORT', 'execute_on_open_ts': int}

        self.equity = self.cfg.init_capital
        self.eq_series = []     # list of (timestamp_ns, equity)
        self.closed_trades = [] # for metrics; also saved to CSV as they close

        self.last_print = 0
        self.last_candle_time = None

        # cache candles
        self.df = pd.DataFrame()

    def fetch_ohlcv(self):
        # returns DataFrame with columns: datetime, open, high, low, close, volume
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, timeframe=self.timeframe, limit=HISTORY_BARS)
        df = pd.DataFrame(ohlcv, columns=["timestamp","open","high","low","close","volume"])
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df[["datetime","open","high","low","close","volume"]]
        # Enforce numeric
        for c in ["open","high","low","close","volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna().reset_index(drop=True)
        return df

    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["stoch_rsi"] = stoch_rsi(df["close"], self.cfg.rsi_window, self.cfg.rsi_window)
        df["nw"] = nadaraya_watson(df["close"], self.cfg.nw_window, self.cfg.nw_bandwidth)
        sig = nw_signals(df["close"], df["nw"])
        df = pd.concat([df, sig], axis=1)
        return df

    def weekday_ok_for_entry(self, ts: pd.Timestamp) -> bool:
        # Block Saturday entries (UTC weekday==5)
        wd = int(pd.Timestamp(ts).weekday())
        return wd in {0,1,2,3,4,6}

    def process_new_closed_candle(self):
        """
        Called when a **new candle has CLOSED** since we last processed.
        We compute signals on the close and, if needed, schedule an order
        to execute at the NEXT candle's open.
        """
        if len(self.df) < 3:
            return

        i = len(self.df) - 2  # last CLOSED candle index (the last row is the current forming candle — most exchanges mark it as open)
        row = self.df.iloc[i]

        srsi = float(row["stoch_rsi"])
        n_buy = bool(row["nadarya_buy_signal"])
        n_sell = bool(row["nadarya_sell_signal"])
        is_over  = srsi >= self.cfg.rsi_overbought
        is_under = srsi <= self.cfg.rsi_oversold

        signal_time = row["datetime"]
        next_open_ts = self.df.iloc[i+1]["datetime"]  # opening time of next candle
        hour_open_price = float(self.df.iloc[i+1]["open"])  # we will re-check at execution time too

        # If an order is already queued, do nothing (it will execute at next open)
        # (This mirrors the backtest: one entry or one exit scheduled per close)
        if self.pending_order is not None:
            return

        if not self.in_position:
            # Entry gating: weekday and signal
            if self.weekday_ok_for_entry(signal_time) and (n_buy or is_under):
                self.pending_order = {"type": "entry", "side": "LONG", "execute_on_open_ts": next_open_ts}
            elif self.weekday_ok_for_entry(signal_time) and (n_sell or is_over):
                self.pending_order = {"type": "entry", "side": "SHORT", "execute_on_open_ts": next_open_ts}
        else:
            # Update hit-counters while in position (just like backtest: increment on each closed bar)
            self.oversold_hits += int(is_under)
            self.overbought_hits += int(is_over)

            exit_now = False
            if self.long_pos:
                if n_sell or (self.overbought_hits >= 2):
                    exit_now = True
            else:
                if n_buy or (self.oversold_hits >= 2):
                    exit_now = True

            if exit_now:
                self.pending_order = {"type": "exit", "side": "LONG" if self.long_pos else "SHORT",
                                      "execute_on_open_ts": next_open_ts}

        # Append current equity snapshot at the close (like the backtest loop)
        self.eq_series.append((int(row["datetime"].value), self.equity))

    def try_execute_pending(self):
        """
        If we have a pending order and the targeted next-open candle is present, execute it
        using that candle's open price with the SAME transaction cost/return model.
        """
        if self.pending_order is None:
            return
        # Find the row matching execute_on_open_ts (the next candle)
        exec_ts = self.pending_order["execute_on_open_ts"]
        next_rows = self.df[self.df["datetime"] == exec_ts]
        if next_rows.empty:
            return  # not yet available

        exec_open = float(next_rows.iloc[0]["open"])
        c_mult = _cost_multiplier(self.cfg)
        risk_k = max(0.0, float(self.cfg.risk_mult))

        if self.pending_order["type"] == "entry":
            if self.pending_order["side"] == "LONG":
                self.in_position = True
                self.long_pos = True
                self.entry_px = exec_open / c_mult  # same as backtest (entry cost for long)
                self.oversold_hits = 0
                self.overbought_hits = 0
                # initialize counters per backtest with the signal’s boolean being counted at the signal close,
                # already handled in process_new_closed_candle; entry counters start since entry
            else:
                self.in_position = True
                self.long_pos = False
                self.entry_px = exec_open * c_mult  # same as backtest (entry cost for short)
                self.oversold_hits = 0
                self.overbought_hits = 0

            # record entry
            side = "LONG" if self.long_pos else "SHORT"
            self.closed_trades.append({
                "side": side,
                "entry_time": exec_ts,
                "entry_px": self.entry_px
            })

        elif self.pending_order["type"] == "exit" and self.in_position:
            if self.long_pos:
                exit_px = exec_open * c_mult
                ret = (exit_px / self.entry_px) - 1.0
            else:
                exit_px = exec_open / c_mult
                ret = (self.entry_px / exit_px) - 1.0

            pnl = self.equity * (ret * risk_k)
            self.equity += pnl

            # complete the last (open) trade record
            self.closed_trades[-1].update({
                "exit_time": exec_ts,
                "exit_px": exit_px,
                "ret": ret,
                "pnl": pnl
            })
            # persist to CSV immediately
            save_closed_trade_csv(self.closed_trades[-1], self.trades_csv)

            # reset position state
            self.in_position = False
            self.long_pos = False
            self.entry_px = np.nan
            self.oversold_hits = 0
            self.overbought_hits = 0

        # clear pending
        self.pending_order = None

    def run(self):
        print(f"[init] Connecting to {self.exchange.id}, {self.symbol}, tf={self.timeframe}")
        # Initial history
        self.df = self.compute_indicators(self.fetch_ohlcv())
        if len(self.df) == 0:
            print("No candles fetched. Exiting.")
            return
        self.last_candle_time = self.df.iloc[-1]["datetime"]

        print(f"[init] Loaded {len(self.df)} candles; last={self.last_candle_time}")

        # Main loop
        try:
            while True:
                try:
                    # Fetch latest candles
                    new_df = self.fetch_ohlcv()
                    # If we got new rows, recompute indicators and process newly closed candle(s)
                    if len(new_df) > 0:
                        # Merge-new logic: just replace buffer with fresh (simple & robust)
                        merged = new_df
                        merged = self.compute_indicators(merged)

                        # detect new closed candle(s)
                        prev_last = self.last_candle_time
                        self.df = merged
                        cur_last = self.df.iloc[-1]["datetime"]  # forming candle time
                        # We consider the candle at index -2 as the latest CLOSED candle
                        # We process if the second-to-last timestamp changed since last loop
                        if len(self.df) >= 2:
                            latest_closed_ts = self.df.iloc[-2]["datetime"]
                            if (prev_last is None) or (latest_closed_ts != prev_last):
                                # process the newly closed candle
                                self.process_new_closed_candle()
                                # schedule-ready orders might exist; try to execute if the next-open is available
                                self.try_execute_pending()
                                # update reference to latest CLOSED timestamp for next loop
                                self.last_candle_time = latest_closed_ts

                        # Also, in case the pending order is waiting and the next-open arrived now, try to execute
                        self.try_execute_pending()

                except ccxt.BaseError as ex:
                    print(f"[ccxt] Error: {type(ex).__name__}: {ex}. Retrying...")

                # Periodic metrics print
                now = time.time()
                if now - self.last_print >= self.print_every_sec:
                    eq_series = pd.Series(
                        [e for (_, e) in self.eq_series],
                        index=pd.to_datetime([pd.Timestamp(ts) for (ts, _) in self.eq_series])
                    )
                    mts = compute_metrics(eq_series, self.closed_trades, self.cfg.init_capital) if len(eq_series) else {}
                    print_metrics(mts)
                    self.last_print = now

                time.sleep(self.poll_sec)

        except KeyboardInterrupt:
            print("\n[shutdown] SIGINT received; finalizing...")
            # Final metrics
            eq_series = pd.Series(
                [e for (_, e) in self.eq_series],
                index=pd.to_datetime([pd.Timestamp(ts) for (ts, _) in self.eq_series])
            )
            mts = compute_metrics(eq_series, self.closed_trades, self.cfg.init_capital) if len(eq_series) else {}
            print_metrics(mts)
            print(f"[shutdown] Closed trades saved to: {self.trades_csv}")
            return

# ----------------------- CLI entry -----------------------
def main():
    ap = argparse.ArgumentParser(description="Forward Tester (Paper) — NW + StochRSI, entries blocked on Saturdays")
    ap.add_argument("--exchange", default=EXCHANGE_ID, help="ccxt exchange id (default: binance)")
    ap.add_argument("--symbol", default=SYMBOL, help="symbol, e.g. ICP/USDT")
    ap.add_argument("--timeframe", default=TIMEFRAME, help="timeframe, e.g. 15m")
    ap.add_argument("--init_capital", type=float, default=INIT_CAPITAL, help="paper account starting equity")
    ap.add_argument("--history", type=int, default=HISTORY_BARS, help="initial candles to fetch")
    ap.add_argument("--poll", type=int, default=POLL_INTERVAL_SEC, help="poll/heartbeat seconds")
    ap.add_argument("--print_every", type=int, default=PRINT_EVERY_SEC, help="metrics cadence seconds")
    ap.add_argument("--trades_dir", default=TRADES_DIR, help="folder to store closed-trade CSV")
    # Strategy params (optional overrides)
    ap.add_argument("--rsi_window", type=int, default=BEST_RSI_WINDOW)
    ap.add_argument("--oversold", type=float, default=BEST_OVERSOLD)
    ap.add_argument("--overbought", type=float, default=BEST_OVERBOUGHT)
    ap.add_argument("--nw_window", type=int, default=BEST_NW_WINDOW)
    ap.add_argument("--nw_bw", type=float, default=BEST_NW_BANDWIDTH)
    ap.add_argument("--commission", type=float, default=COMMISSION_PER_SIDE, help="per-side commission (e.g., 0.002)")
    ap.add_argument("--slippage", type=float, default=SLIPPAGE_PER_SIDE, help="per-side slippage (e.g., 0.0)")
    ap.add_argument("--risk_mult", type=float, default=RISK_MULT, help="linear exposure scaler (same as backtest)")

    args = ap.parse_args()

    cfg = Config(
        rsi_window=args.rsi_window,
        rsi_oversold=args.oversold,
        rsi_overbought=args.overbought,
        nw_window=args.nw_window,
        nw_bandwidth=args.nw_bw,
        commission_side=args.commission,
        slippage_side=args.slippage,
        init_capital=args.init_capital,
        risk_mult=args.risk_mult
    )

    ft = ForwardTester(
        exchange_id=args.exchange,
        symbol=args.symbol,
        timeframe=args.timeframe,
        cfg=cfg,
        history_bars=args.history,
        poll_sec=args.poll,
        print_every_sec=args.print_every,
        trades_dir=Path(args.trades_dir)
    )
    ft.run()

if __name__ == "__main__":
    main()
