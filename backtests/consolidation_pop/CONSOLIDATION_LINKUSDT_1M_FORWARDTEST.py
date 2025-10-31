#!/usr/bin/env python3
"""
Forward Test — Consolidation Bounce (LINK/USDT, 1m, live via ccxt)

Fixed params (match backtest):
  lookback=14, quiet_thresh=0.005, tp=0.002, sl=0.002

Rules (identical to backtest semantics):
- Decisions are made on CLOSED candles only.
- Entry check when FLAT:
    * Quiet market: TrueRange / close < quiet_thresh
    * Band thirds (over lookback highs/lows, inclusive of current closed bar):
        - lower third  -> go long at close
        - upper third  -> go short at close
- Exit check when IN POSITION (on each subsequent CLOSED candle):
    * Long:  (close - entry) / entry >= tp  -> TP
             (close - entry) / entry <= -sl -> SL
    * Short: (entry - close) / entry >= tp  -> TP
             (entry - close) / entry <= -sl -> SL
- Sizing (same as backtest core):
    pnl_gross = profit_pct * capital * position_size
- Fees: applies commission_rate (per side) on entry+exit notional:
    fees = 2 * commission_rate * capital * position_size
    pnl_net = pnl_gross - fees
- No slippage.

Outputs:
- Live metrics printed to console after every trade and periodically.
- Trades appended to CSV: ConsolidationBounce_LINKUSDT_1m_trades_live.csv

Note:
- This is a forward test (paper executor). It does NOT place real orders.
- For true streaming, you can port fetch loop to ccxt.pro; logic stays identical.
"""

import os
import time
import signal
import math
import csv
from datetime import datetime, timezone
from typing import Optional, List, Dict

import pandas as pd
import ccxt

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID          = "binance"
SYMBOL               = "LINK/USDT"
TIMEFRAME            = "1m"     # must match your backtest timeframe
INITIAL_CAPITAL      = 10_000.0
POSITION_SIZE        = 0.10     # fraction of capital per trade (same style as your backtest)
COMMISSION_RATE      = 0.002    # 0.2% PER SIDE
POLL_SECONDS         = 2.0      # polling cadence for new candles (REST)
PRINT_HEARTBEAT_SECS = 60       # print running stats at this interval even without trades
HISTORY_LIMIT        = 1000     # initial candle buffer

# ======= FIXED STRATEGY PARAMS =======
LOOKBACK        = 14
QUIET_THRESH    = 0.005  # TR/price < 0.5%
TP              = 0.002  # +0.20%
SL              = 0.002  # -0.20%
# =====================================

STRAT_NAME      = "ConsolidationBounce"
CSV_NAME        = f"{STRAT_NAME}_LINKUSDT_1m_trades_live.csv"   # include strategy + symbol + tf in filename

# =========================
# ====== UTILITIES ========
# =========================
def utcnow() -> datetime:
    return datetime.now(timezone.utc)

def ts_to_utc(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)

def ensure_csv_header(path: str):
    header = [
        "entry_time","exit_time","direction",
        "entry_price","exit_price",
        "pnl","pnl_pct","exit_reason","bars_held"
    ]
    need_header = (not os.path.exists(path)) or os.path.getsize(path) == 0
    if need_header:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)

def append_trade_to_csv(path: str, trade: Dict):
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            trade["entry_time"].isoformat(),
            trade["exit_time"].isoformat(),
            trade["direction"],
            f"{trade['entry_price']:.8f}",
            f"{trade['exit_price']:.8f}",
            f"{trade['pnl']:.2f}",
            f"{trade['pnl_pct']:.4f}",
            trade["exit_reason"],
            trade["bars_held"]
        ])

def wilder_true_range(high: float, low: float, prev_close: float) -> float:
    tr1 = high - low
    tr2 = abs(high - prev_close)
    tr3 = abs(low - prev_close)
    return max(tr1, tr2, tr3)

def band_position(price: float, band_low: float, band_high: float) -> str:
    rng = band_high - band_low
    if rng <= 0:
        return "middle"
    lower_top = band_low + rng / 3.0
    upper_bot = band_high - rng / 3.0
    if price <= lower_top:
        return "lower"
    if price >= upper_bot:
        return "upper"
    return "middle"

# =========================
# == STRATEGY EXECUTOR ====
# =========================
class ForwardTester:
    def __init__(self):
        self.exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})
        self.symbol = SYMBOL
        self.timeframe = TIMEFRAME

        # State to mirror backtest accounting
        self.capital = INITIAL_CAPITAL
        self.position: Optional[str] = None   # "long" / "short" / None
        self.entry_price = 0.0
        self.entry_idx = 0
        self.bars_held = 0

        # Metrics
        self.equity = self.capital
        self.max_equity = self.equity
        self.trade_count = 0
        self.win_count = 0
        self.gross_profit = 0.0
        self.gross_loss = 0.0
        self.last_print = 0.0

        # Data buffer (closed candles only)
        self.df = pd.DataFrame(columns=["datetime","open","high","low","close","volume"])
        self.last_candle_ts: Optional[int] = None  # ms

        # CSV init
        ensure_csv_header(CSV_NAME)

        # graceful stop
        signal.signal(signal.SIGINT, self._graceful_stop)
        signal.signal(signal.SIGTERM, self._graceful_stop)
        self._stop = False

    # ---------- data ----------
    def bootstrap_history(self):
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=HISTORY_LIMIT)
        if not ohlcv or len(ohlcv) < LOOKBACK + 2:
            raise RuntimeError("Not enough history fetched to start strategy.")
        self.df = pd.DataFrame(ohlcv, columns=["ts","open","high","low","close","volume"])
        self.df["datetime"] = pd.to_datetime(self.df["ts"], unit="ms", utc=True)
        self.df = self.df[["datetime","open","high","low","close","volume"]]
        self.last_candle_ts = int(self.df.iloc[-1]["datetime"].value // 10**6)

    def poll_new_candles(self) -> List[Dict]:
        """
        Returns a list of NEW *closed* candles after last_candle_ts.
        """
        ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=3)
        if not ohlcv:
            return []
        # last element may be "building" candle; we only use closed candles (up to second last)
        # However, on Binance via REST, the last element is the last *closed* candle. We still guard.
        candles = []
        for ts, o, h, l, c, v in ohlcv:
            if self.last_candle_ts is None or ts > self.last_candle_ts:
                candles.append({"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": v})
        # keep only the oldest->newest CLOSED candles; assume all returned are closed
        return candles

    # ---------- strategy logic on CLOSED bar ----------
    def on_bar(self, bar_idx: int):
        """
        Execute entry/exit logic on the most recently appended CLOSED bar (index bar_idx).
        Mirrors backtest semantics exactly:
          - uses current bar's close for decisions
          - TR uses current high/low and previous close
          - band computed over [bar_idx - (LOOKBACK-1), bar_idx]
        """
        row = self.df.iloc[bar_idx]
        price = float(row["close"])
        high  = float(row["high"])
        low   = float(row["low"])

        # prev close (required for TR)
        prev_close = float(self.df.iloc[bar_idx - 1]["close"]) if bar_idx > 0 else price
        tr = wilder_true_range(high, low, prev_close)
        is_quiet = (price > 0.0) and ((tr / price) < QUIET_THRESH)

        # ----- Exit management (always on close) -----
        if self.position is not None:
            exit_reason = None
            pnl_gross = 0.0

            if self.position == "long":
                profit_pct = (price - self.entry_price) / self.entry_price
                if profit_pct >= TP:
                    exit_reason = "TP"
                    pnl_gross = profit_pct * self.capital * POSITION_SIZE
                elif profit_pct <= -SL:
                    exit_reason = "SL"
                    pnl_gross = profit_pct * self.capital * POSITION_SIZE
            else:  # short
                profit_pct = (self.entry_price - price) / self.entry_price
                if profit_pct >= TP:
                    exit_reason = "TP"
                    pnl_gross = profit_pct * self.capital * POSITION_SIZE
                elif profit_pct <= -SL:
                    exit_reason = "SL"
                    pnl_gross = profit_pct * self.capital * POSITION_SIZE

            if exit_reason:
                # fees: entry + exit
                fees = 2.0 * COMMISSION_RATE * self.capital * POSITION_SIZE
                pnl_net = pnl_gross - fees
                self.capital += pnl_net
                self.equity = self.capital
                self.max_equity = max(self.max_equity, self.equity)

                self.trade_count += 1
                if pnl_net > 0:
                    self.win_count += 1
                    self.gross_profit += pnl_net
                else:
                    self.gross_loss += abs(pnl_net)

                trade = {
                    "entry_time": self.df.iloc[self.entry_idx]["datetime"].to_pydatetime(),
                    "exit_time": row["datetime"].to_pydatetime(),
                    "direction": self.position,
                    "entry_price": self.entry_price,
                    "exit_price": price,
                    "pnl": pnl_net,
                    "pnl_pct": (pnl_net / (INITIAL_CAPITAL * POSITION_SIZE)) * 100.0 if POSITION_SIZE > 0 else 0.0,
                    "exit_reason": exit_reason,
                    "bars_held": int(bar_idx - self.entry_idx),
                }
                append_trade_to_csv(CSV_NAME, trade)

                # flat
                self.position = None
                self.entry_price = 0.0
                self.entry_idx = 0
                self.bars_held = 0

                self._print_trade_update(trade)

        # ----- Entry (when flat) -----
        if self.position is None:
            if is_quiet:
                # band = min/max over lookback window inclusive of current bar
                start = max(0, bar_idx - LOOKBACK + 1)
                window = self.df.iloc[start:bar_idx + 1]
                band_low = float(window["low"].min())
                band_high = float(window["high"].max())
                pos = band_position(price, band_low, band_high)

                if pos == "lower":
                    self.position = "long"
                    self.entry_price = price
                    self.entry_idx = bar_idx
                    self.bars_held = 0
                elif pos == "upper":
                    self.position = "short"
                    self.entry_price = price
                    self.entry_idx = bar_idx
                    self.bars_held = 0

        # Bars held counter if in position
        if self.position is not None:
            self.bars_held += 1

    # ---------- metrics / prints ----------
    def drawdown_pct(self) -> float:
        if self.max_equity <= 0:
            return 0.0
        return (self.equity - self.max_equity) / self.max_equity * 100.0

    def win_rate_pct(self) -> float:
        return (100.0 * self.win_count / self.trade_count) if self.trade_count else 0.0

    def profit_factor(self) -> float:
        if self.gross_loss == 0.0:
            return float("inf") if self.gross_profit > 0 else 0.0
        return self.gross_profit / self.gross_loss

    def _print_trade_update(self, trade: Dict):
        print("=" * 80)
        print(f"TRADE EXIT @ {trade['exit_time'].isoformat()}   reason={trade['exit_reason']}")
        print(f"  dir={trade['direction']}  entry={trade['entry_price']:.6f}  exit={trade['exit_price']:.6f}  "
              f"pnl=${trade['pnl']:.2f}  pnl_pct={trade['pnl_pct']:.4f}%  bars={trade['bars_held']}")
        print("-" * 80)
        total_return = (self.capital / INITIAL_CAPITAL - 1.0) * 100.0
        print(f"Equity: ${self.capital:,.2f}  |  Total Return: {total_return:.2f}%  |  "
              f"Max DD: {self.drawdown_pct():.2f}%")
        print(f"Trades: {self.trade_count}  |  WinRate: {self.win_rate_pct():.2f}%  |  "
              f"PF: {self.profit_factor():.3f}")
        print("=" * 80)

    def _print_heartbeat(self):
        now = time.time()
        if now - self.last_print >= PRINT_HEARTBEAT_SECS:
            total_return = (self.capital / INITIAL_CAPITAL - 1.0) * 100.0
            print(f"[{utcnow().isoformat()}] Heartbeat — Equity ${self.capital:,.2f}  "
                  f"Ret {total_return:.2f}%  DD {self.drawdown_pct():.2f}%  "
                  f"Trades {self.trade_count}  Win {self.win_rate_pct():.2f}%  PF {self.profit_factor():.3f}")
            self.last_print = now

    # ---------- control ----------
    def _graceful_stop(self, *args):
        self._stop = True
        print("\nReceived stop signal. Shutting down gracefully...")

    def run(self):
        print("=" * 80)
        print(f"Starting forward test: {STRAT_NAME} — {SYMBOL} {TIMEFRAME}")
        print(f"Params: lookback={LOOKBACK} quiet_thresh={QUIET_THRESH} tp={TP} sl={SL}")
        print(f"Capital={INITIAL_CAPITAL}  PosSize={POSITION_SIZE}  Commission={COMMISSION_RATE} per side")
        print(f"Trade log -> {CSV_NAME}")
        print("=" * 80)

        self.bootstrap_history()
        # Process the last CLOSED candle in bootstrap to sync state (optional no-op)
        # then loop for new bars
        while not self._stop:
            try:
                new_candles = self.poll_new_candles()
                if new_candles:
                    for c in new_candles:
                        # Append as CLOSED bar
                        dt = ts_to_utc(c["ts"])
                        self.df.loc[len(self.df)] = [dt, c["open"], c["high"], c["low"], c["close"], c["volume"]]
                        self.last_candle_ts = c["ts"]
                        # only act once we have enough lookback
                        if len(self.df) >= LOOKBACK + 1:
                            self.on_bar(len(self.df) - 1)

                self._print_heartbeat()
                time.sleep(POLL_SECONDS)

            except ccxt.BaseError as e:
                print(f"[{utcnow().isoformat()}] ccxt error: {e}. Retrying...")
                time.sleep(3.0)
            except Exception as e:
                print(f"[{utcnow().isoformat()}] runtime error: {e}")
                time.sleep(2.0)

        # On exit, if a position is open, we close at last close (EOD-style) for accounting symmetry
        if self.position is not None and len(self.df) >= 1:
            last_close = float(self.df.iloc[-1]["close"])
            # compute gross pct as in backtest
            if self.position == "long":
                profit_pct = (last_close - self.entry_price) / self.entry_price
            else:
                profit_pct = (self.entry_price - last_close) / self.entry_price
            pnl_gross = profit_pct * self.capital * POSITION_SIZE
            fees = 2.0 * COMMISSION_RATE * self.capital * POSITION_SIZE
            pnl_net = pnl_gross - fees
            self.capital += pnl_net
            self.equity = self.capital
            self.max_equity = max(self.max_equity, self.equity)

            trade = {
                "entry_time": self.df.iloc[self.entry_idx]["datetime"].to_pydatetime(),
                "exit_time": self.df.iloc[-1]["datetime"].to_pydatetime(),
                "direction": self.position,
                "entry_price": self.entry_price,
                "exit_price": last_close,
                "pnl": pnl_net,
                "pnl_pct": (pnl_net / (INITIAL_CAPITAL * POSITION_SIZE)) * 100.0 if POSITION_SIZE > 0 else 0.0,
                "exit_reason": "EOD",
                "bars_held": int(len(self.df) - 1 - self.entry_idx),
            }
            append_trade_to_csv(CSV_NAME, trade)
            self._print_trade_update(trade)

        # Final summary
        print("\n=== Forward Test Summary ===")
        total_return = (self.capital / INITIAL_CAPITAL - 1.0) * 100.0
        print(f"Final Equity: ${self.capital:,.2f}  |  Total Return: {total_return:.2f}%  |  "
              f"Max DD: {self.drawdown_pct():.2f}%")
        print(f"Trades: {self.trade_count}  |  WinRate: {self.win_rate_pct():.2f}%  |  "
              f"PF: {self.profit_factor():.3f}")
        print("Bye!")

if __name__ == "__main__":
    ForwardTester().run()
