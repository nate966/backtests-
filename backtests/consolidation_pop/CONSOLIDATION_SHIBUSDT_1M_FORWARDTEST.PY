#!/usr/bin/env python3
"""
Forward Test (Paper Trading) — Consolidation Bounce (24/7, risk knob, fees)
Symbol/TF default: SHIB/USDT, 1m

Strategy (fixed best params you provided):
  - lookback = 14
  - quiet_thresh = 0.005   # TR/price < 0.5%
  - tp = 0.002             # +0.20% take profit
  - sl = 0.0025            # -0.25% stop loss

Rules — mirrors your backtest logic:
  • Entry condition (only when FLAT):
      - Quiet market: TrueRange/Close < quiet_thresh (Wilder TR)
      - Price in thirds of consolidation band over lookback bars:
          lower third -> LONG, upper third -> SHORT
  • Exit condition (when IN a position):
      - Check on the close of each completed bar:
          * LONG: (close - entry)/entry >= tp -> TP
                   (close - entry)/entry <= -sl -> SL
          * SHORT: (entry - close)/entry >= tp -> TP
                    (entry - close)/entry <= -sl -> SL
  • Hours: 24/7 (no entry-hour filter)
  • Sizing (same style as backtest): pnl = profit_pct * capital * effective_pos_size
      effective_pos_size = POSITION_SIZE * RISK_MULTIPLIER
  • Fees: commission = 0.002 per side (0.20%). We deduct entry fee at entry,
           and include exit fee on notional*(1 ± profit_pct) at close.

Outputs:
  • Prints live stats each closed bar: equity, PnL, max drawdown, trades, win%, PF, position
  • Appends closed trades to CSV:
      "ConsolidationBounce_<SYMBOL><no-slash>_<TIMEFRAME>_trades.csv"
      Columns: strategy,timeframe,symbol,entry_time,exit_time,side,entry_price,exit_price,
               pnl_net,pnl_pct_equity,exit_reason,bars_held

Notes:
  • This is PAPER TRADING (no orders placed). It polls ccxt.fetch_ohlcv() for new CLOSED candles.
  • Keep this process running to continue the forward test.

Total Return:         134.8006%
Max Drawdown:          -4.7756%
Return/DD Ratio:       28.2271
Sharpe Ratio:           0.2323
Number of Trades:        61291
Win Rate:                57.15%
Profit Factor:          1.1115
Avg Win:            $     3.84
Avg Loss:           $     -4.6
Avg Bars Held:            7.83
Final Capital:      $ 23480.06
"""

import time
import math
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import ccxt
import pandas as pd
import numpy as np

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID        = "binance"    # e.g., "binance", "bybit", "okx"
SYMBOL             = "SHIB/USDT"  # ccxt market symbol
TIMEFRAME          = "1m"         # e.g., "1m","5m","15m","1h"
POLL_SEC           = 2            # poll for updates every N seconds
CANDLE_HISTORY     = 600          # how many candles to maintain

INITIAL_CAPITAL    = 10_000.0

# Base fraction of capital per trade (backtest-style sizing)
POSITION_SIZE      = 0.10

# 🔧 Risk knob — scales per-trade risk relative to POSITION_SIZE
# 1.00 = base, 0.50 = half, 2.00 = double, etc.
RISK_MULTIPLIER    = 1.0
EFFECTIVE_POS_SIZE = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)

# Commission per side (entry and exit)
COMMISSION         = 0.002  # 0.20% per side

# Strategy params (fixed best)
LOOKBACK           = 14
QUIET_THRESH       = 0.005
TP                 = 0.002
SL                 = 0.0025


# =========================
# ====== UTILITIES ========
# =========================
def timeframe_to_seconds(tf: str) -> int:
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    n = int(tf[:-1]); u = tf[-1]
    if u not in units:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return n * units[u]

def ensure_csv_header(path: Path, header: List[str]) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

def wilder_true_range(df: pd.DataFrame) -> pd.Series:
    # TR = max( high-low, |high-prev_close|, |low-prev_close| )
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def band_position(price: float, low: float, high: float) -> str:
    rng = high - low
    if rng <= 0: return "middle"
    lower_top = low + rng/3.0
    upper_bot = high - rng/3.0
    if price <= lower_top: return "lower"
    if price >= upper_bot: return "upper"
    return "middle"


# =========================
# ==== STRATEGY STATE =====
# =========================
class ConsolidationBounceForward:
    def __init__(self,
                 lookback: int = LOOKBACK,
                 quiet_thresh: float = QUIET_THRESH,
                 tp: float = TP,
                 sl: float = SL,
                 initial_capital: float = INITIAL_CAPITAL,
                 pos_frac: float = EFFECTIVE_POS_SIZE,
                 commission: float = COMMISSION):
        self.lookback = lookback
        self.quiet_thresh = quiet_thresh
        self.tp = tp
        self.sl = sl
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.pos_frac = pos_frac
        self.commission = commission

        # Position state
        self.position: Optional[str] = None   # 'long'|'short'|None
        self.entry_price: float = 0.0
        self.entry_time_ms: Optional[int] = None
        self.bars_held: int = 0
        self.entry_equity_at_trade: float = self.capital  # for pnl_pct_equity

        # Performance state
        self.equity_curve: List[Tuple[int, float]] = []  # (ts_ms, equity)
        self.wins_sum: float = 0.0
        self.losses_sum: float = 0.0
        self.win_count: int = 0
        self.loss_count: int = 0
        self.max_equity: float = self.capital
        self.max_dd_pct: float = 0.0  # negative number

    # ----- Internal helpers -----
    def _apply_commission(self, notional: float) -> float:
        return notional * self.commission

    def _update_drawdown(self, ts_ms: int):
        self.max_equity = max(self.max_equity, self.capital)
        dd_pct = (self.capital - self.max_equity) / self.max_equity * 100.0 if self.max_equity > 0 else 0.0
        self.max_dd_pct = min(self.max_dd_pct, dd_pct)  # most negative
        self.equity_curve.append((ts_ms, self.capital))

    # ----- Bar handler (works on CLOSED bars only) -----
    def on_bar(self, bar_ts_ms: int, df: pd.DataFrame, symbol: str,
               trade_writer, strategy_name: str, timeframe: str):

        # Make sure we have enough history for lookback computations
        if len(df) < self.lookback + 1:
            self._update_drawdown(bar_ts_ms)
            return

        # Compute Quiet condition from the latest closed bar
        df_tmp = df.tail(self.lookback + 2).copy()
        df_tmp["tr"] = wilder_true_range(df_tmp)
        tr = float(df_tmp["tr"].iloc[-1])
        price = float(df_tmp["close"].iloc[-1])

        # --- Manage open position (always) ---
        if self.position is not None:
            self.bars_held += 1

            if self.position == "long":
                profit_pct = (price - self.entry_price) / self.entry_price
                exit_reason = "TP" if profit_pct >= self.tp else ("SL" if profit_pct <= -self.sl else None)
            else:
                profit_pct = (self.entry_price - price) / self.entry_price
                exit_reason = "TP" if profit_pct >= self.tp else ("SL" if profit_pct <= -self.sl else None)

            if exit_reason:
                # Backtest-style sizing uses current capital at exit:
                notional = self.capital * self.pos_frac
                pnl_gross = profit_pct * notional
                # Fees: entry paid earlier; pay exit fee now
                fee_exit = self._apply_commission(notional * (1 + profit_pct))
                pnl_net = pnl_gross - fee_exit
                self.capital += pnl_net

                # Update perf aggregates
                if pnl_net >= 0:
                    self.wins_sum += pnl_net
                    self.win_count += 1
                else:
                    self.losses_sum += pnl_net  # negative
                    self.loss_count += 1

                pnl_pct_equity = (pnl_net / max(1e-9, self.entry_equity_at_trade)) * 100.0

                # Log trade
                trade_writer.writerow([
                    strategy_name, timeframe, symbol,
                    pd.to_datetime(self.entry_time_ms, unit="ms", utc=True).isoformat(),
                    pd.to_datetime(bar_ts_ms, unit="ms", utc=True).isoformat(),
                    self.position,
                    f"{self.entry_price:.12f}",
                    f"{price:.12f}",
                    f"{pnl_net:.6f}",
                    f"{pnl_pct_equity:.6f}",
                    exit_reason,
                    self.bars_held
                ])

                # Reset position
                self.position = None
                self.entry_price = 0.0
                self.entry_time_ms = None
                self.bars_held = 0

        # --- New Entry (only if FLAT) ---
        if self.position is None:
            # Quiet market requirement
            is_quiet = (price > 0) and ((tr / price) < self.quiet_thresh)
            if is_quiet:
                look = df_tmp.tail(self.lookback)
                low = float(look["low"].min()); high = float(look["high"].max())
                side_zone = band_position(price, low, high)

                if side_zone == "lower":
                    # Enter LONG; pay entry fee now (capital reduces)
                    notional = self.capital * self.pos_frac
                    fee_entry = self._apply_commission(notional)
                    self.capital -= fee_entry

                    self.position = "long"
                    self.entry_price = price
                    self.entry_time_ms = bar_ts_ms
                    self.entry_equity_at_trade = self.capital
                    self.bars_held = 0

                elif side_zone == "upper":
                    # Enter SHORT; pay entry fee now
                    notional = self.capital * self.pos_frac
                    fee_entry = self._apply_commission(notional)
                    self.capital -= fee_entry

                    self.position = "short"
                    self.entry_price = price
                    self.entry_time_ms = bar_ts_ms
                    self.entry_equity_at_trade = self.capital
                    self.bars_held = 0

        # Update drawdown/equity
        self._update_drawdown(bar_ts_ms)

    # ----- Live stats string -----
    def stats_string(self) -> str:
        total_trades = self.win_count + self.loss_count
        win_rate = (100.0 * self.win_count / total_trades) if total_trades else 0.0
        pf = (abs(self.wins_sum / self.losses_sum) if self.losses_sum != 0 else (float("inf") if self.wins_sum > 0 else 0.0))
        return (f"Equity=${self.capital:,.2f} | DD={self.max_dd_pct:.2f}% | "
                f"Trades={total_trades} | Win%={win_rate:.2f}% | PF={pf:.3f} | "
                f"Pos={self.position or 'flat'}")

# =========================
# ====== MAIN LOOP ========
# =========================
def main():
    tf_sec = timeframe_to_seconds(TIMEFRAME)

    # Init ccxt exchange (public data only)
    ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})

    # Preload history (closed candles)
    limit = min(CANDLE_HISTORY, 1000)
    ohlcv = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
    if not ohlcv:
        raise RuntimeError("No OHLCV data received from exchange.")

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    df = (pd.DataFrame(ohlcv, columns=cols)
            .astype({"timestamp":"int64","open":"float64","high":"float64",
                     "low":"float64","close":"float64","volume":"float64"}))

    # Prepare CSV writer
    strategy_name = "ConsolidationBounce"
    safe_symbol = SYMBOL.replace("/", "")
    out_path = Path(f"{strategy_name}_{safe_symbol}_{TIMEFRAME}_trades.csv")
    header = ["strategy","timeframe","symbol","entry_time","exit_time","side",
              "entry_price","exit_price","pnl_net","pnl_pct_equity","exit_reason","bars_held"]
    ensure_csv_header(out_path, header)
    f_csv = open(out_path, "a", newline="")
    trade_writer = csv.writer(f_csv)

    # Initialize strategy
    strat = ConsolidationBounceForward(
        lookback=LOOKBACK,
        quiet_thresh=QUIET_THRESH,
        tp=TP,
        sl=SL,
        initial_capital=INITIAL_CAPITAL,
        pos_frac=EFFECTIVE_POS_SIZE,
        commission=COMMISSION
    )

    print(f"Forward test started — {EXCHANGE_ID}  {SYMBOL}  {TIMEFRAME}")
    print(f"Params  | lookback={LOOKBACK}  quiet={QUIET_THRESH}  tp={TP}  sl={SL}")
    print(f"Risk    | POSITION_SIZE={POSITION_SIZE}  RISK_MULTIPLIER={RISK_MULTIPLIER}  EFFECTIVE_POS={EFFECTIVE_POS_SIZE}")
    print(f"Fees    | commission per side = {COMMISSION:.4f}")
    print(f"Output  | trades -> {out_path.resolve()}")

    # Process the last closed bar first
    last_ts = int(df["timestamp"].iloc[-1])
    df_proc = df.tail(max(LOOKBACK + 3, 50)).copy()
    strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)
    print(f"[{pd.to_datetime(last_ts, unit='ms', utc=True).isoformat()}] {strat.stats_string()}")

    try:
        while True:
            # Fetch a couple of latest bars to check for a new close
            latest = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=3)
            if latest:
                ts_new = int(latest[-1][0])
                if ts_new > last_ts:  # a NEW closed bar arrived
                    # Refresh a longer recent history so band/TR stay consistent
                    hist = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
                    df = (pd.DataFrame(hist, columns=cols)
                            .astype({"timestamp":"int64","open":"float64","high":"float64",
                                     "low":"float64","close":"float64","volume":"float64"}))
                    last_ts = ts_new
                    df_proc = df.tail(max(LOOKBACK + 3, 50)).copy()

                    # Strategy step on the latest CLOSED bar
                    strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)

                    # Print heartbeat stats
                    print(f"[{pd.to_datetime(last_ts, unit='ms', utc=True).isoformat()}] "
                          f"Close={df_proc['close'].iloc[-1]:.12f}  {strat.stats_string()}")

            time.sleep(POLL_SEC)

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt — stopping forward test.")
    except Exception as e:
        print(f"\nRuntime error: {e}")
    finally:
        f_csv.close()
        print(f"Trades saved to: {out_path.resolve()}")
        print(f"Final equity: ${strat.capital:,.2f} | Max DD: {strat.max_dd_pct:.2f}% | "
              f"Position: {strat.position or 'flat'}")


if __name__ == "__main__":
    main()
