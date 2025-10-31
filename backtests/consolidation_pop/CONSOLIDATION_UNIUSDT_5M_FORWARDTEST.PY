#!/usr/bin/env python3
"""
Forward Test (Paper Trading) for Consolidation-Bounce Strategy using ccxt

- Mirrors backtest logic:
  * lookback=14, quiet_thresh=0.007, tp=0.002, sl=0.003
  * Entry ONLY during allowed UTC hours (03:00–18:00)
  * Exit/TP/SL evaluated on CLOSED candles
  * Position notional fixed at ENTRY (capital * pos_frac at entry), like backtest
  * Fees: 0.002 per side (entry & exit) on notional/turnover
  * Single position at a time

- Saves closed trades to: "ConsolidationBounce_<SYMBOL>_<TIMEFRAME>_trades.csv"
- Prints live stats each closed bar: equity, profit, return %, max equity, drawdown %, trades, win rate, PF, position status.

lookback=14  quiet_thresh=0.007  tp=0.002  sl=0.003
return=70.02%  max_dd=-5.32%  R/DD=13.16  sharpe=0.22
trades=15513  win_rate=58.45%  pf=1.08  final_capital=$17001.85
"""

import time
import csv
from pathlib import Path
from typing import List, Tuple, Optional

import ccxt
import pandas as pd
import numpy as np

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID        = "binance"       # e.g., "binance", "bybit", "okx"
SYMBOL             = "UNI/USDT"      # ccxt format
TIMEFRAME          = "5m"            # e.g., "1m","3m","5m","15m","1h"
POLL_SEC           = 5               # poll every N seconds for new candles

INITIAL_CAPITAL    = 10_000.0
POSITION_SIZE      = 1.0             # base fraction of capital per trade
RISK_MULTIPLIER    = 0.20            # 🔧 risk knob
EFFECTIVE_POS_SIZE = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)  # safety clamp

COMMISSION         = 0.002           # 0.2% per side (entry and exit)

# Profitable UTC entry windows: 03–18 UTC (from your window tests)
ALLOWED_WINDOWS_UTC = [(3,6),(6,9),(9,12),(12,15),(15,18)]
ALLOWED_UTC_HOURS   = {h for a,b in ALLOWED_WINDOWS_UTC for h in range(a,b)}

# Strategy params (fixed from your best optimization)
BEST_LOOKBACK      = 14
BEST_QUIET_THRESH  = 0.007    # TR/price < 0.007
BEST_TP            = 0.002    # +0.20%
BEST_SL            = 0.003    # -0.30%

# Candle history buffer
CANDLE_HISTORY     = 500


# =========================
# ====== UTILITIES ========
# =========================
def timeframe_to_seconds(tf: str) -> int:
    units = {"m":60, "h":3600, "d":86400, "w":604800}
    num = int(tf[:-1]); u = tf[-1]
    if u not in units:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return num * units[u]

def ensure_csv_header(path: Path, header: List[str]) -> None:
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

def wilder_true_range(df: pd.DataFrame) -> pd.Series:
    close_prev = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - close_prev).abs()
    tr3 = (df["low"]  - close_prev).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def in_allowed_entry_hours(ts_ms: int) -> bool:
    hour = pd.to_datetime(ts_ms, unit="ms", utc=True).hour
    return hour in ALLOWED_UTC_HOURS


# =========================
# ==== STRATEGY LOGIC =====
# =========================
class ConsolidationBounceForward:
    def __init__(self,
                 lookback: int = BEST_LOOKBACK,
                 quiet_thresh: float = BEST_QUIET_THRESH,
                 tp: float = BEST_TP,
                 sl: float = BEST_SL,
                 initial_capital: float = INITIAL_CAPITAL,
                 pos_frac: float = EFFECTIVE_POS_SIZE,
                 commission: float = COMMISSION):
        self.lookback = lookback
        self.quiet_thresh = quiet_thresh
        self.tp = tp
        self.sl = sl

        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.pos_frac = pos_frac
        self.commission = commission

        # Position state
        self.position: Optional[str] = None       # 'long'|'short'|None
        self.entry_price: float = 0.0
        self.entry_time: Optional[int] = None
        self.entry_notional: float = 0.0          # fixed at entry (capital * pos_frac)
        self.entry_entry_fee: float = 0.0         # fee paid at entry
        self.entry_equity_at_trade: float = self.capital
        self.bars_held: int = 0

        # Live metrics
        self.equity_curve: List[Tuple[int,float]] = []  # (timestamp, equity)
        self.run_max_equity: float = self.capital
        self.total_trades: int = 0
        self.wins: int = 0
        self.losses: int = 0
        self.gross_win: float = 0.0
        self.gross_loss: float = 0.0  # negative sum

    # ---- indicators / checks ----
    def calc_true_range(self, df: pd.DataFrame) -> float:
        return float(wilder_true_range(df).iloc[-1])

    def is_quiet_market(self, tr: float, price: float) -> bool:
        return price > 0 and (tr / price) < self.quiet_thresh

    def get_consolidation_band(self, df: pd.DataFrame) -> Tuple[float,float]:
        look = df.tail(self.lookback)
        return float(look["low"].min()), float(look["high"].max())

    @staticmethod
    def band_position(price: float, low: float, high: float) -> str:
        rng = high - low
        if rng <= 0:
            return "middle"
        lower_top = low + rng/3.0
        upper_bot = high - rng/3.0
        if price <= lower_top:  return "lower"
        if price >= upper_bot:  return "upper"
        return "middle"

    def _fee_on_notional(self, notional: float) -> float:
        return notional * self.commission

    # ---- metrics helpers ----
    def _update_equity(self, ts_ms: int):
        self.equity_curve.append((ts_ms, self.capital))
        if self.capital > self.run_max_equity:
            self.run_max_equity = self.capital

    def _current_drawdown_pct(self) -> float:
        if self.run_max_equity <= 0:
            return 0.0
        return (self.capital - self.run_max_equity) / self.run_max_equity * 100.0

    def _total_return_pct(self) -> float:
        return (self.capital / self.initial_capital - 1.0) * 100.0

    def _win_rate_pct(self) -> float:
        return (self.wins / self.total_trades * 100.0) if self.total_trades else 0.0

    def _profit_factor(self) -> float:
        # sum of winners / |sum of losers|
        if self.gross_loss < 0:
            return (self.gross_win / abs(self.gross_loss)) if self.gross_win > 0 else 0.0
        return float('inf') if self.gross_win > 0 else 0.0

    # ---- main bar handler ----
    def on_bar(self, bar_ts_ms: int, df: pd.DataFrame, symbol: str,
               trade_writer, strategy_name: str, timeframe: str):
        price = float(df["close"].iloc[-1])
        tr    = self.calc_true_range(df)

        # Manage open position
        if self.position is not None:
            self.bars_held += 1

            if self.position == "long":
                profit_pct = (price - self.entry_price) / self.entry_price
                exit_reason = "TP" if profit_pct >= self.tp else "SL" if profit_pct <= -self.sl else None

                if exit_reason:
                    # PnL based on FIXED entry_notional (like backtest)
                    pnl_gross = profit_pct * self.entry_notional
                    exit_notional = self.entry_notional * (1 + profit_pct)
                    exit_fee = self._fee_on_notional(exit_notional)
                    pnl_net = pnl_gross - self.entry_entry_fee - exit_fee
                    self.capital += pnl_net

                    # stats
                    self.total_trades += 1
                    if pnl_net > 0:
                        self.wins += 1
                        self.gross_win += pnl_net
                    else:
                        self.losses += 1
                        self.gross_loss += pnl_net  # negative

                    pnl_pct_equity = (pnl_net / max(1e-9, self.entry_equity_at_trade)) * 100.0

                    trade_writer.writerow([
                        strategy_name, timeframe, symbol,
                        pd.to_datetime(self.entry_time, unit="ms", utc=True).isoformat(),
                        pd.to_datetime(bar_ts_ms, unit="ms", utc=True).isoformat(),
                        "long",
                        f"{self.entry_price:.8f}",
                        f"{price:.8f}",
                        f"{pnl_net:.2f}",
                        f"{pnl_pct_equity:.4f}",
                        exit_reason,
                        self.bars_held
                    ])

                    # reset position
                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.entry_notional = 0.0
                    self.entry_entry_fee = 0.0
                    self.bars_held = 0

            else:  # short
                profit_pct = (self.entry_price - price) / self.entry_price
                exit_reason = "TP" if profit_pct >= self.tp else "SL" if profit_pct <= -self.sl else None

                if exit_reason:
                    pnl_gross = profit_pct * self.entry_notional
                    exit_notional = self.entry_notional * (1 + profit_pct)
                    exit_fee = self._fee_on_notional(exit_notional)
                    pnl_net = pnl_gross - self.entry_entry_fee - exit_fee
                    self.capital += pnl_net

                    # stats
                    self.total_trades += 1
                    if pnl_net > 0:
                        self.wins += 1
                        self.gross_win += pnl_net
                    else:
                        self.losses += 1
                        self.gross_loss += pnl_net  # negative

                    pnl_pct_equity = (pnl_net / max(1e-9, self.entry_equity_at_trade)) * 100.0

                    trade_writer.writerow([
                        strategy_name, timeframe, symbol,
                        pd.to_datetime(self.entry_time, unit="ms", utc=True).isoformat(),
                        pd.to_datetime(bar_ts_ms, unit="ms", utc=True).isoformat(),
                        "short",
                        f"{self.entry_price:.8f}",
                        f"{price:.8f}",
                        f"{pnl_net:.2f}",
                        f"{pnl_pct_equity:.4f}",
                        exit_reason,
                        self.bars_held
                    ])

                    # reset position
                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.entry_notional = 0.0
                    self.entry_entry_fee = 0.0
                    self.bars_held = 0

        # Flat: consider new entries ONLY in allowed hours & quiet markets
        if self.position is None:
            if self.is_quiet_market(tr, price) and in_allowed_entry_hours(bar_ts_ms):
                low, high = self.get_consolidation_band(df)
                band_pos = self.band_position(price, low, high)

                if band_pos in ("lower", "upper"):
                    # Enter: compute fixed notional and pay entry fee now
                    entry_notional = self.capital * self.pos_frac
                    entry_fee = self._fee_on_notional(entry_notional)
                    self.capital -= entry_fee

                    self.position = "long" if band_pos == "lower" else "short"
                    self.entry_price = price
                    self.entry_time = bar_ts_ms
                    self.entry_notional = entry_notional
                    self.entry_entry_fee = entry_fee
                    self.entry_equity_at_trade = self.capital  # equity after fee
                    self.bars_held = 0

        # Update equity metrics after processing this bar
        self._update_equity(bar_ts_ms)

    # pretty print current stats
    def print_heartbeat(self, ts_ms: int, last_close: float):
        t_iso = pd.to_datetime(ts_ms, unit="ms", utc=True).isoformat()
        dd_pct = self._current_drawdown_pct()
        ret_pct = self._total_return_pct()
        pf = self._profit_factor()
        win_rate = self._win_rate_pct()
        pos = self.position or "flat"
        msg = (
            f"[{t_iso}] Close={last_close:.6f}  "
            f"Equity=${self.capital:,.2f}  Return={ret_pct:.2f}%  "
            f"MaxEq=${self.run_max_equity:,.2f}  DD={dd_pct:.2f}%  "
            f"Trades={self.total_trades}  WinRate={win_rate:.2f}%  PF={pf:.2f}  "
            f"Pos={pos}"
        )
        print(msg)


# =========================
# ====== MAIN LOOP ========
# =========================
def main():
    tf_sec = timeframe_to_seconds(TIMEFRAME)
    ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})

    # Pre-fetch initial history
    limit = min(CANDLE_HISTORY, 1000)
    ohlcv = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
    if not ohlcv:
        raise RuntimeError("No OHLCV data received.")

    cols = ["timestamp","open","high","low","close","volume"]
    df = pd.DataFrame(ohlcv, columns=cols).astype({
        "timestamp":"int64","open":"float64","high":"float64",
        "low":"float64","close":"float64","volume":"float64"
    })

    # Output trades CSV
    strategy_name = "ConsolidationBounce"
    safe_symbol = SYMBOL.replace("/", "")
    out_name = f"{strategy_name}_{safe_symbol}_{TIMEFRAME}_trades.csv"
    out_path = Path(out_name)
    header = ["strategy","timeframe","symbol","entry_time","exit_time","side",
              "entry_price","exit_price","pnl_net","pnl_pct_equity","exit_reason","bars_held"]
    ensure_csv_header(out_path, header)
    f_csv = open(out_path, "a", newline="")
    trade_writer = csv.writer(f_csv)

    strat = ConsolidationBounceForward(
        lookback=BEST_LOOKBACK,
        quiet_thresh=BEST_QUIET_THRESH,
        tp=BEST_TP,
        sl=BEST_SL,
        initial_capital=INITIAL_CAPITAL,
        pos_frac=EFFECTIVE_POS_SIZE,
        commission=COMMISSION
    )

    print(f"Forward test started | {EXCHANGE_ID} {SYMBOL} {TIMEFRAME}")
    print(f"StartCapital=${strat.capital:.2f} | PosFrac={EFFECTIVE_POS_SIZE} | Commission/side={COMMISSION}")
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in ALLOWED_WINDOWS_UTC])})")

    try:
        last_ts = int(df["timestamp"].iloc[-1])

        # Process last closed bar once to sync state
        df_proc = df.tail(max(BEST_LOOKBACK+2, 50)).copy()
        strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)
        strat.print_heartbeat(last_ts, float(df_proc["close"].iloc[-1]))

        while True:
            # Poll for a new closed candle (timestamp increases when a bar closes)
            new = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=3)
            if new:
                ts_new = int(new[-1][0])
                if ts_new > last_ts:
                    # Refresh bounded recent history for indicator stability
                    hist = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
                    df = pd.DataFrame(hist, columns=cols).astype({
                        "timestamp":"int64","open":"float64","high":"float64",
                        "low":"float64","close":"float64","volume":"float64"
                    })

                    last_ts = ts_new
                    df_proc = df.tail(max(BEST_LOOKBACK+2, 50)).copy()

                    strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)
                    strat.print_heartbeat(last_ts, float(df_proc["close"].iloc[-1]))

            time.sleep(POLL_SEC)

    except KeyboardInterrupt:
        print("\nStopping forward test (KeyboardInterrupt).")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        f_csv.close()
        print(f"Trades saved to: {out_path.resolve()}")
        print(f"Final capital: ${strat.capital:,.2f}")


if __name__ == "__main__":
    main()
