#!/usr/bin/env python3
"""
Forward Test (Paper Trading) — Consolidation Bounce (SHIB/USDT)

Matches your backtest rules + risk knob + profitable-hours entry filter.

Backtest rules mirrored here:
  • lookback = 14
  • quiet_threshold = 0.01          (TR/price < 1.0%)
  • tp = 0.002                      (+0.20%)
  • sl = 0.002                      (-0.20%)
  • Entry logic: only when market is 'quiet' AND current UTC hour ∈ ALLOWED_UTC_HOURS,
                 and price is in lower/upper third of the lookback band.
  • Exit logic: TP/SL checked on the close of each completed bar. Positions can exit at any hour.
  • PnL sizing (backtest style): pnl = profit_pct * capital * effective_pos_size
  • Fees: commission=0.002 per side (applied on entry & exit)
  • Uses CLOSED candles only (new decisions only when a new bar closes).

Saves closed trades to:
  "ConsolidationBounce_SHIB_<SYMBOL_NO_SLASH>_<TIMEFRAME>_trades.csv"

Prints live stats each new bar: equity, PnL, open position, rolling max/DD.

NOTE:
- This is a paper forward-test that polls ccxt (no websockets).
- Keep your system clock correct; all timestamps assumed UTC.
- You can kill with Ctrl+C; CSV is flushed on exit.

Total Return:         108.3084%
Max Drawdown:          -5.0001%
Return/DD Ratio:       21.6613
Sharpe Ratio:            0.215
Number of Trades:        26297
Win Rate:                53.18%
Profit Factor:          1.0704
Avg Win:            $    11.78
Avg Loss:           $    -12.5
Avg Bars Held:            2.69
Final Capital:      $ 20830.84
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
TIMEFRAME          = "5m"         # e.g., "1m", "3m", "5m", "15m"
POLL_SEC           = 4            # poll interval in seconds
INITIAL_CAPITAL    = 10_000.0

# Base fraction of capital per trade (backtest-style sizing)
POSITION_SIZE      = 1.0

# 🔧 Risk knob: scales the per-trade risk relative to POSITION_SIZE.
#     1.00 = base risk, 0.50 = half risk, 2.00 = double risk, etc.
RISK_MULTIPLIER    = 0.25
EFFECTIVE_POS_SIZE = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)  # safety clamp

# Commission per side (entry and exit)
COMMISSION         = 0.002        # 0.2% per side, same as your request

# Strategy params (fixed — must match backtest)
LOOKBACK           = 14
QUIET_THRESH       = 0.01         # TR/price < 1.0%
TP                 = 0.002        # +0.20%
SL                 = 0.002        # -0.20%

# Profitable UTC entry windows (from your 3h breakdown):
# Profitable: 00–03, 03–06, 09–12, 12–15, 15–18, 18–21, 21–24
# Not profitable: 06–09
PROFITABLE_WINDOWS_UTC = [(0,3), (3,6), (9,12), (12,15), (15,18), (18,21), (21,24)]
ALLOWED_UTC_HOURS = {h for a,b in PROFITABLE_WINDOWS_UTC for h in range(a, b)}

# How many candles to keep (must be >= lookback+something)
CANDLE_HISTORY     = 600


# =========================
# ====== UTILITIES ========
# =========================
def timeframe_to_seconds(tf: str) -> int:
    units = {"m":60, "h":3600, "d":86400, "w":604800}
    num = int(tf[:-1])
    u = tf[-1]
    if u not in units:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return num * units[u]

def ensure_csv_header(path: Path, header: List[str]) -> None:
    if not path.exists():
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(header)

def wilder_true_range(df: pd.DataFrame) -> pd.Series:
    # df columns: open, high, low, close
    close_prev = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - close_prev).abs()
    tr3 = (df["low"] - close_prev).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def in_allowed_entry_hours(ts_ms: int) -> bool:
    # ts_ms is milliseconds UTC
    hour = pd.to_datetime(ts_ms, unit="ms", utc=True).hour
    return hour in ALLOWED_UTC_HOURS


# =========================
# ==== STRATEGY LOGIC =====
# =========================
class ConsolidationBounceForward:
    """
    Paper-trading engine that mirrors your backtest logic.

    - Entry only when:
        quiet (TR/price < QUIET_THRESH) AND UTC hour ∈ ALLOWED_UTC_HOURS AND band thirds condition.
    - Exit:
        TP/SL on close of bar (checked every closed candle).
    - Position sizing:
        notional = capital * EFFECTIVE_POS_SIZE
        pnl = profit_pct * notional
        fees = entry (notional*COMMISSION) + exit (notional*(1+profit_pct)*COMMISSION)
        capital += pnl - fees
    """

    def __init__(self,
                 lookback: int,
                 quiet_thresh: float,
                 tp: float,
                 sl: float,
                 initial_capital: float,
                 pos_frac: float,
                 commission: float):
        self.lookback = lookback
        self.quiet_thresh = quiet_thresh
        self.tp = tp
        self.sl = sl
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.pos_frac = pos_frac
        self.commission = commission

        # Position state
        self.position: Optional[str] = None  # 'long'|'short'|None
        self.entry_price: float = 0.0
        self.entry_time: Optional[int] = None  # ms
        self.entry_equity_at_trade: float = initial_capital
        self.bars_held: int = 0

        # Equity/DD tracking
        self.equity_curve: List[Tuple[int, float]] = []
        self.max_equity_seen: float = initial_capital
        self.max_drawdown_pct: float = 0.0
        self.closed_trades: int = 0
        self.winning_trades: int = 0
        self.gross_pnl: float = 0.0

    @staticmethod
    def _true_range_last(df: pd.DataFrame) -> float:
        return float(wilder_true_range(df).iloc[-1])

    @staticmethod
    def _band(df: pd.DataFrame, lookback: int) -> Tuple[float, float]:
        seg = df.tail(lookback)
        return float(seg["low"].min()), float(seg["high"].max())

    @staticmethod
    def _band_pos(price: float, low: float, high: float) -> str:
        rng = high - low
        if rng <= 0:
            return "middle"
        lower_top = low + rng/3.0
        upper_bot = high - rng/3.0
        if price <= lower_top:
            return "lower"
        if price >= upper_bot:
            return "upper"
        return "middle"

    def _apply_commission(self, notional: float) -> float:
        return notional * self.commission

    def _update_dd(self, ts_ms: int):
        eq = self.capital
        self.max_equity_seen = max(self.max_equity_seen, eq)
        dd_pct = 0.0 if self.max_equity_seen <= 0 else (eq - self.max_equity_seen) / self.max_equity_seen * 100.0
        self.max_drawdown_pct = min(self.max_drawdown_pct, dd_pct)  # dd_pct is negative (or 0)

        self.equity_curve.append((ts_ms, eq))

    def on_bar(self, bar_ts_ms: int, df: pd.DataFrame, symbol: str,
               trade_writer, strategy_name: str, timeframe: str):
        """
        bar_ts_ms: ms close time of the latest COMPLETED candle
        df: recent candles (must include the CLOSED bar)
        """
        price = float(df["close"].iloc[-1])
        tr    = self._true_range_last(df)

        # ==== Manage open position (always) ====
        if self.position is not None:
            self.bars_held += 1
            if self.position == "long":
                profit_pct = (price - self.entry_price) / self.entry_price
                exit_reason = None
                if profit_pct >= self.tp:
                    exit_reason = "TP"
                elif profit_pct <= -self.sl:
                    exit_reason = "SL"

                if exit_reason:
                    notional = self.capital * self.pos_frac
                    pnl = profit_pct * notional
                    fees = self._apply_commission(notional) + self._apply_commission(notional * (1 + profit_pct))
                    pnl_net = pnl - fees
                    self.capital += pnl_net
                    self.gross_pnl += pnl_net
                    self.closed_trades += 1
                    if pnl_net > 0:
                        self.winning_trades += 1

                    pnl_pct_equity = (pnl_net / max(1e-9, self.entry_equity_at_trade)) * 100.0

                    trade_writer.writerow([
                        strategy_name, timeframe, symbol,
                        pd.to_datetime(self.entry_time, unit="ms", utc=True).isoformat(),
                        pd.to_datetime(bar_ts_ms, unit="ms", utc=True).isoformat(),
                        "long",
                        f"{self.entry_price:.12f}",
                        f"{price:.12f}",
                        f"{pnl_net:.4f}",
                        f"{pnl_pct_equity:.6f}",
                        exit_reason,
                        self.bars_held
                    ])

                    # Reset
                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.bars_held = 0

            else:  # short
                profit_pct = (self.entry_price - price) / self.entry_price
                exit_reason = None
                if profit_pct >= self.tp:
                    exit_reason = "TP"
                elif profit_pct <= -self.sl:
                    exit_reason = "SL"

                if exit_reason:
                    notional = self.capital * self.pos_frac
                    pnl = profit_pct * notional
                    fees = self._apply_commission(notional) + self._apply_commission(notional * (1 + profit_pct))
                    pnl_net = pnl - fees
                    self.capital += pnl_net
                    self.gross_pnl += pnl_net
                    self.closed_trades += 1
                    if pnl_net > 0:
                        self.winning_trades += 1

                    pnl_pct_equity = (pnl_net / max(1e-9, self.entry_equity_at_trade)) * 100.0

                    trade_writer.writerow([
                        strategy_name, timeframe, symbol,
                        pd.to_datetime(self.entry_time, unit="ms", utc=True).isoformat(),
                        pd.to_datetime(bar_ts_ms, unit="ms", utc=True).isoformat(),
                        "short",
                        f"{self.entry_price:.12f}",
                        f"{price:.12f}",
                        f"{pnl_net:.4f}",
                        f"{pnl_pct_equity:.6f}",
                        exit_reason,
                        self.bars_held
                    ])

                    # Reset
                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.bars_held = 0

        # ==== Flat: consider new entry — ONLY allowed hours + quiet market ====
        if self.position is None:
            if (price > 0.0) and (tr / price < self.quiet_thresh) and in_allowed_entry_hours(bar_ts_ms):
                low, high = self._band(df, self.lookback)
                band_pos = self._band_pos(price, low, high)
                if band_pos == "lower":
                    # enter long; pay entry fee
                    notional = self.capital * self.pos_frac
                    fee = self._apply_commission(notional)
                    self.capital -= fee
                    self.position = "long"
                    self.entry_price = price
                    self.entry_time = bar_ts_ms
                    self.entry_equity_at_trade = self.capital
                    self.bars_held = 0
                elif band_pos == "upper":
                    # enter short; pay entry fee
                    notional = self.capital * self.pos_frac
                    fee = self._apply_commission(notional)
                    self.capital -= fee
                    self.position = "short"
                    self.entry_price = price
                    self.entry_time = bar_ts_ms
                    self.entry_equity_at_trade = self.capital
                    self.bars_held = 0

        # ==== Update equity/DD ====
        self._update_dd(bar_ts_ms)


# =========================
# ====== MAIN LOOP ========
# =========================
def main():
    tf_sec = timeframe_to_seconds(TIMEFRAME)

    ex = getattr(ccxt, EXCHANGE_ID)({
        "enableRateLimit": True,
    })

    # Pre-fetch initial history
    limit = min(CANDLE_HISTORY, 1000)
    ohlcv = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
    if not ohlcv:
        raise RuntimeError("No OHLCV data received on startup.")

    cols = ["timestamp","open","high","low","close","volume"]
    df = pd.DataFrame(ohlcv, columns=cols).astype({
        "timestamp":"int64","open":"float64","high":"float64",
        "low":"float64","close":"float64","volume":"float64"
    })

    # Prepare CSV
    strategy_name = "ConsolidationBounce_SHIB"
    safe_symbol = SYMBOL.replace("/", "")
    out_name = f"{strategy_name}_{safe_symbol}_{TIMEFRAME}_trades.csv"
    out_path = Path(out_name)
    header = ["strategy","timeframe","symbol","entry_time","exit_time","side",
              "entry_price","exit_price","pnl_net","pnl_pct_equity","exit_reason","bars_held"]
    ensure_csv_header(out_path, header)
    f_csv = open(out_path, "a", newline="")
    trade_writer = csv.writer(f_csv)

    # Init Strategy
    strat = ConsolidationBounceForward(
        lookback=LOOKBACK,
        quiet_thresh=QUIET_THRESH,
        tp=TP,
        sl=SL,
        initial_capital=INITIAL_CAPITAL,
        pos_frac=EFFECTIVE_POS_SIZE,
        commission=COMMISSION
    )

    print(f"Forward test started | {EXCHANGE_ID}  {SYMBOL}  {TIMEFRAME}")
    print(f"Capital: ${strat.capital:,.2f} | PosFrac: {EFFECTIVE_POS_SIZE} | Commission/side: {COMMISSION}")
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in PROFITABLE_WINDOWS_UTC])})")

    try:
        last_closed_ts = int(df["timestamp"].iloc[-1])

        # Process the latest closed bar once before loop (to sync state)
        df_proc = df.copy().tail(max(LOOKBACK+3, 60))
        strat.on_bar(last_closed_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)

        while True:
            # Fetch a tiny tail to detect a NEW closed candle
            new_tail = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=3)
            if new_tail:
                ts_last = int(new_tail[-1][0])
                if ts_last > last_closed_ts:
                    # A new CLOSED bar is available — rebuild a bounded history for calc stability
                    hist = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
                    df = pd.DataFrame(hist, columns=cols).astype({
                        "timestamp":"int64","open":"float64","high":"float64",
                        "low":"float64","close":"float64","volume":"float64"
                    })

                    last_closed_ts = ts_last
                    df_proc = df.tail(max(LOOKBACK+3, 60)).copy()

                    strat.on_bar(last_closed_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)

                    # ---- Live printout ----
                    t_iso = pd.to_datetime(last_closed_ts, unit="ms", utc=True).isoformat()
                    eq = strat.capital
                    dd = strat.max_drawdown_pct
                    pos = strat.position or "flat"
                    print(f"[{t_iso}] Close={df_proc['close'].iloc[-1]:.12f}  "
                          f"Equity=${eq:,.2f}  MaxDD={dd:.2f}%  Pos={pos}  "
                          f"ClosedTrades={strat.closed_trades}  WinRate="
                          f"{(100*strat.winning_trades/max(1, strat.closed_trades)):.2f}%  "
                          f"CumPnL=${strat.gross_pnl:,.2f}")

            time.sleep(POLL_SEC)

    except KeyboardInterrupt:
        print("\nStopping forward test (KeyboardInterrupt).")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        f_csv.close()
        print(f"Trades saved to: {out_path.resolve()}")
        print(f"Final Equity: ${strat.capital:,.2f}  MaxDD: {strat.max_drawdown_pct:.2f}%")

if __name__ == "__main__":
    main()
