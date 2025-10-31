#!/usr/bin/env python3
"""
Forward Test (Paper Trading) for Consolidation-Bounce Strategy using ccxt

- Streams candles by polling ccxt.fetch_ohlcv().
- Strategy (fixed params): lookback=14, quiet_thresh=0.007, tp=0.002, sl=0.003
- Only opens new trades during profitable UTC hours (09:00–24:00). Positions are managed at all hours.
- Applies commission of 0.002 per side (0.2% on entry AND 0.2% on exit).
- Saves closed trades to CSV: "ConsolidationBounce_<SYMBOL>_<TIMEFRAME>_trades.csv"
- Prints live stats each bar: equity, P&L, max equity & drawdown, open position status.

Total Return:          52.3955%
Max Drawdown:          -5.2804%
Return/DD Ratio:        9.9227
Sharpe Ratio:           0.1011
Number of Trades:        42956
Win Rate:                58.98%
Profit Factor:           1.051
Avg Win:            $     4.26
Avg Loss:           $    -5.83
Avg Bars Held:            6.95
Final Capital:      $ 15239.55
"""

import time
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import ccxt
import pandas as pd
import numpy as np

# =========================
# ===== USER SETTINGS =====
# =========================
EXCHANGE_ID        = "binance"       # e.g., "binance", "bybit", "okx"
SYMBOL             = "UNI/USDT"      # ccxt market symbol
TIMEFRAME          = "1m"            # "1m","3m","5m","15m","1h",...
POLL_SEC           = 3               # poll frequency (seconds)
CANDLE_HISTORY     = 600             # keep enough candles (>= lookback + buffer)

INITIAL_CAPITAL    = 10_000.0
POSITION_SIZE      = 1.0             # base fraction of capital per trade (matches backtest)
RISK_MULTIPLIER    = 0.12            # 🔧 risk knob: 0.25=quarter risk, 1.0=base, 2.0=double
EFFECTIVE_POS_SIZE = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)

COMMISSION         = 0.002           # 0.2% per side (entry & exit)

# ======= FIXED BEST PARAMS =======
BEST_LOOKBACK      = 14
BEST_QUIET_THRESH  = 0.007           # TR/price < 0.7%
BEST_TP            = 0.002           # +0.20% take profit
BEST_SL            = 0.003           # -0.30% stop loss
# =====================================================

# ======= PROFITABLE ENTRY WINDOWS (UTC) =======
# From your 3h breakdown: positive returns in 09–12, 12–15, 15–18, 18–21, 21–24
PROFITABLE_WINDOWS_UTC = [(9,12),(12,15),(15,18),(18,21),(21,24)]
ALLOWED_UTC_HOURS = {h for a,b in PROFITABLE_WINDOWS_UTC for h in range(a, b)}
# ==============================================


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
    tr3 = (df["low"] - close_prev).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

def in_allowed_entry_hours(ts_ms: int) -> bool:
    hour = pd.to_datetime(ts_ms, unit="ms", utc=True).hour
    return hour in ALLOWED_UTC_HOURS

def fmt_usd(x: float) -> str:
    return f"${x:,.2f}"


# =========================
# ==== STRATEGY LOGIC =====
# =========================
class ConsolidationBounceForward:
    """
    Forward-test implementation mirroring your backtest:

    Entry:
      - Quiet market: TR/price < quiet_threshold
      - UTC hour allowed for entries
      - Band thirds: LONG in lower third, SHORT in upper third
      - Deduct entry fee immediately (one side)

    Exit (checked every bar regardless of hour):
      - LONG: TP if (price/entry - 1) >= tp; SL if <= -sl
      - SHORT: TP if (entry/price - 1) >= tp; SL if <= -sl
      - At exit, subtract ONLY exit fee (other side)

    Sizing & PnL (matches backtest style):
      - notional = capital * pos_frac (at time of exit)
      - pnl_before_fees = profit_pct * notional
      - net PnL = pnl_before_fees - exit_fee (entry fee was already deducted)
      - capital += net PnL
    """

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
        self.capital = initial_capital
        self.initial_capital = initial_capital
        self.pos_frac = pos_frac
        self.commission = commission

        # State
        self.position: Optional[str] = None   # 'long'|'short'|None
        self.entry_price: float = 0.0
        self.entry_time: Optional[int] = None
        self.entry_equity_at_trade: float = self.capital
        self.bars_held: int = 0

        # Equity/DD tracking
        self.equity_curve: List[Tuple[int,float]] = []
        self.max_equity: float = initial_capital
        self.max_dd_pct: float = 0.0

        # Last trade summary (for printing)
        self.last_trade_pnl: float = 0.0
        self.last_trade_reason: str = ""

    def _update_dd(self):
        if self.capital > self.max_equity:
            self.max_equity = self.capital
        dd_pct = 0.0 if self.max_equity <= 0 else (self.capital - self.max_equity) / self.max_equity * 100.0
        self.max_dd_pct = min(self.max_dd_pct, dd_pct)

    def calc_true_range(self, df: pd.DataFrame) -> float:
        tr_series = wilder_true_range(df)
        return float(tr_series.iloc[-1])

    def is_quiet_market(self, tr: float, price: float) -> bool:
        return (price > 0) and ((tr / price) < self.quiet_thresh)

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
        if price <= lower_top:
            return "lower"
        if price >= upper_bot:
            return "upper"
        return "middle"

    def _apply_commission(self, notional: float) -> float:
        return notional * self.commission

    def on_bar(self, bar_ts_ms: int, df: pd.DataFrame, symbol: str,
               trade_writer, strategy_name: str, timeframe: str):
        price = float(df["close"].iloc[-1])
        tr    = self.calc_true_range(df)

        # ----- Manage open position (TP/SL always active) -----
        if self.position is not None:
            self.bars_held += 1
            exit_reason = None

            if self.position == "long":
                profit_pct = (price - self.entry_price) / self.entry_price
                if profit_pct >= self.tp:
                    exit_reason = "TP"
                elif profit_pct <= -self.sl:
                    exit_reason = "SL"

                if exit_reason:
                    notional = self.capital * self.pos_frac
                    pnl = profit_pct * notional
                    exit_fee = self._apply_commission(notional * (1 + profit_pct))
                    pnl_net = pnl - exit_fee
                    self.capital += pnl_net
                    self.last_trade_pnl = pnl_net
                    self.last_trade_reason = exit_reason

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

                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.bars_held = 0

            else:  # SHORT
                profit_pct = (self.entry_price - price) / self.entry_price
                if profit_pct >= self.tp:
                    exit_reason = "TP"
                elif profit_pct <= -self.sl:
                    exit_reason = "SL"

                if exit_reason:
                    notional = self.capital * self.pos_frac
                    pnl = profit_pct * notional
                    exit_fee = self._apply_commission(notional * (1 + profit_pct))
                    pnl_net = pnl - exit_fee
                    self.capital += pnl_net
                    self.last_trade_pnl = pnl_net
                    self.last_trade_reason = exit_reason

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

                    self.position = None
                    self.entry_price = 0.0
                    self.entry_time = None
                    self.bars_held = 0

        # ----- New entry only during allowed hours & quiet market -----
        if self.position is None:
            if self.is_quiet_market(tr, price) and in_allowed_entry_hours(bar_ts_ms):
                low, high = self.get_consolidation_band(df)
                band_pos = self.band_position(price, low, high)

                if band_pos in ("lower", "upper"):
                    notional = self.capital * self.pos_frac
                    entry_fee = self._apply_commission(notional)  # pay entry side
                    self.capital -= entry_fee

                    self.position = "long" if band_pos == "lower" else "short"
                    self.entry_price = price
                    self.entry_time = bar_ts_ms
                    self.entry_equity_at_trade = self.capital  # equity AFTER entry fee
                    self.bars_held = 0

        # Track equity & drawdown
        self.equity_curve.append((bar_ts_ms, self.capital))
        self._update_dd()


# =========================
# ====== MAIN LOOP ========
# =========================
def main():
    ex = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})

    # Prefetch initial history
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
    print(f"Initial capital: {fmt_usd(INITIAL_CAPITAL)} | PosFrac: {EFFECTIVE_POS_SIZE} | Commission/side: {COMMISSION:.4f}")
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in PROFITABLE_WINDOWS_UTC])})")

    try:
        last_ts = int(df["timestamp"].iloc[-1])

        # Process the last CLOSED bar once
        df_proc = df.copy().tail(max(BEST_LOOKBACK+2, 50))
        strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)

        while True:
            new = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=3)
            if new:
                ts_new = int(new[-1][0])
                # Only act when a *new closed* bar is seen
                if ts_new > last_ts:
                    hist = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, limit=limit)
                    df = pd.DataFrame(hist, columns=cols).astype({
                        "timestamp":"int64","open":"float64","high":"float64",
                        "low":"float64","close":"float64","volume":"float64"
                    })

                    last_ts = ts_new
                    df_proc = df.copy().tail(max(BEST_LOOKBACK+2, 50))
                    strat.on_bar(last_ts, df_proc, SYMBOL, trade_writer, strategy_name, TIMEFRAME)

                    # ----- Live stats printout -----
                    eq = strat.capital
                    max_eq = strat.max_equity
                    dd_pct = 0.0 if max_eq <= 0 else (eq - max_eq)/max_eq*100.0
                    total_pnl = eq - INITIAL_CAPITAL
                    t_iso = pd.to_datetime(last_ts, unit="ms", utc=True).isoformat()

                    pos = strat.position or "flat"
                    last_pnl = strat.last_trade_pnl
                    last_reason = strat.last_trade_reason

                    print(
                        f"[{t_iso}] Close={df_proc['close'].iloc[-1]:.6f}  "
                        f"Pos={pos:5s}  Eq={fmt_usd(eq)}  PnL={fmt_usd(total_pnl)}  "
                        f"MaxEq={fmt_usd(max_eq)}  DD={dd_pct:.2f}%  "
                        f"LastTradePnL={fmt_usd(last_pnl)}({last_reason})"
                    )

                    # Reset last trade info after printing
                    strat.last_trade_pnl = 0.0
                    strat.last_trade_reason = ""

            time.sleep(POLL_SEC)

    except KeyboardInterrupt:
        print("\nStopping forward test (KeyboardInterrupt).")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        f_csv.close()
        print(f"Trades saved to: {out_path.resolve()}")
        print(f"Final capital: {fmt_usd(strat.capital)}")


if __name__ == "__main__":
    main()
