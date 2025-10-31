#!/usr/bin/env python3
"""
Consolidation Bounce Backtest — ICP/USDT (Single CSV, Fixed Params, entries ONLY in profitable 2h UTC windows)

BEST PARAMS (applied):
  lookback=14, quiet_thresh=0.01, tp=0.002, sl=0.0025

What this script does:
- Loads a single CSV (UTC timestamps) with columns: datetime, open, high, low, close, volume
- Backtests the strategy using the fixed params
- New positions are ONLY opened during profitable 2-hour UTC windows you selected
  (TP/SL/EOD are still managed on every bar)
- Prints a compact performance report

Notes:
- No slippage or commissions (matches your baseline backtester).
- Position sizing style: pnl = profit_pct * capital * position_size
- Entry logic: quiet TR filter + thirds band (lower=long / upper=short)
- Exit logic: TP/SL checked on bar close; EOD liquidation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# =========================
# ===== USER SETTINGS =====
# =========================
CSV_PATH         = r"/Users/nathan/Documents/Quant/backtesting_env/lab/3_consolidation_pop_algo/binance_ICPUSDT_1m_52w.csv"
INITIAL_CAPITAL  = 10_000.0
POSITION_SIZE    = 0.16   # fraction of capital per trade

# ======= FIXED PARAMS (BEST) =======
BEST_LOOKBACK      = 14
BEST_QUIET_THRESH  = 0.01    # TR/price < 1.0%
BEST_TP            = 0.002   # +0.20% take profit
BEST_SL            = 0.0025  # -0.25% stop loss
# ===================================

# ======= PROFITABLE ENTRY WINDOWS (UTC) =======
# From your 2h study: keep positive windows, exclude 22–24 (tiny +1.24%), and exclude negative windows 02–04, 06–08
# Kept: 00–02, 04–06, 08–10, 10–12, 12–14, 14–16, 16–18, 18–20, 20–22
PROFITABLE_WINDOWS_UTC = [(0,2), (4,6), (8,10), (10,12), (12,14), (14,16), (16,18), (18,20), (20,22)]
ALLOWED_UTC_HOURS = {h for a,b in PROFITABLE_WINDOWS_UTC for h in range(a, b)}
# ==============================================


class ConsolidationBounceStrategy:
    """
    Mean-reversion: trade bounces inside consolidation during quiet periods.

    Entry (when flat):
      - Quiet market (True Range / price < quiet_threshold)
      - UTC hour ∈ allowed_entry_hours (profitable sessions)
      - Band thirds of lookback-high/low:
          * lower third  -> long
          * upper third  -> short
    Exit:
      - TP/SL on close of each bar
      - Final bar liquidation
    Sizing (as in your backtest core):
      pnl = profit_pct * capital * position_size
    """

    def __init__(
        self,
        lookback_period: int = BEST_LOOKBACK,
        quiet_threshold: float = BEST_QUIET_THRESH,
        tp_long: float = BEST_TP,
        sl_long: float = BEST_SL,
        tp_short: float = BEST_TP,
        sl_short: float = BEST_SL,
        initial_capital: float = INITIAL_CAPITAL,
        position_size: float = POSITION_SIZE,
        allowed_entry_hours: Optional[set] = ALLOWED_UTC_HOURS,   # restrict entries to profitable hours
    ):
        self.lookback_period = lookback_period
        self.quiet_threshold = quiet_threshold
        self.tp_long = tp_long
        self.sl_long = sl_long
        self.tp_short = tp_short
        self.sl_short = sl_short
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.allowed_entry_hours = allowed_entry_hours

    @staticmethod
    def calculate_true_range(df: pd.DataFrame) -> pd.Series:
        close_prev = df['close'].shift(1)
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - close_prev).abs()
        tr3 = (df['low'] - close_prev).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    def is_quiet_market(self, tr: float, price: float) -> bool:
        return (price > 0) and ((tr / price) < self.quiet_threshold)

    def get_consolidation_band(self, df: pd.DataFrame, idx: int) -> Tuple[float, float]:
        start_idx = max(0, idx - self.lookback_period + 1)
        seg = df.iloc[start_idx:idx + 1]
        return float(seg['low'].min()), float(seg['high'].max())

    @staticmethod
    def get_band_position(price: float, low: float, high: float) -> str:
        rng = high - low
        if rng <= 0:
            return 'middle'
        lower_top = low + rng / 3.0
        upper_bot = high - rng / 3.0
        if price <= lower_top:
            return 'lower'
        if price >= upper_bot:
            return 'upper'
        return 'middle'

    def backtest(self, df: pd.DataFrame, symbol: str = "Unknown") -> Dict:
        df = df.copy().sort_values('datetime').reset_index(drop=True)
        df['true_range'] = self.calculate_true_range(df)

        position = None       # 'long' / 'short' / None
        entry_price = 0.0
        entry_idx = 0
        capital = self.initial_capital
        equity_curve = [capital]
        trades: List[Dict] = []

        for idx in range(self.lookback_period, len(df)):
            row = df.iloc[idx]
            price = float(row['close'])
            tr    = float(row['true_range'])
            hour  = int(row['datetime'].hour)  # UTC hour

            # Manage open position every bar
            if position is not None:
                pnl = 0.0
                exit_reason = None

                if position == 'long':
                    profit_pct = (price - entry_price) / entry_price
                    if profit_pct >= self.tp_long:
                        exit_reason = 'TP'
                        pnl = profit_pct * capital * self.position_size
                    elif profit_pct <= -self.sl_long:
                        exit_reason = 'SL'
                        pnl = profit_pct * capital * self.position_size
                else:  # short
                    profit_pct = (entry_price - price) / entry_price
                    if profit_pct >= self.tp_short:
                        exit_reason = 'TP'
                        pnl = profit_pct * capital * self.position_size
                    elif profit_pct <= -self.sl_short:
                        exit_reason = 'SL'
                        pnl = profit_pct * capital * self.position_size

                if exit_reason:
                    capital += pnl
                    trades.append({
                        'entry_time': df.iloc[entry_idx]['datetime'],
                        'exit_time': row['datetime'],
                        'direction': position,
                        'entry_price': entry_price,
                        'exit_price': price,
                        'pnl': pnl,
                        'pnl_pct': (pnl / (self.initial_capital * self.position_size)) * 100.0 if self.position_size > 0 else 0.0,
                        'exit_reason': exit_reason,
                        'bars_held': idx - entry_idx
                    })
                    position, entry_price, entry_idx = None, 0.0, 0

            # Flat: evaluate new entry — ONLY in allowed hours & quiet markets
            if position is None:
                if not self.is_quiet_market(tr, price):
                    equity_curve.append(capital)
                    continue
                if (self.allowed_entry_hours is not None) and (hour not in self.allowed_entry_hours):
                    equity_curve.append(capital)
                    continue

                band_low, band_high = self.get_consolidation_band(df, idx)
                band_pos = self.get_band_position(price, band_low, band_high)
                if band_pos == 'lower':
                    position = 'long'
                    entry_price = price
                    entry_idx = idx
                elif band_pos == 'upper':
                    position = 'short'
                    entry_price = price
                    entry_idx = idx

            equity_curve.append(capital)

        # Final liquidation
        if position is not None:
            last_price = float(df.iloc[-1]['close'])
            if position == 'long':
                profit_pct = (last_price - entry_price) / entry_price
            else:
                profit_pct = (entry_price - last_price) / entry_price
            pnl = profit_pct * capital * self.position_size
            capital += pnl
            trades.append({
                'entry_time': df.iloc[entry_idx]['datetime'],
                'exit_time': df.iloc[-1]['datetime'],
                'direction': position,
                'entry_price': entry_price,
                'exit_price': last_price,
                'pnl': pnl,
                'pnl_pct': (pnl / (self.initial_capital * self.position_size)) * 100.0 if self.position_size > 0 else 0.0,
                'exit_reason': 'EOD',
                'bars_held': len(df) - 1 - entry_idx
            })
            equity_curve.append(capital)

        return self._metrics(equity_curve, trades, symbol)

    def _metrics(self, equity_curve: List[float], trades: List[Dict], symbol: str) -> Dict:
        eq = np.array(equity_curve, dtype=float)
        total_return = (eq[-1] / self.initial_capital - 1.0) * 100.0
        run_max = np.maximum.accumulate(eq)
        dd = (eq - run_max) / run_max * 100.0
        max_dd = float(dd.min()) if len(dd) else 0.0

        num_trades = len(trades)
        if num_trades:
            tdf = pd.DataFrame(trades)
            wins = tdf[tdf['pnl'] > 0]
            losses = tdf[tdf['pnl'] <= 0]
            win_rate = 100.0 * len(wins) / num_trades if num_trades else 0.0
            avg_win = float(wins['pnl'].mean()) if len(wins) else 0.0
            avg_loss = float(losses['pnl'].mean()) if len(losses) else 0.0
            if len(losses) and losses['pnl'].sum() != 0:
                profit_factor = abs(wins['pnl'].sum() / losses['pnl'].sum())
            else:
                profit_factor = float('inf') if len(wins) else 0.0
            avg_bars = float(tdf['bars_held'].mean())
        else:
            win_rate = avg_win = avg_loss = profit_factor = avg_bars = 0.0

        rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([])
        sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if (rets.size and rets.std() != 0) else 0.0
        rr_dd = (abs(total_return / max_dd) if max_dd != 0 else float('inf'))

        return {
            'symbol': symbol,
            'total_return_pct': round(total_return, 4),
            'max_drawdown_pct': round(max_dd, 4),
            'return_dd_ratio': round(rr_dd, 4),
            'sharpe_ratio': round(sharpe, 4),
            'num_trades': num_trades,
            'win_rate_pct': round(win_rate, 2),
            'profit_factor': round(profit_factor, 4),
            'avg_win': round(avg_win, 2),
            'avg_loss': round(avg_loss, 2),
            'avg_bars_held': round(avg_bars, 2),
            'final_capital': round(float(eq[-1]), 2),
            'equity_curve': equity_curve,
            'trades': trades
        }


def load_single_csv(path: str) -> Tuple[str, pd.DataFrame]:
    """Load CSV with columns: datetime, open, high, low, close, volume (UTC)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(p)
    required = ['datetime', 'open', 'high', 'low', 'close', 'volume']
    if not all(c in df.columns for c in required):
        raise ValueError(f"CSV missing required columns {required}")
    df['datetime'] = pd.to_datetime(df['datetime'], utc=True, errors='coerce')
    if df['datetime'].isna().any():
        raise ValueError("Some 'datetime' values could not be parsed. Check the CSV format.")
    df = df.sort_values('datetime').reset_index(drop=True)
    return p.stem, df


def print_report(title: str, m: Dict):
    print(title)
    print("-" * 80)
    print(f"Total Return:       {m['total_return_pct']:>10}%")
    print(f"Max Drawdown:       {m['max_drawdown_pct']:>10}%")
    print(f"Return/DD Ratio:    {m['return_dd_ratio']:>10}")
    print(f"Sharpe Ratio:       {m['sharpe_ratio']:>10}")
    print(f"Number of Trades:   {m['num_trades']:>10}")
    print(f"Win Rate:           {m['win_rate_pct']:>10}%")
    print(f"Profit Factor:      {m['profit_factor']:>10}")
    print(f"Avg Win:            ${m['avg_win']:>9}")
    print(f"Avg Loss:           ${m['avg_loss']:>9}")
    print(f"Avg Bars Held:      {m['avg_bars_held']:>10}")
    print(f"Final Capital:      ${m['final_capital']:>9}")
    print()


def main():
    symbol, df = load_single_csv(CSV_PATH)
    print("=" * 80)
    print(f"Loaded {symbol} with {len(df)} rows from:\n{CSV_PATH}")
    print("=" * 80)

    print("BEST PARAMS (applied):")
    print(f"  lookback={BEST_LOOKBACK}  quiet_thresh={BEST_QUIET_THRESH}  tp={BEST_TP}  sl={BEST_SL}")
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in PROFITABLE_WINDOWS_UTC])})\n")

    # Backtest with entries restricted to profitable hours
    strat = ConsolidationBounceStrategy(
        lookback_period=BEST_LOOKBACK,
        quiet_threshold=BEST_QUIET_THRESH,
        tp_long=BEST_TP, sl_long=BEST_SL,
        tp_short=BEST_TP, sl_short=BEST_SL,
        initial_capital=INITIAL_CAPITAL,
        position_size=POSITION_SIZE,
        allowed_entry_hours=ALLOWED_UTC_HOURS
    )
    metrics = strat.backtest(df, symbol=symbol)
    print_report("RESULTS — Entries ONLY in profitable 2h UTC windows", metrics)


if __name__ == "__main__":
    main()
