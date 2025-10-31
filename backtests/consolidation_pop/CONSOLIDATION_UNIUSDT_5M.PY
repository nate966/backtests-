#!/usr/bin/env python3
"""
Mean-Reversion Bounce-in-Consolidation Backtesting (Single-CSV, Fixed Params)
- Params locked to: lookback=14, quiet_thresh=0.007, tp=0.002, sl=0.003
- RISK_MULTIPLIER knob to scale per-trade risk.
- Only opens new trades during profitable UTC hours (default: 03:00–18:00 UTC).

lookback=14  quiet_thresh=0.007  tp=0.002  sl=0.003
return=70.02%  max_dd=-5.32%  R/DD=13.16  sharpe=0.22
trades=15513  win_rate=58.45%  pf=1.08  final_capital=$17001.85
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# =========================
# ===== USER SETTINGS =====
# =========================
CSV_PATH = r"binance_UNIUSDT_5m_52w.csv"  # <== set your CSV file path here (timestamps are UTC)

INITIAL_CAPITAL = 10_000.0
POSITION_SIZE   = 1.0        # base fraction of capital per trade
RISK_MULTIPLIER = 0.20       # <== 🔧 risk knob: 1.00 = base, 0.50 = half, 2.00 = double
EFFECTIVE_POS_SIZE = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)  # safety clamp

# ======= FIXED (from your best optimization result) =======
BEST_LOOKBACK       = 14
BEST_QUIET_THRESH   = 0.007    # 0.7% TR-of-price threshold
BEST_TP             = 0.002    # 0.20%
BEST_SL             = 0.003    # 0.30%
# ==========================================================

# ======= SESSION FILTER (UTC) =======
# Based on your window results: profitable windows were 03–06, 06–09, 09–12, 12–15, 15–18.
# We'll open new trades only in these hours. Existing positions are managed at all times.
ALLOWED_WINDOWS_UTC = [(3, 6), (6, 9), (9, 12), (12, 15), (15, 18)]
# Build a set of allowed hours: {3,4,5,6,7,...,17}
ALLOWED_UTC_HOURS = {h for (start, end) in ALLOWED_WINDOWS_UTC for h in range(start, end)}
# ====================================


class ConsolidationBounceStrategy:
    """
    Mean-reversion strategy: trade bounces within consolidation during low-volatility periods.
    Only opens new trades when current UTC hour is in ALLOWED_UTC_HOURS.
    """

    def __init__(
        self,
        lookback_period: int = BEST_LOOKBACK,
        quiet_threshold: float = BEST_QUIET_THRESH,
        tp_long: float = BEST_TP,          # +0.20% TP
        sl_long: float = BEST_SL,          # -0.30% SL
        tp_short: float = BEST_TP,         # -0.20% TP (reversed)
        sl_short: float = BEST_SL,         # +0.30% SL (reversed)
        initial_capital: float = INITIAL_CAPITAL,
        position_size: float = EFFECTIVE_POS_SIZE
    ):
        self.lookback_period = lookback_period
        self.quiet_threshold = quiet_threshold
        self.tp_long = tp_long
        self.sl_long = sl_long
        self.tp_short = tp_short
        self.sl_short = sl_short
        self.initial_capital = initial_capital
        self.position_size = position_size

    @staticmethod
    def calculate_true_range(df: pd.DataFrame) -> pd.Series:
        """Wilder True Range per bar."""
        high = df['high']
        low = df['low']
        close_prev = df['close'].shift(1)
        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    def is_quiet_market(self, true_range: float, price: float) -> bool:
        """Quiet if TR < quiet_threshold * price."""
        return price > 0 and (true_range / price) < self.quiet_threshold

    def get_consolidation_band(self, df: pd.DataFrame, idx: int) -> Tuple[float, float]:
        """Lowest low / highest high over lookback window."""
        start_idx = max(0, idx - self.lookback_period + 1)
        seg = df.iloc[start_idx:idx + 1]
        return float(seg['low'].min()), float(seg['high'].max())

    @staticmethod
    def get_band_position(price: float, low: float, high: float) -> str:
        """Return 'lower' / 'upper' / 'middle' based on thirds of band."""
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
        """Single-pass backtest on dataframe with UTC session filter for new entries."""
        df = df.copy().sort_values('datetime').reset_index(drop=True)
        df['true_range'] = self.calculate_true_range(df)

        position = None      # 'long' / 'short' / None
        entry_price = 0.0
        entry_idx = 0
        capital = self.initial_capital
        equity_curve = [capital]
        trades: List[Dict] = []

        for idx in range(self.lookback_period, len(df)):
            row = df.iloc[idx]
            ts   = row['datetime']          # tz-aware UTC timestamp expected
            hour = int(ts.hour)             # UTC hour
            price = float(row['close'])     # using close as decision/“bid”
            tr    = float(row['true_range'])

            # Manage open position (always), regardless of hour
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

                if exit_reason is not None:
                    capital += pnl
                    trades.append({
                        'entry_time': df.iloc[entry_idx]['datetime'],
                        'exit_time': ts,
                        'direction': position,
                        'entry_price': entry_price,
                        'exit_price': price,
                        'pnl': pnl,
                        'pnl_pct': (pnl / (self.initial_capital * self.position_size)) * 100.0 if self.position_size > 0 else 0.0,
                        'exit_reason': exit_reason,
                        'bars_held': idx - entry_idx
                    })
                    position, entry_price, entry_idx = None, 0.0, 0

            # Flat: evaluate new entry ONLY if hour is allowed
            if position is None:
                # First, require quiet market
                if not self.is_quiet_market(tr, price):
                    equity_curve.append(capital)
                    continue

                # Next, require allowed UTC hour for entry
                if hour not in ALLOWED_UTC_HOURS:
                    equity_curve.append(capital)
                    continue

                # Compute band & decide side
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

        # Liquidate at end if still open (regardless of hour)
        if position is not None:
            last_ts = df.iloc[-1]['datetime']
            last_price = float(df.iloc[-1]['close'])
            if position == 'long':
                profit_pct = (last_price - entry_price) / entry_price
            else:
                profit_pct = (entry_price - last_price) / entry_price
            pnl = profit_pct * capital * self.position_size
            capital += pnl
            trades.append({
                'entry_time': df.iloc[entry_idx]['datetime'],
                'exit_time': last_ts,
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
            win_rate = 100.0 * len(wins) / num_trades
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
    """Load a single CSV with columns: datetime, open, high, low, close, volume (UTC timestamps)."""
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
    # Leave in UTC; we filter by UTC hour for entries.
    df = df.sort_values('datetime').reset_index(drop=True)
    return p.stem, df


def main():
    symbol, df = load_single_csv(CSV_PATH)
    print("=" * 80)
    print(f"Loaded {symbol} with {len(df)} rows from:\n{CSV_PATH}")
    print("=" * 80)
    print(f"Risk knob: POSITION_SIZE={POSITION_SIZE}, RISK_MULTIPLIER={RISK_MULTIPLIER}, "
          f"EFFECTIVE_POS_SIZE={EFFECTIVE_POS_SIZE}")
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in ALLOWED_WINDOWS_UTC])})")

    strat = ConsolidationBounceStrategy(
        lookback_period=BEST_LOOKBACK,
        quiet_threshold=BEST_QUIET_THRESH,
        tp_long=BEST_TP, sl_long=BEST_SL,
        tp_short=BEST_TP, sl_short=BEST_SL,
        initial_capital=INITIAL_CAPITAL,
        position_size=EFFECTIVE_POS_SIZE
    )
    metrics = strat.backtest(df, symbol=symbol)

    print("\nRESULTS (fixed best params, entries only in profitable UTC hours)")
    print("-" * 80)
    print(f"lookback={BEST_LOOKBACK}  quiet_thresh={BEST_QUIET_THRESH}  tp={BEST_TP}  sl={BEST_SL}")
    print(f"return={metrics['total_return_pct']:.2f}%  max_dd={metrics['max_drawdown_pct']:.2f}%  "
          f"R/DD={metrics['return_dd_ratio']:.2f}  sharpe={metrics['sharpe_ratio']:.2f}")
    print(f"trades={metrics['num_trades']}  win_rate={metrics['win_rate_pct']:.2f}%  "
          f"pf={metrics['profit_factor']:.2f}  final_capital=${metrics['final_capital']:.2f}")


if __name__ == "__main__":
    main()
