#!/usr/bin/env python3
"""
Consolidation Bounce Backtest (Single CSV, Fixed Best Params + Profitable-Hours Entry Filter + Risk Knob)

- Best params (from your optimization):
  lookback=14, quiet_threshold=0.007, tp=0.002, sl=0.003
- Entries are ONLY allowed in profitable UTC windows (based on your report):
  09:00–12:00, 12:00–15:00, 15:00–18:00, 18:00–21:00, 21:00–24:00
  => allowed UTC hours = {9..23}
- Positions are managed (TP/SL/EOD) at all hours.
- No slippage, no commissions (matches your backtest core).
- Risk knob: RISK_MULTIPLIER scales per-trade risk: effective_position_size = POSITION_SIZE * RISK_MULTIPLIER

================================================================================
Loaded binance_UNIUSDT_1m_52w with 524253 rows from:
/Users/nathan/Documents/Quant/backtesting_env/lab/3_consolidation_pop_algo/binance_UNIUSDT_1m_52w.csv
================================================================================
Allowed UTC entry hours: [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] (windows: 09-12, 12-15, 15-18, 18-21, 21-24)
Risk settings: POSITION_SIZE=1.0, RISK_MULTIPLIER=0.12, EFFECTIVE_POS_SZ=0.12

RESULTS (entries only in profitable UTC hours, risk-scaled)
--------------------------------------------------------------------------------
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

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# =========================
# ===== USER SETTINGS =====
# =========================
CSV_PATH         = r"/Users/nathan/Documents/Quant/backtesting_env/lab/3_consolidation_pop_algo/binance_UNIUSDT_1m_52w.csv"  # <== your CSV (UTC)
INITIAL_CAPITAL  = 10_000.0
POSITION_SIZE    = 1.0      # base fraction of capital per trade (backtest style sizing)
RISK_MULTIPLIER  = 0.12     # 🔧 risk knob: 0.25=quarter risk, 1.0=base, 2.0=double
EFFECTIVE_POS_SZ = max(0.0, POSITION_SIZE * RISK_MULTIPLIER)  # safety clamp

# ======= FIXED BEST PARAMS =======
BEST_LOOKBACK      = 14
BEST_QUIET_THRESH  = 0.007    # TR/price < 0.7%
BEST_TP            = 0.002    # +0.20% take profit
BEST_SL            = 0.003    # -0.30% stop loss
# =================================

# ======= PROFITABLE ENTRY WINDOWS (UTC) =======
# From your 3h breakdown: positive total returns in:
#   09–12, 12–15, 15–18, 18–21, 21–24
PROFITABLE_WINDOWS_UTC = [(9,12),(12,15),(15,18),(18,21),(21,24)]
ALLOWED_UTC_HOURS = {h for a,b in PROFITABLE_WINDOWS_UTC for h in range(a, b)}
# ==============================================


class ConsolidationBounceStrategy:
    """
    Mean-reversion strategy: trade bounces within consolidation during low-volatility periods.
    Entry rules:
      - Market must be 'quiet' (True Range / price < quiet_threshold)
      - New entries allowed only when current UTC hour in allowed_entry_hours
    Exit rules:
      - TP/SL checked on close of each bar
      - End-of-data liquidation
    PnL sizing:
      - Uses 'capital * position_size * profit_pct' (matches your backtest logic).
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
        position_size: float = EFFECTIVE_POS_SZ,
        allowed_entry_hours: Optional[set] = ALLOWED_UTC_HOURS
    ):
        self.lookback_period = lookback_period
        self.quiet_threshold = quiet_threshold
        self.tp_long = tp_long
        self.sl_long = sl_long
        self.tp_short = tp_short
        self.sl_short = sl_short
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.allowed_entry_hours = allowed_entry_hours  # set of UTC hours

    @staticmethod
    def calculate_true_range(df: pd.DataFrame) -> pd.Series:
        """Wilder True Range per bar."""
        close_prev = df['close'].shift(1)
        tr1 = df['high'] - df['low']
        tr2 = (df['high'] - close_prev).abs()
        tr3 = (df['low'] - close_prev).abs()
        return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    def is_quiet_market(self, tr: float, price: float) -> bool:
        """Quiet if TR < quiet_threshold * price."""
        return (price > 0) and ((tr / price) < self.quiet_threshold)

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
        """
        Single-pass backtest with UTC entry-hour filter.
        - Entries allowed only when hour ∈ allowed_entry_hours AND quiet market.
        - TP/SL/EOD always active.
        """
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
            price = float(row['close'])
            tr    = float(row['true_range'])
            hour  = int(row['datetime'].hour)  # UTC

            # Manage open position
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
                else:  # 'short'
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

            # Flat: evaluate new entry (only in profitable hours)
            if position is None:
                # Must be quiet
                if not self.is_quiet_market(tr, price):
                    equity_curve.append(capital)
                    continue

                # Only allow entries inside profitable UTC hours
                if self.allowed_entry_hours is not None and hour not in self.allowed_entry_hours:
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

        # Liquidate at end if still open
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
    """
    Load a single CSV with columns: datetime, open, high, low, close, volume.
    Assumes timestamps are UTC. We parse with utc=True and keep in UTC.
    """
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
    print(f"Allowed UTC entry hours: {sorted(ALLOWED_UTC_HOURS)} "
          f"(windows: {', '.join([f'{a:02d}-{b:02d}' for a,b in PROFITABLE_WINDOWS_UTC])})")
    print(f"Risk settings: POSITION_SIZE={POSITION_SIZE}, RISK_MULTIPLIER={RISK_MULTIPLIER}, "
          f"EFFECTIVE_POS_SZ={EFFECTIVE_POS_SZ}")

    # Backtest with entries restricted to profitable hours and scaled risk
    strat = ConsolidationBounceStrategy(
        lookback_period=BEST_LOOKBACK,
        quiet_threshold=BEST_QUIET_THRESH,
        tp_long=BEST_TP, sl_long=BEST_SL,
        tp_short=BEST_TP, sl_short=BEST_SL,
        initial_capital=INITIAL_CAPITAL,
        position_size=EFFECTIVE_POS_SZ,
        allowed_entry_hours=ALLOWED_UTC_HOURS
    )
    metrics = strat.backtest(df, symbol=symbol)

    print_report("\nRESULTS (entries only in profitable UTC hours, risk-scaled)", metrics)


if __name__ == "__main__":
    main()
