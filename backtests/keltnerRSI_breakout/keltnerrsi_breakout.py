#!/usr/bin/env python3
"""
Keltner Channel + RSI Breakout Strategy
Multi-Asset, Multi-Timeframe Backtester — runs over all CSVs in DATA_DIR

Strategy Logic:
- Buy:  Close > Upper Keltner AND RSI > entry threshold (momentum) AND Close up vs prev bar
- Exit: Close < Lower Keltner OR RSI < exit threshold (oversold) OR stop/target if enabled

Indicators:
- Keltner Channels built from EMA(close) and ATR(width), via TA-Lib
- RSI via TA-Lib
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import talib
from backtesting import Backtest, Strategy
from pathlib import Path
from datetime import datetime

# =====================================================================
# CONFIGURATION
# =====================================================================

# Data directory containing your CSV files
DATA_DIR = '/Users/nathan/Documents/Quant/backtesting_env/backests+/keltner_rsi_breakout_bot/optimize'

# Backtest settings
CASH = 10_000
COMMISSION = 0.002  # 0.2%

# Results directory
RESULTS_DIR = '/Users/nathan/Documents/Quant/backtesting_env/lab/keltner_rsi_breakout/results'

# >>> Hard constraint on optimization picks
MIN_TRADES = 50  # force chosen variation to have at least this many trades

# =====================================================================
# STRATEGY PARAMETERS
# =====================================================================

# Turn on to run optimization (applies per-file)
RUN_OPTIMIZATION = True

# Default parameters (used if RUN_OPTIMIZATION = False or fallback)
DEFAULT_PARAMS = {
    'keltner_period': 20,      # EMA period for Keltner middle line
    'keltner_atr_period': 10,  # ATR period for Keltner bands
    'keltner_multiplier': 2.0, # ATR multiplier for band width
    'rsi_period': 14,          # RSI period
    'rsi_entry_threshold': 50, # RSI must be above this for entry
    'rsi_exit_threshold': 30,  # Exit if RSI drops below this
    'use_stop_loss': True,     # ATR-based stop loss
    'stop_loss_atr_mult': 2.0, # Stop = entry - (ATR × multiplier)
    'use_take_profit': True,   # Take profit target
    'take_profit_pct': 10.0,   # TP at X% gain
}

# Optimization ranges (used if RUN_OPTIMIZATION = True)
OPTIMIZATION_RANGES = {
    'keltner_period': [10, 20, 30, 40],
    'keltner_atr_period': [5, 10, 14, 20, 25],
    'keltner_multiplier': [1.5, 2.0, 2.5, 3.0, 4.0],
    'rsi_period': [7, 14, 21],
    'rsi_entry_threshold': [35, 45, 50, 55, 60, 70],
}
OPTIMIZE_MAXIMIZE = 'Sharpe Ratio'  # 'Sharpe Ratio' | 'Return [%]' | 'Win Rate [%]'

# =====================================================================
# INDICATOR FUNCTIONS USING TALIB
# =====================================================================

def keltner_channels(high, low, close, period=20, atr_period=10, multiplier=2.0):
    """Return upper, middle, lower Keltner bands."""
    mid = talib.EMA(close, timeperiod=int(period))
    atr = talib.ATR(high, low, close, timeperiod=int(atr_period))
    up  = mid + (float(multiplier) * atr)
    lo  = mid - (float(multiplier) * atr)
    return up, mid, lo

def RSI(close, period=14):
    return talib.RSI(close, timeperiod=int(period))

def ATR(high, low, close, period=14):
    return talib.ATR(high, low, close, timeperiod=int(period))

# =====================================================================
# STRATEGY CLASS FACTORY
# =====================================================================

def create_strategy_class(params):
    class KeltnerRSIBreakoutStrategy(Strategy):
        keltner_period       = params['keltner_period']
        keltner_atr_period   = params['keltner_atr_period']
        keltner_multiplier   = params['keltner_multiplier']
        rsi_period           = params['rsi_period']
        rsi_entry_threshold  = params['rsi_entry_threshold']
        rsi_exit_threshold   = params.get('rsi_exit_threshold', DEFAULT_PARAMS['rsi_exit_threshold'])
        use_stop_loss        = params.get('use_stop_loss', DEFAULT_PARAMS['use_stop_loss'])
        stop_loss_atr_mult   = params.get('stop_loss_atr_mult', DEFAULT_PARAMS['stop_loss_atr_mult'])
        use_take_profit      = params.get('use_take_profit', DEFAULT_PARAMS['use_take_profit'])
        take_profit_pct      = params.get('take_profit_pct', DEFAULT_PARAMS['take_profit_pct'])

        def init(self):
            kc = self.I(
                keltner_channels,
                self.data.High, self.data.Low, self.data.Close,
                self.keltner_period, self.keltner_atr_period, self.keltner_multiplier
            )
            self.kc_upper, self.kc_middle, self.kc_lower = kc
            self.rsi = self.I(RSI, self.data.Close, self.rsi_period)
            if self.use_stop_loss:
                self.atr = self.I(ATR, self.data.High, self.data.Low, self.data.Close, 14)
            self.entry_price = None
            self.stop_loss_price = None
            self.take_profit_price = None

        def next(self):
            # need valid indicators
            if (np.isnan(self.kc_upper[-1]) or np.isnan(self.kc_lower[-1]) or np.isnan(self.rsi[-1])):
                return

            price = float(self.data.Close[-1])

            # ===== Exits first =====
            if self.position:
                if self.use_stop_loss and self.stop_loss_price is not None and price <= self.stop_loss_price:
                    self.position.close()
                    return

                if self.use_take_profit and self.take_profit_price is not None and price >= self.take_profit_price:
                    self.position.close()
                    return

                if price < float(self.kc_lower[-1]):
                    self.position.close()
                    return

                if self.rsi[-1] < self.rsi_exit_threshold:
                    self.position.close()
                    return

            # ===== Entry (long only) =====
            if not self.position:
                keltner_breakout = price > float(self.kc_upper[-1])
                rsi_ok = self.rsi[-1] > self.rsi_entry_threshold
                mom_up = self.data.Close[-1] > self.data.Close[-2]

                if keltner_breakout and rsi_ok and mom_up:
                    if self.use_stop_loss:
                        self.stop_loss_price = price - (self.stop_loss_atr_mult * float(self.atr[-1]))
                    else:
                        self.stop_loss_price = None

                    if self.use_take_profit:
                        self.take_profit_price = price * (1.0 + self.take_profit_pct / 100.0)
                    else:
                        self.take_profit_price = None

                    self.entry_price = price
                    self.buy()  # unit size (can add risk-based sizing later if desired)

    return KeltnerRSIBreakoutStrategy

# =====================================================================
# DATA LOADING / DISCOVERY
# =====================================================================

def parse_symbol_timeframe_from_name(stem: str):
    """
    Accepts common patterns:
      - exchange_SYMBOL_TIMEFRAME_foo.csv (preferred)
      - SYMBOL_TIMEFRAME.csv
    Returns (symbol, timeframe) or (None, None) if unknown.
    """
    parts = stem.split('_')
    if len(parts) >= 3:
        # exchange_SYMBOL_TIMEFRAME_...
        symbol = parts[1].upper()
        timeframe = parts[2].lower()
        return symbol, timeframe
    elif len(parts) == 2:
        # SYMBOL_TIMEFRAME
        symbol = parts[0].upper()
        timeframe = parts[1].lower()
        return symbol, timeframe
    return None, None

def find_all_data_files(data_dir):
    """
    Collect ALL CSVs in data_dir that have a recognizable SYMBOL_TIMEFRAME pattern.
    Returns list of dicts: {'asset','timeframe','path'}
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    all_csvs = list(data_path.glob("*.csv"))
    if not all_csvs:
        print(f"Warning: No CSV files found in {data_dir}")
        return []

    wanted = []
    skipped = 0
    for path in all_csvs:
        sym, tf = parse_symbol_timeframe_from_name(path.stem)
        if not sym or not tf:
            skipped += 1
            continue
        wanted.append({'asset': sym, 'timeframe': tf, 'path': path})

    if skipped:
        print(f"Note: Skipped {skipped} file(s) with unrecognized name pattern.")
    return wanted

def load_data(file_path):
    """Load and prepare OHLCV with datetime index."""
    try:
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    except:
        df = pd.read_csv(file_path)
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
            df.set_index('datetime', inplace=True)
        else:
            df.index = pd.to_datetime(df.index, utc=True)

    df = df.sort_index()

    cols = {c.lower(): c for c in df.columns}
    required = ['open', 'high', 'low', 'close', 'volume']
    missing = [c for c in required if c not in cols]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {file_path}")

    df.rename(columns={
        cols['open']: 'Open',
        cols['high']: 'High',
        cols['low']: 'Low',
        cols['close']: 'Close',
        cols['volume']: 'Volume',
    }, inplace=True)

    return df

# =====================================================================
# OPTIMIZATION FUNCTION (enforces MIN_TRADES)
# =====================================================================

def optimize_strategy(data, opt_ranges, cash, commission, maximize='Sharpe Ratio'):
    """
    Grid search optimization with a hard constraint: choose a parameter set
    whose stats have '# Trades' >= MIN_TRADES. If none meet it, fall back to
    the set with the highest '# Trades'. If still unavailable, fall back to
    Backtesting.py's default best.
    """
    print("  Running optimization...")

    StrategyClass = create_strategy_class(DEFAULT_PARAMS)
    bt = Backtest(data, StrategyClass, cash=cash, commission=commission)

    # Map metric name to Backtesting.py 'maximize' arg
    maximize_key = {
        'Sharpe Ratio': 'Sharpe Ratio',
        'Return [%]': 'Return [%]',
        'Win Rate [%]': 'Win Rate [%]',
    }.get(maximize, 'Sharpe Ratio')

    # Get both best stats and the full heatmap
    opt_stats, heatmap = bt.optimize(
        keltner_period=opt_ranges['keltner_period'],
        keltner_atr_period=opt_ranges['keltner_atr_period'],
        keltner_multiplier=opt_ranges['keltner_multiplier'],
        rsi_period=opt_ranges['rsi_period'],
        rsi_entry_threshold=opt_ranges['rsi_entry_threshold'],
        maximize=maximize_key,
        constraint=lambda p: (p.keltner_period > 5) and (p.rsi_period > 5),
        return_heatmap=True
    )

    # Prepare DataFrame with parameters + metrics
    df = heatmap.reset_index()

    # Ensure '# Trades' column exists before filtering
    if '# Trades' in df.columns:
        df_valid = df[df['# Trades'] >= MIN_TRADES]
    else:
        print("  ⚠ Heatmap missing '# Trades' column; cannot enforce min-trades strictly.")
        df_valid = pd.DataFrame(columns=df.columns)

    # Choose the best among those meeting the threshold
    chosen_row = None
    if not df_valid.empty:
        chosen_row = df_valid.sort_values(by=maximize_key, ascending=False, kind='mergesort').iloc[0]
        print(f"  ✓ Chosen (meets ≥{MIN_TRADES} trades) -> "
              f"KC={int(chosen_row['keltner_period'])}, ATR={int(chosen_row['keltner_atr_period'])}, "
              f"Mult={float(chosen_row['keltner_multiplier'])}, RSI={int(chosen_row['rsi_period'])}, "
              f"RSI_entry={int(chosen_row['rsi_entry_threshold'])}, Trades={int(chosen_row['# Trades'])}")
    else:
        # Fallback to the most-traded config
        if '# Trades' in df.columns and not df.empty:
            fallback_row = df.sort_values(by=['# Trades', maximize_key], ascending=[False, False], kind='mergesort').iloc[0]
            chosen_row = fallback_row
            print(f"  ⚠ No configs reached ≥{MIN_TRADES} trades. Falling back to highest-trade config -> "
                  f"KC={int(chosen_row['keltner_period'])}, ATR={int(chosen_row['keltner_atr_period'])}, "
                  f"Mult={float(chosen_row['keltner_multiplier'])}, RSI={int(chosen_row['rsi_period'])}, "
                  f"RSI_entry={int(chosen_row['rsi_entry_threshold'])}, Trades={int(chosen_row['# Trades'])}")
        else:
            # Final fallback: use Backtesting.py best (could be < MIN_TRADES)
            print("  ⚠ Heatmap empty or missing; using Backtesting.py's best optimization result.")
            best_params = {
                'keltner_period': opt_stats._strategy.keltner_period,
                'keltner_atr_period': opt_stats._strategy.keltner_atr_period,
                'keltner_multiplier': opt_stats._strategy.keltner_multiplier,
                'rsi_period': opt_stats._strategy.rsi_period,
                'rsi_entry_threshold': opt_stats._strategy.rsi_entry_threshold,
                'rsi_exit_threshold': DEFAULT_PARAMS['rsi_exit_threshold'],
                'use_stop_loss': DEFAULT_PARAMS['use_stop_loss'],
                'stop_loss_atr_mult': DEFAULT_PARAMS['stop_loss_atr_mult'],
                'use_take_profit': DEFAULT_PARAMS['use_take_profit'],
                'take_profit_pct': DEFAULT_PARAMS['take_profit_pct'],
            }
            print(f"  ✓ Optimized -> KC={best_params['keltner_period']}, "
                  f"ATR={best_params['keltner_atr_period']}, "
                  f"Mult={best_params['keltner_multiplier']:.1f}, "
                  f"RSI={best_params['rsi_period']}, "
                  f"RSI_entry={best_params['rsi_entry_threshold']}")
            return best_params

    # Build best_params from chosen_row
    if chosen_row is not None:
        best_params = {
            'keltner_period': int(chosen_row['keltner_period']),
            'keltner_atr_period': int(chosen_row['keltner_atr_period']),
            'keltner_multiplier': float(chosen_row['keltner_multiplier']),
            'rsi_period': int(chosen_row['rsi_period']),
            'rsi_entry_threshold': int(chosen_row['rsi_entry_threshold']),
            'rsi_exit_threshold': DEFAULT_PARAMS['rsi_exit_threshold'],
            'use_stop_loss': DEFAULT_PARAMS['use_stop_loss'],
            'stop_loss_atr_mult': DEFAULT_PARAMS['stop_loss_atr_mult'],
            'use_take_profit': DEFAULT_PARAMS['use_take_profit'],
            'take_profit_pct': DEFAULT_PARAMS['take_profit_pct'],
        }
        return best_params

    # Should not reach here, but keep a safe fallback
    best_params = {
        'keltner_period': opt_stats._strategy.keltner_period,
        'keltner_atr_period': opt_stats._strategy.keltner_atr_period,
        'keltner_multiplier': opt_stats._strategy.keltner_multiplier,
        'rsi_period': opt_stats._strategy.rsi_period,
        'rsi_entry_threshold': opt_stats._strategy.rsi_entry_threshold,
        'rsi_exit_threshold': DEFAULT_PARAMS['rsi_exit_threshold'],
        'use_stop_loss': DEFAULT_PARAMS['use_stop_loss'],
        'stop_loss_atr_mult': DEFAULT_PARAMS['stop_loss_atr_mult'],
        'use_take_profit': DEFAULT_PARAMS['use_take_profit'],
        'take_profit_pct': DEFAULT_PARAMS['take_profit_pct'],
    }
    return best_params

# =====================================================================
# MAIN EXECUTION
# =====================================================================

def run_keltner_rsi_backtest(
    data_dir=DATA_DIR,
    cash=CASH,
    commission=COMMISSION,
    run_optimization=RUN_OPTIMIZATION,
    save_results=True
):
    """Run backtests for ALL recognizable CSVs in data_dir."""

    data_files = find_all_data_files(data_dir)

    print(f"\n{'='*80}")
    print("KELTNER CHANNEL + RSI BREAKOUT STRATEGY — ALL FILES")
    print(f"{'='*80}")
    print(f"\nFound {len(data_files)} recognizable data files in: {data_dir}")
    print(f"Cash: ${cash:,} | Commission: {commission*100:.2f}%")
    print(f"Optimization: {'ENABLED' if run_optimization else 'DISABLED'} (min trades per pick = {MIN_TRADES})")
    print(f"{'='*80}\n")

    if not data_files:
        print("No matching data files found.")
        return None

    all_results = []
    optimization_params = {}

    for i, file_info in enumerate(data_files, 1):
        asset = file_info['asset']
        timeframe = file_info['timeframe']
        file_path = file_info['path']

        print(f"[{i}/{len(data_files)}] {asset} — {timeframe.upper()}")

        try:
            data = load_data(file_path)

            if run_optimization:
                best_params = optimize_strategy(
                    data, OPTIMIZATION_RANGES, cash, commission, maximize=OPTIMIZE_MAXIMIZE
                )
                optimization_params[f"{asset}_{timeframe}"] = best_params
            else:
                best_params = DEFAULT_PARAMS

            StrategyClass = create_strategy_class(best_params)
            bt = Backtest(data, StrategyClass, cash=cash, commission=commission)
            stats = bt.run()

            result = {
                'Asset': asset,
                'Timeframe': timeframe.upper(),
                'Return [%]': stats['Return [%]'],
                'Sharpe Ratio': stats['Sharpe Ratio'],
                'Max Drawdown [%]': stats['Max. Drawdown [%]'],
                'Win Rate [%]': stats['Win Rate [%]'],
                '# Trades': stats['# Trades'],
                'Avg Trade [%]': stats['Avg. Trade [%]'],
                'Exposure Time [%]': stats['Exposure Time [%]'],
                'Final Equity [$]': stats['Equity Final [$]'],
                'Start': stats['Start'],
                'End': stats['End'],
                'KC_Period': best_params['keltner_period'],
                'KC_ATR_Period': best_params['keltner_atr_period'],
                'KC_Multiplier': best_params['keltner_multiplier'],
                'RSI_Period': best_params['rsi_period'],
                'RSI_Entry_Thresh': best_params['rsi_entry_threshold'],
            }

            all_results.append(result)
            print(f"  ✓ Return: {result['Return [%]']:8.2f}% | "
                  f"Max DD: {result['Max Drawdown [%]']:6.2f}% | "
                  f"Trades: {result['# Trades']:4d} | "
                  f"Sharpe: {result['Sharpe Ratio']:5.2f} | "
                  f"Win Rate: {result['Win Rate [%]']:5.1f}%")

        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    results_df = pd.DataFrame(all_results)
    if results_df.empty:
        print("\nNo successful backtests completed.")
        return None

    results_df = results_df.sort_values('Sharpe Ratio', ascending=False)

    print(f"\n{'='*80}")
    print("BACKTEST RESULTS SUMMARY (ALL FILES)")
    print(f"{'='*80}\n")
    display_cols = ['Asset', 'Timeframe', 'Return [%]', 'Sharpe Ratio',
                    'Max Drawdown [%]', 'Win Rate [%]', '# Trades']
    print(results_df[display_cols].to_string(index=False))

    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print(f"{'='*80}")
    print(f"  Total Backtests:      {len(results_df)}")
    print(f"  Average Return:       {results_df['Return [%]'].mean():.2f}%")
    print(f"  Median Return:        {results_df['Return [%]'].median():.2f}%")
    print(f"  Best Return:          {results_df['Return [%]'].max():.2f}% "
          f"({results_df.loc[results_df['Return [%]'].idxmax(), 'Asset']} "
          f"{results_df.loc[results_df['Return [%]'].idxmax(), 'Timeframe']})")
    print(f"  Average Sharpe:       {results_df['Sharpe Ratio'].mean():.2f}")
    print(f"  Best Sharpe:          {results_df['Sharpe Ratio'].max():.2f} "
          f"({results_df.loc[results_df['Sharpe Ratio'].idxmax(), 'Asset']} "
          f"{results_df.loc[results_df['Sharpe Ratio'].idxmax(), 'Timeframe']})")
    print(f"  Average Max DD:       {results_df['Max Drawdown [%]'].mean():.2f}%")
    print(f"  Average Win Rate:     {results_df['Win Rate [%]'].mean():.1f}%")
    print(f"  Profitable Tests:     {(results_df['Return [%]'] > 0).sum()}/{len(results_df)} "
          f"({(results_df['Return [%]'] > 0).sum()/len(results_df)*100:.0f}%)")
    print(f"  Total Trades (All):   {results_df['# Trades'].sum()}")
    print(f"{'='*80}\n")

    if save_results:
        results_path = Path(RESULTS_DIR)
        results_path.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        mode = 'optimized' if run_optimization else 'default'

        csv_file = results_path / f'keltner_rsi_breakout_ALL_{mode}_{timestamp}.csv'
        results_df.to_csv(csv_file, index=False)
        print(f"Results saved to: {csv_file}")

        if run_optimization and len(optimization_params) > 0:
            opt_file = results_path / f'optimized_parameters_ALL_{timestamp}.csv'
            opt_df = pd.DataFrame.from_dict(optimization_params, orient='index')
            opt_df.to_csv(opt_file)
            print(f"Optimized parameters saved to: {opt_file}")
        print()

    return results_df

# =====================================================================
# RUN BACKTEST
# =====================================================================

if __name__ == "__main__":
    results = run_keltner_rsi_backtest(
        data_dir=DATA_DIR,
        cash=CASH,
        commission=COMMISSION,
        run_optimization=RUN_OPTIMIZATION
    )
