'''
OPTIMIZED VERSION - Top 5 Performers Only
SMA Mean Reversion Strategy

================================================================================
🏆 TOP OPTIMIZED STRATEGIES (BEST TO TRADE)
================================================================================

LTCUSDT 12H
  Optimized Return:   240.92%
  Improvement:       +162.87% over baseline
  Sharpe Ratio:         1.13
  Max Drawdown:       -36.10%
  Win Rate:             82.9%
  # Trades:               35
  Avg Trade:            3.67%
  Parameters:        SMA=10, Buy=1.50%, Sell=2.50%

LTCUSDT 2H
  Optimized Return:   196.06%
  Improvement:       +145.37% over baseline
  Sharpe Ratio:         1.03
  Max Drawdown:       -33.38%
  Win Rate:             66.7%
  # Trades:               63
  Avg Trade:            1.69%
  Parameters:        SMA=20, Buy=2.50%, Sell=2.50%

BCHUSDT 6H
  Optimized Return:   185.39%
  Improvement:        +80.23% over baseline
  Sharpe Ratio:         1.34
  Max Drawdown:       -27.04%
  Win Rate:             76.9%
  # Trades:               39
  Avg Trade:            2.73%
  Parameters:        SMA=20, Buy=3.00%, Sell=1.25%
'''

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.test import SMA
from pathlib import Path
from datetime import datetime

# =====================================================================
# CONFIGURATION - TOP 5 PERFORMERS
# =====================================================================

# Data directory containing your CSV files
DATA_DIR = '/Users/nathan/Documents/Quant/backtesting_env/lab/SMA_mean_reversion_bot***/opti'

# OPTIMIZING ONLY TOP 5 PERFORMERS
SELECTED_ASSETS = ['LTCUSDT', 'BCHUSDT', 'BNBUSDT']

# SPECIFIC TIMEFRAMES FOR EACH ASSET
# LTCUSDT: 4h, 12h
# BCHUSDT: 2h, 6h
# BNBUSDT: 1d
SELECTED_TIMEFRAMES = ['2h', '4h', '6h', '12h', '1d']

# Backtest settings
CASH = 100_000
COMMISSION = 0.002  # 0.2%

# Results directory
RESULTS_DIR = '/Users/nathan/Documents/Quant/backtesting_env/lab/SMA_mean_reversion_bot***/results'

# =====================================================================
# OPTIMIZATION ENABLED FOR TOP 5
# =====================================================================

RUN_OPTIMIZATION = True  # ENABLED to find even better parameters

# Expanded optimization ranges to potentially improve on current results
OPTIMIZATION_RANGES = {
    'sma_period': [8, 16, 24, 32],      # Test 8, 10, 12, 14, 16, 18, 20, 22
    'buy_pct': [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],  # More granular
    'sell_pct': [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]  # More granular
}

# Optimize for maximum return (since these are already winners)
OPTIMIZATION_METRIC = 'Equity Final [$]'  # Can also use 'Return [%]' or 'Sharpe Ratio'

# Default parameters (baseline from top performers)
DEFAULT_PARAMS = {
    'sma_period': 14,
    'buy_pct': 1.0,
    'sell_pct': 1.0
}

# =====================================================================
# STRATEGY CLASS
# =====================================================================

class SMAMeanReversionStrategy(Strategy):
    sma_period = 14
    buy_pct = 1.0    # Buy this much percentage below SMA
    sell_pct = 1.0   # Sell this much percentage above SMA

    def init(self):
        # Calculate the SMA using the close price and the sma_period
        self.sma = self.I(SMA, self.data.Close, self.sma_period)

    def next(self):
        # Calculate the buying and selling thresholds
        buy_threshold = self.sma[-1] * (1 - self.buy_pct / 100)
        sell_threshold = self.sma[-1] * (1 + self.sell_pct / 100)

        # If the close price is below the buy threshold, buy
        if self.data.Close[-1] < buy_threshold and not self.position:
            self.buy()

        # If the close price is above the sell threshold, sell
        elif self.data.Close[-1] > sell_threshold and self.position:
            self.position.close()

# =====================================================================
# DATA LOADING FUNCTIONS
# =====================================================================

def find_data_files(data_dir, selected_assets=None, selected_timeframes=None):
    """Find all matching CSV files for selected assets and timeframes."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    all_csvs = list(data_path.glob("*.csv"))
    
    if len(all_csvs) == 0:
        print(f"Warning: No CSV files found in {data_dir}")
        return []
    
    found_files = []
    
    for csv_path in all_csvs:
        name = csv_path.stem
        parts = name.split('_')
        
        # Try to extract symbol and timeframe from filename
        if len(parts) >= 3:
            # Format: exchange_SYMBOL_TIMEFRAME_period
            symbol = parts[1].upper()
            timeframe = parts[2].lower()
        elif len(parts) == 2:
            # Format: SYMBOL_TIMEFRAME
            symbol = parts[0].upper()
            timeframe = parts[1].lower()
        else:
            # Single file or unknown format - use filename as asset
            symbol = name.upper()
            timeframe = 'unknown'
        
        # Filter by selected assets and timeframes if specified
        if selected_assets and symbol not in selected_assets:
            continue
        if selected_timeframes and timeframe not in selected_timeframes:
            continue
        
        found_files.append({
            'asset': symbol,
            'timeframe': timeframe,
            'path': csv_path
        })
    
    return found_files


def load_data(file_path):
    """Load and prepare data from CSV file."""
    # Try to load with datetime as index
    try:
        df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    except:
        df = pd.read_csv(file_path, parse_dates=['datetime'] if 'datetime' in pd.read_csv(file_path, nrows=0).columns else None)
        
        # Set datetime as index if it exists
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
            df.set_index('datetime', inplace=True)
        else:
            df.index = pd.to_datetime(df.index)
    
    df = df.sort_index()
    
    # Standardize column names
    cols = {c.lower(): c for c in df.columns}
    required = ['open', 'high', 'low', 'close', 'volume']
    missing = [col for col in required if col not in cols]
    
    if missing:
        raise ValueError(f"Missing required columns {missing} in {file_path}")
    
    df.rename(columns={
        cols['open']: 'Open',
        cols['high']: 'High',
        cols['low']: 'Low',
        cols['close']: 'Close',
        cols['volume']: 'Volume'
    }, inplace=True)
    
    return df

# =====================================================================
# OPTIMIZATION FUNCTION
# =====================================================================

def optimize_strategy(data, opt_ranges, cash, commission, metric='Equity Final [$]'):
    """Run optimization on the given data."""
    print("  Running optimization...")
    
    bt = Backtest(data, SMAMeanReversionStrategy, cash=cash, commission=commission)
    
    try:
        opt_stats = bt.optimize(
            sma_period=opt_ranges['sma_period'],
            buy_pct=opt_ranges['buy_pct'],
            sell_pct=opt_ranges['sell_pct'],
            maximize=metric,
            constraint=lambda p: p.sma_period > 0 and p.buy_pct > 0 and p.sell_pct > 0
        )
        
        best_params = {
            'sma_period': opt_stats._strategy.sma_period,
            'buy_pct': opt_stats._strategy.buy_pct,
            'sell_pct': opt_stats._strategy.sell_pct
        }
        
        print(f"  ✓ Optimized parameters: SMA={best_params['sma_period']}, "
              f"Buy={best_params['buy_pct']:.2f}%, Sell={best_params['sell_pct']:.2f}%")
        print(f"  ✓ Optimized Return: {opt_stats['Return [%]']:.2f}% | "
              f"Sharpe: {opt_stats['Sharpe Ratio']:.2f} | "
              f"Win Rate: {opt_stats['Win Rate [%]']:.1f}%")
        
        return best_params, opt_stats
        
    except Exception as e:
        print(f"  ✗ Optimization failed: {str(e)}")
        return DEFAULT_PARAMS, None

# =====================================================================
# MAIN EXECUTION
# =====================================================================

def run_top5_optimization_backtest(
    data_dir=DATA_DIR,
    selected_assets=SELECTED_ASSETS,
    selected_timeframes=SELECTED_TIMEFRAMES,
    cash=CASH,
    commission=COMMISSION,
    run_optimization=RUN_OPTIMIZATION,
    save_results=True
):
    """Run backtest and optimization on top 5 performers."""
    
    # Find all matching data files
    data_files = find_data_files(data_dir, selected_assets, selected_timeframes)
    
    print(f"\n{'='*80}")
    print(f"TOP 5 PERFORMERS OPTIMIZATION")
    print(f"SMA Mean Reversion Strategy")
    print(f"{'='*80}")
    print(f"\nTARGETED OPTIMIZATIONS:")
    print(f"  1. LTCUSDT 4H  - Baseline: 119.47% return")
    print(f"  2. BCHUSDT 6H  - Baseline: 105.17% return")
    print(f"  3. BCHUSDT 2H  - Baseline:  92.37% return")
    print(f"  4. LTCUSDT 12H - Baseline:  78.06% return")
    print(f"  5. BNBUSDT 1D  - Baseline:  68.42% return")
    
    print(f"\nSELECTED ASSETS: {', '.join(selected_assets)}")
    print(f"SELECTED TIMEFRAMES: {', '.join(selected_timeframes)}")
    print(f"\nFound {len(data_files)} matching data files")
    print(f"Cash: ${cash:,} | Commission: {commission * 100:.2f}%")
    print(f"OPTIMIZATION: {'ENABLED' if run_optimization else 'DISABLED'}")
    
    if run_optimization:
        print(f"Optimization Metric: {OPTIMIZATION_METRIC}")
        print(f"Testing {len(OPTIMIZATION_RANGES['sma_period'])} × {len(OPTIMIZATION_RANGES['buy_pct'])} × {len(OPTIMIZATION_RANGES['sell_pct'])} = {len(OPTIMIZATION_RANGES['sma_period']) * len(OPTIMIZATION_RANGES['buy_pct']) * len(OPTIMIZATION_RANGES['sell_pct'])} combinations per asset")
    
    print(f"{'='*80}\n")
    
    if len(data_files) == 0:
        print("No matching data files found!")
        return None
    
    all_results = []
    optimization_params = {}
    baseline_results = {}
    
    for i, file_info in enumerate(data_files, 1):
        asset = file_info['asset']
        timeframe = file_info['timeframe']
        file_path = file_info['path']
        
        print(f"[{i}/{len(data_files)}] Processing {asset} - {timeframe.upper()}...")
        
        try:
            # Load data
            data = load_data(file_path)
            print(f"  Loaded {len(data)} bars of data")
            
            # Get baseline performance first (with default params)
            bt_baseline = Backtest(data, SMAMeanReversionStrategy, cash=cash, commission=commission)
            stats_baseline = bt_baseline.run(**DEFAULT_PARAMS)
            baseline_return = stats_baseline['Return [%]']
            
            print(f"  Baseline (SMA=14, Buy=1%, Sell=1%): {baseline_return:.2f}% return")
            
            # Optimize or use default parameters
            if run_optimization:
                best_params, opt_stats = optimize_strategy(
                    data, OPTIMIZATION_RANGES, cash, commission, OPTIMIZATION_METRIC
                )
                optimization_params[f"{asset}_{timeframe}"] = best_params
                
                # Compare improvement
                improvement = opt_stats['Return [%]'] - baseline_return
                print(f"  📈 Improvement: {improvement:+.2f}% ({improvement/baseline_return*100:+.1f}% relative)")
            else:
                best_params = DEFAULT_PARAMS
            
            # Run backtest with best/default parameters
            bt = Backtest(data, SMAMeanReversionStrategy, cash=cash, commission=commission)
            stats = bt.run(
                sma_period=best_params['sma_period'],
                buy_pct=best_params['buy_pct'],
                sell_pct=best_params['sell_pct']
            )
            
            # Extract key metrics
            result = {
                'Asset': asset,
                'Timeframe': timeframe.upper(),
                'Baseline_Return [%]': baseline_return,
                'Optimized_Return [%]': stats['Return [%]'],
                'Improvement [%]': stats['Return [%]'] - baseline_return,
                'Sharpe Ratio': stats['Sharpe Ratio'],
                'Max Drawdown [%]': stats['Max. Drawdown [%]'],
                'Win Rate [%]': stats['Win Rate [%]'],
                '# Trades': stats['# Trades'],
                'Avg Trade [%]': stats['Avg. Trade [%]'],
                'Exposure Time [%]': stats['Exposure Time [%]'],
                'Final Equity [$]': stats['Equity Final [$]'],
                'Start': stats['Start'],
                'End': stats['End'],
                'SMA_Period': best_params['sma_period'],
                'Buy_Pct': best_params['buy_pct'],
                'Sell_Pct': best_params['sell_pct']
            }
            
            all_results.append(result)
            print(f"  ✓ Final: {result['Optimized_Return [%]']:8.2f}% | "
                  f"Sharpe: {result['Sharpe Ratio']:5.2f} | "
                  f"Win Rate: {result['Win Rate [%]']:5.1f}%\n")
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Create results dataframe
    results_df = pd.DataFrame(all_results)
    
    if results_df.empty:
        print("\nNo successful backtests completed.")
        return None
    
    # Sort by optimized return
    results_df = results_df.sort_values('Optimized_Return [%]', ascending=False)
    
    # Display summary
    print(f"\n{'='*80}")
    print("OPTIMIZATION RESULTS - TOP 5 PERFORMERS")
    print(f"{'='*80}\n")
    
    display_cols = ['Asset', 'Timeframe', 'Baseline_Return [%]', 'Optimized_Return [%]', 
                    'Improvement [%]', 'Sharpe Ratio', 'Max Drawdown [%]', 'Win Rate [%]', 
                    '# Trades', 'Avg Trade [%]', 'SMA_Period', 'Buy_Pct', 'Sell_Pct']
    print(results_df[display_cols].to_string(index=False))
    
    print(f"\n{'='*80}")
    print(f"OPTIMIZATION IMPACT SUMMARY:")
    print(f"  Average Baseline Return:   {results_df['Baseline_Return [%]'].mean():.2f}%")
    print(f"  Average Optimized Return:  {results_df['Optimized_Return [%]'].mean():.2f}%")
    print(f"  Average Improvement:       {results_df['Improvement [%]'].mean():.2f}%")
    print(f"  Total Improvement:         {results_df['Improvement [%]'].sum():.2f}%")
    print(f"  Best Improved:             {results_df['Improvement [%]'].max():.2f}% "
          f"({results_df.loc[results_df['Improvement [%]'].idxmax(), 'Asset']} "
          f"{results_df.loc[results_df['Improvement [%]'].idxmax(), 'Timeframe']})")
    print(f"{'='*80}\n")
    
    # Save results
    if save_results:
        results_path = Path(RESULTS_DIR)
        results_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save main results
        csv_file = results_path / f'top5_optimized_results_{timestamp}.csv'
        results_df.to_csv(csv_file, index=False)
        print(f"Results saved to: {csv_file}")
        
        # Save optimization parameters
        if run_optimization and optimization_params:
            opt_file = results_path / f'top5_optimized_parameters_{timestamp}.csv'
            opt_df = pd.DataFrame.from_dict(optimization_params, orient='index')
            opt_df.to_csv(opt_file)
            print(f"Optimized parameters saved to: {opt_file}")
        
        print()
    
    return results_df

# =====================================================================
# RUN BACKTEST
# =====================================================================

if __name__ == "__main__":
    results = run_top5_optimization_backtest(
        data_dir=DATA_DIR,
        selected_assets=SELECTED_ASSETS,
        selected_timeframes=SELECTED_TIMEFRAMES,
        cash=CASH,
        commission=COMMISSION,
        run_optimization=RUN_OPTIMIZATION
    )
    
    if results is not None:
        print("\n" + "="*80)
        print("🏆 TOP OPTIMIZED STRATEGIES (BEST TO TRADE)")
        print("="*80)
        for idx, row in results.head(3).iterrows():
            print(f"\n{row['Asset']} {row['Timeframe']}")
            print(f"  Optimized Return:  {row['Optimized_Return [%]']:7.2f}%")
            print(f"  Improvement:       {row['Improvement [%]']:+7.2f}% over baseline")
            print(f"  Sharpe Ratio:      {row['Sharpe Ratio']:7.2f}")
            print(f"  Max Drawdown:      {row['Max Drawdown [%]']:7.2f}%")
            print(f"  Win Rate:          {row['Win Rate [%]']:7.1f}%")
            print(f"  # Trades:          {row['# Trades']:7d}")
            print(f"  Avg Trade:         {row['Avg Trade [%]']:7.2f}%")
            print(f"  Parameters:        SMA={row['SMA_Period']}, Buy={row['Buy_Pct']:.2f}%, Sell={row['Sell_Pct']:.2f}%")