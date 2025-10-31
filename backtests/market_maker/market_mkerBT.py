"""
Market Maker Backtesting Bot
Implements range-based market making strategy with optimization

============================================================
ANALYSIS COMPLETE!
============================================================
****** LOOPS BACKTEST OVER CSVS IN ONE FILE PATH

TOP OPTIMIZED STRATEGIES:
------------------------------------------------------------

1. binance_LTCUSDT_6h_52w.csv
   Return: 723.95%
   Max DD: 13.45%
   Sharpe: 1.49

2. binance_ADAUSDT_6h_52w.csv
   Return: 523.58%
   Max DD: 24.33%
   Sharpe: 0.81

3. binance_NEARUSDT_12h_52w.csv
   Return: 403.34%
   Max DD: 22.41%
   Sharpe: 1.36

4. binance_NEARUSDT_1d_52w.csv
   Return: 329.14%
   Max DD: 14.96%
   Sharpe: 1.48

5. binance_ADAUSDT_4h_52w.csv
   Return: 305.25%
   Max DD: 34.72%
   Sharpe: 0.73
"""

import os
import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import warnings
from typing import Dict, List, Tuple
import json
from datetime import datetime

warnings.filterwarnings('ignore')


class MarketMakerStrategy(Strategy):
    """
    Range-based market making strategy
    Opens positions at range extremes and captures small profits
    """
    # Strategy parameters (optimizable)
    lookback_bars = 180       # Number of bars for range calculation
    perc_from_extremes = 0.35 # Percentage from high/low to trigger entry
    profit_target = 0.004     # Take profit at 0.4%
    stop_loss = 0.10          # Stop loss at 10%
    max_hold_bars = 24        # Maximum bars to hold position (120 mins / 5 mins)
    cooldown_bars = 3         # Bars to wait between trades

    def init(self):
        """Initialize strategy indicators and variables"""
        self.last_trade_bar = -self.cooldown_bars
        self.entry_bar = None
        self.entry_price = None

    def next(self):
        """Execute strategy logic on each bar"""
        # Cooldown
        if len(self.data) - self.last_trade_bar < self.cooldown_bars:
            return

        position = self.position

        # Manage open position
        if position:
            bars_held = len(self.data) - self.entry_bar
            current_price = self.data.Close[-1]

            if position.is_long:
                pnl_pct = (current_price - self.entry_price) / self.entry_price
            else:
                pnl_pct = (self.entry_price - current_price) / self.entry_price

            should_exit = False
            if pnl_pct >= self.profit_target:
                should_exit = True
            elif pnl_pct <= -self.stop_loss:
                should_exit = True
            elif bars_held >= self.max_hold_bars:
                should_exit = True

            if should_exit:
                position.close()
                self.last_trade_bar = len(self.data)
                self.entry_bar = None
                self.entry_price = None

        # Look for entries
        else:
            if len(self.data) < self.lookback_bars:
                return

            recent_highs = self.data.High[-self.lookback_bars:]
            recent_lows  = self.data.Low[-self.lookback_bars:]
            range_high = float(np.max(recent_highs))
            range_low  = float(np.min(recent_lows))
            range_size = range_high - range_low
            if range_size <= 0:
                return

            sell_threshold = range_high - (range_size * self.perc_from_extremes)
            buy_threshold  = range_low  + (range_size * self.perc_from_extremes)
            current_price  = self.data.Close[-1]

            # SHORT near upper extreme
            if current_price > sell_threshold:
                size = 0.95
                self.sell(size=size)
                self.entry_bar = len(self.data)
                self.entry_price = current_price
                self.last_trade_bar = len(self.data)

            # LONG near lower extreme
            elif current_price < buy_threshold:
                size = 0.95
                self.buy(size=size)
                self.entry_bar = len(self.data)
                self.entry_price = current_price
                self.last_trade_bar = len(self.data)


class MarketMakerBacktester:
    """
    Main backtesting class that handles multiple files and optimization
    """

    def __init__(self, data_folder: str, initial_cash: float = 10000):
        self.data_folder = data_folder
        self.initial_cash = initial_cash
        self.results = {}
        self.optimized_results = {}

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Robust CSV loader:
        - Accept column aliases (Datetime/Timestamp/Date/Time; Volume/Vol/Qty/Amount)
        - Parse ISO or UNIX epoch (s or ms) -> UTC
        - Coerce OHLCV to numeric; drop NaNs/negatives/zeros; sort & dedupe index
        """
        try:
            df = pd.read_csv(filepath, dtype=str)
            # map flexible names
            low2orig = {c.lower().strip(): c for c in df.columns}

            def pick(*names):
                for n in names:
                    if n in low2orig:
                        return low2orig[n]
                return None

            dt_col = pick("datetime", "timestamp", "date", "time")
            o_col  = pick("open")
            h_col  = pick("high")
            l_col  = pick("low")
            c_col  = pick("close")
            v_col  = pick("volume", "vol", "qty", "amount")

            missing = [n for n, v in {"datetime": dt_col, "open": o_col, "high": h_col, "low": l_col, "close": c_col}.items() if v is None]
            if missing:
                raise ValueError(f"Missing required columns {missing}. Found: {list(df.columns)}")

            # datetime parse
            dt_raw = df[dt_col].str.strip()
            is_numlike = pd.to_numeric(dt_raw, errors="coerce").notna().mean() > 0.9
            if is_numlike:
                vals = pd.to_numeric(dt_raw, errors="coerce")
                median = vals.dropna().median()
                unit = "ms" if (pd.notna(median) and median > 10**12) else "s"
                dt = pd.to_datetime(vals, unit=unit, utc=True, errors="coerce")
            else:
                dt = pd.to_datetime(dt_raw, utc=True, errors="coerce")

            def numify(s: pd.Series):
                return pd.to_numeric(s.str.replace(",", "", regex=False).str.strip(), errors="coerce")

            o = numify(df[o_col])
            h = numify(df[h_col])
            l = numify(df[l_col])
            c = numify(df[c_col])
            v = numify(df[v_col]) if v_col else pd.Series(0, index=df.index, dtype="float")

            data = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v})
            data.insert(0, "Datetime", dt)
            data = data.dropna(subset=["Datetime", "Open", "High", "Low", "Close"])

            # sanity
            data = data[(data["Open"] > 0) & (data["High"] > 0) & (data["Low"] > 0) & (data["Close"] > 0)]
            data["Volume"] = data["Volume"].fillna(0)
            data = data[data["Volume"] >= 0]

            # index & order
            data = data.set_index("Datetime")
            data = data[~data.index.duplicated(keep="last")].sort_index()

            # enough rows?
            if len(data) < 200:
                raise ValueError(f"Too few rows after cleaning: {len(data)}")

            return data

        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def calculate_metrics(self, stats: Dict) -> Dict:
        """
        Calculate performance metrics (robust keys + NaN safety).
        """
        def g(keys, default=np.nan):
            for k in keys:
                if k in stats:
                    return stats[k]
            return default

        ret = g(["Return [%]"])
        dd  = g(["Max Drawdown [%]", "Max. Drawdown [%]"])
        wr  = g(["Win Rate [%]"])
        ntr = g(["# Trades", "Trades"])
        sh  = g(["Sharpe Ratio"])
        cal = g(["Calmar Ratio"])

        def f(x):
            try:
                return float(x)
            except Exception:
                return np.nan

        ret, dd, wr, ntr, sh, cal = map(f, [ret, dd, wr, ntr, sh, cal])
        ret = float(np.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0))
        dd  = float(np.nan_to_num(dd,  nan=0.0, posinf=0.0, neginf=0.0))
        wr  = float(np.nan_to_num(wr,  nan=0.0, posinf=0.0, neginf=0.0))
        ntr = int(np.nan_to_num(ntr,   nan=0.0, posinf=0.0, neginf=0.0))
        sh  = float(np.nan_to_num(sh,  nan=0.0, posinf=0.0, neginf=0.0))
        cal = float(np.nan_to_num(cal, nan=0.0, posinf=0.0, neginf=0.0))

        r_dd = ret / dd if dd > 0 else ret
        quality = (ret * 0.3) + (r_dd * 0.3) + (sh * 0.2) + ((wr - 50) * 0.2)

        return {
            'Return': ret,
            'Max_Drawdown': abs(dd),
            'Win_Rate': wr,
            'Num_Trades': ntr,
            'Sharpe': sh,
            'Calmar': cal,
            'Return_DD_Ratio': r_dd,
            'Quality_Score': float(quality),
        }

    def run_single_backtest(self, filepath: str) -> Tuple[Dict, object]:
        df = self.load_data(filepath)
        if df is None or len(df) < 200:
            return None, None

        try:
            bt = Backtest(
                df,
                MarketMakerStrategy,
                cash=self.initial_cash,
                commission=0.001,  # 0.1%
                exclusive_orders=True,
                hedging=False
            )
            stats = bt.run()

            print("\n" + "-"*60)
            print(f"FULL BACKTEST STATS: {os.path.basename(filepath)}")
            print("-"*60)
            try:
                print(stats.to_string())
            except Exception:
                print(stats)
            print("-"*60 + "\n")

            metrics = self.calculate_metrics(stats)
            metrics['Filename'] = os.path.basename(filepath)
            metrics['Symbol'] = os.path.basename(filepath).replace('.csv', '')
            return metrics, bt

        except Exception as e:
            print(f"Error backtesting {filepath}: {e}")
            return None, None

    def run_all_backtests(self) -> pd.DataFrame:
        print(f"Starting backtests on all files in {self.data_folder}")
        print("=" * 60)
        csv_files = [f for f in os.listdir(self.data_folder) if f.endswith('.csv')]

        if not csv_files:
            print(f"No CSV files found in {self.data_folder}")
            return pd.DataFrame()

        print(f"Found {len(csv_files)} CSV files")
        for i, csv_file in enumerate(csv_files, 1):
            filepath = os.path.join(self.data_folder, csv_file)
            print(f"\n[{i}/{len(csv_files)}] Testing {csv_file}...")
            metrics, bt = self.run_single_backtest(filepath)
            if metrics:
                self.results[csv_file] = {'metrics': metrics, 'backtest': bt, 'filepath': filepath}
                print(f"  Return: {metrics['Return']:.2f}%")
                print(f"  Max DD: {metrics['Max_Drawdown']:.2f}%")
                print(f"  Win Rate: {metrics['Win_Rate']:.1f}%")
                print(f"  Trades: {metrics['Num_Trades']}")
                print(f"  Quality Score: {metrics['Quality_Score']:.2f}")
            else:
                print(f"  Skipped (insufficient data or error)")

        if self.results:
            df_results = pd.DataFrame([r['metrics'] for r in self.results.values()])
            df_results = df_results.sort_values('Quality_Score', ascending=False)
            return df_results
        else:
            return pd.DataFrame()

    def select_top_performers(self, df_results: pd.DataFrame, top_n: int = 10) -> List[str]:
        if df_results.empty:
            return []
        df_sorted = df_results.sort_values('Quality_Score', ascending=False)
        top_symbols = df_sorted.head(top_n)['Filename'].tolist()

        print(f"\nTop {len(top_symbols)} performers selected for optimization:")
        print("-" * 60)
        for i, symbol in enumerate(top_symbols, 1):
            metrics = df_sorted[df_sorted['Filename'] == symbol].iloc[0]
            print(f"{i}. {symbol}")
            print(f"   Return: {metrics['Return']:.2f}%")
            print(f"   Max DD: {metrics['Max_Drawdown']:.2f}%")
            print(f"   Quality Score: {metrics['Quality_Score']:.2f}")
        return top_symbols

    def optimize_strategy(self, filepath: str) -> Dict:
        """
        Optimize parameters, filter trials by #Trades, re-run best params for clean stats.
        """
        df = self.load_data(filepath)
        if df is None or len(df) < 200:
            return None

        print(f"\nOptimizing {os.path.basename(filepath)}...")
        try:
            bt = Backtest(
                df,
                MarketMakerStrategy,
                cash=self.initial_cash,
                commission=0.001,
                exclusive_orders=True,
                hedging=False
            )

            param_ranges = {
                'lookback_bars': range(60, 240, 30),
                'perc_from_extremes': [0.2, 0.25, 0.3, 0.35, 0.4, 0.45],
                'profit_target': [0.002, 0.003, 0.004, 0.005, 0.006],
                'stop_loss': [0.05, 0.075, 0.10, 0.125, 0.15],
                'max_hold_bars': range(12, 48, 6),
                'cooldown_bars': range(1, 6, 1),
            }

            # Full grid; collect all trials
            best_stats, heatmap = bt.optimize(
                **param_ranges,
                maximize='Return [%]',
                method='grid',
                return_heatmap=True,
            )

            # Normalize heatmap -> DataFrame
            if isinstance(heatmap, pd.Series):
                hm = heatmap.reset_index()
                if 'Return [%]' not in hm.columns:
                    hm = hm.rename(columns={hm.columns[-1]: 'Return [%]'})
            else:
                hm = heatmap.copy()

            # Filter by # Trades
            trade_col = '# Trades' if '# Trades' in hm.columns else ('Trades' if 'Trades' in hm.columns else None)
            if trade_col is not None:
                filt = hm[hm[trade_col] >= 10]
                if filt.empty:
                    filt = hm[hm[trade_col] >= 1]
            else:
                filt = hm

            if filt.empty or 'Return [%]' not in filt.columns:
                print("  Optimization produced no valid trials with trades.")
                return None

            best_row = filt.sort_values('Return [%]', ascending=False).iloc[0]

            # Extract param values
            chosen_params = {}
            for p in param_ranges.keys():
                if p in best_row.index:
                    val = best_row[p]
                    if isinstance(param_ranges[p], range):
                        chosen_params[p] = int(val)
                    else:
                        chosen_params[p] = float(val)

            # Re-run with chosen params for clean stats
            stats = bt.run(**chosen_params)

            print("\n" + "-"*60)
            print(f"FULL OPTIMIZED STATS: {os.path.basename(filepath)}")
            print("-"*60)
            try:
                print(stats.to_string())
            except Exception:
                print(stats)
            print("-"*60 + "\n")

            opt_params = {
                'lookback_bars': int(stats._strategy.lookback_bars),
                'perc_from_extremes': float(stats._strategy.perc_from_extremes),
                'profit_target': float(stats._strategy.profit_target),
                'stop_loss': float(stats._strategy.stop_loss),
                'max_hold_bars': int(stats._strategy.max_hold_bars),
                'cooldown_bars': int(stats._strategy.cooldown_bars),
            }

            metrics = self.calculate_metrics(stats)
            result = {
                'symbol': os.path.basename(filepath).replace('.csv', ''),
                'optimized_params': opt_params,
                'metrics': metrics,
                'stats': stats
            }

            print(f"  Optimized Return: {metrics['Return']:.2f}%")
            print(f"  Optimized Max DD: {metrics['Max_Drawdown']:.2f}%")
            print(f"  Optimized Sharpe: {metrics['Sharpe']:.2f}")

            return result

        except Exception as e:
            print(f"  Error optimizing {filepath}: {e}")
            return None

    def run_full_analysis(self) -> Dict:
        print("\n" + "=" * 60)
        print("MARKET MAKER STRATEGY BACKTESTING")
        print("=" * 60)

        print("\nStep 1: Running initial backtests on all files...")
        df_results = self.run_all_backtests()
        if df_results.empty:
            print("No valid backtests completed")
            return {}

        print("\n" + "=" * 60)
        print("Step 2: Selecting top performers...")
        top_performers = self.select_top_performers(df_results, top_n=10)

        print("\n" + "=" * 60)
        print("Step 3: Optimizing top performers...")
        for filename in top_performers:
            if filename in self.results:
                filepath = self.results[filename]['filepath']
                opt_result = self.optimize_strategy(filepath)
                if opt_result:
                    self.optimized_results[filename] = opt_result

        summary = {
            'initial_results': df_results,
            'top_performers': top_performers,
            'optimized_results': self.optimized_results,
            'timestamp': datetime.now().isoformat()
        }
        return summary

    def save_results(self, summary: Dict, output_dir: str = None):
        if output_dir is None:
            output_dir = self.data_folder

        results_dir = os.path.join(output_dir, 'backtest_results')
        os.makedirs(results_dir, exist_ok=True)

        if 'initial_results' in summary and not summary['initial_results'].empty:
            print("\n[Info] Skipping CSV export of initial results (per your request).")

        if summary.get('optimized_results'):
            opt_params = {}
            for symbol, result in summary['optimized_results'].items():
                opt_params[symbol] = {
                    'parameters': result['optimized_params'],
                    'metrics': {k: float(v) if isinstance(v, (int, float)) else v
                                for k, v in result['metrics'].items()}
                }
            json_path = os.path.join(results_dir, 'optimized_parameters.json')
            with open(json_path, 'w') as f:
                json.dump(opt_params, f, indent=2)
            print(f"Optimized parameters saved to {json_path}")

        report_path = os.path.join(results_dir, 'summary_report.txt')
        with open(report_path, 'w') as f:
            f.write("MARKET MAKER STRATEGY BACKTEST RESULTS\n")
            f.write("=" * 60 + "\n")
            f.write(f"Generated: {summary['timestamp']}\n")
            f.write(f"Data folder: {self.data_folder}\n")
            f.write(f"Initial capital: ${self.initial_cash:,.2f}\n\n")

            if 'initial_results' in summary and not summary['initial_results'].empty:
                f.write("TOP 10 PERFORMERS (BEFORE OPTIMIZATION)\n")
                f.write("-" * 60 + "\n")
                top_10 = summary['initial_results'].head(10)
                for i, row in enumerate(top_10.itertuples(), 1):
                    f.write(f"\n{i}. {row.Symbol}\n")
                    f.write(f"   Return: {row.Return:.2f}%\n")
                    f.write(f"   Max Drawdown: {row.Max_Drawdown:.2f}%\n")
                    f.write(f"   Win Rate: {row.Win_Rate:.1f}%\n")
                    f.write(f"   Sharpe Ratio: {row.Sharpe:.2f}\n")
                    f.write(f"   Quality Score: {row.Quality_Score:.2f}\n")

            if summary.get('optimized_results'):
                f.write("\n\nOPTIMIZED RESULTS\n")
                f.write("=" * 60 + "\n")
                for symbol, result in summary['optimized_results'].items():
                    f.write(f"\n{symbol}\n")
                    f.write("-" * 40 + "\n")
                    f.write("Optimized Parameters:\n")
                    for param, value in result['optimized_params'].items():
                        f.write(f"  {param}: {value}\n")
                    f.write("\nPerformance Metrics:\n")
                    f.write(f"  Return: {result['metrics']['Return']:.2f}%\n")
                    f.write(f"  Max Drawdown: {result['metrics']['Max_Drawdown']:.2f}%\n")
                    f.write(f"  Sharpe Ratio: {result['metrics']['Sharpe']:.2f}\n")
                    f.write(f"  Win Rate: {result['metrics']['Win_Rate']:.1f}%\n")

        print(f"Summary report saved to {report_path}")


def main():
    import sys
    if len(sys.argv) > 1:
        data_folder = sys.argv[1]
    else:
        data_folder = input("Enter the path to your data folder: ").strip()

    if not os.path.exists(data_folder):
        print(f"Error: Folder '{data_folder}' does not exist")
        return

    backtester = MarketMakerBacktester(
        data_folder=data_folder,
        initial_cash=10000
    )

    summary = backtester.run_full_analysis()

    if summary:
        backtester.save_results(summary)
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE!")
        print("=" * 60)
        print(f"Results saved to {os.path.join(data_folder, 'backtest_results')}")

        if summary.get('optimized_results'):
            print("\nTOP OPTIMIZED STRATEGIES:")
            print("-" * 60)
            sorted_results = sorted(
                summary['optimized_results'].items(),
                key=lambda x: x[1]['metrics']['Return'],
                reverse=True
            )
            for i, (symbol, result) in enumerate(sorted_results[:5], 1):
                print(f"\n{i}. {symbol}")
                print(f"   Return: {result['metrics']['Return']:.2f}%")
                print(f"   Max DD: {result['metrics']['Max_Drawdown']:.2f}%")
                print(f"   Sharpe: {result['metrics']['Sharpe']:.2f}")
    else:
        print("\nNo results to save")


if __name__ == "__main__":
    main()
