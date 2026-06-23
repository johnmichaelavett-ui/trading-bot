"""
MASTER BACKTESTING LAB — All 6 Strategies
==========================================
Downloads data, runs each strategy, computes metrics, 
and generates a combined portfolio simulation.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# DATA DOWNLOAD
# ============================================================
print("=" * 70)
print("PHASE 1: DOWNLOADING HISTORICAL DATA")
print("=" * 70)

tickers = {
    'SPY': 'SPY',
    'QQQ': 'QQQ',
    'BTC': 'BTC-USD',
    'ETH': 'ETH-USD',
    'EEM': 'EEM',
}

data = {}
start_date = '2015-01-01'
end_date = datetime.now().strftime('%Y-%m-%d')

for name, ticker in tickers.items():
    print(f"  Downloading {name} ({ticker})...")
    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    data[name] = df
    print(f"    → {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

print(f"\nAll data downloaded successfully.\n")


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def compute_metrics(returns, trades_df=None, name="Strategy"):
    """Compute comprehensive strategy metrics from a return series."""
    equity = (1 + returns).cumprod()
    total_return = equity.iloc[-1] - 1
    
    # Annualize
    days = (returns.index[-1] - returns.index[0]).days
    years = days / 365.25
    cagr = (equity.iloc[-1]) ** (1 / years) - 1 if years > 0 else 0
    
    # Drawdown
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = drawdown.min()
    
    # Sharpe (annualized, assuming 252 trading days)
    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
    else:
        sharpe = 0
    
    # Win rate from trades if provided
    if trades_df is not None and len(trades_df) > 0:
        win_rate = (trades_df['pnl'] > 0).mean()
        avg_win = trades_df.loc[trades_df['pnl'] > 0, 'pnl'].mean() if (trades_df['pnl'] > 0).any() else 0
        avg_loss = trades_df.loc[trades_df['pnl'] < 0, 'pnl'].mean() if (trades_df['pnl'] < 0).any() else 0
        profit_factor = abs(trades_df.loc[trades_df['pnl'] > 0, 'pnl'].sum() / trades_df.loc[trades_df['pnl'] < 0, 'pnl'].sum()) if (trades_df['pnl'] < 0).any() and trades_df.loc[trades_df['pnl'] < 0, 'pnl'].sum() != 0 else float('inf')
        n_trades = len(trades_df)
    else:
        # Estimate from returns
        positive_days = returns[returns > 0]
        negative_days = returns[returns < 0]
        win_rate = len(positive_days) / max(len(returns[returns != 0]), 1)
        avg_win = positive_days.mean() if len(positive_days) > 0 else 0
        avg_loss = negative_days.mean() if len(negative_days) > 0 else 0
        profit_factor = abs(positive_days.sum() / negative_days.sum()) if len(negative_days) > 0 and negative_days.sum() != 0 else float('inf')
        n_trades = len(returns[returns != 0])
    
    # Time in market
    time_in_market = (returns != 0).mean()
    
    # Monthly win rate
    monthly_returns = returns.resample('ME').sum()
    monthly_win_rate = (monthly_returns > 0).mean()
    
    # Profit months
    profitable_months = (monthly_returns > 0).sum()
    total_months = len(monthly_returns)
    
    return {
        'name': name,
        'total_return': f"{total_return*100:.1f}%",
        'cagr': f"{cagr*100:.2f}%",
        'cagr_raw': cagr,
        'max_drawdown': f"{max_dd*100:.1f}%",
        'max_dd_raw': max_dd,
        'sharpe_ratio': f"{sharpe:.2f}",
        'sharpe_raw': sharpe,
        'win_rate': f"{win_rate*100:.1f}%",
        'avg_win': f"{avg_win*100:.3f}%",
        'avg_loss': f"{avg_loss*100:.3f}%",
        'profit_factor': f"{profit_factor:.2f}" if profit_factor < 100 else "∞",
        'n_trades': n_trades,
        'time_in_market': f"{time_in_market*100:.1f}%",
        'monthly_win_rate': f"{monthly_win_rate*100:.1f}%",
        'profitable_months': f"{profitable_months}/{total_months}",
        'years': f"{years:.1f}",
        'equity': equity,
        'returns': returns,
    }

def print_report(metrics):
    """Pretty print strategy metrics."""
    print(f"\n{'─' * 50}")
    print(f"  {metrics['name']}")
    print(f"{'─' * 50}")
    print(f"  Total Return:     {metrics['total_return']}")
    print(f"  CAGR:             {metrics['cagr']}")
    print(f"  Max Drawdown:     {metrics['max_drawdown']}")
    print(f"  Sharpe Ratio:     {metrics['sharpe_ratio']}")
    print(f"  Win Rate:         {metrics['win_rate']}")
    print(f"  Avg Win:          {metrics['avg_win']}")
    print(f"  Avg Loss:         {metrics['avg_loss']}")
    print(f"  Profit Factor:    {metrics['profit_factor']}")
    print(f"  # Trades:         {metrics['n_trades']}")
    print(f"  Time in Market:   {metrics['time_in_market']}")
    print(f"  Monthly Win Rate: {metrics['monthly_win_rate']}")
    print(f"  Profitable Months:{metrics['profitable_months']}")
    print(f"  Period:           {metrics['years']} years")


# ============================================================
# STRATEGY 1: RSI-2 MEAN REVERSION ON SPY
# ============================================================
print("=" * 70)
print("STRATEGY 1: RSI-2 Mean Reversion on SPY")
print("=" * 70)

spy = data['SPY'].copy()

# Calculate RSI-2
delta = spy['Close'].diff()
gain = delta.where(delta > 0, 0.0)
loss = -delta.where(delta < 0, 0.0)
avg_gain = gain.rolling(window=2, min_periods=2).mean()
avg_loss = loss.rolling(window=2, min_periods=2).mean()
rs = avg_gain / avg_loss
spy['RSI2'] = 100 - (100 / (1 + rs))

# 200-day SMA filter
spy['SMA200'] = spy['Close'].rolling(200).mean()

# Signals
spy['signal'] = 0
# Buy when RSI2 < 10 AND price > 200 SMA (uptrend filter)
spy.loc[(spy['RSI2'] < 10) & (spy['Close'] > spy['SMA200']), 'signal'] = 1
# Sell when RSI2 > 80
spy.loc[spy['RSI2'] > 80, 'signal'] = -1

# Position tracking
spy['position'] = 0
position = 0
trades = []
entry_price = 0

for i in range(1, len(spy)):
    if spy['signal'].iloc[i] == 1 and position == 0:
        position = 1
        entry_price = spy['Close'].iloc[i]
    elif spy['signal'].iloc[i] == -1 and position == 1:
        position = 0
        exit_price = spy['Close'].iloc[i]
        pnl = (exit_price - entry_price) / entry_price
        trades.append({'entry_date': spy.index[i-1], 'exit_date': spy.index[i], 'pnl': pnl})
    spy.iloc[i, spy.columns.get_loc('position')] = position

# Calculate returns
spy['strat_return'] = spy['Close'].pct_change() * spy['position'].shift(1)
spy['strat_return'] = spy['strat_return'].fillna(0)

trades_df = pd.DataFrame(trades)
metrics_rsi2 = compute_metrics(spy['strat_return'].dropna(), trades_df, "Strategy 1: RSI-2 Mean Reversion (SPY)")
print_report(metrics_rsi2)


# ============================================================
# STRATEGY 2: TURNAROUND TUESDAY ON SPY
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 2: Turnaround Tuesday on SPY")
print("=" * 70)

spy2 = data['SPY'].copy()
spy2['weekday'] = spy2.index.dayofweek  # Monday=0, Tue=1, etc.
spy2['daily_return'] = spy2['Close'].pct_change()

# Find Fridays and their lows
spy2['prev_fri_low'] = np.nan
spy2['mon_close'] = np.nan

trades_tt = []
position = 0
entry_price = 0

for i in range(5, len(spy2)):
    row = spy2.iloc[i]
    
    # If it's Tuesday
    if row['weekday'] == 1 and position == 0:
        # Check if Monday's close was lower than Friday's low
        # Find previous Monday (i-1 should be Monday)
        if spy2.iloc[i-1]['weekday'] == 0:  # Previous day was Monday
            mon_close = spy2['Close'].iloc[i-1]
            # Find Friday (i-3 should be Friday for typical week)
            for j in range(i-2, max(i-5, 0), -1):
                if spy2.iloc[j]['weekday'] == 4:  # Friday
                    fri_low = spy2['Low'].iloc[j]
                    if mon_close < fri_low:
                        # BUY signal — we entered at Monday's close
                        position = 1
                        entry_price = mon_close
                    break
    
    # Exit: close > previous day's high, or after 4 days
    if position == 1:
        if spy2['Close'].iloc[i] > spy2['High'].iloc[i-1]:
            # Exit
            exit_price = spy2['Close'].iloc[i]
            pnl = (exit_price - entry_price) / entry_price
            trades_tt.append({'entry_date': spy2.index[i-1], 'exit_date': spy2.index[i], 'pnl': pnl})
            position = 0

# Build returns series
spy2['strat_return'] = 0.0
for trade in trades_tt:
    mask = (spy2.index >= trade['entry_date']) & (spy2.index <= trade['exit_date'])
    spy2.loc[mask, 'strat_return'] = spy2.loc[mask, 'daily_return']

trades_tt_df = pd.DataFrame(trades_tt)
metrics_tt = compute_metrics(spy2['strat_return'].dropna(), trades_tt_df, "Strategy 2: Turnaround Tuesday (SPY)")
print_report(metrics_tt)


# ============================================================
# STRATEGY 3: TURN OF MONTH ON SPY
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 3: Turn of Month (SPY)")
print("=" * 70)

spy3 = data['SPY'].copy()
spy3['daily_return'] = spy3['Close'].pct_change()

# For each month, find the 5th-to-last and 3rd trading days
spy3['month'] = spy3.index.to_period('M')
spy3['position_tom'] = 0

for month_period in spy3['month'].unique():
    month_data = spy3[spy3['month'] == month_period]
    n_days = len(month_data)
    
    if n_days >= 5:
        # 5th-to-last trading day = entry
        entry_idx = n_days - 5
        entry_date = month_data.index[entry_idx]
        
        # Mark positions: from 5th-to-last through end of month
        spy3.loc[month_data.index[entry_idx:], 'position_tom'] = 1
    
    # Also mark first 3 days of NEXT month
    # (This gets handled when we process the next month — mark first 3 days)

# Also need to mark first 3 trading days of each month
for month_period in spy3['month'].unique():
    month_data = spy3[spy3['month'] == month_period]
    if len(month_data) >= 3:
        spy3.loc[month_data.index[:3], 'position_tom'] = 1

spy3['strat_return_tom'] = spy3['daily_return'] * spy3['position_tom'].shift(1)
spy3['strat_return_tom'] = spy3['strat_return_tom'].fillna(0)

metrics_tom = compute_metrics(spy3['strat_return_tom'].dropna(), name="Strategy 3: Turn of Month (SPY)")
print_report(metrics_tom)


# ============================================================
# STRATEGY 4: Z-SCORE TREND SENTINEL ON BTC
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 4: Z-Score Trend Sentinel (BTC)")
print("=" * 70)

btc = data['BTC'].copy()
btc['daily_return'] = btc['Close'].pct_change()

# Z-Score calculation
lookback = 65
btc['ema65'] = btc['Close'].ewm(span=lookback, adjust=False).mean()
btc['std65'] = btc['Close'].rolling(lookback).std()
btc['zscore'] = (btc['Close'] - btc['ema65']) / btc['std65']

# State machine — optimized thresholds from the Reddit post
bull_threshold = 0.5
bear_threshold = -0.5

btc['position_zs'] = 0
position = 0

for i in range(lookback, len(btc)):
    z = btc['zscore'].iloc[i]
    if z > bull_threshold:
        position = 1
    elif z < bear_threshold:
        position = 0
    btc.iloc[i, btc.columns.get_loc('position_zs')] = position

btc['strat_return_zs'] = btc['daily_return'] * btc['position_zs'].shift(1)
btc['strat_return_zs'] = btc['strat_return_zs'].fillna(0)

# Count trades
btc['trade_signal'] = btc['position_zs'].diff().abs()
n_trades_zs = int(btc['trade_signal'].sum() / 2)

metrics_zs = compute_metrics(btc['strat_return_zs'].dropna(), name="Strategy 4: Z-Score Trend Sentinel (BTC)")
print_report(metrics_zs)


# ============================================================
# STRATEGY 5: 20-DAY EMA TREND FOLLOWING ON BTC
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 5: 20-Day EMA Trend Following (BTC)")
print("=" * 70)

btc2 = data['BTC'].copy()
btc2['daily_return'] = btc2['Close'].pct_change()
btc2['ema20'] = btc2['Close'].ewm(span=20, adjust=False).mean()

# Long when close > EMA20, cash when close < EMA20
btc2['position_ema'] = 0
btc2.loc[btc2['Close'] > btc2['ema20'], 'position_ema'] = 1

btc2['strat_return_ema'] = btc2['daily_return'] * btc2['position_ema'].shift(1)
btc2['strat_return_ema'] = btc2['strat_return_ema'].fillna(0)

metrics_ema = compute_metrics(btc2['strat_return_ema'].dropna(), name="Strategy 5: 20-Day EMA Trend (BTC)")
print_report(metrics_ema)


# ============================================================
# STRATEGY 6: 3 DAYS DOWN OVERNIGHT ON SPY
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 6: 3 Days Down Overnight (SPY)")
print("=" * 70)

spy6 = data['SPY'].copy()
spy6['daily_return'] = spy6['Close'].pct_change()
spy6['down_day'] = spy6['daily_return'] < 0

# Count consecutive down days
spy6['consec_down'] = 0
count = 0
for i in range(len(spy6)):
    if spy6['down_day'].iloc[i]:
        count += 1
    else:
        count = 0
    spy6.iloc[i, spy6.columns.get_loc('consec_down')] = count

# Overnight return: buy at today's close, sell at tomorrow's open
spy6['overnight_return'] = spy6['Open'].shift(-1) / spy6['Close'] - 1

# Signal: buy at close when 3+ consecutive down days
spy6['signal_3d'] = (spy6['consec_down'] >= 3).astype(int)
spy6['strat_return_3d'] = spy6['overnight_return'] * spy6['signal_3d']
spy6['strat_return_3d'] = spy6['strat_return_3d'].fillna(0)

trades_3d = []
for i in range(len(spy6)):
    if spy6['signal_3d'].iloc[i] == 1 and not pd.isna(spy6['overnight_return'].iloc[i]):
        trades_3d.append({'entry_date': spy6.index[i], 'exit_date': spy6.index[i], 'pnl': spy6['overnight_return'].iloc[i]})

trades_3d_df = pd.DataFrame(trades_3d)
metrics_3d = compute_metrics(spy6['strat_return_3d'].dropna(), trades_3d_df, "Strategy 6: 3 Days Down Overnight (SPY)")
print_report(metrics_3d)


# ============================================================
# BUY & HOLD BENCHMARKS
# ============================================================
print("\n" + "=" * 70)
print("BENCHMARKS: Buy & Hold")
print("=" * 70)

spy_bh = data['SPY']['Close'].pct_change().dropna()
btc_bh = data['BTC']['Close'].pct_change().dropna()

metrics_spy_bh = compute_metrics(spy_bh, name="Benchmark: SPY Buy & Hold")
metrics_btc_bh = compute_metrics(btc_bh, name="Benchmark: BTC Buy & Hold")
print_report(metrics_spy_bh)
print_report(metrics_btc_bh)


# ============================================================
# COMBINED MULTI-STRATEGY PORTFOLIO
# ============================================================
print("\n" + "=" * 70)
print("COMBINED MULTI-STRATEGY PORTFOLIO")
print("=" * 70)

# Align all return series to the same date range
all_strats = {
    'RSI2_SPY': spy['strat_return'],
    'Turnaround_Tue': spy2['strat_return'],
    'Turn_of_Month': spy3['strat_return_tom'],
    'ZScore_BTC': btc['strat_return_zs'],
    'EMA20_BTC': btc2['strat_return_ema'],
    '3DaysDown_ON': spy6['strat_return_3d'],
}

# Create combined DataFrame
combined = pd.DataFrame(all_strats)
combined = combined.fillna(0)

# Equal weight allocation (each strategy gets equal capital)
combined['portfolio'] = combined.mean(axis=1)

metrics_portfolio = compute_metrics(combined['portfolio'].dropna(), name="COMBINED PORTFOLIO (Equal Weight)")
print_report(metrics_portfolio)

# Correlation matrix
print("\n  Strategy Correlation Matrix:")
corr = combined[['RSI2_SPY', 'Turnaround_Tue', 'Turn_of_Month', 'ZScore_BTC', 'EMA20_BTC', '3DaysDown_ON']].corr()
for col in corr.columns:
    vals = [f"{corr.loc[col, c]:.3f}" for c in corr.columns]
    print(f"    {col[:15]:>15}: {' '.join(vals)}")


# ============================================================
# FINAL SUMMARY TABLE
# ============================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY — ALL STRATEGIES")
print("=" * 70)

all_metrics = [metrics_rsi2, metrics_tt, metrics_tom, metrics_zs, metrics_ema, metrics_3d, metrics_portfolio, metrics_spy_bh, metrics_btc_bh]

print(f"\n{'Strategy':<40} {'CAGR':>8} {'MaxDD':>8} {'Sharpe':>8} {'WinRate':>8} {'MonthWR':>8} {'Trades':>8}")
print("─" * 98)
for m in all_metrics:
    print(f"{m['name']:<40} {m['cagr']:>8} {m['max_drawdown']:>8} {m['sharpe_ratio']:>8} {m['win_rate']:>8} {m['monthly_win_rate']:>8} {m['n_trades']:>8}")


# ============================================================
# SAVE RESULTS TO JSON
# ============================================================
results_dir = os.path.dirname(os.path.abspath(__file__))
results = {}
for m in all_metrics:
    clean = {k: v for k, v in m.items() if k not in ['equity', 'returns']}
    results[m['name']] = clean

with open(os.path.join(results_dir, 'backtest_results.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"\n✅ Results saved to backtesting/backtest_results.json")
print("=" * 70)
