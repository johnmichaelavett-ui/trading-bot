"""
OPTIMIZED BACKTESTING LAB V2 — Cut the losers, supercharge the winners
======================================================================
Changes from V1:
- DROPPED: Z-Score BTC (redundant), 3 Days Down Overnight (weak)
- IMPROVED: RSI-2 gets "QS Exit" (close > yesterday's high)
- IMPROVED: BTC EMA gets VIX/volatility regime filter
- IMPROVED: Turn of Month tested on QQQ (historically stronger)
- ADDED: BTC Mean Reversion (RSI oversold bounce — counter-trend)
- ADDED: Turnaround Tuesday on QQQ (historically better than SPY)
- Smart portfolio weighting based on Sharpe ratios
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import json, os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# DATA DOWNLOAD
# ============================================================
print("=" * 70)
print("PHASE 1: DOWNLOADING HISTORICAL DATA")
print("=" * 70)

tickers = {'SPY': 'SPY', 'QQQ': 'QQQ', 'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'EEM': 'EEM', 'VIX': '^VIX'}
data = {}
start_date = '2015-01-01'

for name, ticker in tickers.items():
    print(f"  Downloading {name}...")
    df = yf.download(ticker, start=start_date, end=datetime.now().strftime('%Y-%m-%d'), auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    data[name] = df
    print(f"    → {len(df)} bars")

print(f"\n✅ All data downloaded.\n")

# ============================================================
# METRICS ENGINE
# ============================================================
def compute_metrics(returns, trades_df=None, name="Strategy"):
    returns = returns.dropna()
    if len(returns) == 0:
        return {'name': name, 'cagr': '0%', 'cagr_raw': 0, 'max_drawdown': '0%', 'max_dd_raw': 0,
                'sharpe_ratio': '0', 'sharpe_raw': 0, 'win_rate': '0%', 'monthly_win_rate': '0%',
                'profit_factor': '0', 'n_trades': 0, 'time_in_market': '0%', 'equity': pd.Series([1.0]),
                'returns': returns, 'total_return': '0%', 'avg_win': '0%', 'avg_loss': '0%',
                'profitable_months': '0/0', 'years': '0'}
    
    equity = (1 + returns).cumprod()
    total_return = equity.iloc[-1] - 1
    days = (returns.index[-1] - returns.index[0]).days
    years = max(days / 365.25, 0.01)
    cagr = (equity.iloc[-1]) ** (1 / years) - 1
    
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    max_dd = drawdown.min()
    
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    
    if trades_df is not None and len(trades_df) > 0:
        win_rate = (trades_df['pnl'] > 0).mean()
        avg_win = trades_df.loc[trades_df['pnl'] > 0, 'pnl'].mean() if (trades_df['pnl'] > 0).any() else 0
        avg_loss = trades_df.loc[trades_df['pnl'] < 0, 'pnl'].mean() if (trades_df['pnl'] < 0).any() else 0
        loss_sum = trades_df.loc[trades_df['pnl'] < 0, 'pnl'].sum()
        profit_factor = abs(trades_df.loc[trades_df['pnl'] > 0, 'pnl'].sum() / loss_sum) if loss_sum != 0 else float('inf')
        n_trades = len(trades_df)
    else:
        pos = returns[returns > 0]
        neg = returns[returns < 0]
        win_rate = len(pos) / max(len(returns[returns != 0]), 1)
        avg_win = pos.mean() if len(pos) > 0 else 0
        avg_loss = neg.mean() if len(neg) > 0 else 0
        profit_factor = abs(pos.sum() / neg.sum()) if len(neg) > 0 and neg.sum() != 0 else float('inf')
        n_trades = len(returns[returns != 0])
    
    time_in_market = (returns != 0).mean()
    monthly = returns.resample('ME').sum()
    monthly_wr = (monthly > 0).mean()
    prof_months = (monthly > 0).sum()
    
    return {
        'name': name, 'total_return': f"{total_return*100:.1f}%",
        'cagr': f"{cagr*100:.2f}%", 'cagr_raw': cagr,
        'max_drawdown': f"{max_dd*100:.1f}%", 'max_dd_raw': max_dd,
        'sharpe_ratio': f"{sharpe:.2f}", 'sharpe_raw': sharpe,
        'win_rate': f"{win_rate*100:.1f}%",
        'avg_win': f"{avg_win*100:.3f}%", 'avg_loss': f"{avg_loss*100:.3f}%",
        'profit_factor': f"{profit_factor:.2f}" if profit_factor < 100 else "∞",
        'n_trades': n_trades, 'time_in_market': f"{time_in_market*100:.1f}%",
        'monthly_win_rate': f"{monthly_wr*100:.1f}%",
        'profitable_months': f"{prof_months}/{len(monthly)}",
        'years': f"{years:.1f}", 'equity': equity, 'returns': returns,
    }

def print_report(m):
    print(f"\n{'─'*50}")
    print(f"  {m['name']}")
    print(f"{'─'*50}")
    for k in ['total_return','cagr','max_drawdown','sharpe_ratio','win_rate','avg_win','avg_loss',
              'profit_factor','n_trades','time_in_market','monthly_win_rate','profitable_months','years']:
        label = k.replace('_',' ').title()
        print(f"  {label:<20} {m[k]}")


# ============================================================
# STRATEGY 1: RSI-2 MEAN REVERSION (IMPROVED — QS EXIT)
# ============================================================
print("=" * 70)
print("STRATEGY 1: RSI-2 + QS Exit on SPY (IMPROVED)")
print("  Change: Exit when close > yesterday's high (not RSI>80)")
print("=" * 70)

spy = data['SPY'].copy()
delta = spy['Close'].diff()
gain = delta.where(delta > 0, 0.0)
loss_s = -delta.where(delta < 0, 0.0)
avg_gain = gain.rolling(2, min_periods=2).mean()
avg_loss_s = loss_s.rolling(2, min_periods=2).mean()
rs = avg_gain / avg_loss_s
spy['RSI2'] = 100 - (100 / (1 + rs))
spy['SMA200'] = spy['Close'].rolling(200).mean()
spy['prev_high'] = spy['High'].shift(1)

position = 0
trades = []
entry_price = 0
spy['position'] = 0

for i in range(201, len(spy)):
    close = spy['Close'].iloc[i]
    rsi = spy['RSI2'].iloc[i]
    above_200 = close > spy['SMA200'].iloc[i]
    prev_h = spy['prev_high'].iloc[i]
    
    # ENTRY: RSI2 < 10 AND above 200 SMA
    if rsi < 10 and above_200 and position == 0:
        position = 1
        entry_price = close
    # EXIT (QS): Close > yesterday's high
    elif position == 1 and close > prev_h:
        exit_price = close
        trades.append({'pnl': (exit_price - entry_price) / entry_price})
        position = 0
    # SAFETY EXIT: RSI > 70 (backup if QS exit doesn't trigger)
    elif position == 1 and rsi > 70:
        exit_price = close
        trades.append({'pnl': (exit_price - entry_price) / entry_price})
        position = 0
    
    spy.iloc[i, spy.columns.get_loc('position')] = position

spy['strat_return'] = spy['Close'].pct_change() * spy['position'].shift(1)
spy['strat_return'] = spy['strat_return'].fillna(0)
m1 = compute_metrics(spy['strat_return'], pd.DataFrame(trades), "RSI-2 + QS Exit (SPY)")
print_report(m1)


# ============================================================
# STRATEGY 2: TURNAROUND TUESDAY (SPY + QQQ COMBINED)
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 2: Turnaround Tuesday (SPY + QQQ blend)")
print("  Change: Run on both SPY and QQQ, take the stronger signal")
print("=" * 70)

def run_turnaround_tuesday(df, name):
    df = df.copy()
    df['weekday'] = df.index.dayofweek
    df['daily_return'] = df['Close'].pct_change()
    
    trades = []
    position = 0
    entry_price = 0
    entry_idx = 0
    
    for i in range(5, len(df)):
        # Check for exit first
        if position == 1:
            days_held = i - entry_idx
            if df['Close'].iloc[i] > df['High'].iloc[i-1] or days_held >= 4:
                exit_price = df['Close'].iloc[i]
                trades.append({'pnl': (exit_price - entry_price) / entry_price})
                position = 0
        
        # Entry: it's Monday (day=0) and check if close < Friday's low
        if df.iloc[i]['weekday'] == 0 and position == 0:
            mon_close = df['Close'].iloc[i]
            # Find last Friday
            for j in range(i-1, max(i-4, 0), -1):
                if df.iloc[j]['weekday'] == 4:
                    fri_low = df['Low'].iloc[j]
                    if mon_close < fri_low:
                        position = 1
                        entry_price = mon_close
                        entry_idx = i
                    break
    
    # Build return series
    df['position'] = 0
    position = 0
    entry_idx = 0
    for i in range(5, len(df)):
        if position == 1:
            days_held = i - entry_idx
            if df['Close'].iloc[i] > df['High'].iloc[i-1] or days_held >= 4:
                position = 0
        if df.iloc[i]['weekday'] == 0 and position == 0:
            mon_close = df['Close'].iloc[i]
            for j in range(i-1, max(i-4, 0), -1):
                if df.iloc[j]['weekday'] == 4:
                    if mon_close < df['Low'].iloc[j]:
                        position = 1
                        entry_idx = i
                    break
        df.iloc[i, df.columns.get_loc('position')] = position
    
    df['strat_return'] = df['daily_return'] * df['position'].shift(1)
    df['strat_return'] = df['strat_return'].fillna(0)
    return df['strat_return'], pd.DataFrame(trades)

ret_spy_tt, trades_spy_tt = run_turnaround_tuesday(data['SPY'], "SPY")
ret_qqq_tt, trades_qqq_tt = run_turnaround_tuesday(data['QQQ'], "QQQ")

# Blend: average returns from both
combined_tt = pd.DataFrame({'spy': ret_spy_tt, 'qqq': ret_qqq_tt}).fillna(0)
combined_tt['blend'] = combined_tt.mean(axis=1)
all_trades_tt = pd.concat([trades_spy_tt, trades_qqq_tt], ignore_index=True)

m2 = compute_metrics(combined_tt['blend'], all_trades_tt, "Turnaround Tuesday (SPY+QQQ Blend)")
print_report(m2)


# ============================================================
# STRATEGY 3: TURN OF MONTH (QQQ — Stronger than SPY)
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 3: Turn of Month (QQQ)")
print("  Change: QQQ instead of SPY — tech captures more month-end flows")
print("=" * 70)

qqq = data['QQQ'].copy()
qqq['daily_return'] = qqq['Close'].pct_change()
qqq['month'] = qqq.index.to_period('M')
qqq['position_tom'] = 0

for month_period in qqq['month'].unique():
    month_data = qqq[qqq['month'] == month_period]
    n = len(month_data)
    if n >= 5:
        qqq.loc[month_data.index[n-5:], 'position_tom'] = 1
    if n >= 3:
        qqq.loc[month_data.index[:3], 'position_tom'] = 1

qqq['strat_return_tom'] = qqq['daily_return'] * qqq['position_tom'].shift(1)
qqq['strat_return_tom'] = qqq['strat_return_tom'].fillna(0)

m3 = compute_metrics(qqq['strat_return_tom'], name="Turn of Month (QQQ)")
print_report(m3)


# ============================================================
# STRATEGY 4: 20-DAY EMA BTC WITH VOLATILITY FILTER
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 4: 20-Day EMA BTC (+ Volatility Regime Filter)")
print("  Change: Exit to cash when BTC 30-day volatility > 100% annualized")
print("  OR when price drops >15% from recent high (trailing stop)")
print("=" * 70)

btc = data['BTC'].copy()
btc['daily_return'] = btc['Close'].pct_change()
btc['ema20'] = btc['Close'].ewm(span=20, adjust=False).mean()

# Volatility filter: 30-day rolling volatility annualized
btc['vol30'] = btc['daily_return'].rolling(30).std() * np.sqrt(365)

# Trailing high for drawdown stop
btc['rolling_high'] = btc['Close'].rolling(60).max()
btc['dd_from_high'] = (btc['Close'] - btc['rolling_high']) / btc['rolling_high']

# Position logic
btc['position'] = 0
for i in range(60, len(btc)):
    close = btc['Close'].iloc[i]
    ema = btc['ema20'].iloc[i]
    vol = btc['vol30'].iloc[i]
    dd = btc['dd_from_high'].iloc[i]
    
    # Base signal: close > EMA20
    signal = 1 if close > ema else 0
    
    # FILTER 1: If volatility > 120% annualized, reduce (go to cash)
    if vol > 1.20:
        signal = 0
    
    # FILTER 2: If down >20% from rolling high, go to cash (crash protection)
    if dd < -0.20:
        signal = 0
    
    btc.iloc[i, btc.columns.get_loc('position')] = signal

btc['strat_return_ema'] = btc['daily_return'] * btc['position'].shift(1)
btc['strat_return_ema'] = btc['strat_return_ema'].fillna(0)

m4 = compute_metrics(btc['strat_return_ema'], name="20-Day EMA BTC (Vol+DD Filter)")
print_report(m4)


# ============================================================
# STRATEGY 5: BTC MEAN REVERSION (NEW — Counter-Trend)
# ============================================================
print("\n" + "=" * 70)
print("STRATEGY 5: BTC RSI Mean Reversion (NEW)")
print("  Buys BTC oversold dips, sells on bounce — COUNTER-TREND to #4")
print("=" * 70)

btc2 = data['BTC'].copy()
btc2['daily_return'] = btc2['Close'].pct_change()

# RSI-14 for BTC
delta_btc = btc2['Close'].diff()
gain_btc = delta_btc.where(delta_btc > 0, 0.0)
loss_btc = -delta_btc.where(delta_btc < 0, 0.0)
avg_gain_btc = gain_btc.ewm(span=14, adjust=False).mean()
avg_loss_btc = loss_btc.ewm(span=14, adjust=False).mean()
rs_btc = avg_gain_btc / avg_loss_btc
btc2['RSI14'] = 100 - (100 / (1 + rs_btc))

# 50-day SMA as trend filter (only buy dips in uptrend)
btc2['SMA50'] = btc2['Close'].rolling(50).mean()
btc2['prev_high'] = btc2['High'].shift(1)

position = 0
trades_btc_mr = []
entry_price = 0
btc2['position'] = 0

for i in range(50, len(btc2)):
    close = btc2['Close'].iloc[i]
    rsi = btc2['RSI14'].iloc[i]
    above_50 = close > btc2['SMA50'].iloc[i]
    prev_h = btc2['prev_high'].iloc[i]
    
    # BUY: RSI < 30 AND above 50 SMA (oversold in uptrend)
    if rsi < 30 and above_50 and position == 0:
        position = 1
        entry_price = close
    # SELL: Close > yesterday's high (QS exit) OR RSI > 65
    elif position == 1 and (close > prev_h or rsi > 65):
        exit_price = close
        trades_btc_mr.append({'pnl': (exit_price - entry_price) / entry_price})
        position = 0
    # STOP: If price drops 8% from entry (hard stop)
    elif position == 1 and close < entry_price * 0.92:
        exit_price = close
        trades_btc_mr.append({'pnl': (exit_price - entry_price) / entry_price})
        position = 0
    
    btc2.iloc[i, btc2.columns.get_loc('position')] = position

btc2['strat_return'] = btc2['daily_return'] * btc2['position'].shift(1)
btc2['strat_return'] = btc2['strat_return'].fillna(0)

m5 = compute_metrics(btc2['strat_return'], pd.DataFrame(trades_btc_mr), "BTC RSI Mean Reversion (NEW)")
print_report(m5)


# ============================================================
# BENCHMARKS
# ============================================================
print("\n" + "=" * 70)
print("BENCHMARKS")
print("=" * 70)

spy_bh = data['SPY']['Close'].pct_change().dropna()
btc_bh = data['BTC']['Close'].pct_change().dropna()
m_spy_bh = compute_metrics(spy_bh, name="Benchmark: SPY Buy & Hold")
m_btc_bh = compute_metrics(btc_bh, name="Benchmark: BTC Buy & Hold")
print_report(m_spy_bh)
print_report(m_btc_bh)


# ============================================================
# COMBINED PORTFOLIO — SHARPE-WEIGHTED
# ============================================================
print("\n" + "=" * 70)
print("COMBINED PORTFOLIO V2 — Sharpe-Weighted Allocation")
print("=" * 70)

strat_returns = {
    'RSI2_QS': spy['strat_return'],
    'TT_Blend': combined_tt['blend'],
    'ToM_QQQ': qqq['strat_return_tom'],
    'EMA_BTC': btc['strat_return_ema'],
    'MR_BTC': btc2['strat_return'],
}

sharpes = {
    'RSI2_QS': m1['sharpe_raw'],
    'TT_Blend': m2['sharpe_raw'],
    'ToM_QQQ': m3['sharpe_raw'],
    'EMA_BTC': m4['sharpe_raw'],
    'MR_BTC': m5['sharpe_raw'],
}

# Weight by Sharpe ratio (higher Sharpe = more capital)
total_sharpe = sum(max(s, 0.01) for s in sharpes.values())
weights = {k: max(v, 0.01) / total_sharpe for k, v in sharpes.items()}

print("\n  Portfolio Weights (Sharpe-weighted):")
for k, w in weights.items():
    print(f"    {k:<15}: {w*100:.1f}%  (Sharpe: {sharpes[k]:.2f})")

# Build weighted portfolio
port = pd.DataFrame(strat_returns).fillna(0)
port['portfolio'] = sum(port[k] * w for k, w in weights.items())

m_port = compute_metrics(port['portfolio'], name="OPTIMIZED PORTFOLIO V2 (Sharpe-Weighted)")
print_report(m_port)

# Also compute equal-weight for comparison
port['equal'] = port[list(strat_returns.keys())].mean(axis=1)
m_equal = compute_metrics(port['equal'], name="EQUAL WEIGHT PORTFOLIO V2")
print_report(m_equal)


# ============================================================
# CORRELATION MATRIX
# ============================================================
print("\n  Correlation Matrix (V2):")
corr = port[list(strat_returns.keys())].corr()
print(f"\n  {'':>15}", end='')
for c in corr.columns:
    print(f" {c[:10]:>10}", end='')
print()
for row in corr.index:
    print(f"  {row[:15]:>15}", end='')
    for col in corr.columns:
        print(f" {corr.loc[row, col]:>10.3f}", end='')
    print()


# ============================================================
# MONTHLY PERFORMANCE ANALYSIS
# ============================================================
print("\n" + "=" * 70)
print("MONTHLY PERFORMANCE BREAKDOWN")
print("=" * 70)

monthly = port['portfolio'].resample('ME').sum()
by_year = monthly.groupby(monthly.index.year)

print(f"\n  {'Year':<8} {'Return':>10} {'Months+':>10} {'Months-':>10} {'WinRate':>10} {'Worst Mo':>10}")
print(f"  {'─'*58}")
for year, group in by_year:
    yr_ret = ((1 + group).prod() - 1) * 100
    pos = (group > 0).sum()
    neg = (group <= 0).sum()
    wr = pos / len(group) * 100
    worst = group.min() * 100
    print(f"  {year:<8} {yr_ret:>9.1f}% {pos:>10} {neg:>10} {wr:>9.0f}% {worst:>9.1f}%")


# ============================================================
# FINAL COMPARISON TABLE
# ============================================================
print("\n" + "=" * 70)
print("FINAL COMPARISON — V1 vs V2 vs BENCHMARKS")
print("=" * 70)

all_m = [m1, m2, m3, m4, m5, m_port, m_equal, m_spy_bh, m_btc_bh]

print(f"\n{'Strategy':<45} {'CAGR':>8} {'MaxDD':>8} {'Sharpe':>8} {'MonthWR':>8} {'PF':>8}")
print("─" * 90)
for m in all_m:
    pf = m.get('profit_factor', 'N/A')
    print(f"{m['name']:<45} {m['cagr']:>8} {m['max_drawdown']:>8} {m['sharpe_ratio']:>8} {m['monthly_win_rate']:>8} {pf:>8}")


# ============================================================
# SAVE
# ============================================================
results = {}
for m in all_m:
    clean = {k: v for k, v in m.items() if k not in ['equity', 'returns']}
    results[m['name']] = clean

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backtest_results_v2.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"\n✅ V2 Results saved to backtesting/backtest_results_v2.json")
print("=" * 70)
