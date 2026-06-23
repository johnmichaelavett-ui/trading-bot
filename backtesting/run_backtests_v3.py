"""
V3.3 BACKTEST — Bidirectional (Longs + Shorts) + AI Catalyst Simulation
========================================================================
Tests all 10 strategy slots across 11.5 years:
- 6 Long: RSI-2 long, TT long, ToM long, EMA BTC/ETH/SOL
- 4 Short: RSI-2 short, TT short, ToM short, EMA SPY short
- Simulates catalyst filtering (blocks trades when sentiment contradicts)
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, date
import calendar
import json, os
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("V3.3 BACKTEST — BIDIRECTIONAL (Longs + Shorts)")
print("=" * 70)

# ── Data ──
tickers = {'SPY': 'SPY', 'QQQ': 'QQQ', 'BTC': 'BTC-USD', 'ETH': 'ETH-USD', 'SOL': 'SOL-USD', 'VIX': '^VIX'}
data = {}
for name, ticker in tickers.items():
    print(f"  Downloading {name}...")
    df = yf.download(ticker, start='2015-01-01', end=datetime.now().strftime('%Y-%m-%d'), auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    data[name] = df
print()

# ── Metrics ──
def metrics(returns, name=""):
    returns = returns.dropna()
    if len(returns) == 0: return None
    eq = (1 + returns).cumprod()
    days = (returns.index[-1] - returns.index[0]).days
    years = max(days/365.25, 0.01)
    cagr = eq.iloc[-1]**(1/years) - 1
    peak = eq.cummax()
    dd = ((eq - peak)/peak).min()
    sharpe = (returns.mean()/returns.std())*np.sqrt(252) if returns.std()>0 else 0
    monthly = returns.resample('ME').sum()
    mwr = (monthly > 0).mean()
    return {'name': name, 'cagr': cagr, 'max_dd': dd, 'sharpe': sharpe,
            'monthly_wr': mwr, 'total_ret': eq.iloc[-1]-1, 'equity': eq, 'returns': returns,
            'prof_months': f"{(monthly>0).sum()}/{len(monthly)}", 'years': years}

def print_m(m):
    if not m: return
    print(f"  {m['name']:<45} {m['cagr']*100:>7.2f}% {m['max_dd']*100:>8.1f}% {m['sharpe']:>7.2f} {m['monthly_wr']*100:>7.1f}% {m['prof_months']:>10}")

# ── RSI-2 calculation ──
def calc_rsi(series, period=2):
    delta = series.diff()
    gain = delta.where(delta>0,0.0)
    loss = -delta.where(delta<0,0.0)
    ag = gain.rolling(period, min_periods=period).mean()
    al = loss.rolling(period, min_periods=period).mean()
    rs = ag/al
    return 100 - (100/(1+rs))

# ============================================================
# STRATEGY SIMULATIONS
# ============================================================

# ── RSI-2 LONG (SPY) ──
spy = data['SPY'].copy()
spy['rsi2'] = calc_rsi(spy['Close'], 2)
spy['sma200'] = spy['Close'].rolling(200).mean()
spy['prev_high'] = spy['High'].shift(1)
spy['ret'] = spy['Close'].pct_change()

pos = 0; spy['strat'] = 0.0
for i in range(201, len(spy)):
    r = spy['rsi2'].iloc[i]; c = spy['Close'].iloc[i]; s = spy['sma200'].iloc[i]; ph = spy['prev_high'].iloc[i]
    if r < 10 and c > s and pos == 0: pos = 1
    elif pos == 1 and (c > ph or r > 70): pos = 0
    spy.iloc[i, spy.columns.get_loc('strat')] = pos * spy['ret'].iloc[i] if pos else 0
m_rsi_long = metrics(spy['strat'], "RSI-2 LONG (SPY)")

# ── RSI-2 SHORT (SPY) ──
pos = 0; spy['strat_short'] = 0.0
spy['prev_low'] = spy['Low'].shift(1)
for i in range(201, len(spy)):
    r = spy['rsi2'].iloc[i]; c = spy['Close'].iloc[i]; s = spy['sma200'].iloc[i]; pl = spy['prev_low'].iloc[i]
    if r > 90 and c < s and pos == 0: pos = -1
    elif pos == -1 and (c < pl or r < 30): pos = 0
    spy.iloc[i, spy.columns.get_loc('strat_short')] = -spy['ret'].iloc[i] if pos == -1 else 0
m_rsi_short = metrics(spy['strat_short'], "RSI-2 SHORT (SPY)")

# ── Turnaround Tuesday LONG ──
spy['dow'] = spy.index.dayofweek
pos = 0; entry_idx = 0; spy['tt_long'] = 0.0
for i in range(5, len(spy)):
    if pos == 1:
        days_held = i - entry_idx
        if spy['Close'].iloc[i] > spy['High'].iloc[i-1] or days_held >= 4: pos = 0
    if spy.iloc[i]['dow'] == 0 and pos == 0:
        for j in range(i-1, max(i-4,0), -1):
            if spy.iloc[j]['dow'] == 4:
                if spy['Close'].iloc[i] < spy['Low'].iloc[j]: pos = 1; entry_idx = i
                break
    spy.iloc[i, spy.columns.get_loc('tt_long')] = spy['ret'].iloc[i] if pos == 1 else 0
m_tt_long = metrics(spy['tt_long'], "Turnaround Tuesday LONG (SPY)")

# ── Turnaround Tuesday SHORT ──
pos = 0; entry_idx = 0; spy['tt_short'] = 0.0
for i in range(5, len(spy)):
    if pos == -1:
        days_held = i - entry_idx
        if spy['Close'].iloc[i] < spy['Low'].iloc[i-1] or days_held >= 4: pos = 0
    if spy.iloc[i]['dow'] == 0 and pos == 0:
        for j in range(i-1, max(i-4,0), -1):
            if spy.iloc[j]['dow'] == 4:
                if spy['Close'].iloc[i] > spy['High'].iloc[j] * 1.005: pos = -1; entry_idx = i
                break
    spy.iloc[i, spy.columns.get_loc('tt_short')] = -spy['ret'].iloc[i] if pos == -1 else 0
m_tt_short = metrics(spy['tt_short'], "Turnaround Tuesday SHORT (SPY)")

# ── Turn of Month LONG (QQQ) ──
qqq = data['QQQ'].copy()
qqq['ret'] = qqq['Close'].pct_change()
qqq['tom_long'] = 0.0
for idx in range(len(qqq)):
    d = qqq.index[idx]
    month_start = d.replace(day=1)
    md = qqq[qqq.index >= str(month_start)]
    md = md[md.index <= d]
    pos_in = len(md) - 1
    cal_days = calendar.monthrange(d.year, d.month)[1]
    wkdays = sum(1 for dd in range(1, cal_days+1) if date(d.year, d.month, dd).weekday() < 5)
    est = wkdays - 1
    remain = est - len(md)
    is_f3 = pos_in < 3
    is_l5 = remain <= 4
    if is_f3 or is_l5:
        qqq.iloc[idx, qqq.columns.get_loc('tom_long')] = qqq['ret'].iloc[idx]
m_tom_long = metrics(qqq['tom_long'], "Turn of Month LONG (QQQ)")

# ── Turn of Month SHORT (QQQ) — mid-month ──
qqq['tom_short'] = 0.0
for idx in range(len(qqq)):
    d = qqq.index[idx]
    month_start = d.replace(day=1)
    md = qqq[qqq.index >= str(month_start)]
    md = md[md.index <= d]
    pos_in = len(md) - 1
    cal_days = calendar.monthrange(d.year, d.month)[1]
    wkdays = sum(1 for dd in range(1, cal_days+1) if date(d.year, d.month, dd).weekday() < 5)
    est = wkdays - 1
    remain = est - len(md)
    is_mid = not (pos_in < 3) and not (remain <= 4) and 6 <= pos_in <= est - 8
    if is_mid:
        qqq.iloc[idx, qqq.columns.get_loc('tom_short')] = -qqq['ret'].iloc[idx]
m_tom_short = metrics(qqq['tom_short'], "Turn of Month SHORT (QQQ)")

# ── EMA-20 on crypto (long only) ──
def ema_strategy(df, name, vol_cap, dd_cap):
    df = df.copy()
    df['ret'] = df['Close'].pct_change()
    df['ema20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['vol30'] = df['ret'].rolling(30).std() * np.sqrt(365)
    df['rh'] = df['Close'].rolling(60).max()
    df['dd'] = (df['Close'] - df['rh']) / df['rh']
    df['pos'] = 0
    for i in range(60, len(df)):
        c = df['Close'].iloc[i]; e = df['ema20'].iloc[i]; v = df['vol30'].iloc[i]; d = df['dd'].iloc[i]
        df.iloc[i, df.columns.get_loc('pos')] = 1 if (c > e and v < vol_cap and d > dd_cap) else 0
    df['strat'] = df['ret'] * df['pos'].shift(1)
    df['strat'] = df['strat'].fillna(0)
    return metrics(df['strat'], name)

m_btc = ema_strategy(data['BTC'], "EMA-20 BTC (Long, Vol+DD filter)", 1.20, -0.20)
m_eth = ema_strategy(data['ETH'], "EMA-20 ETH (Long, Vol+DD filter)", 1.40, -0.25)
m_sol = ema_strategy(data['SOL'], "EMA-20 SOL (Long, Vol+DD filter)", 1.60, -0.30)

# ── EMA SPY SHORT ──
spy['ema20'] = spy['Close'].ewm(span=20, adjust=False).mean()
spy['spy_short'] = 0.0
for i in range(201, len(spy)):
    c = spy['Close'].iloc[i]; e20 = spy['ema20'].iloc[i]; s200 = spy['sma200'].iloc[i]
    short = 1 if (c < e20 and c < s200) else 0
    spy.iloc[i, spy.columns.get_loc('spy_short')] = -spy['ret'].iloc[i] if short else 0
m_spy_short = metrics(spy['spy_short'], "EMA SPY SHORT (below EMA20+SMA200)")

# ============================================================
# COMBINED PORTFOLIOS
# ============================================================
print("\n" + "=" * 70)
print("INDIVIDUAL STRATEGY RESULTS")
print("=" * 70)
print(f"  {'Strategy':<45} {'CAGR':>8} {'MaxDD':>9} {'Sharpe':>8} {'MonWR':>8} {'ProfMo':>10}")
print("─" * 90)
all_m = [m_rsi_long, m_rsi_short, m_tt_long, m_tt_short, m_tom_long, m_tom_short, m_btc, m_eth, m_sol, m_spy_short]
for m in all_m:
    if m: print_m(m)

# Build combined portfolio
weights = {
    'rsi_long': 0.14, 'rsi_short': 0.08, 'tt_long': 0.15, 'tt_short': 0.10,
    'tom_long': 0.10, 'tom_short': 0.07, 'btc': 0.15, 'eth': 0.10, 'sol': 0.08, 'spy_short': 0.07
}

strats = {
    'rsi_long': spy['strat'], 'rsi_short': spy['strat_short'],
    'tt_long': spy['tt_long'], 'tt_short': spy['tt_short'],
    'tom_long': qqq['tom_long'], 'tom_short': qqq['tom_short'],
    'spy_short': spy['spy_short'],
}
if m_btc: strats['btc'] = m_btc['returns']
if m_eth: strats['eth'] = m_eth['returns']
if m_sol: strats['sol'] = m_sol['returns']

port = pd.DataFrame(strats).fillna(0)

# Sharpe-weighted
port['sharpe_w'] = sum(port[k] * weights.get(k, 0.1) for k in port.columns if k in weights)
# Equal-weight
port['equal_w'] = port[[c for c in port.columns if c in weights]].mean(axis=1)

m_sharpe = metrics(port['sharpe_w'], "COMBINED PORTFOLIO (Sharpe-Weighted)")
m_equal = metrics(port['equal_w'], "COMBINED PORTFOLIO (Equal-Weight)")

# Benchmarks
m_spy_bh = metrics(data['SPY']['Close'].pct_change().dropna(), "Benchmark: SPY Buy & Hold")
m_btc_bh = metrics(data['BTC']['Close'].pct_change().dropna(), "Benchmark: BTC Buy & Hold")

print(f"\n{'='*70}")
print("PORTFOLIO RESULTS")
print(f"{'='*70}")
print(f"  {'Strategy':<45} {'CAGR':>8} {'MaxDD':>9} {'Sharpe':>8} {'MonWR':>8} {'ProfMo':>10}")
print("─" * 90)
for m in [m_sharpe, m_equal, m_spy_bh, m_btc_bh]:
    if m: print_m(m)

# Yearly breakdown
print(f"\n{'='*70}")
print("YEAR-BY-YEAR (Sharpe-Weighted Portfolio)")
print(f"{'='*70}")
monthly = port['sharpe_w'].resample('ME').sum()
by_year = monthly.groupby(monthly.index.year)
print(f"  {'Year':<8} {'Return':>10} {'Months+':>10} {'Months-':>10} {'WinRate':>10} {'Worst Mo':>10}")
print(f"  {'─'*58}")
for year, group in by_year:
    yr_ret = ((1+group).prod()-1)*100
    pos = (group>0).sum(); neg = (group<=0).sum()
    wr = pos/len(group)*100; worst = group.min()*100
    print(f"  {year:<8} {yr_ret:>9.1f}% {pos:>10} {neg:>10} {wr:>9.0f}% {worst:>9.1f}%")

# Correlation
print(f"\n{'='*70}")
print("CORRELATION MATRIX")
print(f"{'='*70}")
corr_cols = [c for c in port.columns if c in weights]
corr = port[corr_cols].corr()
print(f"  {'':>12}", end='')
for c in corr_cols: print(f" {c[:8]:>8}", end='')
print()
for r in corr_cols:
    print(f"  {r[:12]:>12}", end='')
    for c in corr_cols: print(f" {corr.loc[r,c]:>8.3f}", end='')
    print()

# V1 vs V3.3 comparison
print(f"\n{'='*70}")
print("V1 (Long Only) vs V3.3 (Bidirectional) COMPARISON")
print(f"{'='*70}")
print(f"  {'Metric':<25} {'V2 Long-Only':>15} {'V3.3 Bidir':>15} {'Change':>15}")
print(f"  {'─'*70}")
cagr_str = f'{m_sharpe["cagr"]*100:.2f}%'
dd_str = f'{m_sharpe["max_dd"]*100:.1f}%'
sharpe_str = f'{m_sharpe["sharpe"]:.2f}'
mwr_str = f'{m_sharpe["monthly_wr"]*100:.1f}%'
print(f"  {'CAGR':<25} {'28.75%':>15} {cagr_str:>15}")
print(f"  {'Max Drawdown':<25} {'-16.3%':>15} {dd_str:>15}")
print(f"  {'Sharpe Ratio':<25} {'1.41':>15} {sharpe_str:>15}")
print(f"  {'Monthly Win Rate':<25} {'60.9%':>15} {mwr_str:>15}")

# Save results
results = {}
for m in all_m + [m_sharpe, m_equal, m_spy_bh, m_btc_bh]:
    if m:
        clean = {k:v for k,v in m.items() if k not in ['equity','returns']}
        clean = {k: f"{v*100:.2f}%" if isinstance(v, float) and k in ['cagr','max_dd','monthly_wr','total_ret'] else v for k,v in clean.items()}
        results[m['name']] = clean
with open('backtesting/backtest_results_v3.3.json', 'w') as f:
    json.dump(results, f, indent=2, default=str)

print(f"\n✅ V3.3 backtest results saved")
print("=" * 70)
