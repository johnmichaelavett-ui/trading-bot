"""
V3.3 ENGINE — BIDIRECTIONAL (Longs + Shorts)
=============================================
Changes from V3.2:
 - Stocks: Full long AND short on SPY/QQQ
 - Crypto: Long or cash (Alpaca doesn't support crypto shorting on spot)
 - New short strategies: RSI-2 overbought short, Turnaround Tuesday inverse, 
   Turn of Month inverse (short mid-month), EMA short on stocks
 - Signal system now returns 'long', 'short', 'exit_long', 'exit_short', 'hold'
"""

import os, json, logging, calendar
import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from dataclasses import dataclass, field
from typing import Dict, List
from enum import Enum


@dataclass 
class Config:
    initial_capital: float = 100_000.0
    min_trade_size: float = 500.0
    max_trade_size: float = 10_000.0
    max_risk_per_trade: float = 0.02
    max_daily_loss: float = 0.03
    max_portfolio_exposure: float = 0.40     # Increased for bidirectional (longs + shorts)
    max_drawdown_rehab: float = 0.10
    
    weights: Dict[str, float] = field(default_factory=lambda: {
        # Long strategies
        'rsi2_long': 0.10, 'tt_long': 0.15, 'tom_long': 0.10,
        'ema_btc': 0.15, 'ema_eth': 0.10, 'ema_sol': 0.08,
        # Short strategies  
        'rsi2_short': 0.08, 'tt_short': 0.10, 'tom_short': 0.07,
        'ema_spy_short': 0.07,
    })
    
    vix_crisis: float = 30.0
    vix_cautious: float = 25.0
    btc_vol_max: float = 1.20
    base_dir: str = "C:/Users/SHOCK/trading-bot"
    log_dir: str = "C:/Users/SHOCK/trading-bot/logs"


class MarketRegime(Enum):
    BULL = "bull"
    NORMAL = "normal"  
    CAUTIOUS = "cautious"
    CRISIS = "crisis"


class TradeLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        self.trades: List[Dict] = []
        self._load()
    
    def _load(self):
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, 'r') as f:
                    self.trades = json.load(f)
            except: self.trades = []
    
    def _save(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, 'w') as f:
            json.dump(self.trades, f, indent=2, default=str)
    
    def log_trade(self, trade: Dict):
        trade['logged_at'] = datetime.now().isoformat()
        trade['trade_id'] = len(self.trades) + 1
        self.trades.append(trade)
        self._save()
    
    def get_strategy_stats(self, strategy_name: str, window: int = 30) -> Dict:
        recent = [t for t in self.trades if t.get('strategy') == strategy_name and 'pnl_pct' in t]
        if len(recent) < 3:
            return {'win_rate': 0.5, 'avg_win': 0.01, 'avg_loss': -0.01,
                    'n_trades': len(recent), 'sufficient_data': False, 'sharpe': 0}
        recent = recent[-window:]
        pnls = [t['pnl_pct'] for t in recent]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        return {
            'win_rate': len(wins) / len(pnls),
            'avg_win': np.mean(wins) if wins else 0.01,
            'avg_loss': np.mean(losses) if losses else -0.01,
            'n_trades': len(pnls), 'sufficient_data': len(pnls) >= 10,
            'sharpe': np.mean(pnls) / np.std(pnls) if np.std(pnls) > 0 else 0,
        }


class RegimeDetector:
    def __init__(self):
        self.current_regime = MarketRegime.NORMAL
        self.history: List[Dict] = []
    
    def detect(self, vix: float, spy_above_200sma: bool) -> MarketRegime:
        if vix > 30: regime = MarketRegime.CRISIS
        elif vix > 25: regime = MarketRegime.CAUTIOUS
        elif spy_above_200sma and vix < 20: regime = MarketRegime.BULL
        else: regime = MarketRegime.NORMAL
        
        if regime != self.current_regime:
            self.history.append({'from': self.current_regime.value, 'to': regime.value,
                                'time': datetime.now().isoformat(), 'vix': vix})
        self.current_regime = regime
        return regime
    
    def long_multiplier(self) -> float:
        """Scale LONG positions based on regime."""
        return {MarketRegime.BULL: 1.0, MarketRegime.NORMAL: 0.8,
                MarketRegime.CAUTIOUS: 0.4, MarketRegime.CRISIS: 0.1}[self.current_regime]
    
    def short_multiplier(self) -> float:
        """Scale SHORT positions — INVERSE of longs. More aggressive in bearish regimes."""
        return {MarketRegime.BULL: 0.2, MarketRegime.NORMAL: 0.5,
                MarketRegime.CAUTIOUS: 0.8, MarketRegime.CRISIS: 1.0}[self.current_regime]


class PositionSizer:
    @staticmethod
    def calculate(equity, weight, regime_mult, win_rate=0.5, avg_win=0.01, avg_loss=-0.01,
                  is_rehab=False, config=None):
        config = config or Config()
        b = abs(avg_win / avg_loss) if avg_loss != 0 else 1.0
        p, q = win_rate, 1 - win_rate
        kelly = (b * p - q) / b if b > 0 else 0
        half_kelly = max(kelly / 2, 0.005)
        half_kelly = min(half_kelly, config.max_risk_per_trade)
        
        size = equity * half_kelly * weight * regime_mult
        if is_rehab: size *= 0.5
        size = max(size, config.min_trade_size)
        size = min(size, config.max_trade_size)
        size = min(size, equity * config.max_portfolio_exposure)
        return round(size, 2)


# ============================================================
# BIDIRECTIONAL SIGNAL GENERATORS
# ============================================================
class SignalGenerator:
    """All signals now return: long, short, exit_long, exit_short, or hold."""
    
    @staticmethod
    def rsi2_bidirectional(spy_df: pd.DataFrame) -> Dict:
        """RSI-2: LONG oversold in uptrend, SHORT overbought in downtrend."""
        if len(spy_df) < 201:
            return {'action': 'hold', 'reason': 'insufficient data'}
        
        delta = spy_df['Close'].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(2, min_periods=2).mean()
        avg_loss = loss.rolling(2, min_periods=2).mean()
        rs = avg_gain / avg_loss
        rsi2 = float((100 - (100 / (1 + rs))).iloc[-1])
        
        sma200 = float(spy_df['Close'].rolling(200).mean().iloc[-1])
        close = float(spy_df['Close'].iloc[-1])
        prev_high = float(spy_df['High'].iloc[-2])
        prev_low = float(spy_df['Low'].iloc[-2])
        above_200 = close > sma200
        
        result = {'rsi2': rsi2, 'price': close, 'sma200': sma200, 'above_200': above_200}
        
        # LONG: RSI < 10 + above 200 SMA
        if rsi2 < 10 and above_200:
            return {**result, 'action': 'long', 'reason': f'RSI2={rsi2:.1f}<10, above SMA200 → LONG'}
        
        # EXIT LONG: QS exit (close > yesterday's high) or RSI > 70
        if close > prev_high or rsi2 > 70:
            result['exit_trigger'] = 'qs_exit' if close > prev_high else 'rsi_exit'
            return {**result, 'action': 'exit_long', 'reason': f'QS exit or RSI={rsi2:.1f}>70'}
        
        # SHORT: RSI > 90 + BELOW 200 SMA (overbought in downtrend)
        if rsi2 > 90 and not above_200:
            return {**result, 'action': 'short', 'reason': f'RSI2={rsi2:.1f}>90, below SMA200 → SHORT'}
        
        # EXIT SHORT: close < yesterday's low or RSI < 30
        if close < prev_low or rsi2 < 30:
            return {**result, 'action': 'exit_short', 'reason': f'Close<prev_low or RSI={rsi2:.1f}<30'}
        
        return {**result, 'action': 'hold'}
    
    @staticmethod
    def turnaround_tuesday_bidirectional(spy_df: pd.DataFrame) -> Dict:
        """TT LONG: Monday drops below Friday low → buy bounce.
           TT SHORT: Monday rips above Friday high → short the fade."""
        if len(spy_df) < 5:
            return {'action': 'hold', 'reason': 'insufficient data'}
        
        today = spy_df.index[-1]
        dow = today.dayofweek
        close = float(spy_df['Close'].iloc[-1])
        result = {'price': close, 'dow': dow}
        
        if dow == 0:  # Monday
            for i in range(len(spy_df)-2, max(len(spy_df)-5, 0), -1):
                if spy_df.index[i].dayofweek == 4:  # Friday
                    fri_low = float(spy_df['Low'].iloc[i])
                    fri_high = float(spy_df['High'].iloc[i])
                    
                    # LONG: Monday dumps below Friday low
                    if close < fri_low:
                        return {**result, 'action': 'long',
                                'reason': f'Mon close {close:.2f} < Fri low {fri_low:.2f} → LONG'}
                    
                    # SHORT: Monday rips above Friday high (overextended)
                    if close > fri_high * 1.005:  # 0.5% above Friday high
                        return {**result, 'action': 'short',
                                'reason': f'Mon close {close:.2f} > Fri high {fri_high:.2f} → SHORT'}
                    break
        
        # Exit signals (Tue-Fri)
        if dow in [1, 2, 3, 4]:
            prev_high = float(spy_df['High'].iloc[-2])
            prev_low = float(spy_df['Low'].iloc[-2])
            if close > prev_high:
                return {**result, 'action': 'exit_long', 'reason': f'Close > prev high → exit long'}
            if close < prev_low:
                return {**result, 'action': 'exit_short', 'reason': f'Close < prev low → exit short'}
        
        return {**result, 'action': 'hold'}
    
    @staticmethod
    def turn_of_month_bidirectional(qqq_df: pd.DataFrame) -> Dict:
        """ToM LONG: Last 5 + first 3 days. ToM SHORT: Mid-month (days 4-16)."""
        if len(qqq_df) < 30:
            return {'action': 'hold', 'reason': 'insufficient data'}
        
        today = qqq_df.index[-1]
        close = float(qqq_df['Close'].iloc[-1])
        month_start = today.replace(day=1)
        month_data = qqq_df[qqq_df.index >= str(month_start)]
        trading_days_so_far = list(month_data.index)
        
        if today not in trading_days_so_far:
            return {'action': 'hold', 'reason': 'today not a trading day'}
        
        pos = trading_days_so_far.index(today)
        cal_days = calendar.monthrange(today.year, today.month)[1]
        weekdays = sum(1 for d in range(1, cal_days + 1)
                      if date(today.year, today.month, d).weekday() < 5)
        est_total = weekdays - 1
        days_remaining = est_total - len(trading_days_so_far)
        
        is_first_3 = pos < 3
        is_last_5 = days_remaining <= 4
        # Mid-month: not in first 3 or last 5 → potential short window
        is_mid_month = not is_first_3 and not is_last_5 and 6 <= pos <= est_total - 8
        
        result = {'price': close, 'day': pos + 1, 'est_total': est_total, 'days_left': days_remaining}
        
        if is_first_3 or is_last_5:
            where = "first3" if is_first_3 else f"last5 ({days_remaining} left)"
            return {**result, 'action': 'long', 'reason': f'ToM LONG window: day {pos+1}/~{est_total} ({where})'}
        
        if is_mid_month:
            return {**result, 'action': 'short', 'reason': f'ToM SHORT window: day {pos+1}/~{est_total} (mid-month)'}
        
        # Transition zones — exit any position
        return {**result, 'action': 'exit_all', 'reason': f'ToM transition: day {pos+1}/~{est_total}'}
    
    @staticmethod
    def ema_crypto(df: pd.DataFrame, name: str, vol_cap: float, dd_cap: float) -> Dict:
        """Crypto EMA: Long above, CASH below (can't short crypto on Alpaca)."""
        if len(df) < 61:
            return {'action': 'hold', 'reason': 'insufficient data'}
        
        close = float(df['Close'].iloc[-1])
        ema20 = float(df['Close'].ewm(span=20, adjust=False).mean().iloc[-1])
        vol30 = float(df['Close'].pct_change().rolling(30).std().iloc[-1] * np.sqrt(365))
        rolling_high = float(df['Close'].rolling(60).max().iloc[-1])
        dd = (close - rolling_high) / rolling_high
        
        result = {'price': close, 'ema20': ema20, 'vol30': vol30, 'dd': dd}
        
        if close > ema20 and vol30 < vol_cap and dd > dd_cap:
            return {**result, 'action': 'long',
                    'reason': f'{name} {close:,.0f} > EMA {ema20:,.0f} vol={vol30:.0%} dd={dd:.1%} → LONG'}
        else:
            reasons = []
            if close <= ema20: reasons.append(f'below EMA')
            if vol30 >= vol_cap: reasons.append(f'vol {vol30:.0%}>{vol_cap:.0%}')
            if dd <= dd_cap: reasons.append(f'DD {dd:.1%}<{dd_cap:.0%}')
            return {**result, 'action': 'exit_long',
                    'reason': f'{name}: {"; ".join(reasons)} → CASH'}
    
    @staticmethod
    def ema_spy_short(spy_df: pd.DataFrame) -> Dict:
        """SHORT SPY when price drops below 20-EMA AND below 200-SMA (confirmed downtrend)."""
        if len(spy_df) < 201:
            return {'action': 'hold', 'reason': 'insufficient data'}
        
        close = float(spy_df['Close'].iloc[-1])
        ema20 = float(spy_df['Close'].ewm(span=20, adjust=False).mean().iloc[-1])
        sma200 = float(spy_df['Close'].rolling(200).mean().iloc[-1])
        
        result = {'price': close, 'ema20': ema20, 'sma200': sma200}
        
        # SHORT: below both EMA20 AND SMA200 (double confirmation of downtrend)
        if close < ema20 and close < sma200:
            return {**result, 'action': 'short',
                    'reason': f'SPY {close:.2f} < EMA20 {ema20:.2f} & SMA200 {sma200:.2f} → SHORT'}
        
        # EXIT SHORT: price reclaims EMA20
        if close > ema20:
            return {**result, 'action': 'exit_short',
                    'reason': f'SPY {close:.2f} > EMA20 {ema20:.2f} → exit short'}
        
        return {**result, 'action': 'hold'}


# ============================================================
# PORTFOLIO ENGINE V3.3
# ============================================================
class PortfolioEngine:
    def __init__(self, config=None):
        self.config = config or Config()
        self.trade_logger = TradeLogger(os.path.join(self.config.log_dir, 'trade_log.json'))
        self.regime = RegimeDetector()
        self.sizer = PositionSizer()
        self.signals = SignalGenerator()
        
        self.equity = self.config.initial_capital
        self.positions: Dict[str, Dict] = {}  # key = strategy_name
        self.daily_pnl = 0.0
        self.is_rehab = False
        self.consecutive_losses = 0
        self.equity_curve: List[Dict] = []
        self._setup_logging()
    
    def _setup_logging(self):
        os.makedirs(self.config.log_dir, exist_ok=True)
        self.log = logging.getLogger('V3.3')
        if not self.log.handlers:
            self.log.setLevel(logging.INFO)
            fh = logging.FileHandler(os.path.join(self.config.log_dir, 'v3_engine.log'))
            ch = logging.StreamHandler()
            fmt = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
            fh.setFormatter(fmt); ch.setFormatter(fmt)
            self.log.addHandler(fh); self.log.addHandler(ch)
    
    def get_signal(self, strategy: str, data: pd.DataFrame) -> Dict:
        funcs = {
            'rsi2_long': self.signals.rsi2_bidirectional,
            'rsi2_short': self.signals.rsi2_bidirectional,
            'tt_long': self.signals.turnaround_tuesday_bidirectional,
            'tt_short': self.signals.turnaround_tuesday_bidirectional,
            'tom_long': self.signals.turn_of_month_bidirectional,
            'tom_short': self.signals.turn_of_month_bidirectional,
            'ema_btc': lambda df: self.signals.ema_crypto(df, 'BTC', 1.20, -0.20),
            'ema_eth': lambda df: self.signals.ema_crypto(df, 'ETH', 1.40, -0.25),
            'ema_sol': lambda df: self.signals.ema_crypto(df, 'SOL', 1.60, -0.30),
            'ema_spy_short': self.signals.ema_spy_short,
        }
        func = funcs.get(strategy)
        return func(data) if func else {'action': 'hold'}
    
    def get_position_size(self, strategy: str, is_short: bool = False) -> float:
        stats = self.trade_logger.get_strategy_stats(strategy)
        weight = self.config.weights.get(strategy, 0.10)
        regime_mult = self.regime.short_multiplier() if is_short else self.regime.long_multiplier()
        return self.sizer.calculate(
            self.equity, weight, regime_mult,
            stats['win_rate'], stats['avg_win'], stats['avg_loss'],
            self.is_rehab, self.config)
    
    def has_position(self, strategy: str) -> bool:
        return strategy in self.positions
    
    def total_exposure(self) -> float:
        return sum(abs(p.get('size', 0)) for p in self.positions.values())
    
    def can_open_position(self, size: float) -> bool:
        return (self.total_exposure() + abs(size)) <= (self.equity * self.config.max_portfolio_exposure)
    
    def check_risk_limits(self) -> bool:
        if self.daily_pnl < -(self.equity * self.config.max_daily_loss):
            self.log.warning(f"🛑 DAILY MAX LOSS: ${self.daily_pnl:,.2f}")
            return False
        if self.consecutive_losses >= 3:
            self.log.warning(f"🛑 3 CONSECUTIVE LOSSES")
            return False
        if self.equity_curve:
            peak = max(e['equity'] for e in self.equity_curve)
            dd = (self.equity - peak) / peak
            if dd < -self.config.max_drawdown_rehab and not self.is_rehab:
                self.log.warning(f"⚠️ REHAB MODE: {dd:.1%} DD")
                self.is_rehab = True
            elif dd > -0.05 and self.is_rehab:
                self.log.info(f"✅ Exiting rehab")
                self.is_rehab = False
        return True
    
    def save_state(self):
        state = {'equity': self.equity, 'positions': self.positions,
                 'is_rehab': self.is_rehab, 'consecutive_losses': self.consecutive_losses,
                 'equity_curve': self.equity_curve[-365:],
                 'regime': self.regime.current_regime.value,
                 'regime_history': self.regime.history[-50:],
                 'saved_at': datetime.now().isoformat()}
        with open(os.path.join(self.config.log_dir, 'engine_state.json'), 'w') as f:
            json.dump(state, f, indent=2, default=str)
    
    def load_state(self):
        path = os.path.join(self.config.log_dir, 'engine_state.json')
        if os.path.exists(path):
            with open(path) as f:
                state = json.load(f)
            self.equity = state.get('equity', self.config.initial_capital)
            self.positions = state.get('positions', {})
            self.is_rehab = state.get('is_rehab', False)
            self.consecutive_losses = state.get('consecutive_losses', 0)
            self.equity_curve = state.get('equity_curve', [])
            self.log.info(f"Loaded: ${self.equity:,.2f}, {len(self.positions)} pos, rehab={self.is_rehab}")


if __name__ == "__main__":
    engine = PortfolioEngine()
    engine.load_state()
    
    print("=" * 60)
    print("  V3.3 ENGINE — BIDIRECTIONAL (Longs + Shorts)")
    print("=" * 60)
    print(f"  Equity:     ${engine.equity:,.2f}")
    print(f"  Positions:  {len(engine.positions)}")
    print(f"  Regime:     {engine.regime.current_regime.value}")
    print()
    print("  Strategy Weights:")
    for k, v in sorted(engine.config.weights.items()):
        direction = "📈 LONG" if 'short' not in k else "📉 SHORT"
        print(f"    {direction} {k:<18} {v:.0%}")
    
    total_long = sum(v for k,v in engine.config.weights.items() if 'short' not in k)
    total_short = sum(v for k,v in engine.config.weights.items() if 'short' in k)
    print(f"\n  Total Long Weight:  {total_long:.0%}")
    print(f"  Total Short Weight: {total_short:.0%}")
    print("=" * 60)
