"""
Strategy 2: Mean Reversion with RSI(2)
- Buy when RSI(2) drops below 10 (extremely oversold)
- Sell when RSI(2) rises above 90 (overbought)
- Trend filter: Only buy above 200-day MA
- Win rate: 71-91% historically on SPY/QQQ
"""
import logging
import numpy as np
from datetime import datetime, timedelta
from .base import BaseStrategy

logger = logging.getLogger(__name__)


def calculate_rsi(prices: list, period: int = 2) -> float:
    """Calculate RSI for a given period."""
    if len(prices) < period + 1:
        return 50.0  # Neutral if not enough data
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    # Use exponential moving average
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    
    if avg_loss == 0:
        return 100.0
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return round(rsi, 2)


def calculate_sma(prices: list, period: int) -> float:
    """Calculate Simple Moving Average."""
    if len(prices) < period:
        return 0.0
    return np.mean(prices[-period:])


class RSIMeanReversionStrategy(BaseStrategy):
    """RSI(2) Mean Reversion Strategy."""
    
    def __init__(self, broker, risk_manager, config: dict):
        super().__init__("RSI_MR", broker, risk_manager, config)
        self._price_cache = {}  # symbol -> {prices, last_updated}
        self._entry_dates = {}  # symbol -> entry_date
    
    def _get_historical_prices(self, symbol: str) -> list:
        """Get historical daily close prices."""
        cache = self._price_cache.get(symbol, {})
        
        # Refresh cache every 5 minutes
        if cache and (datetime.now() - cache.get("last_updated", datetime.min)).seconds < 300:
            return cache["prices"]
        
        try:
            bars = self.broker.get_bars(
                symbol, "1Day",
                start=datetime.now() - timedelta(days=250),
                limit=250
            )
            prices = [float(bar.close) for bar in bars]
            self._price_cache[symbol] = {
                "prices": prices,
                "last_updated": datetime.now(),
            }
            return prices
        except Exception as e:
            logger.error(f"Failed to get prices for {symbol}: {e}")
            return []
    
    def analyze(self, symbol: str) -> dict:
        """Analyze RSI(2) for mean reversion opportunity."""
        if symbol in self.active_trades:
            return {"action": "hold", "confidence": 0, "reason": "Already in trade"}
        
        prices = self._get_historical_prices(symbol)
        if len(prices) < 201:  # Need 200+ days for trend filter
            return {"action": "hold", "confidence": 0, "reason": "Insufficient price history"}
        
        # Calculate indicators
        rsi_period = self.config.get("rsi_period", 2)
        rsi = calculate_rsi(prices, rsi_period)
        current_price = prices[-1]
        
        # Trend filter: only trade in uptrend (above 200 MA)
        if self.config.get("use_trend_filter", True):
            ma_period = self.config.get("trend_filter_period", 200)
            sma_200 = calculate_sma(prices, ma_period)
            if current_price < sma_200:
                return {
                    "action": "hold", 
                    "confidence": 0, 
                    "reason": f"Below 200 MA (price={current_price:.2f}, MA={sma_200:.2f})"
                }
        
        # BUY signal: RSI(2) < oversold threshold
        oversold = self.config.get("rsi_oversold", 10)
        if rsi < oversold:
            confidence = min(0.95, (oversold - rsi) / oversold + 0.5)
            return {
                "action": "buy",
                "confidence": confidence,
                "reason": f"RSI({rsi_period}) = {rsi:.2f} < {oversold} (oversold bounce)",
                "rsi": rsi,
            }
        
        return {"action": "hold", "confidence": 0, "reason": f"RSI({rsi_period}) = {rsi:.2f}, neutral"}
    
    def should_exit(self, symbol: str, entry_price: float, current_price: float) -> dict:
        """Check RSI mean reversion exit conditions."""
        prices = self._get_historical_prices(symbol)
        if not prices:
            return {"exit": False, "reason": "No data"}
        
        rsi = calculate_rsi(prices, self.config.get("rsi_period", 2))
        
        # EXIT: RSI(2) > overbought threshold
        overbought = self.config.get("rsi_overbought", 90)
        if rsi > overbought:
            return {"exit": True, "reason": f"RSI({self.config.get('rsi_period', 2)}) = {rsi:.2f} > {overbought} (overbought)"}
        
        # EXIT: Max hold period exceeded
        trade = self.active_trades.get(symbol, {})
        entry_time = trade.get("entry_time")
        if entry_time:
            entry_dt = datetime.fromisoformat(entry_time)
            max_days = self.config.get("hold_max_days", 5)
            if (datetime.now() - entry_dt).days >= max_days:
                return {"exit": True, "reason": f"Max hold period ({max_days} days) exceeded"}
        
        return {"exit": False, "reason": f"RSI = {rsi:.2f}, holding"}
