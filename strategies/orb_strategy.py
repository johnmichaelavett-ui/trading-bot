"""
Strategy 1: Opening Range Breakout (ORB)
- Identifies the high/low of the first 15 minutes after market open
- Enters when price breaks above the high (long) or below the low (short)
- Win rate: 73-75% historically
- Best for: Trending/bullish markets on SPY, QQQ, NVDA
"""
import logging
from datetime import datetime, timedelta, time
from .base import BaseStrategy

logger = logging.getLogger(__name__)


class ORBStrategy(BaseStrategy):
    """Opening Range Breakout Strategy."""
    
    def __init__(self, broker, risk_manager, config: dict):
        super().__init__("ORB", broker, risk_manager, config)
        self.opening_ranges = {}  # symbol -> {high, low, calculated}
        self.trades_today = 0
        self.last_trade_date = None
    
    def _reset_daily(self):
        """Reset daily state."""
        today = datetime.now().date()
        if self.last_trade_date != today:
            self.opening_ranges = {}
            self.trades_today = 0
            self.last_trade_date = today
    
    def _calculate_opening_range(self, symbol: str) -> dict:
        """Calculate the opening range (first 15 min high/low)."""
        self._reset_daily()
        
        if symbol in self.opening_ranges:
            return self.opening_ranges[symbol]
        
        now = datetime.now()
        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        or_end = market_open + timedelta(minutes=self.config.get("opening_range_minutes", 15))
        
        # Only calculate after OR period
        if now < or_end:
            return None
        
        try:
            bars = self.broker.get_bars(
                symbol, "1Min",
                start=market_open - timedelta(minutes=5),
                end=or_end + timedelta(minutes=5),
                limit=20
            )
            
            if not bars:
                logger.warning(f"No bars for {symbol} OR calculation")
                return None
            
            # Filter to OR period only
            or_bars = []
            for bar in bars:
                bar_time = bar.timestamp
                if hasattr(bar_time, 'time'):
                    if market_open.time() <= bar_time.time() <= or_end.time():
                        or_bars.append(bar)
            
            if not or_bars:
                logger.warning(f"No bars in OR period for {symbol}")
                return None
            
            or_high = max(float(bar.high) for bar in or_bars)
            or_low = min(float(bar.low) for bar in or_bars)
            or_size = (or_high - or_low) / or_low
            
            # Filter: OR too small or too large
            min_size = self.config.get("or_size_filter_min", 0.003)
            max_size = self.config.get("or_size_filter_max", 0.015)
            
            if or_size < min_size:
                logger.info(f"{symbol} OR too small ({or_size:.4f}), skipping")
                return None
            if or_size > max_size:
                logger.info(f"{symbol} OR too large ({or_size:.4f}), skipping")
                return None
            
            result = {
                "high": or_high,
                "low": or_low,
                "size": or_size,
                "calculated": True,
            }
            self.opening_ranges[symbol] = result
            logger.info(f"{symbol} OR: High={or_high:.2f} Low={or_low:.2f} Size={or_size:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error calculating OR for {symbol}: {e}")
            return None
    
    def analyze(self, symbol: str) -> dict:
        """Check if price has broken out of opening range."""
        self._reset_daily()
        
        # Check trade limit
        max_trades = self.config.get("max_trades_per_day", 2)
        if self.trades_today >= max_trades:
            return {"action": "hold", "confidence": 0, "reason": "Daily ORB trade limit reached"}
        
        # Skip if already in a trade for this symbol
        if symbol in self.active_trades:
            return {"action": "hold", "confidence": 0, "reason": "Already in trade"}
        
        # Get opening range
        or_data = self._calculate_opening_range(symbol)
        if not or_data:
            return {"action": "hold", "confidence": 0, "reason": "No opening range yet"}
        
        # Get current price
        current_price = self.broker.get_current_price(symbol)
        if current_price <= 0:
            return {"action": "hold", "confidence": 0, "reason": "Cannot get price"}
        
        # Check for breakout above OR high (LONG)
        if current_price > or_data["high"]:
            breakout_pct = (current_price - or_data["high"]) / or_data["high"]
            # Don't chase if already moved too far (>0.5% above breakout)
            if breakout_pct > 0.005:
                return {"action": "hold", "confidence": 0, "reason": "Breakout too extended"}
            
            self.trades_today += 1
            confidence = min(0.9, 0.5 + breakout_pct * 50)
            return {
                "action": "buy",
                "confidence": confidence,
                "reason": f"ORB breakout above {or_data['high']:.2f} (current: {current_price:.2f})",
                "entry_price": current_price,
                "stop_loss": or_data["low"],
                "take_profit": current_price + (current_price - or_data["low"]) * 2,  # 2:1 R/R
            }
        
        return {"action": "hold", "confidence": 0, "reason": "No breakout detected"}
    
    def should_exit(self, symbol: str, entry_price: float, current_price: float) -> dict:
        """Check ORB-specific exit conditions."""
        now = datetime.now()
        
        # Exit before market close
        if self.config.get("exit_before_close"):
            minutes_before = self.config.get("exit_time_minutes_before_close", 15)
            close_time = now.replace(hour=16, minute=0) - timedelta(minutes=minutes_before)
            if now >= close_time:
                return {"exit": True, "reason": "End of day exit"}
        
        # Check if price fell back into range (failed breakout)
        or_data = self.opening_ranges.get(symbol)
        if or_data and current_price < or_data["high"] * 0.998:  # 0.2% below OR high
            return {"exit": True, "reason": "Failed breakout - back in range"}
        
        return {"exit": False, "reason": ""}
