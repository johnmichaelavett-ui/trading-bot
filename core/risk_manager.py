"""
Risk Management Module - Protects capital
"""
import logging
from datetime import datetime, date
from typing import Optional

logger = logging.getLogger(__name__)


class RiskManager:
    """Enforces risk rules before every trade."""
    
    def __init__(self, broker, config):
        self.broker = broker
        self.config = config
        self.daily_trades = 0
        self.daily_pnl = 0.0
        self.last_reset_date = date.today()
        self.trade_log = []
    
    def reset_daily(self):
        """Reset daily counters."""
        today = date.today()
        if today != self.last_reset_date:
            self.daily_trades = 0
            self.daily_pnl = 0.0
            self.last_reset_date = today
            logger.info("Daily risk counters reset")
    
    def can_trade(self) -> tuple[bool, str]:
        """Check if we're allowed to trade right now."""
        self.reset_daily()
        
        # Check daily trade limit
        if self.daily_trades >= self.config.get("max_daily_trades", 20):
            return False, f"Daily trade limit reached ({self.daily_trades})"
        
        # Check daily loss limit
        equity = self.broker.get_equity()
        max_loss = equity * self.config.get("max_daily_loss_pct", 0.02)
        if self.daily_pnl < -max_loss:
            return False, f"Daily loss limit hit (${self.daily_pnl:.2f} / -${max_loss:.2f})"
        
        # Check max open positions
        positions = self.broker.get_positions()
        max_positions = self.config.get("max_open_positions", 5)
        if len(positions) >= max_positions:
            return False, f"Max positions reached ({len(positions)}/{max_positions})"
        
        return True, "OK"
    
    def calculate_position_size(self, symbol: str, strategy_pct: float) -> float:
        """Calculate position size in dollars based on risk rules."""
        equity = self.broker.get_equity()
        
        # Strategy-specific allocation
        position_value = equity * strategy_pct
        
        # Cap at max position size
        max_value = equity * self.config.get("max_position_size_pct", 0.05)
        position_value = min(position_value, max_value)
        
        # Get current price to calculate shares
        price = self.broker.get_current_price(symbol)
        if price <= 0:
            logger.error(f"Cannot get price for {symbol}")
            return 0
        
        shares = int(position_value / price)
        logger.info(f"Position size for {symbol}: {shares} shares (${position_value:.2f}) @ ${price:.2f}")
        return shares
    
    def validate_order(self, symbol: str, side: str, qty: float, 
                       strategy_name: str) -> tuple[bool, str]:
        """Full pre-trade validation."""
        can, reason = self.can_trade()
        if not can:
            return False, reason
        
        # Check if we already have a position in this symbol
        existing = self.broker.get_position(symbol)
        if existing and side.lower() == "buy":
            return False, f"Already have position in {symbol}"
        
        # Check buying power
        price = self.broker.get_current_price(symbol)
        required = price * qty
        buying_power = self.broker.get_buying_power()
        if required > buying_power:
            return False, f"Insufficient buying power (${required:.2f} > ${buying_power:.2f})"
        
        return True, "OK"
    
    def record_trade(self, symbol: str, side: str, qty: float, price: float, 
                     pnl: float = 0.0, strategy: str = ""):
        """Record a trade for tracking."""
        self.daily_trades += 1
        self.daily_pnl += pnl
        self.trade_log.append({
            "timestamp": datetime.now().isoformat(),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "strategy": strategy,
            "daily_trades": self.daily_trades,
            "daily_pnl": self.daily_pnl,
        })
        logger.info(f"Trade recorded: {side} {qty} {symbol} @ {price} | PnL: ${pnl:.2f}")
    
    def get_daily_summary(self) -> dict:
        """Get today's trading summary."""
        return {
            "date": str(date.today()),
            "trades": self.daily_trades,
            "pnl": round(self.daily_pnl, 2),
            "trade_log": self.trade_log[-20:],  # Last 20 trades
        }
