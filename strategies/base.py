"""
Base Strategy Class
"""
from abc import ABC, abstractmethod
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class BaseStrategy(ABC):
    """Abstract base for all trading strategies."""
    
    def __init__(self, name: str, broker, risk_manager, config: dict):
        self.name = name
        self.broker = broker
        self.risk_manager = risk_manager
        self.config = config
        self.active_trades = {}  # symbol -> trade_info
        self.enabled = config.get("enabled", True)
        logger.info(f"Strategy initialized: {name} (enabled={self.enabled})")
    
    @abstractmethod
    def analyze(self, symbol: str) -> dict:
        """Analyze a symbol and return signal.
        Returns: {"action": "buy"|"sell"|"hold", "confidence": 0-1, "reason": str}
        """
        pass
    
    @abstractmethod
    def should_exit(self, symbol: str, entry_price: float, current_price: float) -> dict:
        """Check if an existing position should be closed.
        Returns: {"exit": bool, "reason": str}
        """
        pass
    
    def execute_signal(self, signal: dict, symbol: str) -> bool:
        """Execute a trading signal through risk manager."""
        if signal["action"] == "hold":
            return False
        
        # Validate through risk manager
        qty = self.risk_manager.calculate_position_size(
            symbol, self.config.get("position_size_pct", 0.03)
        )
        if qty <= 0:
            logger.warning(f"[{self.name}] Position size 0 for {symbol}, skipping")
            return False
        
        valid, reason = self.risk_manager.validate_order(
            symbol, signal["action"], qty, self.name
        )
        if not valid:
            logger.warning(f"[{self.name}] Order rejected: {reason}")
            return False
        
        # Execute
        try:
            if signal["action"] == "buy":
                order = self.broker.market_buy(symbol, qty=qty)
                entry_price = self.broker.get_current_price(symbol)
                self.active_trades[symbol] = {
                    "order_id": str(order.id),
                    "entry_price": entry_price,
                    "qty": qty,
                    "entry_time": datetime.now().isoformat(),
                    "strategy": self.name,
                    "stop_loss": entry_price * (1 - self.config.get("stop_loss_pct", 0.02)),
                    "take_profit": entry_price * (1 + self.config.get("take_profit_pct", 0.04)),
                }
                self.risk_manager.record_trade(symbol, "buy", qty, entry_price, strategy=self.name)
                logger.info(f"[{self.name}] BOUGHT {qty} {symbol} @ {entry_price}")
                return True
                
            elif signal["action"] == "sell":
                order = self.broker.market_sell(symbol, qty=qty)
                logger.info(f"[{self.name}] SOLD {qty} {symbol}")
                return True
                
        except Exception as e:
            logger.error(f"[{self.name}] Order execution failed: {e}")
            return False
        
        return False
    
    def check_exits(self):
        """Check all active trades for exit conditions."""
        for symbol in list(self.active_trades.keys()):
            trade = self.active_trades[symbol]
            current_price = self.broker.get_current_price(symbol)
            
            if current_price <= 0:
                continue
            
            # Check stop loss
            if current_price <= trade["stop_loss"]:
                pnl = (current_price - trade["entry_price"]) * trade["qty"]
                self._close_trade(symbol, current_price, pnl, "STOP LOSS")
                continue
            
            # Check take profit
            if current_price >= trade["take_profit"]:
                pnl = (current_price - trade["entry_price"]) * trade["qty"]
                self._close_trade(symbol, current_price, pnl, "TAKE PROFIT")
                continue
            
            # Strategy-specific exit
            exit_signal = self.should_exit(symbol, trade["entry_price"], current_price)
            if exit_signal.get("exit"):
                pnl = (current_price - trade["entry_price"]) * trade["qty"]
                self._close_trade(symbol, current_price, pnl, exit_signal.get("reason", "STRATEGY EXIT"))
    
    def _close_trade(self, symbol: str, price: float, pnl: float, reason: str):
        """Close a trade and record it."""
        trade = self.active_trades.get(symbol)
        if not trade:
            return
        
        self.broker.close_position(symbol)
        self.risk_manager.record_trade(symbol, "sell", trade["qty"], price, pnl=pnl, strategy=self.name)
        
        logger.info(f"[{self.name}] CLOSED {symbol} @ {price} | PnL: ${pnl:.2f} | Reason: {reason}")
        del self.active_trades[symbol]
        
        return {"symbol": symbol, "pnl": pnl, "reason": reason}
