"""
EXECUTOR AGENT - Handles order execution with optimal timing
"""
import logging
import time
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


class ExecutorAgent:
    """Executes trades with optimal order management."""
    
    def __init__(self, broker, risk_agent):
        self.broker = broker
        self.risk_agent = risk_agent
        self.pending_orders = {}
    
    def execute_buy(self, symbol: str, signal: dict, position_value: float) -> dict:
        """Execute a buy order for a crypto pair."""
        try:
            price = self.broker.get_current_price(symbol)
            if price <= 0:
                # Try getting from the signal
                price = signal.get("price", 0)
            
            if price <= 0 or position_value < 10:
                return {"success": False, "reason": "Invalid price or position size"}
            
            # Calculate quantity
            qty = round(position_value / price, 8)
            
            logger.info(f"EXECUTING BUY: {symbol} | Value: ${position_value:.2f} | Price: ${price:.2f}")
            logger.info(f"  Signal: strength={signal.get('signal_strength', 0):.2f} confidence={signal.get('confidence', 0):.2f}")
            
            # Place market order using notional (dollar amount) for crypto reliability
            order = self.broker.market_buy(symbol, notional=position_value)
            
            # Wait for fill
            filled_price = self._wait_for_fill(str(order.id), timeout=15)
            
            if filled_price:
                # Get actual filled quantity from order
                filled_order = self.broker.trading_client.get_order_by_id(order.id)
                qty = float(filled_order.filled_qty) if filled_order.filled_qty else position_value / filled_price
                # Calculate and store stops
                atr = signal.get("atr", price * 0.02)  # Default 2% if no ATR
                stops = self.risk_agent.calculate_stop_and_target(
                    symbol, filled_price, atr, signal.get("signal_strength", 0.5)
                )
                
                # Store entry info
                clean_symbol = symbol.replace("/", "")
                self.risk_agent.position_entries[clean_symbol] = {
                    "entry_price": filled_price,
                    "entry_time": datetime.now().isoformat(),
                    "qty": qty,
                    "signal": signal.get("signal_strength", 0),
                    "strategy": signal.get("strategy", "multi_agent"),
                    **stops,
                }
                
                self.risk_agent.record_trade(symbol, "buy", qty, filled_price, strategy="crypto_bot")
                
                logger.info(f"FILLED: {symbol} @ ${filled_price:.2f} | SL: ${stops['stop_loss']:.2f} | TP: ${stops['take_profit']:.2f} | R:R = {stops['risk_reward']}")
                
                return {
                    "success": True,
                    "symbol": symbol,
                    "qty": qty,
                    "fill_price": filled_price,
                    "stops": stops,
                    "order_id": str(order.id),
                }
            else:
                logger.warning(f"Order for {symbol} not filled in time, cancelling")
                try:
                    self.broker.cancel_order(str(order.id))
                except:
                    pass
                return {"success": False, "reason": "Order not filled"}
                
        except Exception as e:
            logger.error(f"Execution error for {symbol}: {e}")
            return {"success": False, "reason": str(e)}
    
    def execute_sell(self, symbol: str, reason: str = "") -> dict:
        """Close a crypto position."""
        try:
            # Get current position
            clean_symbol = symbol.replace("/", "")
            position = self.broker.get_position(clean_symbol)
            
            if not position:
                # Try with slash format
                position = self.broker.get_position(symbol)
            
            if not position:
                return {"success": False, "reason": f"No position found for {symbol}"}
            
            entry_price = float(position.avg_entry_price)
            current_price = float(position.current_price)
            qty = float(position.qty)
            pnl = float(position.unrealized_pl)
            
            logger.info(f"EXECUTING SELL: {symbol} | Qty: {qty} | PnL: ${pnl:.2f} | Reason: {reason}")
            
            # Close position
            self.broker.close_position(clean_symbol)
            
            # Record
            self.risk_agent.record_trade(symbol, "sell", qty, current_price, pnl=pnl, strategy="crypto_bot")
            
            # Clean up entry info
            if clean_symbol in self.risk_agent.position_entries:
                del self.risk_agent.position_entries[clean_symbol]
            
            pnl_pct = (current_price - entry_price) / entry_price * 100
            logger.info(f"CLOSED: {symbol} @ ${current_price:.2f} | PnL: ${pnl:.2f} ({pnl_pct:+.2f}%) | {reason}")
            
            return {
                "success": True,
                "symbol": symbol,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "reason": reason,
            }
            
        except Exception as e:
            logger.error(f"Close error for {symbol}: {e}")
            return {"success": False, "reason": str(e)}
    
    def _wait_for_fill(self, order_id: str, timeout: int = 15) -> Optional[float]:
        """Wait for an order to fill, return fill price or None."""
        from alpaca.trading.client import TradingClient
        
        start = time.time()
        while time.time() - start < timeout:
            try:
                order = self.broker.trading_client.get_order_by_id(order_id)
                if order.filled_avg_price:
                    return float(order.filled_avg_price)
                if "CANCEL" in str(order.status) or "REJECT" in str(order.status):
                    logger.warning(f"Order {order_id} was {order.status}")
                    return None
            except Exception as e:
                logger.error(f"Error checking order: {e}")
            time.sleep(1)
        
        return None
