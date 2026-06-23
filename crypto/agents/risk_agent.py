"""
RISK AGENT - Portfolio-level risk management
Protects capital, manages exposure, enforces position limits
"""
import logging
from datetime import datetime, date
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CryptoRiskAgent:
    """Portfolio-level risk management for crypto trading."""
    
    def __init__(self, broker, config: dict):
        self.broker = broker
        self.config = config
        self.daily_pnl = 0.0
        self.daily_trades = 0
        self.last_reset = date.today()
        self.trade_history = []
        self.position_entries = {}  # symbol -> entry_info
    
    def reset_daily(self):
        today = date.today()
        if today != self.last_reset:
            logger.info(f"Daily reset: PnL was ${self.daily_pnl:.2f} in {self.daily_trades} trades")
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self.last_reset = today
    
    def can_open_position(self, symbol: str, signal_strength: float) -> tuple:
        """Check if we can open a new position. Returns (allowed, reason)."""
        self.reset_daily()
        
        # Circuit breaker: daily loss limit
        equity = self.broker.get_equity()
        max_loss = equity * self.config.get("max_daily_loss_pct", 0.03)
        if self.daily_pnl < -max_loss:
            return False, f"CIRCUIT BREAKER: Daily loss ${self.daily_pnl:.2f} exceeds limit -${max_loss:.2f}"
        
        # Position limit
        positions = self.broker.get_positions()
        crypto_positions = [p for p in positions if "/" in p.symbol or p.symbol.endswith("USD")]
        max_pos = self.config.get("max_concurrent_positions", 6)
        if len(crypto_positions) >= max_pos:
            return False, f"Max crypto positions ({max_pos}) reached"
        
        # Already have this symbol
        for p in positions:
            if p.symbol.replace("/", "") == symbol.replace("/", ""):
                return False, f"Already holding {symbol}"
        
        # Portfolio allocation check
        total_crypto_value = sum(abs(float(p.market_value)) for p in crypto_positions)
        max_crypto = equity * self.config.get("max_portfolio_crypto_pct", 0.50)
        if total_crypto_value >= max_crypto:
            return False, f"Crypto allocation at max (${total_crypto_value:.0f}/${max_crypto:.0f})"
        
        # Minimum signal strength
        min_signal = self.config.get("min_signal_strength", 0.60)
        if abs(signal_strength) < min_signal:
            return False, f"Signal too weak ({signal_strength:.2f} < {min_signal})"
        
        return True, "OK"
    
    def calculate_position_size(self, symbol: str, signal_strength: float) -> float:
        """Calculate optimal position size in dollars."""
        equity = self.broker.get_equity()
        
        # Base size from config
        base_pct = self.config.get("max_single_position_pct", 0.08)
        
        # Scale by signal strength (stronger signal = larger position)
        scale = min(1.0, abs(signal_strength) / 0.8)  # Full size at 0.8+ strength
        
        position_value = equity * base_pct * scale
        
        # Minimum order
        min_order = self.config.get("min_order_value", 10)
        if position_value < min_order:
            return 0
        
        # Cap check
        max_value = equity * base_pct
        position_value = min(position_value, max_value)
        
        logger.info(f"Position size for {symbol}: ${position_value:.2f} (signal={signal_strength:.2f}, scale={scale:.2f})")
        return round(position_value, 2)
    
    def calculate_stop_and_target(self, symbol: str, entry_price: float, 
                                    atr: float, signal_strength: float) -> dict:
        """Calculate stop loss and take profit levels."""
        # ATR-based stops (tighter for weaker signals)
        atr_mult_sl = 2.0 if abs(signal_strength) > 0.7 else 1.5
        atr_mult_tp = 3.0 if abs(signal_strength) > 0.7 else 2.0
        
        # Minimum stop distance
        min_stop_pct = self.config.get("trailing_stop_pct", 0.015)
        
        stop_distance = max(atr * atr_mult_sl, entry_price * min_stop_pct)
        tp_distance = atr * atr_mult_tp
        
        return {
            "stop_loss": round(entry_price - stop_distance, 6),
            "take_profit": round(entry_price + tp_distance, 6),
            "trailing_stop_pct": min_stop_pct,
            "risk_reward": round(tp_distance / stop_distance, 2) if stop_distance > 0 else 0,
        }
    
    def record_trade(self, symbol: str, side: str, qty: float, price: float, 
                     pnl: float = 0.0, strategy: str = ""):
        self.daily_trades += 1
        self.daily_pnl += pnl
        self.trade_history.append({
            "time": datetime.now().isoformat(),
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "price": price,
            "pnl": pnl,
            "strategy": strategy,
        })
    
    def check_position_health(self, positions: list) -> List[dict]:
        """Check all positions for stop/target hits, return exit signals."""
        exits = []
        for pos in positions:
            symbol = pos.symbol
            pnl_pct = float(pos.unrealized_plpc)
            current_price = float(pos.current_price)
            entry_price = float(pos.avg_entry_price)
            
            # Emergency stop
            emergency = self.config.get("emergency_stop_pct", 0.05)
            if pnl_pct < -emergency:
                exits.append({
                    "symbol": symbol,
                    "action": "emergency_close",
                    "reason": f"EMERGENCY STOP: {pnl_pct*100:.1f}% loss",
                    "pnl_pct": pnl_pct,
                })
                continue
            
            # Check stored stop/target
            entry = self.position_entries.get(symbol.replace("/", ""), {})
            stop_loss = entry.get("stop_loss", entry_price * 0.97)
            take_profit = entry.get("take_profit", entry_price * 1.05)
            
            if current_price <= stop_loss:
                exits.append({
                    "symbol": symbol,
                    "action": "stop_loss",
                    "reason": f"Stop loss hit (${current_price:.2f} <= ${stop_loss:.2f})",
                    "pnl_pct": pnl_pct,
                })
            elif current_price >= take_profit:
                exits.append({
                    "symbol": symbol,
                    "action": "take_profit",
                    "reason": f"Take profit hit (${current_price:.2f} >= ${take_profit:.2f})",
                    "pnl_pct": pnl_pct,
                })
            
            # Trailing stop update
            trailing_pct = self.config.get("trailing_stop_pct", 0.015)
            if pnl_pct > trailing_pct:  # In profit, tighten stop
                new_stop = current_price * (1 - trailing_pct)
                if new_stop > stop_loss:
                    if symbol.replace("/", "") in self.position_entries:
                        self.position_entries[symbol.replace("/", "")]["stop_loss"] = new_stop
                        logger.info(f"Trailing stop raised for {symbol}: ${new_stop:.2f}")
        
        return exits
    
    def get_portfolio_summary(self) -> dict:
        equity = self.broker.get_equity()
        positions = self.broker.get_positions()
        crypto_pos = [p for p in positions if "/" in p.symbol or p.symbol.endswith("USD")]
        
        total_value = sum(abs(float(p.market_value)) for p in crypto_pos)
        total_pnl = sum(float(p.unrealized_pl) for p in crypto_pos)
        
        return {
            "equity": equity,
            "crypto_positions": len(crypto_pos),
            "crypto_value": round(total_value, 2),
            "crypto_pct": round(total_value / equity * 100, 1) if equity > 0 else 0,
            "unrealized_pnl": round(total_pnl, 2),
            "daily_realized_pnl": round(self.daily_pnl, 2),
            "daily_trades": self.daily_trades,
        }
