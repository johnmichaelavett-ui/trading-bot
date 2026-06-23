"""
SMART POSITION MANAGER - Protects profits aggressively
- Breakeven stop after small gain
- Trailing stop that ratchets up
- Time-based exits for stale positions
- Partial profit taking at milestones
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class PositionManager:
    """Actively manages open positions to maximize P/L."""
    
    def __init__(self, learning_module):
        self.learning = learning_module
        self.positions: Dict[str, dict] = {}  # symbol -> position_state
    
    def register_position(self, symbol: str, entry_price: float, qty: float,
                          stop_loss: float, take_profit: float, 
                          signal_strength: float, trade_id: str):
        """Register a new position for active management."""
        clean = symbol.replace("/", "")
        self.positions[clean] = {
            "symbol": symbol,
            "entry_price": entry_price,
            "qty": qty,
            "original_stop": stop_loss,
            "current_stop": stop_loss,
            "take_profit": take_profit,
            "signal_strength": signal_strength,
            "trade_id": trade_id,
            "entry_time": datetime.now(),
            "highest_price": entry_price,
            "breakeven_hit": False,
            "partial_taken": False,
            "trailing_active": False,
        }
        logger.info(f"[PM] Registered {symbol} | Entry: ${entry_price:.4f} | "
                    f"SL: ${stop_loss:.4f} | TP: ${take_profit:.4f} | "
                    f"R:R: {(take_profit-entry_price)/(entry_price-stop_loss):.2f}")
    
    def check_position(self, symbol: str, current_price: float) -> Optional[dict]:
        """Check a position and return exit signal if needed.
        Returns None if position is fine, or {action, reason} to exit.
        """
        clean = symbol.replace("/", "")
        pos = self.positions.get(clean)
        if not pos:
            return None
        
        entry = pos["entry_price"]
        pnl_pct = (current_price - entry) / entry
        
        # Update highest price
        if current_price > pos["highest_price"]:
            pos["highest_price"] = current_price
        
        # === 1. HARD STOP LOSS ===
        if current_price <= pos["current_stop"]:
            return {
                "action": "close",
                "reason": f"Stop loss hit (${current_price:.4f} <= ${pos['current_stop']:.4f})",
                "type": "stop_loss",
            }
        
        # === 2. TAKE PROFIT ===
        if current_price >= pos["take_profit"]:
            return {
                "action": "close",
                "reason": f"Take profit hit (${current_price:.4f} >= ${pos['take_profit']:.4f})",
                "type": "take_profit",
            }
        
        # === 3. BREAKEVEN STOP ===
        be_trigger = self.learning.params.get("breakeven_trigger_pct", 0.008)
        if pnl_pct >= be_trigger and not pos["breakeven_hit"]:
            # Move stop to breakeven + small buffer
            new_stop = entry * 1.001  # Breakeven + 0.1% buffer
            if new_stop > pos["current_stop"]:
                pos["current_stop"] = new_stop
                pos["breakeven_hit"] = True
                logger.info(f"[PM] {symbol} BREAKEVEN STOP set at ${new_stop:.4f} "
                           f"(was ${pos['original_stop']:.4f})")
        
        # === 4. TRAILING STOP (activates after 1.2% gain) ===
        trail_pct = self.learning.params.get("trailing_stop_pct", 0.012)
        if pnl_pct >= 0.012:
            pos["trailing_active"] = True
            # Trail from highest price
            trail_stop = pos["highest_price"] * (1 - trail_pct)
            if trail_stop > pos["current_stop"]:
                old_stop = pos["current_stop"]
                pos["current_stop"] = trail_stop
                logger.info(f"[PM] {symbol} TRAILING STOP raised: ${old_stop:.4f} -> ${trail_stop:.4f} "
                           f"(highest: ${pos['highest_price']:.4f}, gain: {pnl_pct*100:+.2f}%)")
        
        # === 5. TIME-BASED EXIT (stale position) ===
        hold_time = (datetime.now() - pos["entry_time"]).total_seconds()
        
        # If position is losing after 2 hours, tighten stop aggressively
        if hold_time > 7200 and pnl_pct < 0:
            tight_stop = entry * (1 - 0.005)  # 0.5% max loss for stale positions
            if tight_stop > pos["current_stop"]:
                pos["current_stop"] = tight_stop
                logger.info(f"[PM] {symbol} STALE POSITION - tightened stop to ${tight_stop:.4f}")
        
        # If position hasn't moved in 4 hours, close if not in good profit
        if hold_time > 14400 and pnl_pct < 0.005:
            return {
                "action": "close",
                "reason": f"Stale position ({hold_time/3600:.1f}h, only {pnl_pct*100:+.2f}%)",
                "type": "time_exit",
            }
        
        # === 6. REVERSAL DETECTION ===
        # If price dropped 60%+ from peak, exit
        if pos["highest_price"] > entry:
            from_peak = (current_price - pos["highest_price"]) / pos["highest_price"]
            gain_at_peak = (pos["highest_price"] - entry) / entry
            
            if gain_at_peak > 0.005 and from_peak < -0.006:
                # Gave back more than 60% of gains
                return {
                    "action": "close",
                    "reason": f"Reversal: peak was +{gain_at_peak*100:.2f}%, now {pnl_pct*100:+.2f}% (gave back {abs(from_peak/gain_at_peak)*100:.0f}%)",
                    "type": "reversal",
                }
        
        return None  # Position is fine
    
    def remove_position(self, symbol: str):
        """Remove a position from tracking."""
        clean = symbol.replace("/", "")
        if clean in self.positions:
            del self.positions[clean]
    
    def get_all_status(self) -> List[dict]:
        """Get status of all managed positions."""
        statuses = []
        for clean, pos in self.positions.items():
            statuses.append({
                "symbol": pos["symbol"],
                "entry": pos["entry_price"],
                "stop": pos["current_stop"],
                "target": pos["take_profit"],
                "highest": pos["highest_price"],
                "breakeven": pos["breakeven_hit"],
                "trailing": pos["trailing_active"],
                "hold_time": str(datetime.now() - pos["entry_time"]).split(".")[0],
            })
        return statuses
