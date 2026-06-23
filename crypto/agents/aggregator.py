"""
SIGNAL AGGREGATOR - Combines signals from all agents
Weighted scoring with dynamic weight adjustment based on performance
"""
import logging
from datetime import datetime
from typing import Dict, List

logger = logging.getLogger(__name__)


class SignalAggregator:
    """Aggregates signals from multiple agents into final trading decisions."""
    
    def __init__(self, config: dict):
        self.weights = dict(config.get("agent_weights", {
            "scanner": 0.15,
            "technical": 0.35,
            "momentum": 0.25,
            "volume": 0.25,
        }))
        self.weight_history = []
        self.signal_log = []
    
    def aggregate(self, symbol: str, scanner_signal: dict, 
                  technical_signal: dict) -> dict:
        """Combine all agent signals into a final decision.
        
        Returns: {action, strength, confidence, reasoning}
        """
        # Extract scores from each agent
        scanner_score = scanner_signal.get("score", 0) / 100  # Normalize to 0-1
        
        tech_strength = technical_signal.get("signal_strength", 0)  # -1 to 1
        tech_confidence = technical_signal.get("confidence", 0)
        
        # Weighted combination
        w = self.weights
        
        # Scanner provides direction bias (positive = bullish)
        scanner_direction = scanner_score * 0.5  # Convert to -0.5 to +0.5 range
        
        # Technical is the primary signal
        tech_weighted = tech_strength * w.get("technical", 0.35)
        scanner_weighted = scanner_direction * w.get("scanner", 0.15)
        
        # Volume and momentum are embedded in technical for now
        # (they'll be separate agents when we add more data sources)
        
        # Combined signal
        combined_strength = tech_weighted + scanner_weighted
        
        # Normalize to -1 to +1
        max_possible = sum(w.values()) * 0.5
        if max_possible > 0:
            combined_strength = combined_strength / max_possible
        
        combined_strength = max(-1.0, min(1.0, combined_strength))
        
        # Combined confidence
        combined_confidence = tech_confidence * 0.7 + scanner_score * 0.3
        
        # Determine action
        if combined_strength > 0.10 and combined_confidence > 0.3:
            action = "buy"
        elif combined_strength < -0.10 and combined_confidence > 0.3:
            action = "sell"
        else:
            action = "hold"
        
        # Build reasoning
        tech_signals = technical_signal.get("signals", [])
        scanner_signals = scanner_signal.get("signals", [])
        
        top_reasons = []
        for cat, direction, reason in tech_signals[:3]:
            top_reasons.append(f"[{cat}] {reason}")
        for sig in scanner_signals[:2]:
            top_reasons.append(f"[scanner] {sig}")
        
        result = {
            "symbol": symbol,
            "action": action,
            "signal_strength": round(combined_strength, 4),
            "confidence": round(combined_confidence, 4),
            "scanner_score": round(scanner_score, 4),
            "technical_strength": round(tech_strength, 4),
            "technical_confidence": round(tech_confidence, 4),
            "reasoning": top_reasons,
            "timestamp": datetime.now().isoformat(),
            "atr": technical_signal.get("atr", 0),
        }
        
        self.signal_log.append(result)
        
        if action != "hold":
            logger.info(f"AGGREGATED SIGNAL: {symbol} -> {action.upper()} "
                       f"(strength={combined_strength:.3f}, conf={combined_confidence:.3f})")
            for r in top_reasons[:3]:
                logger.info(f"  {r}")
        
        return result
    
    def update_weights(self, agent_name: str, success: bool):
        """Dynamically adjust agent weights based on trade outcomes."""
        adjustment = 0.02 if success else -0.01
        
        if agent_name in self.weights:
            self.weights[agent_name] = max(0.05, min(0.50, 
                self.weights[agent_name] + adjustment))
            
            # Renormalize
            total = sum(self.weights.values())
            self.weights = {k: v/total for k, v in self.weights.items()}
            
            logger.info(f"Weights updated: {self.weights}")
