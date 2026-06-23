"""
Performance Tracking Module - Tracks strategy profitability
"""
import json
import os
import logging
from datetime import datetime, date
from typing import Dict, List

logger = logging.getLogger(__name__)


class PerformanceTracker:
    """Track and analyze trading performance by strategy."""
    
    def __init__(self, log_file: str = "logs/performance.json"):
        self.log_file = log_file
        self.trades: List[dict] = []
        self.strategy_stats: Dict[str, dict] = {}
        self._load()
    
    def _load(self):
        """Load existing performance data."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r") as f:
                    data = json.load(f)
                    self.trades = data.get("trades", [])
                    self.strategy_stats = data.get("strategy_stats", {})
            except Exception as e:
                logger.error(f"Failed to load performance data: {e}")
    
    def _save(self):
        """Save performance data."""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, "w") as f:
            json.dump({
                "trades": self.trades,
                "strategy_stats": self.strategy_stats,
                "last_updated": datetime.now().isoformat(),
            }, f, indent=2)
    
    def record_trade(self, trade: dict):
        """Record a completed trade."""
        self.trades.append(trade)
        strategy = trade.get("strategy", "unknown")
        
        if strategy not in self.strategy_stats:
            self.strategy_stats[strategy] = {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "total_pnl": 0.0,
                "total_profit": 0.0,
                "total_loss": 0.0,
                "max_win": 0.0,
                "max_loss": 0.0,
                "started": datetime.now().isoformat(),
            }
        
        stats = self.strategy_stats[strategy]
        pnl = trade.get("pnl", 0.0)
        stats["total_trades"] += 1
        stats["total_pnl"] += pnl
        
        if pnl >= 0:
            stats["winning_trades"] += 1
            stats["total_profit"] += pnl
            stats["max_win"] = max(stats["max_win"], pnl)
        else:
            stats["losing_trades"] += 1
            stats["total_loss"] += pnl
            stats["max_loss"] = min(stats["max_loss"], pnl)
        
        self._save()
    
    def get_strategy_report(self, strategy: str) -> dict:
        """Get detailed report for a strategy."""
        stats = self.strategy_stats.get(strategy, {})
        if not stats or stats.get("total_trades", 0) == 0:
            return {"strategy": strategy, "status": "no trades yet"}
        
        total = stats["total_trades"]
        wins = stats["winning_trades"]
        losses = stats["losing_trades"]
        
        report = {
            "strategy": strategy,
            "total_trades": total,
            "win_rate": round(wins / total * 100, 2) if total > 0 else 0,
            "total_pnl": round(stats["total_pnl"], 2),
            "avg_pnl_per_trade": round(stats["total_pnl"] / total, 2) if total > 0 else 0,
            "profit_factor": round(stats["total_profit"] / abs(stats["total_loss"]), 2) if stats["total_loss"] != 0 else float("inf"),
            "max_win": round(stats["max_win"], 2),
            "max_loss": round(stats["max_loss"], 2),
            "winning_trades": wins,
            "losing_trades": losses,
        }
        return report
    
    def get_all_reports(self) -> list:
        """Get reports for all strategies."""
        return [self.get_strategy_report(s) for s in self.strategy_stats]
    
    def get_best_strategy(self) -> str:
        """Return the most profitable strategy name."""
        best = None
        best_pnl = float("-inf")
        for name, stats in self.strategy_stats.items():
            if stats.get("total_trades", 0) >= 5 and stats.get("total_pnl", 0) > best_pnl:
                best = name
                best_pnl = stats["total_pnl"]
        return best
    
    def should_switch_strategy(self, current_strategy: str, min_trades: int = 10) -> bool:
        """Check if current strategy should be abandoned."""
        stats = self.strategy_stats.get(current_strategy, {})
        if stats.get("total_trades", 0) < min_trades:
            return False  # Not enough data
        if stats.get("total_pnl", 0) < 0:
            return True  # Strategy is losing money
        return False
