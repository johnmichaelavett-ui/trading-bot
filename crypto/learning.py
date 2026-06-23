"""
ADAPTIVE LEARNING MODULE - Self-governance brain
Tracks every trade, learns what works, adapts strategy parameters in real-time.
Goal: become consistently profitable or know exactly why we're not.
"""
import json
import os
import logging
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)

LEARNING_FILE = "logs/learning_state.json"


class LearningModule:
    """Learns from every trade to improve future decisions."""
    
    def __init__(self):
        self.trades: List[dict] = []
        self.symbol_stats: Dict[str, dict] = {}
        self.signal_stats: Dict[str, dict] = {}  # signal_type -> performance
        self.hourly_stats: Dict[int, dict] = {}  # hour -> performance
        self.indicator_accuracy: Dict[str, dict] = {}  # indicator -> hit rate
        self.regime: str = "unknown"  # bull/bear/sideways
        self.consecutive_losses: int = 0
        self.max_consecutive_losses: int = 0
        self.drawdown_mode: bool = False
        
        # Adaptive parameters (these get tuned by learning)
        self.params = {
            "min_signal_strength": 0.20,
            "min_rr_ratio": 1.5,           # Minimum risk:reward
            "stop_loss_atr_mult": 2.0,
            "take_profit_atr_mult": 3.0,
            "max_positions": 6,
            "position_size_pct": 0.06,
            "trailing_stop_pct": 0.012,
            "breakeven_trigger_pct": 0.008, # Move stop to breakeven after this gain
            "cooldown_after_loss": 60,       # Seconds to wait after a loss
            "max_daily_loss_pct": 0.02,
        }
        
        # Track banned symbols (too many losses)
        self.symbol_bans: Dict[str, datetime] = {}  # symbol -> ban_until
        
        self._load()
    
    def _load(self):
        if os.path.exists(LEARNING_FILE):
            try:
                with open(LEARNING_FILE) as f:
                    data = json.load(f)
                self.trades = data.get("trades", [])
                self.symbol_stats = data.get("symbol_stats", {})
                self.params = {**self.params, **data.get("params", {})}
                self.consecutive_losses = data.get("consecutive_losses", 0)
                self.regime = data.get("regime", "unknown")
                logger.info(f"Loaded learning state: {len(self.trades)} trades, regime={self.regime}")
            except Exception as e:
                logger.error(f"Error loading learning state: {e}")
    
    def _save(self):
        os.makedirs(os.path.dirname(LEARNING_FILE), exist_ok=True)
        with open(LEARNING_FILE, "w") as f:
            json.dump({
                "trades": self.trades[-500:],  # Keep last 500
                "symbol_stats": self.symbol_stats,
                "params": self.params,
                "consecutive_losses": self.consecutive_losses,
                "regime": self.regime,
                "last_updated": datetime.now().isoformat(),
            }, f, indent=2, default=str)
    
    # ==========================================
    # TRADE RECORDING & ANALYSIS
    # ==========================================
    
    def record_entry(self, symbol: str, price: float, qty: float, 
                     signal_strength: float, signal_reasons: list,
                     stop_loss: float, take_profit: float, atr: float):
        """Record a trade entry with all context."""
        trade = {
            "id": f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "symbol": symbol,
            "entry_price": price,
            "qty": qty,
            "entry_time": datetime.now().isoformat(),
            "entry_hour": datetime.now().hour,
            "signal_strength": signal_strength,
            "signal_reasons": signal_reasons,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "atr_at_entry": atr,
            "rr_ratio": (take_profit - price) / (price - stop_loss) if price > stop_loss else 0,
            "status": "open",
        }
        self.trades.append(trade)
        self._save()
        return trade["id"]
    
    def record_exit(self, symbol: str, exit_price: float, reason: str, pnl: float):
        """Record a trade exit and learn from it."""
        # Find the open trade
        trade = None
        for t in reversed(self.trades):
            if t["symbol"].replace("/","") == symbol.replace("/","") and t["status"] == "open":
                trade = t
                break
        
        if not trade:
            logger.warning(f"No open trade found for {symbol}")
            return
        
        trade["exit_price"] = exit_price
        trade["exit_time"] = datetime.now().isoformat()
        trade["exit_reason"] = reason
        trade["pnl"] = pnl
        trade["pnl_pct"] = (exit_price - trade["entry_price"]) / trade["entry_price"] * 100
        trade["hold_seconds"] = (datetime.now() - datetime.fromisoformat(trade["entry_time"])).total_seconds()
        trade["status"] = "closed"
        trade["win"] = pnl > 0
        
        # Learn from this trade
        self._learn_from_trade(trade)
        self._save()
        
        result = "WIN" if pnl > 0 else "LOSS"
        logger.info(f"LEARNING: {result} on {symbol} | PnL: ${pnl:.2f} ({trade['pnl_pct']:+.2f}%) | "
                    f"Reason: {reason} | Signal was: {trade['signal_strength']:.3f} | "
                    f"Hold: {trade['hold_seconds']/60:.0f}min | R:R was: {trade['rr_ratio']:.2f}")
    
    def _learn_from_trade(self, trade: dict):
        """Extract lessons from a completed trade."""
        symbol = trade["symbol"].replace("/", "")
        is_win = trade["win"]
        pnl = trade["pnl"]
        pnl_pct = trade["pnl_pct"]
        
        # === 1. SYMBOL TRACKING ===
        if symbol not in self.symbol_stats:
            self.symbol_stats[symbol] = {
                "total_trades": 0, "wins": 0, "losses": 0,
                "total_pnl": 0, "avg_win": 0, "avg_loss": 0,
                "best_trade": 0, "worst_trade": 0,
                "win_signals": [], "loss_signals": [],
            }
        stats = self.symbol_stats[symbol]
        stats["total_trades"] += 1
        stats["total_pnl"] += pnl
        
        if is_win:
            stats["wins"] += 1
            stats["best_trade"] = max(stats["best_trade"], pnl)
            wins = [t["pnl"] for t in self.trades if t.get("win") and t["symbol"].replace("/","") == symbol and t["status"] == "closed"]
            stats["avg_win"] = np.mean(wins) if wins else 0
            stats["win_signals"].append(trade.get("signal_strength", 0))
        else:
            stats["losses"] += 1
            stats["worst_trade"] = min(stats["worst_trade"], pnl)
            losses = [t["pnl"] for t in self.trades if not t.get("win") and t["symbol"].replace("/","") == symbol and t["status"] == "closed"]
            stats["avg_loss"] = np.mean(losses) if losses else 0
            stats["loss_signals"].append(trade.get("signal_strength", 0))
        
        # Ban symbol if 3+ consecutive losses
        recent_symbol_trades = [t for t in self.trades[-20:] 
                                if t["symbol"].replace("/","") == symbol and t["status"] == "closed"]
        recent_losses = sum(1 for t in recent_symbol_trades[-3:] if not t.get("win"))
        if recent_losses >= 3:
            ban_until = datetime.now() + timedelta(hours=2)
            self.symbol_bans[symbol] = ban_until
            logger.warning(f"BANNED {symbol} until {ban_until} (3 consecutive losses)")
        
        # === 2. CONSECUTIVE LOSS TRACKING ===
        if is_win:
            self.consecutive_losses = 0
            self.drawdown_mode = False
        else:
            self.consecutive_losses += 1
            self.max_consecutive_losses = max(self.max_consecutive_losses, self.consecutive_losses)
            if self.consecutive_losses >= 3:
                self.drawdown_mode = True
                logger.warning(f"DRAWDOWN MODE ACTIVATED ({self.consecutive_losses} consecutive losses)")
        
        # === 3. ADAPTIVE PARAMETER TUNING ===
        self._tune_parameters()
        
        # === 4. SIGNAL QUALITY ANALYSIS ===
        for reason in trade.get("signal_reasons", []):
            if isinstance(reason, (list, tuple)) and len(reason) >= 3:
                indicator = reason[0]
                if indicator not in self.indicator_accuracy:
                    self.indicator_accuracy[indicator] = {"correct": 0, "total": 0}
                self.indicator_accuracy[indicator]["total"] += 1
                if is_win:
                    self.indicator_accuracy[indicator]["correct"] += 1
        
        # === 5. HOURLY PERFORMANCE ===
        hour = trade.get("entry_hour", 0)
        if hour not in self.hourly_stats:
            self.hourly_stats[hour] = {"trades": 0, "wins": 0, "pnl": 0}
        self.hourly_stats[hour]["trades"] += 1
        self.hourly_stats[hour]["pnl"] += pnl
        if is_win:
            self.hourly_stats[hour]["wins"] += 1
    
    def _tune_parameters(self):
        """Auto-tune parameters based on recent performance."""
        closed = [t for t in self.trades if t["status"] == "closed"]
        if len(closed) < 5:
            return  # Need more data
        
        recent = closed[-20:]  # Last 20 trades
        wins = [t for t in recent if t.get("win")]
        losses = [t for t in recent if not t.get("win")]
        
        win_rate = len(wins) / len(recent) if recent else 0
        avg_win = np.mean([t["pnl"] for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t["pnl"] for t in losses])) if losses else 1
        
        # === ADJUST SIGNAL THRESHOLD ===
        if win_rate < 0.40:
            # Losing too much - be more selective
            self.params["min_signal_strength"] = min(0.50, self.params["min_signal_strength"] + 0.03)
            logger.info(f"TUNE: Raised min signal to {self.params['min_signal_strength']:.2f} (win rate {win_rate:.0%})")
        elif win_rate > 0.65:
            # Winning a lot - can be slightly more aggressive
            self.params["min_signal_strength"] = max(0.15, self.params["min_signal_strength"] - 0.02)
            logger.info(f"TUNE: Lowered min signal to {self.params['min_signal_strength']:.2f} (win rate {win_rate:.0%})")
        
        # === ADJUST R:R RATIO ===
        if avg_loss > avg_win * 1.5:
            # Losses too big relative to wins - tighten stops, widen targets
            self.params["stop_loss_atr_mult"] = max(1.0, self.params["stop_loss_atr_mult"] - 0.2)
            self.params["take_profit_atr_mult"] = min(5.0, self.params["take_profit_atr_mult"] + 0.3)
            logger.info(f"TUNE: Tightened SL to {self.params['stop_loss_atr_mult']:.1f}x ATR, "
                       f"widened TP to {self.params['take_profit_atr_mult']:.1f}x ATR")
        
        # === ADJUST POSITION SIZE ===
        if self.drawdown_mode:
            self.params["position_size_pct"] = max(0.02, self.params["position_size_pct"] * 0.8)
            self.params["max_positions"] = max(2, self.params["max_positions"] - 1)
            logger.info(f"TUNE: Drawdown mode - reduced size to {self.params['position_size_pct']:.1%}, "
                       f"max positions: {self.params['max_positions']}")
        elif win_rate > 0.55 and not self.drawdown_mode:
            self.params["position_size_pct"] = min(0.10, self.params["position_size_pct"] * 1.05)
            logger.info(f"TUNE: Winning - increased size to {self.params['position_size_pct']:.1%}")
    
    # ==========================================
    # DECISION SUPPORT
    # ==========================================
    
    def should_trade(self, symbol: str, signal_strength: float) -> tuple:
        """Learning-informed trade gate. Returns (allowed, reason)."""
        clean = symbol.replace("/", "")
        
        # Check symbol ban
        if clean in self.symbol_bans:
            ban_until = self.symbol_bans[clean]
            if isinstance(ban_until, str):
                ban_until = datetime.fromisoformat(ban_until)
            if datetime.now() < ban_until:
                return False, f"{symbol} banned until {ban_until.strftime('%H:%M')}"
            else:
                del self.symbol_bans[clean]
        
        # Check drawdown mode - require stronger signals
        if self.drawdown_mode:
            threshold = self.params["min_signal_strength"] * 1.5
            if signal_strength < threshold:
                return False, f"Drawdown mode: need signal > {threshold:.2f} (got {signal_strength:.2f})"
        
        # Check signal threshold
        if signal_strength < self.params["min_signal_strength"]:
            return False, f"Signal too weak: {signal_strength:.2f} < {self.params['min_signal_strength']:.2f}"
        
        # Check symbol win rate (need at least 5 trades)
        stats = self.symbol_stats.get(clean, {})
        if stats.get("total_trades", 0) >= 5:
            win_rate = stats["wins"] / stats["total_trades"]
            if win_rate < 0.30 and stats["total_pnl"] < 0:
                return False, f"{symbol} has {win_rate:.0%} win rate with ${stats['total_pnl']:.2f} total P/L"
        
        # Check consecutive losses cooldown
        if self.consecutive_losses >= 2:
            threshold = self.params["min_signal_strength"] * (1 + self.consecutive_losses * 0.15)
            if signal_strength < threshold:
                return False, f"{self.consecutive_losses} consecutive losses: need signal > {threshold:.2f}"
        
        return True, "OK"
    
    def get_position_params(self, symbol: str, signal_strength: float, atr: float, price: float) -> dict:
        """Get learning-adjusted position parameters."""
        # Base params
        sl_mult = self.params["stop_loss_atr_mult"]
        tp_mult = self.params["take_profit_atr_mult"]
        size_pct = self.params["position_size_pct"]
        
        # Scale size by signal strength
        scale = min(1.0, signal_strength / 0.5)
        if self.drawdown_mode:
            scale *= 0.6
        
        # Ensure minimum R:R
        min_rr = self.params["min_rr_ratio"]
        if tp_mult / sl_mult < min_rr:
            tp_mult = sl_mult * min_rr
        
        stop_loss = price - (atr * sl_mult)
        take_profit = price + (atr * tp_mult)
        rr_ratio = (take_profit - price) / (price - stop_loss) if price > stop_loss else 0
        
        # Reject if R:R is still bad
        if rr_ratio < 1.2:
            # Adjust to force minimum 1.5:1
            take_profit = price + (price - stop_loss) * 1.5
            rr_ratio = 1.5
        
        return {
            "position_size_pct": size_pct * scale,
            "stop_loss": round(stop_loss, 8),
            "take_profit": round(take_profit, 8),
            "trailing_stop_pct": self.params["trailing_stop_pct"],
            "breakeven_trigger_pct": self.params["breakeven_trigger_pct"],
            "rr_ratio": round(rr_ratio, 2),
        }
    
    def get_report(self) -> dict:
        """Full learning report."""
        closed = [t for t in self.trades if t["status"] == "closed"]
        wins = [t for t in closed if t.get("win")]
        losses = [t for t in closed if not t.get("win")]
        
        total_pnl = sum(t.get("pnl", 0) for t in closed)
        
        report = {
            "total_trades": len(closed),
            "open_trades": sum(1 for t in self.trades if t["status"] == "open"),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": f"{len(wins)/len(closed)*100:.1f}%" if closed else "N/A",
            "total_pnl": f"${total_pnl:.2f}",
            "avg_win": f"${np.mean([t['pnl'] for t in wins]):.2f}" if wins else "N/A",
            "avg_loss": f"${np.mean([t['pnl'] for t in losses]):.2f}" if losses else "N/A",
            "profit_factor": round(sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses)), 2) if losses and sum(t["pnl"] for t in losses) != 0 else "inf",
            "consecutive_losses": self.consecutive_losses,
            "max_consecutive_losses": self.max_consecutive_losses,
            "drawdown_mode": self.drawdown_mode,
            "regime": self.regime,
            "current_params": self.params,
            "banned_symbols": {k: str(v) for k, v in self.symbol_bans.items()},
            "symbol_performance": {
                k: {
                    "trades": v["total_trades"],
                    "win_rate": f"{v['wins']/v['total_trades']*100:.0f}%" if v["total_trades"] > 0 else "N/A",
                    "pnl": f"${v['total_pnl']:.2f}",
                } for k, v in sorted(self.symbol_stats.items(), key=lambda x: x[1].get("total_pnl", 0), reverse=True)
            },
        }
        return report
