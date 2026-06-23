"""
Trading Engine - Main orchestrator
Runs strategies, manages positions, handles scheduling
"""
import logging
import time
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List

from core.broker import AlpacaBroker
from core.risk_manager import RiskManager
from core.performance import PerformanceTracker
from strategies.orb_strategy import ORBStrategy
from strategies.rsi_mr_strategy import RSIMeanReversionStrategy

logger = logging.getLogger(__name__)


class TradingEngine:
    """Main trading engine - orchestrates everything."""
    
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        # Initialize broker
        self.broker = AlpacaBroker(api_key, secret_key, paper)
        
        # Initialize risk manager
        risk_config = {
            "max_daily_trades": 20,
            "max_daily_loss_pct": 0.02,
            "max_open_positions": 5,
            "max_position_size_pct": 0.05,
        }
        self.risk_manager = RiskManager(self.broker, risk_config)
        
        # Initialize performance tracker
        self.performance = PerformanceTracker("logs/performance.json")
        
        # Initialize strategies
        from config.settings import ORB_CONFIG, RSI_MR_CONFIG
        self.strategies = {
            "ORB": ORBStrategy(self.broker, self.risk_manager, ORB_CONFIG),
            "RSI_MR": RSIMeanReversionStrategy(self.broker, self.risk_manager, RSI_MR_CONFIG),
        }
        
        self.active_strategy = "ORB"  # Start with ORB
        self.strategy_start_time = datetime.now()
        self.running = False
        
        logger.info("Trading Engine initialized")
        logger.info(f"Active strategy: {self.active_strategy}")
        logger.info(f"Account equity: ${self.broker.get_equity():.2f}")
    
    def _is_market_hours(self) -> bool:
        """Check if within trading hours."""
        now = datetime.now()
        hour = now.hour
        # Trading window: 8 AM - 5 PM ET
        return 8 <= hour < 17
    
    def _log_status(self):
        """Log current status."""
        try:
            account = self.broker.get_account()
            positions = self.broker.get_positions()
            logger.info(f"=== STATUS ===")
            logger.info(f"Equity: ${float(account.equity):,.2f}")
            logger.info(f"Buying Power: ${float(account.buying_power):,.2f}")
            logger.info(f"P/L Today: ${float(account.equity) - 100000:.2f}")
            logger.info(f"Open Positions: {len(positions)}")
            logger.info(f"Active Strategy: {self.active_strategy}")
            for pos in positions:
                pnl = float(pos.unrealized_pl)
                logger.info(f"  {pos.symbol}: {pos.qty} shares @ ${float(pos.avg_entry_price):.2f} | P/L: ${pnl:.2f}")
        except Exception as e:
            logger.error(f"Status log error: {e}")
    
    def run_cycle(self):
        """Run one trading cycle (called periodically)."""
        if not self._is_market_hours():
            logger.debug("Outside trading hours, skipping cycle")
            return
        
        strategy = self.strategies.get(self.active_strategy)
        if not strategy or not strategy.enabled:
            logger.warning(f"Strategy {self.active_strategy} not available")
            return
        
        # 1. Check exits on existing positions
        strategy.check_exits()
        
        # 2. Look for new entry signals
        symbols = strategy.config.get("symbols", [])
        for symbol in symbols:
            signal = strategy.analyze(symbol)
            
            if signal["action"] != "hold":
                logger.info(f"[{strategy.name}] Signal for {symbol}: {signal}")
                executed = strategy.execute_signal(signal, symbol)
                if executed:
                    logger.info(f"Trade executed: {signal['action']} {symbol}")
        
        # 3. Check if we should rotate strategies
        self._check_strategy_rotation()
    
    def _check_strategy_rotation(self):
        """Check if we should switch strategies based on performance."""
        hours_active = (datetime.now() - self.strategy_start_time).total_seconds() / 3600
        
        from config.settings import STRATEGY_EVAL_HOURS, MIN_TRADES_FOR_EVAL
        
        if hours_active >= STRATEGY_EVAL_HOURS:
            report = self.performance.get_strategy_report(self.active_strategy)
            logger.info(f"Strategy evaluation for {self.active_strategy}: {report}")
            
            if self.performance.should_switch_strategy(self.active_strategy, MIN_TRADES_FOR_EVAL):
                # Switch to the other strategy
                other = [s for s in self.strategies if s != self.active_strategy]
                if other:
                    old = self.active_strategy
                    self.active_strategy = other[0]
                    self.strategy_start_time = datetime.now()
                    logger.warning(f"STRATEGY SWITCH: {old} -> {self.active_strategy}")
    
    def run(self, interval_seconds: int = 30):
        """Main trading loop."""
        self.running = True
        logger.info(f"Starting trading engine (interval={interval_seconds}s)")
        self._log_status()
        
        cycle_count = 0
        while self.running:
            try:
                cycle_count += 1
                
                # Log status every 10 cycles
                if cycle_count % 10 == 0:
                    self._log_status()
                
                self.run_cycle()
                time.sleep(interval_seconds)
                
            except KeyboardInterrupt:
                logger.info("Shutting down...")
                self.running = False
            except Exception as e:
                logger.error(f"Error in trading cycle: {e}", exc_info=True)
                time.sleep(60)  # Back off on error
        
        logger.info("Trading engine stopped")
    
    def stop(self):
        """Stop the engine."""
        self.running = False
    
    def get_status(self) -> dict:
        """Get full system status."""
        account = self.broker.get_account()
        positions = self.broker.get_positions()
        
        return {
            "timestamp": datetime.now().isoformat(),
            "equity": float(account.equity),
            "buying_power": float(account.buying_power),
            "positions": [{
                "symbol": p.symbol,
                "qty": float(p.qty),
                "entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "pnl": float(p.unrealized_pl),
                "pnl_pct": float(p.unrealized_plpc) * 100,
            } for p in positions],
            "active_strategy": self.active_strategy,
            "daily_summary": self.risk_manager.get_daily_summary(),
            "strategy_reports": self.performance.get_all_reports(),
        }
