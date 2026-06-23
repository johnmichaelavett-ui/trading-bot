"""
CRYPTO TRADING ENGINE - Multi-Agent Orchestrator
Coordinates Scanner, Technical, Risk, and Executor agents
Runs 24/7 on all available crypto pairs
"""
import os
import sys
import logging
import time
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.broker import AlpacaBroker
from core.performance import PerformanceTracker
from crypto.indicators import compute_all_indicators
from crypto.agents.scanner import ScannerAgent
from crypto.agents.technical import TechnicalAgent
from crypto.agents.risk_agent import CryptoRiskAgent
from crypto.agents.executor import ExecutorAgent
from crypto.agents.aggregator import SignalAggregator
from crypto.config import (
    ALL_PAIRS, TIER1_PAIRS, TIER2_PAIRS, TIER3_PAIRS,
    SCAN_INTERVAL_SECONDS, MAX_CONCURRENT_POSITIONS,
    AGENT_WEIGHTS, MIN_SIGNAL_STRENGTH
)

logger = logging.getLogger(__name__)


class CryptoEngine:
    """Multi-agent crypto trading engine."""
    
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        # Core
        self.broker = AlpacaBroker(api_key, secret_key, paper)
        self.performance = PerformanceTracker("logs/crypto_performance.json")
        
        # Agents
        self.scanner = ScannerAgent(self.broker)
        self.technical = TechnicalAgent()
        self.risk_agent = CryptoRiskAgent(self.broker, {
            "max_daily_loss_pct": 0.03,
            "max_concurrent_positions": MAX_CONCURRENT_POSITIONS,
            "max_portfolio_crypto_pct": 0.50,
            "max_single_position_pct": 0.08,
            "min_signal_strength": MIN_SIGNAL_STRENGTH,
            "trailing_stop_pct": 0.015,
            "emergency_stop_pct": 0.05,
            "min_order_value": 10,
        })
        self.executor = ExecutorAgent(self.broker, self.risk_agent)
        self.aggregator = SignalAggregator({"agent_weights": AGENT_WEIGHTS})
        
        # State
        self.running = False
        self.cycle_count = 0
        self.bars_cache = {}  # symbol -> {bars, last_updated}
        self.higher_tf_cache = {}  # symbol -> {bars, last_updated}
        
        logger.info("=" * 60)
        logger.info("  CRYPTO ENGINE INITIALIZED")
        logger.info(f"  Pairs monitored: {len(ALL_PAIRS)}")
        logger.info(f"  Equity: ${self.broker.get_equity():,.2f}")
        logger.info(f"  Agents: Scanner, Technical, Risk, Executor, Aggregator")
        logger.info("=" * 60)
    
    def _fetch_bars(self, symbol: str, timeframe: str = "5Min", 
                    limit: int = 100, cache_seconds: int = 60) -> pd.DataFrame:
        """Fetch and cache OHLCV bars for a symbol."""
        cache_key = f"{symbol}_{timeframe}"
        cached = self.bars_cache.get(cache_key)
        
        if cached and (datetime.now() - cached["updated"]).seconds < cache_seconds:
            return cached["bars"]
        
        try:
            # Use the DataFrame method for reliable parsing
            df = self.broker.get_crypto_bars_df(
                symbol, timeframe,
                start=datetime.now() - timedelta(days=7),
                limit=limit
            )
            
            if df is None or len(df) < 5:
                return None
            
            # Compute indicators
            df = compute_all_indicators(df)
            
            self.bars_cache[cache_key] = {"bars": df, "updated": datetime.now()}
            return df
            
        except Exception as e:
            logger.error(f"Error fetching bars for {symbol}: {e}")
            return None
    
    def run_scan_cycle(self):
        """Phase 1: Scan all pairs for opportunities."""
        logger.info(f"--- SCAN CYCLE {self.cycle_count} ---")
        
        # Fetch bars for all pairs
        all_bars = {}
        for symbol in ALL_PAIRS:
            bars = self._fetch_bars(symbol, "5Min", limit=100)
            if bars is not None:
                all_bars[symbol] = bars
        
        logger.info(f"Got data for {len(all_bars)}/{len(ALL_PAIRS)} pairs")
        
        # Scanner agent ranks opportunities
        opportunities = self.scanner.scan_all(all_bars)
        return opportunities, all_bars
    
    def run_analysis_cycle(self, opportunities: list, all_bars: dict):
        """Phase 2: Deep analysis on top opportunities."""
        actions = []
        
        # Analyze top opportunities
        for opp in opportunities[:8]:  # Top 8 scanners
            symbol = opp["symbol"]
            bars = all_bars.get(symbol)
            
            if bars is None:
                continue
            
            # Get higher timeframe for multi-TF
            htf_bars = self._fetch_bars(symbol, "1Hour", limit=50, cache_seconds=300)
            if htf_bars is not None:
                htf_bars = compute_all_indicators(htf_bars)
            
            # Technical analysis
            tech_signal = self.technical.analyze(symbol, bars, htf_bars)
            
            # Aggregate signals
            combined = self.aggregator.aggregate(symbol, opp, tech_signal)
            
            # Add ATR for position sizing
            if "atr" in bars.columns and not bars["atr"].isna().all():
                combined["atr"] = float(bars["atr"].iloc[-1])
            
            if combined["action"] == "buy":
                combined["price"] = float(bars["close"].iloc[-1])
                actions.append(combined)
        
        return actions
    
    def run_execution_cycle(self, actions: list):
        """Phase 3: Execute trades through risk agent + executor."""
        executed = []
        
        for signal in actions:
            symbol = signal["symbol"]
            
            # Risk check
            allowed, reason = self.risk_agent.can_open_position(
                symbol, signal["signal_strength"]
            )
            
            if not allowed:
                logger.info(f"BLOCKED: {symbol} - {reason}")
                continue
            
            # Calculate position size
            position_value = self.risk_agent.calculate_position_size(
                symbol, signal["signal_strength"]
            )
            
            if position_value < 10:
                logger.info(f"SKIP: {symbol} - Position too small (${position_value:.2f})")
                continue
            
            # Execute!
            result = self.executor.execute_buy(symbol, signal, position_value)
            
            if result["success"]:
                executed.append(result)
                logger.info(f"TRADE OPENED: {symbol} | ${position_value:.2f} | "
                           f"Signal: {signal['signal_strength']:.3f}")
                
                # Record for performance
                self.performance.record_trade({
                    "symbol": symbol,
                    "side": "buy",
                    "price": result["fill_price"],
                    "value": position_value,
                    "signal_strength": signal["signal_strength"],
                    "strategy": "crypto_multi_agent",
                    "time": datetime.now().isoformat(),
                    "pnl": 0,  # Will update on close
                })
        
        return executed
    
    def run_exit_cycle(self):
        """Phase 4: Check all positions for exit conditions."""
        positions = self.broker.get_positions()
        crypto_positions = [p for p in positions if "/" in p.symbol or 
                           p.symbol.endswith("USD") and p.symbol != "USD"]
        
        if not crypto_positions:
            return []
        
        exits = self.risk_agent.check_position_health(crypto_positions)
        closed = []
        
        for exit_signal in exits:
            symbol = exit_signal["symbol"]
            result = self.executor.execute_sell(symbol, exit_signal["reason"])
            if result["success"]:
                closed.append(result)
                
                # Update performance
                self.performance.record_trade({
                    "symbol": symbol,
                    "side": "sell",
                    "pnl": result["pnl"],
                    "reason": exit_signal["reason"],
                    "time": datetime.now().isoformat(),
                    "strategy": "crypto_multi_agent",
                })
                
                # Update aggregator weights based on outcome
                if result["pnl"] > 0:
                    self.aggregator.update_weights("technical", True)
                    self.aggregator.update_weights("scanner", True)
                else:
                    self.aggregator.update_weights("technical", False)
                    self.aggregator.update_weights("scanner", False)
        
        # Also check technical exits (re-analyze existing positions)
        for pos in crypto_positions:
            symbol = pos.symbol
            # Format symbol for API
            if "/" not in symbol:
                api_symbol = symbol[:-3] + "/" + symbol[-3:]
            else:
                api_symbol = symbol
            
            bars = self._fetch_bars(api_symbol, "5Min", limit=50)
            if bars is None:
                continue
            
            tech_signal = self.technical.analyze(api_symbol, bars)
            
            # Strong sell signal on existing position
            pnl_pct = float(pos.unrealized_plpc)
            if tech_signal["signal_strength"] < -0.3 and pnl_pct > 0:
                result = self.executor.execute_sell(symbol, "Technical reversal signal")
                if result["success"]:
                    closed.append(result)
        
        return closed
    
    def run_full_cycle(self):
        """Run complete trading cycle."""
        self.cycle_count += 1
        start = time.time()
        
        try:
            # 1. Scan
            opportunities, all_bars = self.run_scan_cycle()
            
            # 2. Analyze
            actions = self.run_analysis_cycle(opportunities, all_bars)
            
            # 3. Execute entries
            entries = self.run_execution_cycle(actions)
            
            # 4. Check exits
            exits = self.run_exit_cycle()
            
            elapsed = time.time() - start
            
            # Log cycle summary
            if entries or exits:
                logger.info(f"Cycle {self.cycle_count}: "
                           f"Scanned={len(all_bars)} | Opportunities={len(opportunities)} | "
                           f"Entries={len(entries)} | Exits={len(exits)} | "
                           f"Time={elapsed:.1f}s")
            
            # Periodic full status
            if self.cycle_count % 5 == 0:
                summary = self.risk_agent.get_portfolio_summary()
                logger.info(f"PORTFOLIO: Equity=${summary['equity']:,.2f} | "
                           f"Crypto={summary['crypto_positions']} pos (${summary['crypto_value']:,.2f}, "
                           f"{summary['crypto_pct']}%) | "
                           f"Unrealized=${summary['unrealized_pnl']:,.2f} | "
                           f"Daily PnL=${summary['daily_realized_pnl']:,.2f}")
            
        except Exception as e:
            logger.error(f"Cycle error: {e}", exc_info=True)
    
    def run(self, interval: int = None):
        """Main loop."""
        if interval is None:
            interval = SCAN_INTERVAL_SECONDS
        
        self.running = True
        logger.info(f"CRYPTO ENGINE STARTED (interval={interval}s, pairs={len(ALL_PAIRS)})")
        
        # Initial status
        summary = self.risk_agent.get_portfolio_summary()
        logger.info(f"Starting equity: ${summary['equity']:,.2f}")
        
        while self.running:
            try:
                self.run_full_cycle()
                time.sleep(interval)
            except KeyboardInterrupt:
                logger.info("Stopping...")
                self.running = False
            except Exception as e:
                logger.error(f"Engine error: {e}", exc_info=True)
                time.sleep(60)
        
        logger.info("Crypto engine stopped")
    
    def stop(self):
        self.running = False
    
    def get_status(self) -> dict:
        summary = self.risk_agent.get_portfolio_summary()
        positions = self.broker.get_positions()
        
        pos_details = []
        for p in positions:
            pos_details.append({
                "symbol": p.symbol,
                "qty": float(p.qty),
                "entry": float(p.avg_entry_price),
                "current": float(p.current_price),
                "pnl": float(p.unrealized_pl),
                "pnl_pct": float(p.unrealized_plpc) * 100,
            })
        
        return {
            "engine": "crypto_multi_agent",
            "cycle": self.cycle_count,
            "running": self.running,
            "pairs_monitored": len(ALL_PAIRS),
            **summary,
            "positions": pos_details,
            "agent_weights": self.aggregator.weights,
        }
