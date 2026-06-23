"""
CRYPTO ENGINE V2 - Self-Governing Profitable Trading Bot
Key improvements over V1:
- Learning module adapts parameters based on win/loss patterns
- Smart position manager with breakeven, trailing stops, reversal detection
- Minimum R:R enforcement (no more 0.4:1 garbage)
- Symbol banning after repeated losses
- Drawdown mode for capital preservation
- Time-based exits for stale positions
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

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.broker import AlpacaBroker
from crypto.indicators import compute_all_indicators
from crypto.agents.scanner import ScannerAgent
from crypto.agents.technical import TechnicalAgent
from crypto.agents.aggregator import SignalAggregator
from crypto.learning import LearningModule
from crypto.position_manager import PositionManager
from crypto.config import (
    ALL_PAIRS, TIER1_PAIRS, TIER2_PAIRS,
    SCAN_INTERVAL_SECONDS, AGENT_WEIGHTS
)

logger = logging.getLogger(__name__)


class CryptoEngineV2:
    """Self-governing crypto trading engine with adaptive learning."""
    
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        self.broker = AlpacaBroker(api_key, secret_key, paper)
        
        # Intelligence layer
        self.learning = LearningModule()
        self.position_mgr = PositionManager(self.learning)
        
        # Analysis agents
        self.scanner = ScannerAgent(self.broker)
        self.technical = TechnicalAgent()
        self.aggregator = SignalAggregator({"agent_weights": AGENT_WEIGHTS})
        
        # State
        self.running = False
        self.cycle_count = 0
        self.bars_cache = {}
        self.last_trade_time = datetime.min
        
        equity = self.broker.get_equity()
        logger.info("=" * 65)
        logger.info("  CRYPTO ENGINE V2 - SELF-GOVERNING MODE")
        logger.info(f"  Equity: ${equity:,.2f}")
        logger.info(f"  Pairs: {len(ALL_PAIRS)}")
        logger.info(f"  Learning state: {len(self.learning.trades)} past trades")
        logger.info(f"  Regime: {self.learning.regime}")
        logger.info(f"  Drawdown mode: {self.learning.drawdown_mode}")
        logger.info(f"  Min signal: {self.learning.params['min_signal_strength']:.2f}")
        logger.info(f"  Min R:R: {self.learning.params['min_rr_ratio']:.1f}")
        logger.info("=" * 65)
    
    def _fetch_bars(self, symbol: str, timeframe: str = "5Min",
                    limit: int = 100, cache_seconds: int = 45) -> pd.DataFrame:
        cache_key = f"{symbol}_{timeframe}"
        cached = self.bars_cache.get(cache_key)
        if cached and (datetime.now() - cached["updated"]).seconds < cache_seconds:
            return cached["bars"]
        try:
            df = self.broker.get_crypto_bars_df(symbol, timeframe,
                start=datetime.now() - timedelta(days=7), limit=limit)
            if df is None or len(df) < 20:
                return None
            df = compute_all_indicators(df)
            self.bars_cache[cache_key] = {"bars": df, "updated": datetime.now()}
            return df
        except Exception as e:
            logger.debug(f"Bars error {symbol}: {e}")
            return None
    
    def _detect_regime(self, all_bars: dict):
        """Detect overall market regime from major pairs."""
        bullish = 0
        bearish = 0
        for sym in TIER1_PAIRS + TIER2_PAIRS[:3]:
            bars = all_bars.get(sym)
            if bars is None or len(bars) < 30:
                continue
            latest = bars.iloc[-1]
            # Check trend
            if latest.get("ema_ribbon_bull", 0) > 0:
                bullish += 1
            elif "ema_5" in bars.columns and "ema_21" in bars.columns:
                if float(latest["ema_5"]) < float(latest["ema_21"]):
                    bearish += 1
            # Check momentum
            rsi = float(latest.get("rsi_14", 50))
            if rsi > 55:
                bullish += 0.5
            elif rsi < 45:
                bearish += 0.5
        
        if bullish > bearish * 1.5:
            self.learning.regime = "bullish"
        elif bearish > bullish * 1.5:
            self.learning.regime = "bearish"
        else:
            self.learning.regime = "sideways"
    
    def phase_scan(self) -> tuple:
        """Phase 1: Scan all pairs."""
        all_bars = {}
        for symbol in ALL_PAIRS:
            bars = self._fetch_bars(symbol, "5Min", 100)
            if bars is not None:
                all_bars[symbol] = bars
        
        # Detect market regime
        self._detect_regime(all_bars)
        
        opportunities = self.scanner.scan_all(all_bars)
        return opportunities, all_bars
    
    def phase_analyze(self, opportunities: list, all_bars: dict) -> list:
        """Phase 2: Deep analysis on top opportunities with learning filter."""
        candidates = []
        
        for opp in opportunities[:10]:
            symbol = opp["symbol"]
            bars = all_bars.get(symbol)
            if bars is None:
                continue
            
            # Multi-timeframe
            htf = self._fetch_bars(symbol, "1Hour", 50, cache_seconds=300)
            if htf is not None:
                htf = compute_all_indicators(htf)
            
            # Technical analysis
            tech = self.technical.analyze(symbol, bars, htf)
            
            # Aggregate
            combined = self.aggregator.aggregate(symbol, opp, tech)
            
            if combined["action"] != "buy":
                continue
            
            # LEARNING GATE - most important filter
            allowed, reason = self.learning.should_trade(symbol, combined["signal_strength"])
            if not allowed:
                logger.debug(f"[LEARN] Blocked {symbol}: {reason}")
                continue
            
            # Get ATR for position sizing
            atr = float(bars["atr"].iloc[-1]) if "atr" in bars.columns and not pd.isna(bars["atr"].iloc[-1]) else None
            if atr is None or atr <= 0:
                atr = float(bars["close"].iloc[-1]) * 0.015  # Default 1.5%
            
            combined["atr"] = atr
            combined["price"] = float(bars["close"].iloc[-1])
            candidates.append(combined)
        
        # Sort by signal strength (best first)
        candidates.sort(key=lambda x: x["signal_strength"], reverse=True)
        return candidates
    
    def phase_execute(self, candidates: list) -> list:
        """Phase 3: Execute with learning-adjusted parameters."""
        executed = []
        
        # Check how many positions we can open
        positions = self.broker.get_positions()
        crypto_pos = [p for p in positions if "/" in p.symbol or p.symbol.endswith("USD")]
        max_pos = int(self.learning.params.get("max_positions", 6))
        slots_available = max_pos - len(crypto_pos)
        
        if slots_available <= 0:
            return []
        
        # Cooldown after loss
        cooldown = self.learning.params.get("cooldown_after_loss", 60)
        if self.learning.consecutive_losses > 0:
            since_last = (datetime.now() - self.last_trade_time).total_seconds()
            if since_last < cooldown * self.learning.consecutive_losses:
                logger.info(f"[COOLDOWN] Waiting {cooldown * self.learning.consecutive_losses - since_last:.0f}s after {self.learning.consecutive_losses} losses")
                return []
        
        equity = self.broker.get_equity()
        
        # Check portfolio allocation
        crypto_value = sum(abs(float(p.market_value)) for p in crypto_pos)
        max_crypto = equity * 0.50
        
        for signal in candidates[:slots_available]:
            symbol = signal["symbol"]
            price = signal["price"]
            atr = signal["atr"]
            
            # Already holding?
            if any(p.symbol.replace("/","") == symbol.replace("/","") for p in crypto_pos):
                continue
            
            # Get learning-adjusted params
            pos_params = self.learning.get_position_params(
                symbol, signal["signal_strength"], atr, price
            )
            
            # Calculate dollar amount
            position_value = equity * pos_params["position_size_pct"]
            position_value = min(position_value, max_crypto - crypto_value)
            
            if position_value < 15:
                continue
            
            # Round notional to 2 decimal places (Alpaca requirement)
            position_value = round(position_value, 2)
            
            # ENFORCE MINIMUM R:R
            rr = pos_params["rr_ratio"]
            if rr < 1.2:
                logger.info(f"[REJECT] {symbol} R:R too low ({rr:.2f})")
                continue
            
            # Execute
            try:
                logger.info(f"[EXECUTE] {symbol} | ${position_value:.2f} | Signal: {signal['signal_strength']:.3f} | R:R: {rr:.2f}")
                
                order = self.broker.market_buy(symbol, notional=position_value)
                
                # Wait for fill
                filled_price = None
                for _ in range(15):
                    time.sleep(1)
                    o = self.broker.trading_client.get_order_by_id(order.id)
                    if o.filled_avg_price:
                        filled_price = float(o.filled_avg_price)
                        filled_qty = float(o.filled_qty) if o.filled_qty else position_value / filled_price
                        break
                    if "CANCEL" in str(o.status) or "REJECT" in str(o.status):
                        break
                
                if filled_price:
                    # Recalculate stops from actual fill price
                    pos_params = self.learning.get_position_params(
                        symbol, signal["signal_strength"], atr, filled_price
                    )
                    
                    # Record in learning module
                    trade_id = self.learning.record_entry(
                        symbol, filled_price, filled_qty,
                        signal["signal_strength"],
                        signal.get("reasoning", []),
                        pos_params["stop_loss"],
                        pos_params["take_profit"],
                        atr
                    )
                    
                    # Register with position manager
                    self.position_mgr.register_position(
                        symbol, filled_price, filled_qty,
                        pos_params["stop_loss"],
                        pos_params["take_profit"],
                        signal["signal_strength"],
                        trade_id
                    )
                    
                    self.last_trade_time = datetime.now()
                    crypto_value += position_value
                    
                    executed.append({
                        "symbol": symbol,
                        "price": filled_price,
                        "value": position_value,
                        "rr": pos_params["rr_ratio"],
                        "signal": signal["signal_strength"],
                    })
                    
                    logger.info(f"[FILLED] {symbol} @ ${filled_price:.4f} | "
                               f"SL: ${pos_params['stop_loss']:.4f} | "
                               f"TP: ${pos_params['take_profit']:.4f} | "
                               f"R:R: {pos_params['rr_ratio']:.2f}")
                else:
                    logger.warning(f"[FAILED] {symbol} order not filled")
                    try:
                        self.broker.cancel_order(str(order.id))
                    except:
                        pass
                        
            except Exception as e:
                logger.error(f"[ERROR] {symbol}: {e}")
        
        return executed
    
    def phase_manage_positions(self):
        """Phase 4: Smart position management with learning."""
        positions = self.broker.get_positions()
        closed = []
        
        for pos in positions:
            symbol = pos.symbol
            current_price = float(pos.current_price)
            entry_price = float(pos.avg_entry_price)
            pnl = float(pos.unrealized_pl)
            
            # Check with position manager (trailing stops, breakeven, etc.)
            exit_signal = self.position_mgr.check_position(symbol, current_price)
            
            if exit_signal:
                try:
                    clean = symbol.replace("/", "")
                    self.broker.close_position(clean)
                    
                    pnl_pct = (current_price - entry_price) / entry_price * 100
                    logger.info(f"[EXIT] {symbol} @ ${current_price:.4f} | "
                               f"PnL: ${pnl:.2f} ({pnl_pct:+.2f}%) | "
                               f"Reason: {exit_signal['reason']}")
                    
                    # Record exit in learning module
                    self.learning.record_exit(symbol, current_price, exit_signal["reason"], pnl)
                    
                    # Remove from position manager
                    self.position_mgr.remove_position(symbol)
                    
                    closed.append({
                        "symbol": symbol,
                        "pnl": pnl,
                        "reason": exit_signal["reason"],
                    })
                    
                except Exception as e:
                    logger.error(f"[EXIT ERROR] {symbol}: {e}")
        
        # Also do a technical re-analysis of positions for reversal signals
        for pos in positions:
            symbol = pos.symbol
            if any(c["symbol"] == symbol for c in closed):
                continue  # Already closed
            
            api_sym = symbol[:-3] + "/" + symbol[-3:] if "/" not in symbol else symbol
            bars = self._fetch_bars(api_sym, "5Min", 50)
            if bars is None:
                continue
            
            tech = self.technical.analyze(api_sym, bars)
            pnl_pct = float(pos.unrealized_plpc)
            
            # Strong reversal signal on a profitable position — lock it in
            if tech["signal_strength"] < -0.25 and pnl_pct > 0.002:
                try:
                    current_price = float(pos.current_price)
                    pnl = float(pos.unrealized_pl)
                    clean = pos.symbol.replace("/", "")
                    self.broker.close_position(clean)
                    
                    logger.info(f"[REVERSAL EXIT] {symbol} @ ${current_price:.4f} | "
                               f"PnL: ${pnl:.2f} | Tech signal: {tech['signal_strength']:.3f}")
                    
                    self.learning.record_exit(symbol, current_price, "Technical reversal", pnl)
                    self.position_mgr.remove_position(symbol)
                    closed.append({"symbol": symbol, "pnl": pnl, "reason": "Technical reversal"})
                except Exception as e:
                    logger.error(f"[REVERSAL EXIT ERROR] {symbol}: {e}")
        
        return closed
    
    def run_cycle(self):
        """Run one complete trading cycle."""
        self.cycle_count += 1
        start = time.time()
        
        try:
            # 1. Scan
            opportunities, all_bars = self.phase_scan()
            
            # 2. Analyze with learning
            candidates = self.phase_analyze(opportunities, all_bars)
            
            # 3. Execute
            entries = self.phase_execute(candidates)
            
            # 4. Manage positions
            exits = self.phase_manage_positions()
            
            elapsed = time.time() - start
            
            # Periodic status
            if self.cycle_count % 10 == 0 or entries or exits:
                equity = self.broker.get_equity()
                positions = self.broker.get_positions()
                crypto_pos = [p for p in positions if p.symbol.endswith("USD") and len(p.symbol) > 4]
                total_pnl = sum(float(p.unrealized_pl) for p in crypto_pos)
                
                report = self.learning.get_report()
                
                logger.info(f"=== CYCLE {self.cycle_count} ({elapsed:.1f}s) ===")
                logger.info(f"  Equity: ${equity:,.2f} | Positions: {len(crypto_pos)}")
                logger.info(f"  Unrealized: ${total_pnl:,.2f} | Regime: {self.learning.regime}")
                logger.info(f"  Win rate: {report['win_rate']} | Total PnL: {report['total_pnl']}")
                logger.info(f"  Drawdown: {self.learning.drawdown_mode} | Consec losses: {self.learning.consecutive_losses}")
                logger.info(f"  Params: signal>={self.learning.params['min_signal_strength']:.2f} R:R>={self.learning.params['min_rr_ratio']:.1f}")
                if entries:
                    for e in entries:
                        logger.info(f"  ENTRY: {e['symbol']} ${e['value']:.0f} R:R={e['rr']:.2f}")
                if exits:
                    for x in exits:
                        emoji = "WIN" if x["pnl"] > 0 else "LOSS"
                        logger.info(f"  EXIT: {x['symbol']} ${x['pnl']:.2f} ({emoji}) - {x['reason']}")
                
                # Position manager status
                pm_status = self.position_mgr.get_all_status()
                for ps in pm_status:
                    logger.info(f"  [PM] {ps['symbol']}: stop=${ps['stop']:.4f} "
                               f"BE={ps['breakeven']} Trail={ps['trailing']} "
                               f"Hold={ps['hold_time']}")
                    
        except Exception as e:
            logger.error(f"Cycle error: {e}", exc_info=True)
    
    def run(self, interval: int = None):
        if interval is None:
            interval = SCAN_INTERVAL_SECONDS
        self.running = True
        logger.info(f"ENGINE V2 STARTED (interval={interval}s)")
        
        while self.running:
            try:
                self.run_cycle()
                time.sleep(interval)
            except KeyboardInterrupt:
                self.running = False
            except Exception as e:
                logger.error(f"Engine error: {e}", exc_info=True)
                time.sleep(60)
        
        logger.info("Engine V2 stopped")
    
    def stop(self):
        self.running = False
    
    def get_full_status(self) -> dict:
        equity = self.broker.get_equity()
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
            "engine": "v2_self_governing",
            "equity": equity,
            "starting_capital": 100000,
            "total_pnl": equity - 100000,
            "positions": pos_details,
            "learning_report": self.learning.get_report(),
            "position_manager": self.position_mgr.get_all_status(),
            "regime": self.learning.regime,
            "cycle": self.cycle_count,
        }
