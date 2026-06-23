"""
SCANNER AGENT - Eyes on ALL pairs simultaneously
Identifies coins showing unusual activity, volume spikes, or breakout potential
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List

logger = logging.getLogger(__name__)


class ScannerAgent:
    """Scans all crypto pairs for trading opportunities."""
    
    def __init__(self, broker):
        self.broker = broker
        self.pair_scores = {}  # symbol -> score
        self.alerts = []
        self.last_scan = {}  # symbol -> last scan data for comparison
    
    def scan_pair(self, symbol: str, bars: pd.DataFrame) -> dict:
        """Scan a single pair for interesting activity."""
        if bars is None or len(bars) < 20:
            return {"symbol": symbol, "score": 0, "signals": []}
        
        signals = []
        score = 0
        latest = bars.iloc[-1]
        prev = bars.iloc[-2] if len(bars) > 1 else latest
        
        close = float(latest["close"])
        volume = float(latest["volume"])
        
        # 1. VOLUME SPIKE (strongest signal)
        if "vol_ratio" in bars.columns and not pd.isna(latest.get("vol_ratio")):
            vol_ratio = float(latest["vol_ratio"])
            if vol_ratio > 3.0:
                score += 35
                signals.append(f"MASSIVE volume spike ({vol_ratio:.1f}x avg)")
            elif vol_ratio > 2.0:
                score += 25
                signals.append(f"Strong volume spike ({vol_ratio:.1f}x avg)")
            elif vol_ratio > 1.5:
                score += 15
                signals.append(f"Volume above average ({vol_ratio:.1f}x)")
        
        # 2. BOLLINGER BAND BREAKOUT
        if "bb_upper" in bars.columns:
            bb_upper = float(latest.get("bb_upper", 0))
            bb_lower = float(latest.get("bb_lower", 0))
            bb_pct = float(latest.get("bb_pct", 0.5))
            
            if close > bb_upper:
                score += 20
                signals.append("Breaking above upper Bollinger Band")
            elif close < bb_lower:
                score += 15
                signals.append("Below lower BB (mean reversion opportunity)")
            
            # BB Squeeze (low vol, breakout imminent)
            if latest.get("bb_squeeze", 0) > 0:
                score += 20
                signals.append("BB SQUEEZE - breakout imminent!")
        
        # 3. MOMENTUM
        if "rsi_14" in bars.columns:
            rsi = float(latest.get("rsi_14", 50))
            if rsi < 25:
                score += 20
                signals.append(f"Extreme oversold RSI={rsi:.0f}")
            elif rsi > 75:
                score += 10
                signals.append(f"Overbought RSI={rsi:.0f} (potential short/exit)")
        
        # 4. MACD CROSSOVER
        if latest.get("macd_cross_up", 0) > 0:
            score += 20
            signals.append("MACD bullish crossover")
        
        # 5. EMA RIBBON ALIGNMENT
        if latest.get("ema_ribbon_bull", 0) > 0:
            score += 15
            signals.append("EMA ribbon fully bullish (5>8>13>21)")
        
        # 6. PRICE MOMENTUM (Rate of Change)
        if "roc_5" in bars.columns:
            roc = float(latest.get("roc_5", 0))
            if roc > 3:
                score += 15
                signals.append(f"Strong momentum +{roc:.1f}% over 5 bars")
            elif roc < -3:
                score += 10
                signals.append(f"Sharp decline {roc:.1f}% (bounce candidate)")
        
        # 7. ADX TREND STRENGTH
        if "adx" in bars.columns and not pd.isna(latest.get("adx")):
            adx = float(latest["adx"])
            if adx > 40:
                score += 15
                signals.append(f"Very strong trend (ADX={adx:.0f})")
            elif adx > 25:
                score += 10
                signals.append(f"Trending (ADX={adx:.0f})")
        
        # Store for comparison
        self.pair_scores[symbol] = score
        
        return {
            "symbol": symbol,
            "score": min(score, 100),
            "signals": signals,
            "price": close,
            "volume_ratio": float(latest.get("vol_ratio", 1.0)) if "vol_ratio" in bars.columns else 1.0,
        }
    
    def scan_all(self, all_bars: Dict[str, pd.DataFrame]) -> List[dict]:
        """Scan all pairs and return ranked opportunities."""
        results = []
        for symbol, bars in all_bars.items():
            try:
                result = self.scan_pair(symbol, bars)
                if result["score"] > 20:  # Only include interesting pairs
                    results.append(result)
            except Exception as e:
                logger.error(f"Error scanning {symbol}: {e}")
        
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        
        if results:
            logger.info(f"Scanner found {len(results)} opportunities:")
            for r in results[:5]:
                logger.info(f"  {r['symbol']}: score={r['score']} | {', '.join(r['signals'][:2])}")
        
        return results
