"""
TECHNICAL ANALYST AGENT - Deep analysis on flagged pairs
Multi-timeframe analysis, pattern recognition, signal generation
"""
import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional
from crypto.indicators import detect_divergence

logger = logging.getLogger(__name__)


class TechnicalAgent:
    """Deep technical analysis on specific pairs."""
    
    def __init__(self):
        self.analysis_cache = {}
    
    def analyze(self, symbol: str, bars: pd.DataFrame, 
                higher_tf_bars: Optional[pd.DataFrame] = None) -> dict:
        """Full technical analysis of a pair.
        Returns signal: -1.0 (strong sell) to +1.0 (strong buy) with confidence.
        """
        if bars is None or len(bars) < 30:
            return self._neutral(symbol, "Insufficient data")
        
        latest = bars.iloc[-1]
        signals = []
        bullish_points = 0
        bearish_points = 0
        total_weight = 0
        
        # === 1. TREND ANALYSIS (weight: 25) ===
        weight = 25
        total_weight += weight
        
        # EMA alignment
        if latest.get("ema_ribbon_bull", 0) > 0:
            bullish_points += weight * 0.8
            signals.append(("trend", "bullish", "EMA ribbon aligned bullish"))
        elif all(c in bars.columns for c in ["ema_5", "ema_8", "ema_13", "ema_21"]):
            if float(latest["ema_5"]) < float(latest["ema_8"]) < float(latest["ema_13"]):
                bearish_points += weight * 0.8
                signals.append(("trend", "bearish", "EMA ribbon bearish"))
            else:
                signals.append(("trend", "neutral", "Mixed EMAs"))
        
        # Price vs EMA 21
        if "ema_21" in bars.columns:
            price = float(latest["close"])
            ema21 = float(latest["ema_21"])
            if price > ema21 * 1.01:
                bullish_points += weight * 0.2
            elif price < ema21 * 0.99:
                bearish_points += weight * 0.2
        
        # === 2. MOMENTUM (weight: 25) ===
        weight = 25
        total_weight += weight
        
        # RSI
        rsi = float(latest.get("rsi_14", 50))
        if rsi < 20:
            bullish_points += weight * 0.5  # Extreme oversold = buy
            signals.append(("momentum", "bullish", f"RSI extreme oversold ({rsi:.0f})"))
        elif rsi < 35:
            bullish_points += weight * 0.3
            signals.append(("momentum", "bullish", f"RSI oversold ({rsi:.0f})"))
        elif rsi > 80:
            bearish_points += weight * 0.5
            signals.append(("momentum", "bearish", f"RSI extreme overbought ({rsi:.0f})"))
        elif rsi > 65:
            bearish_points += weight * 0.15  # Mild bearish, trend could continue
        
        # MACD
        macd_hist = float(latest.get("macd_hist", 0))
        if latest.get("macd_cross_up", 0) > 0:
            bullish_points += weight * 0.3
            signals.append(("momentum", "bullish", "MACD bullish crossover"))
        elif latest.get("macd_cross_down", 0) > 0:
            bearish_points += weight * 0.3
            signals.append(("momentum", "bearish", "MACD bearish crossover"))
        elif macd_hist > 0:
            bullish_points += weight * 0.1
        elif macd_hist < 0:
            bearish_points += weight * 0.1
        
        # Stochastic RSI
        stoch_k = float(latest.get("stoch_rsi_k", 50))
        stoch_d = float(latest.get("stoch_rsi_d", 50))
        if stoch_k < 20 and stoch_k > stoch_d:
            bullish_points += weight * 0.2
            signals.append(("momentum", "bullish", "StochRSI oversold + turning up"))
        elif stoch_k > 80 and stoch_k < stoch_d:
            bearish_points += weight * 0.2
        
        # === 3. VOLATILITY (weight: 20) ===
        weight = 20
        total_weight += weight
        
        # Bollinger Band position
        bb_pct = float(latest.get("bb_pct", 0.5))
        if bb_pct > 1.0:  # Above upper band
            # Could be breakout OR overbought
            if float(latest.get("vol_ratio", 1)) > 1.5:
                bullish_points += weight * 0.4  # Volume confirms breakout
                signals.append(("volatility", "bullish", "BB breakout with volume"))
            else:
                bearish_points += weight * 0.3
                signals.append(("volatility", "bearish", "Above BB without volume"))
        elif bb_pct < 0.0:  # Below lower band
            bullish_points += weight * 0.4  # Mean reversion opportunity
            signals.append(("volatility", "bullish", "Below lower BB (reversion)"))
        
        # BB Squeeze (breakout imminent)
        if latest.get("bb_squeeze", 0) > 0:
            # Don't pick direction yet, but increase confidence in breakout
            signals.append(("volatility", "neutral", "BB SQUEEZE - breakout loading"))
        
        # === 4. VOLUME (weight: 15) ===
        weight = 15
        total_weight += weight
        
        vol_ratio = float(latest.get("vol_ratio", 1.0)) if "vol_ratio" in bars.columns else 1.0
        if vol_ratio > 2.0:
            # Volume confirms whatever direction price is moving
            price_change = float(latest["close"]) - float(bars.iloc[-2]["close"])
            if price_change > 0:
                bullish_points += weight * 0.6
                signals.append(("volume", "bullish", f"Volume spike ({vol_ratio:.1f}x) on up move"))
            else:
                bearish_points += weight * 0.6
                signals.append(("volume", "bearish", f"Volume spike ({vol_ratio:.1f}x) on down move"))
        elif vol_ratio > 1.5:
            bullish_points += weight * 0.2  # Slight positive (activity)
        
        # OBV trend
        if "obv" in bars.columns and len(bars) >= 5:
            obv_now = float(bars["obv"].iloc[-1])
            obv_5ago = float(bars["obv"].iloc[-5])
            if obv_now > obv_5ago * 1.02:
                bullish_points += weight * 0.2
            elif obv_now < obv_5ago * 0.98:
                bearish_points += weight * 0.2
        
        # === 5. DIVERGENCE (weight: 15) ===
        weight = 15
        total_weight += weight
        
        if "rsi_14" in bars.columns:
            div = detect_divergence(bars["close"], bars["rsi_14"])
            if div == "bullish":
                bullish_points += weight * 0.8
                signals.append(("divergence", "bullish", "RSI bullish divergence detected!"))
            elif div == "bearish":
                bearish_points += weight * 0.8
                signals.append(("divergence", "bearish", "RSI bearish divergence detected"))
        
        # === 6. MULTI-TIMEFRAME FILTER ===
        if higher_tf_bars is not None and len(higher_tf_bars) >= 5:
            htf_latest = higher_tf_bars.iloc[-1]
            htf_macd = float(htf_latest.get("macd_hist", 0))
            htf_rsi = float(htf_latest.get("rsi_14", 50))
            
            if htf_macd > 0 and htf_rsi > 45:
                bullish_points *= 1.2  # 20% bonus for higher TF confirmation
                signals.append(("multi_tf", "bullish", "Higher TF confirms uptrend"))
            elif htf_macd < 0 and htf_rsi < 55:
                bearish_points *= 1.2
                signals.append(("multi_tf", "bearish", "Higher TF confirms downtrend"))
        
        # === COMPUTE FINAL SIGNAL ===
        net_score = (bullish_points - bearish_points) / total_weight if total_weight > 0 else 0
        net_score = max(-1.0, min(1.0, net_score))
        
        confidence = min(0.95, (bullish_points + bearish_points) / total_weight)
        
        # Determine action
        if net_score > 0.15:
            action = "buy"
        elif net_score < -0.15:
            action = "sell"
        else:
            action = "hold"
        
        result = {
            "symbol": symbol,
            "action": action,
            "signal_strength": round(net_score, 4),
            "confidence": round(confidence, 4),
            "bullish_points": round(bullish_points, 2),
            "bearish_points": round(bearish_points, 2),
            "signals": signals,
            "rsi": rsi,
            "macd_hist": macd_hist,
            "vol_ratio": vol_ratio,
        }
        
        self.analysis_cache[symbol] = result
        return result
    
    def _neutral(self, symbol: str, reason: str) -> dict:
        return {
            "symbol": symbol,
            "action": "hold",
            "signal_strength": 0.0,
            "confidence": 0.0,
            "bullish_points": 0,
            "bearish_points": 0,
            "signals": [("info", "neutral", reason)],
        }
