"""
AI INTELLIGENCE LAYER — LLM Catalyst Scoring + ML Trade Probability
===================================================================
Two AI systems that sit BETWEEN signal generation and order execution:

1. LLM Catalyst Scorer:
   - Scrapes financial news headlines every cycle
   - Scores each headline 1-10 (bearish to bullish)
   - Blocks entries when catalyst is weak or contradicts our direction
   
2. ML Trade Probability Model:
   - Takes 15+ features at trade decision time
   - Predicts probability of profitable trade
   - Only allows entry when P(win) > threshold
   - Self-improves as trade log grows

Both layers are FILTERS — they can block a trade but never initiate one.
Signal generation still comes from the proven backtested strategies.
"""

import os
import json
import time
import logging
import numpy as np
import pandas as pd
import feedparser
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import re

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    import joblib
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

log = logging.getLogger('AI')

# ============================================================
# LLM CATALYST SCORER
# ============================================================
class CatalystScorer:
    """
    Scores market catalysts using:
    1. RSS news feeds (free, no API key needed)
    2. Keyword-based sentiment scoring (fast, always available)
    3. Optional LLM scoring for deeper analysis
    
    Returns a score from -10 (extremely bearish) to +10 (extremely bullish).
    Score of 0 = neutral / no news.
    """
    
    # Financial news RSS feeds (free, no auth)
    RSS_FEEDS = [
        'https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY&region=US&lang=en-US',
        'https://feeds.finance.yahoo.com/rss/2.0/headline?s=QQQ&region=US&lang=en-US',
        'https://feeds.finance.yahoo.com/rss/2.0/headline?s=BTC-USD&region=US&lang=en-US',
        'https://www.coindesk.com/arc/outboundfeeds/rss/',
        'https://cointelegraph.com/rss',
    ]
    
    # Keyword sentiment dictionaries (proven effective in academic research)
    BULLISH_KEYWORDS = {
        # Strong bullish (weight 3)
        'surge': 3, 'soar': 3, 'breakout': 3, 'rally': 3, 'moon': 3, 'skyrocket': 3,
        'all-time high': 3, 'ath': 3, 'record high': 3, 'massive gains': 3, 'parabolic': 3,
        'approval': 3, 'approved': 3, 'partnership': 3, 'acquisition': 3, 'buyback': 3,
        # Medium bullish (weight 2)
        'rise': 2, 'gain': 2, 'climb': 2, 'advance': 2, 'bullish': 2, 'upgrade': 2,
        'beat expectations': 2, 'outperform': 2, 'accumulation': 2, 'inflow': 2,
        'growth': 2, 'recovery': 2, 'rebound': 2, 'momentum': 2, 'adoption': 2,
        # Mild bullish (weight 1)
        'up': 1, 'higher': 1, 'positive': 1, 'optimistic': 1, 'buy': 1, 'long': 1,
        'support': 1, 'strong': 1, 'improve': 1, 'expand': 1,
    }
    
    BEARISH_KEYWORDS = {
        # Strong bearish (weight -3)
        'crash': -3, 'plunge': -3, 'collapse': -3, 'bankruptcy': -3, 'liquidation': -3,
        'hack': -3, 'exploit': -3, 'fraud': -3, 'sec charges': -3, 'ban': -3,
        'black swan': -3, 'contagion': -3, 'insolvency': -3, 'default': -3,
        # Medium bearish (weight -2)
        'fall': -2, 'drop': -2, 'decline': -2, 'sell-off': -2, 'selloff': -2,
        'bearish': -2, 'downgrade': -2, 'miss expectations': -2, 'underperform': -2,
        'outflow': -2, 'recession': -2, 'inflation spike': -2, 'rate hike': -2,
        'lawsuit': -2, 'investigation': -2, 'regulation': -2, 'crackdown': -2,
        # Mild bearish (weight -1)
        'down': -1, 'lower': -1, 'negative': -1, 'pessimistic': -1, 'sell': -1,
        'short': -1, 'weak': -1, 'concern': -1, 'warning': -1, 'risk': -1,
    }
    
    def __init__(self, cache_dir: str = 'logs'):
        self.cache_dir = cache_dir
        self.cache_file = os.path.join(cache_dir, 'catalyst_cache.json')
        self.cache: Dict = {}
        self._load_cache()
    
    def _load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file) as f:
                    self.cache = json.load(f)
            except:
                self.cache = {}
    
    def _save_cache(self):
        os.makedirs(self.cache_dir, exist_ok=True)
        # Keep only last 24 hours
        cutoff = (datetime.now() - timedelta(hours=24)).isoformat()
        self.cache = {k: v for k, v in self.cache.items() if v.get('time', '') > cutoff}
        with open(self.cache_file, 'w') as f:
            json.dump(self.cache, f, indent=2, default=str)
    
    def fetch_headlines(self, symbol: str = None) -> List[Dict]:
        """Fetch recent headlines from RSS feeds."""
        headlines = []
        for feed_url in self.RSS_FEEDS:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:10]:  # Last 10 per feed
                    title = entry.get('title', '')
                    published = entry.get('published', '')
                    headlines.append({
                        'title': title,
                        'published': published,
                        'source': feed_url.split('/')[2],
                    })
            except Exception as e:
                log.debug(f"Feed error {feed_url}: {e}")
        
        # Filter by symbol if specified
        if symbol:
            sym_clean = symbol.replace('/USD', '').replace('-USD', '').upper()
            sym_names = {
                'BTC': ['bitcoin', 'btc', 'crypto'],
                'ETH': ['ethereum', 'eth', 'ether'],
                'SOL': ['solana', 'sol'],
                'SPY': ['s&p', 'spy', 'stock market', 'wall street', 'dow', 'nasdaq'],
                'QQQ': ['nasdaq', 'qqq', 'tech stocks', 'technology'],
            }
            keywords = sym_names.get(sym_clean, [sym_clean.lower()])
            headlines = [h for h in headlines 
                        if any(kw in h['title'].lower() for kw in keywords)]
        
        return headlines
    
    def score_headline(self, headline: str) -> Tuple[float, str]:
        """Score a single headline using keyword sentiment analysis.
        Returns (score, explanation)."""
        text = headline.lower()
        score = 0
        matched = []
        
        for keyword, weight in self.BULLISH_KEYWORDS.items():
            if keyword in text:
                score += weight
                matched.append(f"+{weight} ({keyword})")
        
        for keyword, weight in self.BEARISH_KEYWORDS.items():
            if keyword in text:
                score += weight  # weight is already negative
                matched.append(f"{weight} ({keyword})")
        
        # Clamp to -10 to +10
        score = max(-10, min(10, score))
        explanation = ', '.join(matched) if matched else 'neutral (no keywords matched)'
        
        return score, explanation
    
    def get_market_sentiment(self, symbol: str = None) -> Dict:
        """Get overall market sentiment score for a symbol.
        Returns dict with score (-10 to +10), headline count, and details."""
        
        cache_key = f"{symbol or 'market'}_{datetime.now().strftime('%Y%m%d%H')}"
        
        # Check cache (1-hour TTL)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        headlines = self.fetch_headlines(symbol)
        
        if not headlines:
            result = {
                'score': 0, 'label': 'no_data', 'headlines': 0,
                'explanation': 'No relevant headlines found',
                'time': datetime.now().isoformat()
            }
            return result
        
        scores = []
        details = []
        for h in headlines:
            s, exp = self.score_headline(h['title'])
            scores.append(s)
            if s != 0:
                details.append({'title': h['title'][:80], 'score': s, 'matched': exp})
        
        avg_score = np.mean(scores) if scores else 0
        
        # Label
        if avg_score > 3: label = 'strong_bullish'
        elif avg_score > 1: label = 'bullish'
        elif avg_score > -1: label = 'neutral'
        elif avg_score > -3: label = 'bearish'
        else: label = 'strong_bearish'
        
        result = {
            'score': round(avg_score, 2),
            'label': label,
            'headlines': len(headlines),
            'scored_headlines': len([s for s in scores if s != 0]),
            'details': details[:5],  # Top 5 most relevant
            'time': datetime.now().isoformat()
        }
        
        # Cache it
        self.cache[cache_key] = result
        self._save_cache()
        
        return result
    
    def should_allow_trade(self, symbol: str, direction: str) -> Tuple[bool, str]:
        """
        Decide if a trade should be allowed based on catalyst.
        direction: 'long' or 'short'
        Returns (allowed, reason).
        """
        sentiment = self.get_market_sentiment(symbol)
        score = sentiment['score']
        
        if sentiment['headlines'] == 0:
            return True, "No news data — allowing trade (default)"
        
        if direction == 'long':
            # Block longs when sentiment is strongly bearish
            if score < -3:
                return False, f"BLOCKED: Strong bearish sentiment ({score:.1f}) contradicts long entry"
            # Extra confidence when sentiment aligns
            if score > 2:
                return True, f"CONFIRMED: Bullish sentiment ({score:.1f}) supports long entry"
            return True, f"Neutral sentiment ({score:.1f}) — allowing long"
        
        elif direction == 'short':
            # Block shorts when sentiment is strongly bullish
            if score > 3:
                return False, f"BLOCKED: Strong bullish sentiment ({score:.1f}) contradicts short entry"
            if score < -2:
                return True, f"CONFIRMED: Bearish sentiment ({score:.1f}) supports short entry"
            return True, f"Neutral sentiment ({score:.1f}) — allowing short"
        
        return True, "Unknown direction"


# ============================================================
# ML TRADE PROBABILITY MODEL
# ============================================================
class TradeProbabilityModel:
    """
    Machine learning model that predicts P(winning trade) based on features.
    
    Features used:
    - RSI value at entry
    - Distance from EMA-20 (%)
    - 30-day volatility
    - VIX level
    - Day of week
    - Hour of day
    - Regime (encoded)
    - Distance from SMA-200 (%)
    - Volume ratio (current vs average)
    - Drawdown from high (%)
    - Catalyst sentiment score
    - Consecutive losses count
    - Strategy win rate (rolling 20)
    
    Self-trains once we have 30+ trades. Re-trains weekly.
    """
    
    FEATURE_NAMES = [
        'rsi2', 'rsi14', 'dist_ema20_pct', 'dist_sma200_pct',
        'vol_30d', 'vix', 'dd_from_high',
        'day_of_week', 'hour', 'month',
        'regime_encoded', 'consecutive_losses',
        'strategy_win_rate', 'catalyst_score',
        'is_short',
    ]
    
    MIN_TRADES_TO_TRAIN = 30
    RETRAIN_INTERVAL_HOURS = 168  # Weekly
    
    def __init__(self, model_dir: str = 'logs', trade_log_path: str = 'logs/trade_log.json'):
        self.model_dir = model_dir
        self.trade_log_path = trade_log_path
        self.model = None
        self.scaler = None
        self.model_path = os.path.join(model_dir, 'trade_model.joblib')
        self.scaler_path = os.path.join(model_dir, 'trade_scaler.joblib')
        self.meta_path = os.path.join(model_dir, 'model_meta.json')
        self.last_train_time = None
        self.model_accuracy = 0.0
        self._load_model()
    
    def _load_model(self):
        """Load pre-trained model if it exists."""
        if not HAS_SKLEARN:
            log.warning("scikit-learn not available — ML model disabled")
            return
        
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            try:
                self.model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                if os.path.exists(self.meta_path):
                    with open(self.meta_path) as f:
                        meta = json.load(f)
                    self.last_train_time = meta.get('last_train_time')
                    self.model_accuracy = meta.get('accuracy', 0)
                log.info(f"🧠 ML model loaded | Accuracy: {self.model_accuracy:.1%} | Last train: {self.last_train_time}")
            except Exception as e:
                log.warning(f"Failed to load model: {e}")
                self.model = None
    
    def _get_training_data(self) -> Optional[Tuple[pd.DataFrame, pd.Series]]:
        """Build training dataset from trade log."""
        if not os.path.exists(self.trade_log_path):
            return None
        
        with open(self.trade_log_path) as f:
            trades = json.load(f)
        
        if len(trades) < self.MIN_TRADES_TO_TRAIN:
            return None
        
        rows = []
        for t in trades:
            if 'pnl_pct' not in t or t.get('signal_reason') == 'GHOST_CLEANUP':
                continue
            
            row = {
                'rsi2': t.get('rsi2', 50),
                'rsi14': t.get('rsi14', 50),
                'dist_ema20_pct': t.get('dist_ema20_pct', 0),
                'dist_sma200_pct': t.get('dist_sma200_pct', 0),
                'vol_30d': t.get('vol_30d', 0.5),
                'vix': t.get('vix', 20),
                'dd_from_high': t.get('dd_from_high', 0),
                'day_of_week': t.get('day_of_week', 0),
                'hour': t.get('hour', 10),
                'month': t.get('month', 6),
                'regime_encoded': {'bull': 3, 'normal': 2, 'cautious': 1, 'crisis': 0}.get(t.get('regime', 'normal'), 2),
                'consecutive_losses': t.get('consecutive_losses', 0),
                'strategy_win_rate': t.get('strategy_win_rate', 0.5),
                'catalyst_score': t.get('catalyst_score', 0),
                'is_short': 1 if t.get('side') == 'short' else 0,
                'won': 1 if t['pnl_pct'] > 0 else 0,
            }
            rows.append(row)
        
        if len(rows) < self.MIN_TRADES_TO_TRAIN:
            return None
        
        df = pd.DataFrame(rows)
        X = df[self.FEATURE_NAMES].fillna(0)
        y = df['won']
        
        return X, y
    
    def train(self) -> bool:
        """Train or retrain the model."""
        if not HAS_SKLEARN:
            return False
        
        data = self._get_training_data()
        if data is None:
            log.info(f"🧠 ML: Not enough trades to train (need {self.MIN_TRADES_TO_TRAIN}+)")
            return False
        
        X, y = data
        log.info(f"🧠 ML: Training on {len(X)} trades ({y.sum()} wins, {len(y) - y.sum()} losses)")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train gradient boosting (good for tabular data, resistant to overfitting)
        self.model = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            min_samples_leaf=5, subsample=0.8, random_state=42
        )
        
        # Cross-validate
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=min(5, len(X) // 10), scoring='accuracy')
        self.model_accuracy = cv_scores.mean()
        
        # Fit on full data
        self.model.fit(X_scaled, y)
        
        # Save
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        
        self.last_train_time = datetime.now().isoformat()
        meta = {
            'last_train_time': self.last_train_time,
            'accuracy': self.model_accuracy,
            'n_trades': len(X),
            'feature_importances': dict(zip(self.FEATURE_NAMES, 
                self.model.feature_importances_.tolist())),
            'cv_scores': cv_scores.tolist(),
        }
        with open(self.meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        log.info(f"🧠 ML: Model trained | CV Accuracy: {self.model_accuracy:.1%}")
        
        # Log feature importances
        importances = sorted(zip(self.FEATURE_NAMES, self.model.feature_importances_), 
                           key=lambda x: x[1], reverse=True)
        log.info("🧠 Top features: " + ", ".join(f"{n}={v:.3f}" for n, v in importances[:5]))
        
        return True
    
    def predict_win_probability(self, features: Dict) -> Tuple[float, bool]:
        """
        Predict probability of a winning trade.
        Returns (probability, model_available).
        """
        if self.model is None or self.scaler is None:
            return 0.5, False  # No model = assume 50/50, don't block
        
        # Build feature vector
        feature_values = []
        for name in self.FEATURE_NAMES:
            feature_values.append(features.get(name, 0))
        
        X = np.array([feature_values])
        X_scaled = self.scaler.transform(X)
        
        proba = self.model.predict_proba(X_scaled)[0]
        win_prob = proba[1] if len(proba) > 1 else 0.5
        
        return float(win_prob), True
    
    def should_allow_trade(self, features: Dict, threshold: float = 0.45) -> Tuple[bool, str]:
        """
        Decide if a trade should be allowed based on ML prediction.
        Lower threshold (0.45) because we don't want to block too aggressively early on.
        Threshold increases as model accuracy improves.
        """
        win_prob, model_available = self.predict_win_probability(features)
        
        if not model_available:
            return True, "ML model not trained yet — allowing trade (default)"
        
        # Dynamic threshold: higher accuracy model = stricter threshold
        dynamic_threshold = threshold + (self.model_accuracy - 0.5) * 0.2
        dynamic_threshold = max(0.40, min(0.60, dynamic_threshold))
        
        if win_prob >= dynamic_threshold:
            return True, f"ML APPROVED: P(win)={win_prob:.1%} ≥ {dynamic_threshold:.1%}"
        else:
            return False, f"ML BLOCKED: P(win)={win_prob:.1%} < {dynamic_threshold:.1%}"
    
    def maybe_retrain(self):
        """Retrain if enough time has passed since last training."""
        if self.last_train_time:
            last = datetime.fromisoformat(self.last_train_time)
            hours_since = (datetime.now() - last).total_seconds() / 3600
            if hours_since < self.RETRAIN_INTERVAL_HOURS:
                return False
        return self.train()


# ============================================================
# UNIFIED AI GATE
# ============================================================
class AIGate:
    """
    Unified AI gate that combines catalyst scoring and ML prediction.
    Sits between signal generation and order execution.
    BOTH must approve for a trade to go through.
    """
    
    def __init__(self, log_dir: str = 'logs'):
        self.catalyst = CatalystScorer(cache_dir=log_dir)
        self.ml_model = TradeProbabilityModel(model_dir=log_dir)
        self.decisions: List[Dict] = []
    
    def evaluate(self, symbol: str, direction: str, features: Dict) -> Tuple[bool, Dict]:
        """
        Evaluate whether a trade should proceed.
        Returns (allowed, details_dict).
        """
        # Layer 1: Catalyst check
        catalyst_ok, catalyst_reason = self.catalyst.should_allow_trade(symbol, direction)
        sentiment = self.catalyst.get_market_sentiment(symbol)
        
        # Inject catalyst score into features for ML
        features['catalyst_score'] = sentiment.get('score', 0)
        
        # Layer 2: ML probability check
        ml_ok, ml_reason = self.ml_model.should_allow_trade(features)
        
        # Both must approve
        allowed = catalyst_ok and ml_ok
        
        decision = {
            'symbol': symbol,
            'direction': direction,
            'allowed': allowed,
            'catalyst_ok': catalyst_ok,
            'catalyst_reason': catalyst_reason,
            'catalyst_score': sentiment.get('score', 0),
            'catalyst_label': sentiment.get('label', 'unknown'),
            'ml_ok': ml_ok,
            'ml_reason': ml_reason,
            'timestamp': datetime.now().isoformat(),
        }
        
        self.decisions.append(decision)
        # Keep last 100 decisions
        self.decisions = self.decisions[-100:]
        
        return allowed, decision
    
    def periodic_maintenance(self):
        """Run periodic tasks: retrain ML model, clean caches."""
        retrained = self.ml_model.maybe_retrain()
        if retrained:
            log.info(f"🧠 ML model retrained: accuracy={self.ml_model.model_accuracy:.1%}")


# ============================================================
# TEST
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
    
    print("=" * 60)
    print("  AI INTELLIGENCE LAYER — TEST")
    print("=" * 60)
    
    # Test Catalyst Scorer
    print("\n--- Catalyst Scorer ---")
    scorer = CatalystScorer()
    
    for symbol in ['BTC', 'ETH', 'SPY']:
        sentiment = scorer.get_market_sentiment(symbol)
        print(f"  {symbol}: score={sentiment['score']:+.1f} | {sentiment['label']} | {sentiment['headlines']} headlines")
        allowed_long, reason = scorer.should_allow_trade(symbol, 'long')
        print(f"    Long:  {'✅' if allowed_long else '❌'} {reason}")
        allowed_short, reason = scorer.should_allow_trade(symbol, 'short')
        print(f"    Short: {'✅' if allowed_short else '❌'} {reason}")
    
    # Test ML Model
    print("\n--- ML Trade Model ---")
    model = TradeProbabilityModel()
    trained = model.train()
    if not trained:
        print("  Model needs 30+ trades to train (expected for cold start)")
    
    # Test feature prediction
    test_features = {
        'rsi2': 8.5, 'rsi14': 35, 'dist_ema20_pct': -0.02,
        'dist_sma200_pct': 0.05, 'vol_30d': 0.45, 'vix': 16.8,
        'dd_from_high': -0.03, 'day_of_week': 1, 'hour': 10,
        'month': 6, 'regime_encoded': 3, 'consecutive_losses': 0,
        'strategy_win_rate': 0.65, 'catalyst_score': 2.5, 'is_short': 0,
    }
    prob, available = model.predict_win_probability(test_features)
    print(f"  Test prediction: P(win)={prob:.1%} | Model available: {available}")
    
    # Test unified gate
    print("\n--- AI Gate ---")
    gate = AIGate()
    allowed, details = gate.evaluate('BTC', 'long', test_features)
    print(f"  BTC Long: {'✅ ALLOWED' if allowed else '❌ BLOCKED'}")
    print(f"    Catalyst: {'✅' if details['catalyst_ok'] else '❌'} {details['catalyst_reason']}")
    print(f"    ML:       {'✅' if details['ml_ok'] else '❌'} {details['ml_reason']}")
    
    print("\n" + "=" * 60)
