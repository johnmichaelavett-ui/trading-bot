"""
Crypto Trading Configuration - AGGRESSIVE MODE
"""

# All tradeable pairs on Alpaca (highest liquidity first)
TIER1_PAIRS = ["BTC/USD", "ETH/USD"]  # Deepest liquidity, tightest spreads
TIER2_PAIRS = ["SOL/USD", "DOGE/USD", "AVAX/USD", "LINK/USD", "XRP/USD"]
TIER3_PAIRS = ["ADA/USD", "DOT/USD", "LTC/USD", "UNI/USD", "BCH/USD"]
MEME_PAIRS = ["PEPE/USD", "SHIB/USD", "BONK/USD", "WIF/USD", "TRUMP/USD"]
DEFI_PAIRS = ["AAVE/USD", "CRV/USD", "SUSHI/USD", "GRT/USD", "LDO/USD"]
ALT_PAIRS = ["ARB/USD", "FIL/USD", "RENDER/USD", "ONDO/USD", "HYPE/USD", "POL/USD"]

ALL_PAIRS = TIER1_PAIRS + TIER2_PAIRS + TIER3_PAIRS + MEME_PAIRS + DEFI_PAIRS + ALT_PAIRS

# Scan configuration
SCAN_INTERVAL_SECONDS = 30  # Scan all pairs every 30s
ANALYSIS_INTERVAL_SECONDS = 10  # Analyze flagged pairs every 10s

# Position sizing (aggressive but controlled)
MAX_PORTFOLIO_CRYPTO_PCT = 0.50  # Use up to 50% of portfolio for crypto
MAX_SINGLE_POSITION_PCT = 0.08  # 8% max per position
MAX_CONCURRENT_POSITIONS = 6
MIN_ORDER_VALUE = 10  # Alpaca minimum

# Risk
MAX_DAILY_LOSS_PCT = 0.03  # 3% daily loss circuit breaker
TRAILING_STOP_PCT = 0.015  # 1.5% trailing stop
EMERGENCY_STOP_PCT = 0.05  # 5% emergency exit

# Signal thresholds
MIN_SIGNAL_STRENGTH = 0.20  # Min combined signal to enter (0-1) - paper mode, learn fast
MIN_CONFIDENCE = 0.30  # Min individual agent confidence

# Strategy weights (will auto-adjust based on performance)
STRATEGY_WEIGHTS = {
    "momentum": 0.25,
    "mean_reversion": 0.20,
    "volume_breakout": 0.20,
    "multi_timeframe": 0.20,
    "scalp": 0.15,
}

# Agent weights for signal aggregation
AGENT_WEIGHTS = {
    "scanner": 0.15,
    "technical": 0.35,
    "momentum": 0.25,
    "volume": 0.25,
}
