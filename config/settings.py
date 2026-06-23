"""
Trading Bot Configuration
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ALPACA CONFIGURATION
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_PAPER = True  # Start with paper trading ALWAYS

# TRADING HOURS (Eastern Time)
TRADING_START_HOUR = 8
TRADING_END_HOUR = 17
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 30
MARKET_CLOSE_HOUR = 16

# RISK MANAGEMENT
MAX_POSITION_SIZE_PCT = 0.05
MAX_DAILY_LOSS_PCT = 0.02
MAX_OPEN_POSITIONS = 5
DEFAULT_STOP_LOSS_PCT = 0.02
DEFAULT_TAKE_PROFIT_PCT = 0.04
MAX_DAILY_TRADES = 20

# Strategy 1: Opening Range Breakout (ORB)
ORB_CONFIG = {
    "enabled": True,
    "symbols": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"],
    "opening_range_minutes": 15,
    "timeframe": "5Min",
    "or_size_filter_min": 0.003,
    "or_size_filter_max": 0.015,
    "stop_loss_pct": 0.01,
    "take_profit_pct": 0.02,
    "position_size_pct": 0.03,
    "max_trades_per_day": 2,
    "exit_before_close": True,
    "exit_time_minutes_before_close": 15,
}

# Strategy 2: Mean Reversion RSI(2)
RSI_MR_CONFIG = {
    "enabled": True,
    "symbols": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"],
    "rsi_period": 2,
    "rsi_oversold": 10,
    "rsi_overbought": 90,
    "trend_filter_period": 200,
    "use_trend_filter": True,
    "timeframe": "1Day",
    "hold_max_days": 5,
    "stop_loss_pct": 0.03,
    "take_profit_pct": 0.05,
    "position_size_pct": 0.04,
}

# WEBHOOK SERVER
WEBHOOK_HOST = "0.0.0.0"
WEBHOOK_PORT = 8080
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "change-me-in-production")
TRADINGVIEW_IPS = ["52.89.214.238", "34.212.75.30", "54.218.53.128", "52.32.178.7"]

# LOGGING
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
TRADE_LOG_FILE = os.path.join(LOG_DIR, "trades.json")
PERFORMANCE_LOG_FILE = os.path.join(LOG_DIR, "performance.json")

# STRATEGY ROTATION
STRATEGY_EVAL_HOURS = 4
MIN_TRADES_FOR_EVAL = 10
PROFIT_THRESHOLD_TO_SWITCH = 0.0
