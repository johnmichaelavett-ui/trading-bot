"""
Trading Bot - Main Entry Point
Starts both the trading engine and webhook server
"""
import os
import sys
import logging
import threading
import asyncio
from datetime import datetime

import uvicorn

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from config.settings import (
    ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER,
    WEBHOOK_HOST, WEBHOOK_PORT
)
from core.engine import TradingEngine
from server.webhook import app as webhook_app
import server.webhook as webhook_module

# Setup logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(f"logs/bot_{datetime.now().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """Start the trading bot."""
    logger.info("=" * 60)
    logger.info("  TRADING BOT STARTING")
    logger.info(f"  Mode: {'PAPER' if ALPACA_PAPER else 'LIVE'}")
    logger.info(f"  Time: {datetime.now().isoformat()}")
    logger.info("=" * 60)
    
    # Validate API keys
    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        logger.error("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env file!")
        logger.error("1. Sign up at https://app.alpaca.markets")
        logger.error("2. Go to Paper Trading dashboard")
        logger.error("3. Generate API keys")
        logger.error("4. Add them to .env file in project root")
        sys.exit(1)
    
    # Initialize trading engine
    try:
        engine = TradingEngine(ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER)
        webhook_module.engine = engine
        logger.info("Trading engine initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize engine: {e}")
        sys.exit(1)
    
    # Start webhook server in a thread
    server_thread = threading.Thread(
        target=uvicorn.run,
        args=(webhook_app,),
        kwargs={"host": WEBHOOK_HOST, "port": WEBHOOK_PORT, "log_level": "info"},
        daemon=True
    )
    server_thread.start()
    logger.info(f"Webhook server started on {WEBHOOK_HOST}:{WEBHOOK_PORT}")
    
    # Start trading engine (main loop)
    try:
        engine.run(interval_seconds=30)
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
        engine.stop()
    
    logger.info("Trading bot stopped.")


if __name__ == "__main__":
    main()
