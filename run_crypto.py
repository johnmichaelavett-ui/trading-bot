"""
Launch Crypto Trading Bot
"""
import os
import sys
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

# Setup logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(f"logs/crypto_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def main():
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    
    if not api_key or not secret_key:
        logger.error("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env!")
        sys.exit(1)
    
    logger.info("=" * 60)
    logger.info("  CRYPTO MULTI-AGENT TRADING BOT")
    logger.info(f"  Started: {datetime.now().isoformat()}")
    logger.info(f"  Mode: PAPER TRADING")
    logger.info("=" * 60)
    
    from crypto.engine import CryptoEngine
    engine = CryptoEngine(api_key, secret_key, paper=True)
    
    try:
        engine.run(interval=30)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        engine.stop()

if __name__ == "__main__":
    main()
