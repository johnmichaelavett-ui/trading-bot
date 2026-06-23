"""
Launch Crypto Trading Bot V2 - Self-Governing Mode
"""
import os
import sys
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(f"logs/v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    
    if not api_key or not secret_key:
        logger.error("Set API keys in .env!")
        sys.exit(1)
    
    logger.info("=" * 65)
    logger.info("  CRYPTO BOT V2 — SELF-GOVERNING PROFIT MODE")
    logger.info(f"  {datetime.now().isoformat()}")
    logger.info("=" * 65)
    
    from crypto.engine_v2 import CryptoEngineV2
    engine = CryptoEngineV2(api_key, secret_key, paper=True)
    
    try:
        engine.run(interval=30)
    except KeyboardInterrupt:
        engine.stop()

if __name__ == "__main__":
    main()
