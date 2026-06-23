"""
Quick status check - run anytime to see bot status
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config.settings import ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER
from core.broker import AlpacaBroker

def check():
    if not ALPACA_API_KEY:
        print("\n!!! API keys not configured !!!")
        print("Add your Alpaca API keys to .env file")
        return
    
    broker = AlpacaBroker(ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER)
    account = broker.get_account()
    positions = broker.get_positions()
    
    print("\n" + "=" * 50)
    print("  TRADING BOT STATUS")
    print("=" * 50)
    print(f"  Mode:          {'PAPER' if ALPACA_PAPER else 'LIVE'}")
    print(f"  Equity:        ${float(account.equity):,.2f}")
    print(f"  Buying Power:  ${float(account.buying_power):,.2f}")
    print(f"  Cash:          ${float(account.cash):,.2f}")
    print(f"  Positions:     {len(positions)}")
    print()
    
    if positions:
        print("  OPEN POSITIONS:")
        for pos in positions:
            pnl = float(pos.unrealized_pl)
            pnl_pct = float(pos.unrealized_plpc) * 100
            emoji = "🟢" if pnl >= 0 else "🔴"
            print(f"  {emoji} {pos.symbol}: {float(pos.qty):.0f} shares @ ${float(pos.avg_entry_price):.2f} | P/L: ${pnl:.2f} ({pnl_pct:.2f}%)")
    print("=" * 50)

if __name__ == "__main__":
    check()
