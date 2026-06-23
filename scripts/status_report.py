"""
Trading Bot Status Report Script
Checks positions, P/L, learning state, and bot health.
Outputs a formatted status report.
"""
import os
import sys
import json
import glob
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

key = os.getenv("ALPACA_API_KEY")
secret = os.getenv("ALPACA_SECRET_KEY")

if not key or not secret:
    print("ERROR: API keys not configured")
    sys.exit(1)

client = TradingClient(key, secret, paper=True)
account = client.get_account()
positions = client.get_all_positions()

equity = float(account.equity)
total_pnl = equity - 100000
pnl_pct = total_pnl / 1000

# Check if bot process is running
import subprocess
try:
    result = subprocess.run(["pgrep", "-f", "run_crypto_v2.py"], capture_output=True, text=True)
    bot_running = result.returncode == 0
except:
    # Windows fallback
    try:
        result = subprocess.run(["tasklist"], capture_output=True, text=True)
        bot_running = "python" in result.stdout.lower()
    except:
        bot_running = None

# Load learning state
learning = {}
learning_file = os.path.join(os.path.dirname(__file__), "logs", "learning_state.json")
if os.path.exists(learning_file):
    with open(learning_file) as f:
        learning = json.load(f)

params = learning.get("params", {})
trades = learning.get("trades", [])
closed_trades = [t for t in trades if t.get("status") == "closed"]
wins = [t for t in closed_trades if t.get("win")]
losses = [t for t in closed_trades if not t.get("win")]

# Get latest log file activity
log_files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "logs", "v2_*.log")))
last_log_age = "unknown"
if log_files:
    latest_log = log_files[-1]
    mod_time = os.path.getmtime(latest_log)
    age_seconds = (datetime.now().timestamp() - mod_time)
    if age_seconds < 120:
        last_log_age = f"{age_seconds:.0f}s ago (active)"
    elif age_seconds < 3600:
        last_log_age = f"{age_seconds/60:.0f}min ago"
    else:
        last_log_age = f"{age_seconds/3600:.1f}h ago (possibly stale)"

# Build report
emoji_pnl = "🟢" if total_pnl >= 0 else "🔴"
report = []
report.append(f"**🤖 Trading Bot Status Report**")
report.append(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
report.append("")
report.append(f"**Account:**")
report.append(f"  Equity: **${equity:,.2f}**")
report.append(f"  {emoji_pnl} Total P/L: **${total_pnl:,.2f}** ({pnl_pct:+.3f}%)")
report.append(f"  Bot log: {last_log_age}")
report.append("")

if positions:
    report.append(f"**Open Positions ({len(positions)}):**")
    total_unrealized = 0
    for p in sorted(positions, key=lambda x: float(x.unrealized_plpc), reverse=True):
        pnl = float(p.unrealized_pl)
        pnl_p = float(p.unrealized_plpc) * 100
        total_unrealized += pnl
        e = "🟢" if pnl >= 0 else "🔴"
        report.append(f"  {e} `{p.symbol}` ${float(p.market_value):,.2f} | P/L: ${pnl:,.2f} ({pnl_p:+.2f}%)")
    report.append(f"  Unrealized total: ${total_unrealized:,.2f}")
else:
    report.append("**No open positions**")

report.append("")

if closed_trades:
    win_rate = len(wins) / len(closed_trades) * 100 if closed_trades else 0
    total_realized = sum(t.get("pnl", 0) for t in closed_trades)
    report.append(f"**Learning Stats ({len(closed_trades)} closed trades):**")
    report.append(f"  Win rate: {win_rate:.0f}% ({len(wins)}W / {len(losses)}L)")
    report.append(f"  Realized P/L: ${total_realized:,.2f}")
    if wins:
        report.append(f"  Avg win: ${sum(t['pnl'] for t in wins)/len(wins):,.2f}")
    if losses:
        report.append(f"  Avg loss: ${sum(t['pnl'] for t in losses)/len(losses):,.2f}")
    report.append(f"  Consec losses: {learning.get('consecutive_losses', 0)}")
    report.append(f"  Regime: {learning.get('regime', 'unknown')}")
    report.append(f"  Drawdown mode: {'⚠️ YES' if params.get('drawdown_mode') else '✅ No'}")
else:
    report.append("**No closed trades yet** (learning in progress)")

# Adaptive params
report.append("")
report.append(f"**Adaptive Params:**")
report.append(f"  Signal threshold: {params.get('min_signal_strength', 0.20):.2f}")
report.append(f"  Min R:R: {params.get('min_rr_ratio', 1.5):.1f}")
report.append(f"  Position size: {params.get('position_size_pct', 0.06)*100:.1f}%")
report.append(f"  Max positions: {params.get('max_positions', 6)}")

print("\n".join(report))
