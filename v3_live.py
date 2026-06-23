"""
V3.3 LIVE CONNECTOR — Bidirectional Trading (Longs + Shorts)
=============================================================
- Stocks: Full long AND short capability
- Crypto: Long or cash only (Alpaca doesn't support crypto spot shorting)
- Position sync on every cycle
- Weekend = crypto only
"""

import os, sys, time, json, logging
import schedule, numpy as np, pandas as pd, yfinance as yf
from datetime import datetime
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_engine import PortfolioEngine, Config
from ai_layer import AIGate

load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

API_KEY = os.getenv('ALPACA_API_KEY')
SECRET_KEY = os.getenv('ALPACA_SECRET_KEY')
PAPER = os.getenv('ALPACA_PAPER', 'true').lower() == 'true'
trading_client = TradingClient(API_KEY, SECRET_KEY, paper=PAPER)

os.makedirs('logs', exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[logging.FileHandler('logs/v3_live.log'), logging.StreamHandler()])
log = logging.getLogger('V3.3')

engine = PortfolioEngine(Config())
engine.load_state()
ai_gate = AIGate(log_dir='logs')

# ── Helpers ──
def is_weekend(): return datetime.now().weekday() >= 5
def fetch(ticker, days=250):
    df = yf.download(ticker, period=f"{days}d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    return df
def get_vix():
    try:
        v = fetch('^VIX', 5); return float(v['Close'].iloc[-1])
    except: return 20.0
def get_account():
    a = trading_client.get_account()
    return {'equity': float(a.equity), 'cash': float(a.cash)}

# ── Position Sync ──
def sync_positions():
    alpaca_pos = {p.symbol: p for p in trading_client.get_all_positions()}
    ghosts = []
    for key, pos in list(engine.positions.items()):
        sym = pos['symbol'].replace('/', '')
        if sym not in alpaca_pos and pos['symbol'] not in alpaca_pos:
            ghosts.append(key)
    for key in ghosts:
        pos = engine.positions.pop(key)
        log.warning(f"👻 Ghost removed: {key} ({pos['symbol']})")
        engine.trade_logger.log_trade({
            'strategy': key, 'symbol': pos['symbol'], 'pnl_pct': 0, 'pnl_usd': 0,
            'entry_time': pos.get('entry_time',''), 'exit_time': datetime.now().isoformat(),
            'signal_reason': 'GHOST_CLEANUP'})
    return len(ghosts), len(alpaca_pos)

# ── Order Execution ──
def place_order(symbol, side, notional, is_crypto=False):
    try:
        tif = TimeInForce.GTC if is_crypto else TimeInForce.DAY
        if is_crypto and '/' not in symbol: symbol = f"{symbol}/USD"
        order = MarketOrderRequest(symbol=symbol, notional=round(notional, 2),
            side=OrderSide.BUY if side == 'buy' else OrderSide.SELL, time_in_force=tif)
        result = trading_client.submit_order(order)
        log.info(f"✅ {side.upper()} {symbol} ${notional:,.2f} | ID:{result.id}")
        return {'order_id': str(result.id)}
    except Exception as e:
        log.error(f"❌ {side} {symbol} ${notional:,.2f} | {e}")
        return {'error': str(e)}

def close_position(symbol, is_crypto=False):
    try:
        sym = symbol.replace('/', '') if is_crypto else symbol
        trading_client.close_position(sym)
        log.info(f"✅ CLOSED {symbol}")
        return {'closed': symbol}
    except Exception as e:
        log.error(f"❌ CLOSE {symbol}: {e}")
        return {'error': str(e)}

# ── Strategy Execution (Bidirectional) ──
def execute(strategy, symbol, data, is_crypto=False, can_short=True):
    """Execute a strategy — handles long, short, exit_long, exit_short, exit_all."""
    signal = engine.get_signal(strategy, data)
    action = signal['action']
    has_pos = engine.has_position(strategy)
    pos_data = engine.positions.get(strategy) if has_pos else None
    pos_side = pos_data.get('side', 'long') if pos_data else None
    
    def _close_and_log(exit_price):
        pos = engine.positions[strategy]
        entry_price = pos['entry_price']
        side = pos.get('side', 'long')
        if side == 'long':
            pnl_pct = (exit_price - entry_price) / entry_price if entry_price > 0 else 0
        else:  # short
            pnl_pct = (entry_price - exit_price) / entry_price if entry_price > 0 else 0
        pnl_usd = pnl_pct * pos['size']
        
        engine.trade_logger.log_trade({
            'strategy': strategy, 'symbol': symbol, 'side': side,
            'entry_price': entry_price, 'exit_price': exit_price,
            'pnl_pct': pnl_pct, 'pnl_usd': pnl_usd,
            'entry_time': pos['entry_time'], 'exit_time': datetime.now().isoformat(),
            'regime': engine.regime.current_regime.value,
            'signal_reason': signal.get('reason', ''),
        })
        engine.daily_pnl += pnl_usd
        engine.consecutive_losses = engine.consecutive_losses + 1 if pnl_pct < 0 else 0
        del engine.positions[strategy]
        emoji = "🟢" if pnl_pct > 0 else "🔴"
        log.info(f"{emoji} {strategy} {side.upper()} closed: {pnl_pct:+.2%} (${pnl_usd:+,.2f})")
    
    # ── ENTER LONG ──
    if action == 'long' and not has_pos:
        size = engine.get_position_size(strategy, is_short=False)
        if not engine.can_open_position(size):
            return
        
        # === AI GATE CHECK ===
        ai_features = {
            'rsi2': signal.get('rsi2', 50), 'rsi14': signal.get('rsi14', 50),
            'dist_ema20_pct': (signal.get('price',0) - signal.get('ema20',signal.get('price',1))) / max(signal.get('ema20',1),1) if signal.get('ema20') else 0,
            'dist_sma200_pct': (signal.get('price',0) - signal.get('sma200',signal.get('price',1))) / max(signal.get('sma200',1),1) if signal.get('sma200') else 0,
            'vol_30d': signal.get('vol30', 0.5), 'vix': signal.get('vix', 20),
            'dd_from_high': signal.get('dd', 0),
            'day_of_week': datetime.now().weekday(), 'hour': datetime.now().hour,
            'month': datetime.now().month,
            'regime_encoded': {'bull':3,'normal':2,'cautious':1,'crisis':0}.get(engine.regime.current_regime.value, 2),
            'consecutive_losses': engine.consecutive_losses,
            'strategy_win_rate': engine.trade_logger.get_strategy_stats(strategy).get('win_rate', 0.5),
            'is_short': 0,
        }
        ai_allowed, ai_details = ai_gate.evaluate(symbol, 'long', ai_features)
        if not ai_allowed:
            log.info(f"🧠 {strategy} BLOCKED by AI: {ai_details.get('catalyst_reason','')} | {ai_details.get('ml_reason','')}")
            return
        
        log.info(f"📈 {strategy} LONG {symbol} ${size:,.2f} | {signal.get('reason','')} | 🧠 AI:{ai_details.get('catalyst_label','?')}")
        result = place_order(symbol, 'buy', size, is_crypto)
        if 'order_id' in result:
            engine.positions[strategy] = {
                'symbol': symbol, 'entry_price': signal.get('price', 0),
                'size': size, 'entry_time': datetime.now().isoformat(),
                'strategy': strategy, 'side': 'long', 'is_crypto': is_crypto}
    
    # ── ENTER SHORT (stocks only) ──
    elif action == 'short' and not has_pos and can_short and not is_crypto:
        size = engine.get_position_size(strategy, is_short=True)
        if not engine.can_open_position(size):
            return
        
        # === AI GATE CHECK (SHORT) ===
        ai_features = {
            'rsi2': signal.get('rsi2', 50), 'rsi14': signal.get('rsi14', 50),
            'dist_ema20_pct': (signal.get('price',0) - signal.get('ema20',signal.get('price',1))) / max(signal.get('ema20',1),1) if signal.get('ema20') else 0,
            'dist_sma200_pct': (signal.get('price',0) - signal.get('sma200',signal.get('price',1))) / max(signal.get('sma200',1),1) if signal.get('sma200') else 0,
            'vol_30d': signal.get('vol30', 0.5), 'vix': signal.get('vix', 20),
            'dd_from_high': signal.get('dd', 0),
            'day_of_week': datetime.now().weekday(), 'hour': datetime.now().hour,
            'month': datetime.now().month,
            'regime_encoded': {'bull':3,'normal':2,'cautious':1,'crisis':0}.get(engine.regime.current_regime.value, 2),
            'consecutive_losses': engine.consecutive_losses,
            'strategy_win_rate': engine.trade_logger.get_strategy_stats(strategy).get('win_rate', 0.5),
            'is_short': 1,
        }
        ai_allowed, ai_details = ai_gate.evaluate(symbol, 'short', ai_features)
        if not ai_allowed:
            log.info(f"🧠 {strategy} SHORT BLOCKED by AI: {ai_details.get('catalyst_reason','')} | {ai_details.get('ml_reason','')}")
            return
        
        log.info(f"📉 {strategy} SHORT {symbol} ${size:,.2f} | {signal.get('reason','')} | 🧠 AI:{ai_details.get('catalyst_label','?')}")
        result = place_order(symbol, 'sell', size, is_crypto)
        if 'order_id' in result:
            engine.positions[strategy] = {
                'symbol': symbol, 'entry_price': signal.get('price', 0),
                'size': size, 'entry_time': datetime.now().isoformat(),
                'strategy': strategy, 'side': 'short', 'is_crypto': is_crypto}
    
    # ── EXIT LONG ──
    elif action in ('exit_long', 'exit_all') and has_pos and pos_side == 'long':
        log.info(f"📤 {strategy} EXIT LONG {symbol} | {signal.get('reason','')}")
        result = close_position(symbol, is_crypto)
        if 'closed' in result:
            _close_and_log(signal.get('price', 0))
    
    # ── EXIT SHORT ──
    elif action in ('exit_short', 'exit_all') and has_pos and pos_side == 'short':
        log.info(f"📤 {strategy} EXIT SHORT {symbol} | {signal.get('reason','')}")
        result = close_position(symbol, is_crypto)
        if 'closed' in result:
            _close_and_log(signal.get('price', 0))
    
    # ── STALE CHECK (Turnaround Tuesday 4-day timeout) ──
    elif has_pos and 'tt_' in strategy:
        entry = datetime.fromisoformat(pos_data['entry_time'])
        if (datetime.now() - entry).days >= 4:
            log.info(f"⏰ {strategy} TIMEOUT {symbol}")
            result = close_position(symbol, is_crypto)
            if 'closed' in result:
                _close_and_log(float(data['Close'].iloc[-1]))

# ── Main Cycle ──
def run_cycle():
    weekend = is_weekend()
    mode = "🌙 CRYPTO" if weekend else "☀️ FULL"
    log.info(f"{'='*50}")
    log.info(f"🔄 CYCLE | {mode}")
    
    try:
        ghosts, alpaca_n = sync_positions()
        account = get_account()
        engine.equity = account['equity']
        
        btc = fetch('BTC-USD', 100)
        eth = fetch('ETH-USD', 100)
        sol = fetch('SOL-USD', 100)
        vix = get_vix()
        
        if not weekend:
            spy = fetch('SPY', 250)
            qqq = fetch('QQQ', 250)
            spy_200 = float(spy['Close'].rolling(200).mean().iloc[-1])
            spy_above = float(spy['Close'].iloc[-1]) > spy_200
        else:
            spy = qqq = None; spy_above = True
        
        regime = engine.regime.detect(vix, spy_above)
        log.info(f"💰 ${account['equity']:,.2f} | VIX:{vix:.1f} | {regime.value} | Pos:{len(engine.positions)} | Alpaca:{alpaca_n}")
        
        if not engine.check_risk_limits():
            engine.save_state(); return
        
        # Crypto (24/7) — long only
        execute('ema_btc', 'BTC/USD', btc, is_crypto=True, can_short=False)
        execute('ema_eth', 'ETH/USD', eth, is_crypto=True, can_short=False)
        execute('ema_sol', 'SOL/USD', sol, is_crypto=True, can_short=False)
        
        # Stocks (weekdays) — long AND short
        if not weekend and spy is not None:
            execute('rsi2_long', 'SPY', spy, can_short=False)  # Long-only strategy
            execute('rsi2_short', 'SPY', spy, can_short=True)   # Short-only strategy
            execute('tt_long', 'SPY', spy, can_short=False)
            execute('tt_short', 'SPY', spy, can_short=True)
            execute('tom_long', 'QQQ', qqq, can_short=False)
            execute('tom_short', 'QQQ', qqq, can_short=True)
            execute('ema_spy_short', 'SPY', spy, can_short=True)
        elif weekend:
            log.info("🌙 Weekend — stocks paused, crypto scanning")
        
        engine.equity_curve.append({
            'date': datetime.now().isoformat(), 'equity': account['equity'],
            'regime': regime.value, 'positions': len(engine.positions)})
        engine.save_state()
        
        # AI maintenance (retrain ML model if needed)
        ai_gate.periodic_maintenance()
        
        longs = sum(1 for p in engine.positions.values() if p.get('side') == 'long')
        shorts = sum(1 for p in engine.positions.values() if p.get('side') == 'short')
        log.info(f"✅ Done | 📈{longs} longs 📉{shorts} shorts | ${engine.total_exposure():,.2f} exposure")
        
    except Exception as e:
        log.error(f"❌ ERROR: {e}", exc_info=True)

def daily_reset():
    engine.daily_pnl = 0.0; engine.consecutive_losses = 0
    log.info("🌅 Daily reset")

def status_report():
    try:
        a = get_account()
        ap = trading_client.get_all_positions()
        pos = ", ".join(f"{p.symbol}:{p.side[0].upper()}{float(p.unrealized_pl):+,.0f}" for p in ap) or "none"
        log.info(f"📊 ${a['equity']:,.2f} | [{pos}] | Engine:{len(engine.positions)} | {engine.regime.current_regime.value}")
    except Exception as e:
        log.error(f"Status err: {e}")

# ── Main ──
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("  V3.3 — BIDIRECTIONAL ENGINE (Longs + Shorts)")
    log.info("=" * 60)
    
    try:
        a = get_account()
        log.info(f"✅ Alpaca {'PAPER' if PAPER else '⚠️LIVE'} | ${a['equity']:,.2f}")
    except Exception as e:
        log.error(f"❌ Connection failed: {e}"); sys.exit(1)
    
    sync_positions(); engine.save_state()
    run_cycle()
    
    schedule.every(15).minutes.do(run_cycle)
    schedule.every(1).hours.do(status_report)
    schedule.every().day.at("00:01").do(daily_reset)
    
    log.info(f"⏰ Live | {'Weekend' if is_weekend() else 'Weekday'} | 15min cycles")
    while True:
        try:
            schedule.run_pending(); time.sleep(10)
        except KeyboardInterrupt:
            log.info("🛑 Shutdown"); engine.save_state(); break
        except Exception as e:
            log.error(f"Loop: {e}"); time.sleep(60)
