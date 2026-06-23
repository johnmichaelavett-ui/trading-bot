# 🤖 Automated Trading Bot

Paper trading bot using Alpaca API with TradingView integration.

## Architecture

```
TradingView (Pine Script Strategies)
        ↓ webhooks (HTTPS POST)
FastAPI Webhook Server (port 8080)
        ↓ signal validation + risk management
Alpaca Paper Trading API
        ↓ order execution
Performance Tracker (strategy evaluation)
```

## Strategies

### 1. Opening Range Breakout (ORB)
- Identifies first 15-min high/low after market open
- Buys on breakout above OR high
- Historical win rate: 73-75%
- Best for: Trending markets

### 2. RSI(2) Mean Reversion
- Buys when RSI(2) < 10 (extremely oversold)
- Sells when RSI(2) > 90 (overbought)
- 200-day MA trend filter
- Historical win rate: 71-91%

## Setup

1. **Get Alpaca API keys:**
   - Sign up at https://app.alpaca.markets
   - Go to Paper Trading dashboard
   - Generate API Key and Secret Key

2. **Configure:**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Run:**
   ```bash
   python main.py
   ```

4. **Connect TradingView (optional):**
   - Set up ngrok: `ngrok http 8080`
   - Add webhook URL to TradingView alerts
   - Use Pine Scripts from strategies/pine/

## Endpoints

- `GET /health` - Health check
- `GET /status` - Bot status & positions
- `GET /performance` - Strategy reports
- `POST /webhook` - TradingView alerts
- `POST /emergency/close-all` - Close everything

## Risk Management

- Max 5% per position
- Max 2% daily loss (circuit breaker)
- Max 5 concurrent positions
- Max 20 trades per day
- Automatic stop-loss on all positions

## Project Structure

```
trading-bot/
├── main.py              # Entry point
├── config/
│   └── settings.py      # All configuration
├── core/
│   ├── broker.py        # Alpaca API wrapper
│   ├── engine.py        # Trading orchestrator
│   ├── risk_manager.py  # Risk rules
│   └── performance.py   # Performance tracking
├── strategies/
│   ├── base.py          # Strategy base class
│   ├── orb_strategy.py  # Opening Range Breakout
│   ├── rsi_mr_strategy.py # RSI Mean Reversion
│   └── pine/            # TradingView Pine Scripts
├── server/
│   └── webhook.py       # FastAPI webhook server
├── scripts/
│   └── check_status.py  # Quick status checker
└── logs/                # Trading logs
```
