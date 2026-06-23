"""
FastAPI Webhook Server
Receives TradingView alerts and routes them to the trading engine
"""
import logging
import json
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

app = FastAPI(title="Trading Bot Webhook Server", version="1.0")

# Will be set by main.py
engine = None

# TradingView IPs for validation
TRADINGVIEW_IPS = ["52.89.214.238", "34.212.75.30", "54.218.53.128", "52.32.178.7"]


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/status")
async def status():
    """Get trading bot status."""
    if engine:
        return engine.get_status()
    return {"error": "Engine not initialized"}


@app.post("/webhook")
async def webhook(request: Request):
    """Receive TradingView webhook alerts."""
    try:
        # Parse body
        body = await request.body()
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = {"message": body.decode()}
        
        logger.info(f"Webhook received: {data}")
        
        # Process the signal
        ticker = data.get("ticker", data.get("symbol", ""))
        action = data.get("action", data.get("side", ""))
        qty = data.get("contracts", data.get("qty", None))
        price = data.get("price", None)
        strategy = data.get("strategy", "webhook")
        
        if not ticker or not action:
            raise HTTPException(400, "Missing ticker or action")
        
        # Route to engine
        if engine:
            if action.lower() in ["buy", "long"]:
                if qty:
                    order = engine.broker.market_buy(ticker, qty=float(qty))
                else:
                    # Use risk manager for sizing
                    size = engine.risk_manager.calculate_position_size(ticker, 0.03)
                    if size > 0:
                        order = engine.broker.market_buy(ticker, qty=size)
                    else:
                        return {"status": "skipped", "reason": "Position size 0"}
                return {"status": "executed", "action": "buy", "symbol": ticker}
                
            elif action.lower() in ["sell", "short", "close"]:
                engine.broker.close_position(ticker)
                return {"status": "executed", "action": "sell", "symbol": ticker}
        
        return {"status": "received", "data": data}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Webhook error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post("/emergency/close-all")
async def emergency_close():
    """Emergency: close all positions and cancel all orders."""
    if engine:
        engine.broker.close_all_positions()
        return {"status": "all positions closed", "timestamp": datetime.now().isoformat()}
    return {"error": "Engine not initialized"}


@app.get("/performance")
async def performance():
    """Get performance reports."""
    if engine:
        return {
            "reports": engine.performance.get_all_reports(),
            "best_strategy": engine.performance.get_best_strategy(),
        }
    return {"error": "Engine not initialized"}
