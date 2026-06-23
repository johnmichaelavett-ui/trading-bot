"""
Alpaca Broker Client - handles all API communication
"""
import logging
from datetime import datetime, timedelta
from typing import Optional
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest, StopLimitOrderRequest,
    GetOrdersRequest, ClosePositionRequest
)
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType, QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient, CryptoHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest, CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

logger = logging.getLogger(__name__)


class AlpacaBroker:
    """Wrapper around Alpaca API for trading operations."""
    
    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        self.trading_client = TradingClient(api_key, secret_key, paper=paper)
        self.stock_data = StockHistoricalDataClient(api_key, secret_key)
        self.crypto_data = CryptoHistoricalDataClient()  # No keys needed for crypto data
        self.paper = paper
        logger.info(f"Alpaca broker initialized (paper={paper})")
    
    # === ACCOUNT ===
    def get_account(self):
        """Get account info (equity, buying power, etc.)."""
        return self.trading_client.get_account()
    
    def get_buying_power(self) -> float:
        account = self.get_account()
        return float(account.buying_power)
    
    def get_equity(self) -> float:
        account = self.get_account()
        return float(account.equity)
    
    def get_portfolio_value(self) -> float:
        account = self.get_account()
        return float(account.portfolio_value)
    
    # === ORDERS ===
    def market_buy(self, symbol: str, qty: float = None, notional: float = None,
                   time_in_force: TimeInForce = None) -> dict:
        """Submit a market buy order."""
        # Auto-detect crypto and use GTC
        if time_in_force is None:
            time_in_force = TimeInForce.GTC if ("/" in symbol or (symbol.endswith("USD") and len(symbol) > 4)) else TimeInForce.DAY
        params = {"symbol": symbol, "side": OrderSide.BUY, "time_in_force": time_in_force}
        if qty:
            params["qty"] = qty
        elif notional:
            params["notional"] = notional
        order = self.trading_client.submit_order(MarketOrderRequest(**params))
        logger.info(f"BUY {symbol} qty={qty} notional={notional} -> order_id={order.id}")
        return order
    
    def market_sell(self, symbol: str, qty: float = None, notional: float = None,
                    time_in_force: TimeInForce = None) -> dict:
        """Submit a market sell order."""
        if time_in_force is None:
            time_in_force = TimeInForce.GTC if ("/" in symbol or (symbol.endswith("USD") and len(symbol) > 4)) else TimeInForce.DAY
        params = {"symbol": symbol, "side": OrderSide.SELL, "time_in_force": time_in_force}
        if qty:
            params["qty"] = qty
        elif notional:
            params["notional"] = notional
        order = self.trading_client.submit_order(MarketOrderRequest(**params))
        logger.info(f"SELL {symbol} qty={qty} notional={notional} -> order_id={order.id}")
        return order
    
    def limit_buy(self, symbol: str, qty: float, limit_price: float,
                  time_in_force: TimeInForce = TimeInForce.DAY) -> dict:
        """Submit a limit buy order."""
        order = self.trading_client.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.BUY,
            time_in_force=time_in_force, limit_price=limit_price
        ))
        logger.info(f"LIMIT BUY {symbol} qty={qty} @ {limit_price}")
        return order
    
    def limit_sell(self, symbol: str, qty: float, limit_price: float,
                   time_in_force: TimeInForce = TimeInForce.DAY) -> dict:
        """Submit a limit sell order."""
        order = self.trading_client.submit_order(LimitOrderRequest(
            symbol=symbol, qty=qty, side=OrderSide.SELL,
            time_in_force=time_in_force, limit_price=limit_price
        ))
        logger.info(f"LIMIT SELL {symbol} qty={qty} @ {limit_price}")
        return order
    
    def bracket_order(self, symbol: str, qty: float, side: str,
                      take_profit: float, stop_loss: float) -> dict:
        """Submit a bracket order (entry + TP + SL)."""
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        order = self.trading_client.submit_order(MarketOrderRequest(
            symbol=symbol, qty=qty, side=order_side,
            time_in_force=TimeInForce.DAY,
            order_class="bracket",
            take_profit={"limit_price": take_profit},
            stop_loss={"stop_price": stop_loss}
        ))
        logger.info(f"BRACKET {side} {symbol} qty={qty} TP={take_profit} SL={stop_loss}")
        return order
    
    # === POSITIONS ===
    def get_positions(self) -> list:
        """Get all open positions."""
        return self.trading_client.get_all_positions()
    
    def get_position(self, symbol: str):
        """Get position for a specific symbol."""
        try:
            return self.trading_client.get_open_position(symbol)
        except Exception:
            return None
    
    def close_position(self, symbol: str, qty: float = None):
        """Close a position (full or partial)."""
        try:
            if qty:
                self.trading_client.close_position(symbol, ClosePositionRequest(qty=str(qty)))
            else:
                self.trading_client.close_position(symbol)
            logger.info(f"CLOSED position: {symbol} qty={qty or 'ALL'}")
            return True
        except Exception as e:
            logger.error(f"Failed to close {symbol}: {e}")
            return False
    
    def close_all_positions(self):
        """Emergency: close all positions."""
        self.trading_client.close_all_positions(cancel_orders=True)
        logger.warning("EMERGENCY: Closed all positions and cancelled all orders")
    
    # === ORDERS MANAGEMENT ===
    def get_open_orders(self) -> list:
        """Get all open orders."""
        return self.trading_client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN)
        )
    
    def cancel_order(self, order_id: str):
        """Cancel a specific order."""
        self.trading_client.cancel_order_by_id(order_id)
        logger.info(f"Cancelled order: {order_id}")
    
    def cancel_all_orders(self):
        """Cancel all open orders."""
        self.trading_client.cancel_orders()
        logger.info("Cancelled all open orders")
    
    # === MARKET DATA ===
    def get_bars(self, symbol: str, timeframe: str = "1Day", 
                 start: datetime = None, end: datetime = None, limit: int = 100):
        """Get historical bars for a symbol."""
        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "30Min": TimeFrame(30, TimeFrameUnit.Minute),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        tf = tf_map.get(timeframe, TimeFrame.Day)
        
        if not start:
            start = datetime.now() - timedelta(days=365)
        if not end:
            end = datetime.now()
            
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit
        )
        bars = self.stock_data.get_stock_bars(request)
        return bars[symbol] if symbol in bars else []
    
    def get_latest_quote(self, symbol: str):
        """Get current quote for a symbol."""
        request = StockLatestQuoteRequest(symbol_or_symbols=[symbol])
        quotes = self.stock_data.get_stock_latest_quote(request)
        return quotes.get(symbol)
    
    def get_current_price(self, symbol: str) -> float:
        """Get current market price (works for both stocks and crypto)."""
        # Detect crypto by slash or known crypto suffixes
        if "/" in symbol or symbol.endswith("USD") and len(symbol) > 4 and not symbol.startswith("T"):
            return self.get_crypto_price(symbol)
        quote = self.get_latest_quote(symbol)
        if quote:
            return float(quote.ask_price + quote.bid_price) / 2
        return 0.0
    
    def get_crypto_price(self, symbol: str) -> float:
        """Get current crypto price using crypto data client."""
        from alpaca.data.requests import CryptoLatestQuoteRequest
        try:
            # Ensure slash format for data API
            if "/" not in symbol:
                symbol = symbol[:-3] + "/" + symbol[-3:]
            request = CryptoLatestQuoteRequest(symbol_or_symbols=[symbol])
            quotes = self.crypto_data.get_crypto_latest_quote(request)
            if symbol in quotes:
                q = quotes[symbol]
                return float(q.ask_price + q.bid_price) / 2
        except Exception as e:
            logger.error(f"Error getting crypto price for {symbol}: {e}")
        return 0.0
    
    # === CRYPTO DATA ===
    def get_crypto_bars(self, symbol: str, timeframe: str = "1Day",
                        start: datetime = None, limit: int = 100):
        """Get crypto historical bars."""
        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        tf = tf_map.get(timeframe, TimeFrame.Day)
        if not start:
            start = datetime.now() - timedelta(days=30)
        
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            limit=limit
        )
        bars = self.crypto_data.get_crypto_bars(request)
        try:
            return bars[symbol]
        except (KeyError, TypeError):
            try:
                return bars.data.get(symbol, [])
            except:
                return []
    
    def get_crypto_bars_df(self, symbol: str, timeframe: str = "5Min",
                           start: datetime = None, limit: int = 100):
        """Get crypto bars as a DataFrame (more reliable)."""
        tf_map = {
            "1Min": TimeFrame.Minute,
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "1Hour": TimeFrame.Hour,
            "1Day": TimeFrame.Day,
        }
        tf = tf_map.get(timeframe, TimeFrame.Day)
        if not start:
            start = datetime.now() - timedelta(days=7)
        
        request = CryptoBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=start,
            limit=limit
        )
        bars = self.crypto_data.get_crypto_bars(request)
        try:
            df = bars.df
            if df.empty:
                return None
            # Reset multi-index to flat columns
            df = df.reset_index()
            if 'symbol' in df.columns:
                df = df[df['symbol'] == symbol] if 'symbol' in df.columns else df
            # Ensure we have the right columns
            rename_map = {}
            for col in df.columns:
                rename_map[col] = col.lower()
            df = df.rename(columns=rename_map)
            # Handle zero/missing volume by using vwap data or synthetic volume
            if 'volume' in df.columns and (df['volume'] == 0).all():
                df['volume'] = 1.0  # Synthetic volume for indicator calculation
            return df
        except Exception as e:
            logger.error(f"Error converting bars to DataFrame: {e}")
            return None
