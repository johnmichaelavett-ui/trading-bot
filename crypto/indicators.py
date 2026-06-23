"""
Technical Indicators - Computed locally, no external dependencies besides ta/numpy/pandas
"""
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import MACD, EMAIndicator, SMAIndicator, ADXIndicator
from ta.volatility import BollingerBands, AverageTrueRange, KeltnerChannel
from ta.volume import VolumeWeightedAveragePrice, OnBalanceVolumeIndicator


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators on OHLCV dataframe.
    Input df must have columns: open, high, low, close, volume
    """
    if len(df) < 30:
        return df
    
    # === MOMENTUM ===
    rsi14 = RSIIndicator(df["close"], window=14)
    df["rsi_14"] = rsi14.rsi()
    
    rsi2 = RSIIndicator(df["close"], window=2)
    df["rsi_2"] = rsi2.rsi()
    
    rsi7 = RSIIndicator(df["close"], window=7)
    df["rsi_7"] = rsi7.rsi()
    
    # Stochastic RSI
    stoch_rsi = StochRSIIndicator(df["close"], window=14, smooth1=3, smooth2=3)
    df["stoch_rsi_k"] = stoch_rsi.stochrsi_k()
    df["stoch_rsi_d"] = stoch_rsi.stochrsi_d()
    
    # MACD
    macd = MACD(df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    
    # === TREND ===
    df["ema_5"] = EMAIndicator(df["close"], window=5).ema_indicator()
    df["ema_8"] = EMAIndicator(df["close"], window=8).ema_indicator()
    df["ema_13"] = EMAIndicator(df["close"], window=13).ema_indicator()
    df["ema_21"] = EMAIndicator(df["close"], window=21).ema_indicator()
    df["ema_50"] = EMAIndicator(df["close"], window=50).ema_indicator()
    df["sma_20"] = SMAIndicator(df["close"], window=20).sma_indicator()
    
    if len(df) >= 200:
        df["sma_200"] = SMAIndicator(df["close"], window=200).sma_indicator()
    
    # ADX (trend strength)
    if len(df) >= 28:
        adx = ADXIndicator(df["high"], df["low"], df["close"], window=14)
        df["adx"] = adx.adx()
        df["adx_pos"] = adx.adx_pos()
        df["adx_neg"] = adx.adx_neg()
    
    # === VOLATILITY ===
    bb = BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_pct"] = bb.bollinger_pband()
    
    atr = AverageTrueRange(df["high"], df["low"], df["close"], window=14)
    df["atr"] = atr.average_true_range()
    df["atr_pct"] = df["atr"] / df["close"]
    
    # Keltner Channels
    kc = KeltnerChannel(df["high"], df["low"], df["close"], window=20)
    df["kc_upper"] = kc.keltner_channel_hband()
    df["kc_lower"] = kc.keltner_channel_lband()
    
    # === VOLUME ===
    if len(df) >= 20:
        df["vol_sma_20"] = df["volume"].rolling(20).mean()
        df["vol_ratio"] = df["volume"] / df["vol_sma_20"]
    
    obv = OnBalanceVolumeIndicator(df["close"], df["volume"])
    df["obv"] = obv.on_balance_volume()
    
    # === DERIVED SIGNALS ===
    # EMA ribbon alignment (bullish when 5>8>13>21)
    df["ema_ribbon_bull"] = (
        (df["ema_5"] > df["ema_8"]) & 
        (df["ema_8"] > df["ema_13"]) & 
        (df["ema_13"] > df["ema_21"])
    ).astype(float)
    
    # BB squeeze (Keltner inside Bollinger = low volatility, breakout incoming)
    df["bb_squeeze"] = (
        (df["bb_lower"] > df["kc_lower"]) & 
        (df["bb_upper"] < df["kc_upper"])
    ).astype(float)
    
    # Price momentum (rate of change)
    df["roc_5"] = df["close"].pct_change(5) * 100
    df["roc_10"] = df["close"].pct_change(10) * 100
    
    # MACD crossover signals
    df["macd_cross_up"] = ((df["macd"] > df["macd_signal"]) & 
                            (df["macd"].shift(1) <= df["macd_signal"].shift(1))).astype(float)
    df["macd_cross_down"] = ((df["macd"] < df["macd_signal"]) & 
                              (df["macd"].shift(1) >= df["macd_signal"].shift(1))).astype(float)
    
    return df


def detect_divergence(prices: pd.Series, indicator: pd.Series, window: int = 14) -> str:
    """Detect bullish/bearish RSI divergence."""
    if len(prices) < window * 2:
        return "none"
    
    recent_prices = prices.iloc[-window:]
    recent_ind = indicator.iloc[-window:]
    prev_prices = prices.iloc[-window*2:-window]
    prev_ind = indicator.iloc[-window*2:-window]
    
    price_low_now = recent_prices.min()
    price_low_prev = prev_prices.min()
    ind_low_now = recent_ind.min()
    ind_low_prev = prev_ind.min()
    
    price_high_now = recent_prices.max()
    price_high_prev = prev_prices.max()
    ind_high_now = recent_ind.max()
    ind_high_prev = prev_ind.max()
    
    # Bullish: price lower low, RSI higher low
    if price_low_now < price_low_prev and ind_low_now > ind_low_prev:
        return "bullish"
    
    # Bearish: price higher high, RSI lower high
    if price_high_now > price_high_prev and ind_high_now < ind_high_prev:
        return "bearish"
    
    return "none"
