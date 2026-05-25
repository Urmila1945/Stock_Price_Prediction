import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st
from src.prediction import predict_next_days
from src.preprocessing import add_advanced_indicators


def fetch_live_price(symbol, update_interval=60):
    """
    Fetch live stock price with automatic updates.
    """
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d")
        
        if not data.empty:
            return {
                'symbol': symbol,
                'current_price': data['Close'].iloc[-1],
                'high': data['High'].iloc[-1],
                'low': data['Low'].iloc[-1],
                'volume': data['Volume'].iloc[-1],
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        return None
    except Exception as e:
        print(f"Error fetching live price: {str(e)}")
        return None


def get_intraday_data(symbol, interval='1m'):
    """
    Get intraday data for real-time analysis.
    Intervals: '1m', '5m', '15m', '30m', '60m'
    """
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period="1d", interval=interval)
        
        if not data.empty:
            data.columns = data.columns.str.lower()
            # Add basic indicators
            data['sma_5'] = data['close'].rolling(5).mean()
            data['sma_20'] = data['close'].rolling(20).mean()
            return data
        return None
    except Exception as e:
        print(f"Error fetching intraday data: {str(e)}")
        return None


def generate_trading_signals(intraday_data):
    """
    Generate trading signals based on intraday data.
    """
    if intraday_data is None or intraday_data.empty:
        return None
    
    signals = []
    data = intraday_data.copy()
    
    # SMA crossover signals
    if 'sma_5' in data.columns and 'sma_20' in data.columns:
        if data['sma_5'].iloc[-1] > data['sma_20'].iloc[-1] and data['sma_5'].iloc[-2] <= data['sma_20'].iloc[-2]:
            signals.append({'signal': 'BUY', 'type': 'Golden Cross', 'strength': 'Strong'})
        elif data['sma_5'].iloc[-1] < data['sma_20'].iloc[-1] and data['sma_5'].iloc[-2] >= data['sma_20'].iloc[-2]:
            signals.append({'signal': 'SELL', 'type': 'Death Cross', 'strength': 'Strong'})
    
    # Volume signal
    avg_volume = data['volume'].rolling(10).mean().iloc[-1]
    current_volume = data['volume'].iloc[-1]
    
    if current_volume > avg_volume * 1.5:
        if data['close'].iloc[-1] > data['close'].iloc[-2]:
            signals.append({'signal': 'BUY', 'type': 'High Volume Up', 'strength': 'Moderate'})
        else:
            signals.append({'signal': 'SELL', 'type': 'High Volume Down', 'strength': 'Moderate'})
    
    # Momentum signal (price change)
    price_change_pct = ((data['close'].iloc[-1] - data['close'].iloc[-5]) / data['close'].iloc[-5]) * 100
    if price_change_pct > 2:
        signals.append({'signal': 'BUY', 'type': 'Uptrend', 'strength': 'Weak', 'change_%': price_change_pct})
    elif price_change_pct < -2:
        signals.append({'signal': 'SELL', 'type': 'Downtrend', 'strength': 'Weak', 'change_%': price_change_pct})
    
    return signals if signals else None


def compare_live_vs_predicted(symbol, live_price, predicted_price):
    """
    Compare current live price with predicted price.
    """
    if live_price is None or predicted_price is None:
        return None
    
    difference = predicted_price - live_price
    pct_difference = (difference / live_price) * 100
    
    return {
        'live_price': live_price,
        'predicted_price': predicted_price,
        'difference': difference,
        'pct_difference': pct_difference,
        'prediction_direction': 'UP ⬆️' if difference > 0 else 'DOWN ⬇️'
    }


def get_price_alert(symbol, current_price, threshold_low, threshold_high):
    """
    Generate price alerts when price crosses thresholds.
    """
    alerts = []
    
    if current_price < threshold_low:
        alerts.append({
            'type': 'CRITICAL BUY',
            'message': f'{symbol} dropped below ₹{threshold_low}. Current: ₹{current_price:.2f}',
            'emoji': '🔴'
        })
    elif current_price > threshold_high:
        alerts.append({
            'type': 'SELL SIGNAL',
            'message': f'{symbol} crossed above ₹{threshold_high}. Current: ₹{current_price:.2f}',
            'emoji': '🟢'
        })
    
    return alerts


def get_market_hours_status(symbol):
    """
    Check if market is open for the given stock.
    """
    ticker = yf.Ticker(symbol)
    info = ticker.info
    
    is_open = info.get('marketState') == 'OPEN' if 'marketState' in info else None
    
    return {
        'symbol': symbol,
        'market_state': info.get('marketState', 'UNKNOWN'),
        'is_open': is_open,
        'regular_market_time': info.get('regularMarketTime', 'N/A')
    }
