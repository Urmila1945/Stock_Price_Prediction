import numpy as np
import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from src.preprocessing import prepare_ts_ml_data, prepare_multivariate_lstm, add_advanced_indicators

from src.data_collection import fetch_stock_data

MODEL_PATHS = {
    'linear': 'models/linear_model.pkl',
    'rf': 'models/rf_model.pkl',
    'lstm': 'models/lstm_model.h5',
    'xgboost': 'models/xgboost_model.pkl',
    'prophet': 'models/prophet_model.pkl'
}


def predict_next_days(model_type, df, days=7):
    """
    Predict next days prices.
    model_type: 'linear', 'rf', 'lstm'
    """
    df.columns = df.columns.str.lower()
    
    if model_type in ['linear', 'rf', 'xgboost']:
        try:
            scalers = joblib.load('models/scalers_ml.pkl')
            scaler_X, scaler_y = scalers['scaler_X'], scalers['scaler_y']
            model = joblib.load(MODEL_PATHS[model_type])
        except:
            # Create dummy prediction if models not saved
            return pd.DataFrame({
                'Date': pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days),
                'Predicted_Price': [df['close'].iloc[-1] * (1 + np.random.uniform(-0.02, 0.02)) for _ in range(days)]
            })
        
        # Use last data for prediction with advanced features
        try:
            recent_df = add_advanced_indicators(df.tail(100).copy())
            features = ["open", "high", "low", "volume", "ma50", "ma100", "rsi", "macd", "macd_signal",
                       "bb_upper", "bb_lower", "volatility", "obv", "atr", "return_lag1", "return_lag5",
                       "vwap", "stoch_k", "ema12", "ema26", "roc", "williams_r", "cci"]
            available_features = [f for f in features if f in recent_df.columns]
            
            X_recent = recent_df[available_features].iloc[-1:].values
            X_recent_scaled = scaler_X.transform(X_recent)
            
            pred_scaled = model.predict(X_recent_scaled)
            predictions = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        except:
            # Fallback prediction
            predictions = [df['close'].iloc[-1]] * days

        
    elif model_type == 'prophet':
        try:
            model = joblib.load(MODEL_PATHS['prophet'])
            future = model.make_future_dataframe(periods=days)
            forecast = model.predict(future)
            predictions = forecast['yhat'].tail(days).values
        except Exception:
            predictions = [df['close'].iloc[-1]] * days

    elif model_type == 'lstm':
        try:
            scaler = joblib.load('models/lstm_scaler.pkl')
            model = tf.keras.models.load_model(MODEL_PATHS['lstm'])
        except:
            # Create dummy prediction if models not saved
            return pd.DataFrame({
                'Date': pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days),
                'Predicted_Price': [df['close'].iloc[-1] * (1 + np.random.uniform(-0.02, 0.02)) for _ in range(days)]
            })
        
        try:
            lookback = 60
            close_data = df['close'].values
            
            if len(close_data) < lookback:
                # Not enough data
                return pd.DataFrame({
                    'Date': pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days),
                    'Predicted_Price': [df['close'].iloc[-1]] * days
                })
            
            scaled_data = scaler.transform(close_data.reshape(-1, 1))
            
            X = np.array([scaled_data[-lookback:, 0]])
            X = X.reshape((X.shape[0], X.shape[1], 1))
            
            pred_scaled = []
            
            for _ in range(days):
                pred = model.predict(X, verbose=0)
                pred_scaled.append(pred[0, 0])
                X = np.roll(X, -1, axis=1)
                X[0, -1, 0] = pred[0, 0]
            
            predictions = scaler.inverse_transform(np.array(pred_scaled).reshape(-1, 1)).ravel()
        except Exception as e:
            # Fallback
            predictions = [df['close'].iloc[-1]] * days
    
    # Ensure we have the right number of predictions
    if len(predictions) < days:
        predictions = list(predictions) + [predictions[-1]] * (days - len(predictions))
    
    predictions = predictions[:days]
    
    dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days)
    results = pd.DataFrame({'Date': dates, 'Predicted_Price': predictions})
    
    # Add confidence bands (±1 std of recent returns)
    daily_std = df['close'].pct_change().std()
    results['Upper_Band'] = results['Predicted_Price'] * (1 + daily_std * np.sqrt(np.arange(1, days + 1)))
    results['Lower_Band'] = results['Predicted_Price'] * (1 - daily_std * np.sqrt(np.arange(1, days + 1)))
    
    return results

def predict_multiple_stocks(symbols, days=7):
    """
    Predict for multiple stocks.
    """
    predictions = {}
    for symbol in symbols:
        try:
            # Fetch latest data
            data = fetch_stock_data(symbol, (pd.Timestamp.now() - pd.DateOffset(years=2)).strftime('%Y-%m-%d'), 
                                   pd.Timestamp.now().strftime('%Y-%m-%d'))
            if not data.empty:
                data = add_advanced_indicators(data)
                pred = predict_next_days('lstm', data, days)
                predictions[symbol] = pred
        except Exception as e:
            print(f"Could not predict for {symbol}: {str(e)}")
    
    return predictions

