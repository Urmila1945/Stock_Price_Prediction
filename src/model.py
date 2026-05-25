import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from src.preprocessing import prepare_ts_ml_data, prepare_multivariate_lstm, add_advanced_indicators

from src.data_collection import fetch_stock_data

MODEL_PATHS = {
    'linear': 'models/linear_model.pkl',
    'rf': 'models/rf_model.pkl',
    'lstm': 'models/lstm_model.h5',
    'xgboost': 'models/xgboost_model.pkl',
    'prophet': 'models/prophet_model.pkl'
}


def train_linear_model(df):
    """
    Train enhanced Linear Regression with Ridge, PolynomialFeatures, walk-forward validation.
    """
    df = add_advanced_indicators(df)
    X_train, X_test, y_train, y_test, scaler_X, scaler_y = prepare_ts_ml_data(df)
    
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import TimeSeriesSplit
    
    # Pipeline with poly features + Ridge (regularized linear)
    model = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('ridge', Ridge(alpha=1.0))
    ])
    
    # Walk-forward validation for time series
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    for train_idx, val_idx in tscv.split(X_train):
        model.fit(X_train[train_idx], y_train[train_idx])
        scores.append(model.score(X_train[val_idx], y_train[val_idx]))
    
    # Final fit
    model.fit(X_train, y_train)
    
    print(f"Walk-forward CV R2 scores: {scores}, Mean: {np.mean(scores):.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATHS['linear'])
    joblib.dump({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'models/scalers_ml.pkl')
    
    return model, (X_test, y_test, scaler_X, scaler_y)


def train_rf_model(df):
    """
    Train Random Forest (updated with new preprocess).
    """
    df = add_advanced_indicators(df)
    X_train, X_test, y_train, y_test, scaler_X, scaler_y = prepare_ts_ml_data(df)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATHS['rf'])
    joblib.dump({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'models/scalers_ml.pkl')
    
    return model, (X_test, y_test, scaler_X, scaler_y)


def train_lstm_model(df, lookback=60):
    """
    Train multivariate LSTM model.
    """
    df = add_advanced_indicators(df)
    X_train, X_test, y_train, y_test, scaler = prepare_multivariate_lstm(df, lookback)
    
    n_features = X_train.shape[2]
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(lookback, n_features)),
        Dropout(0.2),
        LSTM(100, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.1, verbose=0)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model.save(MODEL_PATHS['lstm'])
    joblib.dump(scaler, 'models/lstm_scaler.pkl')
    
    return model, (X_test, y_test, scaler)


def train_xgboost_model(df):
    """
    Train XGBoost model (advanced gradient boosting).
    """
    df = add_advanced_indicators(df)
    X_train, X_test, y_train, y_test, scaler_X, scaler_y = prepare_ts_ml_data(df)
    
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATHS['xgboost'])
    joblib.dump({'scaler_X': scaler_X, 'scaler_y': scaler_y}, 'models/scalers_ml.pkl')
    
    return model, (X_test, y_test, scaler_X, scaler_y)

def evaluate_model(y_true, y_pred, model_name):
    """
    Evaluate with metrics.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def train_prophet_model(df):
    """
    Train Facebook Prophet model for time-series forecasting.
    """
    from prophet import Prophet

    df = add_advanced_indicators(df)
    prophet_df = df[['close']].reset_index()
    prophet_df.columns = ['ds', 'y']
    prophet_df['ds'] = pd.to_datetime(prophet_df['ds']).dt.tz_localize(None)

    model = Prophet(daily_seasonality=True, yearly_seasonality=True, weekly_seasonality=True,
                    changepoint_prior_scale=0.05)
    model.fit(prophet_df)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, MODEL_PATHS['prophet'])

    # Evaluate on last 20% as test
    split = int(len(prophet_df) * 0.8)
    test_df = prophet_df.iloc[split:]
    forecast = model.predict(test_df[['ds']])
    y_test = test_df['y'].values
    y_pred = forecast['yhat'].values

    # Dummy scaler-compatible return
    return model, (y_test, y_pred, None, None)


