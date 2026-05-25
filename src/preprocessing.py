import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pandas_ta as ta
import os

def load_and_clean_data(file_path):
    """
    Load and clean stock data.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # Normalize column names to lowercase
    df.columns = df.columns.str.lower()
    
    df = df.dropna()
    df['date'] = pd.to_datetime(df.index)
    return df


def add_advanced_indicators(df):
    """
    Add advanced technical indicators including unique features.
    """
    # Normalize column names
    df.columns = df.columns.str.lower()
    
    # Ensure required columns exist
    if 'close' not in df.columns:
        raise ValueError("DataFrame must have 'Close' column")
    if 'volume' not in df.columns:
        df['volume'] = 1.0  # Fallback
    
    # Basic indicators
    df['ma50'] = df['close'].rolling(window=50).mean()
    df['ma100'] = df['close'].rolling(window=100).mean()
    df['rsi'] = ta.rsi(df['close'], length=14)
    
    macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
    if macd is not None:
        df["macd"] = macd.iloc[:, 0]  # MACD line
        df["macd_signal"] = macd.iloc[:, 2]  # Signal line
    
    bb = ta.bbands(df["close"], length=20, std=2)
    if bb is not None:
        df["bb_upper"] = bb.iloc[:, 2]  # BBU
        df["bb_lower"] = bb.iloc[:, 0]  # BBL
    
    # UNIQUE FEATURES (6 new)
    # 1. Volatility (rolling std)
    df['volatility'] = df['close'].rolling(window=20).std()
    
    # 2. On Balance Volume (OBV)
    df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
    
    # 3. Average True Range (ATR)
    df['tr'] = np.maximum(df['high'] - df['low'], 
                          np.maximum(abs(df['high'] - df['close'].shift()), 
                                    abs(df['low'] - df['close'].shift())))
    df['atr'] = df['tr'].rolling(window=14).mean()
    
    # 4. Lagged returns (1d, 5d)
    df['return_lag1'] = df['close'].pct_change(1)
    df['return_lag5'] = df['close'].pct_change(5)
    
    # 5. VWAP (Volume Weighted Average Price)
    df['vwap'] = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
    
    # 6. Stochastic Oscillator %K
    low_14 = df['low'].rolling(14).min()
    high_14 = df['high'].rolling(14).max()
    df['stoch_k'] = 100 * (df['close'] - low_14) / (high_14 - low_14)

    # 7. EMA 12 & 26
    df['ema12'] = df['close'].ewm(span=12, adjust=False).mean()
    df['ema26'] = df['close'].ewm(span=26, adjust=False).mean()

    # 8. Price Rate of Change (ROC)
    df['roc'] = df['close'].pct_change(10) * 100

    # 9. Williams %R
    df['williams_r'] = -100 * (high_14 - df['close']) / (high_14 - low_14)

    # 10. Commodity Channel Index (CCI)
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    df['cci'] = (typical_price - typical_price.rolling(20).mean()) / (0.015 * typical_price.rolling(20).std())

    # 11. Price momentum (10-day)
    df['momentum'] = df['close'] - df['close'].shift(10)

    # 12. Average Directional Index (ADX) proxy
    df['plus_dm'] = np.where(df['high'].diff() > df['low'].diff().abs(), np.maximum(df['high'].diff(), 0), 0)
    df['minus_dm'] = np.where(df['low'].diff().abs() > df['high'].diff(), np.maximum(df['low'].diff().abs(), 0), 0)
    df['adx'] = (df['plus_dm'].rolling(14).mean() / (df['plus_dm'].rolling(14).mean() + df['minus_dm'].rolling(14).mean() + 1e-9)) * 100

    # 13. Anomaly score (z-score of returns)
    ret = df['close'].pct_change()
    df['anomaly_score'] = (ret - ret.rolling(20).mean()) / (ret.rolling(20).std() + 1e-9)

    return df.dropna()



def prepare_lstm_data(df, lookback=60):
    """
    Univariate LSTM (legacy).
    """
    return prepare_multivariate_lstm(df, lookback, univariate=True)

def prepare_multivariate_lstm(df, lookback=60, univariate=False):
    """
    Multivariate LSTM with all features.
    """
    df.columns = df.columns.str.lower()
    
    if univariate:
        data = df['close'].values.reshape(-1, 1)
    else:
        # Use all numeric columns except date
        feature_cols = df.select_dtypes(include=[np.number]).columns
        data = df[feature_cols].ffill().fillna(0).values
    
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i-lookback:i])
        y.append(scaled_data[i, 0])  # Predict close
    
    X, y = np.array(X), np.array(y)
    
    # Chronological split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    return X_train, X_test, y_train, y_test, scaler


def prepare_ml_data(df, target_col="close", test_size=0.2):
    """
    Prepare for traditional ML models (legacy - use prepare_ts_ml_data for time series).
    """
    return prepare_ts_ml_data(df, target_col, test_size)

def prepare_ts_ml_data(df, target_col="close", test_size=0.2):
    """
    Time-series aware data preparation - NO SHUFFLE, chronological split.
    """
    # Normalize column names
    df.columns = df.columns.str.lower()
    
    # Extended features including new unique ones
    features = ["open", "high", "low", "volume", "ma50", "ma100", "rsi", "macd", "macd_signal",
                "bb_upper", "bb_lower", "volatility", "obv", "atr", "return_lag1", "return_lag5",
                "vwap", "stoch_k", "ema12", "ema26", "roc", "williams_r", "cci", "momentum", "adx"]
    
    # Only use available features
    available_features = [f for f in features if f in df.columns]
    
    if not available_features:
        available_features = ["open", "high", "low", "volume"]
        available_features = [f for f in available_features if f in df.columns]
    
    df_ml = df[available_features + [target_col]].dropna()
    
    # Time-series split: chronological
    split_idx = int(len(df_ml) * (1 - test_size))
    X_train = df_ml[available_features].iloc[:split_idx]
    X_test = df_ml[available_features].iloc[split_idx:]
    y_train = df_ml[target_col].iloc[:split_idx]
    y_test = df_ml[target_col].iloc[split_idx:]
    
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
    
    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, scaler_X, scaler_y


