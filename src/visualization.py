import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import os

sns.set_style('whitegrid')

def plot_historical_data(df, symbol):
    """
    Plot historical price, volume, MA.
    """
    df.columns = df.columns.str.lower()
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Price plot
    axes[0].plot(df.index, df['close'], label='Close Price', linewidth=2)
    if 'ma50' in df.columns:
        axes[0].plot(df.index, df['ma50'], label='MA50', alpha=0.7)
    if 'ma100' in df.columns:
        axes[0].plot(df.index, df['ma100'], label='MA100', alpha=0.7)
    axes[0].set_title(f'{symbol} Stock Price & Moving Averages')
    axes[0].legend()
    axes[0].grid(True)
    
    # Volume
    axes[1].bar(df.index, df['volume'], alpha=0.6, color='orange')
    axes[1].set_title('Volume')
    axes[1].grid(True)
    
    plt.tight_layout()
    return fig

def plot_predictions(df, y_test, predictions, model_name):
    """
    Plot actual vs predicted.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(df.index[-len(y_test):], y_test, label='Actual', linewidth=2)
    ax.plot(df.index[-len(predictions):], predictions, label=f'{model_name} Predicted', linewidth=2)
    ax.set_title(f'Actual vs Predicted Prices - {model_name}')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    return fig

def plotly_candlestick(df):
    """
    Interactive candlestick chart for Streamlit.
    """
    df_copy = df.copy()
    df_copy.columns = df_copy.columns.str.lower()
    
    # Ensure we have the required columns
    if 'open' not in df_copy.columns or 'close' not in df_copy.columns:
        # Fallback to simple line chart
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_copy.index, y=df_copy['close'], 
                               mode='lines', name='Close Price'))
        fig.update_layout(title='Stock Price', xaxis_title='Date', yaxis_title='Price')
        return fig
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                       vertical_spacing=0.03, subplot_titles=('Price', 'Volume'),
                       row_width=[0.7, 0.3])
    
    fig.add_trace(go.Candlestick(x=df_copy.index,
                                open=df_copy['open'], 
                                high=df_copy['high'],
                                low=df_copy['low'], 
                                close=df_copy['close'],
                                name='Price'), row=1, col=1)
    
    fig.add_trace(go.Bar(x=df_copy.index, y=df_copy['volume'], name='Volume', 
                        marker_color='orange'), row=2, col=1)
    
    fig.update_layout(title='Stock Price Candlestick & Volume', xaxis_rangeslider_visible=False)
    return fig

def save_plot(fig, filename):
    """
    Save plot to file.
    """
    os.makedirs('report', exist_ok=True)
    fig.savefig(f'report/{filename}', dpi=300, bbox_inches='tight')


def get_support_resistance(df, window=20):
    """
    Auto-detect support and resistance levels using local min/max.
    """
    df = df.copy()
    df.columns = df.columns.str.lower()
    highs = df['high'].rolling(window, center=True).max()
    lows = df['low'].rolling(window, center=True).min()
    resistance = df['high'][df['high'] == highs].dropna().tail(5).values
    support = df['low'][df['low'] == lows].dropna().tail(5).values
    return sorted(set(resistance.round(2))), sorted(set(support.round(2)))


def heikin_ashi(df):
    """
    Compute Heikin-Ashi OHLC values.
    """
    df = df.copy()
    df.columns = df.columns.str.lower()
    ha = pd.DataFrame(index=df.index)
    ha['close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    ha['open'] = ((df['open'].shift(1) + df['close'].shift(1)) / 2).fillna(df['open'])
    ha['high'] = pd.concat([df['high'], ha['open'], ha['close']], axis=1).max(axis=1)
    ha['low'] = pd.concat([df['low'], ha['open'], ha['close']], axis=1).min(axis=1)
    return ha


def plot_feature_importance(model, feature_names, model_type, top_n=15):
    """
    Plot feature importance for RF and XGBoost models.
    """
    try:
        if model_type == 'rf':
            importances = model.feature_importances_
        elif model_type == 'xgboost':
            importances = model.feature_importances_
        elif model_type == 'linear':
            # For pipeline with Ridge, get coefficients from last step
            coefs = np.abs(model.named_steps['ridge'].coef_)
            # poly features expand, so just use mean abs coef per original feature
            importances = coefs[:len(feature_names)]
        else:
            return None

        idx = np.argsort(importances)[-top_n:]
        fig = go.Figure(go.Bar(
            x=importances[idx],
            y=[feature_names[i] if i < len(feature_names) else f'f{i}' for i in idx],
            orientation='h',
            marker_color='steelblue'
        ))
        fig.update_layout(title=f'Top {top_n} Feature Importances ({model_type.upper()})',
                          xaxis_title='Importance', height=400)
        return fig
    except Exception:
        return None

