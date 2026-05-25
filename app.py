
import streamlit as st

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import date, timedelta
import os
import joblib
import tempfile
from io import BytesIO

# Import modules with error handling
try:
    from src.data_collection import fetch_stock_data
    from src.preprocessing import load_and_clean_data, add_advanced_indicators, prepare_multivariate_lstm as prepare_lstm_data, prepare_ts_ml_data as prepare_ml_data
    from src.model import train_linear_model, train_rf_model, train_lstm_model, train_xgboost_model, train_prophet_model, evaluate_model
    from src.prediction import predict_next_days
    from src.visualization import plot_historical_data, plot_predictions, plotly_candlestick, get_support_resistance, heikin_ashi, plot_feature_importance
    from src.evaluation import comprehensive_evaluation, compare_models
    from src.sentiment_analysis import fetch_rss_sentiment, get_technical_sentiment, combine_sentiments, get_portfolio_metrics
    IMPORTS_SUCCESSFUL = True
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.error("Please install required packages: pip install -r requirements.txt")
    IMPORTS_SUCCESSFUL = False
    st.stop()

# Page configuration
st.set_page_config(page_title="Stock Price Predictor", layout="wide", initial_sidebar_state="expanded")

# Custom styling with dark mode support
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Base styles */
    * { font-family: 'Inter', sans-serif; }
    
    /* Light mode */
    .light-mode {
        --bg-primary: #ffffff;
        --bg-secondary: #f8f9fa;
        --text-primary: #212529;
        --text-secondary: #6c757d;
        --accent: #667eea;
        --accent-hover: #5a67d8;
        --card-bg: rgba(255,255,255,0.95);
        --border: rgba(0,0,0,0.1);
    }
    
    /* Dark mode */
    .dark-mode {
        --bg-primary: #1a202c;
        --bg-secondary: #2d3748;
        --text-primary: #f7fafc;
        --text-secondary: #a0aec0;
        --accent: #63b3ed;
        --accent-hover: #4299e1;
        --card-bg: rgba(45,55,72,0.95);
        --border: rgba(255,255,255,0.1);
    }
    
    /* Apply theme */
    .stApp {
        background: var(--bg-primary);
        color: var(--text-primary);
        transition: all 0.3s ease;
    }
    
    /* Glass card effect */
    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        border: 1px solid var(--border);
        padding: 2rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 30px 60px rgba(0,0,0,0.15);
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(45deg, var(--accent), var(--accent-hover));
        padding: 1.5rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        transform: scale(1.05);
    }
    
    /* Buttons */
    .btn-primary {
        background: linear-gradient(45deg, var(--accent), var(--accent-hover));
        color: white;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        border: none;
        font-weight: 500;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .btn-primary:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(102,126,234,0.4);
    }
    
    /* Sidebar */
    .sidebar {
        background: var(--card-bg);
        backdrop-filter: blur(20px);
        border-radius: 16px;
        padding: 1rem;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: var(--text-primary);
        font-weight: 600;
    }
    
    h1 {
        font-size: 2.5rem;
        background: linear-gradient(45deg, var(--accent), var(--accent-hover));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Form elements */
    .stSelectbox > div > div > div,
    .stTextInput > div > div > input,
    .stDateInput > div > div > input {
        border-radius: 12px;
        border: 2px solid var(--border);
        background: var(--card-bg);
        color: var(--text-primary);
        transition: all 0.3s ease;
    }
    
    .stSelectbox > div > div > div:hover,
    .stTextInput > div > div > input:hover,
    .stDateInput > div > div > input:hover {
        border-color: var(--accent);
    }
    
    .stSlider > div > div > div {
        border-radius: 12px;
    }
    
    /* Dataframe styling */
    .dataframe {
        background: var(--card-bg);
        border-radius: 12px;
        border: 1px solid var(--border);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: var(--text-secondary);
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: var(--accent);
        color: white;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: var(--accent);
        color: white;
    }
    
    /* Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .fade-in {
        animation: fadeIn 0.5s ease-out;
    }
    
    /* Responsive design */
    @media (max-width: 768px) {
        .glass-card {
            padding: 1rem;
            margin: 0.5rem 0;
        }
        
        h1 {
            font-size: 2rem;
        }
        
        .metric-card {
            padding: 1rem;
        }
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--bg-secondary);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--accent);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--accent-hover);
    }
    </style>
""", unsafe_allow_html=True)



st.title("🚀 Advanced Stock Price Prediction System")
st.markdown("**AI-Powered Time Series Forecasting with Risk Analysis & Sentiment Insights**")
st.markdown("---")

# Dark mode toggle
col1, col2 = st.columns([4, 1])
with col2:
    if 'dark_mode' not in st.session_state:
        st.session_state.dark_mode = False
    if st.button("🌙" if not st.session_state.dark_mode else "☀️", key="theme_toggle"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

# Apply theme
theme_class = "dark-mode" if st.session_state.dark_mode else "light-mode"
st.markdown(f'<div class="{theme_class}">', unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'future_pred' not in st.session_state:
    st.session_state.future_pred = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None
if 'model_name' not in st.session_state:
    st.session_state.model_name = None
if 'dark_mode' not in st.session_state:
    st.session_state.dark_mode = False
if 'real_time_data' not in st.session_state:
    st.session_state.real_time_data = None
if 'sentiment_data' not in st.session_state:
    st.session_state.sentiment_data = None
if 'risk_metrics' not in st.session_state:
    st.session_state.risk_metrics = None
if 'price_alerts' not in st.session_state:
    st.session_state.price_alerts = []

# ============= SIDEBAR =============
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Stock selection
    st.subheader("📊 Stock Selection")
    symbol = st.text_input("Stock Symbol", value="RELIANCE.NS", help="e.g., RELIANCE.NS, INFY.NS, TCS.NS, AAPL, TSLA")
    
    # Date range
    st.subheader("📅 Date Range")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", value=date(2022, 1, 1))
    with col2:
        end_date = st.date_input("End Date", value=date.today())
    
    # Model selection
    st.subheader("🤖 Model Selection")
    model_choice = st.selectbox("Choose Model", ["linear", "rf", "lstm", "xgboost", "prophet"], 
                                format_func=lambda x: {"linear": "Linear Regression (Enhanced)", "rf": "Random Forest", "lstm": "LSTM (Multivariate)", "xgboost": "XGBoost (Advanced)", "prophet": "Prophet (Facebook)"}[x])

    
    # Forecast settings
    st.subheader("🔮 Forecast Settings")
    forecast_days = st.slider("Days to Forecast", 1, 30, 7)
    
    # Advanced features
    st.subheader("🚀 Advanced Features")
    enable_sentiment = st.checkbox("Enable News Sentiment Analysis")
    enable_risk_analysis = st.checkbox("Enable Risk Analysis")
    enable_backtesting = st.checkbox("Enable Backtesting")
    enable_monte_carlo = st.checkbox("Enable Monte Carlo Simulation")
    enable_ai_signal = st.checkbox("Enable AI Buy/Sell Signal")
    enable_portfolio = st.checkbox("Enable Portfolio Tracker")
    enable_alerts = st.checkbox("Enable Price Alerts")
    enable_heikin = st.checkbox("Enable Heikin-Ashi Chart")
    enable_feature_imp = st.checkbox("Enable Feature Importance")
    
    # Stock comparison option
    st.subheader("📈 Multiple Stock Comparison")
    enable_comparison = st.checkbox("Compare Multiple Stocks?")
    
    if enable_comparison:
        comparison_symbols = st.text_area("Stock Symbols (comma-separated)", 
                                        value="RELIANCE.NS,INFY.NS,TCS.NS",
                                        help="One symbol per line")
    
    # Real-time updates
    st.subheader("🔄 Real-time Updates")
    enable_realtime = st.checkbox("Enable Real-time Price Updates")
    if enable_realtime:
        update_interval = st.slider("Update Interval (minutes)", 1, 60, 5)
    
    st.markdown("---")
    
    # Main action button
    fetch_button = st.button("🔄 Fetch & Train Model", use_container_width=True, type="primary")
    
    # Additional buttons
    if st.session_state.data is not None:
        if st.button("📊 Update Real-time Data", use_container_width=True):
            # Real-time update logic will be added
            pass
        
        if st.button("📰 Analyze Sentiment", use_container_width=True):
            # Sentiment analysis logic will be added
            pass

# ============= MAIN CONTENT =============

if fetch_button:
    with st.spinner("🔄 Fetching data and training model..."):
        try:
            # Create data directory
            os.makedirs("data", exist_ok=True)
            os.makedirs("models", exist_ok=True)
            
            # 1. Fetch data
            st.info(f"Fetching data for {symbol}...")
            data = fetch_stock_data(symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
            
            if data.empty:
                st.error(f"❌ No data found for {symbol}. Please check the symbol.")
                st.stop()
            
            data = data.reset_index().rename(columns={'Date': 'date'})
            data = data.rename(columns={col: col.lower() for col in data.columns})
            
            # Fix column names
            if 'date' in data.columns:
                data.set_index('date', inplace=True)
            
            st.success(f"✅ Downloaded {len(data)} days of data")
            
            # 2. Preprocess
            st.info("Preprocessing data...")
            data = add_advanced_indicators(data)

            
            # 3. Train model
            st.info(f"Training {model_choice.upper()} model...")
            
            if model_choice == 'linear':
                model, data_tuple = train_linear_model(data)
            elif model_choice == 'rf':
                model, data_tuple = train_rf_model(data)
            elif model_choice == 'xgboost':
                model, data_tuple = train_xgboost_model(data)
            elif model_choice == 'prophet':
                model, data_tuple = train_prophet_model(data)
            else:  # lstm
                model, data_tuple = train_lstm_model(data)
            
            st.success(f"✅ {model_choice.upper()} model trained successfully!")
            
            # 4. Evaluate
            st.info("Evaluating model...")
            X_test, y_test = data_tuple[0], data_tuple[1]
            
            try:
                if model_choice == 'lstm':
                    y_test_pred = model.predict(X_test, verbose=0)
                else:
                    y_test_pred = model.predict(X_test)
                
                metrics = comprehensive_evaluation(y_test, y_test_pred)
            except Exception as e:
                st.warning(f"⚠️ Could not generate detailed metrics: {str(e)}")
                metrics = pd.DataFrame({'MAE': [0], 'RMSE': [0], 'R2': [0]})
            
            # 5. Predict future
            st.info(f"Predicting next {forecast_days} days...")
            future_pred = predict_next_days(model_choice, data, forecast_days)
            
            # Store in session
            st.session_state.data = data
            st.session_state.future_pred = future_pred
            st.session_state.metrics = metrics
            st.session_state.model_name = model_choice
            st.session_state.model = model
            st.session_state.symbol = symbol
            
            st.success("✅ Analysis complete!")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

# ============= DASHBOARD DISPLAY =============

if st.session_state.data is not None:
    data = st.session_state.data
    symbol = st.session_state.symbol
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["📊 Overview", "🔮 Predictions", "📈 Analysis", "📰 Sentiment", "⚠️ Risk Analysis", "💼 Portfolio", "🔧 Tools"])
    
    with tab1:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader(f"📊 Analysis Results for {symbol}")
        
        # Metrics section
        col1, col2, col3, col4 = st.columns(4)
        
        metrics = st.session_state.metrics
        try:
            mae = metrics['MAE'].values[0]
            rmse = metrics['RMSE'].values[0]
            r2 = metrics['R2'].values[0]
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("MAE", f"₹{mae:.2f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("RMSE", f"₹{rmse:.2f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("R² Score", f"{r2:.4f}")
                st.markdown('</div>', unsafe_allow_html=True)
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Latest Price", f"₹{data['close'].iloc[-1]:.2f}")
                st.markdown('</div>', unsafe_allow_html=True)
        except:
            st.info("Metrics will be displayed after model training")
        st.markdown('</div>', unsafe_allow_html=True)

        # Earnings & Stock Info
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📅 Stock Info & Earnings")
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            info = ticker.info
            ecol1, ecol2, ecol3, ecol4 = st.columns(4)
            with ecol1:
                st.metric("Sector", info.get('sector', 'N/A'))
            with ecol2:
                mktcap = info.get('marketCap', 0)
                st.metric("Market Cap", f"{mktcap/1e9:.1f}B" if mktcap else 'N/A')
            with ecol3:
                st.metric("P/E Ratio", f"{info.get('trailingPE', 'N/A')}")
            with ecol4:
                st.metric("52W High", f"{info.get('fiftyTwoWeekHigh', 'N/A')}")
            cal = ticker.calendar
            if cal is not None and not (isinstance(cal, dict) and len(cal) == 0):
                st.info(f"📅 Next Earnings: {cal}")
        except Exception:
            pass
        st.markdown('</div>', unsafe_allow_html=True)

        # AI Buy/Sell Signal
        if enable_ai_signal:
            st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
            st.subheader("🤖 AI Buy/Sell Signal")
            try:
                tech_signals = get_technical_sentiment(data)
                combined = combine_sentiments(pd.DataFrame(), tech_signals)
                score = combined['combined_score']
                rec = combined['recommendation']

                gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': f"Signal: {rec}"},
                    delta={'reference': 0},
                    gauge={
                        'axis': {'range': [-1, 1]},
                        'bar': {'color': 'darkblue'},
                        'steps': [
                            {'range': [-1, -0.3], 'color': 'red'},
                            {'range': [-0.3, 0.3], 'color': 'yellow'},
                            {'range': [0.3, 1], 'color': 'green'}
                        ],
                        'threshold': {'line': {'color': 'black', 'width': 4}, 'thickness': 0.75, 'value': score}
                    }
                ))
                gauge.update_layout(height=300, template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(gauge, use_container_width=True)

                for sig_info, _ in tech_signals:
                    color = "🟢" if 'Bull' in sig_info['signal'] or 'Golden' in sig_info['signal'] or 'Oversold' in sig_info['signal'] else "🔴" if 'Bear' in sig_info['signal'] or 'Death' in sig_info['signal'] or 'Overbought' in sig_info['signal'] else "🟡"
                    st.markdown(f"{color} **{sig_info['indicator']}**: {sig_info['signal']}")
            except Exception as e:
                st.warning(f"Could not compute AI signal: {e}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Historical data chart
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📈 Historical Stock Data")
        try:
            if enable_heikin:
                ha = heikin_ashi(data[-90:])
                fig_ha = go.Figure(go.Candlestick(
                    x=ha.index, open=ha['open'], high=ha['high'],
                    low=ha['low'], close=ha['close'], name='Heikin-Ashi'
                ))
                fig_ha.update_layout(title='Heikin-Ashi Candlestick (90 days)', height=400,
                                     xaxis_rangeslider_visible=False,
                                     template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_ha, use_container_width=True)
            else:
                fig_historical = plotly_candlestick(data[-60:])
                st.plotly_chart(fig_historical, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not plot historical data: {str(e)}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Support & Resistance
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🧱 Support & Resistance Levels")
        try:
            resistance_levels, support_levels = get_support_resistance(data)
            fig_sr = go.Figure()
            fig_sr.add_trace(go.Scatter(x=data.index[-90:], y=data['close'].tail(90),
                                        name='Close', line=dict(color='blue', width=2)))
            for r in resistance_levels:
                fig_sr.add_hline(y=r, line_dash='dash', line_color='red',
                                 annotation_text=f'R: {r:.2f}', annotation_position='right')
            for s in support_levels:
                fig_sr.add_hline(y=s, line_dash='dash', line_color='green',
                                 annotation_text=f'S: {s:.2f}', annotation_position='right')
            fig_sr.update_layout(title='Support & Resistance (Last 90 days)', height=400,
                                 template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
            st.plotly_chart(fig_sr, use_container_width=True)
            src1, src2 = st.columns(2)
            with src1:
                st.markdown("**🔴 Resistance:** " + ", ".join([f"{r:.2f}" for r in resistance_levels]))
            with src2:
                st.markdown("**🟢 Support:** " + ", ".join([f"{s:.2f}" for s in support_levels]))
        except Exception as e:
            st.warning(f"Could not compute S/R levels: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Anomaly Detection
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🚨 Anomaly Detection")
        try:
            if 'anomaly_score' in data.columns:
                threshold = 2.5
                anomalies = data[data['anomaly_score'].abs() > threshold]
                fig_anom = go.Figure()
                fig_anom.add_trace(go.Scatter(x=data.index, y=data['close'],
                                              name='Close', line=dict(color='blue', width=1)))
                fig_anom.add_trace(go.Scatter(x=anomalies.index, y=anomalies['close'],
                                              mode='markers', name='Anomaly',
                                              marker=dict(color='red', size=10, symbol='x')))
                fig_anom.update_layout(title=f'Price Anomalies (|z-score| > {threshold})', height=350,
                                       template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_anom, use_container_width=True)
                st.info(f"🚨 {len(anomalies)} anomalous price movements detected")
        except Exception as e:
            st.warning(f"Could not run anomaly detection: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Price Alerts
        if enable_alerts:
            st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
            st.subheader("🔔 Price Alert System")
            current_price = data['close'].iloc[-1]
            st.info(f"Current Price: ₹{current_price:.2f}")
            acol1, acol2, acol3 = st.columns(3)
            with acol1:
                alert_price = st.number_input("Alert Price (₹)", value=float(round(current_price * 1.05, 2)))
            with acol2:
                alert_type = st.selectbox("Alert Type", ["Above", "Below"])
            with acol3:
                if st.button("➕ Add Alert", key="add_alert"):
                    st.session_state.price_alerts.append({'price': alert_price, 'type': alert_type, 'symbol': symbol})
                    st.success(f"Alert set: {alert_type} ₹{alert_price:.2f}")
            if st.session_state.price_alerts:
                st.subheader("Active Alerts")
                for i, alert in enumerate(st.session_state.price_alerts):
                    triggered = (alert['type'] == 'Above' and current_price >= alert['price']) or \
                                (alert['type'] == 'Below' and current_price <= alert['price'])
                    status = "🔴 TRIGGERED" if triggered else "🟡 Pending"
                    col_a, col_b = st.columns([4, 1])
                    with col_a:
                        st.markdown(f"{status} — {alert['symbol']} {alert['type']} ₹{alert['price']:.2f}")
                    with col_b:
                        if st.button("❌", key=f"del_alert_{i}"):
                            st.session_state.price_alerts.pop(i)
                            st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Feature Importance
        if enable_feature_imp and st.session_state.model is not None:
            st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
            st.subheader("📊 Feature Importance")
            try:
                feat_names = ["open", "high", "low", "volume", "ma50", "ma100", "rsi", "macd",
                              "macd_signal", "bb_upper", "bb_lower", "volatility", "obv", "atr",
                              "return_lag1", "return_lag5", "vwap", "stoch_k", "ema12", "ema26",
                              "roc", "williams_r", "cci", "momentum", "adx"]
                fig_fi = plot_feature_importance(st.session_state.model, feat_names, st.session_state.model_name)
                if fig_fi:
                    fig_fi.update_layout(template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                    st.plotly_chart(fig_fi, use_container_width=True)
                else:
                    st.info("Feature importance not available for this model type")
            except Exception as e:
                st.warning(f"Could not plot feature importance: {e}")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🔮 Future Predictions")
        
        if st.session_state.future_pred is not None:
            pred_df = st.session_state.future_pred.copy()
            st.dataframe(pred_df, use_container_width=True)
            
            # Prediction confidence intervals
            if enable_monte_carlo:
                st.subheader("🎲 Monte Carlo Simulation Results")
                # Add Monte Carlo simulation logic here
                st.info("Monte Carlo simulation feature coming soon!")
        else:
            st.info("Run model training to see predictions")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Combined prediction chart
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📊 Actual vs Predicted Prices")
        try:
            future_pred = st.session_state.future_pred
            
            fig_combined = go.Figure()
            
            # Recent actual prices
            fig_combined.add_trace(go.Scatter(
                x=data.index[-30:], 
                y=data['close'].tail(30),
                mode='lines', 
                name='Recent Actual Price',
                line=dict(color='blue', width=2)
            ))
            
            # Future predictions
            fig_combined.add_trace(go.Scatter(
                x=future_pred['Date'], 
                y=future_pred['Predicted_Price'],
                mode='lines+markers', 
                name=f'Predicted Price ({st.session_state.model_name.upper()})',
                line=dict(color='red', width=2, dash='dash')
            ))
            
            # Confidence bands
            if 'Upper_Band' in future_pred.columns and 'Lower_Band' in future_pred.columns:
                fig_combined.add_trace(go.Scatter(
                    x=pd.concat([future_pred['Date'], future_pred['Date'][::-1]]),
                    y=pd.concat([future_pred['Upper_Band'], future_pred['Lower_Band'][::-1]]),
                    fill='toself', fillcolor='rgba(255,0,0,0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='Confidence Band'
                ))
            
            fig_combined.update_layout(
                title=f'{symbol} - Price Prediction ({st.session_state.model_name.upper()})',
                xaxis_title='Date',
                yaxis_title='Price (₹)',
                hovermode='x unified',
                height=500,
                template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark'
            )
            
            st.plotly_chart(fig_combined, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not plot predictions: {str(e)}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📊 Technical Indicators")
        indicator_cols = st.columns(6)
        indicators = [
            ("RSI (14)", lambda: f"{data['rsi'].iloc[-1]:.2f}" if 'rsi' in data.columns else "N/A"),
            ("MA50", lambda: f"₹{data['ma50'].iloc[-1]:.2f}" if 'ma50' in data.columns else "N/A"),
            ("MA100", lambda: f"₹{data['ma100'].iloc[-1]:.2f}" if 'ma100' in data.columns else "N/A"),
            ("Volatility", lambda: f"{data['close'].pct_change().std()*np.sqrt(252)*100:.2f}%"),
            ("Stoch %K", lambda: f"{data['stoch_k'].iloc[-1]:.2f}" if 'stoch_k' in data.columns else "N/A"),
            ("ATR", lambda: f"{data['atr'].iloc[-1]:.2f}" if 'atr' in data.columns else "N/A"),
        ]
        for col, (label, fn) in zip(indicator_cols, indicators):
            with col:
                try:
                    st.metric(label, fn())
                except:
                    st.metric(label, "N/A")
        st.markdown('</div>', unsafe_allow_html=True)

        # Price & MA + RSI chart
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📈 Price, Moving Averages & RSI")
        try:
            fig_technical = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                          subplot_titles=('Price & Moving Averages', 'RSI'),
                                          row_heights=[0.7, 0.3])
            fig_technical.add_trace(go.Scatter(x=data.index[-90:], y=data['close'].tail(90),
                                               name='Close', line=dict(color='blue')), row=1, col=1)
            if 'ma50' in data.columns:
                fig_technical.add_trace(go.Scatter(x=data.index[-90:], y=data['ma50'].tail(90),
                                                   name='MA50', line=dict(color='orange')), row=1, col=1)
            if 'ma100' in data.columns:
                fig_technical.add_trace(go.Scatter(x=data.index[-90:], y=data['ma100'].tail(90),
                                                   name='MA100', line=dict(color='red')), row=1, col=1)
            if 'rsi' in data.columns:
                fig_technical.add_trace(go.Scatter(x=data.index[-90:], y=data['rsi'].tail(90),
                                                   name='RSI', line=dict(color='green')), row=2, col=1)
                fig_technical.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
                fig_technical.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
            fig_technical.update_layout(height=600,
                                        template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
            st.plotly_chart(fig_technical, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not create technical chart: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # MACD Chart
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📉 MACD")
        try:
            if 'macd' in data.columns and 'macd_signal' in data.columns:
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(x=data.index[-90:], y=data['macd'].tail(90), name='MACD', line=dict(color='blue')))
                fig_macd.add_trace(go.Scatter(x=data.index[-90:], y=data['macd_signal'].tail(90), name='Signal', line=dict(color='red')))
                fig_macd.add_trace(go.Bar(x=data.index[-90:], y=(data['macd'] - data['macd_signal']).tail(90), name='Histogram', marker_color='gray'))
                fig_macd.update_layout(title='MACD', height=300,
                                       template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_macd, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not plot MACD: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Bollinger Bands Chart
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🎯 Bollinger Bands")
        try:
            if 'bb_upper' in data.columns and 'bb_lower' in data.columns:
                fig_bb = go.Figure()
                fig_bb.add_trace(go.Scatter(x=data.index[-90:], y=data['bb_upper'].tail(90), name='Upper Band', line=dict(color='red', dash='dash')))
                fig_bb.add_trace(go.Scatter(x=data.index[-90:], y=data['close'].tail(90), name='Close', line=dict(color='blue'),
                                            fill='tonexty', fillcolor='rgba(0,100,255,0.05)'))
                fig_bb.add_trace(go.Scatter(x=data.index[-90:], y=data['bb_lower'].tail(90), name='Lower Band', line=dict(color='green', dash='dash'),
                                            fill='tonexty', fillcolor='rgba(0,100,255,0.05)'))
                fig_bb.update_layout(title='Bollinger Bands', height=300,
                                     template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_bb, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not plot Bollinger Bands: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Sector Heatmap
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🌏 Sector Performance Heatmap")
        try:
            import yfinance as yf
            sector_etfs = {
                'IT': 'INFY.NS', 'Banking': 'HDFCBANK.NS', 'Energy': 'RELIANCE.NS',
                'Auto': 'MARUTI.NS', 'Pharma': 'SUNPHARMA.NS', 'FMCG': 'HINDUNILVR.NS',
                'Metal': 'TATASTEEL.NS', 'Infra': 'LT.NS'
            }
            sector_returns = {}
            for sector, ticker_sym in sector_etfs.items():
                try:
                    d = yf.download(ticker_sym, period='1mo', progress=False)
                    if not d.empty:
                        ret_1w = d['Close'].pct_change(5).iloc[-1] * 100
                        ret_1m = (d['Close'].iloc[-1] / d['Close'].iloc[0] - 1) * 100
                        sector_returns[sector] = {'1W %': round(ret_1w, 2), '1M %': round(ret_1m, 2)}
                except Exception:
                    pass
            if sector_returns:
                sector_df = pd.DataFrame(sector_returns).T
                fig_heat = go.Figure(data=go.Heatmap(
                    z=sector_df.values,
                    x=sector_df.columns,
                    y=sector_df.index,
                    colorscale='RdYlGn', zmid=0,
                    text=sector_df.values.round(2),
                    texttemplate='%{text}%'
                ))
                fig_heat.update_layout(title='Indian Sector Performance', height=350,
                                       template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_heat, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not load sector heatmap: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

        # Correlation analysis
        if enable_comparison and 'comparison_symbols' in locals():
            st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
            st.subheader("🔗 Stock Correlation Analysis")
            comparison_symbols_list = [s.strip() for s in comparison_symbols.split(',') if s.strip()]
            try:
                correlation_data = {}
                for comp_symbol in comparison_symbols_list[:5]:
                    comp_data = fetch_stock_data(comp_symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                    if not comp_data.empty:
                        correlation_data[comp_symbol] = comp_data['Close'].pct_change()
                if correlation_data:
                    corr_matrix = pd.DataFrame(correlation_data).corr()
                    fig_corr = go.Figure(data=go.Heatmap(z=corr_matrix.values, x=corr_matrix.columns,
                                                         y=corr_matrix.columns, colorscale='RdBu', zmid=0))
                    fig_corr.update_layout(title="Correlation Matrix", height=400,
                                           template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                    st.plotly_chart(fig_corr, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not create correlation analysis: {e}")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with tab4:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("📰 News Sentiment Analysis")
        
        if enable_sentiment:
            if st.button("🔍 Analyze News Sentiment", key="sentiment_btn"):
                with st.spinner("Fetching and analyzing news..."):
                    try:
                        sentiment_df = fetch_rss_sentiment(symbol.replace('.NS', ''))
                        st.session_state.sentiment_data = sentiment_df
                        
                        if not sentiment_df.empty:
                            st.success(f"✅ Analyzed {len(sentiment_df)} news articles")
                        else:
                            st.warning("No news data found")
                    except Exception as e:
                        st.error(f"Error analyzing sentiment: {str(e)}")
            
            if st.session_state.sentiment_data is not None and not st.session_state.sentiment_data.empty:
                sentiment_df = st.session_state.sentiment_data
                
                # Sentiment summary
                col1, col2, col3, col4 = st.columns(4)
                positive = len(sentiment_df[sentiment_df['Sentiment'] == 'Positive'])
                negative = len(sentiment_df[sentiment_df['Sentiment'] == 'Negative'])
                neutral = len(sentiment_df[sentiment_df['Sentiment'] == 'Neutral'])
                
                with col1:
                    st.metric("Positive", positive)
                with col2:
                    st.metric("Negative", negative)
                with col3:
                    st.metric("Neutral", neutral)
                with col4:
                    avg_polarity = sentiment_df['Polarity'].mean()
                    st.metric("Avg Sentiment", f"{avg_polarity:.2f}")
                
                # Sentiment chart
                fig_sentiment = go.Figure()
                sentiment_counts = sentiment_df['Sentiment'].value_counts()
                colors = {'Positive': 'green', 'Negative': 'red', 'Neutral': 'gray'}
                
                fig_sentiment.add_trace(go.Bar(
                    x=sentiment_counts.index,
                    y=sentiment_counts.values,
                    marker_color=[colors[s] for s in sentiment_counts.index]
                ))
                
                fig_sentiment.update_layout(
                    title="News Sentiment Distribution",
                    xaxis_title="Sentiment",
                    yaxis_title="Number of Articles",
                    height=300,
                    template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark'
                )
                
                st.plotly_chart(fig_sentiment, use_container_width=True)
                
                # Recent news
                st.subheader("🗞️ Recent News")
                for _, row in sentiment_df.head(10).iterrows():
                    sentiment_color = {'Positive': '🟢', 'Negative': '🔴', 'Neutral': '🟡'}[row['Sentiment']]
                    st.markdown(f"{sentiment_color} **{row['Title']}** - {row['Source']} ({row['Date']})")
            else:
                st.info("Click 'Analyze News Sentiment' to fetch and analyze recent news articles")
        else:
            st.info("Enable sentiment analysis in the sidebar to use this feature")
        st.markdown('</div>', unsafe_allow_html=True)
    with tab5:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("⚠️ Risk Analysis & Metrics")
        
        if enable_risk_analysis:
            try:
                returns = data['close'].pct_change().dropna()
                
                # Risk metrics
                col1, col2, col3, col4 = st.columns(4)
                
                # Volatility
                daily_volatility = returns.std()
                annual_volatility = daily_volatility * np.sqrt(252)
                
                # Sharpe ratio (assuming 5% risk-free rate)
                risk_free_rate = 0.05
                excess_returns = returns - risk_free_rate/252
                sharpe_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
                
                # Maximum drawdown
                cumulative = (1 + returns).cumprod()
                running_max = cumulative.expanding().max()
                drawdown = (cumulative - running_max) / running_max
                max_drawdown = drawdown.min()
                
                # Value at Risk (95%)
                var_95 = np.percentile(returns, 5)
                
                with col1:
                    st.metric("Annual Volatility", f"{annual_volatility*100:.2f}%")
                with col2:
                    st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")
                with col3:
                    st.metric("Max Drawdown", f"{max_drawdown*100:.2f}%")
                with col4:
                    st.metric("VaR (95%)", f"{var_95*100:.2f}%")
                
                # Risk visualization
                st.subheader("📊 Risk Visualization")
                
                fig_risk = make_subplots(rows=2, cols=2, 
                                       subplot_titles=('Returns Distribution', 'Drawdown', 'Rolling Volatility', 'Cumulative Returns'),
                                       specs=[[{"secondary_y": False}, {"secondary_y": False}],
                                             [{"secondary_y": False}, {"secondary_y": False}]])
                
                # Returns distribution
                fig_risk.add_trace(go.Histogram(x=returns, nbinsx=50, name='Returns'), row=1, col=1)
                
                # Drawdown
                fig_risk.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, 
                                            name='Drawdown', line=dict(color='red')), row=1, col=2)
                
                # Rolling volatility
                rolling_vol = returns.rolling(window=30).std() * np.sqrt(252)
                fig_risk.add_trace(go.Scatter(x=rolling_vol.index, y=rolling_vol.values, 
                                            name='30-day Volatility', line=dict(color='orange')), row=2, col=1)
                
                # Cumulative returns
                fig_risk.add_trace(go.Scatter(x=cumulative.index, y=cumulative.values, 
                                            name='Cumulative Returns', line=dict(color='green')), row=2, col=2)
                
                fig_risk.update_layout(height=600, showlegend=False,
                                      template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                st.plotly_chart(fig_risk, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error calculating risk metrics: {str(e)}")
        else:
            st.info("Enable risk analysis in the sidebar to use this feature")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab6:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("💼 Portfolio Tracker")
        if enable_portfolio:
            port_symbols = st.text_input("Portfolio Symbols (comma-separated)", value="RELIANCE.NS,INFY.NS,TCS.NS")
            port_list = [s.strip() for s in port_symbols.split(',') if s.strip()]
            weights_input = st.text_input("Weights (comma-separated, must sum to 1)", value=",".join([f"{1/len(port_list):.2f}"]*len(port_list)))
            if st.button("Analyze Portfolio", key="portfolio_btn"):
                try:
                    weights = [float(w) for w in weights_input.split(',')]
                    result = get_portfolio_metrics(port_list, weights, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                    if result:
                        pc1, pc2, pc3, pc4 = st.columns(4)
                        with pc1:
                            st.metric("Annual Return", f"{result['annual_return']*100:.2f}%")
                        with pc2:
                            st.metric("Annual Volatility", f"{result['annual_volatility']*100:.2f}%")
                        with pc3:
                            st.metric("Sharpe Ratio", f"{result['sharpe_ratio']:.2f}")
                        with pc4:
                            st.metric("Max Drawdown", f"{result['max_drawdown']*100:.2f}%")

                        # Cumulative returns chart
                        fig_port = go.Figure()
                        fig_port.add_trace(go.Scatter(x=result['cumulative_returns'].index,
                                                      y=result['cumulative_returns'].values,
                                                      name='Portfolio', line=dict(color='blue', width=2)))
                        fig_port.update_layout(title='Portfolio Cumulative Returns', height=350,
                                               template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                        st.plotly_chart(fig_port, use_container_width=True)

                        # Correlation heatmap
                        corr = result['correlation_matrix']
                        fig_pcorr = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns,
                                                               colorscale='RdBu', zmid=0))
                        fig_pcorr.update_layout(title='Portfolio Correlation', height=350,
                                                template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                        st.plotly_chart(fig_pcorr, use_container_width=True)
                    else:
                        st.warning("Could not fetch portfolio data")
                except Exception as e:
                    st.error(f"Portfolio analysis failed: {e}")
        else:
            st.info("Enable Portfolio Tracker in the sidebar to use this feature")
        st.markdown('</div>', unsafe_allow_html=True)

    with tab7:
        st.markdown('<div class="glass-card fade-in">', unsafe_allow_html=True)
        st.subheader("🔧 Advanced Tools")
        
        # Backtesting
        if enable_backtesting:
            st.subheader("📈 Backtesting")
            backtest_period = st.slider("Backtest Period (days)", 30, 365, 90)
            
            if st.button("Run Backtest", key="backtest_btn"):
                try:
                    # Simple backtesting logic
                    test_data = data.tail(backtest_period)
                    predictions = predict_next_days(st.session_state.model_name, test_data, len(test_data))
                    
                    # Calculate backtest metrics
                    actual_returns = test_data['close'].pct_change().dropna()
                    pred_returns = pd.Series(predictions['Predicted_Price'].values).pct_change().dropna()
                    
                    if len(actual_returns) > 0 and len(pred_returns) > 0:
                        backtest_corr = actual_returns.corr(pred_returns[:len(actual_returns)])
                        st.metric("Prediction Accuracy (Correlation)", f"{backtest_corr:.4f}")
                        
                        # Backtest visualization
                        fig_backtest = go.Figure()
                        fig_backtest.add_trace(go.Scatter(x=test_data.index, y=test_data['close'], 
                                                        name='Actual', mode='lines'))
                        fig_backtest.add_trace(go.Scatter(x=predictions['Date'][:len(test_data)], 
                                                        y=predictions['Predicted_Price'][:len(test_data)], 
                                                        name='Predicted', mode='lines', line=dict(dash='dash')))
                        fig_backtest.update_layout(title="Backtesting Results", height=400,
                                                 template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                        st.plotly_chart(fig_backtest, use_container_width=True)
                    else:
                        st.warning("Insufficient data for backtesting")
                except Exception as e:
                    st.error(f"Backtesting failed: {str(e)}")
        
        # Export options
        st.subheader("📤 Export Options")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.session_state.future_pred is not None:
                csv = st.session_state.future_pred.to_csv(index=False)
                st.download_button("📥 Download Predictions CSV", csv, 
                                 f"{symbol}_predictions.csv", mime="text/csv")
        
        with col2:
            if st.session_state.data is not None:
                json_data = st.session_state.data.tail(100).to_json(orient='records')
                st.download_button("📥 Download Data JSON", json_data, 
                                 f"{symbol}_data.json", mime="application/json")
        
        with col3:
            if st.session_state.metrics is not None:
                metrics_csv = st.session_state.metrics.to_csv()
                st.download_button("📥 Download Metrics CSV", metrics_csv, 
                                 f"{symbol}_metrics.csv", mime="text/csv")
        
        # Monte Carlo Simulation
        if enable_monte_carlo:
            st.subheader("🎲 Monte Carlo Simulation")
            num_simulations = st.slider("Number of Simulations", 100, 1000, 500)
            simulation_days = st.slider("Simulation Days", 30, 180, 90)
            
            if st.button("Run Monte Carlo", key="monte_carlo_btn"):
                try:
                    # Simple Monte Carlo simulation
                    last_price = data['close'].iloc[-1]
                    daily_returns = data['close'].pct_change().dropna()
                    mean_return = daily_returns.mean()
                    std_return = daily_returns.std()
                    
                    simulations = []
                    for _ in range(num_simulations):
                        prices = [last_price]
                        for _ in range(simulation_days):
                            price = prices[-1] * (1 + np.random.normal(mean_return, std_return))
                            prices.append(price)
                        simulations.append(prices)
                    
                    # Plot simulations
                    fig_mc = go.Figure()
                    for sim in simulations[:50]:  # Plot first 50 simulations
                        fig_mc.add_trace(go.Scatter(y=sim, mode='lines', 
                                                  line=dict(width=1, color='rgba(0,100,255,0.1)'),
                                                  showlegend=False))
                    
                    # Add mean line
                    mean_prices = np.mean(simulations, axis=0)
                    fig_mc.add_trace(go.Scatter(y=mean_prices, mode='lines', 
                                              line=dict(color='red', width=3), name='Mean'))
                    
                    fig_mc.update_layout(title=f"Monte Carlo Simulation ({num_simulations} runs)", 
                                       xaxis_title="Days", yaxis_title="Price", height=400,
                                       template='plotly_white' if not st.session_state.dark_mode else 'plotly_dark')
                    st.plotly_chart(fig_mc, use_container_width=True)
                    
                    # Statistics
                    final_prices = [sim[-1] for sim in simulations]
                    st.metric("Expected Price", f"₹{np.mean(final_prices):.2f}")
                    st.metric("95% Confidence Interval", 
                            f"₹{np.percentile(final_prices, 2.5):.2f} - ₹{np.percentile(final_prices, 97.5):.2f}")
                    
                except Exception as e:
                    st.error(f"Monte Carlo simulation failed: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)

# Instructions
with st.expander("ℹ️ How to use"):
    st.markdown("""
    ## 🚀 Advanced Stock Price Prediction System
    
    ### Features:
    - **Multi-Model Support**: Linear Regression, Random Forest, LSTM, XGBoost
    - **Advanced Analytics**: Technical indicators, risk analysis, sentiment analysis
    - **Real-time Updates**: Live price monitoring
    - **Portfolio Tools**: Correlation analysis, Monte Carlo simulation
    - **Export Options**: CSV, JSON data export
    - **Dark Mode**: Modern UI with theme switching
    
    ### Quick Start:
    1. Enter stock symbol (e.g., RELIANCE.NS, AAPL)
    2. Select date range and model
    3. Enable advanced features as needed
    4. Click "Fetch & Train Model"
    5. Explore different tabs for comprehensive analysis
    
    ### Pro Tips:
    - Use LSTM for complex patterns
    - Enable sentiment analysis for news-driven stocks
    - Run Monte Carlo for risk assessment
    - Compare multiple stocks for diversification
    """)

st.markdown('</div>', unsafe_allow_html=True)  # Close theme div

