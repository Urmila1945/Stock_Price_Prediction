import feedparser
import pandas as pd
from textblob import TextBlob
import numpy as np
from datetime import datetime, timedelta
import requests


def fetch_rss_sentiment(symbol, days=7):
    """
    Fetch news sentiment from RSS feeds (Yahoo Finance, BSE News).
    """
    sentiments = []
    sources = {
        'Yahoo Finance': f'https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}',
        'Economic Times': 'https://economictimes.indiatimes.com/markets/rssfeeds/'
    }
    
    for source_name, feed_url in sources.items():
        try:
            feed = feedparser.parse(feed_url)
            
            for entry in feed.entries[:10]:  # Get last 10 articles
                try:
                    title = entry.get('title', '')
                    summary = entry.get('summary', '')
                    
                    text = f"{title} {summary}"
                    blob = TextBlob(text)
                    polarity = blob.sentiment.polarity  # -1 to 1
                    subjectivity = blob.sentiment.subjectivity  # 0 to 1
                    
                    # Classify sentiment
                    if polarity > 0.1:
                        sentiment_class = 'Positive'
                    elif polarity < -0.1:
                        sentiment_class = 'Negative'
                    else:
                        sentiment_class = 'Neutral'
                    
                    sentiments.append({
                        'Source': source_name,
                        'Title': title[:60],
                        'Sentiment': sentiment_class,
                        'Polarity': polarity,
                        'Subjectivity': subjectivity,
                        'Date': entry.get('published', '')
                    })
                except:
                    continue
        except Exception as e:
            print(f"Could not fetch from {source_name}: {str(e)}")
    
    if sentiments:
        return pd.DataFrame(sentiments)
    else:
        return pd.DataFrame()


def calculate_sentiment_score(sentiment_df):
    """
    Calculate overall sentiment score (-1 to 1).
    """
    if sentiment_df.empty:
        return 0, {}
    
    avg_polarity = sentiment_df['Polarity'].mean()
    
    sentiment_counts = sentiment_df['Sentiment'].value_counts().to_dict()
    
    return avg_polarity, sentiment_counts


def get_technical_sentiment(data):
    """
    Get sentiment based on technical indicators.
    """
    data.columns = data.columns.str.lower()
    
    signals = []
    
    # RSI signal
    if 'rsi' in data.columns:
        rsi = data['rsi'].iloc[-1]
        if rsi > 70:
            signals.append(({'indicator': 'RSI', 'signal': 'Overbought', 'value': rsi}, -0.3))
        elif rsi < 30:
            signals.append(({'indicator': 'RSI', 'signal': 'Oversold', 'value': rsi}, 0.3))
        else:
            signals.append(({'indicator': 'RSI', 'signal': 'Neutral', 'value': rsi}, 0))
    
    # Moving Average signal
    if 'ma50' in data.columns and 'ma100' in data.columns:
        if data['close'].iloc[-1] > data['ma50'].iloc[-1] > data['ma100'].iloc[-1]:
            signals.append(({'indicator': 'MA', 'signal': 'Golden Cross', 'value': 1}, 0.3))
        elif data['close'].iloc[-1] < data['ma50'].iloc[-1] < data['ma100'].iloc[-1]:
            signals.append(({'indicator': 'MA', 'signal': 'Death Cross', 'value': 0}, -0.3))
        else:
            signals.append(({'indicator': 'MA', 'signal': 'Neutral', 'value': 0}, 0))
    
    # Volume signal
    if 'volume' in data.columns:
        avg_vol = data['volume'].tail(20).mean()
        current_vol = data['volume'].iloc[-1]
        if current_vol > avg_vol * 1.2:
            signals.append(({'indicator': 'Volume', 'signal': 'High', 'value': current_vol}, 0.2))
        else:
            signals.append(({'indicator': 'Volume', 'signal': 'Normal', 'value': current_vol}, 0))
    
    return signals


def combine_sentiments(sentiment_df, technical_signals):
    """
    Combine news sentiment and technical sentiment.
    """
    # News sentiment
    news_score, counts = calculate_sentiment_score(sentiment_df) if not sentiment_df.empty else (0, {})
    
    # Technical sentiment
    tech_scores = [sig[1] for sig in technical_signals]
    tech_score = np.mean(tech_scores) if tech_scores else 0
    
    # Combined score (weighted average)
    combined_score = (news_score * 0.4) + (tech_score * 0.6)
    
    # Recommendation
    if combined_score > 0.3:
        recommendation = "BUY 📈"
    elif combined_score < -0.3:
        recommendation = "SELL 📉"
    else:
        recommendation = "HOLD ⏸️"
    
    return {
        'news_sentiment': news_score,
        'technical_sentiment': tech_score,
        'combined_score': combined_score,
        'recommendation': recommendation,
        'sentiment_breakdown': counts
    }


def get_portfolio_metrics(symbols, weights, start_date, end_date):
    """
    Calculate portfolio-level metrics: returns, volatility, Sharpe, correlation.
    weights: list of floats summing to 1.0
    """
    import yfinance as yf
    prices = {}
    for sym in symbols:
        try:
            data = yf.download(sym, start=start_date, end=end_date, progress=False, auto_adjust=True)
            if not data.empty:
                close = data['Close']
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close.name = sym
                prices[sym] = close
        except Exception:
            pass

    if not prices:
        return None

    price_df = pd.DataFrame(prices).dropna()
    returns = price_df.pct_change().dropna()

    weights = np.array(weights[:len(returns.columns)])
    weights = weights / weights.sum()

    portfolio_returns = returns.dot(weights)
    annual_return = float(portfolio_returns.mean() * 252)
    annual_vol = float(portfolio_returns.std() * np.sqrt(252))
    sharpe = float((annual_return - 0.05) / annual_vol) if annual_vol > 0 else 0.0
    cumulative = (1 + portfolio_returns).cumprod()
    max_dd = float(((cumulative - cumulative.expanding().max()) / cumulative.expanding().max()).min())

    return {
        'annual_return': annual_return,
        'annual_volatility': annual_vol,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'cumulative_returns': cumulative,
        'correlation_matrix': returns.corr(),
        'individual_returns': returns
    }


def print_sentiment_analysis(combined_result):
    """
    Format sentiment analysis for display.
    """
    return f"""
    📰 News Sentiment: {combined_result['news_sentiment']:.2f}
    📊 Technical Sentiment: {combined_result['technical_sentiment']:.2f}
    🎯 Combined Score: {combined_result['combined_score']:.2f}
    💡 Recommendation: {combined_result['recommendation']}
    """
