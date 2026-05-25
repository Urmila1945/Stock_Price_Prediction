import yfinance as yf
import pandas as pd
import os

def fetch_stock_data(symbol, start_date, end_date, save_path="data/stock_data.csv"):
    """
    Fetch historical stock data from Yahoo Finance.
    Args:
        symbol (str): Stock symbol e.g. 'RELIANCE.NS'
        start_date (str): Start 'YYYY-MM-DD'
        end_date (str): End 'YYYY-MM-DD'
        save_path (str): CSV save path
    Returns:
        pd.DataFrame: Stock data
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    stock = yf.Ticker(symbol)
    data = stock.history(start=start_date, end=end_date)
    
    if data.empty:
        raise ValueError(f"No data found for {symbol}")
    
    data.to_csv(save_path)
    print(f"Data saved to {save_path}")
    return data


if __name__ == "__main__":
    data = fetch_stock_data("RELIANCE.NS", "2020-01-01", "2024-01-01")
    print(data.head())

