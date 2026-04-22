"""
Data Acquisition Module
Fetches historical stock data using yfinance API
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


class StockDataFetcher:
    """Handles downloading and initial validation of stock market data"""

    def __init__(self, ticker: str, period: str = "2y", interval: str = "1d"):
        """
        Initialize the data fetcher

        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            period: Time period to fetch (e.g., '1y', '2y', '5y', 'max')
            interval: Data interval (e.g., '1d', '1h', '1wk')
        """
        self.ticker = ticker.upper()
        self.period = period
        self.interval = interval
        self.data = None

    def fetch_data(self) -> pd.DataFrame:
        """
        Download stock data from Yahoo Finance

        Returns:
            DataFrame with OHLCV data (Open, High, Low, Close, Volume)
        """
        print(f"Fetching data for {self.ticker}...")
        stock = yf.Ticker(self.ticker)
        self.data = stock.history(period=self.period, interval=self.interval)

        if self.data.empty:
            raise ValueError(f"No data found for ticker {self.ticker}")

        print(f"Successfully fetched {len(self.data)} rows of data")
        print(f"Date range: {self.data.index[0]} to {self.data.index[-1]}")

        return self.data

    def get_data_info(self) -> dict:
        """
        Get basic information about the fetched data

        Returns:
            Dictionary with data statistics
        """
        if self.data is None:
            raise ValueError("No data available. Call fetch_data() first.")

        return {
            'ticker': self.ticker,
            'rows': len(self.data),
            'start_date': self.data.index[0],
            'end_date': self.data.index[-1],
            'columns': list(self.data.columns),
            'missing_values': self.data.isnull().sum().to_dict()
        }

    def save_to_csv(self, filename: str = None):
        """
        Save the data to a CSV file

        Args:
            filename: Output filename (defaults to ticker_data.csv)
        """
        if self.data is None:
            raise ValueError("No data available. Call fetch_data() first.")

        if filename is None:
            filename = f"{self.ticker}_data.csv"

        self.data.to_csv(filename)
        print(f"Data saved to {filename}")


def main():
    """Example usage"""
    # Fetch Apple stock data for the last 2 years
    fetcher = StockDataFetcher(ticker="AAPL", period="2y", interval="1d")
    data = fetcher.fetch_data()

    # Display basic info
    info = fetcher.get_data_info()
    print("\nData Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")

    # Save to CSV
    fetcher.save_to_csv()


if __name__ == "__main__":
    main()
