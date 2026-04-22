"""
Data Preprocessing Module
Cleans and prepares stock data for analysis
"""

import pandas as pd
import numpy as np


class DataPreprocessor:
    """Handles data cleaning and preprocessing operations"""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize the preprocessor

        Args:
            data: Raw stock data DataFrame
        """
        self.data = data.copy()
        self.original_shape = data.shape

    def handle_missing_values(self, method: str = 'ffill'):
        """
        Handle missing values in the dataset

        Args:
            method: Method to handle missing values ('ffill', 'bfill', 'drop', 'interpolate')
        """
        print(f"Missing values before processing:\n{self.data.isnull().sum()}")

        if method == 'ffill':
            # Forward fill - use previous value
            self.data.fillna(method='ffill', inplace=True)
        elif method == 'bfill':
            # Backward fill - use next value
            self.data.fillna(method='bfill', inplace=True)
        elif method == 'drop':
            # Drop rows with missing values
            self.data.dropna(inplace=True)
        elif method == 'interpolate':
            # Linear interpolation
            self.data.interpolate(method='linear', inplace=True)

        print(f"Missing values after processing:\n{self.data.isnull().sum()}")

    def remove_outliers(self, columns: list = None, std_threshold: float = 3.0):
        """
        Remove outliers using standard deviation method

        Args:
            columns: List of columns to check for outliers (defaults to all numeric)
            std_threshold: Number of standard deviations to use as threshold
        """
        if columns is None:
            columns = ['Close', 'Volume']

        initial_rows = len(self.data)

        for col in columns:
            if col in self.data.columns:
                mean = self.data[col].mean()
                std = self.data[col].std()
                cutoff = std * std_threshold

                # Keep only rows within threshold
                self.data = self.data[
                    (self.data[col] >= mean - cutoff) &
                    (self.data[col] <= mean + cutoff)
                ]

        removed_rows = initial_rows - len(self.data)
        print(f"Removed {removed_rows} outlier rows")

    def add_price_change_columns(self):
        """Add columns for price changes and returns"""
        # Daily price change (absolute)
        self.data['Price_Change'] = self.data['Close'].diff()

        # Daily returns (percentage)
        self.data['Returns'] = self.data['Close'].pct_change() * 100

        # Intraday range (High - Low)
        self.data['Daily_Range'] = self.data['High'] - self.data['Low']

        # True Range (for volatility)
        prev_close = self.data['Close'].shift(1)
        self.data['True_Range'] = pd.DataFrame({
            'hl': self.data['High'] - self.data['Low'],
            'hc': abs(self.data['High'] - prev_close),
            'lc': abs(self.data['Low'] - prev_close)
        }).max(axis=1)

        print("Added price change columns: Price_Change, Returns, Daily_Range, True_Range")

    def normalize_volume(self):
        """Normalize volume to make it comparable across different periods"""
        # Calculate rolling 20-day average volume
        self.data['Avg_Volume_20'] = self.data['Volume'].rolling(window=20).mean()

        # Volume ratio (current volume / average volume)
        self.data['Volume_Ratio'] = self.data['Volume'] / self.data['Avg_Volume_20']

        print("Added normalized volume columns: Avg_Volume_20, Volume_Ratio")

    def create_target_variable(self, prediction_days: int = 1, classification: bool = True):
        """
        Create target variable for prediction

        Args:
            prediction_days: Number of days ahead to predict
            classification: If True, create binary target (up/down), else use actual price
        """
        if classification:
            # Binary classification: 1 if price goes up, 0 if down
            self.data['Target'] = (
                self.data['Close'].shift(-prediction_days) > self.data['Close']
            ).astype(int)
            print(f"Created classification target (predicting {prediction_days} day(s) ahead)")
            print(f"Target distribution:\n{self.data['Target'].value_counts()}")
        else:
            # Regression: predict actual future price
            self.data['Target'] = self.data['Close'].shift(-prediction_days)
            print(f"Created regression target (predicting {prediction_days} day(s) ahead)")

    def remove_incomplete_rows(self):
        """Remove rows with NaN values (typically at the beginning/end due to rolling calculations)"""
        initial_rows = len(self.data)
        self.data.dropna(inplace=True)
        removed_rows = initial_rows - len(self.data)
        print(f"Removed {removed_rows} incomplete rows")

    def get_processed_data(self) -> pd.DataFrame:
        """
        Get the processed data

        Returns:
            Cleaned and preprocessed DataFrame
        """
        return self.data

    def get_summary(self):
        """Print summary of preprocessing operations"""
        print("\n" + "="*50)
        print("PREPROCESSING SUMMARY")
        print("="*50)
        print(f"Original shape: {self.original_shape}")
        print(f"Processed shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        print(f"Date range: {self.data.index[0]} to {self.data.index[-1]}")
        print("="*50)


def main():
    """Example usage"""
    # Load sample data (assuming data_acquisition.py was run)
    import os
    if os.path.exists("AAPL_data.csv"):
        data = pd.read_csv("AAPL_data.csv", index_col=0, parse_dates=True)
    else:
        print("No data file found. Run data_acquisition.py first.")
        return

    # Initialize preprocessor
    preprocessor = DataPreprocessor(data)

    # Apply preprocessing steps
    preprocessor.handle_missing_values(method='ffill')
    preprocessor.add_price_change_columns()
    preprocessor.normalize_volume()
    preprocessor.create_target_variable(prediction_days=1, classification=True)
    preprocessor.remove_incomplete_rows()

    # Get summary
    preprocessor.get_summary()

    # Save processed data
    processed_data = preprocessor.get_processed_data()
    processed_data.to_csv("preprocessed_data.csv")
    print("\nProcessed data saved to preprocessed_data.csv")


if __name__ == "__main__":
    main()
