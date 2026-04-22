"""
Feature Engineering Module
Creates technical indicators and signals for stock analysis
"""

import pandas as pd
import numpy as np


class FeatureEngineer:
    """Creates technical indicators as features for machine learning"""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize the feature engineer

        Args:
            data: Preprocessed stock data DataFrame
        """
        self.data = data.copy()

    def add_moving_averages(self, windows: list = [5, 10, 20, 50, 200]):
        """
        Add Simple Moving Average (SMA) features

        Args:
            windows: List of window sizes for moving averages
        """
        for window in windows:
            col_name = f'SMA_{window}'
            self.data[col_name] = self.data['Close'].rolling(window=window).mean()
            print(f"Added {col_name}")

    def add_exponential_moving_averages(self, windows: list = [12, 26, 50]):
        """
        Add Exponential Moving Average (EMA) features

        Args:
            windows: List of window sizes for EMAs
        """
        for window in windows:
            col_name = f'EMA_{window}'
            self.data[col_name] = self.data['Close'].ewm(span=window, adjust=False).mean()
            print(f"Added {col_name}")

    def add_rsi(self, period: int = 14):
        """
        Add Relative Strength Index (RSI)

        Args:
            period: RSI calculation period
        """
        # Calculate price changes
        delta = self.data['Close'].diff()

        # Separate gains and losses
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        # Calculate RS and RSI
        rs = gain / loss
        self.data['RSI'] = 100 - (100 / (1 + rs))

        print(f"Added RSI_{period}")

    def add_macd(self, fast: int = 12, slow: int = 26, signal: int = 9):
        """
        Add MACD (Moving Average Convergence Divergence)

        Args:
            fast: Fast EMA period
            slow: Slow EMA period
            signal: Signal line period
        """
        # Calculate MACD line
        ema_fast = self.data['Close'].ewm(span=fast, adjust=False).mean()
        ema_slow = self.data['Close'].ewm(span=slow, adjust=False).mean()
        self.data['MACD'] = ema_fast - ema_slow

        # Calculate signal line
        self.data['MACD_Signal'] = self.data['MACD'].ewm(span=signal, adjust=False).mean()

        # Calculate MACD histogram
        self.data['MACD_Hist'] = self.data['MACD'] - self.data['MACD_Signal']

        print(f"Added MACD, MACD_Signal, MACD_Hist")

    def add_bollinger_bands(self, period: int = 20, std_dev: int = 2):
        """
        Add Bollinger Bands

        Args:
            period: Moving average period
            std_dev: Number of standard deviations
        """
        # Calculate middle band (SMA)
        self.data['BB_Middle'] = self.data['Close'].rolling(window=period).mean()

        # Calculate standard deviation
        rolling_std = self.data['Close'].rolling(window=period).std()

        # Calculate upper and lower bands
        self.data['BB_Upper'] = self.data['BB_Middle'] + (rolling_std * std_dev)
        self.data['BB_Lower'] = self.data['BB_Middle'] - (rolling_std * std_dev)

        # Calculate bandwidth and %B
        self.data['BB_Width'] = self.data['BB_Upper'] - self.data['BB_Lower']
        self.data['BB_Percent'] = (
            (self.data['Close'] - self.data['BB_Lower']) / self.data['BB_Width']
        )

        print(f"Added BB_Middle, BB_Upper, BB_Lower, BB_Width, BB_Percent")

    def add_atr(self, period: int = 14):
        """
        Add Average True Range (ATR) for volatility

        Args:
            period: ATR period
        """
        # True Range should already exist from preprocessing
        if 'True_Range' in self.data.columns:
            self.data['ATR'] = self.data['True_Range'].rolling(window=period).mean()
        else:
            # Calculate True Range if not present
            high_low = self.data['High'] - self.data['Low']
            high_close = abs(self.data['High'] - self.data['Close'].shift())
            low_close = abs(self.data['Low'] - self.data['Close'].shift())
            true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
            self.data['ATR'] = true_range.rolling(window=period).mean()

        print(f"Added ATR_{period}")

    def add_stochastic_oscillator(self, period: int = 14):
        """
        Add Stochastic Oscillator

        Args:
            period: Lookback period
        """
        # Calculate lowest low and highest high
        low_min = self.data['Low'].rolling(window=period).min()
        high_max = self.data['High'].rolling(window=period).max()

        # Calculate %K
        self.data['Stoch_K'] = 100 * (
            (self.data['Close'] - low_min) / (high_max - low_min)
        )

        # Calculate %D (3-period SMA of %K)
        self.data['Stoch_D'] = self.data['Stoch_K'].rolling(window=3).mean()

        print(f"Added Stoch_K, Stoch_D")

    def add_volume_features(self):
        """Add volume-based features"""
        # On-Balance Volume (OBV)
        self.data['OBV'] = (np.sign(self.data['Close'].diff()) * self.data['Volume']).fillna(0).cumsum()

        # Volume Moving Average
        self.data['Volume_SMA_20'] = self.data['Volume'].rolling(window=20).mean()

        # Volume Rate of Change
        self.data['Volume_ROC'] = self.data['Volume'].pct_change(periods=5) * 100

        print("Added OBV, Volume_SMA_20, Volume_ROC")

    def add_momentum_features(self):
        """Add momentum-based features"""
        # Rate of Change (ROC)
        for period in [5, 10, 20]:
            self.data[f'ROC_{period}'] = self.data['Close'].pct_change(periods=period) * 100

        # Momentum
        self.data['Momentum_10'] = self.data['Close'] - self.data['Close'].shift(10)

        print("Added ROC_5, ROC_10, ROC_20, Momentum_10")

    def add_price_position_features(self):
        """Add features related to price position"""
        # Distance from moving averages
        if 'SMA_20' in self.data.columns:
            self.data['Price_to_SMA20'] = (
                (self.data['Close'] - self.data['SMA_20']) / self.data['SMA_20'] * 100
            )

        if 'SMA_50' in self.data.columns:
            self.data['Price_to_SMA50'] = (
                (self.data['Close'] - self.data['SMA_50']) / self.data['SMA_50'] * 100
            )

        # Price position in daily range
        self.data['Price_Position'] = (
            (self.data['Close'] - self.data['Low']) /
            (self.data['High'] - self.data['Low'])
        ) * 100

        print("Added price position features")

    def add_all_features(self):
        """Add all technical indicators at once"""
        print("\nAdding all technical indicators...")
        print("-" * 50)

        self.add_moving_averages()
        self.add_exponential_moving_averages()
        self.add_rsi()
        self.add_macd()
        self.add_bollinger_bands()
        self.add_atr()
        self.add_stochastic_oscillator()
        self.add_volume_features()
        self.add_momentum_features()
        self.add_price_position_features()

        print("-" * 50)
        print(f"Total features created: {len(self.data.columns)}")

    def remove_nan_rows(self):
        """Remove rows with NaN values created by rolling calculations"""
        initial_rows = len(self.data)
        self.data.dropna(inplace=True)
        removed_rows = initial_rows - len(self.data)
        print(f"\nRemoved {removed_rows} rows with NaN values")

    def get_feature_data(self) -> pd.DataFrame:
        """
        Get the data with engineered features

        Returns:
            DataFrame with all features
        """
        return self.data

    def get_feature_list(self, exclude_ohlcv: bool = True) -> list:
        """
        Get list of engineered features

        Args:
            exclude_ohlcv: If True, exclude original OHLCV columns

        Returns:
            List of feature column names
        """
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Target']

        if exclude_ohlcv:
            features = [col for col in self.data.columns if col not in exclude_cols]
        else:
            features = [col for col in self.data.columns if col != 'Target']

        return features


def main():
    """Example usage"""
    import os

    # Load preprocessed data
    if os.path.exists("preprocessed_data.csv"):
        data = pd.read_csv("preprocessed_data.csv", index_col=0, parse_dates=True)
    else:
        print("No preprocessed data found. Run data_preprocessing.py first.")
        return

    # Initialize feature engineer
    engineer = FeatureEngineer(data)

    # Add all features
    engineer.add_all_features()
    engineer.remove_nan_rows()

    # Get feature list
    features = engineer.get_feature_list()
    print(f"\nEngineered features ({len(features)}):")
    for i, feature in enumerate(features, 1):
        print(f"  {i}. {feature}")

    # Save feature data
    feature_data = engineer.get_feature_data()
    feature_data.to_csv("feature_data.csv")
    print(f"\nFeature data saved to feature_data.csv")
    print(f"Final dataset shape: {feature_data.shape}")


if __name__ == "__main__":
    main()
