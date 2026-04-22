"""
Visualization Module
Creates charts and plots for stock analysis and model results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class StockVisualizer:
    """Handles all visualization for stock analysis and predictions"""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize the visualizer

        Args:
            data: Stock data with features and predictions
        """
        self.data = data.copy()

        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")

    def plot_price_history(self, figsize: tuple = (14, 6), save_path: str = None):
        """
        Plot stock price history with volume

        Args:
            figsize: Figure size
            save_path: Path to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [3, 1]})

        # Price plot
        ax1.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2)
        ax1.set_title('Stock Price History', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Volume plot
        colors = ['red' if self.data['Close'].iloc[i] < self.data['Close'].iloc[i-1]
                  else 'green' for i in range(1, len(self.data))]
        colors.insert(0, 'green')

        ax2.bar(self.data.index, self.data['Volume'], color=colors, alpha=0.5)
        ax2.set_title('Trading Volume', fontsize=14)
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Price history plot saved to {save_path}")

        plt.show()

    def plot_technical_indicators(self, figsize: tuple = (14, 10), save_path: str = None):
        """
        Plot price with technical indicators

        Args:
            figsize: Figure size
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(4, 1, figsize=figsize)

        # Price with Moving Averages
        axes[0].plot(self.data.index, self.data['Close'], label='Close', linewidth=2)
        if 'SMA_20' in self.data.columns:
            axes[0].plot(self.data.index, self.data['SMA_20'], label='SMA 20', alpha=0.7)
        if 'SMA_50' in self.data.columns:
            axes[0].plot(self.data.index, self.data['SMA_50'], label='SMA 50', alpha=0.7)
        if 'EMA_12' in self.data.columns:
            axes[0].plot(self.data.index, self.data['EMA_12'], label='EMA 12', alpha=0.7)
        axes[0].set_title('Price with Moving Averages', fontweight='bold')
        axes[0].set_ylabel('Price ($)')
        axes[0].legend(loc='upper left')
        axes[0].grid(True, alpha=0.3)

        # RSI
        if 'RSI' in self.data.columns:
            axes[1].plot(self.data.index, self.data['RSI'], label='RSI', color='purple', linewidth=2)
            axes[1].axhline(y=70, color='r', linestyle='--', alpha=0.5, label='Overbought (70)')
            axes[1].axhline(y=30, color='g', linestyle='--', alpha=0.5, label='Oversold (30)')
            axes[1].set_title('Relative Strength Index (RSI)', fontweight='bold')
            axes[1].set_ylabel('RSI')
            axes[1].legend(loc='upper left')
            axes[1].grid(True, alpha=0.3)

        # MACD
        if 'MACD' in self.data.columns:
            axes[2].plot(self.data.index, self.data['MACD'], label='MACD', linewidth=2)
            axes[2].plot(self.data.index, self.data['MACD_Signal'], label='Signal', linewidth=2)
            axes[2].bar(self.data.index, self.data['MACD_Hist'], label='Histogram', alpha=0.3)
            axes[2].set_title('MACD', fontweight='bold')
            axes[2].set_ylabel('MACD')
            axes[2].legend(loc='upper left')
            axes[2].grid(True, alpha=0.3)

        # Bollinger Bands
        if 'BB_Upper' in self.data.columns:
            axes[3].plot(self.data.index, self.data['Close'], label='Close', linewidth=2)
            axes[3].plot(self.data.index, self.data['BB_Upper'], label='Upper Band', linestyle='--', alpha=0.7)
            axes[3].plot(self.data.index, self.data['BB_Middle'], label='Middle Band', linestyle='--', alpha=0.7)
            axes[3].plot(self.data.index, self.data['BB_Lower'], label='Lower Band', linestyle='--', alpha=0.7)
            axes[3].fill_between(self.data.index, self.data['BB_Lower'], self.data['BB_Upper'], alpha=0.1)
            axes[3].set_title('Bollinger Bands', fontweight='bold')
            axes[3].set_ylabel('Price ($)')
            axes[3].set_xlabel('Date')
            axes[3].legend(loc='upper left')
            axes[3].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Technical indicators plot saved to {save_path}")

        plt.show()

    def plot_predictions(self, actual: pd.Series, predicted: pd.Series,
                        title: str = 'Actual vs Predicted',
                        figsize: tuple = (14, 6), save_path: str = None):
        """
        Plot actual vs predicted values

        Args:
            actual: Actual values
            predicted: Predicted values
            title: Plot title
            figsize: Figure size
            save_path: Path to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Time series comparison
        if isinstance(actual.index, pd.DatetimeIndex):
            ax1.plot(actual.index, actual.values, label='Actual', linewidth=2, alpha=0.7)
            ax1.plot(actual.index, predicted, label='Predicted', linewidth=2, alpha=0.7)
        else:
            ax1.plot(actual.values, label='Actual', linewidth=2, alpha=0.7)
            ax1.plot(predicted, label='Predicted', linewidth=2, alpha=0.7)

        ax1.set_title(title, fontweight='bold')
        ax1.set_xlabel('Date' if isinstance(actual.index, pd.DatetimeIndex) else 'Sample')
        ax1.set_ylabel('Value')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Scatter plot
        ax2.scatter(actual.values, predicted, alpha=0.5)

        # Perfect prediction line
        min_val = min(actual.min(), predicted.min())
        max_val = max(actual.max(), predicted.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

        ax2.set_title('Prediction Scatter Plot', fontweight='bold')
        ax2.set_xlabel('Actual Values')
        ax2.set_ylabel('Predicted Values')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Predictions plot saved to {save_path}")

        plt.show()

    def plot_feature_importance(self, importance_df: pd.DataFrame,
                               top_n: int = 15, figsize: tuple = (10, 8),
                               save_path: str = None):
        """
        Plot feature importance

        Args:
            importance_df: DataFrame with features and importance scores
            top_n: Number of top features to display
            figsize: Figure size
            save_path: Path to save the figure
        """
        plt.figure(figsize=figsize)

        top_features = importance_df.head(top_n)

        plt.barh(range(len(top_features)), top_features['Importance'])
        plt.yticks(range(len(top_features)), top_features['Feature'])
        plt.xlabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")

        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred,
                             figsize: tuple = (8, 6), save_path: str = None):
        """
        Plot confusion matrix for classification results

        Args:
            y_true: True labels
            y_pred: Predicted labels
            figsize: Figure size
            save_path: Path to save the figure
        """
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'])
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix plot saved to {save_path}")

        plt.show()

    def plot_prediction_errors(self, y_true, y_pred,
                              figsize: tuple = (14, 5), save_path: str = None):
        """
        Plot prediction error analysis for regression

        Args:
            y_true: True values
            y_pred: Predicted values
            figsize: Figure size
            save_path: Path to save the figure
        """
        errors = y_true - y_pred

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        # Error distribution
        ax1.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        ax1.axvline(x=0, color='r', linestyle='--', linewidth=2)
        ax1.set_title('Prediction Error Distribution', fontweight='bold')
        ax1.set_xlabel('Error (Actual - Predicted)')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)

        # Residual plot
        ax2.scatter(y_pred, errors, alpha=0.5)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_title('Residual Plot', fontweight='bold')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Error analysis plot saved to {save_path}")

        plt.show()

    def create_performance_dashboard(self, metrics: dict,
                                    figsize: tuple = (12, 8), save_path: str = None):
        """
        Create a comprehensive performance dashboard

        Args:
            metrics: Dictionary of performance metrics
            figsize: Figure size
            save_path: Path to save the figure
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # Title
        fig.suptitle('Model Performance Dashboard', fontsize=18, fontweight='bold')

        # Metrics text
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('off')

        metrics_text = '\n'.join([f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}'
                                 for k, v in metrics.items()])
        ax1.text(0.5, 0.5, metrics_text, ha='center', va='center',
                fontsize=14, family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance dashboard saved to {save_path}")

        plt.show()


def main():
    """Example usage"""
    import os

    # Load data
    if os.path.exists("feature_data.csv"):
        data = pd.read_csv("feature_data.csv", index_col=0, parse_dates=True)
    else:
        print("No data found. Run the pipeline first.")
        return

    # Initialize visualizer
    viz = StockVisualizer(data)

    # Create visualizations
    print("Creating price history plot...")
    viz.plot_price_history(save_path="price_history.png")

    print("\nCreating technical indicators plot...")
    viz.plot_technical_indicators(save_path="technical_indicators.png")

    print("\nVisualization complete!")


if __name__ == "__main__":
    main()
