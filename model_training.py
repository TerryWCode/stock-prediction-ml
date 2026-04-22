"""
Model Training Module
Trains and evaluates machine learning models for stock prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
import joblib
from datetime import datetime


class StockPredictor:
    """Handles model training and prediction for stock data"""

    def __init__(self, data: pd.DataFrame, feature_columns: list, target_column: str = 'Target'):
        """
        Initialize the predictor

        Args:
            data: DataFrame with features and target
            feature_columns: List of feature column names
            target_column: Name of target column
        """
        self.data = data.copy()
        self.feature_columns = feature_columns
        self.target_column = target_column

        # Prepare features and target
        self.X = self.data[feature_columns]
        self.y = self.data[target_column]

        # Determine if classification or regression
        self.is_classification = self.y.dtype in ['int64', 'int32', 'bool'] or len(self.y.unique()) <= 10

        # Initialize scaler and models
        self.scaler = StandardScaler()
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def prepare_data(self, test_size: float = 0.2, scale: bool = True, shuffle: bool = False):
        """
        Split data into train and test sets

        Args:
            test_size: Proportion of data for testing
            scale: Whether to scale features
            shuffle: Whether to shuffle data (set False for time series)
        """
        # Split data (for time series, don't shuffle)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, shuffle=shuffle, random_state=42
        )

        # Scale features if requested
        if scale:
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)

        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")

        if self.is_classification:
            print(f"Training set target distribution:\n{pd.Series(self.y_train).value_counts()}")

    def train_random_forest(self, n_estimators: int = 100, max_depth: int = None, **kwargs):
        """
        Train Random Forest model

        Args:
            n_estimators: Number of trees
            max_depth: Maximum depth of trees
            **kwargs: Additional parameters for RandomForest
        """
        print(f"\nTraining Random Forest {'Classifier' if self.is_classification else 'Regressor'}...")

        if self.is_classification:
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1,
                **kwargs
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1,
                **kwargs
            )

        self.model.fit(self.X_train, self.y_train)
        print("Random Forest training completed!")

    def train_linear_model(self):
        """Train Linear/Logistic Regression model"""
        print(f"\nTraining {'Logistic' if self.is_classification else 'Linear'} Regression...")

        if self.is_classification:
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        else:
            self.model = LinearRegression()

        self.model.fit(self.X_train, self.y_train)
        print("Linear model training completed!")

    def evaluate_model(self):
        """Evaluate the trained model"""
        if self.model is None:
            raise ValueError("No model trained. Call train_random_forest() or train_linear_model() first.")

        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)

        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)

        if self.is_classification:
            # Classification metrics
            print("\nTRAINING SET METRICS:")
            print(f"Accuracy:  {accuracy_score(self.y_train, y_train_pred):.4f}")
            print(f"Precision: {precision_score(self.y_train, y_train_pred, average='weighted', zero_division=0):.4f}")
            print(f"Recall:    {recall_score(self.y_train, y_train_pred, average='weighted', zero_division=0):.4f}")
            print(f"F1 Score:  {f1_score(self.y_train, y_train_pred, average='weighted', zero_division=0):.4f}")

            print("\nTEST SET METRICS:")
            print(f"Accuracy:  {accuracy_score(self.y_test, y_test_pred):.4f}")
            print(f"Precision: {precision_score(self.y_test, y_test_pred, average='weighted', zero_division=0):.4f}")
            print(f"Recall:    {recall_score(self.y_test, y_test_pred, average='weighted', zero_division=0):.4f}")
            print(f"F1 Score:  {f1_score(self.y_test, y_test_pred, average='weighted', zero_division=0):.4f}")

            print("\nCONFUSION MATRIX (Test Set):")
            print(confusion_matrix(self.y_test, y_test_pred))

            print("\nCLASSIFICATION REPORT (Test Set):")
            print(classification_report(self.y_test, y_test_pred))

        else:
            # Regression metrics
            print("\nTRAINING SET METRICS:")
            print(f"MAE:  {mean_absolute_error(self.y_train, y_train_pred):.4f}")
            print(f"MSE:  {mean_squared_error(self.y_train, y_train_pred):.4f}")
            print(f"RMSE: {np.sqrt(mean_squared_error(self.y_train, y_train_pred)):.4f}")
            print(f"R²:   {r2_score(self.y_train, y_train_pred):.4f}")

            print("\nTEST SET METRICS:")
            print(f"MAE:  {mean_absolute_error(self.y_test, y_test_pred):.4f}")
            print(f"MSE:  {mean_squared_error(self.y_test, y_test_pred):.4f}")
            print(f"RMSE: {np.sqrt(mean_squared_error(self.y_test, y_test_pred)):.4f}")
            print(f"R²:   {r2_score(self.y_test, y_test_pred):.4f}")

        print("="*60)

        # Store predictions for visualization
        self.train_predictions = y_train_pred
        self.test_predictions = y_test_pred

    def get_feature_importance(self, top_n: int = 15):
        """
        Get feature importance (only for tree-based models)

        Args:
            top_n: Number of top features to display
        """
        if hasattr(self.model, 'feature_importances_'):
            # Create DataFrame of feature importances
            importance_df = pd.DataFrame({
                'Feature': self.feature_columns,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False)

            print(f"\nTop {top_n} Most Important Features:")
            print("-" * 50)
            for idx, row in importance_df.head(top_n).iterrows():
                print(f"{row['Feature']:30s}: {row['Importance']:.4f}")

            return importance_df
        else:
            print("Feature importance not available for this model type.")
            return None

    def cross_validate(self, cv: int = 5):
        """
        Perform time-series cross-validation

        Args:
            cv: Number of splits
        """
        print(f"\nPerforming {cv}-fold time-series cross-validation...")

        tscv = TimeSeriesSplit(n_splits=cv)

        if self.is_classification:
            scores = cross_val_score(self.model, self.X, self.y, cv=tscv, scoring='accuracy')
            metric = 'Accuracy'
        else:
            scores = cross_val_score(self.model, self.X, self.y, cv=tscv, scoring='r2')
            metric = 'R²'

        print(f"\n{metric} scores for each fold:")
        for i, score in enumerate(scores, 1):
            print(f"  Fold {i}: {score:.4f}")

        print(f"\nMean {metric}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

    def save_model(self, filename: str = None):
        """
        Save the trained model and scaler

        Args:
            filename: Output filename (defaults to model_TIMESTAMP.pkl)
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"model_{timestamp}.pkl"

        # Save model and scaler
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'is_classification': self.is_classification
        }, filename)

        print(f"\nModel saved to {filename}")

    def load_model(self, filename: str):
        """
        Load a saved model

        Args:
            filename: Model file to load
        """
        saved_data = joblib.load(filename)
        self.model = saved_data['model']
        self.scaler = saved_data['scaler']
        self.feature_columns = saved_data['feature_columns']
        self.is_classification = saved_data['is_classification']

        print(f"Model loaded from {filename}")

    def predict_new_data(self, new_data: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data

        Args:
            new_data: DataFrame with same features as training data

        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("No model available. Train or load a model first.")

        # Ensure features are in correct order
        X_new = new_data[self.feature_columns]

        # Scale if scaler was fitted
        if hasattr(self.scaler, 'mean_'):
            X_new = self.scaler.transform(X_new)

        # Make predictions
        predictions = self.model.predict(X_new)

        return predictions


def main():
    """Example usage"""
    import os

    # Load feature data
    if os.path.exists("feature_data.csv"):
        data = pd.read_csv("feature_data.csv", index_col=0, parse_dates=True)
    else:
        print("No feature data found. Run feature_engineering.py first.")
        return

    # Get feature columns (exclude target and OHLCV)
    exclude_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'Target', 'Dividends', 'Stock Splits']
    feature_cols = [col for col in data.columns if col not in exclude_cols]

    print(f"Using {len(feature_cols)} features for training")

    # Initialize predictor
    predictor = StockPredictor(data, feature_cols, target_column='Target')

    # Prepare data
    predictor.prepare_data(test_size=0.2, scale=True, shuffle=False)

    # Train Random Forest
    predictor.train_random_forest(n_estimators=100, max_depth=10)

    # Evaluate
    predictor.evaluate_model()

    # Feature importance
    predictor.get_feature_importance(top_n=15)

    # Save model
    predictor.save_model()

    print("\nModel training complete!")


if __name__ == "__main__":
    main()
