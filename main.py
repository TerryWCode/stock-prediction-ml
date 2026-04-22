"""
Main Pipeline Script
Orchestrates the entire stock prediction workflow
"""

import os
import pandas as pd
from data_acquisition import StockDataFetcher
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import StockPredictor
from visualization import StockVisualizer


def run_complete_pipeline(ticker: str = "AAPL",
                          period: str = "2y",
                          prediction_days: int = 1,
                          model_type: str = "random_forest",
                          test_size: float = 0.2):
    """
    Run the complete stock prediction pipeline

    Args:
        ticker: Stock ticker symbol
        period: Time period to fetch ('1y', '2y', '5y', 'max')
        prediction_days: Days ahead to predict
        model_type: Type of model ('random_forest' or 'linear')
        test_size: Proportion of data for testing

    Returns:
        Dictionary with results
    """
    print("="*70)
    print("STOCK PREDICTION PIPELINE")
    print("="*70)
    print(f"Ticker: {ticker}")
    print(f"Period: {period}")
    print(f"Prediction Days Ahead: {prediction_days}")
    print(f"Model Type: {model_type}")
    print("="*70)

    # ========== STEP 1: DATA ACQUISITION ==========
    print("\n[STEP 1/5] DATA ACQUISITION")
    print("-" * 70)

    fetcher = StockDataFetcher(ticker=ticker, period=period, interval="1d")
    raw_data = fetcher.fetch_data()
    info = fetcher.get_data_info()

    print(f"Downloaded {info['rows']} rows from {info['start_date']} to {info['end_date']}")

    # Save raw data
    fetcher.save_to_csv(f"{ticker}_raw_data.csv")

    # ========== STEP 2: DATA PREPROCESSING ==========
    print("\n[STEP 2/5] DATA PREPROCESSING")
    print("-" * 70)

    preprocessor = DataPreprocessor(raw_data)
    preprocessor.handle_missing_values(method='ffill')
    preprocessor.add_price_change_columns()
    preprocessor.normalize_volume()
    preprocessor.create_target_variable(prediction_days=prediction_days, classification=True)
    preprocessor.remove_incomplete_rows()

    preprocessed_data = preprocessor.get_processed_data()
    preprocessor.get_summary()

    # Save preprocessed data
    preprocessed_data.to_csv(f"{ticker}_preprocessed_data.csv")
    print(f"Preprocessed data saved to {ticker}_preprocessed_data.csv")

    # ========== STEP 3: FEATURE ENGINEERING ==========
    print("\n[STEP 3/5] FEATURE ENGINEERING")
    print("-" * 70)

    engineer = FeatureEngineer(preprocessed_data)
    engineer.add_all_features()
    engineer.remove_nan_rows()

    feature_data = engineer.get_feature_data()
    feature_list = engineer.get_feature_list(exclude_ohlcv=True)

    print(f"\nCreated {len(feature_list)} technical indicators")

    # Save feature data
    feature_data.to_csv(f"{ticker}_feature_data.csv")
    print(f"Feature data saved to {ticker}_feature_data.csv")

    # ========== STEP 4: MODEL TRAINING ==========
    print("\n[STEP 4/5] MODEL TRAINING")
    print("-" * 70)

    predictor = StockPredictor(feature_data, feature_list, target_column='Target')
    predictor.prepare_data(test_size=test_size, scale=True, shuffle=False)

    if model_type.lower() == "random_forest":
        predictor.train_random_forest(n_estimators=100, max_depth=10)
    elif model_type.lower() == "linear":
        predictor.train_linear_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Evaluate model
    predictor.evaluate_model()

    # Feature importance
    importance_df = predictor.get_feature_importance(top_n=15)

    # Save model
    model_filename = f"{ticker}_model.pkl"
    predictor.save_model(model_filename)

    # ========== STEP 5: VISUALIZATION ==========
    print("\n[STEP 5/5] VISUALIZATION")
    print("-" * 70)

    viz = StockVisualizer(feature_data)

    # Create output directory for plots
    output_dir = f"{ticker}_results"
    os.makedirs(output_dir, exist_ok=True)

    # Price history plot
    print("Creating price history plot...")
    viz.plot_price_history(save_path=f"{output_dir}/01_price_history.png")

    # Technical indicators plot
    print("Creating technical indicators plot...")
    viz.plot_technical_indicators(save_path=f"{output_dir}/02_technical_indicators.png")

    # Predictions plot (using test set)
    print("Creating predictions plot...")

    # Get test data indices
    test_start_idx = int(len(feature_data) * (1 - test_size))
    test_data = feature_data.iloc[test_start_idx:]

    actual_test = test_data['Target']
    predicted_test = predictor.test_predictions

    # For classification, create a simple comparison
    if predictor.is_classification:
        # Create confusion matrix
        viz.plot_confusion_matrix(predictor.y_test, predictor.test_predictions,
                                 save_path=f"{output_dir}/03_confusion_matrix.png")
    else:
        # For regression, plot actual vs predicted
        viz.plot_predictions(predictor.y_test, predictor.test_predictions,
                           title=f'{ticker} - Actual vs Predicted (Test Set)',
                           save_path=f"{output_dir}/03_predictions.png")

        # Error analysis
        viz.plot_prediction_errors(predictor.y_test.values, predictor.test_predictions,
                                  save_path=f"{output_dir}/04_error_analysis.png")

    # Feature importance plot
    if importance_df is not None:
        print("Creating feature importance plot...")
        viz.plot_feature_importance(importance_df, top_n=15,
                                   save_path=f"{output_dir}/05_feature_importance.png")

    # ========== PIPELINE COMPLETE ==========
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print(f"\nResults saved to:")
    print(f"  - Raw data: {ticker}_raw_data.csv")
    print(f"  - Preprocessed data: {ticker}_preprocessed_data.csv")
    print(f"  - Feature data: {ticker}_feature_data.csv")
    print(f"  - Trained model: {model_filename}")
    print(f"  - Visualizations: {output_dir}/")
    print("\n" + "="*70)

    # Return results summary
    results = {
        'ticker': ticker,
        'total_samples': len(feature_data),
        'training_samples': len(predictor.X_train),
        'test_samples': len(predictor.X_test),
        'num_features': len(feature_list),
        'model_type': model_type,
        'output_directory': output_dir
    }

    return results


def predict_future(ticker: str, model_path: str):
    """
    Use a trained model to make predictions on new data

    Args:
        ticker: Stock ticker symbol
        model_path: Path to saved model file
    """
    print(f"\nMaking predictions for {ticker} using model: {model_path}")

    # Fetch recent data
    fetcher = StockDataFetcher(ticker=ticker, period="1mo", interval="1d")
    new_data = fetcher.fetch_data()

    # Preprocess
    preprocessor = DataPreprocessor(new_data)
    preprocessor.handle_missing_values(method='ffill')
    preprocessor.add_price_change_columns()
    preprocessor.normalize_volume()
    preprocessor.remove_incomplete_rows()

    # Engineer features
    engineer = FeatureEngineer(preprocessor.get_processed_data())
    engineer.add_all_features()
    engineer.remove_nan_rows()

    feature_data = engineer.get_feature_data()

    # Load model and predict
    predictor = StockPredictor(feature_data, [], target_column='Target')
    predictor.load_model(model_path)

    predictions = predictor.predict_new_data(feature_data)

    print(f"\nPredictions for last 5 days:")
    print("-" * 50)
    for i in range(max(0, len(predictions) - 5), len(predictions)):
        date = feature_data.index[i]
        pred = predictions[i]
        actual_close = feature_data['Close'].iloc[i]

        if predictor.is_classification:
            direction = "UP" if pred == 1 else "DOWN"
            print(f"{date.date()}: {direction} (Close: ${actual_close:.2f})")
        else:
            print(f"{date.date()}: ${pred:.2f} (Actual: ${actual_close:.2f})")


def main():
    """Main execution"""
    # Example 1: Run complete pipeline for Apple stock
    results = run_complete_pipeline(
        ticker="AAPL",
        period="2y",
        prediction_days=1,
        model_type="random_forest",
        test_size=0.2
    )

    # Example 2: Make predictions with trained model (uncomment to use)
    # predict_future(ticker="AAPL", model_path="AAPL_model.pkl")


if __name__ == "__main__":
    main()
