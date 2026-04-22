"""
Flask API Backend
Serves stock data and predictions to the React frontend
"""

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import os
from data_acquisition import StockDataFetcher
from data_preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import StockPredictor
import traceback

app = Flask(__name__, static_folder='static')
CORS(app)  # Enable CORS


@app.route('/')
def index():
    """Serve the frontend"""
    return send_from_directory('static', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """Serve static files"""
    return send_from_directory('static', path)


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'message': 'API is running'})


@app.route('/api/stock/<ticker>', methods=['GET'])
def get_stock_data(ticker):
    """
    Get stock data for a given ticker

    Query params:
        period: Time period (1y, 2y, 5y, max) - default: 2y
    """
    try:
        period = request.args.get('period', '2y')

        # Fetch data
        fetcher = StockDataFetcher(ticker=ticker, period=period)
        data = fetcher.fetch_data()

        # Convert to JSON format
        data_json = data.reset_index().to_dict('records')

        # Convert datetime objects to strings
        for record in data_json:
            if 'Date' in record:
                record['Date'] = record['Date'].isoformat()

        return jsonify({
            'ticker': ticker,
            'period': period,
            'data': data_json,
            'info': fetcher.get_data_info()
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400


@app.route('/api/analyze/<ticker>', methods=['POST'])
def analyze_stock(ticker):
    """
    Run complete analysis on a stock

    Request body (JSON):
        {
            "period": "2y",
            "prediction_days": 1,
            "model_type": "random_forest",
            "test_size": 0.2
        }
    """
    try:
        params = request.get_json() or {}
        period = params.get('period', '2y')
        prediction_days = params.get('prediction_days', 1)
        model_type = params.get('model_type', 'random_forest')
        test_size = params.get('test_size', 0.2)

        # Step 1: Fetch data
        fetcher = StockDataFetcher(ticker=ticker, period=period)
        raw_data = fetcher.fetch_data()

        # Step 2: Preprocess
        preprocessor = DataPreprocessor(raw_data)
        preprocessor.handle_missing_values(method='ffill')
        preprocessor.add_price_change_columns()
        preprocessor.normalize_volume()
        preprocessor.create_target_variable(prediction_days=prediction_days, classification=True)
        preprocessor.remove_incomplete_rows()
        preprocessed_data = preprocessor.get_processed_data()

        # Step 3: Feature engineering
        engineer = FeatureEngineer(preprocessed_data)
        engineer.add_all_features()
        engineer.remove_nan_rows()
        feature_data = engineer.get_feature_data()
        feature_list = engineer.get_feature_list(exclude_ohlcv=True)

        # Step 4: Train model
        predictor = StockPredictor(feature_data, feature_list, target_column='Target')
        predictor.prepare_data(test_size=test_size, scale=True, shuffle=False)

        if model_type.lower() == "random_forest":
            predictor.train_random_forest(n_estimators=100, max_depth=10)
        else:
            predictor.train_linear_model()

        predictor.evaluate_model()

        # Get feature importance
        importance_df = predictor.get_feature_importance(top_n=15)

        # Prepare response
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        metrics = {
            'accuracy': float(accuracy_score(predictor.y_test, predictor.test_predictions)),
            'precision': float(precision_score(predictor.y_test, predictor.test_predictions, average='weighted', zero_division=0)),
            'recall': float(recall_score(predictor.y_test, predictor.test_predictions, average='weighted', zero_division=0)),
            'f1_score': float(f1_score(predictor.y_test, predictor.test_predictions, average='weighted', zero_division=0)),
            'train_samples': len(predictor.X_train),
            'test_samples': len(predictor.X_test),
            'num_features': len(feature_list)
        }

        # Get recent predictions
        test_start_idx = int(len(feature_data) * (1 - test_size))
        recent_data = feature_data.iloc[test_start_idx:].tail(30)
        recent_predictions = predictor.test_predictions[-30:]

        predictions_list = []
        for i, (idx, row) in enumerate(recent_data.iterrows()):
            predictions_list.append({
                'date': idx.isoformat(),
                'actual_price': float(row['Close']),
                'actual_direction': int(row['Target']),
                'predicted_direction': int(recent_predictions[i]),
                'correct': int(row['Target']) == int(recent_predictions[i])
            })

        # Feature importance
        feature_importance = []
        if importance_df is not None:
            feature_importance = importance_df.head(15).to_dict('records')

        # Stock data with indicators for charting
        chart_data = feature_data.tail(100).reset_index().to_dict('records')
        for record in chart_data:
            if 'Date' in record:
                record['Date'] = record['Date'].isoformat()

        return jsonify({
            'ticker': ticker,
            'period': period,
            'model_type': model_type,
            'metrics': metrics,
            'predictions': predictions_list,
            'feature_importance': feature_importance,
            'chart_data': chart_data,
            'latest_price': float(feature_data['Close'].iloc[-1]),
            'latest_prediction': 'UP' if recent_predictions[-1] == 1 else 'DOWN'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400


@app.route('/api/indicators/<ticker>', methods=['GET'])
def get_indicators(ticker):
    """
    Get technical indicators for a stock

    Query params:
        period: Time period (1y, 2y, 5y, max) - default: 1y
    """
    try:
        period = request.args.get('period', '1y')

        # Fetch and process data
        fetcher = StockDataFetcher(ticker=ticker, period=period)
        raw_data = fetcher.fetch_data()

        preprocessor = DataPreprocessor(raw_data)
        preprocessor.handle_missing_values(method='ffill')
        preprocessor.add_price_change_columns()
        preprocessor.remove_incomplete_rows()

        engineer = FeatureEngineer(preprocessor.get_processed_data())
        engineer.add_all_features()
        engineer.remove_nan_rows()

        data = engineer.get_feature_data()

        # Convert to JSON
        data_json = data.reset_index().to_dict('records')
        for record in data_json:
            if 'Date' in record:
                record['Date'] = record['Date'].isoformat()

        return jsonify({
            'ticker': ticker,
            'data': data_json,
            'columns': list(data.columns)
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 400


if __name__ == '__main__':
    print("=" * 70)
    print("STOCK PREDICTION API SERVER")
    print("=" * 70)
    print("\nAPI Endpoints:")
    print("  GET  /api/health")
    print("  GET  /api/stock/<ticker>?period=2y")
    print("  POST /api/analyze/<ticker>")
    print("  GET  /api/indicators/<ticker>?period=1y")
    print("\nStarting server on http://localhost:5000")
    print("=" * 70)

    app.run(debug=True, port=5000)
