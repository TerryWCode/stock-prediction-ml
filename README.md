# Stock Prediction ML - ECE1100 Discovery Project

**ECE 1100 Discovery Project**
**Georgia Institute of Technology**

A machine learning-powered stock price prediction **web application** using Flask backend and vanilla HTML/CSS/JavaScript frontend.

---

## Project Summary

This project develops a full-stack web application that uses machine learning to predict stock price movements. It treats stock market prices as discrete-time signals, applies technical indicators (signal processing), and trains ML models to predict short-term price directions. The project includes both a Python data pipeline and an interactive web interface for real-time stock analysis.

---

## Features

### Web Application
- **Interactive Stock Analysis**: Enter any stock ticker to get instant ML predictions
- **Next-day Price Direction**: ML model predicts if stock will go UP or DOWN
- **Live Model Metrics**: View accuracy, precision, recall, and F1 score in real-time
- **Prediction Timeline**: Visual timeline showing last 30 days of predictions vs actual results
- **Feature Importance Visualization**: See which technical indicators drive predictions
- **Responsive Design**: Works on desktop, tablet, and mobile devices

### Machine Learning Pipeline
- **Automated Data Acquisition**: Fetch historical stock data using yfinance API
- **Robust Data Preprocessing**: Clean, normalize, and prepare time-series data
- **Technical Indicator Generation**: Create 30+ signal features including:
  - Moving Averages (SMA, EMA)
  - Relative Strength Index (RSI)
  - MACD (Moving Average Convergence Divergence)
  - Bollinger Bands
  - Stochastic Oscillator
  - Volume-based indicators
  - Momentum indicators
- **Machine Learning Models**:
  - Random Forest Classifier
  - Model evaluation with comprehensive metrics
- **REST API**: Flask backend with JSON endpoints

---

## Tech Stack

**Backend:**
- Python 3.8+
- Flask (Web Framework)
- scikit-learn (Machine Learning)
- pandas (Data Processing)
- yfinance (Stock Data API)

**Frontend:**
- HTML5
- CSS3 (Vanilla, no frameworks)
- JavaScript (Vanilla, no frameworks)

**Deployment:**
- Vercel (Serverless Platform)

## Project Structure

```
ECE1100 Discovery Project/
│
├── api.py                     # Flask backend API + static file serving
├── data_acquisition.py        # Stock data fetching module
├── data_preprocessing.py      # Data cleaning and preparation
├── feature_engineering.py     # Technical indicator creation
├── model_training.py          # ML model training and evaluation
├── visualization.py           # Charting and plotting (optional)
├── main.py                    # CLI pipeline orchestration
├── static/
│   ├── index.html            # Web frontend
│   ├── style.css             # Styling
│   └── app.js                # Frontend JavaScript
├── vercel.json               # Vercel deployment config
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Local Development

1. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Flask server**:
   ```bash
   python api.py
   ```

3. **Open browser to** `http://localhost:5000`

That's it! The web app will be running locally.

---

## Usage

### Web Application

1. Open the web interface at `http://localhost:5000`
2. Enter a stock ticker (e.g., AAPL, TSLA, MSFT, GOOGL)
3. Click "Analyze Stock"
4. Wait 10-30 seconds for ML analysis to complete
5. View prediction results, metrics, timeline, and feature importance

### API Endpoints

- `GET /api/health` - Health check
- `GET /api/stock/<ticker>?period=2y` - Get raw stock data
- `POST /api/analyze/<ticker>` - Run ML analysis (returns predictions, metrics, features)
- `GET /api/indicators/<ticker>?period=1y` - Get technical indicators

Example API call:
```bash
curl -X POST http://localhost:5000/api/analyze/AAPL \
  -H "Content-Type: application/json" \
  -d '{"period": "2y", "model_type": "random_forest"}'
```

### Command-Line Pipeline (Optional)

You can still run the original CLI pipeline:

```bash
python main.py
```

This will run batch analysis and save results to files.

## Deployment to Vercel

### One-Click Deployment

1. **Push to GitHub** (see instructions below)

2. **Connect to Vercel**:
   - Go to [vercel.com](https://vercel.com)
   - Import your GitHub repository
   - Vercel will auto-detect Flask and deploy

3. **Done!** Your app is live at `https://your-project.vercel.app`

### Manual Deployment

```bash
npm i -g vercel
vercel
```

---

## Using Individual Modules

You can use each Python module independently:

#### 1. Data Acquisition

```python
from data_acquisition import StockDataFetcher

fetcher = StockDataFetcher(ticker="AAPL", period="2y")
data = fetcher.fetch_data()
fetcher.save_to_csv("AAPL_data.csv")
```

#### 2. Data Preprocessing

```python
from data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor(data)
preprocessor.handle_missing_values()
preprocessor.add_price_change_columns()
preprocessor.create_target_variable(prediction_days=1)
processed_data = preprocessor.get_processed_data()
```

#### 3. Feature Engineering

```python
from feature_engineering import FeatureEngineer

engineer = FeatureEngineer(processed_data)
engineer.add_all_features()
feature_data = engineer.get_feature_data()
```

#### 4. Model Training

```python
from model_training import StockPredictor

predictor = StockPredictor(feature_data, feature_columns)
predictor.prepare_data(test_size=0.2)
predictor.train_random_forest(n_estimators=100)
predictor.evaluate_model()
```

#### 5. Visualization

```python
from visualization import StockVisualizer

viz = StockVisualizer(feature_data)
viz.plot_price_history()
viz.plot_technical_indicators()
```

---

## Technical Indicators Explained

### Trend Indicators
- **SMA (Simple Moving Average)**: Average price over N periods
- **EMA (Exponential Moving Average)**: Weighted average giving more importance to recent prices

### Momentum Indicators
- **RSI (Relative Strength Index)**: Measures speed and magnitude of price changes (0-100)
- **MACD**: Shows relationship between two moving averages
- **Stochastic Oscillator**: Compares closing price to price range over time
- **ROC (Rate of Change)**: Speed of price change

### Volatility Indicators
- **Bollinger Bands**: Price bands based on standard deviation
- **ATR (Average True Range)**: Measures market volatility

### Volume Indicators
- **OBV (On-Balance Volume)**: Volume flow indicator
- **Volume Ratio**: Current volume relative to average

---

## Model Evaluation Metrics

### Classification Metrics (Predicting Price Direction)
- **Accuracy**: Percentage of correct predictions
- **Precision**: Proportion of positive predictions that were correct
- **Recall**: Proportion of actual positives correctly identified
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed breakdown of predictions

### Regression Metrics (Predicting Actual Price)
- **MAE (Mean Absolute Error)**: Average absolute difference
- **MSE (Mean Squared Error)**: Average squared difference
- **RMSE (Root Mean Squared Error)**: Square root of MSE
- **R² Score**: Proportion of variance explained by the model

---

## Output Files

After running the pipeline, you'll find:

### Data Files
- `{TICKER}_raw_data.csv` - Original downloaded data
- `{TICKER}_preprocessed_data.csv` - Cleaned data
- `{TICKER}_feature_data.csv` - Data with all technical indicators

### Model Files
- `{TICKER}_model.pkl` - Trained machine learning model

### Visualization Files (in `{TICKER}_results/` folder)
- `01_price_history.png` - Price and volume charts
- `02_technical_indicators.png` - Technical indicators over time
- `03_confusion_matrix.png` or `03_predictions.png` - Model predictions
- `04_error_analysis.png` - Prediction error analysis (regression only)
- `05_feature_importance.png` - Most important features

---

## ECE Skills Demonstrated

### 1. Full-Stack Web Development
- RESTful API design with Flask
- Frontend development (HTML/CSS/JavaScript)
- Client-server architecture
- Responsive web design
- Serverless deployment

### 2. Data Processing & Signal Analysis
- High-volume time-series data handling with Pandas
- Signal feature extraction from discrete-time financial data
- Statistical analysis of market indicators

### 3. Software Design Patterns
- Object-oriented programming with reusable classes
- Modular architecture for data pipelines
- Separation of concerns (frontend, backend, ML models)
- Error handling and data validation
- API endpoint design

### 4. Machine Learning Implementation
- Supervised learning with classification
- Feature engineering for predictive models
- Model evaluation and performance metrics
- Real-time prediction serving

### 5. Data Visualization
- Interactive web-based visualizations
- Timeline and metric displays
- Feature importance charts

---

## Project Timeline

- **Week 1-2**: Data acquisition and cleaning with Pandas ✓
- **Week 3**: Building the feature pipeline (signals) ✓
- **Week 4**: Model training and backtesting ✓
- **Week 5**: Web application development ✓
- **Week 6**: Deployment and ePortfolio documentation

---

## Important Notes

### Disclaimer
This project is for **educational purposes only**. The predictions made by these models should **NOT** be used for actual trading or investment decisions. Stock markets are influenced by countless factors beyond technical indicators, and past performance does not guarantee future results.

### Data Source
- Historical stock data is provided by Yahoo Finance through the yfinance API
- Data quality depends on the source and may contain gaps or errors
- Some stocks may have limited historical data available

### Model Limitations
- Models are trained on historical data and may not generalize to future conditions
- Market conditions change and models can become outdated
- Technical indicators alone are insufficient for real-world trading
- No model can predict black swan events or fundamental market shifts

---

## Future Enhancements (Ideas)

1. **Portfolio Simulator**
   - Virtual trading with fake money
   - Track P&L using ML predictions
   - Leaderboard system

2. **Stock Comparison**
   - Side-by-side analysis of multiple stocks
   - Battle mode: which stock will perform better?

3. **Interactive Charts**
   - Candlestick charts with technical indicators
   - Zoom and pan functionality
   - Chart.js or D3.js integration

4. **User Accounts**
   - Save favorite stocks
   - Watchlist with alerts
   - Prediction history

5. **Advanced Models**
   - LSTM neural networks
   - Ensemble methods
   - Model confidence scores

6. **News Integration**
   - Recent headlines for each stock
   - Sentiment analysis
   - Correlation with predictions

---

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'xyz'`
**Solution**: Run `pip install -r requirements.txt`

**Issue**: `ValueError: No data found for ticker XYZ`
**Solution**: Check that the ticker symbol is correct and the stock has sufficient historical data

**Issue**: Plots not showing
**Solution**: Make sure matplotlib backend is configured correctly. Add `plt.show()` if needed.

**Issue**: Model accuracy is very low
**Solution**: This is expected for stock prediction. Markets are extremely difficult to predict. Try different features, longer training periods, or different stocks.

---

## References

### Technical Analysis
- Investopedia - Technical Indicators Guide
- "Technical Analysis of the Financial Markets" by John Murphy

### Machine Learning
- Scikit-learn Documentation: https://scikit-learn.org/
- "Hands-On Machine Learning" by Aurélien Géron

### Financial Data Science
- "Python for Finance" by Yves Hilpisch
- "Advances in Financial Machine Learning" by Marcos López de Prado

---

## Contact & Support

**Project Author**: ECE 1100 Student
**Institution**: Georgia Institute of Technology
**Course**: ECE 1100 - Discovery Studio

For questions about this project, consult:
- Course instructor
- Teaching assistants
- Python/Pandas documentation
- Scikit-learn user guide

---

## License

This project is created for educational purposes as part of the ECE 1100 course at Georgia Tech.

---

## Acknowledgments

- Georgia Institute of Technology ECE Department
- Yahoo Finance for providing free stock data API
- Open-source Python community
- Scikit-learn, Pandas, and Matplotlib developers

---

**Last Updated**: April 2026
**Version**: 1.0
