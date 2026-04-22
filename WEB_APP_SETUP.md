# Stock Prediction Web App - Setup Guide

This guide will help you run the React web application for your ECE 1100 Discovery Project.

---

## 📋 Prerequisites

1. **Python 3.8+** installed
2. **Node.js 14+** and npm installed (Download from: https://nodejs.org/)
3. Git Bash or Command Prompt/PowerShell

---

## 🚀 Quick Start (3 Steps)

### Step 1: Install Python Dependencies

Open your terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

This installs all Python packages including Flask (the backend server).

---

### Step 2: Start the Backend API Server

In the project root directory, run:

```bash
python api.py
```

You should see:
```
STOCK PREDICTION API SERVER
======================================================================
API Endpoints:
  GET  /api/health
  GET  /api/stock/<ticker>?period=2y
  POST /api/analyze/<ticker>
  GET  /api/indicators/<ticker>?period=1y

Starting server on http://localhost:5000
======================================================================
```

**Keep this terminal window open!** The backend must run while using the app.

---

### Step 3: Install and Start the React Frontend

Open a **NEW** terminal window (keep the backend running in the first one).

Navigate to the frontend folder:

```bash
cd frontend
```

Install React dependencies (only needed the first time):

```bash
npm install
```

Start the React development server:

```bash
npm start
```

The web app will automatically open in your browser at **http://localhost:3000**

---

## 🎯 How to Use the Web App

1. **Enter a stock ticker** (e.g., AAPL, TSLA, MSFT, GOOGL)
2. **Select time period** (1y, 2y, 5y, max)
3. **Choose model type** (Random Forest or Linear Regression)
4. **Click "Analyze Stock"**

The app will:
- Fetch historical stock data
- Create 30+ technical indicators
- Train a machine learning model
- Display interactive charts and predictions
- Show model accuracy and metrics

**Note:** The first analysis takes 30-60 seconds because it's downloading data and training the model in real-time!

---

## 📊 Features

### Dashboard Metrics
- Current stock price
- Next day prediction (UP/DOWN)
- Model accuracy, precision, and F1 score

### Interactive Charts
- **Price History** with SMA 20 and SMA 50
- **RSI** (Relative Strength Index) with overbought/oversold zones
- **MACD** (Moving Average Convergence Divergence)
- **Feature Importance** - Which indicators matter most

### Predictions Table
- Last 15 days of predictions
- Shows if predictions were correct or wrong
- Actual vs predicted price direction

---

## 🛠️ Troubleshooting

### Backend won't start
**Error:** `ModuleNotFoundError: No module named 'flask'`
**Solution:** Run `pip install -r requirements.txt`

### Frontend won't start
**Error:** `'react-scripts' is not recognized`
**Solution:** Make sure you're in the `frontend` folder and run `npm install`

### CORS errors in browser console
**Solution:** Make sure the backend is running on port 5000

### "Failed to analyze stock"
**Possible causes:**
- Invalid ticker symbol
- No internet connection (needs to download data)
- Backend server not running
- Stock has insufficient historical data

### Port already in use
**Error:** `Port 5000 is already in use`
**Solution:**
- Stop other Flask apps
- Or change the port in `api.py` (line at bottom: `app.run(debug=True, port=5000)`)
- Update `API_URL` in `frontend/src/App.js` to match

---

## 🎨 Customization Ideas

### Add More Stock Tickers
The app works with any publicly traded stock! Try:
- **Tech:** AAPL, MSFT, GOOGL, AMZN, NVDA, META
- **EV:** TSLA, RIVN, LCID
- **Finance:** JPM, BAC, GS
- **Crypto-related:** COIN, MSTR
- **ETFs:** SPY, QQQ, VOO

### Change the Color Scheme
Edit `frontend/src/App.css`:
- Line 10-11: Main gradient colors
- Search for `#667eea` and `#764ba2` to change accent colors

### Add More Charts
In `frontend/src/App.js`, you can add charts for other indicators like:
- Bollinger Bands
- Stochastic Oscillator
- Volume analysis

Example:
```jsx
<div className="chart-section">
  <h2>Stochastic Oscillator</h2>
  <IndicatorChart data={results.chart_data} indicator="Stoch_K" />
</div>
```

---

## 📁 Project Structure

```
ECE1100 Discovery Project/
│
├── api.py                     # Flask backend server
├── requirements.txt           # Python dependencies
├── main.py                    # Original CLI pipeline
├── data_acquisition.py        # Stock data fetching
├── data_preprocessing.py      # Data cleaning
├── feature_engineering.py     # Technical indicators
├── model_training.py          # ML models
├── visualization.py           # Charts (for CLI)
│
└── frontend/                  # React web app
    ├── package.json           # Node.js dependencies
    ├── public/
    │   └── index.html
    └── src/
        ├── App.js             # Main React component
        ├── App.css            # Styling
        ├── index.js           # React entry point
        └── components/
            ├── StockChart.js          # Price chart
            ├── IndicatorChart.js      # Technical indicators
            └── FeatureImportance.js   # Feature importance chart
```

---

## 🎓 For Your ePortfolio

### Screenshots to Take
1. Dashboard with metrics for a popular stock (AAPL, TSLA)
2. Price chart with moving averages
3. RSI and MACD charts
4. Feature importance chart
5. Predictions table showing accuracy

### Talking Points
- **Full-Stack Development:** Python backend + React frontend
- **Real-Time Data Processing:** Fetches and analyzes stocks on-demand
- **Interactive Visualizations:** Using Recharts library
- **RESTful API Design:** Flask endpoints for different data needs
- **Modern Web Technologies:** React hooks, async/await, responsive design

### Demo Tips
1. Start with a well-known stock (AAPL works great)
2. Use 2-year period for good balance of data and speed
3. Point out the 30+ technical indicators being generated
4. Explain the prediction accuracy (50-60% is actually good for stocks!)
5. Show how you can try different stocks instantly

---

## 🚫 Important Notes

### Disclaimer
This is an **educational project**. Do NOT use these predictions for real trading!

### Data Source
- Uses Yahoo Finance API (free)
- Data may have delays or gaps
- Some stocks have limited history

### Performance
- First analysis: 30-60 seconds (training model)
- Subsequent requests: Similar (new model each time)
- Could be optimized with caching for production

---

## 🆘 Getting Help

If you run into issues:

1. **Check both terminals** - Backend and frontend must both be running
2. **Check browser console** (F12) for errors
3. **Try a different stock ticker** - Some may not have data
4. **Restart both servers** - Close terminals and start fresh
5. **Verify installations:**
   - `python --version` (should be 3.8+)
   - `node --version` (should be 14+)
   - `npm --version`

---

## 🎉 Showcase Day

### To Demo Your Project:

1. Start backend: `python api.py`
2. Start frontend: `cd frontend && npm start`
3. Pull up the web app on screen
4. Have a few tickers ready (AAPL, TSLA, MSFT)
5. Walk through the analysis process
6. Explain the charts and metrics
7. Show the predictions table

### Backup Plan

If internet/wifi is unreliable at showcase:
- Run `main.py` beforehand to generate charts
- Keep screenshots ready
- Save analysis results as JSON
- Have a video recording of the app working

---

## 📝 Next Steps / Extensions

Ideas to enhance the project:

1. **Save trained models** - Cache models to speed up repeat requests
2. **Compare multiple stocks** - Side-by-side analysis
3. **Portfolio analysis** - Track multiple stocks together
4. **Historical backtesting** - Test strategy over time
5. **News sentiment** - Add news API for context
6. **Real-time updates** - WebSocket for live prices
7. **User accounts** - Save favorite stocks and predictions

---

**Created for ECE 1100 Discovery Project**
**Georgia Institute of Technology**

Good luck with your showcase! 🎓📈
