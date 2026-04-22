// API Configuration
const API_URL = window.location.hostname === 'localhost'
    ? 'http://localhost:5000'
    : '';  // For production, API will be served from same domain

// State management
const state = {
    periods: ['1y', '2y', '5y', 'max'],
    currentPeriodIndex: 1, // Default: 2y
    testSizes: [0.1, 0.15, 0.2, 0.25, 0.3],
    currentTestSizeIndex: 2, // Default: 0.2 (20%)
    dialRotations: {
        period: 0,
        testSize: 0
    }
};

// Adjust Period Dial
function adjustPeriod(delta) {
    const newIndex = state.currentPeriodIndex + delta;
    if (newIndex >= 0 && newIndex < state.periods.length) {
        state.currentPeriodIndex = newIndex;
        state.dialRotations.period += delta * 90; // Rotate 90 degrees per step

        const dial = document.getElementById('periodDial');
        dial.style.transform = `rotate(${state.dialRotations.period}deg)`;

        document.getElementById('periodValue').textContent = state.periods[state.currentPeriodIndex];
    }
}

// Adjust Test Size Dial
function adjustTestSize(delta) {
    const newIndex = state.currentTestSizeIndex + delta;
    if (newIndex >= 0 && newIndex < state.testSizes.length) {
        state.currentTestSizeIndex = newIndex;
        state.dialRotations.testSize += delta * 72; // Rotate 72 degrees per step

        const dial = document.getElementById('testSizeDial');
        dial.style.transform = `rotate(${state.dialRotations.testSize}deg)`;

        const testSizePercent = (state.testSizes[state.currentTestSizeIndex] * 100).toFixed(0);
        document.getElementById('testSizeValue').textContent = `${testSizePercent}%`;
    }
}

// Analyze Stock Function
async function analyzeStock() {
    const ticker = document.getElementById('tickerInput').value.trim().toUpperCase();

    if (!ticker) {
        showError('Please enter a stock ticker');
        return;
    }

    // Show loading state
    document.getElementById('loading').classList.remove('hidden');
    document.getElementById('error').classList.add('hidden');
    document.getElementById('results').classList.add('hidden');
    document.getElementById('analyzeBtn').disabled = true;

    try {
        const response = await fetch(`${API_URL}/api/analyze/${ticker}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                period: state.periods[state.currentPeriodIndex],
                prediction_days: 1,
                model_type: 'random_forest',
                test_size: state.testSizes[state.currentTestSizeIndex]
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Failed to analyze stock');
        }

        displayResults(data);

    } catch (error) {
        showError(`Error: ${error.message}`);
    } finally {
        document.getElementById('loading').classList.add('hidden');
        document.getElementById('analyzeBtn').disabled = false;
    }
}

// Display Results
function displayResults(data) {
    // Update ticker title
    document.getElementById('tickerTitle').textContent = `${data.ticker} Analysis`;

    // Update prediction
    const predictionEl = document.getElementById('prediction');
    predictionEl.textContent = data.latest_prediction;
    predictionEl.className = `prediction-value ${data.latest_prediction === 'UP' ? 'up' : 'down'}`;

    // Update current price
    document.getElementById('currentPrice').textContent = `$${data.latest_price.toFixed(2)}`;

    // Update metrics
    document.getElementById('accuracy').textContent = `${(data.metrics.accuracy * 100).toFixed(1)}%`;
    document.getElementById('precision').textContent = `${(data.metrics.precision * 100).toFixed(1)}%`;
    document.getElementById('recall').textContent = `${(data.metrics.recall * 100).toFixed(1)}%`;
    document.getElementById('f1score').textContent = `${(data.metrics.f1_score * 100).toFixed(1)}%`;

    // Display timeline
    displayTimeline(data.predictions);

    // Display feature importance
    displayFeatureImportance(data.feature_importance);

    // Show results
    document.getElementById('results').classList.remove('hidden');

    // Scroll to results
    document.getElementById('results').scrollIntoView({ behavior: 'smooth' });
}

// Display Timeline
function displayTimeline(predictions) {
    const timeline = document.getElementById('timeline');
    timeline.innerHTML = '';

    // Reverse to show most recent first
    const recentPredictions = [...predictions].reverse();

    recentPredictions.forEach(pred => {
        const item = document.createElement('div');
        item.className = `timeline-item ${pred.correct ? 'correct' : 'incorrect'}`;

        const date = new Date(pred.date).toLocaleDateString();
        const actualDirection = pred.actual_direction === 1 ? 'UP' : 'DOWN';
        const predictedDirection = pred.predicted_direction === 1 ? 'UP' : 'DOWN';
        const status = pred.correct ? '✓' : '✗';

        item.innerHTML = `
            <div class="timeline-date">${date}</div>
            <div class="timeline-prediction">
                <span>Predicted: <span class="timeline-badge badge-${predictedDirection.toLowerCase()}">${predictedDirection}</span></span>
                <span>Actual: <span class="timeline-badge badge-${actualDirection.toLowerCase()}">${actualDirection}</span></span>
                <span class="timeline-status">${status}</span>
            </div>
        `;

        timeline.appendChild(item);
    });
}

// Display Feature Importance
function displayFeatureImportance(features) {
    const container = document.getElementById('featureImportance');
    container.innerHTML = '';

    if (!features || features.length === 0) {
        container.innerHTML = '<p>No feature importance data available</p>';
        return;
    }

    // Normalize to percentage of max
    const maxImportance = Math.max(...features.map(f => f.importance || f.Importance || 0));

    features.forEach(feature => {
        const importance = feature.importance || feature.Importance || 0;
        const name = feature.feature || feature.Feature || 'Unknown';
        const percentage = (importance / maxImportance) * 100;

        const item = document.createElement('div');
        item.className = 'feature-item';
        item.innerHTML = `
            <div class="feature-name">${name}</div>
            <div class="feature-bar-container">
                <div class="feature-bar" style="width: ${percentage}%">
                    ${importance.toFixed(4)}
                </div>
            </div>
        `;

        container.appendChild(item);
    });
}

// Show Error Message
function showError(message) {
    const errorEl = document.getElementById('error');
    errorEl.textContent = message;
    errorEl.classList.remove('hidden');
}

// Allow Enter key to trigger analysis
document.getElementById('tickerInput').addEventListener('keypress', function(event) {
    if (event.key === 'Enter') {
        analyzeStock();
    }
});

// Check API health on load
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/api/health`);
        const data = await response.json();
        console.log('API Status:', data);
    } catch (error) {
        console.error('API not available:', error);
    }
});
