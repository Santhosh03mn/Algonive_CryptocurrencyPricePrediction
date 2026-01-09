let priceChart = null;
let lastHistory = null;
let lastForecast = null;

document.addEventListener('DOMContentLoaded', () => {
    loadMetrics();
    loadHistoryAndForecast(30);
    setupForecastForm();
});

async function loadMetrics() {
    try {
        const res = await fetch('/api/crypto/metrics');
        if (!res.ok) throw new Error('Failed to load metrics');
        const data = await res.json();

        document.getElementById('metric-symbol').textContent = data.symbol || 'BTC-USD';
        document.getElementById('metric-last-price').textContent =
            data.lastPrice ? data.lastPrice.toFixed(2) : '–';
        document.getElementById('metric-rmse').textContent =
            data.rmse ? data.rmse.toFixed(2) : '–';
        document.getElementById('metric-mae').textContent =
            data.mae ? data.mae.toFixed(2) : '–';

        const trainRange = (data.trainStartDate && data.trainEndDate)
            ? `${data.trainStartDate} → ${data.trainEndDate} (${data.trainSize} steps)`
            : '–';
        const testRange = (data.testStartDate && data.testEndDate)
            ? `${data.testStartDate} → ${data.testEndDate} (${data.testSize} steps)`
            : '–';

        document.getElementById('metric-train-range').textContent = trainRange;
        document.getElementById('metric-test-range').textContent = testRange;
    } catch (e) {
        console.error(e);
    }
}

async function loadHistoryAndForecast(days) {
    try {
        const [histRes, forecastRes] = await Promise.all([
            fetch('/api/crypto/history'),
            fetch(`/api/crypto/forecast?days=${days}`)
        ]);
        if (!histRes.ok || !forecastRes.ok) {
            throw new Error('Error loading history or forecast');
        }
        const hist = await histRes.json();
        const forecast = await forecastRes.json();

        lastHistory = hist;
        lastForecast = forecast;

        updateChart(hist, forecast);
        updateForecastSummary(hist, forecast);
    } catch (e) {
        console.error(e);
    }
}

function updateChart(history, forecast) {
    const ctx = document.getElementById('priceChart').getContext('2d');

    const histDates = history.dates || [];
    const histPrices = history.prices || [];
    const fDates = forecast.futureDates || [];
    const fPrices = forecast.futurePrices || [];

    const labels = histDates.concat(fDates);

    const histData = histPrices.concat(new Array(fPrices.length).fill(null));

    const forecastData = new Array(histPrices.length).fill(null).concat(fPrices);

    if (priceChart) priceChart.destroy();

    priceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'Historical Close',
                    data: histData,
                    borderColor: 'rgba(64, 201, 255, 0.9)',
                    backgroundColor: 'rgba(64, 201, 255, 0.15)',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    tension: 0.25
                },
                {
                    label: 'Forecast',
                    data: forecastData,
                    borderColor: 'rgba(255, 75, 129, 0.95)',
                    backgroundColor: 'rgba(255, 75, 129, 0.20)',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    borderDash: [5, 4],
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            interaction: {
                mode: 'index',
                intersect: false
            },
            scales: {
                x: {
                    ticks: { color: '#d4dafb', maxRotation: 45, minRotation: 0 },
                    grid: { display: false }
                },
                y: {
                    ticks: { color: '#a3a9d9' },
                    grid: { color: 'rgba(255,255,255,0.06)' },
                    beginAtZero: false
                }
            },
            plugins: {
                legend: {
                    labels: { color: '#d4dafb' }
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            const val = context.raw;
                            if (val == null) return '';
                            return context.dataset.label + ': ' + val.toFixed(2);
                        }
                    }
                }
            }
        }
    });
}

function updateForecastSummary(history, forecast) {
    const box = document.getElementById('forecast-summary');
    const firstEl = document.getElementById('forecast-first');
    const lastEl = document.getElementById('forecast-last');

    const fDates = forecast.futureDates || [];
    const fPrices = forecast.futurePrices || [];

    if (fDates.length === 0 || fPrices.length === 0) {
        box.classList.add('hidden');
        return;
    }

    const firstDate = fDates[0];
    const firstPrice = fPrices[0];
    const lastDate = fDates[fDates.length - 1];
    const lastPrice = fPrices[fPrices.length - 1];

    firstEl.textContent = `${firstDate}: ${firstPrice.toFixed(2)}`;
    lastEl.textContent = `${lastDate}: ${lastPrice.toFixed(2)}`;

    box.classList.remove('hidden');
}

function setupForecastForm() {
    const form = document.getElementById('forecast-form');
    const daysInput = document.getElementById('forecast-days');
    const statusEl = document.getElementById('forecast-status');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const days = Number(daysInput.value) || 30;

        statusEl.textContent = 'Updating forecast...';

        try {
            await loadHistoryAndForecast(days);
            statusEl.textContent = 'Done';
        } catch (err) {
            console.error(err);
            statusEl.textContent = 'Error updating forecast';
        }
    });
}