# 📈 Sales Forecasting System — End-to-End Time Series API

A production-ready ML system that trains **SARIMA, Prophet, XGBoost, and LSTM** models per US state,
automatically selects the best model, and exposes predictions via a **FastAPI REST service**.

---

## 📂 Project Structure

```
forecasting-system/
├── data/
│   └── sales.xlsx                  ← Place your dataset here
├── models/                         ← Auto-created during training
│   ├── <State>_best.pkl            ← Best model per state
│   ├── <State>_sarima.pkl
│   ├── <State>_prophet.pkl
│   ├── <State>_xgboost.pkl
│   ├── <State>_lstm.pkl
│   ├── leaderboard.csv             ← Model comparison table
│   └── leaderboard.json
├── src/
│   ├── preprocessing.py            ← Load, clean, weekly aggregate
│   ├── feature_engineering.py      ← Lag, rolling, date, holiday features
│   ├── train_models.py             ← All 4 model trainers
│   ├── model_selection.py          ← Best model picker + leaderboard
│   └── predict.py                  ← Forecast generation logic
├── api/
│   └── app.py                      ← FastAPI REST service
├── notebook/
│   └── EDA.ipynb                   ← Exploratory Data Analysis
├── scripts/
│   └── train.py                    ← Training pipeline runner
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Copy your Excel file to:
```
forecasting-system/data/sales.xlsx
```

---

## 🚀 Running the Pipeline

### Step 1 — Train all models
```bash
# From project root:
python scripts/train.py

# Train specific states only:
python scripts/train.py --states California Texas Florida
```

This will:
- Load & clean data
- Build all features (lags, rolling stats, date features, holiday flags)
- Train SARIMA, Prophet, XGBoost, LSTM per state
- Compare using SMAPE on held-out last 8 weeks
- Save best model per state
- Write `models/leaderboard.csv`

### Step 2 — Start the API
```bash
# From project root:
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at: **http://localhost:8000/docs**

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/states` | List all available states |
| GET | `/summary` | Dataset summary |
| GET | `/leaderboard` | Model comparison table |
| GET | `/model/{state}` | Best model info for a state |
| GET | `/forecast/{state}` | 8-week forecast (best model) |
| POST | `/forecast/batch` | Batch forecast for multiple states |
| GET | `/history/{state}?weeks=52` | Historical data for a state |

### Example Requests

```bash
# Get forecast for California
curl http://localhost:8000/forecast/California

# Get leaderboard
curl http://localhost:8000/leaderboard

# Batch forecast
curl -X POST http://localhost:8000/forecast/batch \
  -H "Content-Type: application/json" \
  -d '{"states": ["California", "Texas", "Florida"]}'
```

### Example Response — `/forecast/California`
```json
{
  "state": "California",
  "generated_at": "2024-01-15T10:30:00Z",
  "best_model": "xgboost",
  "forecast_weeks": 8,
  "forecasts": [
    {"date": "2024-01-21", "forecast": 452341200.5, "model_used": "xgboost"},
    {"date": "2024-01-28", "forecast": 461023500.0, "model_used": "xgboost"},
    ...
  ]
}
```

---

## 🤖 Models Implemented

### 1. SARIMA (Seasonal ARIMA)
- Order: `(1,1,1)` with seasonal `(1,1,1,52)` — weekly seasonality
- Auto-falls back to `ARIMA(1,1,1)` on convergence failure
- Library: `statsmodels`

### 2. Facebook Prophet
- Weekly + yearly seasonality, multiplicative mode
- Handles holidays, trend changepoints automatically
- Library: `prophet`

### 3. XGBoost
- Gradient boosted trees on engineered features
- Iterative multi-step forecasting (no leakage)
- Library: `xgboost`

### 4. LSTM (Long Short-Term Memory)
- 2-layer LSTM + Dropout, MinMax scaled
- 13-week look-back window, iterative prediction
- Library: `tensorflow/keras`

---

## 🔧 Feature Engineering

| Feature | Description |
|---------|-------------|
| `lag_1` | Previous week's sales |
| `lag_2` | 2 weeks ago |
| `lag_4` | 4 weeks ago (≈ monthly) |
| `lag_4w` | 4-week lag (monthly proxy) |
| `lag_13w` | 13-week lag (quarterly proxy) |
| `rolling_mean_4w` | 4-week rolling average |
| `rolling_std_4w` | 4-week rolling std deviation |
| `rolling_mean_8w` | 8-week rolling average |
| `rolling_std_8w` | 8-week rolling std deviation |
| `ewm_mean_4w` | Exponentially weighted mean |
| `day_of_week` | Day of week (0–6) |
| `week_of_year` | ISO week number |
| `month` | Month (1–12) |
| `quarter` | Quarter (1–4) |
| `year` | Year |
| `holiday_flag` | 1 if week contains US federal holiday |
| `time_index` | Cumulative week index per state (trend) |

> **No data leakage**: All lag and rolling features use `shift(1)` before computing.

---

## 📊 Model Selection

- **Validation**: Last 8 weeks held out (time-series split — no random shuffle)
- **Metric**: SMAPE (Symmetric Mean Absolute Percentage Error)
- **Selection**: Lowest SMAPE wins; MAE used as tiebreaker
- Results saved in `models/leaderboard.csv`

---

## 🗂️ Dataset Format

Expected columns in `sales.xlsx`:

| Column | Type | Description |
|--------|------|-------------|
| `State` | string | US State name |
| `Date` | date | Transaction date |
| `Total` | number | Weekly sales total |
| `Category` | string | Product category |

---

## 📝 Notes

- Training all states with all 4 models takes ~30–60 minutes (LSTM is the bottleneck)
- For faster iteration, train on a subset: `python scripts/train.py --states California Texas`
- LSTM requires at least 30+ weeks of data per state to be meaningful
- Prophet is typically most robust for seasonal data with irregular patterns

---

## 🛠️ Tech Stack

| Component | Library |
|-----------|---------|
| Data processing | `pandas`, `numpy` |
| Classical models | `statsmodels` (SARIMA) |
| ML model | `xgboost` |
| Deep learning | `tensorflow` / `keras` |
| Time-series ML | `prophet` |
| Features | `holidays`, `scikit-learn` |
| API | `fastapi`, `uvicorn` |
| Serialization | `joblib` |
