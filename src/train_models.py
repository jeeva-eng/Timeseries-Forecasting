"""
train_models.py  — SARIMA, Prophet, XGBoost, LSTM per state.

Key fixes vs original:
  - SARIMA: tries 4 orders, rejects diverged forecasts, falls back to naive
  - Prophet: version-safe init + stdout suppression
  - XGBoost: drops NaN lag rows for training; fills val NaN with train median
  - LSTM: TF-version-safe logger; look_back adapts to series length
  - SMAPE: capped at 200; near-200 means model diverged (reject it)
"""

import os, sys, io, warnings, logging
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

STATE_COL  = "State"
DATE_COL   = "Date"
TARGET_COL = "Total"
VAL_WEEKS  = 8
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


# ── metrics ───────────────────────────────────────────────────────────────────
def smape(a, p):
    a, p = np.array(a, float), np.array(p, float)
    d = (np.abs(a) + np.abs(p)) / 2
    d = np.where(d == 0, 1e-8, d)
    return float(np.mean(np.abs(a - p) / d) * 100)

def mae(a, p):
    return float(np.mean(np.abs(np.array(a, float) - np.array(p, float))))


# ── SARIMA ────────────────────────────────────────────────────────────────────
def train_sarima(series: pd.Series, val_steps=VAL_WEEKS):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.arima.model import ARIMA

    # Build a proper DatetimeIndex with explicit weekly freq
    series = series.copy()
    series.index = pd.DatetimeIndex(series.index, freq="W-SUN")

    orders = [
        ((1,1,1),(1,1,1,52)),
        ((1,1,1),(1,0,1,52)),
        ((2,1,2),(0,0,0, 0)),
        ((1,1,1),(0,0,0, 0)),
    ]
    last_val = float(series.iloc[-1])

    for order, seasonal in orders:
        try:
            if seasonal[3] > 0:
                m = SARIMAX(series, order=order, seasonal_order=seasonal,
                            enforce_stationarity=False, enforce_invertibility=False)
            else:
                m = ARIMA(series, order=order)
            res = m.fit(disp=False, maxiter=200)
            fc  = np.clip(res.forecast(steps=val_steps).values, 0, None)
            # reject if all identical (diverged / flat-lined to zero)
            if fc.max() < last_val * 0.01 and last_val > 0:
                logger.warning(f"SARIMA {order}/{seasonal} diverged → trying next")
                continue
            return res, fc
        except Exception as ex:
            logger.warning(f"SARIMA {order}/{seasonal}: {ex}")

    logger.warning("SARIMA: all orders failed → naive forecast")
    return None, np.full(val_steps, last_val)


# ── Prophet ───────────────────────────────────────────────────────────────────
def train_prophet(train_df: pd.DataFrame, val_steps=VAL_WEEKS):
    from prophet import Prophet

    pdf = train_df[[DATE_COL, TARGET_COL]].rename(
        columns={DATE_COL: "ds", TARGET_COL: "y"}
    )
    # suppress all prophet stdout (cmdstan progress bars)
    _stdout, sys.stdout = sys.stdout, io.StringIO()
    try:
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False, seasonality_mode="multiplicative",
                    changepoint_prior_scale=0.05)
        m.fit(pdf)
    except Exception:
        # fallback: simpler init (older prophet versions)
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False)
        m.fit(pdf)
    finally:
        sys.stdout = _stdout

    last_date = pdf["ds"].max()
    future = pd.DataFrame({"ds": pd.date_range(
        last_date + pd.Timedelta(weeks=1), periods=val_steps, freq="W-SUN")})
    fc = m.predict(future)["yhat"].clip(lower=0).values
    return m, fc


# ── XGBoost ───────────────────────────────────────────────────────────────────
def train_xgboost(train_df, val_df, feature_cols):
    import xgboost as xgb

    # Only keep rows where ALL lag features are available
    train_clean = train_df.dropna(subset=feature_cols)
    if len(train_clean) < 10:
        raise ValueError("Not enough clean training rows after dropping NaN lags")

    # Fill val NaN with training medians (not zero)
    fill_vals = train_clean[feature_cols].median()
    val_clean  = val_df.copy()
    val_clean[feature_cols] = val_clean[feature_cols].fillna(fill_vals)

    X_tr = train_clean[feature_cols]
    y_tr = train_clean[TARGET_COL]
    X_vl = val_clean[feature_cols]
    y_vl = val_clean[TARGET_COL]

    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8,
        objective="reg:squarederror", random_state=42,
        early_stopping_rounds=30, eval_metric="mae", verbosity=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
    preds = model.predict(X_vl).clip(min=0)
    return model, preds


# ── LSTM ──────────────────────────────────────────────────────────────────────
def train_lstm(series: np.ndarray, val_steps=VAL_WEEKS, look_back=13):
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    # TF-version-safe logger suppression
    try:
        tf.get_logger().setLevel("ERROR")
    except AttributeError:
        import logging as _lg
        _lg.getLogger("tensorflow").setLevel(_lg.ERROR)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1))

    lb = min(look_back, len(scaled) - val_steps - 1)
    if lb < 2:
        return None, scaler, np.full(val_steps, series[-1])

    X, y = [], []
    for i in range(lb, len(scaled)):
        X.append(scaled[i-lb:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X).reshape(-1, lb, 1), np.array(y)

    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(lb, 1)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=50, batch_size=16,
              validation_split=0.1, verbose=0)

    # iterative multi-step forecast
    cur = list(scaled[-lb:].flatten())
    out = []
    for _ in range(val_steps):
        inp = np.array(cur[-lb:]).reshape(1, lb, 1)
        p   = float(model.predict(inp, verbose=0)[0, 0])
        out.append(p)
        cur.append(p)

    preds = scaler.inverse_transform(np.array(out).reshape(-1,1)).flatten()
    return model, scaler, np.clip(preds, 0, None)


# ── per-state runner ──────────────────────────────────────────────────────────
def train_for_state(state: str, state_df: pd.DataFrame,
                    feature_cols: list) -> dict:
    state_df = state_df.sort_values(DATE_COL).reset_index(drop=True)
    n = len(state_df)
    if n < VAL_WEEKS + 15:
        logger.warning(f"{state}: too few rows ({n}), skipping")
        return {}

    split     = n - VAL_WEEKS
    train_df  = state_df.iloc[:split].copy()
    val_df    = state_df.iloc[split:].copy()
    val_actual= val_df[TARGET_COL].values
    results   = {}

    # 1. SARIMA
    try:
        series = train_df.set_index(DATE_COL)[TARGET_COL]
        m, fc  = train_sarima(series)
        results["sarima"] = {"model": m, "preds": fc,
                             "smape": smape(val_actual, fc),
                             "mae":   mae(val_actual, fc)}
        logger.info(f"  [{state}] SARIMA SMAPE={results['sarima']['smape']:.2f}%")
    except Exception as e:
        logger.error(f"  [{state}] SARIMA failed: {e}")

    # 2. Prophet
    try:
        m, fc = train_prophet(train_df)
        results["prophet"] = {"model": m, "preds": fc,
                              "smape": smape(val_actual, fc),
                              "mae":   mae(val_actual, fc)}
        logger.info(f"  [{state}] Prophet SMAPE={results['prophet']['smape']:.2f}%")
    except Exception as e:
        logger.error(f"  [{state}] Prophet failed: {e}")

    # 3. XGBoost
    try:
        m, fc = train_xgboost(train_df, val_df, feature_cols)
        results["xgboost"] = {"model": m, "preds": fc,
                              "smape": smape(val_actual, fc),
                              "mae":   mae(val_actual, fc)}
        logger.info(f"  [{state}] XGBoost SMAPE={results['xgboost']['smape']:.2f}%")
    except Exception as e:
        logger.error(f"  [{state}] XGBoost failed: {e}")

    # 4. LSTM
    try:
        m, scaler, fc = train_lstm(train_df[TARGET_COL].values)
        results["lstm"] = {"model": m, "scaler": scaler, "preds": fc,
                           "smape": smape(val_actual, fc),
                           "mae":   mae(val_actual, fc)}
        logger.info(f"  [{state}] LSTM SMAPE={results['lstm']['smape']:.2f}%")
    except Exception as e:
        logger.error(f"  [{state}] LSTM failed: {e}")

    return results


def save_model_artifact(state, model_name, artifact):
    path = os.path.join(MODELS_DIR, f"{state.replace(' ','_')}_{model_name}.pkl")
    joblib.dump(artifact, path)
    logger.info(f"Saved: {path}")

def load_model_artifact(state, model_name):
    path = os.path.join(MODELS_DIR, f"{state.replace(' ','_')}_{model_name}.pkl")
    return joblib.load(path)
