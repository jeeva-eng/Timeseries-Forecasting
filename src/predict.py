"""
predict.py
Generate 8-week forecasts using saved best-model artifacts.
"""

import os
import logging
import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

DATE_COL = "Date"
TARGET_COL = "Total"
STATE_COL = "State"
FORECAST_WEEKS = 8


def _future_dates(last_date: pd.Timestamp, n: int = FORECAST_WEEKS) -> pd.DatetimeIndex:
    return pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=n,
        freq="W-SUN",
    )


# ── Model-specific forecast functions ─────────────────────────────────────────

def forecast_sarima(fitted_model, last_value: float = 0.0, n: int = FORECAST_WEEKS) -> np.ndarray:
    if fitted_model is None:
        return np.full(n, max(0.0, last_value))
    preds = fitted_model.forecast(steps=n)
    return np.clip(np.array(preds), 0, None)


def forecast_prophet(fitted_model, last_date: pd.Timestamp, n: int = FORECAST_WEEKS) -> np.ndarray:
    future_ds = _future_dates(last_date, n)
    future_df = pd.DataFrame({"ds": future_ds})
    forecast = fitted_model.predict(future_df)
    return np.clip(forecast["yhat"].values, 0, None)


def forecast_xgboost(
    fitted_model,
    history_df: pd.DataFrame,
    feature_cols: list,
    n: int = FORECAST_WEEKS,
) -> np.ndarray:
    """
    Iterative multi-step XGBoost forecast:
    each step's prediction is appended back to history so lag features
    can be recalculated for the next step.
    """
    from src.feature_engineering import build_features

    df = history_df.copy().sort_values(DATE_COL)
    preds = []
    last_date = df[DATE_COL].max()

    for _ in range(n):
        next_date = last_date + pd.Timedelta(weeks=1)
        new_row = {DATE_COL: next_date, TARGET_COL: np.nan, STATE_COL: df[STATE_COL].iloc[0]}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        # Rebuild features for full df (efficient: only last row matters)
        feat_df = build_features(df)
        last_feat = feat_df.iloc[[-1]][feature_cols].fillna(0)
        p = float(fitted_model.predict(last_feat)[0])
        p = max(0.0, p)
        preds.append(p)

        # Fill predicted value back into df so next iteration has correct lags
        df.at[df.index[-1], TARGET_COL] = p
        last_date = next_date

    return np.array(preds)


def forecast_lstm(
    fitted_model,
    scaler,
    history_series: np.ndarray,
    n: int = FORECAST_WEEKS,
    look_back: int = 13,
) -> np.ndarray:
    if fitted_model is None:
        return np.zeros(n)

    scaled = scaler.transform(history_series.reshape(-1, 1)).flatten()
    if len(scaled) < look_back:
        look_back = len(scaled)

    current_seq = list(scaled[-look_back:])
    preds_scaled = []
    for _ in range(n):
        inp = np.array(current_seq[-look_back:]).reshape(1, look_back, 1)
        p = float(fitted_model.predict(inp, verbose=0)[0, 0])
        preds_scaled.append(p)
        current_seq.append(p)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    return np.clip(preds, 0, None)


# ── Public interface ──────────────────────────────────────────────────────────

def generate_forecast(
    state: str,
    history_df: pd.DataFrame,
    feature_cols: list,
    artifact: dict,
) -> pd.DataFrame:
    """
    Given a best-model artifact dict (from model_selection.save_best_model_artifacts),
    produce FORECAST_WEEKS future predictions and return a tidy DataFrame.

    artifact keys:
      - model_name: str
      - model: fitted model object
      - scaler: (LSTM only)
    """
    model_name = artifact.get("model_name", "unknown")
    history_df = history_df.sort_values(DATE_COL).reset_index(drop=True)
    last_date = history_df[DATE_COL].max()
    future_dates = _future_dates(last_date, FORECAST_WEEKS)

    if model_name == "sarima":
        last_val = float(history_df[TARGET_COL].iloc[-1]) if len(history_df) > 0 else 0.0
        preds = forecast_sarima(artifact["model"], last_value=last_val)

    elif model_name == "prophet":
        preds = forecast_prophet(artifact["model"], last_date)

    elif model_name == "xgboost":
        preds = forecast_xgboost(artifact["model"], history_df, feature_cols)

    elif model_name == "lstm":
        preds = forecast_lstm(
            artifact.get("model"),
            artifact["scaler"],
            history_df[TARGET_COL].values,
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    result = pd.DataFrame({
        STATE_COL: state,
        DATE_COL: future_dates,
        "forecast": np.round(preds, 2),
        "model_used": model_name,
    })
    return result


def generate_all_forecasts(
    data: pd.DataFrame,
    feature_cols: list,
    states: list = None,
) -> pd.DataFrame:
    """
    Loop over all (or selected) states, load their best model, and forecast.
    Returns a combined DataFrame with all state forecasts.
    """
    from src.model_selection import load_best_model_artifact

    if states is None:
        states = data[STATE_COL].unique().tolist()

    all_forecasts = []
    for state in states:
        logger.info(f"Forecasting: {state}")
        try:
            artifact = load_best_model_artifact(state)
            history = data[data[STATE_COL] == state].copy()
            fc = generate_forecast(state, history, feature_cols, artifact)
            all_forecasts.append(fc)
        except Exception as e:
            logger.error(f"  Forecast failed for {state}: {e}")

    if not all_forecasts:
        return pd.DataFrame()
    return pd.concat(all_forecasts, ignore_index=True)


if __name__ == "__main__":
    from src.preprocessing import get_clean_weekly_data
    from src.feature_engineering import build_features, get_feature_columns
    from src.model_selection import load_best_model_artifact

    data = get_clean_weekly_data()
    data = build_features(data)
    feat_cols = get_feature_columns()

    # Test for first state
    test_state = data[STATE_COL].iloc[0]
    artifact = load_best_model_artifact(test_state)
    history = data[data[STATE_COL] == test_state].copy()
    fc = generate_forecast(test_state, history, feat_cols, artifact)
    print(fc)
