"""
feature_engineering.py
Lag, rolling, date, and holiday features — all with shift(1) to avoid leakage.
"""

import pandas as pd
import numpy as np
import logging
try:
    import holidays
    US_HOLIDAYS = holidays.US()
except Exception:
    US_HOLIDAYS = {}

logger = logging.getLogger(__name__)

STATE_COL  = "State"
DATE_COL   = "Date"
TARGET_COL = "Total"


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"]   = df[DATE_COL].dt.dayofweek
    df["week_of_year"]  = df[DATE_COL].dt.isocalendar().week.astype(int)
    df["month"]         = df[DATE_COL].dt.month
    df["quarter"]       = df[DATE_COL].dt.quarter
    df["year"]          = df[DATE_COL].dt.year
    df["is_month_start"]= df[DATE_COL].dt.is_month_start.astype(int)
    df["is_month_end"]  = df[DATE_COL].dt.is_month_end.astype(int)
    return df


def add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    def _has_holiday(end_date):
        week = pd.date_range(end_date - pd.Timedelta(days=6), end_date, freq="D")
        return int(any(d.date() in US_HOLIDAYS for d in week))
    df["holiday_flag"] = df[DATE_COL].apply(_has_holiday)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values([STATE_COL, DATE_COL])
    g = df.groupby(STATE_COL)[TARGET_COL]
    for lag in (1, 2, 4, 8, 13):
        df[f"lag_{lag}"] = g.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values([STATE_COL, DATE_COL])
    g = df.groupby(STATE_COL)[TARGET_COL]
    for w in (4, 8, 13):
        shifted = g.transform(lambda x: x.shift(1))
        df[f"rolling_mean_{w}w"] = shifted.groupby(df[STATE_COL]).transform(
            lambda x: x.rolling(w, min_periods=1).mean()
        )
        df[f"rolling_std_{w}w"]  = shifted.groupby(df[STATE_COL]).transform(
            lambda x: x.rolling(w, min_periods=1).std().fillna(0)
        )
    df["ewm_4w"] = (
        g.transform(lambda x: x.shift(1).ewm(span=4, min_periods=1).mean())
    )
    return df


def add_trend(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values([STATE_COL, DATE_COL])
    df["time_index"] = df.groupby(STATE_COL).cumcount()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_date_features(df)
    df = add_holiday_flag(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_trend(df)
    return df


def get_feature_columns() -> list:
    return [
        "day_of_week", "week_of_year", "month", "quarter", "year",
        "is_month_start", "is_month_end", "holiday_flag",
        "lag_1", "lag_2", "lag_4", "lag_8", "lag_13",
        "rolling_mean_4w", "rolling_std_4w",
        "rolling_mean_8w", "rolling_std_8w",
        "rolling_mean_13w","rolling_std_13w",
        "ewm_4w", "time_index",
    ]
