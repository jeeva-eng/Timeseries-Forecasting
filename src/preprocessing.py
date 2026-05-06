"""
preprocessing.py  —  load, clean, weekly-aggregate the sales dataset.
Key fix: missing weeks are forward-filled (NOT zero-filled) so lag
features computed downstream are not poisoned by fake zeros.
"""

import os, logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "sales.xlsx")
STATE_COL  = "State"
DATE_COL   = "Date"
TARGET_COL = "Total"
CAT_COL    = "Category"


def load_raw_data(path: str = DATA_PATH) -> pd.DataFrame:
    logger.info(f"Loading: {path}")
    df = pd.read_excel(path, engine="openpyxl")
    logger.info(f"Raw shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df[DATE_COL]   = pd.to_datetime(df[DATE_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[DATE_COL, STATE_COL])
    df[TARGET_COL] = df[TARGET_COL].fillna(0)
    df[STATE_COL]  = df[STATE_COL].str.strip().str.title()
    df = df.drop_duplicates()
    logger.info(f"Clean: {df.shape}  |  {df[STATE_COL].nunique()} states  |  "
                f"{df[DATE_COL].min().date()} → {df[DATE_COL].max().date()}")
    return df


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Sum any sub-weekly rows into one row per (State, week-ending-Sunday)."""
    df = df.copy()
    df["_week"] = df[DATE_COL].dt.to_period("W").apply(lambda p: p.end_time.normalize())
    weekly = (
        df.groupby([STATE_COL, "_week"], as_index=False)[TARGET_COL]
        .sum()
        .rename(columns={"_week": DATE_COL})
        .sort_values([STATE_COL, DATE_COL])
        .reset_index(drop=True)
    )
    logger.info(f"Weekly aggregated: {weekly.shape}")
    return weekly


def fill_missing_weeks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure each state has a contiguous weekly series.
    Missing weeks → forward-fill then back-fill (NOT zero).
    Zero-filling corrupts lag features: lag_1 of a real week becomes 0
    instead of the previous real value, making SMAPE blow up to ~187%.
    """
    all_weeks = pd.date_range(
        start=df[DATE_COL].min(),
        end=df[DATE_COL].max(),
        freq="W-SUN",
        name=DATE_COL,
    )
    parts = []
    for state, grp in df.groupby(STATE_COL):
        sub = grp.set_index(DATE_COL)[TARGET_COL].reindex(all_weeks)
        # forward-fill then backward-fill; any remaining NaN → 0
        sub = sub.ffill().bfill().fillna(0)
        parts.append(pd.DataFrame({DATE_COL: sub.index,
                                    TARGET_COL: sub.values,
                                    STATE_COL: state}))
    result = pd.concat(parts, ignore_index=True)
    logger.info(f"After filling gaps: {result.shape}")
    return result


def get_clean_weekly_data(path: str = DATA_PATH) -> pd.DataFrame:
    return fill_missing_weeks(aggregate_weekly(clean_data(load_raw_data(path))))
