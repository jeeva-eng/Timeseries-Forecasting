"""
api/app.py
FastAPI REST backend for the sales forecasting service.

Endpoints:
  GET  /                          - Health check
  GET  /states                    - List all available states
  GET  /leaderboard               - Model comparison table
  GET  /forecast/{state}          - 8-week forecast for a state
  GET  /forecast/{state}/all      - Forecasts from all 4 models for a state
  POST /forecast/batch            - Batch forecast for multiple states
  GET  /model/{state}             - Best model info for a state
"""

import os
import sys
import logging
from typing import List, Optional
from datetime import datetime

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import get_clean_weekly_data
from src.feature_engineering import build_features, get_feature_columns
from src.predict import generate_forecast
from src.model_selection import (
    load_best_model_artifact,
    load_leaderboard,
    get_best_model_name_for_state,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sales Forecasting API",
    description="End-to-end time series forecasting system — 8-week sales predictions per US state.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup: load data once into memory ───────────────────────────────────────
_data: Optional[pd.DataFrame] = None
_feat_cols: Optional[list] = None


def _load_data():
    global _data, _feat_cols
    if _data is None:
        logger.info("Loading data into memory...")
        raw = get_clean_weekly_data()
        _data = build_features(raw)
        _feat_cols = get_feature_columns()
        logger.info(f"Data ready: {_data.shape}, states: {_data['State'].nunique()}")


@app.on_event("startup")
async def startup_event():
    _load_data()


# ── Response schemas ──────────────────────────────────────────────────────────
class ForecastPoint(BaseModel):
    date: str
    forecast: float
    model_used: str


class ForecastResponse(BaseModel):
    state: str
    generated_at: str
    best_model: str
    forecast_weeks: int
    forecasts: List[ForecastPoint]


class BatchRequest(BaseModel):
    states: List[str]


class ModelInfo(BaseModel):
    state: str
    best_model: str
    smape: float
    mae: float


# ── Helper ────────────────────────────────────────────────────────────────────
def _get_state_history(state: str) -> pd.DataFrame:
    _load_data()
    matched = _data[_data["State"].str.lower() == state.lower()]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")
    return matched.copy()


def _forecast_state(state: str) -> ForecastResponse:
    history = _get_state_history(state)
    canonical = history["State"].iloc[0]

    try:
        artifact = load_best_model_artifact(canonical)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail=f"No trained model found for '{canonical}'. Run training first."
        )

    fc_df = generate_forecast(canonical, history, _feat_cols, artifact)

    return ForecastResponse(
        state=canonical,
        generated_at=datetime.utcnow().isoformat() + "Z",
        best_model=artifact["model_name"],
        forecast_weeks=len(fc_df),
        forecasts=[
            ForecastPoint(
                date=str(row["Date"].date()),
                forecast=float(row["forecast"]),
                model_used=row["model_used"],
            )
            for _, row in fc_df.iterrows()
        ],
    )


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health_check():
    return {
        "status": "ok",
        "service": "Sales Forecasting API",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/states", tags=["Data"], response_model=List[str])
def list_states():
    """Return all states available in the dataset."""
    _load_data()
    return sorted(_data["State"].unique().tolist())


@app.get("/leaderboard", tags=["Models"])
def get_leaderboard():
    """Return the model comparison leaderboard (best model per state)."""
    try:
        lb = load_leaderboard()
        return lb.fillna(0).to_dict(orient="records")
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Leaderboard not found. Run training first.")


@app.get("/model/{state}", tags=["Models"], response_model=ModelInfo)
def get_model_info(state: str):
    """Return best model info for a given state."""
    try:
        lb = load_leaderboard()
        row = lb[lb["state"].str.lower() == state.lower()]
        if row.empty:
            raise HTTPException(status_code=404, detail=f"State '{state}' not in leaderboard.")
        r = row.iloc[0]
        return ModelInfo(
            state=r["state"],
            best_model=r["best_model"],
            smape=float(r["smape"]),
            mae=float(r["mae"]),
        )
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Leaderboard not found. Run training first.")


@app.get("/forecast/{state}", tags=["Forecast"], response_model=ForecastResponse)
def forecast_state(state: str):
    """
    Generate 8-week sales forecast for the given state using the best model.
    Example: GET /forecast/California
    """
    return _forecast_state(state)


@app.post("/forecast/batch", tags=["Forecast"])
def forecast_batch(request: BatchRequest):
    """
    Batch forecast for multiple states.
    POST /forecast/batch   body: {"states": ["California", "Texas"]}
    """
    results = {}
    errors = {}
    for state in request.states:
        try:
            results[state] = _forecast_state(state).dict()
        except HTTPException as e:
            errors[state] = e.detail
        except Exception as e:
            errors[state] = str(e)
    return {"results": results, "errors": errors}


@app.get("/history/{state}", tags=["Data"])
def get_history(
    state: str,
    weeks: int = Query(default=52, ge=1, le=260, description="Number of recent weeks to return"),
):
    """Return the last N weeks of historical data for a state."""
    history = _get_state_history(state)
    history = history.sort_values("Date").tail(weeks)
    return {
        "state": history["State"].iloc[0],
        "weeks": len(history),
        "data": [
            {"date": str(row["Date"].date()), "total": float(row["Total"])}
            for _, row in history.iterrows()
        ],
    }


@app.get("/summary", tags=["Data"])
def get_summary():
    """Dataset summary statistics."""
    _load_data()
    states = _data["State"].unique().tolist()
    return {
        "total_states": len(states),
        "date_range": {
            "start": str(_data["Date"].min().date()),
            "end": str(_data["Date"].max().date()),
        },
        "total_weeks_per_state": int(_data.groupby("State").size().median()),
        "total_records": len(_data),
    }


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)
