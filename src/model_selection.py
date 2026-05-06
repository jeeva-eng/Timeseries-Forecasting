"""
model_selection.py
Automatically select the best model per state based on validation SMAPE.
"""

import os
import json
import logging
import pandas as pd
import joblib

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
LEADERBOARD_PATH = os.path.join(MODELS_DIR, "leaderboard.json")


def select_best_model(state_results: dict) -> str:
    """
    Given {model_name: {smape, mae, ...}}, return the name of the best model
    (lowest SMAPE, breaking ties with MAE).
    """
    if not state_results:
        return None
    ranked = sorted(
        state_results.items(),
        key=lambda kv: (kv[1].get("smape", 9999), kv[1].get("mae", 9999)),
    )
    return ranked[0][0]


def build_leaderboard(all_results: dict) -> pd.DataFrame:
    """
    all_results: {state: {model: {smape, mae, preds, model}}}
    Returns a DataFrame with one row per state showing best model & metrics.
    """
    rows = []
    for state, model_dict in all_results.items():
        best_name = select_best_model(model_dict)
        if best_name is None:
            continue
        best = model_dict[best_name]
        rows.append({
            "state": state,
            "best_model": best_name,
            "smape": round(best["smape"], 4),
            "mae": round(best["mae"], 2),
            # include all model SMAPEs for comparison
            **{f"{m}_smape": round(info.get("smape", 9999), 4) for m, info in model_dict.items()},
        })

    lb = pd.DataFrame(rows).sort_values("smape").reset_index(drop=True)
    return lb


def save_leaderboard(leaderboard: pd.DataFrame):
    os.makedirs(MODELS_DIR, exist_ok=True)
    leaderboard.to_csv(os.path.join(MODELS_DIR, "leaderboard.csv"), index=False)
    leaderboard.to_json(LEADERBOARD_PATH, orient="records", indent=2)
    logger.info(f"Leaderboard saved to {MODELS_DIR}/leaderboard.csv")


def load_leaderboard() -> pd.DataFrame:
    path = os.path.join(MODELS_DIR, "leaderboard.csv")
    if not os.path.exists(path):
        raise FileNotFoundError("Leaderboard not found — run training first.")
    return pd.read_csv(path)


def get_best_model_name_for_state(state: str) -> str:
    lb = load_leaderboard()
    row = lb[lb["state"].str.lower() == state.lower()]
    if row.empty:
        raise ValueError(f"State '{state}' not found in leaderboard.")
    return row.iloc[0]["best_model"]


def save_best_model_artifacts(state: str, model_name: str, artifact: dict):
    """Save the chosen best model artifact under a standard name."""
    safe = state.replace(" ", "_")
    path = os.path.join(MODELS_DIR, f"{safe}_best.pkl")
    joblib.dump({"model_name": model_name, **artifact}, path)
    logger.info(f"Best model for {state} ({model_name}) saved → {path}")
    return path


def load_best_model_artifact(state: str) -> dict:
    safe = state.replace(" ", "_")
    path = os.path.join(MODELS_DIR, f"{safe}_best.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No best model found for {state}. Run training first.")
    return joblib.load(path)


if __name__ == "__main__":
    lb = load_leaderboard()
    print(lb.to_string(index=False))
    print(f"\nOverall best model distribution:\n{lb['best_model'].value_counts()}")
