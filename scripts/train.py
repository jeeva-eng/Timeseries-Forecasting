"""
scripts/train.py
End-to-end training pipeline:
  1. Load & preprocess data
  2. Build features
  3. Train all 4 models per state
  4. Select best model per state
  5. Save artifacts + leaderboard
Run: python scripts/train.py
"""

import os
import sys
import logging
import time

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing import get_clean_weekly_data
from src.feature_engineering import build_features, get_feature_columns
from src.train_models import train_for_state, save_model_artifact
from src.model_selection import (
    select_best_model,
    build_leaderboard,
    save_leaderboard,
    save_best_model_artifacts,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

STATE_COL = "State"


def run_training(states_to_train: list = None):
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Starting End-to-End Forecasting Training Pipeline")
    logger.info("=" * 60)

    # Step 1: Preprocess
    logger.info("\n[1/4] Loading and preprocessing data...")
    data = get_clean_weekly_data()

    # Step 2: Feature engineering
    logger.info("\n[2/4] Building features...")
    data = build_features(data)
    feat_cols = get_feature_columns()
    logger.info(f"Feature columns ({len(feat_cols)}): {feat_cols}")

    # Step 3: Train per state
    logger.info("\n[3/4] Training models per state...")
    states = states_to_train or sorted(data[STATE_COL].unique())
    logger.info(f"Total states to train: {len(states)}")

    all_results = {}
    for i, state in enumerate(states, 1):
        logger.info(f"\n--- [{i}/{len(states)}] {state} ---")
        state_df = data[data[STATE_COL] == state].copy()
        results = train_for_state(state, state_df, feat_cols)

        if not results:
            logger.warning(f"Skipped {state} — no models trained.")
            continue

        # Save each model artifact
        for model_name, artifact in results.items():
            save_model_artifact(state, model_name, artifact)

        # Select and save best
        best_name = select_best_model(results)
        logger.info(f"  ✓ Best model for {state}: {best_name} (SMAPE={results[best_name]['smape']:.2f}%)")
        save_best_model_artifacts(state, best_name, results[best_name])

        all_results[state] = results

    # Step 4: Build and save leaderboard
    logger.info("\n[4/4] Building leaderboard...")
    leaderboard = build_leaderboard(all_results)
    save_leaderboard(leaderboard)

    elapsed = time.time() - t0
    logger.info("\n" + "=" * 60)
    logger.info(f"Training complete in {elapsed / 60:.1f} minutes.")
    logger.info(f"States trained: {len(all_results)}")
    logger.info("\nBest model distribution:")
    logger.info(leaderboard["best_model"].value_counts().to_string())
    logger.info(f"\nOverall median SMAPE: {leaderboard['smape'].median():.2f}%")
    logger.info("=" * 60)

    return leaderboard


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train forecasting models")
    parser.add_argument(
        "--states", nargs="+", default=None,
        help="Specific states to train (default: all)"
    )
    args = parser.parse_args()

    lb = run_training(states_to_train=args.states)
    print("\n=== LEADERBOARD ===")
    print(lb.to_string(index=False))
