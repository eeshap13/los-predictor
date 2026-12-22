"""Train the length-of-stay model and write a versioned artifact.

Design notes worth knowing before reading the code:

1. Model selection is automatic. A ridge regression and a gradient boosting
   model are both cross-validated, and whichever wins on CV MAE is the one
   that ships. Hardcoding the fancier model and reporting only its metrics is
   how projects end up shipping complexity that does not pay for itself. On
   the bundled synthetic data the linear model usually wins, because the
   synthetic generator is log-linear by construction. On real admissions data,
   with genuine interactions, the boosted model normally takes over. Both
   outcomes are correct behaviour.

2. Predictions are intervals, not points. LOS is right-skewed and individually
   hard to pin down, so the API returns a range from a pair of quantile
   models. Realised coverage is measured on held-out data and recorded, so the
   interval is a checked claim rather than a decoration.

3. The target is modelled in log space. See src/features.build_model.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src.config import (
    ARTIFACT_DIR,
    FEATURE_COLUMNS,
    LOWER_QUANTILE,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    UPPER_QUANTILE,
)
from src.data import load_dataset
from src.features import build_model

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def interval_coverage(y_true, lower, upper) -> float:
    """Share of actual values landing inside the predicted interval."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def candidate_models() -> dict:
    return {
        "ridge": build_model(Ridge(alpha=1.0)),
        "gradient_boosting": build_model(
            HistGradientBoostingRegressor(
                max_iter=400,
                learning_rate=0.06,
                max_depth=6,
                min_samples_leaf=25,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=RANDOM_STATE,
            )
        ),
    }


def train(cv_folds: int = 5, importance_repeats: int = 5) -> dict:
    frame, is_synthetic = load_dataset()
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    logger.info("Train rows: %d | Test rows: %d", len(X_train), len(X_test))

    # --- model selection on cross-validated MAE -----------------------------
    splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    selection = {}
    for label, model in candidate_models().items():
        scores = -cross_val_score(
            model, X_train, y_train, cv=splitter, scoring="neg_mean_absolute_error"
        )
        selection[label] = {
            "cv_mae_mean": float(scores.mean()),
            "cv_mae_std": float(scores.std()),
        }
        logger.info("CV MAE %-18s %.4f (+/- %.4f)", label, scores.mean(), scores.std())

    best_label = min(selection, key=lambda k: selection[k]["cv_mae_mean"])
    runner_up = max(selection, key=lambda k: selection[k]["cv_mae_mean"])
    margin = (
        (selection[runner_up]["cv_mae_mean"] - selection[best_label]["cv_mae_mean"])
        / selection[runner_up]["cv_mae_mean"]
        * 100
    )
    logger.info(
        "Selected: %s (%.2f%% better CV MAE than %s)", best_label, margin, runner_up
    )

    point = candidate_models()[best_label]
    point.fit(X_train, y_train)
    point_metrics = evaluate(y_test, point.predict(X_test))
    logger.info("Held-out test metrics: %s", point_metrics)

    # --- quantile models for the interval -----------------------------------
    # Always gradient boosting here regardless of the point model: the interval
    # describes conditional spread, and quantile boosting is the practical tool
    # for that. sklearn's linear QuantileRegressor does not scale comfortably
    # to this many rows.
    quantiles = {}
    for label, q in [("lower", LOWER_QUANTILE), ("upper", UPPER_QUANTILE)]:
        model = build_model(
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=300,
                learning_rate=0.06,
                max_depth=6,
                min_samples_leaf=25,
                random_state=RANDOM_STATE,
            )
        )
        model.fit(X_train, y_train)
        quantiles[label] = model
        logger.info("Fitted %s quantile model (q=%.2f)", label, q)

    lower_pred = quantiles["lower"].predict(X_test)
    upper_pred = quantiles["upper"].predict(X_test)
    coverage = interval_coverage(y_test.to_numpy(), lower_pred, upper_pred)
    nominal = UPPER_QUANTILE - LOWER_QUANTILE
    logger.info("Interval coverage: %.3f (nominal %.2f)", coverage, nominal)

    # --- permutation importance ---------------------------------------------
    # Computed on held-out data, not training data, and against the raw input
    # columns rather than the one-hot expansion, so each importance maps to a
    # field a clinician would recognise.
    perm = permutation_importance(
        point,
        X_test,
        y_test,
        n_repeats=importance_repeats,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    importance = sorted(
        (
            {
                "feature": name,
                "mae_increase_when_shuffled": round(float(m), 4),
                "std": round(float(s), 4),
            }
            for name, m, s in zip(
                FEATURE_COLUMNS, perm.importances_mean, perm.importances_std
            )
        ),
        key=lambda d: d["mae_increase_when_shuffled"],
        reverse=True,
    )
    logger.info("Top features: %s", [d["feature"] for d in importance[:4]])

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "selected_model": best_label,
        "model_selection": selection,
        "selection_margin_pct": round(margin, 2),
        "data_is_synthetic": is_synthetic,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "target": TARGET,
        "target_units": "days",
        "metrics": {
            "test": point_metrics,
            "interval": {
                "lower_quantile": LOWER_QUANTILE,
                "upper_quantile": UPPER_QUANTILE,
                "nominal_coverage": nominal,
                "realised_coverage": round(coverage, 4),
            },
        },
        "permutation_importance": importance,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "point": point,
            "lower": quantiles["lower"],
            "upper": quantiles["upper"],
            "metadata": metadata,
        },
        MODEL_PATH,
    )
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))
    logger.info("Wrote %s", MODEL_PATH)

    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LOS model.")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--importance-repeats", type=int, default=5)
    args = parser.parse_args()
    train(cv_folds=args.cv_folds, importance_repeats=args.importance_repeats)
