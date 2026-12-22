"""Data loading.

Real patient data cannot be committed to a public repository, so this module
prefers `data/raw.csv` if it exists and otherwise generates a synthetic cohort
with a similar shape. Everything downstream is identical either way.

The synthetic generator is NOT a claim about real clinical effect sizes. It
exists so the pipeline is runnable and testable by anyone who clones the repo.
Any metric produced from synthetic data is reported as such.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (
    CATEGORY_LEVELS,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
)

logger = logging.getLogger(__name__)


def generate_synthetic_cohort(n: int = 12_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a synthetic admissions cohort.

    Length of stay is right-skewed (most stays are short, a long tail runs to
    several weeks), which is the defining property of real LOS distributions
    and the reason MAE is reported alongside RMSE.
    """
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(62, 18, n), 18, 98).round().astype(int)
    severity = np.clip(rng.gamma(2.2, 1.3, n), 0, 10).round(2)
    comorbidities = rng.poisson(np.clip(severity * 0.55, 0.2, None)).clip(0, 18)
    prior_admissions = rng.poisson(1.1 + comorbidities * 0.18).clip(0, 40)

    admission_type = rng.choice(
        CATEGORY_LEVELS["admission_type"], n, p=[0.55, 0.22, 0.23]
    )
    service_line = rng.choice(
        CATEGORY_LEVELS["service_line"], n, p=[0.30, 0.20, 0.16, 0.12, 0.13, 0.09]
    )
    insurance_type = rng.choice(
        CATEGORY_LEVELS["insurance_type"], n, p=[0.45, 0.18, 0.33, 0.04]
    )

    admitted_via_ed = (admission_type == "Emergency") | (
        rng.random(n) < 0.12
    )
    had_surgery = (
        (service_line == "Surgery") & (rng.random(n) < 0.88)
    ) | (rng.random(n) < 0.14)

    lab_tests = rng.poisson(8 + severity * 2.4 + comorbidities * 0.9).clip(1, None)

    # Log-linear model on the mean, then lognormal noise -> right-skewed target.
    log_mu = (
        0.42
        + 0.055 * severity
        + 0.041 * comorbidities
        + 0.0055 * (age - 60)
        + 0.30 * had_surgery
        + 0.18 * admitted_via_ed
        + 0.012 * prior_admissions
        + np.where(service_line == "Oncology", 0.26, 0.0)
        + np.where(service_line == "Neurology", 0.16, 0.0)
        + np.where(service_line == "Orthopedics", -0.10, 0.0)
        + np.where(admission_type == "Elective", -0.34, 0.0)
    )
    los = np.exp(log_mu + rng.normal(0, 0.52, n))
    los = np.clip(los, 0.5, 120).round(1)

    frame = pd.DataFrame(
        {
            "age": age,
            "num_prior_admissions": prior_admissions,
            "num_comorbidities": comorbidities,
            "severity_score": severity,
            "num_lab_tests": lab_tests,
            "admission_type": admission_type,
            "service_line": service_line,
            "insurance_type": insurance_type,
            "admitted_via_ed": admitted_via_ed,
            "had_surgery": had_surgery,
            TARGET: los,
        }
    )

    # Inject missingness. Real extracts always have holes, and the pipeline
    # needs to be exercised against them rather than assuming clean input.
    for col, rate in [("severity_score", 0.04), ("num_lab_tests", 0.02)]:
        mask = rng.random(n) < rate
        frame.loc[mask, col] = np.nan

    return frame


def load_dataset() -> tuple[pd.DataFrame, bool]:
    """Load the training frame.

    Returns the frame and a flag that is True when the data is synthetic, so
    the caller can record provenance in the model artifact.
    """
    if RAW_DATA_PATH.exists():
        frame = pd.read_csv(RAW_DATA_PATH)
        missing = set(FEATURE_COLUMNS + [TARGET]) - set(frame.columns)
        if missing:
            raise ValueError(
                f"{RAW_DATA_PATH} is missing required columns: {sorted(missing)}"
            )
        logger.info("Loaded %d rows from %s", len(frame), RAW_DATA_PATH)
        return frame[FEATURE_COLUMNS + [TARGET]], False

    logger.warning(
        "No data at %s - falling back to a synthetic cohort. "
        "Metrics from this run describe synthetic data only.",
        RAW_DATA_PATH,
    )
    return generate_synthetic_cohort(), True
