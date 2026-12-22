"""Central configuration.

Feature lists live here so training and serving read from a single source of
truth. This is the main defence against train/serve skew: if a feature is
renamed, both sides break loudly instead of one side silently drifting.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
RAW_DATA_PATH = DATA_DIR / "raw.csv"

MODEL_VERSION = "0.1.0"
TARGET = "length_of_stay_days"

NUMERIC_FEATURES = [
    "age",
    "num_prior_admissions",
    "num_comorbidities",
    "severity_score",
    "num_lab_tests",
]

CATEGORICAL_FEATURES = [
    "admission_type",
    "service_line",
    "insurance_type",
]

BOOLEAN_FEATURES = [
    "admitted_via_ed",
    "had_surgery",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

# Allowed categories. Unseen values are tolerated at inference time by the
# encoder, but the API validates against these so callers get a clear 422
# rather than a silently degraded prediction.
CATEGORY_LEVELS = {
    "admission_type": ["Emergency", "Urgent", "Elective"],
    "service_line": [
        "Medicine",
        "Surgery",
        "Cardiology",
        "Neurology",
        "Orthopedics",
        "Oncology",
    ],
    "insurance_type": ["Medicare", "Medicaid", "Private", "Self-pay"],
}

# Quantiles used for the prediction interval.
LOWER_QUANTILE = 0.1
UPPER_QUANTILE = 0.9

RANDOM_STATE = 42
TEST_SIZE = 0.2
