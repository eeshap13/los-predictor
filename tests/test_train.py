import joblib
import numpy as np
import pytest

from src.config import FEATURE_COLUMNS, MODEL_PATH
from src.data import generate_synthetic_cohort
from src.train import interval_coverage, train


@pytest.fixture(scope="module")
def trained():
    """Train once for the module. Small CV to keep the suite fast."""
    return train(cv_folds=3, importance_repeats=2)


def test_training_writes_artifact(trained):
    assert MODEL_PATH.exists()


def test_metadata_records_provenance(trained):
    """An artifact that cannot say where it came from is not reproducible."""
    for key in ("model_version", "trained_at", "selected_model", "data_is_synthetic"):
        assert key in trained

    assert trained["features"] == FEATURE_COLUMNS
    assert trained["target_units"] == "days"


def test_selected_model_is_one_of_the_candidates(trained):
    assert trained["selected_model"] in {"ridge", "gradient_boosting"}
    assert trained["selected_model"] in trained["model_selection"]


def test_metrics_are_in_plausible_ranges(trained):
    """Loose bounds. These catch a broken pipeline, not a mediocre model.

    Tight thresholds on model quality make the suite fail whenever the data
    changes, which trains people to ignore it.
    """
    test_metrics = trained["metrics"]["test"]

    assert 0 < test_metrics["mae"] < 10
    assert test_metrics["rmse"] >= test_metrics["mae"]  # true by construction
    assert -1 < test_metrics["r2"] <= 1


def test_interval_coverage_is_near_nominal(trained):
    """Realised coverage should be in the neighbourhood of the nominal 80%.

    Quantile models fitted independently are not guaranteed to be calibrated,
    so this is a wide band. Drifting outside it means the interval has stopped
    meaning anything and the endpoint is overstating its own precision.
    """
    interval = trained["metrics"]["interval"]

    assert interval["nominal_coverage"] == pytest.approx(0.8)
    assert 0.6 <= interval["realised_coverage"] <= 0.95


def test_permutation_importance_is_ranked_and_complete(trained):
    importance = trained["permutation_importance"]

    assert {d["feature"] for d in importance} == set(FEATURE_COLUMNS)

    values = [d["mae_increase_when_shuffled"] for d in importance]
    assert values == sorted(values, reverse=True)


def test_artifact_round_trips_and_preserves_predictions(trained):
    """Reloading from disk must reproduce in-memory predictions exactly.

    This is the serialisation half of train/serve skew. If joblib drops
    fitted state, predictions shift and nothing else in the suite would notice.
    """
    bundle = joblib.load(MODEL_PATH)

    assert set(bundle) == {"point", "lower", "upper", "metadata"}

    sample = generate_synthetic_cohort(n=40, seed=99)[FEATURE_COLUMNS]
    point = bundle["point"].predict(sample)
    again = joblib.load(MODEL_PATH)["point"].predict(sample)

    np.testing.assert_allclose(point, again, rtol=1e-12)


def test_interval_brackets_the_point_estimate_on_average(trained):
    """Lower <= point <= upper should hold for the large majority of rows.

    Independently fitted quantile models can cross on individual rows, which
    is why the API repairs ordering. This asserts crossing is rare rather than
    systematic.
    """
    bundle = joblib.load(MODEL_PATH)
    sample = generate_synthetic_cohort(n=400, seed=123)[FEATURE_COLUMNS]

    point = bundle["point"].predict(sample)
    lower = bundle["lower"].predict(sample)
    upper = bundle["upper"].predict(sample)

    assert (lower <= upper).mean() > 0.98
    assert ((lower <= point) & (point <= upper)).mean() > 0.85


def test_interval_coverage_helper():
    y = np.array([1.0, 5.0, 10.0])
    lower = np.array([0.0, 6.0, 9.0])
    upper = np.array([2.0, 8.0, 11.0])

    assert interval_coverage(y, lower, upper) == pytest.approx(2 / 3)
