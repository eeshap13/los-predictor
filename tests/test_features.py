import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.config import FEATURE_COLUMNS, TARGET
from src.data import generate_synthetic_cohort
from src.features import build_model, build_preprocessor


@pytest.fixture(scope="module")
def cohort():
    return generate_synthetic_cohort(n=600, seed=7)


def test_preprocessor_handles_missing_numerics(cohort):
    """Median imputation should absorb NaNs rather than propagating them."""
    frame = cohort[FEATURE_COLUMNS].copy()
    frame.loc[frame.index[:50], "severity_score"] = np.nan

    transformed = build_preprocessor().fit_transform(frame)

    assert not np.isnan(transformed).any()


def test_preprocessor_tolerates_unseen_category(cohort):
    """A category absent from training must not raise at transform time.

    This is what handle_unknown='ignore' buys. Without it, a new service line
    appearing in production takes the endpoint down.
    """
    train = cohort[FEATURE_COLUMNS]
    preprocessor = build_preprocessor().fit(train)

    unseen = train.iloc[[0]].copy()
    unseen["service_line"] = "Hyperbaric Medicine"

    transformed = preprocessor.transform(unseen)

    assert transformed.shape[1] == preprocessor.transform(train.iloc[[0]]).shape[1]
    assert not np.isnan(transformed).any()


def test_boolean_columns_survive_preprocessing(cohort):
    """Booleans are cast before imputation; regression test for a real bug.

    SimpleImputer rejects bool dtype outright, so the cast step in the boolean
    branch is load-bearing.
    """
    frame = cohort[FEATURE_COLUMNS].copy()
    assert frame["had_surgery"].dtype == bool

    transformed = build_preprocessor().fit_transform(frame)

    assert np.isfinite(transformed).all()


def test_log_target_predictions_are_positive(cohort):
    """Fitting in log space should make negative day counts impossible."""
    X = cohort[FEATURE_COLUMNS]
    y = cohort[TARGET]

    model = build_model(Ridge(alpha=1.0), log_target=True).fit(X, y)

    assert (model.predict(X) > 0).all()


def test_pipeline_is_column_order_invariant(cohort):
    """Reordered input columns must not change predictions.

    The ColumnTransformer selects by name, so a caller shuffling their JSON
    keys should be harmless. Worth pinning, because selecting by position
    instead would silently produce garbage.
    """
    X = cohort[FEATURE_COLUMNS]
    y = cohort[TARGET]
    model = build_model(Ridge(alpha=1.0)).fit(X, y)

    shuffled = X[list(reversed(FEATURE_COLUMNS))]

    np.testing.assert_allclose(model.predict(X), model.predict(shuffled))


def test_single_row_inference_matches_batch(cohort):
    """Scoring one row must equal scoring it inside a batch.

    Guards against any stateful or batch-dependent transformation sneaking in,
    which would make the API disagree with offline evaluation.
    """
    X = cohort[FEATURE_COLUMNS]
    y = cohort[TARGET]
    model = build_model(Ridge(alpha=1.0)).fit(X, y)

    batch = model.predict(X.iloc[:20])
    singles = np.array([model.predict(X.iloc[[i]])[0] for i in range(20)])

    np.testing.assert_allclose(batch, singles, rtol=1e-9)


def test_missing_required_column_raises(cohort):
    """Dropping a feature should fail loudly, not quietly."""
    X = cohort[FEATURE_COLUMNS]
    model = build_model(Ridge(alpha=1.0)).fit(X, cohort[TARGET])

    with pytest.raises((KeyError, ValueError)):
        model.predict(pd.DataFrame(X.drop(columns=["age"]).iloc[0]).T)
