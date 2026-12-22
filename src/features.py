"""Feature preprocessing.

The preprocessor is deliberately built as a scikit-learn ColumnTransformer and
then composed into the same Pipeline object as the estimator. That single
object is what gets serialised, so the exact transformations fitted at training
time are the ones applied at inference time. Serialising a bare estimator and
re-deriving the preprocessing in the API is the classic source of train/serve
skew, and this layout makes that mistake impossible.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def to_float(frame):
    """Cast to float so boolean columns are accepted by SimpleImputer.

    Defined at module level rather than as a lambda because the whole pipeline
    is serialised with joblib, and lambdas are not picklable.
    """
    return frame.astype("float64")


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown='ignore' means a category never seen in training
            # encodes to all zeros rather than raising. The API validates
            # categories separately so unknown values surface as a 422.
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    boolean = Pipeline(
        [
            ("cast", FunctionTransformer(to_float, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("boolean", boolean, BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model(estimator, log_target: bool = True) -> Pipeline:
    """Compose preprocessing and estimator into one serialisable object.

    When `log_target` is set, the estimator is wrapped so it learns against
    log1p(LOS) and predictions are mapped back with expm1. Length of stay is
    strictly positive and right-skewed, so fitting on the raw scale lets a
    handful of very long stays dominate the loss. Fitting in log space also
    guarantees non-negative predictions without clipping.

    This is valid for the quantile models too: quantiles are preserved under
    any monotonic transform, so the 10th percentile of log1p(LOS) maps exactly
    onto the 10th percentile of LOS. Means do not have that property, which is
    why a log-scale mean model is mildly biased low on the raw scale - an
    acceptable trade here given MAE is the headline metric, and the reason the
    baseline comparison is kept in the training log.
    """
    if log_target:
        estimator = TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1
        )
    return Pipeline([("preprocess", build_preprocessor()), ("estimator", estimator)])
