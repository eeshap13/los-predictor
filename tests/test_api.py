import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import FEATURE_COLUMNS, MODEL_PATH
from src.train import train

VALID = {
    "age": 71,
    "num_prior_admissions": 2,
    "num_comorbidities": 4,
    "severity_score": 6.2,
    "num_lab_tests": 18,
    "admission_type": "Emergency",
    "service_line": "Cardiology",
    "insurance_type": "Medicare",
    "admitted_via_ed": True,
    "had_surgery": False,
}


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        train(cv_folds=3, importance_repeats=2)

    from src.api import app

    # TestClient as a context manager runs the lifespan handler, which is what
    # loads the model. Without the `with`, startup never fires and every
    # request returns 503.
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"]


def test_model_info_exposes_the_model_card(client):
    body = client.get("/model-info").json()

    assert body["features"] == FEATURE_COLUMNS
    assert "metrics" in body
    assert "permutation_importance" in body
    # Provenance must be honest about synthetic data.
    assert isinstance(body["data_is_synthetic"], bool)


def test_predict_returns_ordered_interval(client):
    response = client.post("/predict", json=VALID)

    assert response.status_code == 200
    body = response.json()
    assert body["lower_days"] <= body["predicted_days"] <= body["upper_days"]
    assert body["predicted_days"] > 0
    assert body["interval_coverage"] == pytest.approx(0.8)


def test_predict_matches_offline_pipeline(client):
    """The endpoint must agree with direct pipeline inference.

    This is the test that matters most in this file. If serving and offline
    evaluation ever disagree, every metric in the README becomes a claim about
    a model that is not the one answering requests.
    """
    api_value = client.post("/predict", json=VALID).json()["predicted_days"]

    bundle = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([VALID])[FEATURE_COLUMNS]
    offline = float(bundle["point"].predict(frame)[0])

    assert api_value == pytest.approx(round(max(offline, 0.1), 2), abs=1e-9)


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("age", 300),
        ("age", -4),
        ("severity_score", 99),
        ("num_comorbidities", -1),
        ("admission_type", "Walk-in"),
        ("service_line", "Hyperbaric Medicine"),
        ("insurance_type", "Crypto"),
    ],
)
def test_out_of_range_input_is_rejected(client, field, bad_value):
    """Nonsense input should 422 at the edge, not produce a confident number."""
    payload = {**VALID, field: bad_value}

    assert client.post("/predict", json=payload).status_code == 422


def test_missing_required_field_is_rejected(client):
    payload = {k: v for k, v in VALID.items() if k != "severity_score"}

    assert client.post("/predict", json=payload).status_code == 422


def test_optional_fields_use_defaults(client):
    """Only age, severity, admission_type and service_line are mandatory."""
    minimal = {
        "age": 55,
        "severity_score": 3.0,
        "admission_type": "Elective",
        "service_line": "Orthopedics",
    }

    assert client.post("/predict", json=minimal).status_code == 200


def test_batch_prediction_matches_individual_calls(client):
    payload = {"admissions": [VALID, {**VALID, "age": 34, "severity_score": 1.5}]}

    body = client.post("/predict/batch", json=payload).json()

    assert body["count"] == 2
    singles = [
        client.post("/predict", json=a).json()["predicted_days"]
        for a in payload["admissions"]
    ]
    assert [p["predicted_days"] for p in body["predictions"]] == singles


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"admissions": []}).status_code == 422


def test_response_time_header_is_present(client):
    """Latency instrumentation should be on by default, not opt-in."""
    response = client.get("/health")

    assert float(response.headers["X-Response-Time-Ms"]) >= 0


def test_root_serves_the_demo_page(client):
    response = client.get("/")

    assert response.status_code == 200
