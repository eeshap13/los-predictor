"""FastAPI serving layer.

The model is loaded once at startup via the lifespan handler, not per request.
Loading inside the request path is a common and expensive mistake: joblib
deserialisation of a fitted pipeline takes long enough to dominate latency.

/health is deliberately cheap so a container orchestrator can poll it. It
reports degraded rather than failing outright when the artifact is missing, so
the difference between "container is dead" and "model was never trained" stays
visible.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import (
    FEATURE_COLUMNS,
    LOWER_QUANTILE,
    MODEL_PATH,
    MODEL_VERSION,
    PROJECT_ROOT,
    UPPER_QUANTILE,
)
from src.schema import (
    Admission,
    BatchPrediction,
    BatchRequest,
    HealthResponse,
    Prediction,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

STATE: dict = {"bundle": None}
NOMINAL_COVERAGE = UPPER_QUANTILE - LOWER_QUANTILE


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        STATE["bundle"] = joblib.load(MODEL_PATH)
        meta = STATE["bundle"]["metadata"]
        logger.info(
            "Loaded model v%s (%s), trained %s",
            meta["model_version"],
            meta["selected_model"],
            meta["trained_at"],
        )
    else:
        logger.error("No artifact at %s. Run `make train` first.", MODEL_PATH)
    yield
    STATE["bundle"] = None


app = FastAPI(
    title="Hospital Length-of-Stay Predictor",
    description=(
        "Predicts inpatient length of stay as a calibrated range. "
        "Demonstration project, not a clinical decision-support tool."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)

STATIC_DIR = PROJECT_ROOT / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s -> %d in %.1fms",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.1f}"
    return response


def _require_bundle() -> dict:
    bundle = STATE["bundle"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run training and restart the service.",
        )
    return bundle


def _predict_frame(frame: pd.DataFrame) -> list[Prediction]:
    bundle = _require_bundle()
    point = bundle["point"].predict(frame)
    lower = bundle["lower"].predict(frame)
    upper = bundle["upper"].predict(frame)

    results = []
    for raw_p, raw_lo, raw_hi in zip(point, lower, upper, strict=True):
        # Quantile models are fitted independently, so nothing guarantees
        # lower <= point <= upper for a given input. Crossing quantiles are a
        # known artifact of that approach and are repaired here rather than
        # shipped to the caller. The point estimate is authoritative; the
        # bounds widen around it if they crossed.
        p = max(float(raw_p), 0.1)
        lo = min(float(raw_lo), float(raw_hi), p)
        hi = max(float(raw_lo), float(raw_hi), p)

        results.append(
            Prediction(
                predicted_days=round(p, 2),
                lower_days=round(max(lo, 0.1), 2),
                upper_days=round(hi, 2),
                interval_coverage=NOMINAL_COVERAGE,
                model_version=bundle["metadata"]["model_version"],
            )
        )
    return results


@app.get("/", include_in_schema=False)
async def index():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return JSONResponse({"message": "See /docs for the API reference."})


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    bundle = STATE["bundle"]
    if bundle is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=bundle["metadata"]["model_version"],
    )


@app.get("/model-info", tags=["ops"])
async def model_info():
    """Full model card: metrics, provenance, and feature importance."""
    return _require_bundle()["metadata"]


@app.post("/predict", response_model=Prediction, tags=["inference"])
async def predict(admission: Admission):
    frame = pd.DataFrame([admission.model_dump()])[FEATURE_COLUMNS]
    return _predict_frame(frame)[0]


@app.post("/predict/batch", response_model=BatchPrediction, tags=["inference"])
async def predict_batch(request: BatchRequest):
    frame = pd.DataFrame([a.model_dump() for a in request.admissions])[FEATURE_COLUMNS]
    predictions = _predict_frame(frame)
    return BatchPrediction(predictions=predictions, count=len(predictions))
