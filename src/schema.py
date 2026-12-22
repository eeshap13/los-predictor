"""Request and response schemas.

Validation lives here rather than inside the prediction function so that bad
input fails at the edge with a 422 and a readable message. A model will happily
return a confident number for a 300-year-old patient; the schema is what stops
that from reaching a caller.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.config import CATEGORY_LEVELS

AdmissionType = Literal["Emergency", "Urgent", "Elective"]
ServiceLine = Literal[
    "Medicine", "Surgery", "Cardiology", "Neurology", "Orthopedics", "Oncology"
]
InsuranceType = Literal["Medicare", "Medicaid", "Private", "Self-pay"]

# Guard against config and schema drifting apart. Literal types cannot be built
# from a dict at runtime in a way mypy understands, so they are written out
# above and checked against config here.
assert set(CATEGORY_LEVELS["admission_type"]) == set(AdmissionType.__args__)
assert set(CATEGORY_LEVELS["service_line"]) == set(ServiceLine.__args__)
assert set(CATEGORY_LEVELS["insurance_type"]) == set(InsuranceType.__args__)


class Admission(BaseModel):
    """One admission to score."""

    age: int = Field(..., ge=0, le=120, description="Patient age in years")
    num_prior_admissions: int = Field(
        0, ge=0, le=100, description="Inpatient admissions in the prior 12 months"
    )
    num_comorbidities: int = Field(
        0, ge=0, le=30, description="Count of documented comorbid conditions"
    )
    severity_score: float = Field(
        ..., ge=0, le=10, description="Acuity score at admission, 0 to 10"
    )
    num_lab_tests: int = Field(
        1, ge=0, le=500, description="Lab tests ordered in the first 24 hours"
    )
    admission_type: AdmissionType
    service_line: ServiceLine
    insurance_type: InsuranceType = "Private"
    admitted_via_ed: bool = Field(
        False, description="Whether the patient arrived through the emergency dept"
    )
    had_surgery: bool = Field(
        False, description="Whether a surgical procedure was performed"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }


class Prediction(BaseModel):
    predicted_days: float = Field(..., description="Point estimate in days")
    lower_days: float = Field(..., description="Lower bound of the interval")
    upper_days: float = Field(..., description="Upper bound of the interval")
    interval_coverage: float = Field(
        ..., description="Nominal coverage of the interval, e.g. 0.8"
    )
    model_version: str


class BatchRequest(BaseModel):
    admissions: list[Admission] = Field(..., min_length=1, max_length=500)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]
    count: int


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
