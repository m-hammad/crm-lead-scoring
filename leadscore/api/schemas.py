"""Request and response models. Requests reject unknown fields, so a client can't send a
tenant ID, and can't send the columns the leakage audit excluded (tags, lead quality, ...)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

YesNo = Literal["Yes", "No"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Band = Literal["hot", "warm", "cold"]


class LeadFeatures(BaseModel):
    """What is known about a lead when it arrives. Every field is optional."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "lead_origin": "Landing Page Submission",
                "lead_source": "Google",
                "do_not_email": "No",
                "total_visits": 5,
                "total_time_spent_on_website": 1200,
                "page_views_per_visit": 2.5,
                "current_occupation": "Working Professional",
                "what_matters_most": "Better Career Prospects",
                "specialization": "Finance Management",
                "city": "Mumbai",
            }
        },
    )

    lead_origin: Text | None = None
    lead_source: Text | None = None
    do_not_email: YesNo | None = None
    do_not_call: YesNo | None = None
    total_visits: float | None = Field(None, ge=0, le=10_000)
    total_time_spent_on_website: float | None = Field(None, ge=0, le=100_000)
    page_views_per_visit: float | None = Field(None, ge=0, le=1_000)
    country: Text | None = None
    specialization: Text | None = None
    how_did_you_hear: Text | None = None
    current_occupation: Text | None = None
    what_matters_most: Text | None = None
    search: YesNo | None = None
    magazine: YesNo | None = None
    newspaper_article: YesNo | None = None
    x_education_forums: YesNo | None = None
    newspaper: YesNo | None = None
    digital_advertisement: YesNo | None = None
    through_recommendations: YesNo | None = None
    receive_course_updates: YesNo | None = None
    supply_chain_updates: YesNo | None = None
    dm_content_updates: YesNo | None = None
    city: Text | None = None
    agree_pay_by_cheque: YesNo | None = None
    free_interview_guide: YesNo | None = None


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead: LeadFeatures
    external_id: Text | None = Field(
        None, description="Optional. If given, the lead is saved under this ID and linked."
    )


class LeadUpsert(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead: LeadFeatures
    display_name: Annotated[str, StringConstraints(max_length=200)] | None = None
    converted: Literal[0, 1] | None = Field(None, description="The outcome, once known.")


class Reason(BaseModel):
    feature: str
    label: str
    value: str | float | int | None
    direction: Literal["raises", "lowers"]
    contribution: float
    text: str


class ModelRef(BaseModel):
    scope: str
    version: str


class ScoreResponse(BaseModel):
    probability: float
    band: Band
    reasons: list[Reason]
    model: ModelRef
    latency_ms: float
    external_id: str | None = None


class PredictionOut(BaseModel):
    probability: float
    band: Band
    reasons: list[Reason]
    model: ModelRef
    latency_ms: float | None
    created_at: datetime


class LeadOut(BaseModel):
    external_id: str
    display_name: str | None
    attributes: dict
    converted: int | None
    latest_score: float | None
    latest_band: Band | None
    latest_model: str | None
    scored_at: datetime | None
    created_at: datetime


class LeadDetail(LeadOut):
    latest_prediction: PredictionOut | None


class LeadList(BaseModel):
    total: int
    limit: int
    offset: int
    band_counts: dict[str, int]
    items: list[LeadOut]


class BatchJobOut(BaseModel):
    id: int
    status: str
    total: int
    processed: int
    progress: float
    failed_leads: int
    chunks_total: int
    chunks_done: int
    chunks_failed: int
    retries: int
    runs: int
    model: ModelRef | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class TenantOut(BaseModel):
    slug: str
    name: str
    model_scope: str
    model_decision: dict | None


class ModelOut(BaseModel):
    scope: str
    version: str
    kind: str
    trained_at: str
    data_source: str
    calibrated: bool
    band_thresholds: dict[str, float]
    features: list[str]
    test_metrics: dict | None
    served_because: str | None


class AlertOut(BaseModel):
    id: int
    tenant: str | None
    kind: str
    severity: str
    message: str
    details: dict | None
    drift_run_id: int | None
    created_at: datetime


class DriftRunOut(BaseModel):
    id: int
    tenant: str
    model: ModelRef
    status: str
    n_reference: int
    n_current: int
    drift_share: float | None
    drifted_columns: list[str]
    has_report: bool
    summary: dict | None
    created_at: datetime


class PromotionOut(BaseModel):
    id: int
    scope: str
    action: str
    accepted: bool
    challenger_version: str | None
    champion_before: str | None
    champion_after: str | None
    reasons: list[str]
    metrics: dict | None
    note: str | None
    created_at: datetime
