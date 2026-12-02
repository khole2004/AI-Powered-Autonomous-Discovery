"""Pydantic v2 data contracts shared across all five modules."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class RetrievedChunk(BaseModel):
    """Literature chunk returned by Module 2's RAG retriever."""

    chunk_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    source: Literal["arxiv", "pubmed", "chart_summary"]
    peer_reviewed: bool
    published: str = Field(..., min_length=4)
    text: str = Field(..., min_length=1)
    score: float = Field(..., ge=0.0, le=1.0)
    url: str = Field(..., min_length=1)


class Hypothesis(BaseModel):
    """Testable scientific hypothesis produced by Module 1."""

    hypothesis_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=5)
    rationale: str = Field(..., min_length=5)
    supporting_chunks: list[str] = Field(..., min_length=1)
    experiment_plan: str = Field(..., min_length=5)


class CodeJob(BaseModel):
    """Experiment execution request sent from Module 1 to Module 3."""

    job_id: str = Field(..., min_length=1)
    hypothesis_id: str = Field(..., min_length=1)
    code: str = Field(..., min_length=1)
    timeout_s: int = Field(default=120, ge=1, le=3600)
    requirements: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    """Experiment output returned by Module 3's sandbox to Modules 1 and 4."""

    job_id: str = Field(..., min_length=1)
    status: Literal["success", "error", "timeout"]
    stdout: str = ""
    stderr: str = ""
    exit_code: int
    duration_s: float = Field(..., ge=0.0)
    attempts: int = Field(default=1, ge=1)
    metrics: dict[str, list[float]] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)


class CriticReport(BaseModel):
    """Statistical evaluation returned by Module 4 to Modules 1 and 5."""

    job_id: str = Field(..., min_length=1)
    test: str = Field(..., min_length=1)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    ci_95: tuple[float, float] | None = None
    effect_size: float | None = None
    verdict: Literal["accept", "reject", "need_more_runs"]
    explanation: str = Field(..., min_length=1)

    @field_validator("ci_95")
    @classmethod
    def validate_ci_order(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and value[0] > value[1]:
            raise ValueError("ci_95 lower bound must be <= upper bound")
        return value


class LogEvent(BaseModel):
    """Structured telemetry event written per step to logs/run_<id>.jsonl."""

    event_id: str = Field(..., min_length=1)
    parent_id: str | None = None
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    agent: str = Field(..., min_length=1)
    action: str = Field(..., min_length=1)
    input_summary: str = ""
    output_summary: str = ""
    citations: list[str] = Field(default_factory=list)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    duration_s: float = Field(default=0.0, ge=0.0)
