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


PValueOperator = Literal["=", "<", "<=", ">", ">="]


class CriticEntryResult(BaseModel):
    """One Module 4 report entry (a metric or a comparison), kept as Module 4 reported it.

    Values are copied, never computed here, and are not range-checked: Module 4 may
    report an out-of-range value precisely because its checks flagged it.
    """

    target: str = Field(..., min_length=1)
    kind: str = Field(..., min_length=1)
    name: str | None = None
    test: str | None = None
    p_value: float | None = None
    p_value_operator: PValueOperator = "="
    p_value_source: Literal["recomputed", "reported"] | None = None
    reported_p_value: float | None = None
    reported_p_value_operator: PValueOperator | None = None
    ci_estimate: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    ci_level: float | None = None
    effect_size: float | None = None
    effect_size_measure: str | None = None
    verdict: str | None = None


class CriticReport(BaseModel):
    """Statistical critic result used inside the orchestrator (Module 1).

    Produced by `adapters.default_mock_critic`, or by
    `adapters.map_module4_report_to_critic_report` from Module 4's CriticAgent output
    (that mapper is not yet connected to the workflow). Consumed today only by Module 1:
    `workflow.py` (routing on `verdict`, checkpoints) and the synthesize function.

    Module 5 does not use this class. It currently reads Module 4's own JSON critic
    report through the `module5-handoff-v1` handoff file.

    The top-level fields describe one primary result (`primary_target`). `ci_95` is
    filled only when the reported interval level is exactly 0.95; every entry, with
    its own interval level and p-value operator, is kept in `results`.
    """

    job_id: str = Field(..., min_length=1)
    test: str = Field(..., min_length=1)
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    p_value_operator: PValueOperator = "="
    ci_95: tuple[float, float] | None = None
    effect_size: float | None = None
    verdict: Literal["accept", "reject", "need_more_runs"]
    explanation: str = Field(..., min_length=1)
    primary_target: str | None = None
    results: list[CriticEntryResult] = Field(default_factory=list)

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
