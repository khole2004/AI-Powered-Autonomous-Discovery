"""Pydantic v2 data contracts shared across all five modules."""

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    field_validator,
)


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
    # Traceability only. Module 3's run_job.py reads `paper_id` (default: job_id) and
    # echoes it back; it is used in logs, never in file paths. Set from the first
    # supporting chunk's paper_id; left out of the Module 3 input when None.
    # Still to be confirmed by the Module 3 owner.
    paper_id: str | None = Field(default=None, min_length=1)
    # Module 3 collects per-run metrics only for job_type "ml_experiment" (or code that
    # defines run_experiment(seed)); `seeds` lists the runs. Both are left out of the
    # Module 3 input when None (Module 3 then uses its own defaults).
    job_type: str | None = Field(default=None, min_length=1)
    seeds: list[StrictInt] | None = Field(default=None, min_length=1)

    @field_validator("seeds")
    @classmethod
    def validate_unique_seeds(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return value


class ResourceUsage(BaseModel):
    """Sandbox resource figures reported by Module 3, copied as given (never computed here).

    `peak_cpu_percent` is not capped at 100: on more than one core it can exceed it.
    Unknown keys are kept.
    """

    model_config = ConfigDict(extra="allow")

    peak_memory_bytes: Annotated[StrictInt, Field(ge=0)] | None = None
    peak_cpu_percent: Annotated[StrictFloat | StrictInt, Field(ge=0)] | None = None
    resource_monitoring_available: StrictBool | None = None


class ExecutionResult(BaseModel):
    """Experiment output returned by Module 3's sandbox to Modules 1 and 4.

    Matches Module 3's real `execution_result.json` (j-005, 2026-12-15): `metrics`
    holds per-metric value lists plus Module 3's own structures (`summary`, `runs`,
    `total_runs`, ...), so its values are not restricted to lists of floats. Read a
    metric's values with `adapters.metric_values`. Fields not listed here are kept
    (`extra="allow"`) so the result can be passed on to Module 4 unchanged; convert
    back with `adapters.execution_result_to_module3_dict`.

    `partial` is accepted but not reviewable yet: Module 4's STATUS_MAP has no
    `partial`, so the workflow treats it like a failed run (bounded retry).
    """

    model_config = ConfigDict(extra="allow")

    job_id: str = Field(..., min_length=1)
    status: Literal["success", "partial", "error", "timeout"]
    stdout: str = ""
    stderr: str = ""
    # None is a real Module 3 value (e.g. sandbox timeout, or no experiment run finished);
    # it is kept as given, never replaced by a made-up code.
    exit_code: int | None
    duration_s: float = Field(..., ge=0.0)
    attempts: int = Field(default=1, ge=1)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    paper_id: str | None = None
    hypothesis_id: str | None = None
    total_reward: float | None = None
    resource_usage: ResourceUsage | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)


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
    (connected through `adapters.make_module4_critic_fn`). Consumed today only by the
    orchestrator: `workflow.py` (routing, checkpoints) and the synthesize function.

    Three verdicts are kept apart:
    - `verdict` is the routing verdict (accept / reject / need_more_runs /
      review_failed) that the workflow acts on.
    - `module4_verdict` is Module 4's own verdict word, unchanged (e.g.
      `inconclusive`); `module4_outcome` is Module 4's outcome (e.g. `reviewed`).
    - The reporting verdict is `module4_verdict` when present, else `verdict`
      (see `reporting_verdict`).
    `review_failed` means the review itself could not be done (Module 4
    `invalid_input` / `internal_error`); it is not a statement about the hypothesis.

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
    verdict: Literal["accept", "reject", "need_more_runs", "review_failed"]
    explanation: str = Field(..., min_length=1)
    primary_target: str | None = None
    results: list[CriticEntryResult] = Field(default_factory=list)
    module4_verdict: str | None = None
    module4_outcome: str | None = None

    @property
    def reporting_verdict(self) -> str:
        """Verdict to show people: Module 4's own word when known, else the routing one."""
        return self.module4_verdict or self.verdict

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
