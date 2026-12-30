"""Pluggable module adapters, mock providers, and Module 4 contract translation."""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from orchestrator.contracts import (
    CodeJob,
    CriticEntryResult,
    CriticReport,
    ExecutionResult,
    Hypothesis,
    RetrievedChunk,
)

RetrieverFn = Callable[[str, int, dict[str, Any] | None], list[RetrievedChunk]]
SandboxRunnerFn = Callable[[CodeJob], ExecutionResult]
CriticFn = Callable[[ExecutionResult, Hypothesis], CriticReport]
SynthesizerFn = Callable[[Hypothesis, ExecutionResult, CriticReport, list[str]], dict[str, Any]]
MemoryStoreFn = Callable[[str, dict[str, Any]], None]

_MODULE4_VERDICT_MAP: dict[str, str] = {
    "no_issues_detected": "accept",
    "issues_found": "reject",
    "concerns": "need_more_runs",
    "incomplete": "need_more_runs",
    "inconclusive": "need_more_runs",
}
# Module 4 outcomes meaning the review itself could not be done. They say nothing
# about the hypothesis, so they are never mapped to "reject".
_MODULE4_REVIEW_FAILED_OUTCOMES = frozenset({"invalid_input", "internal_error"})


def metric_values(result: ExecutionResult, name: str) -> list[float]:
    """The per-run values of one metric, e.g. metric_values(result, "accuracy").

    `ExecutionResult.metrics` also holds Module 3's own structures (`summary`, `runs`,
    `total_runs`, ...). Only a list made entirely of finite numbers (not bools) is
    returned; anything else gives []. Nothing is computed or filled in.
    """
    values = result.metrics.get(name)
    if not isinstance(values, list):
        return []
    numbers = [_finite_float(v) for v in values]
    if any(n is None for n in numbers):
        return []
    return [float(n) for n in numbers if n is not None]


def execution_result_from_module3(data: dict[str, Any] | str | Path) -> ExecutionResult:
    """Read Module 3's execution_result (a dict, or a path to its JSON file) unchanged.

    Every field is kept, including ones this contract does not name, so
    `execution_result_to_module3_dict` gives back the same structure.
    """
    if isinstance(data, str | Path):
        data = json.loads(Path(data).read_text(encoding="utf-8"))
    return ExecutionResult.model_validate(data)


def execution_result_to_module3_dict(result: ExecutionResult) -> dict[str, Any]:
    """The result in Module 3's own structure, ready to pass to Module 4.

    Only fields that were actually given are included, so defaults such as an
    empty `history` are not added (Module 4 rejects run lists that disagree).
    """
    return result.model_dump(mode="json", exclude_unset=True)


def code_job_to_module3_input(job: CodeJob) -> dict[str, Any]:
    """The job as Module 3's run_job.py input; `paper_id` is left out when unknown.

    Module 3 reads job_id, paper_id (default: job_id), hypothesis_id, timeout_s and
    code and ignores other keys. Passing paper_id still needs confirmation from the
    Module 3 owner.
    """
    return job.model_dump(mode="json", exclude_none=True)


def default_mock_retrieve(
    query: str,
    k: int = 5,
    filters: dict[str, Any] | None = None,
) -> list[RetrievedChunk]:
    """Deterministic mock retriever matching Module 2's retrieve() contract."""
    chunks = [
        RetrievedChunk(
            chunk_id="pubmed:39120411#c2",
            paper_id="pubmed:39120411",
            title="Adaptive Regularization in Low-Resource Scientific Benchmarks",
            source="pubmed",
            peer_reviewed=True,
            published="2026-09-14",
            text=(
                f"Experiments studying '{query}' demonstrate that label-smoothed "
                "regularization reduces overfitting across 10 random seeds when "
                "training sets contain fewer than 1,000 samples."
            ),
            score=0.91,
            url="https://pubmed.ncbi.nlm.nih.gov/39120411/",
        ),
        RetrievedChunk(
            chunk_id="arxiv:2610.01234#c7",
            paper_id="arxiv:2610.01234",
            title="Variance Analysis of Multi-Seed Validation Protocols",
            source="arxiv",
            peer_reviewed=False,
            published="2026-10-02",
            text=(
                f"Evaluating '{query}' on single seeds inflates false positives; "
                "multi-seed paired benchmarks reveal consistent gains in generalization."
            ),
            score=0.84,
            url="https://arxiv.org/abs/2610.01234",
        ),
    ]
    if filters and filters.get("peer_reviewed") is True:
        chunks = [chunk for chunk in chunks if chunk.peer_reviewed]
    return chunks[:k]


def default_mock_run_code(job: CodeJob) -> ExecutionResult:
    """Deterministic mock sandbox matching Module 3's run_code() contract."""
    return ExecutionResult(
        job_id=job.job_id,
        status="success",
        stdout="Seed evaluation complete: mean_a=0.846, mean_b=0.782",
        stderr="",
        exit_code=0,
        duration_s=1.25,
        attempts=1,
        metrics={
            "group_a": [0.84, 0.85, 0.86, 0.83, 0.85, 0.84, 0.86, 0.85],
            "group_b": [0.78, 0.79, 0.77, 0.78, 0.79, 0.78, 0.77, 0.79],
        },
        artifacts=[f"outputs/{job.job_id}/metrics.json", f"outputs/{job.job_id}/plot.png"],
    )


def _welch_stats(group_a: list[float], group_b: list[float]) -> tuple[float, float, float]:
    """Compute difference, approximate p-value, and Cohen's d using standard library math."""
    n_a, n_b = len(group_a), len(group_b)
    mean_a = sum(group_a) / n_a
    mean_b = sum(group_b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in group_a) / max(1, n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in group_b) / max(1, n_b - 1)
    se = math.sqrt((var_a / n_a) + (var_b / n_b)) or 1e-9
    t_stat = abs(mean_a - mean_b) / se
    # Normal survival approximation suitable for mock/fallback checks without SciPy
    p_value = max(0.0, min(1.0, math.erfc(t_stat / math.sqrt(2.0))))
    pooled_sd = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / max(1, n_a + n_b - 2)) or 1e-9
    effect_size = round((mean_a - mean_b) / pooled_sd, 4)
    return round(mean_a - mean_b, 4), round(p_value, 6), effect_size


def default_mock_critic(result: ExecutionResult, hypothesis: Hypothesis) -> CriticReport:
    """Deterministic statistical critic fallback implementing Section 4.5 contract."""
    if result.status != "success":
        return CriticReport(
            job_id=result.job_id,
            test="execution_gate",
            p_value=None,
            ci_95=None,
            effect_size=None,
            verdict="need_more_runs",
            explanation=f"Execution ended with status={result.status}; rerun required.",
        )

    group_a = metric_values(result, "group_a")
    group_b = metric_values(result, "group_b")
    if len(group_a) < 5 or len(group_b) < 5:
        return CriticReport(
            job_id=result.job_id,
            test="sample_size_check",
            p_value=None,
            ci_95=None,
            effect_size=None,
            verdict="need_more_runs",
            explanation="Fewer than 5 seeds provided per group; collect more runs.",
        )

    diff, p_val, effect_size = _welch_stats(group_a, group_b)
    se_approx = abs(diff) / max(0.5, abs(effect_size) * math.sqrt(len(group_a) / 2))
    margin = 1.96 * se_approx
    ci_95 = (round(diff - margin, 4), round(diff + margin, 4))

    if p_val < 0.05 and effect_size > 0.2:
        verdict = "accept"
        explanation = (
            f"Supports {hypothesis.hypothesis_id}: diff={diff}, p={p_val}, "
            f"Cohen's d={effect_size}."
        )
    elif p_val < 0.15:
        verdict = "need_more_runs"
        explanation = f"Borderline evidence (p={p_val}); additional seeds recommended."
    else:
        verdict = "reject"
        explanation = f"No statistically significant improvement (p={p_val}, d={effect_size})."

    return CriticReport(
        job_id=result.job_id,
        test="welch_t_test",
        p_value=p_val,
        ci_95=ci_95,
        effect_size=effect_size,
        verdict=verdict,
        explanation=explanation,
    )


_P_OPERATORS = frozenset({"=", "<", "<=", ">", ">="})
_CI_95_LEVEL = 0.95


def _finite_float(value: Any) -> float | None:
    """A finite float copied from Module 4 output, or None (bools, text, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _module4_entry_result(entry: dict[str, Any], index: int) -> CriticEntryResult:
    """Copy one Module 4 report entry into a CriticEntryResult without computing anything.

    p-value: Module 4's own recomputation (from the reported statistic) is used when it
    exists, so its operator is "="; otherwise the reported value is used with the
    reported operator ("<", ">", ...), so "p < 0.001" never becomes "p = 0.001".
    """
    kind = str(entry.get("kind") or "unknown")
    name = entry.get("name")
    target = str(entry.get("target") or f"{kind}:{name if name is not None else index}")

    p_value = reported = None
    p_operator, reported_operator, p_source = "=", None, None
    p_block = entry.get("p_value")
    if isinstance(p_block, dict):
        recomputed = _finite_float(p_block.get("recomputed"))
        reported = _finite_float(p_block.get("reported"))
        operator = p_block.get("operator") or "="
        reported_operator = operator if operator in _P_OPERATORS else None
        if recomputed is not None:
            p_value, p_source = recomputed, "recomputed"
        elif reported is not None and reported_operator is not None:
            p_value, p_operator, p_source = reported, reported_operator, "reported"
    elif _finite_float(p_block) is not None:
        p_value = reported = _finite_float(p_block)
        reported_operator, p_source = "=", "reported"

    ci_block = entry.get("confidence_interval")
    ci = ci_block if isinstance(ci_block, dict) else {}

    effect_block = entry.get("effect_size")
    if isinstance(effect_block, dict):
        effect_size = _finite_float(effect_block.get("value"))
        effect_measure = effect_block.get("measure")
    else:
        effect_size, effect_measure = _finite_float(effect_block), None

    return CriticEntryResult(
        target=target,
        kind=kind,
        name=None if name is None else str(name),
        test=None if entry.get("test_name") is None else str(entry["test_name"]),
        p_value=p_value,
        p_value_operator=p_operator,  # type: ignore[arg-type]
        p_value_source=p_source,  # type: ignore[arg-type]
        reported_p_value=reported,
        reported_p_value_operator=reported_operator,  # type: ignore[arg-type]
        ci_estimate=_finite_float(ci.get("estimate")),
        ci_lower=_finite_float(ci.get("lower")),
        ci_upper=_finite_float(ci.get("upper")),
        ci_level=_finite_float(ci.get("level")),
        effect_size=effect_size,
        effect_size_measure=None if effect_measure is None else str(effect_measure),
        verdict=None if entry.get("verdict") is None else str(entry["verdict"]),
    )


def _primary_index(results: list[CriticEntryResult], overall_verdict: str | None) -> int | None:
    """Pick the entry the top-level fields describe.

    Comparisons (which carry the test and p-value) come before metrics. Within that
    group, the first entry whose verdict equals Module 4's overall verdict is the one
    that explains the job's verdict; failing that, the group's first entry.
    """
    comparisons = [i for i, r in enumerate(results) if r.kind == "comparison"]
    group = comparisons or list(range(len(results)))
    for i in group:
        if results[i].verdict == overall_verdict:
            return i
    return group[0] if group else None


def _ci_95_from(result: CriticEntryResult) -> tuple[tuple[float, float] | None, str | None]:
    """(ci_95, note): the interval only if it is a valid interval at exactly 95%."""
    lower, upper, level = result.ci_lower, result.ci_upper, result.ci_level
    if lower is None or upper is None:
        return None, None
    if lower > upper:
        return None, f"its interval bounds are reversed ({lower} > {upper}), so ci_95 is empty"
    if level is None:
        return None, "its interval has no reported level, so ci_95 is empty"
    if not math.isclose(level, _CI_95_LEVEL, abs_tol=1e-9):
        return None, (
            f"its interval [{lower}, {upper}] is at level {level:g}, not 0.95, so ci_95 is "
            "empty; the interval is kept in results"
        )
    return (lower, upper), None


def map_module4_report_to_critic_report(
    agent_output: dict[str, Any],
    *,
    job_id: str,
) -> CriticReport:
    """Translate Module 4's CriticAgent result dict into the canonical CriticReport.

    Reads Module 4's real entry format (`confidence_interval.{lower, upper, level}`,
    `p_value.{reported, operator, recomputed}`, `effect_size.value`). Every entry is
    kept in `results`; the top-level fields describe one primary entry. Nothing is
    calculated here: all values are copied from Module 4.
    """
    outcome = agent_output.get("outcome")
    raw_verdict = agent_output.get("verdict")
    report = agent_output.get("critic_report") or {}
    module4_outcome = None if outcome is None else str(outcome)
    module4_verdict = None if raw_verdict is None else str(raw_verdict)

    if outcome == "experiment_failed" or outcome in _MODULE4_REVIEW_FAILED_OUTCOMES:
        verdict = "need_more_runs" if outcome == "experiment_failed" else "review_failed"
        return CriticReport(
            job_id=job_id,
            test="module4_critic",
            p_value=None,
            ci_95=None,
            effect_size=None,
            verdict=verdict,  # type: ignore[arg-type]
            explanation=str(agent_output.get("message") or f"Module 4 outcome: {outcome}"),
            module4_verdict=module4_verdict,
            module4_outcome=module4_outcome,
        )

    mapped_verdict = _MODULE4_VERDICT_MAP.get(str(raw_verdict), "need_more_runs")
    raw_entries = report.get("entries") if isinstance(report, dict) else None
    entries = [e for e in (raw_entries or []) if isinstance(e, dict)]
    results = [_module4_entry_result(entry, i) for i, entry in enumerate(entries)]

    overall = report.get("verdict", raw_verdict) if isinstance(report, dict) else raw_verdict
    index = _primary_index(results, None if overall is None else str(overall))
    primary = results[index] if index is not None else None

    explanation_parts = [
        str(
            (report.get("explanation") if isinstance(report, dict) else None)
            or agent_output.get("message")
            or f"Mapped from Module 4 verdict '{raw_verdict}'."
        )
    ]
    if str(raw_verdict) not in _MODULE4_VERDICT_MAP:
        explanation_parts.append(
            f"Unrecognised Module 4 verdict '{raw_verdict}'; routed as need_more_runs."
        )
    if primary is None:
        return CriticReport(
            job_id=job_id,
            test="module4_critic",
            verdict=mapped_verdict,  # type: ignore[arg-type]
            explanation=" ".join(explanation_parts),
            module4_verdict=module4_verdict,
            module4_outcome=module4_outcome,
        )

    p_value = primary.p_value
    if p_value is not None and not 0.0 <= p_value <= 1.0:
        p_value = None
        explanation_parts.append(
            f"The primary p-value {primary.p_value} is outside [0, 1] and was not copied."
        )
    ci_95, ci_note = _ci_95_from(primary)

    comparisons = sum(1 for r in results if r.kind == "comparison")
    summary = (
        f"Primary result: {primary.target} (Module 4 verdict: {primary.verdict}); "
        f"{len(results)} result(s) reviewed, {comparisons} comparison(s)"
    )
    explanation_parts.append(summary + (f"; {ci_note}." if ci_note else "."))

    return CriticReport(
        job_id=job_id,
        test=primary.test or f"{primary.kind}_check:{primary.name or primary.target}",
        p_value=p_value,
        p_value_operator=primary.p_value_operator if p_value is not None else "=",
        ci_95=ci_95,
        effect_size=primary.effect_size,
        verdict=mapped_verdict,  # type: ignore[arg-type]
        explanation=" ".join(explanation_parts),
        primary_target=primary.target,
        results=results,
        module4_verdict=module4_verdict,
        module4_outcome=module4_outcome,
    )


Module4ReviewFn = Callable[[dict[str, Any]], dict[str, Any]]


def make_module4_critic_fn(review: Module4ReviewFn) -> CriticFn:
    """Build a CriticFn that sends the result to Module 4 and maps its answer.

    `review` takes Module 3's execution_result dict and returns Module 4's agent
    result dict, e.g. `lambda data: CriticAgent().review(data, metrics=metrics_json)`
    (Module 4 is passed in, not imported, so this package does not depend on it).
    The original Module 3 structure is sent unchanged. If `review` raises or returns
    something that is not a dict, the report is `review_failed` with the error kept;
    nothing is retried automatically.
    """

    def critic(result: ExecutionResult, hypothesis: Hypothesis) -> CriticReport:
        try:
            agent_output = review(execution_result_to_module3_dict(result))
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            return CriticReport(
                job_id=result.job_id,
                test="module4_critic",
                verdict="review_failed",
                explanation=f"Module 4 review raised {type(exc).__name__}: {exc}",
                module4_outcome="internal_error",
            )
        if not isinstance(agent_output, dict):
            return CriticReport(
                job_id=result.job_id,
                test="module4_critic",
                verdict="review_failed",
                explanation=(
                    f"Module 4 review returned {type(agent_output).__name__}, not a dict."
                ),
                module4_outcome="internal_error",
            )
        return map_module4_report_to_critic_report(agent_output, job_id=result.job_id)

    return critic


def default_mock_synthesize(
    hypothesis: Hypothesis,
    result: ExecutionResult,
    critic: CriticReport,
    citations: list[str],
) -> dict[str, Any]:
    """Fallback synthesizer producing structured abstract data for Module 5.

    `routing_verdict` is what the workflow acted on, `module4_verdict` is Module 4's
    own word (None without Module 4) and `reporting_verdict` is the one to show:
    Module 4's word when present. `verdict` is a deprecated alias of
    `routing_verdict`, kept for existing readers. The workflow adds
    `evidence_paper_ids` (paper ids of the cited chunks).
    """
    ci_str = (
        f"[{critic.ci_95[0]:.4f}, {critic.ci_95[1]:.4f}]"
        if critic.ci_95 is not None
        else "N/A"
    )
    abstract_text = (
        f"Hypothesis ({hypothesis.hypothesis_id}): {hypothesis.statement} "
        f"Tested via {hypothesis.experiment_plan} ({result.job_id}). "
        f"Statistical evaluation ({critic.test}) yielded p={critic.p_value}, "
        f"95% CI={ci_str}, effect size={critic.effect_size}, "
        f"verdict={critic.reporting_verdict}."
    )
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "job_id": result.job_id,
        "paper_id": result.paper_id,
        "verdict": critic.verdict,  # deprecated alias of routing_verdict
        "routing_verdict": critic.verdict,
        "module4_verdict": critic.module4_verdict,
        "reporting_verdict": critic.reporting_verdict,
        "abstract_text": abstract_text,
        "citations": citations,
        "artifacts": result.artifacts,
    }
