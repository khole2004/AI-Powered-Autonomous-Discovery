"""Pluggable module adapters, mock providers, and Module 4 contract translation."""

import math
from collections.abc import Callable
from typing import Any

from orchestrator.contracts import (
    CodeJob,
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

    group_a = result.metrics.get("group_a", [])
    group_b = result.metrics.get("group_b", [])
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


def map_module4_report_to_critic_report(
    agent_output: dict[str, Any],
    *,
    job_id: str,
) -> CriticReport:
    """Translate Module 4's provisional CriticAgent dict into the canonical CriticReport."""
    outcome = agent_output.get("outcome")
    raw_verdict = agent_output.get("verdict")
    report = agent_output.get("critic_report") or {}

    if outcome in ("experiment_failed", "invalid_input", "internal_error"):
        verdict = "need_more_runs" if outcome == "experiment_failed" else "reject"
        return CriticReport(
            job_id=job_id,
            test="module4_critic",
            p_value=None,
            ci_95=None,
            effect_size=None,
            verdict=verdict,  # type: ignore[arg-type]
            explanation=str(agent_output.get("message") or f"Module 4 outcome: {outcome}"),
        )

    mapped_verdict = _MODULE4_VERDICT_MAP.get(str(raw_verdict), "need_more_runs")
    entries = report.get("entries") or []
    first = entries[0] if entries else {}

    p_block = first.get("p_value") or {}
    p_value = p_block.get("recomputed") if isinstance(p_block, dict) else p_block

    ci_block = first.get("confidence_interval") or {}
    ci_95: tuple[float, float] | None = None
    if (
        isinstance(ci_block, dict)
        and ci_block.get("low") is not None
        and ci_block.get("high") is not None
    ):
        ci_95 = (float(ci_block["low"]), float(ci_block["high"]))

    eff_block = first.get("effect_size") or {}
    effect_size = eff_block.get("value") if isinstance(eff_block, dict) else eff_block

    return CriticReport(
        job_id=job_id,
        test=str(first.get("test_name") or "module4_critic"),
        p_value=float(p_value) if p_value is not None else None,
        ci_95=ci_95,
        effect_size=float(effect_size) if effect_size is not None else None,
        verdict=mapped_verdict,  # type: ignore[arg-type]
        explanation=str(
            first.get("explanation")
            or agent_output.get("message")
            or f"Mapped from Module 4 verdict '{raw_verdict}'."
        ),
    )


def default_mock_synthesize(
    hypothesis: Hypothesis,
    result: ExecutionResult,
    critic: CriticReport,
    citations: list[str],
) -> dict[str, Any]:
    """Fallback synthesizer producing structured abstract data for Module 5."""
    ci_str = (
        f"[{critic.ci_95[0]:.4f}, {critic.ci_95[1]:.4f}]"
        if critic.ci_95 is not None
        else "N/A"
    )
    abstract_text = (
        f"Hypothesis ({hypothesis.hypothesis_id}): {hypothesis.statement} "
        f"Tested via {hypothesis.experiment_plan} ({result.job_id}). "
        f"Statistical evaluation ({critic.test}) yielded p={critic.p_value}, "
        f"95% CI={ci_str}, effect size={critic.effect_size}, verdict={critic.verdict}."
    )
    return {
        "hypothesis_id": hypothesis.hypothesis_id,
        "job_id": result.job_id,
        "verdict": critic.verdict,
        "abstract_text": abstract_text,
        "citations": citations,
        "artifacts": result.artifacts,
    }
