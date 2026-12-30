"""Code Executor agent: creates CodeJob and dispatches to Module 3's sandbox."""

from typing import Any

from orchestrator.adapters import (
    SandboxRunnerFn,
    default_mock_run_code,
    execution_result_to_module3_dict,
    metric_values,
)
from orchestrator.agents.base_agent import BaseAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import CodeJob, ExecutionResult, Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState

# Keys Module 3 puts in `metrics` next to the real metric lists: bookkeeping, not
# experiment metrics (the same keys Module 4's module3_adapter treats as container
# keys, Module4@fa44ebc). `sample_sizes`, for example, is a list of numbers too.
MODULE3_BOOKKEEPING_KEYS = frozenset(
    {
        "summary", "runs", "history", "comparisons", "comparison_metadata",
        "total_runs", "successful_runs", "sample_sizes", "job_id", "paper_id",
        "hypothesis_id", "schema_version", "resource_usage",
    }
)


def has_numeric_metrics(result: ExecutionResult) -> bool:
    """True if at least one experiment metric is a non-empty list of finite numbers.

    Module 3 bookkeeping keys (MODULE3_BOOKKEEPING_KEYS) never count as metrics.
    """
    return any(
        metric_values(result, name)
        for name in result.metrics
        if name not in MODULE3_BOOKKEEPING_KEYS
    )


def review_blocker(result: ExecutionResult) -> str | None:
    """Why this result is not sent to the critic, or None if it is reviewable.

    Only "success" with at least one numeric metric list is reviewed. "partial" waits
    for Module 4 support (its STATUS_MAP has no "partial"). A success without numeric
    metrics would be reviewed as "inconclusive" (nothing assessed) and would then go
    to synthesis, so it is retried instead. Every non-reviewable result uses the
    bounded code retry.
    """
    if result.status == "partial":
        return "not sent for review; Module 4 has no 'partial'"
    if result.status != "success":
        return f"status={result.status}"
    if not has_numeric_metrics(result):
        return (
            "status=success but no numeric metric values were returned, so there is "
            "nothing to review; not sent for review (bounded retry)"
        )
    return None


def is_reviewable(execution_result: dict[str, Any] | None) -> bool:
    """review_blocker() on a stored state dict; False if it is missing or invalid."""
    if not execution_result:
        return False
    try:
        result = ExecutionResult.model_validate(execution_result)
    except ValueError:
        return False
    return review_blocker(result) is None


def _with_new_seeds(seeds: list[int], count: int) -> list[int]:
    """`seeds` plus `count` new seeds, all above the largest one (so none repeats)."""
    start = max(seeds) + 1
    return list(seeds) + list(range(start, start + count))


def _module3_seeds(
    initial: list[int],
    *,
    more_runs: bool,
    hypothesis_id: str,
    previous_job: dict[str, Any] | None,
    critic_report: dict[str, Any] | None,
) -> list[int]:
    """Seeds for the next Module 3 job of this hypothesis.

    - No earlier job of this hypothesis: the configured seeds, plus as many new ones
      when the feedback asks for more runs.
    - The earlier job was reviewed as need_more_runs: its seeds plus as many new
      seeds as configured, so every such retry adds seeds that were never run.
    - Otherwise (e.g. a retry after a failed run): the earlier job's seeds again.
    The number of retries stays bounded by max_code_retries / max_iterations.
    """
    same_hypothesis = bool(previous_job) and previous_job.get("hypothesis_id") == hypothesis_id
    previous_seeds = (previous_job.get("seeds") or None) if same_hypothesis else None
    if previous_seeds is None:
        return _with_new_seeds(initial, len(initial)) if more_runs else list(initial)
    asked_for_more = bool(
        critic_report
        and critic_report.get("job_id") == previous_job.get("job_id")
        and critic_report.get("verdict") == "need_more_runs"
    )
    if asked_for_more:
        return _with_new_seeds(previous_seeds, len(initial))
    return list(previous_seeds)


_MODULE3_MOCK_CODE = (
    "import random\n"
    "\n"
    "\n"
    "def run_experiment(seed):\n"
    "    # Mock-mode placeholder experiment (offline LLM); a real LLM writes this code.\n"
    "    rng = random.Random(seed)\n"
    "    n = 30\n"
    "    correct = sum(1 for _ in range(n) if rng.random() < 0.85)\n"
    "    return {'metrics': {'accuracy': correct / n}, 'sample_size': n}\n"
)


def _first_supporting_paper_id(state: PipelineState, hypothesis: Hypothesis) -> str | None:
    """paper_id of the hypothesis's first supporting chunk, from retrieved_chunks; else None."""
    first = hypothesis.supporting_chunks[0]
    for chunk in state.get("retrieved_chunks") or []:
        if isinstance(chunk, dict) and chunk.get("chunk_id") == first:
            paper_id = chunk.get("paper_id")
            return paper_id if isinstance(paper_id, str) and paper_id else None
    return None


def _id_mismatches(job: CodeJob, result: ExecutionResult) -> list[str]:
    """Ids Module 3 echoed back that differ from the job's (missing ids are not errors).

    paper_id is only checked when the job sent one: otherwise Module 3 uses job_id.
    """
    pairs = [
        ("job_id", job.job_id, result.job_id),
        ("hypothesis_id", job.hypothesis_id, result.hypothesis_id),
    ]
    if job.paper_id is not None:
        pairs.append(("paper_id", job.paper_id, result.paper_id))
    return [
        f"{job.job_id}: returned {name}={got!r} does not match sent {name}={sent!r}"
        for name, sent, got in pairs
        if got is not None and got != sent
    ]


class CodeExecutorAgent(BaseAgent):
    """Generates experiment code for a Hypothesis and executes it via run_code()."""

    def __init__(
        self,
        *,
        config: OrchestratorConfig,
        run_code_fn: SandboxRunnerFn | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.run_code_fn: SandboxRunnerFn = run_code_fn or default_mock_run_code
        super().__init__(
            name="code_executor",
            prompt_file="code_executor.md",
            config=config,
            llm_client=llm_client,
            tools={"run_code": self.run_code_fn},
        )

    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        raw_hyp = state.get("hypothesis")
        if not raw_hyp:
            raise ValueError("CodeExecutor requires a Hypothesis in state.")
        hypothesis = Hypothesis.model_validate(raw_hyp)

        iteration = int(state.get("iteration", 1))
        retries = int(state.get("code_retries", 0)) + 1
        job_id = f"j-{iteration:03d}-{retries}"

        prev_result = state.get("execution_result") or {}
        prev_err = prev_result.get("stderr", "") if prev_result.get("status") != "success" else ""
        feedback = state.get("critic_feedback", "")

        more_runs = "need_more_runs" in feedback or "seeds" in feedback.lower()
        module3_mode = self.config.sandbox == "module3"
        job_seeds: list[int] | None = None
        if module3_mode:
            job_seeds = _module3_seeds(
                self.config.module3_seeds,
                more_runs=more_runs,
                hypothesis_id=hypothesis.hypothesis_id,
                previous_job=state.get("code_job"),
                critic_report=state.get("critic_report"),
            )
            mock_code = _MODULE3_MOCK_CODE
            instruction = (
                "Write Python code that defines run_experiment(seed) and returns "
                "{'metrics': {name: number, ...}, 'sample_size': positive int}. "
                f"Module 3 runs it once per seed: {job_seeds}."
            )
        else:
            seeds = 12 if more_runs else 8
            mock_code = (
                "import json, random\n"
                f"seeds = list(range({seeds}))\n"
                "group_a = [round(0.84 + (random.Random(s).random() * 0.03), 4) for s in seeds]\n"
                "group_b = [round(0.78 + (random.Random(s + 99).random() * 0.03), 4) "
                "for s in seeds]\n"
                "print(json.dumps({'group_a': group_a, 'group_b': group_b}))\n"
            )
            instruction = "Write Python code emitting group_a and group_b metrics."

        user_prompt = (
            f"Hypothesis ({hypothesis.hypothesis_id}): {hypothesis.statement}\n"
            f"Plan: {hypothesis.experiment_plan}\n"
            f"Previous stderr: {prev_err or 'None'}\n"
            f"Critic feedback: {feedback or 'None'}\n"
            f"{instruction}"
        )
        llm_resp = self.llm.generate(
            agent_name=self.name,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            mock_payload=mock_code,
        )

        job = CodeJob(
            job_id=job_id,
            hypothesis_id=hypothesis.hypothesis_id,
            code=llm_resp.text,
            timeout_s=self.config.code_timeout_s,
            requirements=["numpy", "scikit-learn"],
            paper_id=_first_supporting_paper_id(state, hypothesis),
            job_type="ml_experiment" if module3_mode else None,
            seeds=job_seeds,
        )
        exec_result = ExecutionResult.model_validate(self.run_code_fn(job))

        errors = list(state.get("errors") or [])
        if exec_result.status != "success" and exec_result.stderr:
            errors.append(f"{job_id} ({exec_result.status}): {exec_result.stderr}")
        blocker = review_blocker(exec_result)
        if exec_result.status in ("partial", "success") and blocker is not None:
            errors.append(f"{job_id} ({exec_result.status}): {blocker}")
        errors.extend(_id_mismatches(job, exec_result))

        updates = {
            "code_retries": retries,
            "code_job": job.model_dump(),
            # Only the fields Module 3 gave, so nothing is added when it goes to Module 4.
            "execution_result": execution_result_to_module3_dict(exec_result),
            "errors": errors,
            "current_step": "critic_review" if blocker is None else "code_execution",
        }
        meta = {
            "action": "run_code",
            "input_summary": f"job_id={job_id}, hyp={hypothesis.hypothesis_id}, attempt={retries}",
            "output_summary": f"status={exec_result.status}, exit={exec_result.exit_code}",
            "citations": hypothesis.supporting_chunks,
            "tokens_in": llm_resp.tokens_in,
            "tokens_out": llm_resp.tokens_out,
            "cost_usd": llm_resp.cost_usd,
        }
        return updates, meta
