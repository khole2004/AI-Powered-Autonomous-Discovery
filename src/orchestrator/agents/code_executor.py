"""Code Executor agent: creates CodeJob and dispatches to Module 3's sandbox."""

from typing import Any

from orchestrator.adapters import (
    SandboxRunnerFn,
    default_mock_run_code,
    execution_result_to_module3_dict,
)
from orchestrator.agents.base_agent import BaseAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import CodeJob, ExecutionResult, Hypothesis
from orchestrator.llm_client import LLMClient
from orchestrator.state import PipelineState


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

        seeds = 12 if "need_more_runs" in feedback or "seeds" in feedback.lower() else 8
        mock_code = (
            "import json, random\n"
            f"seeds = list(range({seeds}))\n"
            "group_a = [round(0.84 + (random.Random(s).random() * 0.03), 4) for s in seeds]\n"
            "group_b = [round(0.78 + (random.Random(s + 99).random() * 0.03), 4) for s in seeds]\n"
            "print(json.dumps({'group_a': group_a, 'group_b': group_b}))\n"
        )

        user_prompt = (
            f"Hypothesis ({hypothesis.hypothesis_id}): {hypothesis.statement}\n"
            f"Plan: {hypothesis.experiment_plan}\n"
            f"Previous stderr: {prev_err or 'None'}\n"
            f"Critic feedback: {feedback or 'None'}\n"
            "Write Python code emitting group_a and group_b metrics."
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
        )
        exec_result = ExecutionResult.model_validate(self.run_code_fn(job))

        errors = list(state.get("errors") or [])
        if exec_result.status != "success" and exec_result.stderr:
            errors.append(f"{job_id} ({exec_result.status}): {exec_result.stderr}")
        if exec_result.status == "partial":
            # Not reviewable yet: Module 4's STATUS_MAP has no "partial", so it is
            # retried like a failed run.
            errors.append(f"{job_id} (partial): not sent for review; Module 4 has no 'partial'")
        errors.extend(_id_mismatches(job, exec_result))

        updates = {
            "code_retries": retries,
            "code_job": job.model_dump(),
            # Only the fields Module 3 gave, so nothing is added when it goes to Module 4.
            "execution_result": execution_result_to_module3_dict(exec_result),
            "errors": errors,
            "current_step": (
                "critic_review" if exec_result.status == "success" else "code_execution"
            ),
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
