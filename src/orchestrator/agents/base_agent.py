"""BaseAgent abstraction with prompt loading, timeout enforcement, and LogEvent logging."""

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

from orchestrator.config import OrchestratorConfig
from orchestrator.llm_client import LLMClient
from orchestrator.logger import RunLogger
from orchestrator.state import PipelineState

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class AgentTimeoutError(TimeoutError):
    """Raised when an agent execution exceeds the configured step timeout."""


class BaseAgent(ABC):
    """Common base class for LiteratureReviewer, HypothesisGenerator, and CodeExecutor."""

    def __init__(
        self,
        *,
        name: str,
        prompt_file: str,
        config: OrchestratorConfig,
        llm_client: LLMClient | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.name = name
        self.config = config
        self.llm = llm_client or LLMClient(config)
        self.tools = tools or {}
        self.system_prompt = self._load_prompt(prompt_file)

    @staticmethod
    def _load_prompt(prompt_file: str) -> str:
        path = PROMPTS_DIR / prompt_file
        if path.exists():
            return path.read_text(encoding="utf-8").strip()
        return f"You are {prompt_file}."

    @abstractmethod
    def execute(self, state: PipelineState) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run agent logic and return (state_updates, log_metadata)."""

    def run(self, state: PipelineState, logger: RunLogger) -> PipelineState:
        """Execute the agent under step timeout and record a LogEvent."""
        start = time.perf_counter()
        parent_id = state.get("last_event_id")

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.execute, state)
            try:
                updates, meta = future.result(timeout=self.config.step_timeout_s)
            except FuturesTimeoutError as exc:
                duration = time.perf_counter() - start
                event = logger.log(
                    agent=self.name,
                    action="timeout",
                    parent_id=parent_id,
                    input_summary=f"topic={state.get('topic', '')}",
                    output_summary=f"Exceeded step_timeout_s={self.config.step_timeout_s}",
                    duration_s=duration,
                )
                errors = list(state.get("errors") or [])
                errors.append(f"{self.name} timed out after {self.config.step_timeout_s}s")
                updated = dict(state)
                updated.update(
                    {"status": "error", "errors": errors, "last_event_id": event.event_id}
                )
                raise AgentTimeoutError(errors[-1]) from exc

        duration = time.perf_counter() - start
        event = logger.log(
            agent=self.name,
            action=str(meta.get("action", "run")),
            parent_id=parent_id,
            input_summary=str(meta.get("input_summary", "")),
            output_summary=str(meta.get("output_summary", "")),
            citations=list(meta.get("citations", [])),
            tokens_in=int(meta.get("tokens_in", 0)),
            tokens_out=int(meta.get("tokens_out", 0)),
            cost_usd=float(meta.get("cost_usd", 0.0)),
            duration_s=duration,
        )

        merged = dict(state)
        merged.update(updates)
        merged["last_event_id"] = event.event_id
        return PipelineState(**merged)
