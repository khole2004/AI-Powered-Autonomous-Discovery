"""LLM client wrapper supporting deterministic mock mode and live LangChain providers."""

import importlib
import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from orchestrator.config import OrchestratorConfig


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM output with token and cost accounting."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


class LLMClient:
    """Unified interface over mock responses and optional live LangChain chat models."""

    def __init__(self, config: OrchestratorConfig) -> None:
        self.config = config
        self._model: Any | None = None

    def _build_live_model(self) -> Any:
        provider = self.config.llm_provider
        if provider == "gemini":
            if not self.config.google_api_key:
                raise RuntimeError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini.")
            mod = importlib.import_module("langchain_google_genai")
            return mod.ChatGoogleGenerativeAI(
                model=self.config.llm_model,
                google_api_key=self.config.google_api_key,
                temperature=0.2,
            )
        if provider == "openai":
            if not self.config.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
            mod = importlib.import_module("langchain_openai")
            return mod.ChatOpenAI(
                model=self.config.llm_model,
                api_key=self.config.openai_api_key,
                temperature=0.2,
            )
        if provider == "ollama":
            mod = importlib.import_module("langchain_ollama")
            return mod.ChatOllama(
                model=self.config.llm_model,
                base_url=self.config.ollama_base_url,
                temperature=0.2,
            )
        raise ValueError(f"Unsupported LLM provider: {provider}")

    def generate(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        mock_payload: dict[str, Any] | str | None = None,
    ) -> LLMResponse:
        """Call either deterministic mock mode or the configured live LangChain model."""
        if self.config.llm_provider == "mock":
            text = (
                json.dumps(mock_payload)
                if isinstance(mock_payload, dict)
                else (mock_payload or f"[mock:{agent_name}] Completed step.")
            )
            tokens_in = max(1, len(system_prompt.split()) + len(user_prompt.split()))
            tokens_out = max(1, len(text.split()))
            return LLMResponse(text=text, tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=0.0)

        if self._model is None:
            self._model = self._build_live_model()

        response = self._model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        usage = getattr(response, "usage_metadata", None) or {}
        tokens_in = int(usage.get("input_tokens", 0))
        tokens_out = int(usage.get("output_tokens", 0))
        cost_usd = round((tokens_in * 0.0000003) + (tokens_out * 0.0000012), 6)
        return LLMResponse(
            text=content,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
        )
