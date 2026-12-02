"""Environment-based configuration for the orchestrator."""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class OrchestratorConfig(BaseModel):
    """Validated runtime settings loaded from .env and environment variables."""

    llm_provider: Literal["mock", "gemini", "openai", "ollama"] = "mock"
    llm_model: str = "gemini-2.5-flash"
    google_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    max_iterations: int = Field(default=5, ge=1, le=50)
    max_code_retries: int = Field(default=3, ge=1, le=20)
    step_timeout_s: int = Field(default=60, ge=1, le=3600)
    code_timeout_s: int = Field(default=120, ge=1, le=3600)

    log_dir: Path = Path("logs")
    checkpoint_dir: Path = Path(".checkpoints")
    output_dir: Path = Path("outputs")


def load_config(env_path: str | Path | None = None) -> OrchestratorConfig:
    """Load configuration from .env (if present) without leaking secrets into code."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    return OrchestratorConfig(
        llm_provider=os.getenv("LLM_PROVIDER", "mock").lower(),  # type: ignore[arg-type]
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        max_iterations=int(os.getenv("MAX_ITERATIONS", "5")),
        max_code_retries=int(os.getenv("MAX_CODE_RETRIES", "3")),
        step_timeout_s=int(os.getenv("STEP_TIMEOUT_S", "60")),
        code_timeout_s=int(os.getenv("CODE_TIMEOUT_S", "120")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
        checkpoint_dir=Path(os.getenv("CHECKPOINT_DIR", ".checkpoints")),
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
    )
