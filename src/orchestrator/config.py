"""Environment-based configuration for the orchestrator.

Settings come from environment variables, or a `.env` file (never committed).
API keys are hidden from `repr()`/`str()` of the config so they cannot leak into
logs or printed output; they are only ever read from the environment.
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

DEFAULT_INGEST_DB_PATH = Path("data/processed/papers.sqlite3")  # same as `python -m ingestion`


class OrchestratorConfig(BaseModel):
    """Validated runtime settings loaded from .env and environment variables."""

    llm_provider: Literal["mock", "gemini", "openai", "ollama"] = "mock"
    llm_model: str = "gemini-2.5-flash"
    google_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)
    ollama_base_url: str = "http://localhost:11434"

    max_iterations: int = Field(default=5, ge=1, le=50)
    max_code_retries: int = Field(default=3, ge=1, le=20)
    step_timeout_s: int = Field(default=60, ge=1, le=3600)
    code_timeout_s: int = Field(default=120, ge=1, le=3600)

    log_dir: Path = Path("logs")
    checkpoint_dir: Path = Path(".checkpoints")
    output_dir: Path = Path("outputs")

    # Module 2 retrieval. "mock" = built-in demo chunks (offline, default);
    # "local" = papers ingested into the SQLite database below. Local retrieval uses
    # FakeEmbedder (word hashing): keyword-like matching, not semantic search.
    retriever: Literal["mock", "local"] = "mock"
    ingest_db_path: Path = DEFAULT_INGEST_DB_PATH
    embedding_dimension: int = Field(default=256, ge=2, le=65536)
    rag_top_k: int = Field(default=5, ge=1)

    # Context budget for the Literature Reviewer and Hypothesis Generator prompts.
    context_max_words: int = Field(default=1500, ge=1)
    context_max_chunks: int = Field(default=8, ge=1)
    context_max_chunks_per_paper: int | None = Field(default=3, ge=1)  # None = no limit


# Environment variable for each field, used in error messages.
ENV_NAMES: dict[str, str] = {
    "llm_provider": "LLM_PROVIDER",
    "llm_model": "LLM_MODEL",
    "google_api_key": "GOOGLE_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "ollama_base_url": "OLLAMA_BASE_URL",
    "max_iterations": "MAX_ITERATIONS",
    "max_code_retries": "MAX_CODE_RETRIES",
    "step_timeout_s": "STEP_TIMEOUT_S",
    "code_timeout_s": "CODE_TIMEOUT_S",
    "log_dir": "LOG_DIR",
    "checkpoint_dir": "CHECKPOINT_DIR",
    "output_dir": "OUTPUT_DIR",
    "retriever": "RETRIEVER",
    "ingest_db_path": "INGEST_DB_PATH",
    "embedding_dimension": "EMBEDDING_DIMENSION",
    "rag_top_k": "RAG_TOP_K",
    "context_max_words": "CONTEXT_MAX_WORDS",
    "context_max_chunks": "CONTEXT_MAX_CHUNKS",
    "context_max_chunks_per_paper": "CONTEXT_MAX_CHUNKS_PER_PAPER",
}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from None


def _env_optional_int(name: str, default: int | None) -> int | None:
    raw = os.getenv(name, "").strip()
    if raw.lower() == "none":
        return None
    return _env_int(name, default) if raw else default


def load_config(env_path: str | Path | None = None) -> OrchestratorConfig:
    """Load configuration from .env (if present) without leaking secrets into code.

    Raises ValueError naming the environment variable when a value is invalid.
    Secret values are never included in these messages.
    """
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    values = {
        "llm_provider": os.getenv("LLM_PROVIDER", "mock").lower(),
        "llm_model": os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        "google_api_key": os.getenv("GOOGLE_API_KEY", ""),
        "openai_api_key": os.getenv("OPENAI_API_KEY", ""),
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "max_iterations": _env_int("MAX_ITERATIONS", 5),
        "max_code_retries": _env_int("MAX_CODE_RETRIES", 3),
        "step_timeout_s": _env_int("STEP_TIMEOUT_S", 60),
        "code_timeout_s": _env_int("CODE_TIMEOUT_S", 120),
        "log_dir": Path(os.getenv("LOG_DIR", "logs")),
        "checkpoint_dir": Path(os.getenv("CHECKPOINT_DIR", ".checkpoints")),
        "output_dir": Path(os.getenv("OUTPUT_DIR", "outputs")),
        "retriever": (os.getenv("RETRIEVER", "").strip() or "mock").lower(),
        "ingest_db_path": Path(os.getenv("INGEST_DB_PATH", "").strip() or DEFAULT_INGEST_DB_PATH),
        "embedding_dimension": _env_int("EMBEDDING_DIMENSION", 256),
        "rag_top_k": _env_int("RAG_TOP_K", 5),
        "context_max_words": _env_int("CONTEXT_MAX_WORDS", 1500),
        "context_max_chunks": _env_int("CONTEXT_MAX_CHUNKS", 8),
        "context_max_chunks_per_paper": _env_optional_int("CONTEXT_MAX_CHUNKS_PER_PAPER", 3),
    }
    try:
        return OrchestratorConfig(**values)  # type: ignore[arg-type]
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            field = str(error["loc"][0]) if error["loc"] else "?"
            problems.append(f"{ENV_NAMES.get(field, field)}: {error['msg']}")
        raise ValueError("Invalid configuration: " + "; ".join(problems)) from None
