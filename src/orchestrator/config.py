"""Environment-based configuration for the orchestrator.

Settings come from environment variables, or a `.env` file (never committed).
API keys are hidden from `repr()`/`str()` of the config so they cannot leak into
logs or printed output; they are only ever read from the environment.
"""

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_INGEST_DB_PATH = Path("data/processed/papers.sqlite3")  # same as `python -m ingestion`

# Module 3's own limit (module 3/src/sandbox/policies.py MAX_TIMEOUT, integration branch
# 68b54a9): it refuses a job with timeout_s above this. Checked here, never lowered.
MODULE3_MAX_TIMEOUT_S = 120
# Module 3's self-debug loop runs up to this many attempts (run_job.py max_attempts=5),
# each up to timeout_s; used for the default process time limit.
MODULE3_MAX_ATTEMPTS = 5
MODULE3_STARTUP_ALLOWANCE_S = 60
DEFAULT_MODULE3_SEEDS = [42, 43, 44]  # initial seed set; configurable via MODULE3_SEEDS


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

    # Real Module 3 / Module 4 integration. Both default to the offline mocks.
    sandbox: Literal["mock", "module3"] = "mock"
    critic: Literal["mock", "module4"] = "mock"
    module3_dir: Path | None = None  # folder holding Module 3's run_job.py and src/
    module3_python: str = "python"  # interpreter that runs Module 3 (standard library only)
    module3_seeds: list[StrictInt] = Field(default_factory=lambda: list(DEFAULT_MODULE3_SEEDS))
    module3_process_timeout_s: int | None = Field(default=None, ge=1)  # None = derived
    module4_src_dir: Path | None = None  # Module 4's src/ folder (contains critic/)
    module4_python: str = "python"  # interpreter with Module 4's packages (scipy, statsmodels)
    module4_timeout_s: int = Field(default=300, ge=1)

    @field_validator("module3_seeds")
    @classmethod
    def validate_module3_seeds(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("at least one seed is required")
        if len(set(value)) != len(value):
            raise ValueError("seeds must be unique")
        return value

    @property
    def module3_process_limit_s(self) -> int:
        """Time limit for one Module 3 process: the setting, or the derived worst case."""
        if self.module3_process_timeout_s is not None:
            return self.module3_process_timeout_s
        return MODULE3_MAX_ATTEMPTS * self.code_timeout_s + MODULE3_STARTUP_ALLOWANCE_S

    @model_validator(mode="after")
    def check_integration_settings(self) -> "OrchestratorConfig":
        """Fail fast on settings real Module 3 / Module 4 runs cannot honour.

        Nothing is lowered or adjusted silently: the message names what to change.
        """
        problems: list[str] = []
        if self.sandbox == "module3":
            if self.module3_dir is None:
                problems.append("MODULE3_DIR must be set when SANDBOX=module3")
            if self.code_timeout_s > MODULE3_MAX_TIMEOUT_S:
                problems.append(
                    f"CODE_TIMEOUT_S={self.code_timeout_s} is above Module 3's limit of "
                    f"{MODULE3_MAX_TIMEOUT_S} s; set CODE_TIMEOUT_S to {MODULE3_MAX_TIMEOUT_S} "
                    "or less"
                )
            limit = self.module3_process_limit_s
            if limit <= self.code_timeout_s:
                problems.append(
                    f"MODULE3_PROCESS_TIMEOUT_S={limit} must be greater than "
                    f"CODE_TIMEOUT_S={self.code_timeout_s}"
                )
            if self.step_timeout_s <= limit:
                problems.append(
                    f"STEP_TIMEOUT_S={self.step_timeout_s} must be greater than the Module 3 "
                    f"process time limit ({limit} s), so the bridge can stop the process and "
                    f"report it; set STEP_TIMEOUT_S to at least {limit + 1}"
                )
        if self.critic == "module4":
            if self.module4_src_dir is None:
                problems.append("MODULE4_SRC_DIR must be set when CRITIC=module4")
            if self.step_timeout_s <= self.module4_timeout_s:
                problems.append(
                    f"STEP_TIMEOUT_S={self.step_timeout_s} must be greater than "
                    f"MODULE4_TIMEOUT_S={self.module4_timeout_s}, so the bridge can stop the "
                    "Module 4 process and report review_failed; set STEP_TIMEOUT_S to at least "
                    f"{self.module4_timeout_s + 1} or lower MODULE4_TIMEOUT_S"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self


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
    "sandbox": "SANDBOX",
    "critic": "CRITIC",
    "module3_dir": "MODULE3_DIR",
    "module3_python": "MODULE3_PYTHON",
    "module3_seeds": "MODULE3_SEEDS",
    "module3_process_timeout_s": "MODULE3_PROCESS_TIMEOUT_S",
    "module4_src_dir": "MODULE4_SRC_DIR",
    "module4_python": "MODULE4_PYTHON",
    "module4_timeout_s": "MODULE4_TIMEOUT_S",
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


def _env_path(name: str) -> Path | None:
    raw = os.getenv(name, "").strip()
    return Path(raw) if raw else None


def _env_seeds(name: str, default: list[int]) -> list[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return list(default)
    try:
        return [int(part) for part in raw.split(",") if part.strip()]
    except ValueError:
        raise ValueError(
            f"{name} must be comma-separated whole numbers, got {raw!r}"
        ) from None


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
        "sandbox": (os.getenv("SANDBOX", "").strip() or "mock").lower(),
        "critic": (os.getenv("CRITIC", "").strip() or "mock").lower(),
        "module3_dir": _env_path("MODULE3_DIR"),
        "module3_python": os.getenv("MODULE3_PYTHON", "").strip() or "python",
        "module3_seeds": _env_seeds("MODULE3_SEEDS", DEFAULT_MODULE3_SEEDS),
        "module3_process_timeout_s": _env_optional_int("MODULE3_PROCESS_TIMEOUT_S", None),
        "module4_src_dir": _env_path("MODULE4_SRC_DIR"),
        "module4_python": os.getenv("MODULE4_PYTHON", "").strip() or "python",
        "module4_timeout_s": _env_int("MODULE4_TIMEOUT_S", 300),
    }
    try:
        return OrchestratorConfig(**values)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise ValueError(describe_config_error(exc)) from None


def describe_config_error(exc: ValidationError) -> str:
    """One message naming the environment variable of each problem (no secret values)."""
    problems = []
    for error in exc.errors():
        if error["loc"]:
            field = str(error["loc"][0])
            problems.append(f"{ENV_NAMES.get(field, field)}: {error['msg']}")
        else:  # whole-config checks already name their variables
            problems.append(str(error["msg"]).removeprefix("Value error, "))
    return "Invalid configuration: " + "; ".join(problems)
