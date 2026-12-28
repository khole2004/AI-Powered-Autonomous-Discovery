"""Task 11: config, CLI and workflow wiring of the local Module 2 retriever.

All data is synthetic and every test runs offline: papers are written straight
into a temporary SQLite database, and the LLM is the deterministic mock (or a
scripted double).
"""

import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import orchestrator.workflow as workflow_module
from ingestion.metadata_store import MetadataStore
from ingestion.models import PaperRecord
from ingestion.pipeline import IngestionPipeline
from orchestrator.agents.hypothesis_generator import GroundingValidationError
from orchestrator.agents.literature_reviewer import default_mock_retrieve
from orchestrator.cli import main as cli_main
from orchestrator.config import (
    DEFAULT_INGEST_DB_PATH,
    ENV_NAMES,
    OrchestratorConfig,
    load_config,
)
from orchestrator.contracts import RetrievedChunk
from orchestrator.llm_client import LLMClient, LLMResponse
from orchestrator.workflow import OrchestratorWorkflow
from rag.context import ContextBudget
from rag.embeddings import FakeEmbedder
from rag.factory import (
    DEFAULT_EMBEDDING_DIMENSION,
    LocalRetrieverError,
    build_local_retriever,
)
from rag.retriever import Retriever

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

# Synthetic credentials: must never appear in any output, log or checkpoint.
SECRETS = {
    "GOOGLE_API_KEY": "SYNTHETIC-GOOGLE-KEY-7f3a9c",
    "OPENAI_API_KEY": "SYNTHETIC-OPENAI-KEY-41be02",
    "NCBI_API_KEY": "SYNTHETIC-NCBI-KEY-d81e55",
}
EXTRA_ENV = ["NCBI_API_KEY", "NCBI_EMAIL", "NCBI_TOOL"]

SLEEP_A = "pubmed:990000001#c0"
SLEEP_B = "pubmed:990000002#c0"
GRAPH = "arxiv:2610.01234#c0"
ALL_IDS = {SLEEP_A, SLEEP_B, GRAPH}
UNKNOWN = "pubmed:999999999#c0"


# ---- helpers -----------------------------------------------------------------------------------


def paper(source: str, external_id: str, title: str, abstract: str) -> PaperRecord:
    return PaperRecord.model_validate(
        {
            "source": source,
            "external_id": external_id,
            "title": title,
            "abstract": abstract,
            "published": "2024-03",
        }
    )


PAPERS = [
    paper(
        "pubmed",
        "990000001",
        "Sleep and memory consolidation",
        "Slow wave sleep strengthens memory consolidation in healthy adults.",
    ),
    paper(
        "pubmed",
        "990000002",
        "Sleep deprivation and recall",
        "Sleep deprivation reduces recall accuracy and memory performance.",
    ),
    paper(
        "arxiv",
        "2610.01234v1",
        "Graph networks for molecules",
        "Message passing graph networks predict molecular properties.",
    ),
]


def seed_db(path: Path, papers=PAPERS) -> Path:
    """Write papers into a SQLite database the way `python -m ingestion` does."""
    with MetadataStore(path) as store:
        pipeline = IngestionPipeline.with_memory_store(store, FakeEmbedder(256))
        pipeline.ingest_papers(papers)
    return path


def empty_db(path: Path) -> Path:
    with MetadataStore(path):
        pass
    return path


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate every test from the developer's shell settings."""
    for name in [*ENV_NAMES.values(), *EXTRA_ENV]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def db(tmp_path) -> Path:
    return seed_db(tmp_path / "papers.sqlite3")


@pytest.fixture
def cfg(tmp_path) -> OrchestratorConfig:
    return OrchestratorConfig(
        llm_provider="mock",
        log_dir=tmp_path / "logs",
        checkpoint_dir=tmp_path / "ckpts",
        output_dir=tmp_path / "outputs",
    )


@pytest.fixture
def cli_env(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "ckpts"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    return tmp_path


def run_cli(capsys, *argv: str) -> tuple[int, dict]:
    code = cli_main(list(argv))
    out = capsys.readouterr().out
    return code, json.loads(out)


def load(monkeypatch, tmp_path, **env: str) -> OrchestratorConfig:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return load_config(env_path=tmp_path / "absent.env")


class RecordingLLM(LLMClient):
    """Mock LLM that records prompts and can script one agent's reply."""

    def __init__(self, config: OrchestratorConfig, scripts: dict[str, str] | None = None):
        super().__init__(config)
        self.scripts = scripts or {}
        self.prompts: dict[str, list[str]] = {}

    def generate(self, *, agent_name, system_prompt, user_prompt, mock_payload=None):
        self.prompts.setdefault(agent_name, []).append(user_prompt)
        if agent_name in self.scripts:
            text = self.scripts[agent_name]
            return LLMResponse(text=text, tokens_in=10, tokens_out=len(text.split()))
        return super().generate(
            agent_name=agent_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            mock_payload=mock_payload,
        )


BAD_HYPOTHESIS = json.dumps(
    {
        "hypothesis_id": "h-001",
        "statement": "Extra slow wave sleep improves next-day recall in adults.",
        "rationale": f"Slow wave sleep strengthens memory consolidation [{UNKNOWN}].",
        "supporting_chunks": [UNKNOWN],
        "experiment_plan": "Compare recall after extra versus normal sleep over 10 seeds.",
    }
)


class BadHypothesisLLM(RecordingLLM):
    def __init__(self, config: OrchestratorConfig):
        super().__init__(config, {"hypothesis_generator": BAD_HYPOTHESIS})


def ids_in(text: str) -> set[str]:
    return {cid for cid in ALL_IDS if cid in text}


def all_files_text(*folders: Path) -> str:
    parts = []
    for folder in folders:
        if folder.exists():
            parts += [p.read_text(encoding="utf-8") for p in folder.rglob("*") if p.is_file()]
    return "\n".join(parts)


# ---- config ------------------------------------------------------------------------------------


def test_config_defaults_keep_the_mock_retriever(monkeypatch, tmp_path):
    config = load(monkeypatch, tmp_path)
    assert config.retriever == "mock"
    assert config.ingest_db_path == DEFAULT_INGEST_DB_PATH == Path("data/processed/papers.sqlite3")
    assert config.embedding_dimension == DEFAULT_EMBEDDING_DIMENSION == 256
    assert config.rag_top_k == 5
    assert (
        config.context_max_words,
        config.context_max_chunks,
        config.context_max_chunks_per_paper,
    ) == (1500, 8, 3)


def test_config_context_defaults_match_the_context_budget_defaults():
    budget, config = ContextBudget(), OrchestratorConfig()
    assert budget.max_words == config.context_max_words
    assert budget.max_chunks == config.context_max_chunks
    assert budget.max_chunks_per_paper == config.context_max_chunks_per_paper


def test_config_reads_every_rag_environment_variable(monkeypatch, tmp_path):
    config = load(
        monkeypatch,
        tmp_path,
        RETRIEVER=" LOCAL ",
        INGEST_DB_PATH=str(tmp_path / "mine.sqlite3"),
        EMBEDDING_DIMENSION="64",
        RAG_TOP_K="7",
        CONTEXT_MAX_WORDS="300",
        CONTEXT_MAX_CHUNKS="4",
        CONTEXT_MAX_CHUNKS_PER_PAPER="2",
    )
    assert config.retriever == "local"
    assert config.ingest_db_path == tmp_path / "mine.sqlite3"
    assert (config.embedding_dimension, config.rag_top_k) == (64, 7)
    assert (
        config.context_max_words,
        config.context_max_chunks,
        config.context_max_chunks_per_paper,
    ) == (300, 4, 2)


def test_config_blank_values_fall_back_to_defaults(monkeypatch, tmp_path):
    config = load(monkeypatch, tmp_path, RETRIEVER="", INGEST_DB_PATH="  ", RAG_TOP_K=" ")
    assert config.retriever == "mock"
    assert config.ingest_db_path == DEFAULT_INGEST_DB_PATH
    assert config.rag_top_k == 5


@pytest.mark.parametrize("value", ["none", "None", " NONE "])
def test_config_per_paper_limit_can_be_switched_off(monkeypatch, tmp_path, value):
    config = load(monkeypatch, tmp_path, CONTEXT_MAX_CHUNKS_PER_PAPER=value)
    assert config.context_max_chunks_per_paper is None


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("RETRIEVER", "semantic", "RETRIEVER"),
        ("RAG_TOP_K", "abc", "RAG_TOP_K must be a whole number, got 'abc'"),
        ("RAG_TOP_K", "2.5", "RAG_TOP_K must be a whole number"),
        ("RAG_TOP_K", "0", "RAG_TOP_K"),
        ("EMBEDDING_DIMENSION", "1", "EMBEDDING_DIMENSION"),
        ("CONTEXT_MAX_WORDS", "0", "CONTEXT_MAX_WORDS"),
        ("CONTEXT_MAX_CHUNKS", "-3", "CONTEXT_MAX_CHUNKS"),
        ("CONTEXT_MAX_CHUNKS_PER_PAPER", "0", "CONTEXT_MAX_CHUNKS_PER_PAPER"),
        ("CONTEXT_MAX_CHUNKS_PER_PAPER", "many", "CONTEXT_MAX_CHUNKS_PER_PAPER must be a whole"),
        ("MAX_ITERATIONS", "0", "MAX_ITERATIONS"),
    ],
)
def test_config_invalid_values_name_the_variable(monkeypatch, tmp_path, name, value, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        load(monkeypatch, tmp_path, **{name: value})


def test_config_errors_never_contain_secrets(monkeypatch, tmp_path):
    with pytest.raises(ValueError) as caught:
        load(monkeypatch, tmp_path, RETRIEVER="semantic", RAG_TOP_K="0", **SECRETS)
    text = str(caught.value)
    assert "RETRIEVER" in text and "RAG_TOP_K" in text
    assert not any(secret in text for secret in SECRETS.values())


def test_config_repr_and_str_hide_api_keys(monkeypatch, tmp_path):
    config = load(monkeypatch, tmp_path, **SECRETS)
    assert config.google_api_key == SECRETS["GOOGLE_API_KEY"]  # still usable by the client
    assert config.openai_api_key == SECRETS["OPENAI_API_KEY"]
    for text in (repr(config), str(config)):
        assert "retriever" in text  # other settings are still shown
        assert not any(secret in text for secret in SECRETS.values())
        assert "api_key" not in text


# ---- factory -----------------------------------------------------------------------------------


def test_factory_builds_a_retriever_over_every_paper(db):
    local = build_local_retriever(db)
    assert isinstance(local.retriever, Retriever)
    info = local.info
    assert (info.db_path, info.papers, info.chunks) == (str(db), 3, 3)
    assert (info.model_name, info.dimension) == (FakeEmbedder(256).model_name, 256)
    assert "not semantic" in info.retrieval and "keyword-like" in info.retrieval
    assert info.to_dict()["papers"] == 3

    hits = local.retriever("sleep memory consolidation", 2)
    assert [type(h) for h in hits] == [RetrievedChunk, RetrievedChunk]
    assert hits[0].chunk_id == SLEEP_A
    assert {h.chunk_id for h in hits} == {SLEEP_A, SLEEP_B}
    assert all(0.0 <= h.score <= 1.0 for h in hits)


def test_factory_retriever_honours_filters(db):
    local = build_local_retriever(db)
    hits = local.retriever("graph networks molecules", 5, {"peer_reviewed": True})
    assert {h.chunk_id for h in hits} == {SLEEP_A, SLEEP_B}
    hits = local.retriever("graph networks molecules", 5, {"sources": ["arxiv"]})
    assert [h.chunk_id for h in hits] == [GRAPH]


def test_factory_uses_the_requested_dimension(db):
    local = build_local_retriever(db, dimension=64)
    assert local.info.dimension == 64
    assert local.info.model_name == FakeEmbedder(64).model_name


def stored_rows(path: Path) -> list[tuple]:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        return conn.execute("SELECT * FROM papers ORDER BY paper_id").fetchall()
    finally:
        conn.close()


def test_factory_closes_sqlite_and_leaves_papers_unchanged(db):
    # Opening MetadataStore runs its idempotent schema check (a write transaction
    # that changes no data), so the file bytes may differ; the papers must not.
    before = stored_rows(db)
    local = build_local_retriever(db)
    assert stored_rows(db) == before and len(before) == 3
    db.unlink()  # fails on Windows if a connection were still open
    assert local.retriever("slow wave consolidation", 1)[0].chunk_id == SLEEP_A  # in memory


def test_factory_missing_database_is_reported_and_not_created(tmp_path):
    missing = tmp_path / "nowhere" / "papers.sqlite3"
    with pytest.raises(LocalRetrieverError, match="No paper database found") as caught:
        build_local_retriever(missing)
    assert "python -m ingestion arxiv" in str(caught.value)
    assert str(missing) in str(caught.value)
    assert not missing.exists() and not missing.parent.exists()


def test_factory_directory_instead_of_file_is_reported(tmp_path):
    with pytest.raises(LocalRetrieverError, match="No paper database found"):
        build_local_retriever(tmp_path)


def test_factory_empty_database_is_reported(tmp_path):
    path = empty_db(tmp_path / "empty.sqlite3")
    with pytest.raises(LocalRetrieverError, match="holds no papers") as caught:
        build_local_retriever(path)
    assert "python -m ingestion" in str(caught.value)


def test_factory_unreadable_database_is_reported(tmp_path):
    path = tmp_path / "broken.sqlite3"
    path.write_bytes(b"this is not a sqlite database " * 10)
    with pytest.raises(LocalRetrieverError, match="Cannot build the local retriever"):
        build_local_retriever(path)


# ---- workflow ----------------------------------------------------------------------------------


def test_workflow_default_is_unchanged_mock_retriever(cfg):
    wf = OrchestratorWorkflow(config=cfg)
    assert wf.retriever_info == {"retriever": "mock"}
    assert wf.literature_agent.retrieve_fn is default_mock_retrieve
    assert wf.literature_agent.top_k == 5
    assert wf.literature_agent.context_budget == ContextBudget()
    assert wf.hypothesis_agent.context_budget == ContextBudget()
    final = wf.run("sleep and memory", run_id="wire-mock")
    assert final["status"] == "completed"


def test_workflow_retriever_info_is_a_copy(cfg):
    wf = OrchestratorWorkflow(config=cfg)
    wf.retriever_info["retriever"] = "changed"
    assert wf.retriever_info == {"retriever": "mock"}


def test_workflow_local_retriever_from_environment_completes(monkeypatch, tmp_path, db):
    config = load(
        monkeypatch,
        tmp_path,
        RETRIEVER="local",
        INGEST_DB_PATH=str(db),
        LOG_DIR=str(tmp_path / "logs"),
        CHECKPOINT_DIR=str(tmp_path / "ckpts"),
    )
    wf = OrchestratorWorkflow(config=config)
    assert wf.retriever_info["retriever"] == "local"
    assert wf.retriever_info["papers"] == 3 and wf.retriever_info["chunks"] == 3
    final = wf.run("sleep memory consolidation", run_id="wire-local")
    assert final["status"] == "completed"
    assert final["citations"] and set(final["citations"]) <= ALL_IDS
    assert final["literature_grounding"]["status"] in ("ok", "warnings")
    assert final["hypothesis_grounding"]["status"] in ("ok", "warnings")


def test_workflow_local_peer_reviewed_only_uses_pubmed_papers(cfg, db):
    config = cfg.model_copy(update={"retriever": "local", "ingest_db_path": db})
    final = OrchestratorWorkflow(config=config).run(
        "graph networks molecules", run_id="wire-pr", peer_reviewed_only=True
    )
    assert final["status"] == "completed"
    assert GRAPH not in final["citations"]


def test_workflow_local_missing_database_fails_at_construction(cfg, tmp_path):
    config = cfg.model_copy(update={"retriever": "local", "ingest_db_path": tmp_path / "x.db"})
    with pytest.raises(LocalRetrieverError, match="No paper database found"):
        OrchestratorWorkflow(config=config)
    assert not (tmp_path / "x.db").exists()


def test_workflow_explicit_retrieve_fn_wins_over_local_config(cfg, tmp_path):
    calls = []

    def retrieve(query, k=5, filters=None):
        calls.append((query, k, filters))
        return default_mock_retrieve(query, k, filters)

    config = cfg.model_copy(update={"retriever": "local", "ingest_db_path": tmp_path / "x.db"})
    wf = OrchestratorWorkflow(config=config, retrieve_fn=retrieve)  # no database needed
    assert wf.retriever_info == {"retriever": "custom"}
    assert wf.literature_agent.retrieve_fn is retrieve
    assert wf.run("sleep", run_id="wire-custom")["status"] == "completed"
    assert calls


def test_workflow_rag_top_k_reaches_the_retriever(cfg):
    calls = []

    def retrieve(query, k=5, filters=None):
        calls.append(k)
        return default_mock_retrieve(query, k, filters)

    wf = OrchestratorWorkflow(config=cfg.model_copy(update={"rag_top_k": 2}), retrieve_fn=retrieve)
    wf.run("sleep", run_id="wire-topk")
    assert calls and set(calls) == {2}


def test_workflow_config_budget_reaches_both_agents_and_prompts(cfg, db):
    config = cfg.model_copy(
        update={
            "retriever": "local",
            "ingest_db_path": db,
            "context_max_chunks": 1,
            "context_max_words": 400,
            "context_max_chunks_per_paper": 1,
        }
    )
    wf = OrchestratorWorkflow(config=config)
    expected = ContextBudget(max_words=400, max_chunks=1, max_chunks_per_paper=1)
    assert wf.literature_agent.context_budget == expected
    assert wf.hypothesis_agent.context_budget == expected

    llm = RecordingLLM(config)
    wf.literature_agent.llm = llm
    wf.hypothesis_agent.llm = llm
    final = wf.run("sleep memory recall", run_id="wire-budget")

    assert final["status"] == "completed"
    assert final["literature_context"]["budget"]["max_chunks"] == 1
    assert len(final["literature_context"]["selected"]) == 1
    assert final["literature_context"]["retrieved"] == 3
    (selected,) = final["literature_context"]["selected"]
    assert ids_in(llm.prompts["literature_reviewer"][0]) == {selected}
    assert ids_in(llm.prompts["hypothesis_generator"][0]) == {selected}


def test_workflow_explicit_context_budget_wins_over_config(cfg):
    budget = ContextBudget(max_words=50, max_chunks=2, max_chunks_per_paper=None)
    wf = OrchestratorWorkflow(config=cfg, context_budget=budget)
    assert wf.literature_agent.context_budget is budget
    assert wf.hypothesis_agent.context_budget is budget


def test_workflow_unlimited_per_paper_setting_reaches_the_budget(cfg):
    wf = OrchestratorWorkflow(config=cfg.model_copy(update={"context_max_chunks_per_paper": None}))
    assert wf.literature_agent.context_budget.max_chunks_per_paper is None


# ---- CLI ---------------------------------------------------------------------------------------


def test_cli_local_retriever_reports_retriever_and_grounding(cli_env, capsys, db):
    code, out = run_cli(
        capsys, "--topic", "sleep memory", "--run-id", "cli-l1", "--retriever", "local",
        "--db", str(db), "--mock",
    )  # fmt: skip
    assert code == 0
    assert out["status"] == "completed" and out["run_id"] == "cli-l1"
    assert out["retriever"]["retriever"] == "local"
    assert out["retriever"]["papers"] == 3 and out["retriever"]["db_path"] == str(db)
    assert "not semantic" in out["retriever"]["retrieval"]
    grounding = out["grounding"]
    assert grounding["literature"]["status"] in ("ok", "warnings")
    assert grounding["literature"]["errors"] == 0
    assert grounding["hypothesis"]["status"] in ("ok", "warnings")
    assert "not a check of factual truth" in grounding["note"]
    assert (cli_env / "ckpts" / "cli-l1.json").is_file()
    assert (cli_env / "logs" / "run_cli-l1.jsonl").is_file()


def test_cli_local_retriever_from_environment(cli_env, capsys, monkeypatch, db):
    monkeypatch.setenv("RETRIEVER", "local")
    monkeypatch.setenv("INGEST_DB_PATH", str(db))
    code, out = run_cli(capsys, "--topic", "sleep memory", "--run-id", "cli-env")
    assert code == 0
    assert out["retriever"]["retriever"] == "local"


def test_cli_flag_overrides_environment_retriever(cli_env, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("RETRIEVER", "local")
    monkeypatch.setenv("INGEST_DB_PATH", str(tmp_path / "missing.sqlite3"))
    code, out = run_cli(capsys, "--topic", "sleep", "--run-id", "cli-ov", "--retriever", "mock")
    assert code == 0
    assert out["retriever"] == {"retriever": "mock"}


def test_cli_default_output_is_backward_compatible(cli_env, capsys):
    code, out = run_cli(capsys, "--topic", "sleep", "--run-id", "cli-old", "--mock")
    assert code == 0
    for key in (
        "run_id",
        "status",
        "iteration",
        "hypothesis",
        "critic_verdict",
        "abstract_text",
        "log_file",
    ):
        assert key in out
    assert out["retriever"] == {"retriever": "mock"}
    assert out["log_file"] == str(cli_env / "logs" / "run_cli-old.jsonl")


def test_cli_generates_a_run_id_when_none_is_given(cli_env, capsys):
    code, out = run_cli(capsys, "--topic", "sleep", "--mock")
    assert code == 0
    assert re.fullmatch(r"[0-9a-f]{8}", out["run_id"])
    assert (cli_env / "ckpts" / f"{out['run_id']}.json").is_file()


def test_cli_missing_database_prints_json_error_with_hint(cli_env, capsys, tmp_path):
    missing = tmp_path / "missing.sqlite3"
    code, out = run_cli(
        capsys, "--topic", "sleep", "--retriever", "local", "--db", str(missing), "--mock"
    )
    assert code == 1
    assert out["status"] == "error" and out["stage"] == "retriever"
    assert out["retriever"] == "local" and out["db"] == str(missing)
    assert "python -m ingestion" in out["error"]
    assert re.fullmatch(r"[0-9a-f]{8}", out["run_id"])
    assert not missing.exists()


def test_cli_empty_database_prints_json_error_with_hint(cli_env, capsys, tmp_path):
    path = empty_db(tmp_path / "empty.sqlite3")
    code, out = run_cli(
        capsys, "--topic", "sleep", "--run-id", "cli-e", "--retriever", "local", "--db", str(path)
    )
    assert code == 1
    assert out["run_id"] == "cli-e" and out["stage"] == "retriever"
    assert "holds no papers" in out["error"] and "python -m ingestion" in out["error"]


def test_cli_grounding_error_reports_and_resume_completes(cli_env, capsys, monkeypatch, db):
    monkeypatch.setattr(workflow_module, "LLMClient", BadHypothesisLLM)
    code, out = run_cli(
        capsys, "--topic", "sleep memory", "--run-id", "cli-g", "--retriever", "local",
        "--db", str(db), "--mock",
    )  # fmt: skip
    assert code == 1
    assert out["status"] == "error" and out["stage"] == "hypothesis_grounding"
    assert out["run_id"] == "cli-g"
    assert out["citation_errors"] and UNKNOWN in " ".join(out["citation_errors"])
    assert "No automatic retry" in out["note"]
    assert out["resume"] == (
        f'python -m orchestrator --resume cli-g --retriever local --db "{db}" --mock'
    )
    checkpoint = json.loads((cli_env / "ckpts" / "cli-g.json").read_text(encoding="utf-8"))
    assert checkpoint["current_step"] == "hypothesis_generation"

    monkeypatch.setattr(workflow_module, "LLMClient", LLMClient)  # a fixed LLM
    code, out = run_cli(
        capsys, "--resume", "cli-g", "--retriever", "local", "--db", str(db), "--mock"
    )
    assert code == 0
    assert out["run_id"] == "cli-g" and out["status"] == "completed"
    assert out["retriever"]["retriever"] == "local"


def test_cli_grounding_error_resume_command_without_optional_flags(cli_env, capsys, monkeypatch):
    monkeypatch.setattr(workflow_module, "LLMClient", BadHypothesisLLM)
    # The mock retriever's chunk ids do not include UNKNOWN either.
    code, out = run_cli(capsys, "--topic", "sleep", "--run-id", "cli-g2")
    assert code == 1
    assert out["resume"] == "python -m orchestrator --resume cli-g2"


def test_cli_grounding_error_is_a_value_error_subclass():
    assert issubclass(GroundingValidationError, ValueError)


def test_cli_rejects_unknown_retriever_choice(cli_env, capsys):
    with pytest.raises(SystemExit) as caught:
        cli_main(["--topic", "sleep", "--retriever", "semantic"])
    assert caught.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_invalid_environment_value_still_raises(cli_env, monkeypatch):
    monkeypatch.setenv("RAG_TOP_K", "abc")
    with pytest.raises(ValueError, match="RAG_TOP_K must be a whole number"):
        cli_main(["--topic", "sleep", "--mock"])


def test_cli_never_exposes_secrets(cli_env, capsys, monkeypatch, db, tmp_path):
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)

    outputs = []
    args = ["--topic", "sleep", "--run-id", "cli-s1", "--retriever", "local", "--db", str(db)]
    assert cli_main([*args, "--mock"]) == 0
    outputs.append(capsys.readouterr())
    assert cli_main(["--topic", "sleep", "--retriever", "local", "--db", str(tmp_path / "no")]) == 1
    outputs.append(capsys.readouterr())
    monkeypatch.setattr(workflow_module, "LLMClient", BadHypothesisLLM)
    assert cli_main(["--topic", "sleep", "--run-id", "cli-s2", "--mock"]) == 1
    outputs.append(capsys.readouterr())

    text = "\n".join(o.out + o.err for o in outputs)
    text += all_files_text(cli_env / "logs", cli_env / "ckpts")
    assert "cli-s1" in text and "cli-s2" in text  # the outputs really were captured
    assert not any(secret in text for secret in SECRETS.values())


# ---- .env.example ------------------------------------------------------------------------------


def env_example() -> dict[str, str]:
    values = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    return values


def test_env_example_lists_every_setting_load_config_reads():
    listed = env_example()
    missing = set(ENV_NAMES.values()) - set(listed)
    assert not missing, f".env.example is missing {sorted(missing)}"
    for name in EXTRA_ENV:
        assert name in listed


def test_env_example_defaults_match_the_config_defaults(monkeypatch, tmp_path):
    for name, value in env_example().items():
        monkeypatch.setenv(name, value)
    assert load(monkeypatch, tmp_path).model_dump() == OrchestratorConfig().model_dump()


def test_env_example_holds_no_secret_values():
    listed = env_example()
    for name in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "NCBI_API_KEY", "NCBI_EMAIL", "NCBI_TOOL"):
        assert listed[name] == "", f"{name} must be left empty in .env.example"
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "@" not in text  # no real contact email
    assert "not semantic" in text.lower()  # documents what FakeEmbedder retrieval is


# ---- fresh-process imports ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    ["rag.factory", "orchestrator.cli", "orchestrator.workflow", "orchestrator", "rag"],
)
def test_module_imports_in_a_fresh_process(module):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_rag_factory_first_then_workflow_in_a_fresh_process():
    code = (
        "import rag.factory, orchestrator.workflow, orchestrator.cli;"
        "print(rag.factory.build_local_retriever.__name__)"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "build_local_retriever"
