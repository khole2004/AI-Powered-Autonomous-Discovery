"""Integration of Module 2 RAG (context + grounding) with the Literature Reviewer and
Hypothesis Generator agents (Task 10).

Mock LLM mode is used as-is. "Real" LLM behaviour is simulated without network or
API keys by `ScriptedLLM`, which returns scripted text and records every prompt.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ingestion.metadata_store import MetadataStore
from ingestion.models import PaperRecord
from ingestion.pipeline import IngestionPipeline
from orchestrator.agents import HypothesisGeneratorAgent, LiteratureReviewerAgent
from orchestrator.agents.hypothesis_generator import GroundingValidationError
from orchestrator.checkpoint import CheckpointManager
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import LogEvent, RetrievedChunk
from orchestrator.llm_client import LLMClient, LLMResponse
from orchestrator.logger import RunLogger
from orchestrator.state import create_initial_state
from orchestrator.workflow import OrchestratorWorkflow
from rag.context import CITATION_INSTRUCTIONS, ContextBudget, build_context
from rag.embeddings import FakeEmbedder
from rag.grounding import GROUNDING_NOTE
from rag.retriever import Retriever

SRC = Path(__file__).resolve().parents[1] / "src"
SLEEP = "pubmed:111#c0"
RECALL = "pubmed:222#c0"
GRAPH = "arxiv:2611.00042#c3"  # not the example id used in CITATION_INSTRUCTIONS
FIGURE = "module4:run-7#fig2"


# ---- helpers -----------------------------------------------------------------------------------


def chunk(chunk_id: str, text: str, score: float = 0.5, **extra) -> RetrievedChunk:
    paper_id = extra.pop("paper_id", chunk_id.rsplit("#", 1)[0])
    source = extra.pop("source", paper_id.split(":", 1)[0])
    return RetrievedChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        title=extra.pop("title", f"Title of {paper_id}"),
        source=source,
        peer_reviewed=extra.pop("peer_reviewed", source == "pubmed"),
        published="2024-03",
        text=text,
        score=score,
        url=f"https://example.org/{paper_id}",
    )


CHUNKS = [
    chunk(SLEEP, "Slow wave sleep strengthens memory consolidation in 24 adults.", 0.9),
    chunk(RECALL, "Sleep deprivation reduces recall accuracy across 3 nights.", 0.8),
    chunk(GRAPH, "Message passing graph networks predict molecular properties.", 0.7),
]


def fixed_retriever(chunks):
    calls = []

    def retrieve(query, k=5, filters=None):
        calls.append((query, k, filters))
        found = [
            c for c in chunks if not (filters and filters.get("peer_reviewed")) or c.peer_reviewed
        ]
        return found[:k]

    retrieve.calls = calls
    return retrieve


class ScriptedLLM(LLMClient):
    """Returns scripted text per agent (else the normal mock) and records prompts."""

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


@pytest.fixture
def cfg(tmp_path) -> OrchestratorConfig:
    return OrchestratorConfig(
        llm_provider="mock",
        log_dir=tmp_path / "logs",
        checkpoint_dir=tmp_path / "ckpts",
        output_dir=tmp_path / "outputs",
    )


def logger(cfg: OrchestratorConfig, run_id: str = "rag10") -> RunLogger:
    return RunLogger(run_id=run_id, log_dir=cfg.log_dir)


def review(cfg, chunks=CHUNKS, *, llm=None, budget=None, peer_reviewed_only=False):
    agent = LiteratureReviewerAgent(
        config=cfg,
        retrieve_fn=fixed_retriever(chunks),
        llm_client=llm or ScriptedLLM(cfg),
        context_budget=budget,
    )
    state = create_initial_state("rag10", "sleep and memory", peer_reviewed_only=peer_reviewed_only)
    return agent, agent.run(state, logger(cfg))


def hypothesis_json(**overrides) -> str:
    data = {
        "hypothesis_id": "h-001",
        "statement": "Extra slow wave sleep improves next-day recall in adults.",
        "rationale": (
            f"Slow wave sleep strengthens memory consolidation [{SLEEP}] and sleep "
            f"deprivation reduces recall accuracy [{RECALL}]."
        ),
        "supporting_chunks": [SLEEP, RECALL],
        "experiment_plan": "Compare recall after extra versus normal sleep over 10 seeds.",
    }
    data.update(overrides)
    return json.dumps(data)


def generate(cfg, state, text: str | None = None):
    llm = ScriptedLLM(cfg, {"hypothesis_generator": text} if text is not None else None)
    agent = HypothesisGeneratorAgent(config=cfg, llm_client=llm)
    return llm, agent.run(state, logger(cfg))


def issue_codes(report: dict) -> list[str]:
    return [i["code"] for i in report["issues"]]


# ---- Literature Reviewer -----------------------------------------------------------------------


def test_reviewer_prompt_carries_instructions_and_full_context_blocks(cfg):
    llm = ScriptedLLM(cfg)
    _, state = review(cfg, llm=llm)
    (prompt,) = llm.prompts["literature_reviewer"]
    assert CITATION_INSTRUCTIONS in prompt
    assert build_context(CHUNKS).text in prompt
    for c in CHUNKS:
        assert f"[{c.chunk_id}]" in prompt and c.text in prompt
    assert state["citations"] == [SLEEP, RECALL, GRAPH]


def test_reviewer_state_has_context_and_grounding(cfg):
    _, state = review(cfg)
    assert state["retrieved_chunks"] == [c.model_dump() for c in CHUNKS]
    context = state["literature_context"]
    assert context["selected"] == [SLEEP, RECALL, GRAPH]
    assert context["retrieved"] == 3 and context["dropped"] == []
    assert context["budget"] == ContextBudget().model_dump()
    grounding = state["literature_grounding"]
    assert grounding["status"] == "ok" and grounding["note"] == GROUNDING_NOTE
    assert state["errors"] == []
    json.dumps(state)  # checkpoint-safe


def test_reviewer_keeps_only_selected_chunks_and_records_dropped(cfg):
    one_block = len(build_context(CHUNKS[:1]).text.split())
    llm = ScriptedLLM(cfg)
    _, state = review(cfg, llm=llm, budget=ContextBudget(max_words=one_block + 5))
    assert state["citations"] == [SLEEP]
    assert [c["chunk_id"] for c in state["retrieved_chunks"]] == [SLEEP]
    dropped = state["literature_context"]["dropped"]
    assert [(d["chunk_id"], d["reason"]) for d in dropped] == [
        (RECALL, "over_budget"),
        (GRAPH, "over_budget"),
    ]
    prompt = llm.prompts["literature_reviewer"][0]
    assert RECALL not in prompt and GRAPH not in prompt


def test_reviewer_removes_duplicate_texts(cfg):
    preprint = chunk("arxiv:2601.00009#c0", CHUNKS[0].text, CHUNKS[0].score)  # same score
    _, state = review(cfg, [preprint, *CHUNKS])
    assert state["citations"] == [SLEEP, RECALL, GRAPH]  # peer-reviewed copy wins the tie
    assert state["literature_context"]["dropped"] == [
        {"chunk_id": "arxiv:2601.00009#c0", "reason": "duplicate_text", "duplicate_of": SLEEP}
    ]


def test_reviewer_passes_chart_summary_chunks_through(cfg):
    figure = chunk(
        FIGURE,
        "Bar chart: recall accuracy 0.82 after sleep.",
        0.95,
        paper_id="module4:run-7",
        source="chart_summary",
    )
    llm = ScriptedLLM(cfg)
    _, state = review(cfg, [figure, *CHUNKS], llm=llm)
    assert state["citations"][0] == FIGURE
    assert state["retrieved_chunks"][0]["source"] == "chart_summary"
    assert f"[{FIGURE}]" in llm.prompts["literature_reviewer"][0]
    assert state["literature_grounding"]["status"] == "ok"


def test_reviewer_raises_when_nothing_fits_the_budget(cfg):
    with pytest.raises(ValueError, match="No literature chunks fit the context budget"):
        review(cfg, budget=ContextBudget(max_words=5))


def test_reviewer_still_raises_when_nothing_is_retrieved(cfg):
    with pytest.raises(ValueError, match="No literature chunks retrieved"):
        review(cfg, [])


def test_reviewer_records_citation_errors_and_continues(cfg):
    summary = (
        f"Slow wave sleep strengthens memory consolidation [{SLEEP}]. "
        "Napping doubles recall in children [pubmed:999#c0]. "
        f"Graph networks predict molecular properties [{GRAPH} and others]."
    )
    _, state = review(cfg, llm=ScriptedLLM(cfg, {"literature_reviewer": summary}))
    grounding = state["literature_grounding"]
    assert grounding["status"] == "errors"
    assert {"unknown_citation", "malformed_citation"} <= set(issue_codes(grounding))
    (message,) = state["errors"]
    assert "literature_reviewer" in message and "pubmed:999#c0" in message
    assert state["current_step"] == "hypothesis_generation"
    assert state["literature_summary"] == summary
    assert state["citations"] == [SLEEP, RECALL, GRAPH]  # only real context ids


def test_reviewer_warnings_do_not_touch_state_errors(cfg):
    summary = (
        f"Slow wave sleep strengthens memory consolidation [{SLEEP}]. "
        "Coffee helps students pass exams."
    )
    _, state = review(cfg, llm=ScriptedLLM(cfg, {"literature_reviewer": summary}))
    grounding = state["literature_grounding"]
    assert grounding["status"] == "warnings"
    assert "uncited_claim" in issue_codes(grounding)
    assert "unused_chunk" in issue_codes(grounding)
    assert state["errors"] == []


def test_reviewer_log_event_keeps_its_fields(cfg):
    review(cfg)
    (event,) = logger(cfg).read_events()
    assert isinstance(event, LogEvent)
    assert event.citations == [SLEEP, RECALL, GRAPH]
    assert "selected=3" in event.output_summary
    assert "grounding: 0 errors, 0 warnings" in event.output_summary


def test_reviewer_peer_reviewed_filter_is_unchanged(cfg):
    agent, state = review(cfg, peer_reviewed_only=True)
    assert agent.retrieve_fn.calls == [("sleep and memory", 5, {"peer_reviewed": True})]
    assert state["citations"] == [SLEEP, RECALL]


# ---- Hypothesis Generator ----------------------------------------------------------------------


@pytest.fixture
def reviewed(cfg):
    return review(cfg)[1]


def test_mock_hypothesis_gets_only_a_weak_support_warning(cfg, reviewed):
    _, state = generate(cfg, reviewed)
    grounding = state["hypothesis_grounding"]
    assert grounding["status"] == "warnings"
    assert issue_codes(grounding) == ["weak_support"]
    assert state["hypothesis"]["supporting_chunks"] == [SLEEP, RECALL, GRAPH]
    assert state["current_step"] == "code_execution"


def test_hypothesis_prompt_carries_instructions_and_the_same_context(cfg, reviewed):
    llm, _ = generate(cfg, reviewed)
    (prompt,) = llm.prompts["hypothesis_generator"]
    assert CITATION_INSTRUCTIONS in prompt
    assert build_context(reviewed["retrieved_chunks"]).text in prompt
    assert "Return JSON matching Hypothesis." in prompt


def test_well_grounded_hypothesis_is_ok(cfg, reviewed):
    _, state = generate(cfg, reviewed, hypothesis_json())
    assert state["hypothesis_grounding"]["status"] == "ok"
    assert state["hypothesis_grounding"]["issues"] == []
    assert state["hypothesis_grounding"]["note"] == GROUNDING_NOTE


def test_code_fenced_json_is_accepted(cfg, reviewed):
    _, state = generate(cfg, reviewed, f"```json\n{hypothesis_json()}\n```")
    assert state["hypothesis"]["hypothesis_id"] == "h-001"


def test_rationale_id_missing_from_supporting_chunks_is_a_warning(cfg, reviewed):
    _, state = generate(cfg, reviewed, hypothesis_json(supporting_chunks=[SLEEP]))
    grounding = state["hypothesis_grounding"]
    assert grounding["status"] == "warnings"
    assert issue_codes(grounding) == ["not_in_supporting_chunks"]


def test_unsupported_numbers_are_a_warning(cfg, reviewed):
    rationale = f"Slow wave sleep strengthens memory consolidation in 240 adults [{SLEEP}]."
    _, state = generate(
        cfg, reviewed, hypothesis_json(rationale=rationale, supporting_chunks=[SLEEP])
    )
    assert issue_codes(state["hypothesis_grounding"]) == ["unsupported_numbers"]


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"rationale": "Slow wave sleep strengthens memory [pubmed:999#c0]."}, "unknown_citation"),
        (
            {"rationale": f"Slow wave sleep strengthens memory [{SLEEP} and more]."},
            "malformed_citation",
        ),
        ({"supporting_chunks": [SLEEP, "pubmed:111#c5"]}, "unknown_supporting_chunk"),
    ],
)
def test_citation_errors_reject_the_hypothesis(cfg, reviewed, overrides, code):
    with pytest.raises(GroundingValidationError) as info:
        generate(cfg, reviewed, hypothesis_json(**overrides))
    error = info.value
    assert isinstance(error, ValueError)
    assert code in [i.code for i in error.report.errors]
    assert error.summary["status"] == "errors"
    assert "failed citation validation" in str(error)


def test_chunks_dropped_by_the_budget_cannot_be_cited(cfg):
    one_block = len(build_context(CHUNKS[:1]).text.split())
    _, state = review(cfg, budget=ContextBudget(max_words=one_block + 5))
    with pytest.raises(GroundingValidationError):
        generate(cfg, state, hypothesis_json())  # cites RECALL, which was dropped


def test_state_without_retrieved_chunks_skips_grounding(cfg):
    state = create_initial_state("old", "sleep")
    state["citations"] = [SLEEP]
    state.pop("hypothesis_grounding")
    _, updated = generate(cfg, state)
    assert updated["hypothesis_grounding"]["status"] == "skipped"
    assert updated["hypothesis"]["supporting_chunks"] == [SLEEP]


def test_hypothesis_log_event_reports_grounding_counts(cfg, reviewed):
    generate(cfg, reviewed)
    event = logger(cfg).read_events()[-1]
    assert event.agent == "hypothesis_generator"
    assert event.output_summary.endswith("(grounding: 0 errors, 1 warnings)")
    assert event.citations == [SLEEP, RECALL, GRAPH]


# ---- workflow ----------------------------------------------------------------------------------


def test_mock_workflow_completes_and_checkpoints_grounding(cfg):
    final = OrchestratorWorkflow(config=cfg).run("Sparse fine-tuning", run_id="wf10")
    assert final["status"] == "completed"
    assert final["literature_grounding"]["status"] == "ok"
    assert final["hypothesis_grounding"]["status"] == "warnings"
    assert final["literature_context"]["selected"] == final["citations"]

    saved = json.loads((cfg.checkpoint_dir / "wf10.json").read_text(encoding="utf-8"))
    for key in ("literature_context", "literature_grounding", "hypothesis_grounding"):
        assert saved[key] == final[key]
    fields = set(LogEvent.model_fields)
    for line in (cfg.log_dir / "run_wf10.jsonl").read_text(encoding="utf-8").splitlines():
        assert set(json.loads(line)) == fields


def test_workflow_stops_on_invented_hypothesis_citation_and_can_resume(cfg):
    wf = OrchestratorWorkflow(config=cfg)
    wf.hypothesis_agent.llm = ScriptedLLM(
        cfg, {"hypothesis_generator": hypothesis_json(supporting_chunks=["pubmed:404#c0"])}
    )
    with pytest.raises(GroundingValidationError):
        wf.run("Sparse fine-tuning", run_id="wf10b")
    saved = CheckpointManager(cfg.checkpoint_dir).load("wf10b")
    assert saved["current_step"] == "hypothesis_generation"
    assert saved["literature_grounding"]["status"] == "ok"

    wf.hypothesis_agent.llm = wf.llm_client  # e.g. a corrected model: plain mock mode
    resumed = wf.resume("wf10b")
    assert resumed["status"] == "completed"


def test_old_checkpoint_without_new_keys_resumes(cfg):
    state = create_initial_state("old10", "sleep")
    for key in ("literature_context", "literature_grounding", "hypothesis_grounding"):
        state.pop(key)
    state.update(
        retrieved_chunks=[c.model_dump() for c in CHUNKS],
        citations=[SLEEP, RECALL, GRAPH],
        literature_summary="Old summary.",
        current_step="hypothesis_generation",
    )
    CheckpointManager(cfg.checkpoint_dir).save(state)
    resumed = OrchestratorWorkflow(config=cfg).resume("old10")
    assert resumed["status"] == "completed"
    assert resumed["hypothesis_grounding"]["status"] == "warnings"


def test_workflow_with_a_real_retriever_over_ingested_papers(cfg, tmp_path):
    papers = [
        PaperRecord.model_validate(
            {
                "source": "pubmed",
                "external_id": "990000001",
                "title": "Sleep and memory consolidation",
                "abstract": "Slow wave sleep strengthens memory consolidation in adults.",
                "published": "2024-03",
            }
        ),
        PaperRecord.model_validate(
            {
                "source": "arxiv",
                "external_id": "2610.01234v1",
                "title": "Graph networks for molecules",
                "abstract": "Message passing networks predict molecular properties.",
                "published": "2024-03",
            }
        ),
    ]
    embedder = FakeEmbedder(dimension=256)
    with MetadataStore(tmp_path / "papers.sqlite3") as store:
        pipeline = IngestionPipeline.with_memory_store(store, embedder)
        pipeline.ingest_papers(papers)
        retriever = Retriever(embedder, pipeline.vector_store)

        final = OrchestratorWorkflow(config=cfg, retrieve_fn=retriever).run(
            "sleep memory consolidation", run_id="wf10c", peer_reviewed_only=True
        )
    assert final["status"] == "completed"
    assert final["citations"] == ["pubmed:990000001#c0"]
    assert final["hypothesis"]["supporting_chunks"] == ["pubmed:990000001#c0"]
    # Real chunks read "Title. Abstract ..."; the mock summary cites once after the
    # whole chunk, so the title sentence is uncited: a warning, never an error.
    grounding = final["literature_grounding"]
    assert grounding["status"] == "warnings"
    assert set(issue_codes(grounding)) == {"uncited_claim"}
    assert final["errors"] == []


# ---- imports -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "rag.context",
        "rag.grounding",
        "rag.retriever",
        "rag.vector_store",
        "orchestrator",
        "orchestrator.agents.literature_reviewer",
        "orchestrator.agents.hypothesis_generator",
        "ingestion.pipeline",
    ],
)
def test_module_imports_first_in_a_fresh_process(module):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
