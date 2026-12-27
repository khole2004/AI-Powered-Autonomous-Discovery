"""Tests for the retriever (Module 2, Task 7).

A hand-made `MapEmbedder` returns fixed unit vectors, so similarities and scores are
exact. End-to-end tests use Task 5's FakeEmbedder with real Task 1 chunks. Nothing
touches the network and no backend is installed.
"""

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from ingestion.chunker import chunk_paper
from ingestion.models import PaperRecord
from orchestrator.adapters import RetrieverFn
from orchestrator.agents import LiteratureReviewerAgent
from orchestrator.config import OrchestratorConfig
from orchestrator.contracts import RetrievedChunk
from orchestrator.logger import RunLogger
from orchestrator.state import create_initial_state
from rag.embeddings import FakeEmbedder
from rag.retriever import (
    SIMILARITY_TOLERANCE,
    Retriever,
    check_k,
    check_query,
    similarity_to_score,
    to_search_filter,
)
from rag.vector_store import (
    ChunkMetadata,
    IncompatibleEmbedderError,
    InMemoryVectorStore,
    SearchFilter,
    SearchHit,
    VectorRecord,
    VectorStoreError,
)

DIM = 4
MODEL = "test-model-d4"


def unit(*values: float) -> tuple[float, ...]:
    padded = list(values) + [0.0] * (DIM - len(values))
    length = math.sqrt(sum(v * v for v in padded))
    return tuple(v / length for v in padded)


def angle(degrees: float) -> tuple[float, ...]:
    """Unit vector whose similarity to unit(1) is cos(degrees)."""
    radians = math.radians(degrees)
    return unit(math.cos(radians), math.sin(radians))


QUERY_TEXT = "sleep and memory"
QUERY = unit(1.0)


class MapEmbedder:
    """Embedder returning fixed vectors; counts calls so tests can see it was skipped."""

    def __init__(self, vectors=None, *, model_name: str = MODEL, dimension: int = DIM):
        self.vectors = {QUERY_TEXT: QUERY, **(vectors or {})}
        self.model_name = model_name
        self.dimension = dimension
        self.calls: list[str] = []

    def embed_text(self, text: str) -> tuple[float, ...]:
        self.calls.append(text)
        return self.vectors.get(text, QUERY)

    def embed_texts(self, texts):
        return [self.embed_text(t) for t in texts]


def meta(
    paper: str = "pubmed:1",
    index: int = 0,
    *,
    section: str = "abstract",
    peer_reviewed: bool | None = None,
) -> ChunkMetadata:
    source = paper.split(":", 1)[0]
    return ChunkMetadata(
        chunk_id=f"{paper}#c{index}",
        paper_id=paper,
        index=index,
        section=section,
        text=f"text of {paper} chunk {index}",
        title=f"Title of {paper}",
        source=source,
        peer_reviewed=(source == "pubmed") if peer_reviewed is None else peer_reviewed,
        published="2024-03",
        url=f"https://example.org/{paper}",
    )


def record(paper: str = "pubmed:1", index: int = 0, vector=None, **kwargs) -> VectorRecord:
    return VectorRecord(metadata=meta(paper, index, **kwargs), vector=vector or QUERY)


def chart(chunk_id: str = "module4:run-7#fig2", vector=None) -> VectorRecord:
    return VectorRecord(
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            paper_id="module4:run-7",
            section="figure",
            text="Bar chart: accuracy by model.",
            title="Figure 2",
            source="chart_summary",
            peer_reviewed=False,
            published="2026",
            url="https://example.org/fig2",
        ),
        vector=vector or QUERY,
    )


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore(dimension=DIM, model_name=MODEL)


@pytest.fixture
def embedder() -> MapEmbedder:
    return MapEmbedder()


@pytest.fixture
def retriever(embedder, store) -> Retriever:
    return Retriever(embedder, store)


def ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def mixed_store(store: InMemoryVectorStore) -> InMemoryVectorStore:
    """PubMed (peer reviewed), ArXiv (not), ArXiv with journal_ref, and a chart."""
    store.add(
        [
            record("pubmed:1", 0, angle(10)),
            record("pubmed:1", 1, angle(50), section="body"),
            record("pubmed:2", 0, angle(30)),
            record("arxiv:2610.01234", 0, angle(5)),
            record("arxiv:2610.01234", 1, angle(70), section="body"),
            record("arxiv:2601.00001", 0, angle(40), peer_reviewed=True),
            chart(vector=angle(20)),
        ]
    )
    return store


# ---- similarity_to_score -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("similarity", "score"),
    [(-1.0, 0.0), (-0.5, 0.25), (0.0, 0.5), (0.5, 0.75), (1.0, 1.0), (1, 1.0), (0, 0.5)],
)
def test_similarity_to_score_uses_the_contract_formula(similarity, score):
    assert similarity_to_score(similarity) == score
    assert type(similarity_to_score(similarity)) is float


def test_similarity_to_score_clamps_tiny_rounding_overshoot():
    assert similarity_to_score(1.0 + SIMILARITY_TOLERANCE / 2) == 1.0
    assert similarity_to_score(-1.0 - SIMILARITY_TOLERANCE / 2) == 0.0


def test_similarity_to_score_is_monotonic():
    values = [-1.0 + i / 500 for i in range(1001)]
    scores = [similarity_to_score(v) for v in values]
    assert scores == sorted(scores)
    assert all(0.0 <= s <= 1.0 for s in scores)


@pytest.mark.parametrize("bad", [1.01, -1.01, 2.0, -3])
def test_similarity_to_score_refuses_out_of_range(bad):
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        similarity_to_score(bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_similarity_to_score_refuses_non_finite(bad):
    with pytest.raises(ValueError, match="finite"):
        similarity_to_score(bad)


@pytest.mark.parametrize("bad", [True, False, "0.5", None, [0.5]])
def test_similarity_to_score_refuses_non_numbers(bad):
    with pytest.raises(TypeError, match="number"):
        similarity_to_score(bad)


# ---- input checks ------------------------------------------------------------------------------


def test_check_query_returns_query_unchanged():
    assert check_query("  Sleep  ") == "  Sleep  "


@pytest.mark.parametrize("bad", ["", " ", "\n\t "])
def test_check_query_refuses_blank(bad):
    with pytest.raises(ValueError, match="empty"):
        check_query(bad)


@pytest.mark.parametrize("bad", [None, 5, b"sleep", ["sleep"]])
def test_check_query_refuses_non_strings(bad):
    with pytest.raises(TypeError, match="query must be a string"):
        check_query(bad)


@pytest.mark.parametrize("good", [1, 5, 10_000])
def test_check_k_accepts_positive_ints(good):
    assert check_k(good) == good


@pytest.mark.parametrize("bad", [0, -1])
def test_check_k_refuses_less_than_one(bad):
    with pytest.raises(ValueError, match="at least 1"):
        check_k(bad)


@pytest.mark.parametrize("bad", [True, False, 5.0, "5", None])
def test_check_k_refuses_non_ints(bad):
    with pytest.raises(TypeError, match="k must be an int"):
        check_k(bad)


def test_to_search_filter_accepts_none_dicts_and_filters():
    assert to_search_filter(None) is None
    built = SearchFilter(peer_reviewed=True)
    assert to_search_filter(built) is built
    assert to_search_filter({"peer_reviewed": True}) == built
    assert to_search_filter({}) == SearchFilter()


@pytest.mark.parametrize("bad", ["peer_reviewed", ["peer_reviewed"], 1, ("sources", "arxiv")])
def test_to_search_filter_refuses_other_types(bad):
    with pytest.raises(TypeError, match="filters must be"):
        to_search_filter(bad)


# ---- construction ------------------------------------------------------------------------------


def test_retriever_exposes_embedder_and_store(embedder, store):
    r = Retriever(embedder, store)
    assert r.embedder is embedder
    assert r.store is store
    assert repr(r) == f"Retriever(model_name={MODEL!r}, dimension={DIM})"


@pytest.mark.parametrize(
    "bad_embedder",
    [MapEmbedder(model_name="other-model"), MapEmbedder(dimension=8)],
    ids=["model_name", "dimension"],
)
def test_incompatible_embedder_is_refused(bad_embedder, store):
    with pytest.raises(IncompatibleEmbedderError, match="store holds 'test-model-d4'"):
        Retriever(bad_embedder, store)


def test_incompatible_embedder_error_is_a_value_error(store):
    with pytest.raises(ValueError):
        Retriever(MapEmbedder(model_name="other"), store)


def test_wrong_object_types_are_refused(embedder, store):
    with pytest.raises(TypeError, match="expected an Embedder"):
        Retriever(object(), store)
    with pytest.raises(TypeError, match="expected a VectorStore"):
        Retriever(embedder, object())
    with pytest.raises(TypeError, match="expected an Embedder"):
        Retriever(store, store)


def test_retriever_works_with_a_store_built_for_the_embedder():
    fake = FakeEmbedder(dimension=64)
    r = Retriever(fake, InMemoryVectorStore.for_embedder(fake))
    assert r.retrieve("anything") == []


# ---- results -----------------------------------------------------------------------------------


def test_results_are_contract_objects_with_converted_scores(retriever, store):
    store.add([record("pubmed:1", 0, angle(60)), record("pubmed:2", 0, angle(0))])
    chunks = retriever.retrieve(QUERY_TEXT)
    assert all(type(c) is RetrievedChunk for c in chunks)
    assert ids(chunks) == ["pubmed:2#c0", "pubmed:1#c0"]
    assert chunks[0].score == pytest.approx(1.0)
    assert chunks[1].score == pytest.approx((math.cos(math.radians(60)) + 1) / 2)  # 0.75


def test_result_fields_come_from_the_stored_metadata(retriever, store):
    stored = record("pubmed:1", 3, section="body")
    store.add([stored])
    (chunk,) = retriever.retrieve(QUERY_TEXT)
    assert chunk == stored.metadata.to_retrieved_chunk(chunk.score)
    assert chunk.model_dump() == {
        "chunk_id": "pubmed:1#c3",
        "paper_id": "pubmed:1",
        "title": "Title of pubmed:1",
        "source": "pubmed",
        "peer_reviewed": True,
        "published": "2024-03",
        "text": "text of pubmed:1 chunk 3",
        "score": 1.0,
        "url": "https://example.org/pubmed:1",
    }


def test_opposite_and_orthogonal_vectors_score_zero_and_half(retriever, store):
    store.add([record("pubmed:1", 0, angle(180)), record("pubmed:2", 0, angle(90))])
    chunks = retriever.retrieve(QUERY_TEXT)
    assert ids(chunks) == ["pubmed:2#c0", "pubmed:1#c0"]
    assert chunks[0].score == pytest.approx(0.5)
    assert chunks[1].score == pytest.approx(0.0, abs=1e-12)
    assert all(0.0 <= c.score <= 1.0 for c in chunks)


def test_order_and_scores_match_the_store_exactly(retriever, store):
    mixed_store(store)
    hits = store.search(QUERY, k=10)
    chunks = retriever.retrieve(QUERY_TEXT, k=10)
    assert ids(chunks) == [h.chunk_id for h in hits]
    assert [c.score for c in chunks] == [(h.similarity + 1) / 2 for h in hits]
    scores = [c.score for c in chunks]
    assert scores == sorted(scores, reverse=True)


def test_ties_keep_the_store_order(retriever, store):
    store.add([record("pubmed:1", n) for n in (10, 2, 0)] + [record("arxiv:2610.01234", 0)])
    chunks = retriever.retrieve(QUERY_TEXT, k=10)
    assert ids(chunks) == ["arxiv:2610.01234#c0", "pubmed:1#c0", "pubmed:1#c2", "pubmed:1#c10"]
    assert len({c.score for c in chunks}) == 1


def test_results_are_not_re_sorted_by_the_retriever(embedder):
    """A store's ranking is trusted as-is, even one that ranks differently."""

    class ReversedStore(InMemoryVectorStore):
        def search(self, query_vector, k=5, filters=None):
            return list(reversed(super().search(query_vector, k, filters)))

    reversed_store = ReversedStore(dimension=DIM, model_name=MODEL)
    reversed_store.add([record("pubmed:1", 0, angle(0)), record("pubmed:2", 0, angle(60))])
    chunks = Retriever(embedder, reversed_store).retrieve(QUERY_TEXT)
    assert ids(chunks) == ["pubmed:2#c0", "pubmed:1#c0"]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_k_limits_the_number_of_results(retriever, store, k):
    mixed_store(store)
    assert ids(retriever.retrieve(QUERY_TEXT, k)) == ids(retriever.retrieve(QUERY_TEXT, 10))[:k]


def test_default_k_is_five(retriever, store):
    mixed_store(store)
    assert len(retriever.retrieve(QUERY_TEXT)) == 5


def test_large_k_returns_every_matching_chunk(retriever, store):
    mixed_store(store)
    assert len(retriever.retrieve(QUERY_TEXT, k=1_000_000)) == 7


def test_empty_store_returns_empty_list(retriever):
    assert retriever.retrieve(QUERY_TEXT) == []
    assert retriever.retrieve(QUERY_TEXT, 3, {"peer_reviewed": True}) == []


def test_no_matching_filter_returns_empty_list(retriever, store):
    mixed_store(store)
    assert retriever.retrieve(QUERY_TEXT, filters={"paper_ids": ["pubmed:999"]}) == []
    assert retriever.retrieve(QUERY_TEXT, filters={"sections": ["methods"]}) == []


def test_query_is_passed_to_the_embedder_unchanged(retriever, embedder):
    retriever.retrieve("  Sleep AND memory  ")
    assert embedder.calls == ["  Sleep AND memory  "]


def test_retrieve_has_no_side_effects_on_the_store(retriever, store):
    mixed_store(store)
    before = store.records()
    retriever.retrieve(QUERY_TEXT, k=3, filters={"peer_reviewed": True})
    assert store.records() == before


def test_repeated_calls_give_identical_results(retriever, store):
    mixed_store(store)
    assert retriever.retrieve(QUERY_TEXT, 4) == retriever.retrieve(QUERY_TEXT, 4)


# ---- filters -----------------------------------------------------------------------------------


def test_literature_reviewer_peer_reviewed_filter(retriever, store):
    mixed_store(store)
    chunks = retriever.retrieve(QUERY_TEXT, 10, {"peer_reviewed": True})
    assert ids(chunks) == ["pubmed:1#c0", "pubmed:2#c0", "arxiv:2601.00001#c0", "pubmed:1#c1"]
    assert all(c.peer_reviewed for c in chunks)


def test_not_peer_reviewed_filter(retriever, store):
    mixed_store(store)
    chunks = retriever.retrieve(QUERY_TEXT, 10, {"peer_reviewed": False})
    assert ids(chunks) == ["arxiv:2610.01234#c0", "module4:run-7#fig2", "arxiv:2610.01234#c1"]


def test_filters_apply_before_top_k(retriever, store):
    """The best chunk overall (ArXiv, 5 degrees) is not peer reviewed; k=1 still finds one."""
    mixed_store(store)
    assert ids(retriever.retrieve(QUERY_TEXT, 1)) == ["arxiv:2610.01234#c0"]
    assert ids(retriever.retrieve(QUERY_TEXT, 1, {"peer_reviewed": True})) == ["pubmed:1#c0"]


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"sources": ["pubmed"]}, ["pubmed:1#c0", "pubmed:2#c0", "pubmed:1#c1"]),
        ({"sources": {"chart_summary"}}, ["module4:run-7#fig2"]),
        (
            {"sources": ("arxiv", "chart_summary")},
            [
                "arxiv:2610.01234#c0",
                "module4:run-7#fig2",
                "arxiv:2601.00001#c0",
                "arxiv:2610.01234#c1",
            ],
        ),
        ({"paper_ids": ["pubmed:1"]}, ["pubmed:1#c0", "pubmed:1#c1"]),
        ({"paper_ids": ["pubmed:2", "arxiv:2601.00001"]}, ["pubmed:2#c0", "arxiv:2601.00001#c0"]),
        ({"sections": ["body"]}, ["pubmed:1#c1", "arxiv:2610.01234#c1"]),
        ({"sections": ["figure"]}, ["module4:run-7#fig2"]),
        ({"peer_reviewed": True, "sources": ["arxiv"]}, ["arxiv:2601.00001#c0"]),
        ({"peer_reviewed": True, "sections": ["body"]}, ["pubmed:1#c1"]),
        (
            {"sources": ["arxiv"], "sections": ["abstract"], "peer_reviewed": False},
            ["arxiv:2610.01234#c0"],
        ),
        ({}, None),
        (None, None),
    ],
)
def test_dict_filters(retriever, store, filters, expected):
    mixed_store(store)
    chunks = retriever.retrieve(QUERY_TEXT, 10, filters)
    if expected is None:
        expected = ids(retriever.retrieve(QUERY_TEXT, 10))
        assert len(expected) == 7
    assert ids(chunks) == expected


def test_search_filter_instance_matches_the_dict_form(retriever, store):
    mixed_store(store)
    as_dict = retriever.retrieve(QUERY_TEXT, 10, {"sources": ["pubmed"], "sections": ["body"]})
    as_filter = retriever.retrieve(
        QUERY_TEXT, 10, SearchFilter(sources={"pubmed"}, sections={"body"})
    )
    assert as_dict == as_filter
    assert ids(as_filter) == ["pubmed:1#c1"]


def test_dict_filters_are_not_modified(retriever, store):
    mixed_store(store)
    filters = {"peer_reviewed": True, "sources": ["pubmed"]}
    retriever.retrieve(QUERY_TEXT, 10, filters)
    assert filters == {"peer_reviewed": True, "sources": ["pubmed"]}


def test_unknown_filter_key_is_refused(retriever):
    with pytest.raises(ValueError, match="unsupported filter"):
        retriever.retrieve(QUERY_TEXT, filters={"date_from": "2024"})


@pytest.mark.parametrize(
    "filters",
    [
        {"peer_reviewed": "yes"},
        {"peer_reviewed": 1},
        {"sources": "arxiv"},
        {"sources": []},
        {"sources": ["nature"]},
        {"paper_ids": 5},
        {"sections": set()},
    ],
)
def test_invalid_filter_values_are_refused(retriever, filters):
    with pytest.raises(ValidationError):
        retriever.retrieve(QUERY_TEXT, filters=filters)


# ---- bad input never reaches the embedder ------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (("",), ValueError),
        (("   ",), ValueError),
        ((None,), TypeError),
        ((b"sleep",), TypeError),
        ((QUERY_TEXT, 0), ValueError),
        ((QUERY_TEXT, -2), ValueError),
        ((QUERY_TEXT, True), TypeError),
        ((QUERY_TEXT, 2.0), TypeError),
        ((QUERY_TEXT, "5"), TypeError),
        ((QUERY_TEXT, 5, "peer_reviewed"), TypeError),
        ((QUERY_TEXT, 5, {"bogus": 1}), ValueError),
        ((QUERY_TEXT, 5, {"sources": "arxiv"}), ValueError),
    ],
)
def test_invalid_input_is_refused_before_embedding(retriever, embedder, store, args, error):
    mixed_store(store)
    with pytest.raises(error):
        retriever.retrieve(*args)
    assert embedder.calls == []


# ---- misbehaving stores ------------------------------------------------------------------------


def test_store_returning_non_hits_is_refused(embedder):
    class BadStore(InMemoryVectorStore):
        def search(self, query_vector, k=5, filters=None):
            return [{"chunk_id": "x"}]

    with pytest.raises(VectorStoreError, match="expected SearchHit"):
        Retriever(embedder, BadStore(dimension=DIM, model_name=MODEL)).retrieve(QUERY_TEXT)


def test_store_returning_too_many_hits_is_refused(embedder):
    class GreedyStore(InMemoryVectorStore):
        def search(self, query_vector, k=5, filters=None):
            return super().search(query_vector, k + 1, filters)

    greedy = GreedyStore(dimension=DIM, model_name=MODEL)
    greedy.add([record("pubmed:1", 0), record("pubmed:2", 0)])
    with pytest.raises(VectorStoreError, match="2 hits for k=1"):
        Retriever(embedder, greedy).retrieve(QUERY_TEXT, 1)


def test_store_receives_query_vector_k_and_filter(embedder):
    seen = {}

    class RecordingStore(InMemoryVectorStore):
        def search(self, query_vector, k=5, filters=None):
            seen.update(vector=query_vector, k=k, filters=filters)
            return []

    r = Retriever(embedder, RecordingStore(dimension=DIM, model_name=MODEL))
    r.retrieve(QUERY_TEXT, 7, {"peer_reviewed": True})
    assert seen == {"vector": QUERY, "k": 7, "filters": SearchFilter(peer_reviewed=True)}


def test_store_hits_with_valid_similarity_are_converted(embedder, store):
    hit = SearchHit(record=record(), similarity=-0.2)

    class FixedStore(InMemoryVectorStore):
        def search(self, query_vector, k=5, filters=None):
            return [hit]

    (chunk,) = Retriever(embedder, FixedStore(dimension=DIM, model_name=MODEL)).retrieve(QUERY_TEXT)
    assert chunk.score == pytest.approx(0.4)


# ---- chart_summary -----------------------------------------------------------------------------


def test_chart_summary_chunks_are_returned(retriever, store):
    store.add([chart("module4:run-7#fig2", angle(0)), record("pubmed:1", 0, angle(45))])
    chunks = retriever.retrieve(QUERY_TEXT)
    assert ids(chunks) == ["module4:run-7#fig2", "pubmed:1#c0"]
    figure = chunks[0]
    assert figure.source == "chart_summary"
    assert figure.paper_id == "module4:run-7"
    assert figure.peer_reviewed is False
    assert figure.score == pytest.approx(1.0)


def test_chart_summary_chunks_are_excluded_by_peer_reviewed_filter(retriever, store):
    store.add([chart(vector=angle(0)), record("pubmed:1", 0, angle(45))])
    assert ids(retriever.retrieve(QUERY_TEXT, 5, {"peer_reviewed": True})) == ["pubmed:1#c0"]


# ---- orchestrator compatibility ----------------------------------------------------------------


def test_retriever_is_a_retriever_fn(retriever, store):
    mixed_store(store)
    fn: RetrieverFn = retriever
    assert callable(fn)
    positional = fn(QUERY_TEXT, 3, {"peer_reviewed": True})
    assert positional == retriever.retrieve(QUERY_TEXT, k=3, filters={"peer_reviewed": True})
    assert fn(QUERY_TEXT, 3, None) == retriever.retrieve(QUERY_TEXT, 3)


def test_results_survive_the_literature_reviewer_revalidation(retriever, store):
    mixed_store(store)
    for chunk in retriever(QUERY_TEXT, 10, None):
        assert RetrievedChunk.model_validate(chunk) == chunk
        assert RetrievedChunk.model_validate(chunk.model_dump()) == chunk


# ---- end to end --------------------------------------------------------------------------------


def paper(source: str, external_id: str, title: str, abstract: str, **extra) -> PaperRecord:
    return PaperRecord.model_validate(
        {
            "source": source,
            "external_id": external_id,
            "title": title,
            "abstract": abstract,
            "published": "2024-03",
            **extra,
        }
    )


PAPERS = [
    paper(
        "pubmed",
        "39120411",
        "Sleep and memory consolidation",
        "Slow wave sleep strengthens memory consolidation in adults after learning.",
    ),
    paper(
        "arxiv",
        "2610.01234v2",
        "Graph neural networks for molecules",
        "Message passing networks predict molecular properties from atom graphs.",
    ),
    paper(
        "arxiv",
        "2601.00001",
        "Sleep deprivation and recall",
        "Sleep deprivation reduces memory recall in a published replication.",
        journal_ref="J Ex Sleep Res. 2024;33(3):e14012",
    ),
]


@pytest.fixture
def fake_retriever() -> Retriever:
    fake = FakeEmbedder(dimension=256)
    fake_store = InMemoryVectorStore.for_embedder(fake)
    records = []
    for p in PAPERS:
        chunks = chunk_paper(p)
        vectors = fake.embed_texts([c.text for c in chunks])
        records += [
            VectorRecord(metadata=ChunkMetadata.from_records(c, p), vector=v)
            for c, v in zip(chunks, vectors, strict=True)
        ]
    records.append(
        VectorRecord(
            metadata=ChunkMetadata(
                chunk_id="module4:run-7#fig1",
                paper_id="module4:run-7",
                section="figure",
                text="Line chart: memory recall falls as sleep deprivation increases.",
                title="Figure 1",
                source="chart_summary",
                peer_reviewed=False,
                published="2026",
                url="https://example.org/fig1",
            ),
            vector=fake.embed_text(
                "Line chart: memory recall falls as sleep deprivation increases."
            ),
        )
    )
    fake_store.upsert(records)
    return Retriever(fake, fake_store)


def test_end_to_end_ranks_relevant_papers_first(fake_retriever):
    chunks = fake_retriever.retrieve("sleep and memory consolidation", k=4)
    assert chunks[0].paper_id == "pubmed:39120411"
    assert chunks[-1].paper_id == "arxiv:2610.01234"  # the unrelated paper ranks last
    assert [c.score for c in chunks] == sorted((c.score for c in chunks), reverse=True)
    assert all(0.0 <= c.score <= 1.0 for c in chunks)


def test_end_to_end_peer_reviewed_and_source_filters(fake_retriever):
    reviewed = fake_retriever.retrieve("sleep and memory", 10, {"peer_reviewed": True})
    assert {c.paper_id for c in reviewed} == {"pubmed:39120411", "arxiv:2601.00001"}
    figures = fake_retriever.retrieve("memory recall chart", 10, {"sources": ["chart_summary"]})
    assert ids(figures) == ["module4:run-7#fig1"]


def test_end_to_end_works_inside_the_literature_reviewer(fake_retriever, tmp_path: Path):
    cfg = OrchestratorConfig(
        llm_provider="mock", log_dir=tmp_path / "logs", checkpoint_dir=tmp_path / "ckpts"
    )
    agent = LiteratureReviewerAgent(config=cfg, retrieve_fn=fake_retriever, top_k=3)
    state = create_initial_state(
        run_id="rag-task7", topic="sleep and memory", peer_reviewed_only=True
    )
    state = agent.run(state, RunLogger(run_id="rag-task7", log_dir=cfg.log_dir))
    assert len(state["retrieved_chunks"]) == 2
    assert all(c["peer_reviewed"] for c in state["retrieved_chunks"])
    assert set(state["citations"]) <= {
        c.chunk_id for c in fake_retriever("sleep and memory", 10, None)
    }
