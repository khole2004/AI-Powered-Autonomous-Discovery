"""Tests for the vector-store interface and the in-memory store (Module 2, Task 6).

Vectors are hand-made unit vectors (so similarities and ties are exact) or come from
Task 5's FakeEmbedder. Nothing touches the network and no backend is installed.
"""

import math
import random
import threading

import pytest
from pydantic import ValidationError

from ingestion.chunker import chunk_paper
from ingestion.models import ChunkRecord, PaperRecord
from orchestrator.contracts import RetrievedChunk
from rag.embeddings import FakeEmbedder, cosine_similarity
from rag.vector_store import (
    ChunkMetadata,
    DimensionMismatchError,
    DuplicateChunkError,
    IncompatibleEmbedderError,
    InMemoryVectorStore,
    InvalidVectorError,
    SearchFilter,
    SearchHit,
    VectorRecord,
    VectorStore,
    VectorStoreError,
)

DIM = 4
MODEL = "test-model-d4"


def unit(*values: float) -> tuple[float, ...]:
    """Pad to DIM and scale to unit length."""
    padded = list(values) + [0.0] * (DIM - len(values))
    length = math.sqrt(sum(v * v for v in padded))
    return tuple(v / length for v in padded)


def angle(degrees: float) -> tuple[float, ...]:
    """Unit vector in the first plane; similarity to unit(1) is cos(degrees)."""
    radians = math.radians(degrees)
    return unit(math.cos(radians), math.sin(radians))


QUERY = unit(1.0)


def meta(
    paper: str = "pubmed:1",
    index: int = 0,
    *,
    source: str | None = None,
    peer_reviewed: bool | None = None,
    section: str | None = "abstract",
    chunk_id: str | None = None,
    text: str = "chunk text",
) -> ChunkMetadata:
    source = source or paper.split(":", 1)[0]
    if peer_reviewed is None:
        peer_reviewed = source == "pubmed"
    return ChunkMetadata(
        chunk_id=chunk_id or f"{paper}#c{index}",
        paper_id=paper,
        index=index,
        section=section,
        text=text,
        title=f"Title of {paper}",
        source=source,
        peer_reviewed=peer_reviewed,
        published="2024-03",
        url=f"https://example.org/{paper}",
    )


def record(paper: str = "pubmed:1", index: int = 0, vector=None, **kwargs) -> VectorRecord:
    return VectorRecord(metadata=meta(paper, index, **kwargs), vector=vector or QUERY)


def chart(chunk_id: str, vector=None, *, paper_id: str = "module4:run-7", index: int = 0):
    return VectorRecord(
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            paper_id=paper_id,
            index=index,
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


def ids(hits: list[SearchHit]) -> list[str]:
    return [h.chunk_id for h in hits]


def sample_paper(source: str = "pubmed", **overrides) -> PaperRecord:
    data = {
        "source": source,
        "external_id": "39120411" if source == "pubmed" else "2610.01234v2",
        "title": "Sleep and memory",
        "abstract": "Sleep supports memory consolidation in adults. " * 40,
        "published": "2024-03",
    }
    data.update(overrides)
    return PaperRecord.model_validate(data)


# ---- ChunkMetadata --------------------------------------------------------------------------


def test_from_records_copies_paper_fields():
    paper = sample_paper(journal_ref=None)
    chunk = chunk_paper(paper)[1]
    metadata = ChunkMetadata.from_records(chunk, paper)
    assert metadata.model_dump() == {
        "chunk_id": "pubmed:39120411#c1",
        "paper_id": "pubmed:39120411",
        "index": 1,
        "section": "abstract",
        "text": chunk.text,
        "title": "Sleep and memory",
        "source": "pubmed",
        "peer_reviewed": True,
        "published": "2024-03",
        "url": "https://pubmed.ncbi.nlm.nih.gov/39120411/",
    }


def test_to_retrieved_chunk_matches_the_task1_conversion():
    for paper in (sample_paper("pubmed"), sample_paper("arxiv", journal_ref="J Ex 1 (2026)")):
        for chunk in chunk_paper(paper):
            metadata = ChunkMetadata.from_records(chunk, paper)
            assert metadata.to_retrieved_chunk(0.75) == chunk.to_retrieved_chunk(paper, 0.75)


def test_from_records_refuses_a_chunk_from_another_paper():
    paper = sample_paper()
    other = ChunkRecord(chunk_id="pubmed:7#c0", paper_id="pubmed:7", index=0, text="x")
    with pytest.raises(ValueError, match="belongs to 'pubmed:7'"):
        ChunkMetadata.from_records(other, paper)


def test_from_records_requires_task1_records():
    with pytest.raises(TypeError, match="ChunkRecord and a PaperRecord"):
        ChunkMetadata.from_records({"chunk_id": "x"}, sample_paper())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"paper_id": "arxiv:not-an-id", "source": "arxiv"}, "arxiv:not-an-id"),
        ({"paper_id": "pubmed:1", "source": "arxiv"}, "is not a arxiv paper id"),
        ({"paper_id": "arxiv:2610.01234v2", "source": "arxiv"}, "should be 'arxiv:2610.01234'"),
        ({"paper_id": "pubmed:", "source": "pubmed"}, "is not a pubmed paper id"),
        ({"paper_id": "1", "source": "pubmed"}, "is not a pubmed paper id"),
        ({"chunk_id": "pubmed:1#c9"}, "does not match 'pubmed:1#c0'"),
        ({"chunk_id": "pubmed:2#c0"}, "does not match"),
        ({"peer_reviewed": False}, "always peer reviewed"),
        ({"text": "   "}, "text must not be blank"),
        ({"title": " "}, "title must not be blank"),
        ({"url": "  "}, "url must not be blank"),
        ({"published": "20"}, "at least 4 characters"),
        ({"index": -1}, "greater than or equal to 0"),
        ({"source": "biorxiv"}, "Input should be"),
        ({"unexpected": 1}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_paper_chunk_metadata_is_refused(changes, message):
    data = meta().model_dump()
    if "paper_id" in changes and "chunk_id" not in changes:
        data["chunk_id"] = f"{changes['paper_id']}#c0"
    data.update(changes)
    with pytest.raises(ValidationError, match=message):
        ChunkMetadata.model_validate(data)


def test_metadata_is_frozen():
    metadata = meta()
    with pytest.raises(ValidationError):
        metadata.text = "changed"


def test_chart_summary_chunks_need_no_paper_record_and_keep_their_own_ids():
    metadata = chart("module4/run-7/figure-2.png::summary").metadata
    assert metadata.chunk_id == "module4/run-7/figure-2.png::summary"
    assert metadata.index == 0
    retrieved = metadata.to_retrieved_chunk(0.4)
    assert isinstance(retrieved, RetrievedChunk)
    assert retrieved.source == "chart_summary"


def test_chart_summary_index_defaults_to_zero():
    data = chart("fig").metadata.model_dump()
    del data["index"]
    assert ChunkMetadata.model_validate(data).index == 0


def test_chart_summary_still_needs_non_blank_text_fields():
    data = chart("fig").metadata.model_dump()
    data["chunk_id"] = "  "
    with pytest.raises(ValidationError, match="chunk_id must not be blank"):
        ChunkMetadata.model_validate(data)


# ---- VectorRecord ---------------------------------------------------------------------------


def test_vector_record_stores_a_float_tuple():
    rec = VectorRecord(metadata=meta(), vector=[0.6, 0, 0.8, 0])
    assert rec.vector == (0.6, 0.0, 0.8, 0.0)
    assert isinstance(rec.vector, tuple) and all(type(x) is float for x in rec.vector)


def test_vector_record_accepts_unit_ints_and_numpy_like_arrays():
    class FakeArray:
        def tolist(self):
            return [0.0, 1.0, 0.0, 0.0]

    assert VectorRecord(metadata=meta(), vector=[0, 1, 0, 0]).vector == (0.0, 1.0, 0.0, 0.0)
    assert VectorRecord(metadata=meta(), vector=FakeArray()).vector == (0.0, 1.0, 0.0, 0.0)
    assert all(type(x) is float for x in VectorRecord(metadata=meta(), vector=[0, 1]).vector)


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([math.nan, 0.0], "not finite"),
        ([math.inf, 0.0], "not finite"),
        ([3.0, 4.0], "not unit length"),
        ([0.0, 0.0], "no usable length"),
        (["1", 0.0], "not a number"),
        ([True, False], "not a number"),
        ([], "must not be empty"),
        (None, "sequence of numbers"),
        ("ab", "sequence of numbers"),
        (5, "sequence of numbers"),
    ],
)
def test_invalid_vectors_are_refused_on_creation(vector, message):
    with pytest.raises(ValidationError, match=message):
        VectorRecord(metadata=meta(), vector=vector)


def test_vector_record_is_frozen():
    rec = record()
    with pytest.raises(ValidationError):
        rec.vector = unit(0, 1)


# ---- SearchFilter ---------------------------------------------------------------------------


def test_empty_filter_matches_everything():
    assert SearchFilter().matches(meta())
    assert SearchFilter().matches(chart("fig").metadata)


@pytest.mark.parametrize(
    ("search_filter", "expected"),
    [
        (SearchFilter(peer_reviewed=True), True),
        (SearchFilter(peer_reviewed=False), False),
        (SearchFilter(sources={"pubmed"}), True),
        (SearchFilter(sources={"arxiv", "chart_summary"}), False),
        (SearchFilter(paper_ids={"pubmed:1", "pubmed:2"}), True),
        (SearchFilter(paper_ids={"pubmed:2"}), False),
        (SearchFilter(sections={"abstract"}), True),
        (SearchFilter(sections={"body"}), False),
        (SearchFilter(peer_reviewed=True, sources={"pubmed"}, sections={"abstract"}), True),
        (SearchFilter(peer_reviewed=True, sources={"pubmed"}, sections={"body"}), False),
    ],
)
def test_filter_fields_combine_with_and(search_filter, expected):
    assert search_filter.matches(meta("pubmed:1")) is expected


def test_section_filter_never_matches_chunks_without_a_section():
    assert not SearchFilter(sections={"abstract"}).matches(meta(section=None))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sources": []},
        {"paper_ids": set()},
        {"sections": ()},
        {"sources": "pubmed"},
        {"paper_ids": "pubmed:1"},
        {"sources": 5},
        {"sources": ["biorxiv"]},
        {"peer_reviewed": "yes"},
        {"published_after": "2024"},
    ],
)
def test_invalid_filters_are_refused(kwargs):
    with pytest.raises(ValidationError):
        SearchFilter(**kwargs)


def test_from_mapping_builds_filters_from_the_orchestrator_dict():
    assert SearchFilter.from_mapping(None) is None
    assert SearchFilter.from_mapping({"peer_reviewed": True}) == SearchFilter(peer_reviewed=True)
    built = SearchFilter.from_mapping({"sources": ["arxiv", "pubmed"], "sections": ["body"]})
    assert built.sources == frozenset({"arxiv", "pubmed"})
    assert built.sections == frozenset({"body"})


def test_from_mapping_refuses_unknown_keys_and_non_dicts():
    with pytest.raises(ValueError, match="unsupported filter.*date_from"):
        SearchFilter.from_mapping({"peer_reviewed": True, "date_from": "2024"})
    with pytest.raises(TypeError, match="must be a dict"):
        SearchFilter.from_mapping([("peer_reviewed", True)])


# ---- store construction and the interface ---------------------------------------------------


def test_in_memory_store_satisfies_the_interface(store):
    assert isinstance(store, VectorStore)
    assert store.dimension == DIM and store.model_name == MODEL
    assert repr(store) == "InMemoryVectorStore(model_name='test-model-d4', dimension=4, count=0)"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dimension": 1, "model_name": "m"}, "dimension"),
        ({"dimension": True, "model_name": "m"}, "dimension"),
        ({"dimension": "4", "model_name": "m"}, "dimension"),
        ({"dimension": 4, "model_name": ""}, "model_name"),
        ({"dimension": 4, "model_name": "  "}, "model_name"),
        ({"dimension": 4, "model_name": None}, "model_name"),
    ],
)
def test_bad_store_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        InMemoryVectorStore(**kwargs)


def test_for_embedder_and_check_embedder():
    embedder = FakeEmbedder(32)
    vector_store = InMemoryVectorStore.for_embedder(embedder)
    assert (vector_store.dimension, vector_store.model_name) == (32, embedder.model_name)
    vector_store.check_embedder(FakeEmbedder(32))  # same model and settings: fine
    for other in (FakeEmbedder(64), FakeEmbedder(32, seed=1)):
        with pytest.raises(IncompatibleEmbedderError, match="store holds"):
            vector_store.check_embedder(other)
    with pytest.raises(TypeError, match="expected an Embedder"):
        InMemoryVectorStore.for_embedder("not an embedder")
    with pytest.raises(TypeError, match="expected an Embedder"):
        vector_store.check_embedder(object())


def test_error_classes():
    for error in (
        DuplicateChunkError,
        DimensionMismatchError,
        InvalidVectorError,
        IncompatibleEmbedderError,
    ):
        assert issubclass(error, VectorStoreError)
    for error in (DimensionMismatchError, InvalidVectorError, IncompatibleEmbedderError):
        assert issubclass(error, ValueError)


# ---- add ------------------------------------------------------------------------------------


def test_add_then_get(store):
    rec = record()
    assert store.add([rec]) is None
    assert store.get("pubmed:1#c0") == rec
    assert len(store) == store.count() == 1 and "pubmed:1#c0" in store


def test_add_refuses_stored_ids_and_adds_nothing(store):
    store.add([record("pubmed:1", 0)])
    with pytest.raises(DuplicateChunkError, match=r"already stored: pubmed:1#c0"):
        store.add([record("pubmed:2", 0), record("pubmed:1", 0, vector=unit(0, 1))])
    assert "pubmed:2#c0" not in store
    assert store.get("pubmed:1#c0").vector == QUERY  # original kept


@pytest.mark.parametrize("method", ["add", "upsert"])
def test_an_id_repeated_in_one_batch_is_refused_and_nothing_is_written(store, method):
    batch = [record("pubmed:1", 0), record("pubmed:2", 0), record("pubmed:1", 0, unit(0, 1))]
    with pytest.raises(DuplicateChunkError, match="appears twice in batch"):
        getattr(store, method)(batch)
    assert store.count() == 0


@pytest.mark.parametrize("method", ["add", "upsert"])
def test_dimension_mismatch_is_refused_and_nothing_is_written(store, method):
    wrong = VectorRecord(metadata=meta("pubmed:2"), vector=(1.0, 0.0))
    with pytest.raises(DimensionMismatchError, match="dimension 2, store expects 4"):
        getattr(store, method)([record("pubmed:1"), wrong])
    assert store.count() == 0


@pytest.mark.parametrize("method", ["add", "upsert"])
def test_vectors_that_bypassed_validation_are_still_refused(store, method):
    sneaky = record().model_copy(update={"vector": (math.nan, 0.0, 0.0, 0.0)})
    with pytest.raises(InvalidVectorError, match="not finite"):
        getattr(store, method)([sneaky])
    unnormalised = record().model_copy(update={"vector": (2.0, 0.0, 0.0, 0.0)})
    with pytest.raises(InvalidVectorError, match="not unit length"):
        getattr(store, method)([unnormalised])
    assert store.count() == 0


@pytest.mark.parametrize("method", ["add", "upsert"])
@pytest.mark.parametrize(
    "bad",
    [None, 5, "pubmed:1#c0", b"x", [{"chunk_id": "x"}], ["pubmed:1#c0"]],
)
def test_writes_need_a_collection_of_vector_records(store, method, bad):
    with pytest.raises(TypeError):
        getattr(store, method)(bad)
    assert store.count() == 0


@pytest.mark.parametrize("method", ["add", "upsert"])
def test_a_single_record_instead_of_a_list_is_refused(store, method):
    with pytest.raises(TypeError, match="list"):
        getattr(store, method)(record())


def test_empty_batches_are_allowed_and_change_nothing(store):
    store.add([])
    assert store.upsert([]) == {}
    assert store.count() == 0


def test_add_accepts_any_iterable(store):
    store.add(record("pubmed:1", n) for n in range(3))
    assert store.count() == 3


# ---- upsert ---------------------------------------------------------------------------------


def test_upsert_reports_inserted_updated_unchanged_in_batch_order(store):
    store.add([record("pubmed:1", 0), record("pubmed:1", 1)])
    results = store.upsert(
        [record("pubmed:2", 0), record("pubmed:1", 1, unit(0, 1)), record("pubmed:1", 0)]
    )
    assert results == {
        "pubmed:2#c0": "inserted",
        "pubmed:1#c1": "updated",
        "pubmed:1#c0": "unchanged",
    }
    assert list(results) == ["pubmed:2#c0", "pubmed:1#c1", "pubmed:1#c0"]
    assert store.get("pubmed:1#c1").vector == unit(0, 1)


def test_upsert_metadata_change_is_an_update(store):
    store.add([record(text="old")])
    assert store.upsert([record(text="new")]) == {"pubmed:1#c0": "updated"}
    assert store.get("pubmed:1#c0").metadata.text == "new"


def test_search_sees_updated_vectors(store):
    store.add([record("pubmed:1", 0, angle(80)), record("pubmed:2", 0, angle(10))])
    assert ids(store.search(QUERY, k=1)) == ["pubmed:2#c0"]
    store.upsert([record("pubmed:1", 0, angle(0))])
    assert ids(store.search(QUERY, k=1)) == ["pubmed:1#c0"]


# ---- delete ---------------------------------------------------------------------------------


def test_delete_returns_how_many_were_stored(store):
    store.add([record("pubmed:1", n) for n in range(3)])
    assert store.delete(["pubmed:1#c0", "pubmed:1#c2", "missing#c0"]) == 2
    assert [r.chunk_id for r in store.records()] == ["pubmed:1#c1"]
    assert store.delete(["pubmed:1#c0"]) == 0  # already gone: not an error
    assert store.delete([]) == 0


def test_a_repeated_id_in_delete_counts_once(store):
    store.add([record()])
    assert store.delete(["pubmed:1#c0", "pubmed:1#c0"]) == 1


def test_deleted_chunks_disappear_from_get_and_search(store):
    store.add([record("pubmed:1"), record("pubmed:2")])
    store.delete(["pubmed:1#c0"])
    assert store.get("pubmed:1#c0") is None
    assert "pubmed:1#c0" not in store
    assert ids(store.search(QUERY, k=5)) == ["pubmed:2#c0"]


@pytest.mark.parametrize("bad", ["pubmed:1#c0", b"id", None, 5, [1], [None]])
def test_delete_needs_a_collection_of_strings(store, bad):
    store.add([record()])
    with pytest.raises(TypeError):
        store.delete(bad)
    assert store.count() == 1  # a bare string is never split into characters


def test_delete_paper_removes_only_that_paper(store):
    store.add([record("pubmed:1", n) for n in range(3)] + [record("pubmed:2", 0)])
    assert store.delete_paper("pubmed:1") == 3
    assert [r.chunk_id for r in store.records()] == ["pubmed:2#c0"]
    assert store.delete_paper("pubmed:1") == 0
    assert store.delete_paper("pubmed:999") == 0
    with pytest.raises(TypeError):
        store.delete_paper(None)


def test_reingesting_a_shorter_paper_leaves_no_stale_chunks(store):
    embedder = FakeEmbedder(DIM)
    long_paper = sample_paper()
    short_paper = sample_paper(abstract="Now only a short abstract.")

    def to_records(paper):
        chunks = chunk_paper(paper)
        vectors = embedder.embed_texts([c.text for c in chunks])
        return [
            VectorRecord(metadata=ChunkMetadata.from_records(c, paper), vector=v)
            for c, v in zip(chunks, vectors, strict=True)
        ]

    store.upsert(to_records(long_paper))
    assert store.count() > 1
    store.delete_paper(short_paper.paper_id)
    store.upsert(to_records(short_paper))
    assert [r.chunk_id for r in store.records()] == ["pubmed:39120411#c0"]


def test_clear(store):
    store.add([record("pubmed:1"), record("pubmed:2")])
    assert store.clear() == 2
    assert store.count() == 0 and store.search(QUERY) == []


# ---- reading --------------------------------------------------------------------------------


def test_get_missing_and_wrong_types(store):
    assert store.get("missing") is None
    assert 42 not in store
    with pytest.raises(TypeError):
        store.get(42)


def test_get_many_keeps_requested_order_and_skips_missing(store):
    store.add([record("pubmed:1"), record("pubmed:2"), record("pubmed:3")])
    found = store.get_many(["pubmed:3#c0", "missing", "pubmed:1#c0"])
    assert list(found) == ["pubmed:3#c0", "pubmed:1#c0"]
    assert store.get_many([]) == {}
    with pytest.raises(TypeError):
        store.get_many("pubmed:1#c0")


def test_records_use_numeric_index_order(store):
    store.add([record("pubmed:5", 0)] + [record("pubmed:1", n) for n in (10, 2, 0, 1)])
    assert [r.chunk_id for r in store.records()] == [
        "pubmed:1#c0",
        "pubmed:1#c1",
        "pubmed:1#c2",
        "pubmed:1#c10",
        "pubmed:5#c0",
    ]


def test_chunk_ids_lists_one_paper_or_all_in_numeric_order(store):
    store.add(
        [record("pubmed:5", 0)]
        + [record("pubmed:1", n) for n in (10, 2, 0)]
        + [chart("module4:run-7#fig2")]
    )
    assert store.chunk_ids("pubmed:1") == ["pubmed:1#c0", "pubmed:1#c2", "pubmed:1#c10"]
    assert store.chunk_ids("module4:run-7") == ["module4:run-7#fig2"]
    assert store.chunk_ids() == [
        "module4:run-7#fig2",
        "pubmed:1#c0",
        "pubmed:1#c2",
        "pubmed:1#c10",
        "pubmed:5#c0",
    ]
    assert store.chunk_ids(None) == store.chunk_ids()
    assert store.chunk_ids() == [r.chunk_id for r in store.records()]


def test_chunk_ids_of_unknown_paper_or_empty_store_is_empty(store):
    assert store.chunk_ids() == []
    assert store.chunk_ids("pubmed:1") == []
    store.add([record("pubmed:1", 0)])
    assert store.chunk_ids("pubmed:2") == []
    assert store.chunk_ids("") == []


def test_chunk_ids_follows_writes_and_deletes(store):
    store.add([record("pubmed:1", n) for n in range(3)])
    store.delete(["pubmed:1#c1"])
    assert store.chunk_ids("pubmed:1") == ["pubmed:1#c0", "pubmed:1#c2"]
    store.delete_paper("pubmed:1")
    assert store.chunk_ids("pubmed:1") == []


@pytest.mark.parametrize("bad", [5, b"pubmed:1", ["pubmed:1"]])
def test_chunk_ids_refuses_non_string_paper_id(store, bad):
    with pytest.raises(TypeError, match="paper_id must be a string or None"):
        store.chunk_ids(bad)


# ---- search ---------------------------------------------------------------------------------


def test_search_on_an_empty_store_returns_nothing(store):
    assert store.search(QUERY) == []
    assert store.search(QUERY, k=100, filters=SearchFilter(peer_reviewed=True)) == []


def test_search_orders_by_similarity(store):
    store.add(
        [
            record("pubmed:1", 0, angle(60)),
            record("pubmed:2", 0, angle(0)),
            record("pubmed:3", 0, angle(120)),
            record("pubmed:4", 0, angle(30)),
        ]
    )
    hits = store.search(QUERY, k=4)
    assert ids(hits) == ["pubmed:2#c0", "pubmed:4#c0", "pubmed:1#c0", "pubmed:3#c0"]
    assert [round(h.similarity, 6) for h in hits] == [1.0, 0.866025, 0.5, -0.5]


def test_similarity_is_task5_cosine_and_hits_expose_metadata(store):
    rec = record("pubmed:1", 0, angle(45))
    store.add([rec])
    hit = store.search(QUERY, k=1)[0]
    assert hit.similarity == cosine_similarity(QUERY, rec.vector)
    assert hit.record == rec and hit.metadata == rec.metadata and hit.chunk_id == rec.chunk_id


def test_k_limits_results_and_larger_k_returns_everything(store):
    store.add([record("pubmed:1", n, angle(n * 10)) for n in range(5)])
    assert len(store.search(QUERY, k=2)) == 2
    assert len(store.search(QUERY, k=50)) == 5
    assert ids(store.search(QUERY, k=2)) == ["pubmed:1#c0", "pubmed:1#c1"]


def test_default_k_is_five(store):
    store.add([record("pubmed:1", n) for n in range(8)])
    assert len(store.search(QUERY)) == 5


def test_ties_break_by_paper_then_numeric_index(store):
    # Identical vectors: every similarity is exactly 1.0.
    store.add([record(p, n) for p, n in [("pubmed:2", 0), ("pubmed:1", 10), ("pubmed:1", 2)]])
    store.add([record("arxiv:2610.01234", 0, peer_reviewed=False)])
    assert ids(store.search(QUERY, k=10)) == [
        "arxiv:2610.01234#c0",
        "pubmed:1#c2",
        "pubmed:1#c10",
        "pubmed:2#c0",
    ]


def test_chart_summary_ties_fall_back_to_chunk_id(store):
    store.add([chart("fig-b"), chart("fig-a"), chart("fig-c", index=1), chart("fig-0")])
    assert ids(store.search(QUERY, k=10)) == ["fig-0", "fig-a", "fig-b", "fig-c"]


def test_search_order_does_not_depend_on_insertion_order():
    records = [
        record(f"pubmed:{p}", n, angle((p * 7 + n) % 4 * 15)) for p in range(1, 6) for n in range(4)
    ]
    records += [chart(f"fig-{n}", angle(n % 2 * 15)) for n in range(4)]
    results = set()
    for seed in range(5):
        shuffled = records[:]
        random.Random(seed).shuffle(shuffled)
        vector_store = InMemoryVectorStore(dimension=DIM, model_name=MODEL)
        vector_store.add(shuffled)
        results.add(tuple(ids(vector_store.search(QUERY, k=len(records)))))
    assert len(results) == 1


def test_filters_apply_before_top_k(store):
    # The two closest chunks are NOT peer reviewed; a post-filter would return nothing.
    store.add(
        [
            record("arxiv:2610.00001", 0, angle(0), peer_reviewed=False),
            record("arxiv:2610.00002", 0, angle(5), peer_reviewed=False),
            record("pubmed:1", 0, angle(40)),
            record("pubmed:2", 0, angle(50)),
            record("pubmed:3", 0, angle(60)),
        ]
    )
    hits = store.search(QUERY, k=2, filters=SearchFilter(peer_reviewed=True))
    assert ids(hits) == ["pubmed:1#c0", "pubmed:2#c0"]


@pytest.mark.parametrize(
    ("search_filter", "expected"),
    [
        (SearchFilter(peer_reviewed=False), ["arxiv:2610.00001#c0", "fig"]),
        (SearchFilter(sources={"chart_summary"}), ["fig"]),
        (
            SearchFilter(sources={"arxiv", "pubmed"}),
            ["arxiv:2610.00001#c0", "pubmed:1#c0", "pubmed:1#c1"],
        ),
        (SearchFilter(paper_ids={"pubmed:1"}), ["pubmed:1#c0", "pubmed:1#c1"]),
        (SearchFilter(sections={"body"}), ["pubmed:1#c1"]),
        (SearchFilter(peer_reviewed=True, sections={"abstract"}), ["pubmed:1#c0"]),
        (SearchFilter(paper_ids={"pubmed:9"}), []),
    ],
)
def test_each_filter_field(store, search_filter, expected):
    store.add(
        [
            record("arxiv:2610.00001", 0, peer_reviewed=False),
            record("pubmed:1", 0),
            record("pubmed:1", 1, section="body"),
            chart("fig"),
        ]
    )
    assert sorted(ids(store.search(QUERY, k=10, filters=search_filter))) == expected


def test_orchestrator_filter_dict_works_through_from_mapping(store):
    store.add([record("arxiv:2610.00001", 0, peer_reviewed=False), record("pubmed:1", 0)])
    hits = store.search(QUERY, k=5, filters=SearchFilter.from_mapping({"peer_reviewed": True}))
    assert ids(hits) == ["pubmed:1#c0"]


def test_raw_dict_filters_are_refused(store):
    with pytest.raises(TypeError, match="from_mapping"):
        store.search(QUERY, filters={"peer_reviewed": True})


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3", None])
def test_bad_k_is_refused(store, k):
    with pytest.raises(ValueError, match="k must be an int"):
        store.search(QUERY, k=k)


@pytest.mark.parametrize(
    ("query", "error", "message"),
    [
        ((1.0, 0.0), DimensionMismatchError, "dimension 2, store expects 4"),
        ((1.0, 0.0, 0.0, 0.0, 0.0), DimensionMismatchError, "dimension 5"),
        ((math.nan, 0.0, 0.0, 0.0), InvalidVectorError, "not finite"),
        ((math.inf, 0.0, 0.0, 0.0), InvalidVectorError, "not finite"),
        ((2.0, 0.0, 0.0, 0.0), InvalidVectorError, "not unit length"),
        ((0.0, 0.0, 0.0, 0.0), InvalidVectorError, "no usable length"),
        (None, InvalidVectorError, "sequence of numbers"),
        ("abcd", InvalidVectorError, "sequence of numbers"),
    ],
)
def test_bad_query_vectors_are_refused(store, query, error, message):
    store.add([record()])
    with pytest.raises(error, match=message):
        store.search(query)


def test_query_vector_may_be_a_list_or_numpy_like(store):
    class FakeArray:
        def tolist(self):
            return list(QUERY)

    store.add([record()])
    assert ids(store.search(list(QUERY))) == ids(store.search(FakeArray())) == ["pubmed:1#c0"]


# ---- end to end with Task 1 chunks and Task 5 embedder --------------------------------------


def test_end_to_end_with_fake_embedder():
    embedder = FakeEmbedder(256)
    vector_store = InMemoryVectorStore.for_embedder(embedder)
    papers = [
        sample_paper("pubmed", abstract="Sleep spindles predict memory consolidation."),
        sample_paper("arxiv", title="Protein folding", abstract="Graph networks fold proteins."),
    ]
    records = []
    for paper in papers:
        chunks = chunk_paper(paper)
        vectors = embedder.embed_texts([c.text for c in chunks])
        records += [
            VectorRecord(metadata=ChunkMetadata.from_records(c, paper), vector=v)
            for c, v in zip(chunks, vectors, strict=True)
        ]
    vector_store.add(records)
    vector_store.check_embedder(embedder)
    hits = vector_store.search(embedder.embed_text("memory consolidation during sleep"), k=1)
    assert hits[0].metadata.paper_id == "pubmed:39120411"
    retrieved = hits[0].metadata.to_retrieved_chunk(score=(hits[0].similarity + 1) / 2)
    assert isinstance(retrieved, RetrievedChunk)


# ---- thread safety --------------------------------------------------------------------------


def run_threads(target, count: int) -> list[BaseException]:
    errors: list[BaseException] = []

    def wrapped(n: int) -> None:
        try:
            target(n)
        except BaseException as exc:  # collected and checked by the test
            errors.append(exc)

    threads = [threading.Thread(target=wrapped, args=(n,)) for n in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return errors


def test_concurrent_upserts_lose_nothing(store):
    def work(n: int) -> None:
        store.upsert([record(f"pubmed:{n + 1}", i, angle(i)) for i in range(50)])

    assert run_threads(work, 8) == []
    assert store.count() == 400


def test_concurrent_adds_of_the_same_id_let_exactly_one_win(store):
    errors = run_threads(lambda n: store.add([record("pubmed:1", 0, angle(n))]), 10)
    assert len(errors) == 9
    assert all(isinstance(e, DuplicateChunkError) for e in errors)
    assert store.count() == 1


def test_search_during_writes_never_fails(store):
    store.add([record("pubmed:1", i, angle(i)) for i in range(20)])
    stop = threading.Event()
    problems: list[BaseException] = []

    def search_loop() -> None:
        while not stop.is_set():
            try:
                hits = store.search(QUERY, k=5)
                assert len(hits) == 5
            except BaseException as exc:  # pragma: no cover - only on failure
                problems.append(exc)
                return

    searcher = threading.Thread(target=search_loop)
    searcher.start()
    for round_ in range(200):
        store.upsert([record("pubmed:2", round_ % 10, angle(round_ % 90))])
        store.delete(["pubmed:2#c3"])
    stop.set()
    searcher.join(timeout=30)
    assert problems == []
