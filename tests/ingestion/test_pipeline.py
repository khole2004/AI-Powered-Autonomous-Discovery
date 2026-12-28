"""Tests for the ingestion pipeline (Module 2, Task 8).

Papers are synthetic. Clients are small fakes (or the real ArxivClient with a fake
opener and the synthetic fixture), the metadata store is a temporary SQLite file and
the vector store is in memory. Nothing touches the network.
"""

import io
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ingestion.arxiv_client import ArxivClient, ArxivSearchResult, SkippedEntry
from ingestion.metadata_store import MetadataStore, MetadataStoreError
from ingestion.models import PaperRecord
from ingestion.pipeline import (
    FetchInfo,
    IngestionError,
    IngestionPipeline,
    IngestSummary,
    SkippedItem,
)
from ingestion.pubmed_client import PubMedSearchResult, SkippedRecord
from rag.embeddings import EmbeddingError, FakeEmbedder
from rag.retriever import Retriever
from rag.vector_store import (
    ChunkMetadata,
    IncompatibleEmbedderError,
    InMemoryVectorStore,
    VectorRecord,
    VectorStoreError,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ingestion"
DIM = 64
LONG = " ".join(f"word{i}" for i in range(500))  # title + this = 3 chunks by default


# ---- helpers -----------------------------------------------------------------------------------


class CountingEmbedder(FakeEmbedder):
    """FakeEmbedder that records every text it embeds."""

    def __init__(self, dimension: int = DIM) -> None:
        super().__init__(dimension)
        self.texts: list[str] = []
        self.fail: Exception | None = None

    def embed_texts(self, texts):
        if self.fail is not None:
            raise self.fail
        self.texts += list(texts)
        return super().embed_texts(texts)


class FlakyStore(InMemoryVectorStore):
    """In-memory store whose writes can be made to fail; records the write order."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fail_upsert = False
        self.fail_delete = False
        self.calls: list[str] = []

    def upsert(self, records):
        self.calls.append("upsert")
        if self.fail_upsert:
            raise VectorStoreError("simulated upsert failure")
        return super().upsert(records)

    def delete(self, chunk_ids):
        self.calls.append("delete")
        if self.fail_delete:
            raise VectorStoreError("simulated delete failure")
        return super().delete(chunk_ids)


def arxiv(ext: str = "2610.01234v1", abstract: str = "Sleep and memory.", **extra) -> PaperRecord:
    return PaperRecord.model_validate(
        {
            "source": "arxiv",
            "external_id": ext,
            "title": f"ArXiv paper {ext}",
            "abstract": abstract,
            "published": "2024-03",
            **extra,
        }
    )


def pubmed(pmid: str = "990000001", abstract: str = "Sleep supports memory.", **extra):
    return PaperRecord.model_validate(
        {
            "source": "pubmed",
            "external_id": pmid,
            "title": f"PubMed paper {pmid}",
            "abstract": abstract,
            "published": "2024-03",
            **extra,
        }
    )


@pytest.fixture
def papers_db(tmp_path):
    with MetadataStore(tmp_path / "papers.sqlite3") as store:
        yield store


@pytest.fixture
def embedder() -> CountingEmbedder:
    return CountingEmbedder()


@pytest.fixture
def vectors() -> FlakyStore:
    return FlakyStore(dimension=DIM, model_name=CountingEmbedder().model_name)


@pytest.fixture
def pipeline(papers_db, embedder, vectors) -> IngestionPipeline:
    return IngestionPipeline(papers_db, embedder, vectors)


def snapshot(papers_db: MetadataStore, vectors: InMemoryVectorStore):
    return papers_db.list_papers(), vectors.records()


def expected_ids(paper: PaperRecord, n: int) -> list[str]:
    return [f"{paper.paper_id}#c{i}" for i in range(n)]


# ---- construction ------------------------------------------------------------------------------


def test_pipeline_exposes_its_parts(papers_db, embedder, vectors):
    p = IngestionPipeline(papers_db, embedder, vectors)
    assert p.metadata_store is papers_db
    assert p.embedder is embedder
    assert p.vector_store is vectors


def test_sqlite_only_pipeline_has_no_vector_parts(papers_db):
    p = IngestionPipeline(papers_db)
    assert p.embedder is None and p.vector_store is None


def test_metadata_store_is_required(embedder, vectors):
    with pytest.raises(TypeError, match="expected a MetadataStore"):
        IngestionPipeline(object(), embedder, vectors)


def test_embedder_and_store_go_together(papers_db, embedder, vectors):
    with pytest.raises(ValueError, match="together"):
        IngestionPipeline(papers_db, embedder)
    with pytest.raises(ValueError, match="together"):
        IngestionPipeline(papers_db, vector_store=vectors)


def test_wrong_object_types_are_refused(papers_db, embedder, vectors):
    with pytest.raises(TypeError, match="expected an Embedder"):
        IngestionPipeline(papers_db, object(), vectors)
    with pytest.raises(TypeError, match="expected a VectorStore"):
        IngestionPipeline(papers_db, embedder, object())


@pytest.mark.parametrize("other", [FakeEmbedder(DIM, seed=1), FakeEmbedder(32)])
def test_incompatible_embedder_is_refused(papers_db, vectors, other):
    with pytest.raises(IncompatibleEmbedderError, match="store holds"):
        IngestionPipeline(papers_db, other, vectors)


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_bad_chunk_settings_are_refused(papers_db, max_words, overlap):
    with pytest.raises(ValueError):
        IngestionPipeline(papers_db, max_words=max_words, overlap_words=overlap)


# ---- first ingest ------------------------------------------------------------------------------


def test_first_ingest_saves_papers_and_vectors(pipeline, papers_db, vectors, embedder):
    a, b = arxiv(abstract=LONG), pubmed()
    summary = pipeline.ingest_papers([a, b])

    assert isinstance(summary, IngestSummary)
    assert summary.papers_inserted == (a.paper_id, b.paper_id)
    assert summary.papers_updated == summary.papers_unchanged == ()
    assert summary.chunks_inserted == 4 and summary.chunks_deleted == 0
    assert summary.texts_embedded == 4 and summary.vectors_reused == 0
    assert summary.vector_model == embedder.model_name
    assert summary.source == "papers" and summary.dry_run is False and summary.fetched == 2

    assert papers_db.get_many([a.paper_id, b.paper_id]) == {a.paper_id: a, b.paper_id: b}
    assert vectors.chunk_ids(a.paper_id) == expected_ids(a, 3)
    assert vectors.chunk_ids(b.paper_id) == expected_ids(b, 1)
    stored = vectors.get(f"{b.paper_id}#c0")
    assert stored.metadata.peer_reviewed is True
    assert stored.vector == embedder.embed_text(stored.metadata.text)


def test_empty_batch_is_a_no_op(pipeline, papers_db, vectors):
    summary = pipeline.ingest_papers([])
    assert summary.counts() == dict.fromkeys(summary.counts(), 0)
    assert papers_db.count() == 0 and vectors.count() == 0
    assert vectors.calls == []


@pytest.mark.parametrize("bad", [arxiv(), "arxiv:1", None, 5])
def test_papers_must_be_an_iterable(pipeline, bad):
    with pytest.raises(TypeError, match="iterable"):
        pipeline.ingest_papers(bad)


def test_every_item_must_be_a_paper_record(pipeline, papers_db):
    with pytest.raises(TypeError, match=r"papers\[1\] must be a PaperRecord"):
        pipeline.ingest_papers([arxiv(), {"source": "arxiv"}])
    assert papers_db.count() == 0


# ---- re-ingestion ------------------------------------------------------------------------------


def test_reingesting_the_same_papers_changes_nothing(pipeline, papers_db, vectors, embedder):
    batch = [arxiv(abstract=LONG), pubmed()]
    pipeline.ingest_papers(batch)
    before = snapshot(papers_db, vectors)
    embedder.texts.clear()
    vectors.calls.clear()

    summary = pipeline.ingest_papers(batch)
    assert summary.papers_unchanged == tuple(p.paper_id for p in batch)
    assert summary.chunks_unchanged == 4
    assert summary.chunks_inserted == summary.chunks_updated == summary.chunks_deleted == 0
    assert embedder.texts == [] and vectors.calls == []
    assert snapshot(papers_db, vectors) == before


def test_new_fetched_at_alone_counts_as_unchanged(pipeline, papers_db):
    first = pubmed(fetched_at="2026-01-01T00:00:00Z")
    pipeline.ingest_papers([first])
    summary = pipeline.ingest_papers([pubmed(fetched_at="2026-06-01T00:00:00Z")])
    assert summary.papers_unchanged == (first.paper_id,)
    assert papers_db.get(first.paper_id).fetched_at == "2026-01-01T00:00:00Z"


def test_changed_text_updates_paper_and_vectors(pipeline, papers_db, vectors, embedder):
    pipeline.ingest_papers([pubmed(abstract="Old abstract.")])
    embedder.texts.clear()
    summary = pipeline.ingest_papers([pubmed(abstract="New abstract text.")])
    assert summary.papers_updated == ("pubmed:990000001",)
    assert summary.chunks_updated == 1 and summary.texts_embedded == 1
    assert papers_db.get("pubmed:990000001").abstract == "New abstract text."
    record = vectors.get("pubmed:990000001#c0")
    assert "New abstract text." in record.metadata.text
    assert record.vector == embedder.embed_text(record.metadata.text)


def test_shorter_paper_deletes_obsolete_chunks_after_upsert(pipeline, vectors):
    pipeline.ingest_papers([arxiv(abstract=LONG)])
    assert len(vectors.chunk_ids("arxiv:2610.01234")) == 3
    vectors.calls.clear()

    summary = pipeline.ingest_papers([arxiv("2610.01234v2", abstract="Now short.")])
    assert summary.papers_updated == ("arxiv:2610.01234",)
    assert summary.chunks_updated == 1 and summary.chunks_deleted == 2
    assert vectors.chunk_ids("arxiv:2610.01234") == ["arxiv:2610.01234#c0"]
    assert vectors.calls == ["upsert", "delete"]  # never zero chunks in between


def test_longer_paper_adds_chunks(pipeline, vectors):
    pipeline.ingest_papers([arxiv(abstract="Short.")])
    summary = pipeline.ingest_papers([arxiv("2610.01234v2", abstract=LONG)])
    assert summary.chunks_updated == 1 and summary.chunks_inserted == 2
    assert vectors.chunk_ids("arxiv:2610.01234") == expected_ids(arxiv(), 3)


def test_metadata_only_change_reuses_vectors(pipeline, vectors, embedder):
    pipeline.ingest_papers([arxiv(abstract=LONG)])
    old_vectors = [r.vector for r in vectors.records()]
    embedder.texts.clear()

    summary = pipeline.ingest_papers([arxiv(abstract=LONG, journal_ref="J Ex Biol. 2026;1:2")])
    assert summary.papers_updated == ("arxiv:2610.01234",)
    assert summary.chunks_updated == 3 and summary.vectors_reused == 3
    assert summary.texts_embedded == 0 and embedder.texts == []
    assert [r.vector for r in vectors.records()] == old_vectors
    assert all(r.metadata.peer_reviewed for r in vectors.records())


def test_identical_texts_are_embedded_once(pipeline, embedder):
    summary = pipeline.ingest_papers(
        [pubmed("990000001", title="Same"), pubmed("990000002", title="Same")]
    )
    assert summary.chunks_inserted == 2
    assert summary.texts_embedded == 1
    assert len(embedder.texts) == 1


def test_vector_writes_are_in_deterministic_order(papers_db, embedder):
    class RecordingStore(InMemoryVectorStore):
        batches: list[list[str]] = []

        def upsert(self, records):
            records = list(records)
            self.batches.append([r.chunk_id for r in records])
            return super().upsert(records)

    store = RecordingStore(dimension=DIM, model_name=embedder.model_name)
    IngestionPipeline(papers_db, embedder, store).ingest_papers(
        [pubmed("990000002"), arxiv(abstract=LONG), pubmed("990000001")]
    )
    assert store.batches == [
        [
            "arxiv:2610.01234#c0",
            "arxiv:2610.01234#c1",
            "arxiv:2610.01234#c2",
            "pubmed:990000001#c0",
            "pubmed:990000002#c0",
        ]
    ]


# ---- duplicates in one batch -------------------------------------------------------------------


def test_repeated_pubmed_paper_last_copy_wins(pipeline, papers_db):
    summary = pipeline.ingest_papers(
        [pubmed(abstract="First."), pubmed("990000002"), pubmed(abstract="Last.")]
    )
    assert summary.duplicates == ("pubmed:990000001",)
    assert summary.papers_inserted == ("pubmed:990000001", "pubmed:990000002")
    assert papers_db.get("pubmed:990000001").abstract == "Last."


@pytest.mark.parametrize(
    ("order", "kept_version"),
    [
        (["2610.01234v2", "2610.01234v1"], 2),
        (["2610.01234v1", "2610.01234v3", "2610.01234v2"], 3),
        (["2610.01234v2", "2610.01234"], 2),
        (["2610.01234", "2610.01234v1"], 1),
    ],
)
def test_repeated_arxiv_paper_highest_version_wins(
    pipeline, papers_db, vectors, order, kept_version
):
    summary = pipeline.ingest_papers([arxiv(ext, abstract=f"Text of {ext}.") for ext in order])
    assert summary.duplicates == ("arxiv:2610.01234",)
    assert summary.papers_stale == ()
    stored = papers_db.get("arxiv:2610.01234")
    assert stored.version == kept_version
    assert stored.abstract == f"Text of 2610.01234v{kept_version}."
    assert vectors.chunk_ids("arxiv:2610.01234") == ["arxiv:2610.01234#c0"]


def test_same_version_repeated_last_copy_wins(pipeline, papers_db):
    pipeline.ingest_papers([arxiv(abstract="A."), arxiv(abstract="B.")])
    assert papers_db.get("arxiv:2610.01234").abstract == "B."


# ---- stale ArXiv copies ------------------------------------------------------------------------


def test_stale_copies_are_skipped_and_the_rest_is_saved(pipeline, papers_db):
    pipeline.ingest_papers([arxiv("2610.01234v2", abstract="Version two.")])
    summary = pipeline.ingest_papers([arxiv("2610.01234v1", abstract="Version one."), pubmed()])
    assert summary.papers_stale == (
        SkippedItem(id="arxiv:2610.01234", reason="stored v2 is newer than this copy (v1)"),
    )
    assert summary.papers_inserted == ("pubmed:990000001",)
    assert papers_db.get("arxiv:2610.01234").abstract == "Version two."


def test_versionless_copy_of_versioned_paper_is_stale(pipeline, papers_db):
    pipeline.ingest_papers([arxiv("2610.01234v2")])
    summary = pipeline.ingest_papers([arxiv("2610.01234", abstract="No version.")])
    assert summary.papers_stale[0].reason == "stored v2 is newer than this copy (no version)"
    assert papers_db.get("arxiv:2610.01234").version == 2


def test_stale_paper_vectors_still_follow_the_stored_copy(pipeline, vectors):
    pipeline.ingest_papers([arxiv("2610.01234v2", abstract="Version two.")])
    vectors.clear()
    summary = pipeline.ingest_papers([arxiv("2610.01234v1", abstract="Version one.")])
    assert summary.papers_stale and summary.chunks_inserted == 1
    assert "Version two." in vectors.get("arxiv:2610.01234#c0").metadata.text


# ---- self-repair of unchanged papers -----------------------------------------------------------


def test_unchanged_paper_with_missing_vectors_is_repaired(pipeline, vectors):
    paper = arxiv(abstract=LONG)
    pipeline.ingest_papers([paper])
    vectors.delete(["arxiv:2610.01234#c1"])
    summary = pipeline.ingest_papers([paper])
    assert summary.papers_unchanged == (paper.paper_id,)
    assert summary.chunks_inserted == 1 and summary.chunks_unchanged == 2
    assert vectors.chunk_ids(paper.paper_id) == expected_ids(paper, 3)


def test_unchanged_paper_with_extra_vectors_is_cleaned(pipeline, vectors, embedder):
    paper = pubmed()
    pipeline.ingest_papers([paper])
    extra = ChunkMetadata.from_records(
        *_chunk_and_paper(paper, index=7, text="Leftover chunk from an old version.")
    )
    vectors.add([VectorRecord(metadata=extra, vector=embedder.embed_text(extra.text))])
    summary = pipeline.ingest_papers([paper])
    assert summary.chunks_deleted == 1
    assert vectors.chunk_ids(paper.paper_id) == ["pubmed:990000001#c0"]


def _chunk_and_paper(paper: PaperRecord, *, index: int, text: str):
    from ingestion.models import ChunkRecord

    chunk = ChunkRecord(
        chunk_id=f"{paper.paper_id}#c{index}", paper_id=paper.paper_id, index=index, text=text
    )
    return chunk, paper


# ---- dry run -----------------------------------------------------------------------------------


def test_dry_run_writes_nothing_and_does_not_embed(pipeline, papers_db, vectors, embedder):
    pipeline.ingest_papers([arxiv(abstract=LONG)])
    before = snapshot(papers_db, vectors)
    embedder.texts.clear()
    vectors.calls.clear()

    summary = pipeline.ingest_papers(
        [arxiv("2610.01234v2", abstract="Short now."), pubmed()], dry_run=True
    )
    assert summary.dry_run is True
    assert summary.papers_updated == ("arxiv:2610.01234",)
    assert summary.papers_inserted == ("pubmed:990000001",)
    assert summary.chunks_updated == 1 and summary.chunks_inserted == 1
    assert summary.chunks_deleted == 2 and summary.texts_embedded == 2
    assert embedder.texts == [] and vectors.calls == []
    assert snapshot(papers_db, vectors) == before


# ---- SQLite-only mode --------------------------------------------------------------------------


def test_sqlite_only_pipeline_saves_papers_without_vectors(papers_db):
    p = IngestionPipeline(papers_db)
    summary = p.ingest_papers([arxiv(abstract=LONG), pubmed()])
    assert summary.papers_inserted == ("arxiv:2610.01234", "pubmed:990000001")
    assert summary.vector_model is None
    assert summary.chunks_inserted == summary.texts_embedded == 0
    assert papers_db.count() == 2
    with pytest.raises(ValueError, match="sync_vectors needs"):
        p.sync_vectors()


# ---- failures and recovery ---------------------------------------------------------------------


def test_embedding_failure_saves_nothing(pipeline, papers_db, vectors, embedder):
    pipeline.ingest_papers([pubmed()])
    before = snapshot(papers_db, vectors)
    embedder.fail = EmbeddingError("model unavailable")
    with pytest.raises(IngestionError, match="nothing was saved") as info:
        pipeline.ingest_papers([pubmed("990000002"), arxiv()])
    assert info.value.stage == "embedding"
    assert isinstance(info.value.__cause__, EmbeddingError)
    assert snapshot(papers_db, vectors) == before


def test_bad_embedder_output_saves_nothing(papers_db, vectors):
    class ShortEmbedder(CountingEmbedder):
        def embed_texts(self, texts):
            return super().embed_texts(texts)[:-1]

    p = IngestionPipeline(papers_db, ShortEmbedder(), vectors)
    with pytest.raises(IngestionError, match="1 vectors for 2") as info:
        p.ingest_papers([pubmed("990000001"), pubmed("990000002")])
    assert info.value.stage == "embedding"
    assert papers_db.count() == 0 and vectors.count() == 0


def test_metadata_failure_saves_nothing(pipeline, papers_db, vectors, monkeypatch):
    def broken(_papers):
        raise MetadataStoreError("Database write failed and was undone: disk full")

    monkeypatch.setattr(papers_db, "upsert_many", broken)
    with pytest.raises(IngestionError, match="nothing was saved") as info:
        pipeline.ingest_papers([pubmed()])
    assert info.value.stage == "metadata"
    assert info.value.summary.papers_inserted == ("pubmed:990000001",)
    assert vectors.count() == 0 and vectors.calls == []


def test_vector_failure_keeps_sqlite_and_rerun_repairs(pipeline, papers_db, vectors):
    vectors.fail_upsert = True
    with pytest.raises(IngestionError) as info:
        pipeline.ingest_papers([arxiv(abstract=LONG)])
    assert info.value.stage == "vectors"
    message = str(info.value)
    assert "saved to SQLite" in message and "no vectors were changed" in message
    assert "sync_vectors()" in message
    assert papers_db.count() == 1 and vectors.count() == 0

    vectors.fail_upsert = False
    summary = pipeline.ingest_papers([arxiv(abstract=LONG)])
    assert summary.papers_unchanged == ("arxiv:2610.01234",)
    assert summary.chunks_inserted == 3
    again = pipeline.ingest_papers([arxiv(abstract=LONG)])
    assert again.chunks_unchanged == 3 and again.chunks_inserted == 0


def test_vector_failure_is_repaired_by_sync(pipeline, papers_db, vectors):
    vectors.fail_upsert = True
    with pytest.raises(IngestionError):
        pipeline.ingest_papers([arxiv(abstract=LONG), pubmed()])
    vectors.fail_upsert = False
    result = pipeline.sync_vectors()
    assert result.chunks_inserted == 4
    assert pipeline.sync_vectors().chunks_unchanged == 4


def test_cleanup_failure_is_reported_and_repaired(pipeline, vectors):
    pipeline.ingest_papers([arxiv(abstract=LONG)])
    vectors.fail_delete = True
    with pytest.raises(IngestionError, match="obsolete chunks remain") as info:
        pipeline.ingest_papers([arxiv("2610.01234v2", abstract="Short.")])
    assert info.value.stage == "cleanup"
    assert vectors.chunk_ids("arxiv:2610.01234") == expected_ids(arxiv(), 3)
    assert "Short." in vectors.get("arxiv:2610.01234#c0").metadata.text  # new vector is in

    vectors.fail_delete = False
    summary = pipeline.ingest_papers([arxiv("2610.01234v2", abstract="Short.")])
    assert summary.papers_unchanged == ("arxiv:2610.01234",)
    assert summary.chunks_deleted == 2
    assert vectors.chunk_ids("arxiv:2610.01234") == ["arxiv:2610.01234#c0"]


# ---- sync_vectors ------------------------------------------------------------------------------


def test_sync_builds_vectors_from_sqlite(papers_db, embedder):
    IngestionPipeline(papers_db).ingest_papers([arxiv(abstract=LONG), pubmed()])
    store = InMemoryVectorStore.for_embedder(embedder)
    result = IngestionPipeline(papers_db, embedder, store).sync_vectors()
    assert result.papers == 2 and result.chunks_inserted == 4
    assert result.texts_embedded == 4 and result.vector_model == embedder.model_name
    assert store.count() == 4


def test_sync_matches_what_ingest_builds(papers_db, embedder, vectors):
    batch = [arxiv(abstract=LONG), pubmed(), pubmed("990000002", journal_ref="X")]
    IngestionPipeline(papers_db, embedder, vectors).ingest_papers(batch)
    rebuilt = InMemoryVectorStore.for_embedder(embedder)
    IngestionPipeline(papers_db, embedder, rebuilt).sync_vectors()
    assert rebuilt.records() == vectors.records()


def test_sync_is_idempotent(pipeline, embedder, vectors):
    pipeline.ingest_papers([arxiv(abstract=LONG), pubmed()])
    embedder.texts.clear()
    vectors.calls.clear()
    result = pipeline.sync_vectors()
    assert result.chunks_unchanged == 4
    assert result.chunks_inserted == result.chunks_updated == 0
    assert result.obsolete_deleted == result.orphans_deleted == 0
    assert embedder.texts == [] and vectors.calls == []


def test_sync_removes_orphans_and_obsolete_chunks_but_keeps_chart_summaries(
    pipeline, vectors, embedder
):
    paper = pubmed()
    pipeline.ingest_papers([paper])

    def vec(text):
        return embedder.embed_text(text)

    obsolete = ChunkMetadata.from_records(*_chunk_and_paper(paper, index=4, text="Old tail."))
    ghost = pubmed("990000777")
    orphan = ChunkMetadata.from_records(*_chunk_and_paper(ghost, index=0, text="Ghost."))
    figure = ChunkMetadata(
        chunk_id="module4:run-7#fig1",
        paper_id="module4:run-7",
        text="Line chart: recall by hours of sleep.",
        title="Figure 1",
        source="chart_summary",
        peer_reviewed=False,
        published="2026",
        url="https://example.org/fig1",
    )
    vectors.add([VectorRecord(metadata=m, vector=vec(m.text)) for m in (obsolete, orphan, figure)])

    result = pipeline.sync_vectors()
    assert result.obsolete_deleted == 1 and result.orphans_deleted == 1
    assert result.other_chunks_kept == 1
    assert vectors.chunk_ids() == ["module4:run-7#fig1", "pubmed:990000001#c0"]
    assert pipeline.sync_vectors().obsolete_deleted == 0


def test_sync_repairs_changed_metadata_with_reused_vectors(pipeline, vectors, embedder):
    paper = pubmed()
    pipeline.ingest_papers([paper])
    good = vectors.get("pubmed:990000001#c0")
    wrong = good.metadata.model_copy(update={"title": "Wrong title"})
    vectors.upsert([VectorRecord(metadata=wrong, vector=good.vector)])
    embedder.texts.clear()
    result = pipeline.sync_vectors()
    assert result.chunks_updated == 1 and result.vectors_reused == 1 and embedder.texts == []
    assert vectors.get("pubmed:990000001#c0") == good


def test_with_memory_store_returns_a_filled_pipeline(papers_db, embedder):
    IngestionPipeline(papers_db).ingest_papers([arxiv(abstract=LONG), pubmed()])
    p = IngestionPipeline.with_memory_store(papers_db, embedder)
    assert isinstance(p.vector_store, InMemoryVectorStore)
    assert p.vector_store.count() == 4


def test_sync_failure_leaves_sqlite_alone(pipeline, papers_db, vectors):
    IngestionPipeline(papers_db).ingest_papers([pubmed()])
    vectors.fail_upsert = True
    with pytest.raises(IngestionError, match="SQLite was not changed") as info:
        pipeline.sync_vectors()
    assert info.value.stage == "vectors"
    assert papers_db.count() == 1


# ---- fetching ----------------------------------------------------------------------------------


class FakeArxiv:
    def __init__(self, papers=(), skipped=(), total=None, error=None):
        self.result = ArxivSearchResult(
            papers=tuple(papers),
            skipped=tuple(skipped),
            total_results=total,
            start=0,
            url="https://export.arxiv.org/api/query?search_query=x",
        )
        self.error = error
        self.calls: list[tuple] = []

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        if self.error:
            raise self.error
        return self.result

    def fetch_by_ids(self, ids):
        self.calls.append(("fetch_by_ids", list(ids)))
        if self.error:
            raise self.error
        return self.result


class FakePubMed:
    def __init__(self, papers=(), skipped=(), missing=(), total=None, error=None):
        self.result = PubMedSearchResult(
            papers=tuple(papers),
            skipped=tuple(skipped),
            missing=tuple(missing),
            pmids=tuple(p.external_id for p in papers) + tuple(missing),
            total_results=total,
            start=0,
        )
        self.error = error
        self.calls: list[tuple] = []

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        if self.error:
            raise self.error
        return self.result

    def fetch_by_pmids(self, pmids):
        self.calls.append(("fetch_by_pmids", list(pmids)))
        if self.error:
            raise self.error
        return self.result


def test_ingest_arxiv_passes_search_options_and_reports_fetch(pipeline, papers_db):
    client = FakeArxiv(
        papers=[arxiv()], skipped=[SkippedEntry("2610.09999v1", "no title")], total=42
    )
    summary = pipeline.ingest_arxiv(
        client, "all:sleep", max_results=5, start=10, sort_by="submittedDate"
    )
    assert client.calls == [
        ("search", "all:sleep", {"max_results": 5, "start": 10, "sort_by": "submittedDate"})
    ]
    assert summary.source == "arxiv" and summary.query == "all:sleep"
    assert summary.total_results == 42 and summary.fetched == 1
    assert summary.fetch_skipped == (SkippedItem(id="2610.09999v1", reason="no title"),)
    assert papers_db.count() == 1


def test_ingest_pubmed_reports_skipped_and_missing(pipeline):
    client = FakePubMed(
        papers=[pubmed()],
        skipped=[SkippedRecord("990000004", "book record")],
        missing=["990000099"],
        total=57,
    )
    summary = pipeline.ingest_pubmed(client, "sleep memory", max_results=3)
    assert client.calls == [
        ("search", "sleep memory", {"max_results": 3, "start": 0, "sort_by": "relevance"})
    ]
    assert summary.source == "pubmed" and summary.total_results == 57
    assert summary.fetch_skipped == (SkippedItem(id="990000004", reason="book record"),)
    assert summary.fetch_missing == ("990000099",)
    assert summary.papers_inserted == ("pubmed:990000001",)


def test_ingest_ids_fetches_both_sources_as_one_batch(pipeline, papers_db):
    ax = FakeArxiv(papers=[arxiv("2610.01234v2")])
    pm = FakePubMed(papers=[pubmed()], missing=["990000099"])
    summary = pipeline.ingest_ids(
        arxiv_client=ax,
        arxiv_ids=["2610.01234v2", "2611.00042", "not an id"],
        pubmed_client=pm,
        pmids=["990000001", "990000099"],
    )
    assert ax.calls == [("fetch_by_ids", ["2610.01234v2", "2611.00042", "not an id"])]
    assert pm.calls == [("fetch_by_pmids", ["990000001", "990000099"])]
    assert summary.source == "ids" and summary.fetched == 2
    assert summary.fetch_missing == ("2611.00042", "not an id", "990000099")
    assert papers_db.count() == 2


def test_ingest_ids_validates_its_arguments(pipeline):
    with pytest.raises(ValueError, match="at least one"):
        pipeline.ingest_ids()
    with pytest.raises(ValueError, match="arxiv_client"):
        pipeline.ingest_ids(arxiv_ids=["2610.01234"])
    with pytest.raises(ValueError, match="pubmed_client"):
        pipeline.ingest_ids(pmids=["990000001"])


def test_fetch_failure_writes_nothing(pipeline, papers_db, vectors):
    from ingestion.pubmed_client import PubMedConnectionError

    ax = FakeArxiv(papers=[arxiv()])
    pm = FakePubMed(error=PubMedConnectionError("offline"))
    with pytest.raises(PubMedConnectionError):
        pipeline.ingest_ids(
            arxiv_client=ax, arxiv_ids=["2610.01234"], pubmed_client=pm, pmids=["990000001"]
        )
    assert papers_db.count() == 0 and vectors.count() == 0


def test_real_arxiv_client_with_fixture_feed(pipeline, papers_db, vectors):
    body = (FIXTURES / "arxiv_query.xml").read_bytes()

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    client = ArxivClient(
        opener=lambda request, timeout: Response(body),
        sleep=lambda s: None,
        now=lambda: datetime(2026, 12, 1, tzinfo=UTC),
    )
    summary = pipeline.ingest_arxiv(client, 'all:"sleep memory"', max_results=3)
    assert summary.fetched == len(summary.papers_inserted) == papers_db.count()
    assert summary.fetched + len(summary.fetch_skipped) == 3
    assert vectors.count() == summary.chunks_inserted > 0
    again = pipeline.ingest_arxiv(client, 'all:"sleep memory"', max_results=3)
    assert again.papers_unchanged == summary.papers_inserted  # new fetched_at ignored


def test_fetch_info_defaults():
    info = FetchInfo()
    assert info.source == "papers" and info.skipped == () and info.missing == ()


# ---- summaries and stats -----------------------------------------------------------------------


def test_summary_to_dict_is_json_ready(pipeline):
    import json

    summary = pipeline.ingest_papers([arxiv(), arxiv("2610.01234v1")])
    data = summary.to_dict()
    assert data["counts"]["duplicates"] == 1
    assert data["papers_inserted"] == ["arxiv:2610.01234"]
    json.dumps(data)


def test_stats_counts_sqlite_and_vectors(pipeline, papers_db):
    pipeline.ingest_papers([arxiv(abstract=LONG), pubmed(), pubmed("990000002")])
    assert pipeline.stats() == {
        "papers": 3,
        "by_source": {"arxiv": 1, "pubmed": 2},
        "peer_reviewed": 2,
        "expected_chunks": 5,
        "vector_model": pipeline.embedder.model_name,
        "vector_chunks": 5,
    }
    assert IngestionPipeline(papers_db).stats()["expected_chunks"] == 5


# ---- retrieval after ingestion -----------------------------------------------------------------


def test_ingested_papers_are_retrievable(pipeline, embedder, vectors):
    pipeline.ingest_papers(
        [
            pubmed(abstract="Slow wave sleep strengthens memory consolidation."),
            arxiv(abstract="Graph networks predict molecular properties."),
        ]
    )
    chunks = Retriever(embedder, vectors)("sleep memory consolidation", 5, {"peer_reviewed": True})
    assert [c.paper_id for c in chunks] == ["pubmed:990000001"]
