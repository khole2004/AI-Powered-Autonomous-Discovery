"""Module 2 ingestion pipeline: fetch -> metadata store -> chunks -> embeddings -> vectors.

SQLite (`MetadataStore`) is the source of truth. Vectors are derived data: they can
always be rebuilt from SQLite, because chunking and embedding are deterministic.

    with MetadataStore("data/processed/papers.sqlite3") as papers:
        pipeline = IngestionPipeline(papers, embedder, InMemoryVectorStore.for_embedder(embedder))
        pipeline.sync_vectors()                          # load existing papers into the store
        summary = pipeline.ingest_arxiv(ArxivClient(), 'all:"sleep memory"', max_results=25)

Without an embedder and vector store (`IngestionPipeline(papers)`) only SQLite is
updated; the CLI works this way because the in-memory store is lost when it exits.

How one ingest works:

1. Prepare (nothing is written). Repeated paper_ids in the batch are reduced to one
   copy: for ArXiv the highest known version wins, otherwise the last copy wins
   (the same rule as `MetadataStore.upsert_many`). Each paper is compared with the
   stored copy, ignoring `fetched_at`: new -> "inserted", different -> "updated",
   same -> "unchanged", older or version-less ArXiv copy of a versioned paper ->
   "stale" (skipped and reported, not written). Chunks are computed; a chunk whose
   text is already stored for that paper reuses the stored vector, so metadata-only
   changes call no embedder. All other texts are embedded in one batched call.
   Unchanged papers are checked too, so missing or outdated vectors are repaired.
2. Write SQLite: one `upsert_many` transaction (all or nothing).
3. Write vectors: one `upsert` with every new or changed chunk, then one `delete`
   with the paper's obsolete chunks (a shorter re-ingested paper loses its old tail
   only after the new chunks are in, so it never has zero chunks).

Failure in step 1 or 2 leaves both stores as they were. Failure in step 3 leaves
SQLite saved and the vectors out of date (old vectors and old metadata still agree
with each other); `IngestionError` says so, and re-running the same ingest or
calling `sync_vectors()` repairs it. Both are idempotent. One pipeline should be
the only writer of its stores at a time.
"""

import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ingestion.chunker import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS, chunk_paper, split_words
from ingestion.metadata_store import MetadataStore, MetadataStoreError
from ingestion.models import PaperRecord, parse_arxiv_id
from rag.embeddings import Embedder, EmbeddingError, Vector
from rag.vector_store import (
    PAPER_SOURCES,
    ChunkMetadata,
    IncompatibleEmbedderError,
    InMemoryVectorStore,
    VectorRecord,
    VectorStore,
)

logger = logging.getLogger(__name__)

FailedStage = Literal["embedding", "metadata", "vectors", "cleanup"]
IngestSource = Literal["arxiv", "pubmed", "ids", "papers"]


class IngestionError(Exception):
    """A pipeline step failed. `stage` says which; the message says what was saved.

    stage "embedding" or "metadata": nothing was written anywhere.
    stage "vectors": SQLite was saved, the vector store was not updated.
    stage "cleanup": SQLite and new vectors were saved, obsolete chunks remain.
    `summary` is the planned summary of the run (or None).
    """

    def __init__(self, message: str, *, stage: FailedStage, summary: Any = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.summary = summary


# ---- summaries ---------------------------------------------------------------------------------


class SkippedItem(BaseModel):
    """An id that was not ingested, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    reason: str


class FetchInfo(BaseModel):
    """What the fetch step reported, carried into the summary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: IngestSource = "papers"
    query: str | None = None
    total_results: int | None = None
    start: int = 0
    skipped: tuple[SkippedItem, ...] = ()
    missing: tuple[str, ...] = ()


class IngestSummary(BaseModel):
    """Result of one ingest. With `dry_run` the counts are what *would* happen.

    Chunk counts are 0 and `vector_model` is None when the pipeline has no vector store.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: IngestSource
    query: str | None
    total_results: int | None
    start: int
    dry_run: bool
    vector_model: str | None
    fetched: int
    fetch_skipped: tuple[SkippedItem, ...]
    fetch_missing: tuple[str, ...]
    duplicates: tuple[str, ...]  # paper_ids that appeared more than once in the batch
    papers_inserted: tuple[str, ...]
    papers_updated: tuple[str, ...]
    papers_unchanged: tuple[str, ...]
    papers_stale: tuple[SkippedItem, ...]
    chunks_inserted: int
    chunks_updated: int
    chunks_unchanged: int
    chunks_deleted: int
    texts_embedded: int
    vectors_reused: int
    duration_s: float

    def counts(self) -> dict[str, int]:
        return {
            "fetched": self.fetched,
            "fetch_skipped": len(self.fetch_skipped),
            "fetch_missing": len(self.fetch_missing),
            "duplicates": len(self.duplicates),
            "papers_inserted": len(self.papers_inserted),
            "papers_updated": len(self.papers_updated),
            "papers_unchanged": len(self.papers_unchanged),
            "papers_stale": len(self.papers_stale),
            "chunks_inserted": self.chunks_inserted,
            "chunks_updated": self.chunks_updated,
            "chunks_unchanged": self.chunks_unchanged,
            "chunks_deleted": self.chunks_deleted,
            "texts_embedded": self.texts_embedded,
            "vectors_reused": self.vectors_reused,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready: the counts first, then every field."""
        return {"counts": self.counts(), **self.model_dump(mode="json")}


class SyncSummary(BaseModel):
    """Result of `sync_vectors()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vector_model: str
    papers: int
    chunks_inserted: int
    chunks_updated: int
    chunks_unchanged: int
    obsolete_deleted: int  # chunks of stored papers that the paper no longer has
    orphans_deleted: int  # ArXiv/PubMed chunks whose paper is not in SQLite
    other_chunks_kept: int  # e.g. Module 4 chart_summary chunks, not managed here
    texts_embedded: int
    vectors_reused: int
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---- planning helpers --------------------------------------------------------------------------


@dataclass
class _VectorPlan:
    upserts: list[VectorRecord] = field(default_factory=list)
    obsolete: list[str] = field(default_factory=list)
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    embedded: int = 0
    reused: int = 0


def _is_older(new: PaperRecord, current: PaperRecord) -> bool:
    """True if `new` must not replace `current` (the MetadataStore version rule)."""
    return current.version is not None and (new.version is None or new.version < current.version)


def _same_content(a: PaperRecord, b: PaperRecord) -> bool:
    """Equal apart from `fetched_at`, which changes on every fetch."""
    return a.model_dump(exclude={"fetched_at"}) == b.model_dump(exclude={"fetched_at"})


def _dedupe(papers: list[PaperRecord]) -> tuple[list[PaperRecord], list[str]]:
    """One copy per paper_id, in first-appearance order; returns (papers, repeated ids)."""
    chosen: dict[str, PaperRecord] = {}
    repeated: dict[str, None] = {}
    for paper in papers:
        current = chosen.get(paper.paper_id)
        if current is None:
            chosen[paper.paper_id] = paper
            continue
        repeated[paper.paper_id] = None
        if not _is_older(paper, current):
            chosen[paper.paper_id] = paper  # same or newer version: the last copy wins
    return list(chosen.values()), list(repeated)


def _check_papers(papers: Iterable[PaperRecord]) -> list[PaperRecord]:
    if isinstance(papers, PaperRecord | str | bytes) or not isinstance(papers, Iterable):
        raise TypeError("papers must be a list (or other iterable) of PaperRecord")
    batch = list(papers)
    for position, paper in enumerate(batch):
        if not isinstance(paper, PaperRecord):
            raise TypeError(f"papers[{position}] must be a PaperRecord, got {type(paper).__name__}")
    return batch


# ---- pipeline ----------------------------------------------------------------------------------


class IngestionPipeline:
    """Connects fetching, the metadata store, chunking, embedding and the vector store.

    `embedder` and `vector_store` are given together (vectors are kept in sync) or
    both left out (SQLite only). The embedder must be the model that made the
    store's vectors, else IncompatibleEmbedderError.
    """

    def __init__(
        self,
        metadata_store: MetadataStore,
        embedder: Embedder | None = None,
        vector_store: VectorStore | None = None,
        *,
        max_words: int = DEFAULT_MAX_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
    ) -> None:
        if not isinstance(metadata_store, MetadataStore):
            raise TypeError(f"expected a MetadataStore, got {type(metadata_store).__name__}")
        if (embedder is None) != (vector_store is None):
            raise ValueError("embedder and vector_store must be given together (or neither)")
        if embedder is not None:
            if not isinstance(embedder, Embedder):
                raise TypeError(f"expected an Embedder, got {type(embedder).__name__}")
            if not isinstance(vector_store, VectorStore):
                raise TypeError(f"expected a VectorStore, got {type(vector_store).__name__}")
            if (
                embedder.model_name != vector_store.model_name
                or embedder.dimension != vector_store.dimension
            ):
                raise IncompatibleEmbedderError(
                    f"store holds {vector_store.model_name!r} "
                    f"(dimension {vector_store.dimension}); embedder is "
                    f"{embedder.model_name!r} (dimension {embedder.dimension})"
                )
        split_words("check", max_words, overlap_words)  # same ValueErrors as the chunker
        self._papers = metadata_store
        self._embedder = embedder
        self._vectors = vector_store
        self._max_words = max_words
        self._overlap_words = overlap_words

    @classmethod
    def with_memory_store(
        cls, metadata_store: MetadataStore, embedder: Embedder, **chunking: int
    ) -> "IngestionPipeline":
        """A pipeline with a fresh in-memory vector store, filled from SQLite."""
        pipeline = cls(
            metadata_store, embedder, InMemoryVectorStore.for_embedder(embedder), **chunking
        )
        pipeline.sync_vectors()
        return pipeline

    @property
    def metadata_store(self) -> MetadataStore:
        return self._papers

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    @property
    def vector_store(self) -> VectorStore | None:
        return self._vectors

    # ---- fetching -----------------------------------------------------------------------------

    def ingest_arxiv(
        self,
        client: Any,
        query: str,
        *,
        max_results: int | None = None,
        start: int = 0,
        sort_by: str = "relevance",
        dry_run: bool = False,
    ) -> IngestSummary:
        """Run an ArXiv search (an `ArxivClient`) and ingest the page of results."""
        result = client.search(query, max_results=max_results, start=start, sort_by=sort_by)
        fetch = FetchInfo(
            source="arxiv",
            query=query,
            total_results=result.total_results,
            start=result.start,
            skipped=tuple(SkippedItem(id=s.entry_id, reason=s.reason) for s in result.skipped),
        )
        return self.ingest_papers(result.papers, dry_run=dry_run, fetch=fetch)

    def ingest_pubmed(
        self,
        client: Any,
        query: str,
        *,
        max_results: int | None = None,
        start: int = 0,
        sort_by: str = "relevance",
        dry_run: bool = False,
    ) -> IngestSummary:
        """Run a PubMed search (a `PubMedClient`) and ingest the page of results."""
        result = client.search(query, max_results=max_results, start=start, sort_by=sort_by)
        fetch = FetchInfo(
            source="pubmed",
            query=query,
            total_results=result.total_results,
            start=result.start,
            skipped=tuple(SkippedItem(id=s.pmid, reason=s.reason) for s in result.skipped),
            missing=tuple(result.missing),
        )
        return self.ingest_papers(result.papers, dry_run=dry_run, fetch=fetch)

    def ingest_ids(
        self,
        *,
        arxiv_client: Any = None,
        arxiv_ids: Sequence[str] = (),
        pubmed_client: Any = None,
        pmids: Sequence[str] = (),
        dry_run: bool = False,
    ) -> IngestSummary:
        """Fetch specific papers from both sources, then ingest them as one batch.

        Both fetches finish before anything is written.
        """
        arxiv_ids, pmids = list(arxiv_ids), list(pmids)
        if not arxiv_ids and not pmids:
            raise ValueError("give at least one ArXiv id or PMID")
        if arxiv_ids and arxiv_client is None:
            raise ValueError("arxiv_ids need an arxiv_client")
        if pmids and pubmed_client is None:
            raise ValueError("pmids need a pubmed_client")

        papers: list[PaperRecord] = []
        skipped: list[SkippedItem] = []
        missing: list[str] = []
        if arxiv_ids:
            result = arxiv_client.fetch_by_ids(arxiv_ids)
            papers += result.papers
            skipped += [SkippedItem(id=s.entry_id, reason=s.reason) for s in result.skipped]
            returned = {p.external_id for p in result.papers}
            missing += [i for i in arxiv_ids if _arxiv_base(i) not in returned]
        if pmids:
            result = pubmed_client.fetch_by_pmids(pmids)
            papers += result.papers
            skipped += [SkippedItem(id=s.pmid, reason=s.reason) for s in result.skipped]
            missing += list(result.missing)
        fetch = FetchInfo(source="ids", skipped=tuple(skipped), missing=tuple(missing))
        return self.ingest_papers(papers, dry_run=dry_run, fetch=fetch)

    # ---- ingest -------------------------------------------------------------------------------

    def ingest_papers(
        self,
        papers: Iterable[PaperRecord],
        *,
        dry_run: bool = False,
        fetch: FetchInfo | None = None,
    ) -> IngestSummary:
        """Save papers to SQLite and bring their vectors up to date (see module docs)."""
        started = time.perf_counter()
        fetch = fetch or FetchInfo()
        batch = _check_papers(papers)
        selected, repeated = _dedupe(batch)
        stored = self._papers.get_many(p.paper_id for p in selected)

        inserted: list[PaperRecord] = []
        updated: list[PaperRecord] = []
        unchanged: list[PaperRecord] = []
        stale: list[SkippedItem] = []
        effective: list[PaperRecord] = []  # what SQLite will hold for each paper
        for paper in selected:
            old = stored.get(paper.paper_id)
            if old is None:
                inserted.append(paper)
            elif _same_content(paper, old):
                unchanged.append(paper)
                paper = old
            elif _is_older(paper, old):
                version = f"v{paper.version}" if paper.version else "no version"
                stale.append(
                    SkippedItem(
                        id=paper.paper_id,
                        reason=f"stored v{old.version} is newer than this copy ({version})",
                    )
                )
                paper = old
            else:
                updated.append(paper)
            effective.append(paper)

        plan = _VectorPlan()
        if self._vectors is not None:
            existing = {
                p.paper_id: self._vectors.get_many(self._vectors.chunk_ids(p.paper_id))
                for p in effective
            }
            plan = self._plan_vectors(effective, existing, embed=not dry_run)

        def summary(**actual: int) -> IngestSummary:
            counts = {
                "chunks_inserted": plan.inserted,
                "chunks_updated": plan.updated,
                "chunks_unchanged": plan.unchanged,
                "chunks_deleted": len(plan.obsolete),
                **actual,
            }
            return IngestSummary(
                source=fetch.source,
                query=fetch.query,
                total_results=fetch.total_results,
                start=fetch.start,
                dry_run=dry_run,
                vector_model=self._embedder.model_name if self._embedder else None,
                fetched=len(batch),
                fetch_skipped=fetch.skipped,
                fetch_missing=fetch.missing,
                duplicates=tuple(repeated),
                papers_inserted=tuple(p.paper_id for p in inserted),
                papers_updated=tuple(p.paper_id for p in updated),
                papers_unchanged=tuple(p.paper_id for p in unchanged),
                papers_stale=tuple(stale),
                texts_embedded=plan.embedded,
                vectors_reused=plan.reused,
                duration_s=round(time.perf_counter() - started, 6),
                **counts,
            )

        if dry_run:
            return summary()

        to_write = inserted + updated
        if to_write:
            try:
                self._papers.upsert_many(to_write)
            except MetadataStoreError as exc:
                raise IngestionError(
                    f"Saving paper metadata failed; nothing was saved: {exc}",
                    stage="metadata",
                    summary=summary(),
                ) from exc

        actual = self._write_vectors(plan, saved=len(to_write), summary=summary)
        result = summary(**actual)
        logger.info("ingest %s: %s", result.source, result.counts())
        return result

    # ---- sync ---------------------------------------------------------------------------------

    def sync_vectors(self) -> SyncSummary:
        """Make the vector store match SQLite: add missing or outdated chunks, delete
        obsolete chunks of stored papers and ArXiv/PubMed chunks whose paper is not
        in SQLite. Other sources (Module 4 chart_summary chunks) are left alone.

        SQLite is only read. Running it twice in a row changes nothing the second time.
        With the in-memory store this rebuilds vectors for this process only.
        """
        if self._vectors is None or self._embedder is None:
            raise ValueError("sync_vectors needs an embedder and a vector_store")
        started = time.perf_counter()
        papers = self._papers.list_papers()
        records = self._vectors.get_many(self._vectors.chunk_ids())

        existing: dict[str, dict[str, VectorRecord]] = {}
        for chunk_id, record in records.items():
            existing.setdefault(record.metadata.paper_id, {})[chunk_id] = record
        known = {p.paper_id for p in papers}
        orphans = [
            chunk_id
            for chunk_id, record in records.items()
            if record.metadata.source in PAPER_SOURCES and record.metadata.paper_id not in known
        ]
        other = sum(1 for r in records.values() if r.metadata.source not in PAPER_SOURCES)

        plan = self._plan_vectors(papers, existing)
        obsolete_count = len(plan.obsolete)
        plan.obsolete += orphans
        actual = self._write_vectors(plan, saved=None, summary=None)
        result = SyncSummary(
            vector_model=self._embedder.model_name,
            papers=len(papers),
            chunks_inserted=actual["chunks_inserted"],
            chunks_updated=actual["chunks_updated"],
            chunks_unchanged=actual["chunks_unchanged"],
            obsolete_deleted=obsolete_count,
            orphans_deleted=len(orphans),
            other_chunks_kept=other,
            texts_embedded=plan.embedded,
            vectors_reused=plan.reused,
            duration_s=round(time.perf_counter() - started, 6),
        )
        logger.info("sync_vectors: %s", result.to_dict())
        return result

    # ---- stats --------------------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Counts from SQLite (and the vector store, if there is one)."""
        papers = self._papers.list_papers()
        by_source = {source: 0 for source in PAPER_SOURCES}
        reviewed = 0
        chunks = 0
        for paper in papers:
            by_source[paper.source] += 1
            reviewed += paper.peer_reviewed
            chunks += len(self._chunk(paper))
        result: dict[str, Any] = {
            "papers": len(papers),
            "by_source": by_source,
            "peer_reviewed": reviewed,
            "expected_chunks": chunks,
        }
        if self._vectors is not None:
            result["vector_model"] = self._vectors.model_name
            result["vector_chunks"] = self._vectors.count()
        return result

    # ---- internals ----------------------------------------------------------------------------

    def _chunk(self, paper: PaperRecord) -> list[ChunkMetadata]:
        return [
            ChunkMetadata.from_records(chunk, paper)
            for chunk in chunk_paper(
                paper, max_words=self._max_words, overlap_words=self._overlap_words
            )
        ]

    def _plan_vectors(
        self,
        papers: list[PaperRecord],
        existing: dict[str, dict[str, VectorRecord]],
        *,
        embed: bool = True,
    ) -> _VectorPlan:
        """Work out every vector write without writing (raises IngestionError on
        embedding problems, before anything is saved). `embed=False` only counts."""
        plan = _VectorPlan()
        pending: list[tuple[ChunkMetadata, Vector | None]] = []
        texts: dict[str, None] = {}
        for paper in papers:
            old = existing.get(paper.paper_id, {})
            old_vectors: dict[str, Vector] = {}
            for record in old.values():
                old_vectors.setdefault(record.metadata.text, record.vector)
            wanted = self._chunk(paper)
            wanted_ids = {m.chunk_id for m in wanted}
            for metadata in wanted:
                stored = old.get(metadata.chunk_id)
                if stored is not None and stored.metadata == metadata:
                    plan.unchanged += 1
                    continue
                if stored is None:
                    plan.inserted += 1
                else:
                    plan.updated += 1
                vector = old_vectors.get(metadata.text)
                if vector is not None:
                    plan.reused += 1
                else:
                    texts[metadata.text] = None
                pending.append((metadata, vector))
            stale_records = [r for cid, r in old.items() if cid not in wanted_ids]
            stale_records.sort(key=lambda r: r.metadata.order_key())
            plan.obsolete += [r.chunk_id for r in stale_records]

        unique = list(texts)
        plan.embedded = len(unique)
        if not embed or self._embedder is None:
            return plan  # dry run: counts only, the embedder is not called
        try:
            vectors = self._embedder.embed_texts(unique) if unique else []
            if len(vectors) != len(unique):
                raise EmbeddingError(f"embedder returned {len(vectors)} vectors for {len(unique)}")
            by_text = dict(zip(unique, vectors, strict=True))
            plan.upserts = [
                VectorRecord(metadata=m, vector=v if v is not None else by_text[m.text])
                for m, v in pending
            ]
        except (EmbeddingError, ValueError) as exc:
            raise IngestionError(
                f"Embedding failed; nothing was saved: {exc}", stage="embedding"
            ) from exc
        plan.upserts.sort(key=lambda r: r.metadata.order_key())
        return plan

    def _write_vectors(self, plan: _VectorPlan, *, saved: int | None, summary: Any) -> dict:
        """Upsert, then delete obsolete chunks. Returns the actual chunk counts."""
        counts = {
            "chunks_inserted": 0,
            "chunks_updated": 0,
            "chunks_unchanged": plan.unchanged,
            "chunks_deleted": 0,
        }
        if self._vectors is None:
            return counts
        sqlite_note = (
            f"paper metadata for {saved} paper(s) was saved to SQLite"
            if saved is not None
            else "SQLite was not changed"
        )
        if plan.upserts:
            try:
                results = self._vectors.upsert(plan.upserts)
            except Exception as exc:
                raise IngestionError(
                    f"Updating the vector store failed ({exc}); {sqlite_note}, but no vectors "
                    "were changed. Re-run the same ingest or call sync_vectors() to repair.",
                    stage="vectors",
                    summary=summary() if summary else None,
                ) from exc
            for outcome in results.values():
                counts[f"chunks_{outcome}"] += 1
        if plan.obsolete:
            try:
                counts["chunks_deleted"] = self._vectors.delete(plan.obsolete)
            except Exception as exc:
                raise IngestionError(
                    f"Removing {len(plan.obsolete)} obsolete chunk(s) failed ({exc}); "
                    f"{sqlite_note} and new vectors were stored, but obsolete chunks remain. "
                    "Re-run the same ingest or call sync_vectors() to repair.",
                    stage="cleanup",
                    summary=summary() if summary else None,
                ) from exc
        return counts


def _arxiv_base(raw_id: str) -> str | None:
    try:
        return parse_arxiv_id(raw_id)[0]
    except ValueError:
        return None
