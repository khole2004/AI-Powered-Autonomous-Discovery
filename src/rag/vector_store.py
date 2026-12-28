"""Module 2 vector store: the backend-independent interface plus an in-memory store.

A store holds `VectorRecord`s: one chunk's metadata plus its embedding vector.
Each record carries every field the shared `RetrievedChunk` contract needs (copied
from the paper), so the store can filter *before* choosing the top k, which is how
Milvus and Pinecone work too, and the retriever never needs a second lookup.

    store = InMemoryVectorStore.for_embedder(embedder)
    records = [
        VectorRecord(metadata=ChunkMetadata.from_records(chunk, paper), vector=vector)
        for chunk, vector in zip(chunks, embedder.embed_texts([c.text for c in chunks]))
    ]
    store.upsert(records)
    hits = store.search(embedder.embed_text("sleep and memory"), k=5,
                        filters=SearchFilter(peer_reviewed=True))

Rules:

* One store = one embedding model (`model_name`, `dimension`). Every stored vector
  and every query vector must have that dimension, finite values and unit length
  (checked with Task 5's `validate_vector`).
* `add` refuses ids that are already stored; `upsert` inserts or replaces and
  reports "inserted" / "updated" / "unchanged", like `MetadataStore`.
* Every write is all-or-nothing: the whole batch is checked first. The same
  `chunk_id` twice in one batch is refused rather than silently keeping one copy.
* Search compares the query with every matching vector using Task 5's
  `cosine_similarity` and returns hits from most to least similar. Ties are broken
  by `paper_id`, then the numeric chunk `index` (so `#c2` comes before `#c10`), then
  `chunk_id`, so the order is always the same. `similarity` is the raw cosine value
  in [-1, 1]; mapping it to `RetrievedChunk.score` in [0, 1] is the retriever's job.
* An empty store, or no matching chunks, gives an empty list, never an error.
* The in-memory store is safe to share between threads. It keeps nothing on disk.
"""

import threading
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)

from ingestion.models import ChunkRecord, PaperRecord, make_chunk_id, make_paper_id
from orchestrator.contracts import RetrievedChunk
from rag.embeddings import (
    Embedder,
    EmbeddingOutputError,
    Vector,
    check_dimension,
    cosine_similarity,
    validate_vector,
)

ChunkSource = Literal["arxiv", "pubmed", "chart_summary"]
UpsertResult = Literal["inserted", "updated", "unchanged"]
PAPER_SOURCES = ("arxiv", "pubmed")


# ---- errors ------------------------------------------------------------------------------------


class VectorStoreError(Exception):
    """Any problem storing or searching vectors."""


class DuplicateChunkError(VectorStoreError):
    """`add` was given an id that is already stored, or a batch repeats an id."""


class DimensionMismatchError(VectorStoreError, ValueError):
    """A vector's length differs from the store's dimension."""


class InvalidVectorError(VectorStoreError, ValueError):
    """A vector has non-finite values, is not unit length, or is not numbers at all."""


class IncompatibleEmbedderError(VectorStoreError, ValueError):
    """An embedder's model_name or dimension differs from the store's."""


# ---- records -----------------------------------------------------------------------------------


class ChunkMetadata(BaseModel):
    """Everything about one chunk except its vector. Immutable once created.

    For ArXiv and PubMed chunks the paper/chunk relationship is checked:
    `paper_id` must be a valid id for `source` (e.g. "arxiv:2610.01234") and
    `chunk_id` must be `<paper_id>#c<index>`; PubMed chunks are always peer reviewed.
    Build these with `from_records(chunk, paper)`.

    Module 4 `chart_summary` chunks have no PaperRecord: build them directly. Their
    `chunk_id` and `paper_id` format is defined by Module 4, so only non-empty text
    is required; `index` defaults to 0.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    index: int = Field(default=0, ge=0)
    section: str | None = None
    text: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    source: ChunkSource
    peer_reviewed: bool
    published: str = Field(..., min_length=4)
    url: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _check_relationships(self) -> "ChunkMetadata":
        for name in ("chunk_id", "paper_id", "text", "title", "published", "url"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be blank")
        if self.source not in PAPER_SOURCES:
            return self  # chart_summary: ids are defined by Module 4
        prefix, _, external_id = self.paper_id.partition(":")
        if prefix != self.source or not external_id:
            raise ValueError(f"paper_id {self.paper_id!r} is not a {self.source} paper id")
        try:
            expected_paper_id = make_paper_id(self.source, external_id)
        except ValueError as exc:
            raise ValueError(f"paper_id {self.paper_id!r}: {exc}") from exc
        if expected_paper_id != self.paper_id:
            raise ValueError(f"paper_id {self.paper_id!r} should be {expected_paper_id!r}")
        expected_chunk_id = make_chunk_id(self.paper_id, self.index)
        if self.chunk_id != expected_chunk_id:
            raise ValueError(f"chunk_id {self.chunk_id!r} does not match {expected_chunk_id!r}")
        if self.source == "pubmed" and not self.peer_reviewed:
            raise ValueError("PubMed chunks are always peer reviewed")
        return self

    @classmethod
    def from_records(cls, chunk: ChunkRecord, paper: PaperRecord) -> "ChunkMetadata":
        """Combine a Task 1 chunk with its paper (raises if the chunk is not from it)."""
        if not isinstance(chunk, ChunkRecord) or not isinstance(paper, PaperRecord):
            raise TypeError("from_records needs a ChunkRecord and a PaperRecord")
        if chunk.paper_id != paper.paper_id:
            raise ValueError(
                f"Chunk {chunk.chunk_id!r} belongs to {chunk.paper_id!r}, not {paper.paper_id!r}"
            )
        return cls(
            chunk_id=chunk.chunk_id,
            paper_id=chunk.paper_id,
            index=chunk.index,
            section=chunk.section,
            text=chunk.text,
            title=paper.title,
            source=paper.source,
            peer_reviewed=paper.peer_reviewed,
            published=paper.published,
            url=paper.url,
        )

    def to_retrieved_chunk(self, score: float) -> RetrievedChunk:
        """The shared contract object; `score` must already be in [0, 1]."""
        return RetrievedChunk(
            chunk_id=self.chunk_id,
            paper_id=self.paper_id,
            title=self.title,
            source=self.source,
            peer_reviewed=self.peer_reviewed,
            published=self.published,
            text=self.text,
            score=score,
            url=self.url,
        )

    def order_key(self) -> tuple[str, int, str]:
        """Deterministic tie-break order: paper, numeric chunk index, then chunk_id."""
        return (self.paper_id, self.index, self.chunk_id)


class VectorRecord(BaseModel):
    """One chunk's metadata and its unit-length embedding vector. Immutable.

    The vector is checked on creation (finite numbers, unit length). Its dimension
    is checked by the store, which knows which dimension it expects.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    metadata: ChunkMetadata
    vector: Vector

    @field_validator("vector", mode="before")
    @classmethod
    def _check_vector(cls, value: object) -> Vector:
        tolist = getattr(value, "tolist", None)
        if callable(tolist):  # numpy-like arrays: convert before measuring length
            value = tolist()
        try:
            length = len(value)  # type: ignore[arg-type]
        except TypeError:
            length = -1
        if length == 0:
            raise ValueError("vector must not be empty")
        try:
            return validate_vector(value, length)
        except EmbeddingOutputError as exc:
            raise ValueError(str(exc)) from exc

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id


class SearchHit(BaseModel):
    """One search result: the stored record and its raw cosine similarity in [-1, 1]."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record: VectorRecord
    similarity: float = Field(..., ge=-1.0, le=1.0)

    @property
    def chunk_id(self) -> str:
        return self.record.chunk_id

    @property
    def metadata(self) -> ChunkMetadata:
        return self.record.metadata


class SearchFilter(BaseModel):
    """Conditions a chunk must meet to be searched. Unset fields match everything.

    All set fields must match (AND); within a set field any listed value matches (OR).
    An empty set is refused, because it would silently match nothing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    peer_reviewed: StrictBool | None = None  # strict: "yes" or 1 must not mean True
    sources: frozenset[ChunkSource] | None = None
    paper_ids: frozenset[str] | None = None
    sections: frozenset[str] | None = None

    @field_validator("sources", "paper_ids", "sections", mode="before")
    @classmethod
    def _non_empty_set(cls, value: object) -> object:
        if isinstance(value, str | bytes):
            raise ValueError("give a list or set of values, not a single string")
        if hasattr(value, "__len__") and len(value) == 0:  # type: ignore[arg-type]
            raise ValueError("an empty set would match nothing; leave it unset instead")
        return value  # anything else that is not a collection is rejected by Pydantic

    @classmethod
    def from_mapping(cls, filters: Mapping[str, Any] | None) -> "SearchFilter | None":
        """Build from the orchestrator's `filters` dict (e.g. {"peer_reviewed": True}).

        Unknown keys raise, so a filter is never silently ignored.
        """
        if filters is None:
            return None
        if not isinstance(filters, Mapping):
            raise TypeError(f"filters must be a dict, got {type(filters).__name__}")
        unknown = sorted(set(filters) - set(cls.model_fields))
        if unknown:
            raise ValueError(
                f"unsupported filter(s): {', '.join(map(str, unknown))} "
                f"(supported: {', '.join(cls.model_fields)})"
            )
        return cls.model_validate(dict(filters))

    def matches(self, metadata: ChunkMetadata) -> bool:
        if self.peer_reviewed is not None and metadata.peer_reviewed != self.peer_reviewed:
            return False
        if self.sources is not None and metadata.source not in self.sources:
            return False
        if self.paper_ids is not None and metadata.paper_id not in self.paper_ids:
            return False
        return self.sections is None or metadata.section in self.sections


# ---- interface ---------------------------------------------------------------------------------


@runtime_checkable
class VectorStore(Protocol):
    """What the retriever and ingestion pipeline need from any vector backend."""

    @property
    def dimension(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def add(self, records: Iterable[VectorRecord]) -> None: ...

    def upsert(self, records: Iterable[VectorRecord]) -> dict[str, UpsertResult]: ...

    def delete(self, chunk_ids: Iterable[str]) -> int: ...

    def delete_paper(self, paper_id: str) -> int: ...

    def get(self, chunk_id: str) -> VectorRecord | None: ...

    def get_many(self, chunk_ids: Iterable[str]) -> dict[str, VectorRecord]: ...

    def chunk_ids(self, paper_id: str | None = None) -> list[str]: ...

    def count(self) -> int: ...

    def search(
        self, query_vector: Vector, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchHit]: ...


# ---- in-memory implementation ------------------------------------------------------------------


class InMemoryVectorStore:
    """Exact (brute-force) vector search held in a dict. Deterministic; for tests,
    development and small collections. Thread-safe."""

    def __init__(self, *, dimension: int, model_name: str) -> None:
        self._dimension = check_dimension(dimension)
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self._model_name = model_name
        self._records: dict[str, VectorRecord] = {}
        self._lock = threading.RLock()

    @classmethod
    def for_embedder(cls, embedder: Embedder) -> "InMemoryVectorStore":
        """An empty store for vectors made by `embedder` (same model_name and dimension)."""
        if not isinstance(embedder, Embedder):
            raise TypeError(f"expected an Embedder, got {type(embedder).__name__}")
        return cls(dimension=embedder.dimension, model_name=embedder.model_name)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def check_embedder(self, embedder: Embedder) -> None:
        """Raise IncompatibleEmbedderError unless `embedder` made this store's vectors."""
        if not isinstance(embedder, Embedder):
            raise TypeError(f"expected an Embedder, got {type(embedder).__name__}")
        if embedder.model_name != self._model_name or embedder.dimension != self._dimension:
            raise IncompatibleEmbedderError(
                f"store holds {self._model_name!r} (dimension {self._dimension}); "
                f"embedder is {embedder.model_name!r} (dimension {embedder.dimension})"
            )

    def __repr__(self) -> str:
        return (
            f"InMemoryVectorStore(model_name={self._model_name!r}, "
            f"dimension={self._dimension}, count={self.count()})"
        )

    # ---- validation ---------------------------------------------------------------------------

    def _check_vector(self, vector: object, what: str) -> Vector:
        try:
            length = len(vector)  # type: ignore[arg-type]
        except TypeError:
            length = None
        if length is not None and length != self._dimension:
            raise DimensionMismatchError(
                f"{what} has dimension {length}, store expects {self._dimension}"
            )
        try:
            return validate_vector(vector, self._dimension)
        except EmbeddingOutputError as exc:
            raise InvalidVectorError(f"{what}: {exc}") from exc

    def _check_batch(self, records: Iterable[VectorRecord]) -> list[VectorRecord]:
        """Check a whole batch before any write (all-or-nothing)."""
        if isinstance(records, VectorRecord | str | bytes) or not isinstance(records, Iterable):
            raise TypeError("records must be a list (or other iterable) of VectorRecord")
        batch = list(records)
        seen: set[str] = set()
        for position, record in enumerate(batch):
            if not isinstance(record, VectorRecord):
                raise TypeError(
                    f"records[{position}] must be a VectorRecord, got {type(record).__name__}"
                )
            self._check_vector(record.vector, f"vector for {record.chunk_id!r}")
            if record.chunk_id in seen:
                raise DuplicateChunkError(f"chunk_id {record.chunk_id!r} appears twice in batch")
            seen.add(record.chunk_id)
        return batch

    @staticmethod
    def _check_ids(chunk_ids: Iterable[str]) -> list[str]:
        if isinstance(chunk_ids, str | bytes) or not isinstance(chunk_ids, Iterable):
            raise TypeError("chunk_ids must be a list (or other iterable) of strings")
        ids = list(chunk_ids)
        for position, chunk_id in enumerate(ids):
            if not isinstance(chunk_id, str):
                raise TypeError(
                    f"chunk_ids[{position}] must be a string, got {type(chunk_id).__name__}"
                )
        return ids

    # ---- writing ------------------------------------------------------------------------------

    def add(self, records: Iterable[VectorRecord]) -> None:
        """Add new records. Raises DuplicateChunkError (and adds nothing) if any id
        is already stored or repeated in the batch."""
        batch = self._check_batch(records)
        with self._lock:
            taken = [r.chunk_id for r in batch if r.chunk_id in self._records]
            if taken:
                raise DuplicateChunkError(f"already stored: {', '.join(taken)}")
            for record in batch:
                self._records[record.chunk_id] = record

    def upsert(self, records: Iterable[VectorRecord]) -> dict[str, UpsertResult]:
        """Add or replace records. Returns {chunk_id: "inserted"|"updated"|"unchanged"}
        in batch order. An identical copy is "unchanged". A repeated id in the batch
        raises DuplicateChunkError and nothing is written."""
        batch = self._check_batch(records)
        results: dict[str, UpsertResult] = {}
        with self._lock:
            for record in batch:
                stored = self._records.get(record.chunk_id)
                if stored is None:
                    results[record.chunk_id] = "inserted"
                elif stored == record:
                    results[record.chunk_id] = "unchanged"
                    continue
                else:
                    results[record.chunk_id] = "updated"
                self._records[record.chunk_id] = record
        return results

    def delete(self, chunk_ids: Iterable[str]) -> int:
        """Remove these ids; returns how many were actually stored. Missing ids are ignored."""
        ids = self._check_ids(chunk_ids)
        with self._lock:
            removed = 0
            for chunk_id in dict.fromkeys(ids):  # a repeated id counts once
                if self._records.pop(chunk_id, None) is not None:
                    removed += 1
            return removed

    def delete_paper(self, paper_id: str) -> int:
        """Remove every chunk of one paper (e.g. before re-ingesting a shorter version)."""
        if not isinstance(paper_id, str):
            raise TypeError(f"paper_id must be a string, got {type(paper_id).__name__}")
        with self._lock:
            doomed = [cid for cid, r in self._records.items() if r.metadata.paper_id == paper_id]
            for chunk_id in doomed:
                del self._records[chunk_id]
            return len(doomed)

    def clear(self) -> int:
        """Remove everything; returns how many records were removed."""
        with self._lock:
            removed = len(self._records)
            self._records.clear()
            return removed

    # ---- reading ------------------------------------------------------------------------------

    def get(self, chunk_id: str) -> VectorRecord | None:
        if not isinstance(chunk_id, str):
            raise TypeError(f"chunk_id must be a string, got {type(chunk_id).__name__}")
        with self._lock:
            return self._records.get(chunk_id)

    def get_many(self, chunk_ids: Iterable[str]) -> dict[str, VectorRecord]:
        """{chunk_id: record} in the order asked for; missing ids are left out."""
        ids = self._check_ids(chunk_ids)
        with self._lock:
            return {cid: self._records[cid] for cid in ids if cid in self._records}

    def chunk_ids(self, paper_id: str | None = None) -> list[str]:
        """Stored chunk ids, of one paper or (None) of all, in (paper_id, index, chunk_id)
        order. An unknown paper gives []. Used to find obsolete and orphaned chunks."""
        if paper_id is not None and not isinstance(paper_id, str):
            raise TypeError(f"paper_id must be a string or None, got {type(paper_id).__name__}")
        with self._lock:
            snapshot = [
                r
                for r in self._records.values()
                if paper_id is None or r.metadata.paper_id == paper_id
            ]
        return [r.chunk_id for r in sorted(snapshot, key=lambda r: r.metadata.order_key())]

    def records(self) -> list[VectorRecord]:
        """Every stored record in the deterministic (paper_id, index, chunk_id) order."""
        with self._lock:
            snapshot = list(self._records.values())
        return sorted(snapshot, key=lambda r: r.metadata.order_key())

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def __len__(self) -> int:
        return self.count()

    def __contains__(self, chunk_id: object) -> bool:
        if not isinstance(chunk_id, str):
            return False
        with self._lock:
            return chunk_id in self._records

    # ---- search -------------------------------------------------------------------------------

    def search(
        self, query_vector: Vector, k: int = 5, filters: SearchFilter | None = None
    ) -> list[SearchHit]:
        """The `k` most similar matching records, most similar first.

        Filters are applied before the top k are chosen. Ties keep the documented
        (paper_id, index, chunk_id) order. Fewer than k matches gives all of them;
        none gives [].
        """
        query = self._check_vector(query_vector, "query vector")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be an int >= 1, got {k!r}")
        if filters is not None and not isinstance(filters, SearchFilter):
            raise TypeError(
                "filters must be a SearchFilter (use SearchFilter.from_mapping for a dict)"
            )
        with self._lock:
            candidates = list(self._records.values())
        if filters is not None:
            candidates = [r for r in candidates if filters.matches(r.metadata)]
        scored = [(cosine_similarity(query, r.vector), r) for r in candidates]
        scored.sort(key=lambda item: (-item[0], item[1].metadata.order_key()))
        return [SearchHit(record=r, similarity=s) for s, r in scored[:k]]
