"""Module 2 factory: a ready-to-use local Retriever built from the paper database.

    local = build_local_retriever("data/processed/papers.sqlite3")
    chunks = local.retriever("sleep and memory", 5, {"peer_reviewed": True})
    local.info.papers, local.info.chunks

The SQLite metadata store (filled by `python -m ingestion ...`) is the source of
truth. This function opens it, chunks and embeds every stored paper into an
in-memory vector store, closes the database again and returns a `Retriever`.
The index lives only in this process and is rebuilt on every call. No paper data
is written: the only write is MetadataStore's idempotent schema check on open, so
the file must be writable.

IMPORTANT: the embedder is `FakeEmbedder`, a deterministic hash of words and word
pairs. Retrieval is therefore keyword-like (shared words rank higher), NOT
semantic: synonyms and paraphrases are not matched. A real embedding model and a
persistent vector database are separate, later work.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ingestion.chunker import DEFAULT_MAX_WORDS, DEFAULT_OVERLAP_WORDS
from ingestion.metadata_store import MetadataStore, MetadataStoreError
from ingestion.pipeline import IngestionError, IngestionPipeline
from rag.embeddings import FakeEmbedder
from rag.retriever import Retriever

DEFAULT_EMBEDDING_DIMENSION = 256


class LocalRetrieverError(Exception):
    """The local retriever could not be built (missing, empty or unreadable database)."""


def ingest_hint(db_path: Path) -> str:
    return (
        f'python -m ingestion arxiv --query "all:your topic" --max-results 25 --db "{db_path}" '
        f'(or: python -m ingestion pubmed --query "your topic" --db "{db_path}")'
    )


@dataclass(frozen=True)
class LocalRetrieverInfo:
    """What was loaded. Contains no secrets."""

    db_path: str
    papers: int
    chunks: int
    model_name: str
    dimension: int
    retrieval: str = "keyword-like (FakeEmbedder word hashing), not semantic"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalRetriever:
    """A Retriever over every paper in the database, plus a description of it."""

    retriever: Retriever
    info: LocalRetrieverInfo


def build_local_retriever(
    db_path: str | Path,
    *,
    dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> LocalRetriever:
    """Build an in-memory index of every paper in `db_path` and return its Retriever.

    Raises LocalRetrieverError if the file does not exist (it is never created
    here), holds no papers, or cannot be read.
    """
    path = Path(db_path)
    if not path.is_file():
        raise LocalRetrieverError(
            f"No paper database found at {path}. Ingest papers first, e.g. {ingest_hint(path)}"
        )
    embedder = FakeEmbedder(dimension)
    try:
        with MetadataStore(path) as store:
            papers = store.count()
            if papers == 0:
                raise LocalRetrieverError(
                    f"The paper database {path} holds no papers. Ingest papers first, "
                    f"e.g. {ingest_hint(path)}"
                )
            pipeline = IngestionPipeline.with_memory_store(
                store, embedder, max_words=max_words, overlap_words=overlap_words
            )
    except (MetadataStoreError, IngestionError) as exc:
        raise LocalRetrieverError(f"Cannot build the local retriever from {path}: {exc}") from exc

    vectors = pipeline.vector_store
    if vectors is None:  # with_memory_store always creates one; defensive only
        raise LocalRetrieverError("The ingestion pipeline did not create a vector store")
    info = LocalRetrieverInfo(
        db_path=str(path),
        papers=papers,
        chunks=vectors.count(),
        model_name=embedder.model_name,
        dimension=embedder.dimension,
    )
    return LocalRetriever(retriever=Retriever(embedder, vectors), info=info)
