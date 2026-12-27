"""Module 2 retriever: query text in, ranked `RetrievedChunk`s out.

The retriever joins the two pieces built earlier: an `Embedder` (Task 5) turns the
query into a vector, and a `VectorStore` (Task 6) finds the most similar chunks.
It is backend-independent: any embedder and any store that follow those
interfaces work, as long as they use the same embedding model.

    retriever = Retriever(embedder, store)
    chunks = retriever.retrieve("sleep and memory", k=5, filters={"peer_reviewed": True})

A `Retriever` is also callable with the orchestrator's `RetrieverFn` signature,
`(query, k, filters) -> list[RetrievedChunk]`, so it can be passed straight to
`LiteratureReviewerAgent(retrieve_fn=retriever)`.

Rules:

* `query` must be a non-blank string. It is passed to the embedder unchanged.
* `k` must be an int (not a bool) and at least 1. There is no upper limit; fewer
  matching chunks simply give fewer results.
* `filters` is None, a dict (checked by `SearchFilter.from_mapping`, so unknown keys
  raise instead of being ignored) or a ready-made `SearchFilter`. Supported keys:
  `peer_reviewed`, `sources`, `paper_ids`, `sections`.
* All input is checked before the embedder is called.
* `score = (similarity + 1) / 2`, mapping the store's cosine similarity in [-1, 1]
  onto the contract's [0, 1]. The mapping never changes order, and results keep
  the store's ranking exactly; they are never re-sorted.
* An empty store, or no matching chunks, gives `[]`, never an error.
* Works for every chunk source, including Module 4's `chart_summary` chunks.
"""

import logging
import math
from collections.abc import Mapping
from typing import Any

from orchestrator.contracts import RetrievedChunk
from rag.embeddings import Embedder
from rag.vector_store import (
    IncompatibleEmbedderError,
    SearchFilter,
    SearchHit,
    VectorStore,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

# Similarities this far outside [-1, 1] are float rounding and are clamped; larger
# errors mean a broken store and raise.
SIMILARITY_TOLERANCE = 1e-6


def similarity_to_score(similarity: float) -> float:
    """Map cosine similarity in [-1, 1] to a `RetrievedChunk.score` in [0, 1].

    -1 -> 0.0, 0 -> 0.5, 1 -> 1.0. Tiny rounding overshoots are clamped.
    """
    if isinstance(similarity, bool) or not isinstance(similarity, int | float):
        raise TypeError(f"similarity must be a number, got {type(similarity).__name__}")
    if not math.isfinite(similarity):
        raise ValueError(f"similarity must be finite, got {similarity!r}")
    if not -1.0 - SIMILARITY_TOLERANCE <= similarity <= 1.0 + SIMILARITY_TOLERANCE:
        raise ValueError(f"similarity must be in [-1, 1], got {similarity!r}")
    return min(1.0, max(0.0, (float(similarity) + 1.0) / 2.0))


def check_query(query: object) -> str:
    """Return `query` unchanged if it is a non-blank string."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a string, got {type(query).__name__}")
    if not query.strip():
        raise ValueError("query must not be empty or whitespace only")
    return query


def check_k(k: object) -> int:
    """Return `k` if it is an int (not a bool) of at least 1."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return k


def to_search_filter(filters: object) -> SearchFilter | None:
    """Accept None, a dict of filters or a `SearchFilter`."""
    if filters is None or isinstance(filters, SearchFilter):
        return filters
    if isinstance(filters, Mapping):
        return SearchFilter.from_mapping(filters)
    raise TypeError(f"filters must be a dict, a SearchFilter or None, got {type(filters).__name__}")


class Retriever:
    """Embeds a query and returns the most similar stored chunks as `RetrievedChunk`s.

    The embedder must be the model that made the store's vectors (same `model_name`
    and `dimension`), otherwise `IncompatibleEmbedderError` is raised here, before
    any query is run.
    """

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        if not isinstance(embedder, Embedder):
            raise TypeError(f"expected an Embedder, got {type(embedder).__name__}")
        if not isinstance(store, VectorStore):
            raise TypeError(f"expected a VectorStore, got {type(store).__name__}")
        if embedder.model_name != store.model_name or embedder.dimension != store.dimension:
            raise IncompatibleEmbedderError(
                f"store holds {store.model_name!r} (dimension {store.dimension}); "
                f"embedder is {embedder.model_name!r} (dimension {embedder.dimension})"
            )
        self._embedder = embedder
        self._store = store

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def store(self) -> VectorStore:
        return self._store

    def __repr__(self) -> str:
        return (
            f"Retriever(model_name={self._embedder.model_name!r}, "
            f"dimension={self._embedder.dimension})"
        )

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filters: Mapping[str, Any] | SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        """The `k` chunks most similar to `query`, best first, as contract objects."""
        query = check_query(query)
        k = check_k(k)
        search_filter = to_search_filter(filters)

        vector = self._embedder.embed_text(query)
        hits = self._store.search(vector, k, search_filter)

        chunks: list[RetrievedChunk] = []
        for hit in hits:
            if not isinstance(hit, SearchHit):
                raise VectorStoreError(f"store returned {type(hit).__name__}, expected SearchHit")
            chunks.append(hit.metadata.to_retrieved_chunk(similarity_to_score(hit.similarity)))
        if len(chunks) > k:
            raise VectorStoreError(f"store returned {len(chunks)} hits for k={k}")

        logger.debug("retrieve: k=%d filters=%r -> %d chunks", k, search_filter, len(chunks))
        return chunks

    # A Retriever is itself a RetrieverFn: retriever(query, k, filters).
    __call__ = retrieve
