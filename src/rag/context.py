"""Module 2 context builder: turns retrieved chunks into a prompt-ready context.

    context = build_context(retriever("sleep and memory", 10, {"peer_reviewed": True}))
    prompt = f"{CITATION_INSTRUCTIONS}\n\n{context.text}"
    allowed = context.citation_ids        # the only ids the model may cite

Selection (deterministic; the input order does not matter):

1. Every input is validated as a `RetrievedChunk` (dicts are accepted).
2. Chunks are sorted: highest `score` first; on equal score peer-reviewed first; then
   `paper_id`, the numeric chunk index (`#c2` before `#c10`), then `chunk_id`.
3. Each chunk is taken or dropped with a reason, in this order of checks:
   - "duplicate_id": the same chunk_id was already seen (the same id with *different*
     text raises ValueError instead: ids must be unique);
   - "duplicate_text": the same text (whitespace and case ignored) is already selected
     under another id, e.g. an ArXiv preprint and its PubMed version;
   - "near_duplicate": at least `near_duplicate_threshold` of its 8-word sequences
     already appear in one selected chunk. Neighbouring chunks of one paper share only
     the chunker's 40-word overlap (about 0.2), so they are kept;
   - "paper_limit": the paper already has `max_chunks_per_paper` chunks;
   - "chunk_limit": `max_chunks` chunks are already selected;
   - "over_budget": its rendered block would take the context past `max_words`. A
     later, smaller chunk may still fit.
4. Chunk text is never shortened, so every cited passage is exactly what was
   retrieved. If nothing fits, the context is empty and every chunk is "over_budget".

The budget is counted in words of the rendered context (no tokenizer is needed;
English is roughly 1.3 tokens per word). Each chunk block starts with its citation
token, `[chunk_id]`, followed by its source metadata and its full text.
"""

import re
import unicodedata
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from orchestrator.contracts import RetrievedChunk

SHINGLE_WORDS = 8

DropReason = Literal[
    "duplicate_id",
    "duplicate_text",
    "near_duplicate",
    "paper_limit",
    "chunk_limit",
    "over_budget",
]

CITATION_INSTRUCTIONS = (
    "Use only the context chunks below. Cite every claim with the chunk id in square "
    "brackets, copied exactly as shown, e.g. [arxiv:2610.01234#c7]. Use one id per "
    "bracket, or separate several ids with semicolons: [id1; id2]. Never cite an id that "
    "is not in the context, never invent numbers, and say so when the context does not "
    "support an answer. Mark which evidence is peer reviewed and which is a preprint."
)


class ContextBudget(BaseModel):
    """Limits for one context. All limits apply together."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_words: StrictInt = Field(default=1500, ge=1)
    max_chunks: StrictInt = Field(default=8, ge=1)
    max_chunks_per_paper: StrictInt | None = Field(default=3, ge=1)
    near_duplicate_threshold: float = Field(default=0.8, gt=0.0, le=1.0)

    @field_validator("near_duplicate_threshold", mode="before")
    @classmethod
    def _real_number(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("near_duplicate_threshold must be a number")
        return value


class DroppedChunk(BaseModel):
    """A chunk that was not put in the context, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    reason: DropReason
    duplicate_of: str | None = None


class BuiltContext(BaseModel):
    """A prompt-ready context and exactly which chunks it contains."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    chunks: tuple[RetrievedChunk, ...]
    dropped: tuple[DroppedChunk, ...]
    words_used: int
    budget: ContextBudget

    @property
    def citation_ids(self) -> tuple[str, ...]:
        """The chunk ids in the context, in context order: the only valid citations."""
        return tuple(c.chunk_id for c in self.chunks)


# ---- helpers (also used by rag.grounding) ------------------------------------------------------


def as_chunks(chunks: Iterable[RetrievedChunk | dict[str, Any]]) -> list[RetrievedChunk]:
    """Validate each item as a RetrievedChunk (dicts allowed)."""
    if isinstance(chunks, RetrievedChunk | dict | str | bytes) or not isinstance(chunks, Iterable):
        raise TypeError("chunks must be a list (or other iterable) of RetrievedChunk")
    result: list[RetrievedChunk] = []
    for position, item in enumerate(chunks):
        if isinstance(item, RetrievedChunk):
            result.append(item)
        elif isinstance(item, dict):
            result.append(RetrievedChunk.model_validate(item))
        else:
            raise TypeError(
                f"chunks[{position}] must be a RetrievedChunk or dict, got {type(item).__name__}"
            )
    return result


def check_unique_ids(chunks: Iterable[RetrievedChunk]) -> None:
    """ValueError if one chunk_id appears with two different texts."""
    seen: dict[str, str] = {}
    for chunk in chunks:
        previous = seen.setdefault(chunk.chunk_id, chunk.text)
        if previous != chunk.text:
            raise ValueError(f"chunk_id {chunk.chunk_id!r} appears with two different texts")


def normalize_text(text: str) -> str:
    """Compatibility-normalised, case-folded text with single spaces."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def chunk_index(chunk_id: str) -> int | None:
    """The numeric index of a `...#c<n>` chunk id, or None (e.g. Module 4 ids)."""
    match = re.search(r"#c(\d+)$", chunk_id)
    return int(match.group(1)) if match else None


def sort_key(chunk: RetrievedChunk) -> tuple:
    """Deterministic context order (see module docs)."""
    index = chunk_index(chunk.chunk_id)
    numeric = (0, index) if index is not None else (1, 0)
    return (-chunk.score, not chunk.peer_reviewed, chunk.paper_id, numeric, chunk.chunk_id)


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"\w+", normalize_text(text))
    if len(words) <= SHINGLE_WORDS:
        return frozenset([tuple(words)]) if words else frozenset()
    return frozenset(
        tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)
    )


def _containment(candidate: frozenset, kept: frozenset) -> float:
    if not candidate:
        return 0.0
    return len(candidate & kept) / len(candidate)


def format_chunk(chunk: RetrievedChunk) -> str:
    """One context block. The first line is the exact citation token."""
    return "\n".join(
        [
            f"[{chunk.chunk_id}]",
            f"source: {chunk.source} | peer_reviewed: {str(chunk.peer_reviewed).lower()} | "
            f"published: {chunk.published} | score: {chunk.score:.2f}",
            f"title: {chunk.title}",
            f"url: {chunk.url}",
            f"text: {chunk.text}",
        ]
    )


def _word_count(text: str) -> int:
    return len(text.split())


# ---- builder -----------------------------------------------------------------------------------


def build_context(
    chunks: Iterable[RetrievedChunk | dict[str, Any]],
    budget: ContextBudget | None = None,
) -> BuiltContext:
    """Select, de-duplicate and render chunks within `budget` (see module docs)."""
    if budget is None:
        budget = ContextBudget()
    elif not isinstance(budget, ContextBudget):
        raise TypeError(f"budget must be a ContextBudget, got {type(budget).__name__}")
    candidates = as_chunks(chunks)
    check_unique_ids(candidates)
    candidates.sort(key=sort_key)

    selected: list[RetrievedChunk] = []
    blocks: list[str] = []
    dropped: list[DroppedChunk] = []
    seen_ids: set[str] = set()
    texts: dict[str, str] = {}  # normalized text -> chunk_id of the selected chunk
    shingles: list[tuple[str, frozenset]] = []
    per_paper: dict[str, int] = {}
    words_used = 0

    for chunk in candidates:
        cid = chunk.chunk_id

        def drop(reason: DropReason, duplicate_of: str | None = None, cid: str = cid) -> None:
            dropped.append(DroppedChunk(chunk_id=cid, reason=reason, duplicate_of=duplicate_of))

        if cid in seen_ids:
            drop("duplicate_id", cid)
            continue
        seen_ids.add(cid)

        normalized = normalize_text(chunk.text)
        if normalized in texts:
            drop("duplicate_text", texts[normalized])
            continue
        own = _shingles(chunk.text)
        near = next(
            (
                kept_id
                for kept_id, kept in shingles
                if _containment(own, kept) >= budget.near_duplicate_threshold
            ),
            None,
        )
        if near is not None:
            drop("near_duplicate", near)
            continue
        if (
            budget.max_chunks_per_paper is not None
            and per_paper.get(chunk.paper_id, 0) >= budget.max_chunks_per_paper
        ):
            drop("paper_limit")
            continue
        if len(selected) >= budget.max_chunks:
            drop("chunk_limit")
            continue
        block = format_chunk(chunk)
        block_words = _word_count(block)
        if words_used + block_words > budget.max_words:
            drop("over_budget")
            continue

        selected.append(chunk)
        blocks.append(block)
        texts[normalized] = cid
        shingles.append((cid, own))
        per_paper[chunk.paper_id] = per_paper.get(chunk.paper_id, 0) + 1
        words_used += block_words

    return BuiltContext(
        text="\n\n".join(blocks),
        chunks=tuple(selected),
        dropped=tuple(dropped),
        words_used=words_used,
        budget=budget,
    )
