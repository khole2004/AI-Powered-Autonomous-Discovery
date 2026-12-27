"""Module 2 literature data models: papers, chunks, paper ids and the peer-review rule.

Every later Module 2 step uses these two models: the ArXiv and PubMed clients
produce `PaperRecord`s, the chunker turns them into `ChunkRecord`s, and the
retriever converts a chunk back into the shared `RetrievedChunk` contract with
`ChunkRecord.to_retrieved_chunk`.

Rules taken from `docs/contracts.md`:

* `paper_id` is `arxiv:<id>` (without the version suffix) or `pubmed:<pmid>`.
* `chunk_id` is `<paper_id>#c<n>`.
* `peer_reviewed` is always true for PubMed, and true for ArXiv only when the
  paper has a `journal_ref` (it was published in a journal).

Nothing here touches the network, a database or an embedding model.
"""

import re
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from orchestrator.contracts import RetrievedChunk

PaperSource = Literal["arxiv", "pubmed"]

# ArXiv versions start at v1, so v0 (and v01-style leading zeros) are rejected.
_ARXIV_VERSION = r"(?:v(?P<version>[1-9]\d*))?"
# New-style ArXiv ids (2007 onward): YYMM.NNNN or YYMM.NNNNN, optional vN.
_ARXIV_NEW_ID = re.compile(r"^(?P<base>\d{4}\.\d{4,5})" + _ARXIV_VERSION + "$")
# Old-style ArXiv ids (before 2007): archive[.SUBJ]/YYMMNNN, optional vN.
_ARXIV_OLD_ID = re.compile(r"^(?P<base>[a-z][a-z-]*(?:\.[A-Z]{2})?/\d{7})" + _ARXIV_VERSION + "$")
_ARXIV_PREFIX = re.compile(r"^(?:https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/|arxiv:)", re.I)
_PUBMED_ID = re.compile(r"^[1-9]\d{0,8}$")
_PUBMED_PREFIX = re.compile(r"^(?:pubmed:|pmid:?)\s*", re.I)
_PARTIAL_DATE = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?$")


def parse_arxiv_id(raw_id: str) -> tuple[str, int | None]:
    """Split an ArXiv id into (base id, version or None).

    Accepts a bare id (`2610.01234v2`, `hep-th/9901001`), an `arXiv:` prefix,
    an abs/pdf URL (`https://arxiv.org/abs/2610.01234v2`) and a trailing `.pdf`.
    Raises ValueError for anything that is not an ArXiv id.
    """
    text = _ARXIV_PREFIX.sub("", str(raw_id).strip())
    if text.lower().endswith(".pdf"):
        text = text[:-4]
    for pattern in (_ARXIV_NEW_ID, _ARXIV_OLD_ID):
        match = pattern.match(text)
        if match:
            version = match.group("version")
            return match.group("base"), int(version) if version else None
    raise ValueError(f"Not a valid ArXiv id: {raw_id!r}")


def parse_pubmed_id(raw_id: str) -> str:
    """Return the PMID digits from `39120411`, `PMID: 39120411` or `pubmed:39120411`."""
    text = _PUBMED_PREFIX.sub("", str(raw_id).strip())
    if not _PUBMED_ID.match(text):
        raise ValueError(f"Not a valid PubMed id (PMID): {raw_id!r}")
    return text


def make_paper_id(source: str, external_id: str) -> str:
    """Build the shared `paper_id`: `arxiv:<id without version>` or `pubmed:<pmid>`."""
    if source == "arxiv":
        base, _ = parse_arxiv_id(external_id)
        return f"arxiv:{base}"
    if source == "pubmed":
        return f"pubmed:{parse_pubmed_id(external_id)}"
    raise ValueError(f"Unknown paper source: {source!r} (expected 'arxiv' or 'pubmed')")


def make_chunk_id(paper_id: str, index: int) -> str:
    """Build the shared `chunk_id`: `<paper_id>#c<index>`."""
    if index < 0:
        raise ValueError(f"Chunk index must be >= 0, got {index}")
    return f"{paper_id}#c{index}"


def is_peer_reviewed(source: str, journal_ref: str | None) -> bool:
    """Peer-review rule from docs/contracts.md (PubMed: always; ArXiv: only with journal_ref)."""
    if source == "pubmed":
        return True
    if source == "arxiv":
        return bool(journal_ref and journal_ref.strip())
    raise ValueError(f"Unknown paper source: {source!r} (expected 'arxiv' or 'pubmed')")


def default_paper_url(source: str, external_id: str) -> str:
    """Public landing page for a paper, used when the source gives no URL."""
    if source == "arxiv":
        base, _ = parse_arxiv_id(external_id)
        return f"https://arxiv.org/abs/{base}"
    return f"https://pubmed.ncbi.nlm.nih.gov/{parse_pubmed_id(external_id)}/"


def _as_int(value: object) -> int | None:
    """`value` as an int if it is one (or an int-like string), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces, tabs and line breaks into single spaces."""
    return " ".join(str(text).split())


def _normalize_date(value: object, field_name: str) -> str | None:
    """`YYYY`, `YYYY-MM` or `YYYY-MM-DD` (PubMed often has only a year or month)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not _PARTIAL_DATE.match(text):
        raise ValueError(f"{field_name} must be YYYY, YYYY-MM or YYYY-MM-DD, got {value!r}")
    parts = [int(p) for p in text.split("-")]
    try:
        date(parts[0], parts[1] if len(parts) > 1 else 1, parts[2] if len(parts) > 2 else 1)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a real date: {value!r}") from exc
    return text


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


class PaperRecord(BaseModel):
    """Metadata for one ArXiv or PubMed paper. Immutable once created.

    `paper_id`, `version`, `peer_reviewed` and `url` are derived from `source`,
    `external_id` and `journal_ref` when not given (`_derive_fields`). If they are
    given, they must agree with the rules (`_check_rules`), so the id and
    peer-review rules cannot be bypassed. The model is frozen and its lists are
    tuples, so a valid record cannot be changed into an invalid one later.

    To change a record, build a new one with `PaperRecord.model_validate(...)`.
    Pydantic's `model_copy(update=...)` skips validation and must not be used.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: PaperSource
    external_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    version: int | None = Field(default=None, ge=1)
    title: str = Field(..., min_length=1)
    authors: tuple[str, ...] = ()
    abstract: str = ""
    published: str = Field(..., min_length=4)
    updated: str | None = None
    url: str = Field(..., min_length=1)
    pdf_url: str | None = None
    doi: str | None = None
    journal_ref: str | None = None
    venue: str | None = None
    categories: tuple[str, ...] = ()
    peer_reviewed: bool
    fetched_at: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_fields(cls, data: Any) -> Any:
        """Normalise `external_id` and fill in derived fields that were not given.

        Runs before field validation. Input that is not a dict, or has an unknown
        source or a non-text id, is passed on unchanged so that Pydantic reports
        the real field error.
        """
        if not isinstance(data, dict):
            return data
        source, raw_id = data.get("source"), data.get("external_id")
        if source not in ("arxiv", "pubmed") or not isinstance(raw_id, str):
            return data

        data = dict(data)  # never modify the caller's dict
        if source == "arxiv":
            base, id_version = parse_arxiv_id(raw_id)
            given = data.get("version")
            if given is None:
                data["version"] = id_version
            elif id_version is not None and _as_int(given) not in (None, id_version):
                raise ValueError(f"version={given} conflicts with the id's version v{id_version}")
            data["external_id"] = base
        else:
            data["external_id"] = parse_pubmed_id(raw_id)

        data.setdefault("paper_id", None)
        if data["paper_id"] is None:
            data["paper_id"] = make_paper_id(source, data["external_id"])
        journal_ref = data.get("journal_ref")
        if data.get("peer_reviewed") is None and (
            journal_ref is None or isinstance(journal_ref, str)
        ):
            data["peer_reviewed"] = is_peer_reviewed(source, journal_ref)
        if _is_blank(data.get("url")):
            data["url"] = default_paper_url(source, data["external_id"])
        return data

    @field_validator("title", "abstract", mode="before")
    @classmethod
    def _clean_text(cls, value: object) -> object:
        return normalize_whitespace(value) if isinstance(value, str) else value

    @field_validator("authors", "categories", mode="before")
    @classmethod
    def _clean_list(cls, value: object) -> object:
        """Drop None and blank strings only; any other non-text item is left for
        Pydantic to reject, so bad input fails loudly instead of being lost."""
        if isinstance(value, list | tuple):
            return [
                normalize_whitespace(v) if isinstance(v, str) else v
                for v in value
                if not _is_blank(v)
            ]
        return value

    @field_validator("journal_ref", "doi", "venue", "pdf_url", "url", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            value = normalize_whitespace(value)
            return value or None
        return value

    @field_validator("published", mode="before")
    @classmethod
    def _check_published(cls, value: object) -> object:
        return _normalize_date(value, "published")

    @field_validator("updated", mode="before")
    @classmethod
    def _check_updated(cls, value: object) -> object:
        return _normalize_date(value, "updated")

    @model_validator(mode="after")
    def _check_rules(self) -> "PaperRecord":
        """Check the final, validated values against the rules (read-only)."""
        if self.source == "pubmed" and self.version is not None:
            raise ValueError("version applies to ArXiv papers only")
        expected_id = make_paper_id(self.source, self.external_id)
        if self.paper_id != expected_id:
            raise ValueError(f"paper_id {self.paper_id!r} does not match {expected_id!r}")
        expected_peer = is_peer_reviewed(self.source, self.journal_ref)
        if self.peer_reviewed != expected_peer:
            raise ValueError(
                f"peer_reviewed={self.peer_reviewed} breaks the rule for {self.source} "
                f"(journal_ref={self.journal_ref!r}); expected {expected_peer}"
            )
        return self


class ChunkRecord(BaseModel):
    """One retrievable piece of a paper's text. Immutable once created."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    section: str | None = None

    @model_validator(mode="after")
    def _check_chunk_id(self) -> "ChunkRecord":
        expected = make_chunk_id(self.paper_id, self.index)
        if self.chunk_id != expected:
            raise ValueError(f"chunk_id {self.chunk_id!r} does not match {expected!r}")
        if not self.text.strip():
            raise ValueError("chunk text must not be blank")
        return self

    def to_retrieved_chunk(self, paper: PaperRecord, score: float) -> RetrievedChunk:
        """Convert to the shared `RetrievedChunk` contract (validated by its own model).

        `score` must already be in [0, 1]; mapping a vector-store similarity into
        that range is the retriever's job, not this model's.
        """
        if paper.paper_id != self.paper_id:
            raise ValueError(
                f"Chunk {self.chunk_id!r} belongs to {self.paper_id!r}, not {paper.paper_id!r}"
            )
        return RetrievedChunk(
            chunk_id=self.chunk_id,
            paper_id=self.paper_id,
            title=paper.title,
            source=paper.source,
            peer_reviewed=paper.peer_reviewed,
            published=paper.published,
            text=self.text,
            score=score,
            url=paper.url,
        )
