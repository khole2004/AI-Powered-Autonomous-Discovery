"""Unit tests for Module 2 paper/chunk models, paper ids and the peer-review rule."""

from datetime import date

import pytest
from pydantic import ValidationError

from ingestion.models import (
    ChunkRecord,
    PaperRecord,
    is_peer_reviewed,
    make_chunk_id,
    make_paper_id,
    parse_arxiv_id,
    parse_pubmed_id,
)
from orchestrator.contracts import RetrievedChunk


def _arxiv(**overrides: object) -> PaperRecord:
    fields: dict[str, object] = {
        "source": "arxiv",
        "external_id": "2610.01234v2",
        "title": "Variance Analysis of Multi-Seed Validation Protocols",
        "authors": ["A. Author", "B. Author"],
        "abstract": "Single-seed evaluation inflates false positives.",
        "published": "2026-10-02",
    }
    fields.update(overrides)
    return PaperRecord(**fields)


def _pubmed(**overrides: object) -> PaperRecord:
    fields: dict[str, object] = {
        "source": "pubmed",
        "external_id": "39120411",
        "title": "Adaptive Regularization in Low-Resource Scientific Benchmarks",
        "abstract": "Label smoothing reduces overfitting.",
        "published": "2026-09",
        "journal_ref": "J Sci Bench. 2026;12(3):45-52",
    }
    fields.update(overrides)
    return PaperRecord(**fields)


# --- ArXiv / PubMed id parsing --------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2610.01234", ("2610.01234", None)),
        ("2610.01234v2", ("2610.01234", 2)),
        ("2501.12345v11", ("2501.12345", 11)),
        ("0704.0001", ("0704.0001", None)),
        ("hep-th/9901001", ("hep-th/9901001", None)),
        ("hep-th/9901001v1", ("hep-th/9901001", 1)),
        ("math.GT/0309136v2", ("math.GT/0309136", 2)),
        ("cond-mat/0207270", ("cond-mat/0207270", None)),
        ("arXiv:2610.01234v3", ("2610.01234", 3)),
        ("  2610.01234  ", ("2610.01234", None)),
        ("https://arxiv.org/abs/2610.01234v2", ("2610.01234", 2)),
        ("http://arxiv.org/abs/hep-th/9901001v1", ("hep-th/9901001", 1)),
        ("https://arxiv.org/pdf/2610.01234v2.pdf", ("2610.01234", 2)),
    ],
)
def test_parse_arxiv_id_valid(raw: str, expected: tuple[str, int | None]) -> None:
    assert parse_arxiv_id(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "abc",
        "2610.123",
        "2610.1234567",
        "26100.01234",
        "HEP-TH/9901001",
        "2610.01234v",
        # ArXiv versions start at v1 (regression: v0 used to be accepted)
        "2610.01234v0",
        "2610.01234v01",
        "hep-th/9901001v0",
        "math.GT/0309136v0",
        "arXiv:2610.01234v0",
        "https://arxiv.org/abs/hep-th/9901001v0",
    ],
)
def test_parse_arxiv_id_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_arxiv_id(raw)


@pytest.mark.parametrize("external_id", ["2610.01234v0", "hep-th/9901001v0"])
def test_paper_with_version_zero_is_rejected(external_id: str) -> None:
    """Both id styles reject v0, and so does an explicit version=0."""
    with pytest.raises(ValidationError, match="Not a valid ArXiv id"):
        _arxiv(external_id=external_id)
    with pytest.raises(ValidationError):
        _arxiv(external_id="2610.01234", version=0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("39120411", "39120411"),
        (" 39120411 ", "39120411"),
        ("PMID: 123", "123"),
        ("pubmed:987654", "987654"),
    ],
)
def test_parse_pubmed_id_valid(raw: str, expected: str) -> None:
    assert parse_pubmed_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "12a", "0123", "-5", "1234567890", "pubmed:"])
def test_parse_pubmed_id_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_pubmed_id(raw)


def test_make_paper_id_matches_contract_format() -> None:
    assert make_paper_id("arxiv", "2610.01234v2") == "arxiv:2610.01234"
    assert make_paper_id("arxiv", "hep-th/9901001v1") == "arxiv:hep-th/9901001"
    assert make_paper_id("pubmed", "39120411") == "pubmed:39120411"
    with pytest.raises(ValueError):
        make_paper_id("semantic_scholar", "123")


def test_make_chunk_id() -> None:
    assert make_chunk_id("arxiv:2610.01234", 7) == "arxiv:2610.01234#c7"
    with pytest.raises(ValueError):
        make_chunk_id("arxiv:2610.01234", -1)


# --- peer-review rule ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "journal_ref", "expected"),
    [
        ("pubmed", None, True),
        ("pubmed", "Nature 2026", True),
        ("arxiv", None, False),
        ("arxiv", "   ", False),
        ("arxiv", "Phys. Rev. D 110, 024001 (2026)", True),
    ],
)
def test_peer_review_rule(source: str, journal_ref: str | None, expected: bool) -> None:
    assert is_peer_reviewed(source, journal_ref) is expected


def test_peer_review_rule_unknown_source() -> None:
    with pytest.raises(ValueError):
        is_peer_reviewed("biorxiv", None)


# --- PaperRecord ------------------------------------------------------------------------------


def test_arxiv_paper_derives_id_version_url_and_peer_review() -> None:
    paper = _arxiv()
    assert paper.paper_id == "arxiv:2610.01234"
    assert paper.external_id == "2610.01234"
    assert paper.version == 2
    assert paper.peer_reviewed is False
    assert paper.url == "https://arxiv.org/abs/2610.01234"


def test_arxiv_paper_with_journal_ref_is_peer_reviewed() -> None:
    assert _arxiv(journal_ref="Phys. Rev. D 110, 024001 (2026)").peer_reviewed is True


def test_pubmed_paper_derives_id_and_url() -> None:
    paper = _pubmed()
    assert paper.paper_id == "pubmed:39120411"
    assert paper.peer_reviewed is True
    assert paper.url == "https://pubmed.ncbi.nlm.nih.gov/39120411/"
    assert paper.version is None


def test_given_values_must_agree_with_the_rules() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        _arxiv(paper_id="arxiv:9999.99999")
    with pytest.raises(ValidationError, match="breaks the rule"):
        _arxiv(peer_reviewed=True)
    with pytest.raises(ValidationError, match="breaks the rule"):
        _pubmed(peer_reviewed=False)
    with pytest.raises(ValidationError, match="conflicts"):
        _arxiv(version=3)
    with pytest.raises(ValidationError, match="ArXiv papers only"):
        _pubmed(version=1)
    assert _arxiv(paper_id="arxiv:2610.01234", peer_reviewed=False, version=2).version == 2


def test_invalid_ids_and_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _arxiv(external_id="not-an-id")
    with pytest.raises(ValidationError):
        _pubmed(external_id="12a")
    with pytest.raises(ValidationError):
        _arxiv(source="biorxiv")
    with pytest.raises(ValidationError):
        _arxiv(unexpected_field="x")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-10-02", "2026-10-02"),
        ("2026-10", "2026-10"),
        ("2026", "2026"),
        (date(2026, 10, 2), "2026-10-02"),
    ],
)
def test_published_dates_accepted(value: object, expected: str) -> None:
    assert _arxiv(published=value).published == expected


@pytest.mark.parametrize("value", ["2026-13-01", "2026-02-30", "02/10/2026", "26", "", None])
def test_published_dates_rejected(value: object) -> None:
    with pytest.raises(ValidationError):
        _arxiv(published=value)


def test_text_fields_are_cleaned() -> None:
    paper = _arxiv(
        title="  Variance  Analysis\n of  Seeds ",
        abstract="Line one.\n\n  Line   two.",
        authors=["  A. Author ", "", "B.\nAuthor"],
        journal_ref="   ",
        doi="",
    )
    assert paper.title == "Variance Analysis of Seeds"
    assert paper.abstract == "Line one. Line two."
    assert paper.authors == ("A. Author", "B. Author")
    assert (paper.journal_ref, paper.doi, paper.peer_reviewed) == (None, None, False)
    with pytest.raises(ValidationError):
        _arxiv(title="   ")


def test_list_fields_drop_only_none_and_blank_strings() -> None:
    paper = _arxiv(authors=[None, "  ", "A. Author", ""], categories=("cs.LG", None, " stat.ML "))
    assert paper.authors == ("A. Author",)
    assert paper.categories == ("cs.LG", "stat.ML")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("authors", [None, 5, "A. Author"]),  # regression: 5 used to be dropped silently
        ("authors", ["A. Author", 3.5]),
        ("authors", [{"name": "A. Author"}]),
        ("categories", ["cs.LG", 7]),
        ("authors", "A. Author, B. Author"),  # a plain string is not a list of names
    ],
)
def test_list_fields_reject_non_text_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        _arxiv(**{field: value})


# --- derived fields (worked out before validation) ------------------------------------


def test_derived_fields_round_trip_through_dump_and_json() -> None:
    for paper in (_arxiv(), _arxiv(journal_ref="Phys. Rev. D 1 (2026)"), _pubmed()):
        assert PaperRecord.model_validate(paper.model_dump()) == paper
        assert PaperRecord.model_validate_json(paper.model_dump_json()) == paper


def test_derivation_does_not_modify_the_callers_input() -> None:
    raw = {
        "source": "arxiv",
        "external_id": "2610.01234v2",
        "title": "T",
        "published": "2026",
    }
    before = dict(raw)
    PaperRecord.model_validate(raw)
    assert raw == before


def test_explicit_and_blank_urls() -> None:
    assert _arxiv(url="https://example.org/paper").url == "https://example.org/paper"
    assert _arxiv(url="   ").url == "https://arxiv.org/abs/2610.01234"
    assert _arxiv(url=None).url == "https://arxiv.org/abs/2610.01234"


def test_version_given_alongside_id() -> None:
    assert _arxiv(external_id="2610.01234", version=4).version == 4
    assert _arxiv(external_id="2610.01234v2", version="2").version == 2
    with pytest.raises(ValidationError, match="conflicts"):
        _arxiv(external_id="2610.01234v2", version="3")
    with pytest.raises(ValidationError):
        _arxiv(external_id="2610.01234", version="two")


def test_non_text_journal_ref_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _arxiv(journal_ref=123)


# --- immutability (regression: rules could be broken after creation) ------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("peer_reviewed", True),
        ("journal_ref", "Phys. Rev. D 110, 024001 (2026)"),
        ("paper_id", "arxiv:9999.99999"),
        ("source", "pubmed"),
        ("external_id", "2501.00001"),
        ("url", "https://example.org"),
        ("title", "Changed"),
    ],
)
def test_paper_record_is_frozen(field: str, value: object) -> None:
    paper = _arxiv()
    with pytest.raises(ValidationError, match="frozen"):
        setattr(paper, field, value)
    assert paper.peer_reviewed is False
    assert paper.paper_id == "arxiv:2610.01234"


def test_paper_record_lists_cannot_be_changed_in_place() -> None:
    paper = _arxiv()
    assert isinstance(paper.authors, tuple) and isinstance(paper.categories, tuple)
    with pytest.raises(AttributeError):
        paper.authors.append("Intruder")  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="frozen"):
        del paper.title


def test_chunk_record_is_frozen() -> None:
    chunk = ChunkRecord(
        chunk_id="arxiv:2610.01234#c0", paper_id="arxiv:2610.01234", index=0, text="Text."
    )
    for field, value in [("text", "x"), ("chunk_id", "arxiv:2610.01234#c9"), ("index", 9)]:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(chunk, field, value)
    assert chunk.chunk_id == "arxiv:2610.01234#c0"


def test_frozen_models_are_hashable() -> None:
    """A side benefit of frozen=True: records can be used in sets and as dict keys."""
    chunk = ChunkRecord(
        chunk_id="arxiv:2610.01234#c0", paper_id="arxiv:2610.01234", index=0, text="Text."
    )
    assert len({chunk, chunk.model_copy()}) == 1
    assert len({_arxiv(), _arxiv()}) == 1


# --- ChunkRecord and the RetrievedChunk contract ------------------------------------------


def test_chunk_id_must_match_paper_and_index() -> None:
    chunk = ChunkRecord(
        chunk_id="arxiv:2610.01234#c0", paper_id="arxiv:2610.01234", index=0, text="Some text."
    )
    assert chunk.section is None
    with pytest.raises(ValidationError, match="does not match"):
        ChunkRecord(chunk_id="arxiv:2610.01234#c1", paper_id="arxiv:2610.01234", index=0, text="x")
    with pytest.raises(ValidationError):
        ChunkRecord(
            chunk_id="arxiv:2610.01234#c0", paper_id="arxiv:2610.01234", index=0, text="   "
        )


def test_to_retrieved_chunk_produces_valid_contract() -> None:
    paper = _pubmed()
    chunk = ChunkRecord(
        chunk_id="pubmed:39120411#c2",
        paper_id="pubmed:39120411",
        index=2,
        text="Label smoothing reduces overfitting.",
    )
    retrieved = chunk.to_retrieved_chunk(paper, score=0.91)

    assert isinstance(retrieved, RetrievedChunk)
    assert retrieved.model_dump() == {
        "chunk_id": "pubmed:39120411#c2",
        "paper_id": "pubmed:39120411",
        "title": "Adaptive Regularization in Low-Resource Scientific Benchmarks",
        "source": "pubmed",
        "peer_reviewed": True,
        "published": "2026-09",
        "text": "Label smoothing reduces overfitting.",
        "score": 0.91,
        "url": "https://pubmed.ncbi.nlm.nih.gov/39120411/",
    }


def test_to_retrieved_chunk_rejects_wrong_paper_and_bad_score() -> None:
    chunk = ChunkRecord(
        chunk_id="arxiv:2610.01234#c0", paper_id="arxiv:2610.01234", index=0, text="Text."
    )
    with pytest.raises(ValueError, match="belongs to"):
        chunk.to_retrieved_chunk(_pubmed(), score=0.5)
    with pytest.raises(ValidationError):
        chunk.to_retrieved_chunk(_arxiv(), score=1.5)
