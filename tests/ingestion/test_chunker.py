"""Unit tests for the Module 2 chunker: window sizes, overlap, sections and stable ids."""

import pytest

from ingestion.chunker import (
    DEFAULT_MAX_WORDS,
    DEFAULT_OVERLAP_WORDS,
    chunk_paper,
    split_words,
)
from ingestion.models import PaperRecord
from orchestrator.contracts import RetrievedChunk


def _words(count: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


def _paper(abstract: str = "Short abstract.", title: str = "A Title") -> PaperRecord:
    return PaperRecord(
        source="arxiv",
        external_id="2610.01234v1",
        title=title,
        abstract=abstract,
        published="2026-10-02",
    )


# --- split_words --------------------------------------------------------------------------


def test_split_words_windows_and_overlap_exact() -> None:
    windows = split_words(_words(10), max_words=4, overlap_words=1)
    assert windows == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_split_words_exact_fit_and_short_text() -> None:
    assert split_words(_words(4), max_words=4, overlap_words=1) == ["w0 w1 w2 w3"]
    assert split_words("one two", max_words=4, overlap_words=1) == ["one two"]


def test_split_words_no_tiny_trailing_window() -> None:
    """The last window always adds new words; it is never only the overlap."""
    windows = split_words(_words(7), max_words=4, overlap_words=1)
    assert windows == ["w0 w1 w2 w3", "w3 w4 w5 w6"]


def test_split_words_normalises_whitespace_and_handles_empty() -> None:
    assert split_words("  a \n\n b\tc  ", max_words=10, overlap_words=0) == ["a b c"]
    assert split_words("", max_words=10, overlap_words=0) == []
    assert split_words(" \n\t ", max_words=10, overlap_words=0) == []


@pytest.mark.parametrize(("max_words", "overlap"), [(0, 0), (-1, 0), (5, 5), (5, 6), (5, -1)])
def test_split_words_rejects_bad_settings(max_words: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_words("some text", max_words=max_words, overlap_words=overlap)


def test_split_words_covers_every_word_in_order() -> None:
    text = _words(1000)
    windows = split_words(text, max_words=DEFAULT_MAX_WORDS, overlap_words=DEFAULT_OVERLAP_WORDS)
    step = DEFAULT_MAX_WORDS - DEFAULT_OVERLAP_WORDS
    rebuilt = windows[0].split()
    for window in windows[1:]:
        words = window.split()
        assert rebuilt[-DEFAULT_OVERLAP_WORDS:] == words[:DEFAULT_OVERLAP_WORDS]
        rebuilt.extend(words[DEFAULT_OVERLAP_WORDS:])
    assert rebuilt == text.split()
    assert all(len(w.split()) <= DEFAULT_MAX_WORDS for w in windows)
    assert len(windows) == 1 + -(-(1000 - DEFAULT_MAX_WORDS) // step)


# --- chunk_paper --------------------------------------------------------------------------


def test_short_paper_gives_one_abstract_chunk_with_title() -> None:
    chunks = chunk_paper(_paper())
    assert len(chunks) == 1
    chunk = chunks[0]
    assert (chunk.chunk_id, chunk.index, chunk.section) == ("arxiv:2610.01234#c0", 0, "abstract")
    assert chunk.paper_id == "arxiv:2610.01234"
    assert chunk.text == "A Title. Short abstract."


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Does Label Smoothing Help?", "Does Label Smoothing Help? Short abstract."),
        ("Seeds Matter!", "Seeds Matter! Short abstract."),
        ("Wait...", "Wait... Short abstract."),
        # regression: ':' and ';' used to get an extra period ("Results:. Short abstract.")
        ("Results:", "Results: Short abstract."),
        ("Part One;", "Part One; Short abstract."),
        ("Robust Training (2026)", "Robust Training (2026). Short abstract."),
    ],
)
def test_title_punctuation_before_abstract(title: str, expected: str) -> None:
    assert chunk_paper(_paper(title=title))[0].text == expected


def test_paper_with_title_only_still_gets_one_chunk() -> None:
    chunks = chunk_paper(_paper(abstract=""))
    assert [c.text for c in chunks] == ["A Title"]


def test_long_abstract_is_split_with_defaults() -> None:
    chunks = chunk_paper(_paper(abstract=_words(448)))  # 2 title words + 448 = 450 words
    assert [c.chunk_id for c in chunks] == [f"arxiv:2610.01234#c{i}" for i in range(3)]
    assert all(c.section == "abstract" for c in chunks)
    assert all(len(c.text.split()) <= DEFAULT_MAX_WORDS for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-DEFAULT_OVERLAP_WORDS:] == second[:DEFAULT_OVERLAP_WORDS]


def test_body_chunks_follow_abstract_with_continuing_indices() -> None:
    chunks = chunk_paper(_paper(), body=_words(25, "b"), max_words=10, overlap_words=2)
    assert [(c.index, c.section) for c in chunks] == [
        (0, "abstract"),
        (1, "body"),
        (2, "body"),
        (3, "body"),
    ]
    assert chunks[1].text.startswith("b0 ")
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_blank_body_is_ignored() -> None:
    assert len(chunk_paper(_paper(), body="  \n ")) == 1
    assert len(chunk_paper(_paper(), body=None)) == 1


def test_chunking_is_deterministic() -> None:
    paper = _paper(abstract=_words(500))
    assert chunk_paper(paper, body=_words(300)) == chunk_paper(paper, body=_words(300))


def test_chunks_convert_to_the_retrieved_chunk_contract() -> None:
    paper = _paper(abstract=_words(300))
    retrieved = [c.to_retrieved_chunk(paper, score=0.5) for c in chunk_paper(paper)]
    assert all(isinstance(r, RetrievedChunk) for r in retrieved)
    assert [r.chunk_id for r in retrieved] == ["arxiv:2610.01234#c0", "arxiv:2610.01234#c1"]
    assert all(r.peer_reviewed is False and r.source == "arxiv" for r in retrieved)
