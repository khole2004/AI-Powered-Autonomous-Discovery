"""Split a paper's text into overlapping, stable chunks for retrieval.

Sizes are counted in words, not model tokens, so no tokenizer package is
needed. As a rough guide, 200 English words are about 260 tokens.

Chunk order (indices continue across sections, so ids never collide):

1. "abstract" section: the title followed by the abstract. Every paper has a
   title, so every paper gets at least chunk `#c0`.
2. "body" section (optional): full text supplied by the caller, for example
   text extracted from a PDF in a later step. This module does not read PDFs.

The same paper and settings always give the same chunks and ids, so
re-ingesting a paper never creates duplicates.
"""

from ingestion.models import ChunkRecord, PaperRecord, make_chunk_id, normalize_whitespace

DEFAULT_MAX_WORDS = 200
DEFAULT_OVERLAP_WORDS = 40


def split_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split text into windows of at most `max_words` words.

    Consecutive windows share `overlap_words` words, so a sentence cut at a
    boundary still appears whole in one of them. Whitespace is normalised.
    Empty or blank text gives an empty list.
    """
    if max_words < 1:
        raise ValueError(f"max_words must be >= 1, got {max_words}")
    if not 0 <= overlap_words < max_words:
        raise ValueError(
            f"overlap_words must be >= 0 and < max_words ({max_words}), got {overlap_words}"
        )
    words = normalize_whitespace(text).split()
    if not words:
        return []

    step = max_words - overlap_words
    windows: list[str] = []
    start = 0
    while True:
        windows.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            return windows
        start += step


def _title_and_abstract(paper: PaperRecord) -> str:
    title = paper.title
    if not paper.abstract:
        return title
    separator = " " if title[-1] in ".?!:;" else ". "
    return f"{title}{separator}{paper.abstract}"


def chunk_paper(
    paper: PaperRecord,
    *,
    body: str | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[ChunkRecord]:
    """Chunk one paper: title + abstract first, then the optional body text."""
    sections = [("abstract", _title_and_abstract(paper))]
    if body is not None and body.strip():
        sections.append(("body", body))

    chunks: list[ChunkRecord] = []
    for section, text in sections:
        for window in split_words(text, max_words, overlap_words):
            index = len(chunks)
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(paper.paper_id, index),
                    paper_id=paper.paper_id,
                    index=index,
                    text=window,
                    section=section,
                )
            )
    return chunks
