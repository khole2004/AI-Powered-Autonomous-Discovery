"""Tests for the context builder (Module 2, Task 9). Synthetic chunks; no network."""

import itertools

import pytest
from pydantic import ValidationError

from orchestrator.adapters import default_mock_retrieve
from orchestrator.contracts import RetrievedChunk
from rag.context import (
    CITATION_INSTRUCTIONS,
    BuiltContext,
    ContextBudget,
    DroppedChunk,
    build_context,
    chunk_index,
    format_chunk,
    normalize_text,
    sort_key,
)


def chunk(
    chunk_id: str = "pubmed:1#c0",
    score: float = 0.5,
    text: str | None = None,
    *,
    peer_reviewed: bool | None = None,
    source: str | None = None,
    paper_id: str | None = None,
    title: str = "A title",
) -> RetrievedChunk:
    paper_id = paper_id or chunk_id.rsplit("#", 1)[0]
    source = source or paper_id.split(":", 1)[0]
    if peer_reviewed is None:
        peer_reviewed = source == "pubmed"
    return RetrievedChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        title=title,
        source=source,
        peer_reviewed=peer_reviewed,
        published="2024-03",
        text=text or f"Distinct text for {chunk_id} about topic {chunk_id[-3:]}.",
        score=score,
        url=f"https://example.org/{paper_id}",
    )


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def ids(context: BuiltContext) -> list[str]:
    return list(context.citation_ids)


def reasons(context: BuiltContext) -> dict[str, tuple[str, str | None]]:
    return {d.chunk_id: (d.reason, d.duplicate_of) for d in context.dropped}


# ---- budget model ------------------------------------------------------------------------------


def test_default_budget_matches_the_approved_values():
    budget = ContextBudget()
    assert budget.max_words == 1500
    assert budget.max_chunks == 8
    assert budget.max_chunks_per_paper == 3
    assert budget.near_duplicate_threshold == 0.8


@pytest.mark.parametrize(
    "bad",
    [
        {"max_words": 0},
        {"max_words": True},
        {"max_words": "100"},
        {"max_words": 10.0},
        {"max_chunks": 0},
        {"max_chunks_per_paper": 0},
        {"max_chunks_per_paper": False},
        {"near_duplicate_threshold": 0},
        {"near_duplicate_threshold": 1.5},
        {"near_duplicate_threshold": True},
        {"near_duplicate_threshold": "0.5"},
        {"surprise": 1},
    ],
)
def test_invalid_budgets_are_refused(bad):
    with pytest.raises(ValidationError):
        ContextBudget(**bad)


def test_budget_and_context_are_frozen():
    budget = ContextBudget()
    with pytest.raises(ValidationError):
        budget.max_words = 10
    context = build_context([chunk()])
    with pytest.raises(ValidationError):
        context.text = "changed"


def test_no_per_paper_limit_and_integer_threshold_are_allowed():
    budget = ContextBudget(max_chunks_per_paper=None, near_duplicate_threshold=1)
    assert budget.max_chunks_per_paper is None and budget.near_duplicate_threshold == 1.0


# ---- input -------------------------------------------------------------------------------------


def test_empty_input_gives_empty_context():
    context = build_context([])
    assert context.text == "" and context.chunks == () and context.dropped == ()
    assert context.words_used == 0 and context.citation_ids == ()


def test_dicts_are_validated_as_retrieved_chunks():
    as_dict = chunk("pubmed:7#c1").model_dump()
    assert build_context([as_dict]).chunks == (chunk("pubmed:7#c1"),)
    with pytest.raises(ValidationError):
        build_context([{**as_dict, "score": 1.5}])


@pytest.mark.parametrize("bad", [chunk(), "pubmed:1#c0", None, 5, {"chunk_id": "x"}.items()])
def test_chunks_must_be_an_iterable_of_chunks(bad):
    with pytest.raises((TypeError, ValidationError)):
        build_context(bad)


def test_items_must_be_chunks_or_dicts():
    with pytest.raises(TypeError, match=r"chunks\[1\]"):
        build_context([chunk(), "pubmed:2#c0"])


def test_budget_must_be_a_context_budget():
    with pytest.raises(TypeError, match="ContextBudget"):
        build_context([chunk()], {"max_words": 10})


def test_input_is_not_modified():
    chunks = [chunk("pubmed:2#c0", 0.2), chunk("pubmed:1#c0", 0.9)]
    copy = list(chunks)
    build_context(chunks)
    assert chunks == copy


def test_generators_are_accepted():
    context = build_context(chunk(f"pubmed:{n}#c0", 0.5) for n in range(3))
    assert len(context.chunks) == 3


# ---- ordering ----------------------------------------------------------------------------------


def test_chunks_are_ordered_by_score():
    context = build_context([chunk("pubmed:1#c0", 0.2), chunk("pubmed:2#c0", 0.9)])
    assert ids(context) == ["pubmed:2#c0", "pubmed:1#c0"]


def test_ties_prefer_peer_reviewed_then_paper_then_numeric_index():
    tied = [
        chunk("arxiv:2601.00001#c0", 0.5),
        chunk("pubmed:9#c10", 0.5),
        chunk("pubmed:9#c2", 0.5),
        chunk("pubmed:1#c0", 0.5),
        chunk("arxiv:2601.00002#c0", 0.5, peer_reviewed=True),
    ]
    budget = ContextBudget(max_chunks=10)
    assert ids(build_context(tied, budget)) == [
        "arxiv:2601.00002#c0",
        "pubmed:1#c0",
        "pubmed:9#c2",
        "pubmed:9#c10",
        "arxiv:2601.00001#c0",
    ]


def test_order_does_not_depend_on_input_order():
    chunks = [
        chunk("pubmed:1#c0", 0.7),
        chunk("pubmed:1#c1", 0.7),
        chunk("arxiv:2601.00001#c0", 0.7),
        chunk("pubmed:2#c0", 0.9),
        chunk("module4:run-7#fig2", 0.7, source="chart_summary", paper_id="module4:run-7"),
    ]
    budget = ContextBudget(max_chunks=10)
    results = {
        build_context(p, budget).model_dump_json()
        for p in map(list, itertools.permutations(chunks))
    }
    assert len(results) == 1  # all 120 input orders give the identical context


def test_chart_summary_ids_sort_after_numbered_chunks_of_the_same_paper():
    figure = chunk("pubmed:1#fig", 0.5, paper_id="pubmed:1", source="chart_summary")
    numbered = chunk("pubmed:1#c3", 0.5)
    assert sorted([figure, numbered], key=sort_key) == [numbered, figure]


@pytest.mark.parametrize(
    ("chunk_id", "index"),
    [("pubmed:1#c0", 0), ("arxiv:2610.01234#c17", 17), ("module4:run-7#fig2", None), ("x", None)],
)
def test_chunk_index(chunk_id, index):
    assert chunk_index(chunk_id) == index


# ---- rendering ---------------------------------------------------------------------------------


def test_each_block_keeps_the_exact_id_and_metadata():
    c = chunk("arxiv:2610.01234#c7", 0.8366, "Full text, kept exactly.  Two  spaces.")
    block = format_chunk(c)
    assert block.splitlines() == [
        "[arxiv:2610.01234#c7]",
        "source: arxiv | peer_reviewed: false | published: 2024-03 | score: 0.84",
        "title: A title",
        "url: https://example.org/arxiv:2610.01234",
        "text: Full text, kept exactly.  Two  spaces.",
    ]


def test_context_text_is_the_blocks_joined_by_blank_lines():
    chunks = [chunk("pubmed:2#c0", 0.9), chunk("pubmed:1#c0", 0.5)]
    context = build_context(chunks)
    assert context.text == format_chunk(chunks[0]) + "\n\n" + format_chunk(chunks[1])
    assert context.words_used == len(context.text.split())


def test_selected_chunks_are_the_original_objects():
    original = chunk("pubmed:1#c0", 0.123456, "Exact text.")
    (selected,) = build_context([original]).chunks
    assert selected == original and selected.score == 0.123456


def test_chart_summary_chunks_are_supported():
    figure = chunk(
        "module4:run-7#fig2",
        0.6,
        "Bar chart: accuracy by model.",
        source="chart_summary",
        paper_id="module4:run-7",
        title="Figure 2",
    )
    context = build_context([figure])
    assert ids(context) == ["module4:run-7#fig2"]
    assert context.text.startswith("[module4:run-7#fig2]\nsource: chart_summary")


def test_citation_instructions_describe_the_format():
    assert "[arxiv:2610.01234#c7]" in CITATION_INSTRUCTIONS
    assert "[id1; id2]" in CITATION_INSTRUCTIONS


# ---- duplicates --------------------------------------------------------------------------------


def test_repeated_id_keeps_the_best_copy():
    low = chunk("pubmed:1#c0", 0.3, "Same text.")
    high = chunk("pubmed:1#c0", 0.8, "Same text.")
    context = build_context([low, high])
    assert context.chunks == (high,)
    assert context.dropped == (
        DroppedChunk(chunk_id="pubmed:1#c0", reason="duplicate_id", duplicate_of="pubmed:1#c0"),
    )


def test_repeated_id_with_different_text_is_refused():
    with pytest.raises(ValueError, match="two different texts"):
        build_context([chunk("pubmed:1#c0", 0.3, "One."), chunk("pubmed:1#c0", 0.3, "Two.")])


def test_same_text_under_another_id_is_dropped_peer_reviewed_wins_tie():
    text = "Slow wave sleep strengthens memory consolidation in adults."
    preprint = chunk("arxiv:2601.00001#c0", 0.7, text)
    published = chunk(
        "pubmed:5#c0", 0.7, "  slow WAVE sleep strengthens memory consolidation in adults. "
    )
    context = build_context([preprint, published])
    assert ids(context) == ["pubmed:5#c0"]
    assert reasons(context) == {"arxiv:2601.00001#c0": ("duplicate_text", "pubmed:5#c0")}


def test_near_duplicates_are_dropped():
    base = words(100)
    near = words(95) + " changed ending words here now"
    context = build_context([chunk("pubmed:1#c0", 0.9, base), chunk("pubmed:2#c0", 0.8, near)])
    assert ids(context) == ["pubmed:1#c0"]
    assert reasons(context) == {"pubmed:2#c0": ("near_duplicate", "pubmed:1#c0")}


def test_neighbouring_chunks_with_chunker_overlap_are_kept():
    """The chunker's windows share 40 of 200 words; both chunks add information."""
    first = words(200)
    second = " ".join(first.split()[160:]) + " " + words(160, prefix="n")
    context = build_context([chunk("pubmed:1#c0", 0.9, first), chunk("pubmed:1#c1", 0.8, second)])
    assert ids(context) == ["pubmed:1#c0", "pubmed:1#c1"]


def test_near_duplicate_threshold_is_configurable():
    base = words(100)
    half = words(50) + " " + words(50, prefix="x")
    pair = [chunk("pubmed:1#c0", 0.9, base), chunk("pubmed:2#c0", 0.8, half)]
    assert len(build_context(pair).chunks) == 2
    strict = build_context(pair, ContextBudget(near_duplicate_threshold=0.4))
    assert reasons(strict) == {"pubmed:2#c0": ("near_duplicate", "pubmed:1#c0")}


def test_short_texts_are_compared_whole():
    pair = [
        chunk("pubmed:1#c0", 0.9, "Sleep helps memory."),
        chunk("pubmed:2#c0", 0.8, "Sleep helps."),
    ]
    assert len(build_context(pair).chunks) == 2


def test_normalize_text():
    assert normalize_text("  Ｓleep\tAND\nMemory ") == "sleep and memory"


# ---- limits ------------------------------------------------------------------------------------


def test_per_paper_limit_keeps_the_best_chunks_of_each_paper():
    chunks = [chunk(f"pubmed:1#c{i}", 0.9 - i / 100) for i in range(5)] + [
        chunk("pubmed:2#c0", 0.1)
    ]
    context = build_context(chunks)
    assert ids(context) == ["pubmed:1#c0", "pubmed:1#c1", "pubmed:1#c2", "pubmed:2#c0"]
    assert reasons(context) == {
        "pubmed:1#c3": ("paper_limit", None),
        "pubmed:1#c4": ("paper_limit", None),
    }


def test_per_paper_limit_can_be_switched_off():
    chunks = [chunk(f"pubmed:1#c{i}", 0.5) for i in range(5)]
    context = build_context(chunks, ContextBudget(max_chunks_per_paper=None))
    assert len(context.chunks) == 5


def test_chunk_limit():
    chunks = [chunk(f"pubmed:{i}#c0", 0.9 - i / 100) for i in range(10)]
    context = build_context(chunks)
    assert len(context.chunks) == 8
    assert reasons(context) == {
        "pubmed:8#c0": ("chunk_limit", None),
        "pubmed:9#c0": ("chunk_limit", None),
    }


def test_word_budget_skips_a_large_chunk_but_fits_a_later_small_one():
    big = chunk("pubmed:1#c0", 0.9, words(300))
    small = chunk("pubmed:2#c0", 0.5, "Short text.")
    budget = ContextBudget(max_words=100)
    context = build_context([big, small], budget)
    assert ids(context) == ["pubmed:2#c0"]
    assert reasons(context) == {"pubmed:1#c0": ("over_budget", None)}
    assert context.words_used <= 100


def test_budget_counts_the_rendered_words_exactly():
    c = chunk("pubmed:1#c0", 0.5, "One two three.")
    needed = len(format_chunk(c).split())
    assert ids(build_context([c], ContextBudget(max_words=needed))) == ["pubmed:1#c0"]
    assert build_context([c], ContextBudget(max_words=needed - 1)).chunks == ()


def test_text_is_never_truncated_even_if_nothing_fits():
    huge = [chunk(f"pubmed:{i}#c0", 0.5, words(500)) for i in range(3)]
    context = build_context(huge, ContextBudget(max_words=50))
    assert context.text == "" and context.chunks == ()
    assert [d.reason for d in context.dropped] == ["over_budget"] * 3


def test_selected_text_is_always_complete():
    chunks = [chunk(f"pubmed:{i}#c0", 0.9 - i / 10, words(40 + i * 10)) for i in range(6)]
    context = build_context(chunks, ContextBudget(max_words=200))
    for c in context.chunks:
        assert f"text: {c.text}" in context.text
    assert context.words_used <= 200


def test_every_input_is_either_selected_or_dropped_once():
    chunks = [chunk(f"pubmed:{i % 4}#c{i}", (i % 7) / 10) for i in range(20)]
    context = build_context(chunks, ContextBudget(max_words=300, max_chunks=5))
    seen = [c.chunk_id for c in context.chunks] + [d.chunk_id for d in context.dropped]
    assert sorted(seen) == sorted(c.chunk_id for c in chunks)


# ---- with the orchestrator's mock retriever ----------------------------------------------------


def test_mock_retriever_output_builds_a_context():
    chunks = default_mock_retrieve("regularization", 5)
    context = build_context([c.model_dump() for c in chunks])
    assert ids(context) == ["pubmed:39120411#c2", "arxiv:2610.01234#c7"]
    assert "peer_reviewed: true" in context.text and "peer_reviewed: false" in context.text
