"""Tests for citation and grounding checks (Module 2, Task 9). Synthetic text; no network."""

import json

import pytest
from pydantic import ValidationError

from orchestrator.adapters import default_mock_retrieve
from orchestrator.contracts import Hypothesis, RetrievedChunk
from rag.context import ContextBudget, build_context
from rag.grounding import (
    DEFAULT_MIN_CLAIM_WORDS,
    DEFAULT_MIN_SUPPORT,
    GROUNDING_NOTE,
    Citation,
    CitationCheck,
    GroundingReport,
    check_citation_ids,
    check_grounding,
    check_hypothesis,
    extract_citations,
)

SLEEP = "pubmed:111#c0"
GRAPH = "arxiv:2610.01234#c7"
FIGURE = "module4:run-7#fig2"


def chunk(chunk_id: str, text: str, *, source: str | None = None, paper_id: str | None = None):
    paper_id = paper_id or chunk_id.rsplit("#", 1)[0]
    source = source or paper_id.split(":", 1)[0]
    return RetrievedChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        title="Title",
        source=source,
        peer_reviewed=source == "pubmed",
        published="2024",
        text=text,
        score=0.5,
        url="https://example.org/x",
    )


CHUNKS = [
    chunk(SLEEP, "Slow wave sleep strengthens memory consolidation in 24 adults over 3 nights."),
    chunk(GRAPH, "Message passing graph networks predict molecular properties accurately."),
    chunk(
        FIGURE,
        "Bar chart: recall accuracy 0.82 after sleep versus 0.61 after wakefulness.",
        source="chart_summary",
        paper_id="module4:run-7",
    ),
]


@pytest.fixture
def context():
    return build_context(CHUNKS, ContextBudget(max_chunks=10))


def statuses(report: GroundingReport) -> list[str]:
    return [c.status for c in report.claims]


def codes(report: GroundingReport, severity: str | None = None) -> list[str]:
    return [i.code for i in report.issues if severity is None or i.severity == severity]


# ---- defaults ----------------------------------------------------------------------------------


def test_defaults_match_the_approved_values():
    assert DEFAULT_MIN_SUPPORT == 0.3 and DEFAULT_MIN_CLAIM_WORDS == 4


# ---- extract_citations -------------------------------------------------------------------------


def test_canonical_citations_with_positions():
    text = f"Sleep helps [{SLEEP}]. Graphs work [{GRAPH}]."
    found = extract_citations(text)
    assert [c.chunk_id for c in found] == [SLEEP, GRAPH]
    assert text[found[0].start : found[0].end] == f"[{SLEEP}]"


@pytest.mark.parametrize("separator", ["; ", ", ", ";", ","])
def test_several_ids_in_one_bracket(separator):
    found = extract_citations(f"Claim [{SLEEP}{separator}{GRAPH}].")
    assert [c.chunk_id for c in found] == [SLEEP, GRAPH]
    assert found[0].start == found[1].start


def test_module4_and_other_prefix_ids_are_citations():
    found = extract_citations(f"See [{FIGURE}] and [team_x:item-9].")
    assert [c.chunk_id for c in found] == [FIGURE, "team_x:item-9"]


@pytest.mark.parametrize(
    "text",
    ["Ref [1].", "Range [0.81, 0.83].", "Interval [95% CI].", "Empty [].", "Link [see](x)."],
)
def test_brackets_without_ids_are_ignored(text):
    assert extract_citations(text) == []


def test_extract_refuses_non_text():
    with pytest.raises(TypeError):
        extract_citations(None)


# ---- check_citation_ids ------------------------------------------------------------------------


def test_check_citation_ids_counts_and_orders():
    result = check_citation_ids([GRAPH, SLEEP, GRAPH, "pubmed:999#c0"], [SLEEP, GRAPH])
    assert result == [
        CitationCheck(chunk_id=GRAPH, valid=True, count=2),
        CitationCheck(chunk_id=SLEEP, valid=True, count=1),
        CitationCheck(chunk_id="pubmed:999#c0", valid=False, count=1, suggestion=None),
    ]


@pytest.mark.parametrize(
    ("wrong", "suggestion"),
    [
        ("arxiv:2610.01234v2#c7", GRAPH),  # version added
        ("ARXIV:2610.01234#C7", GRAPH),  # case
        ("pubmed:111#c4", SLEEP),  # only chunk of that paper
        ("pubmed:222#c0", None),  # unknown paper
    ],
)
def test_unknown_ids_get_a_suggestion_only_when_obvious(wrong, suggestion):
    (result,) = check_citation_ids([wrong], [SLEEP, GRAPH])
    assert result.valid is False and result.suggestion == suggestion


def test_no_suggestion_when_a_paper_has_several_chunks():
    (result,) = check_citation_ids(["pubmed:111#c9"], ["pubmed:111#c0", "pubmed:111#c1"])
    assert result.suggestion is None


def test_ids_are_case_sensitive_and_exact():
    (result,) = check_citation_ids([SLEEP.upper()], [SLEEP])
    assert result.valid is False


@pytest.mark.parametrize("bad", [SLEEP, None, 5])
def test_check_citation_ids_refuses_non_lists(bad):
    with pytest.raises(TypeError):
        check_citation_ids(bad, [SLEEP])


def test_check_citation_ids_refuses_non_string_items():
    with pytest.raises(TypeError, match=r"ids\[1\]"):
        check_citation_ids([SLEEP, 5], [SLEEP])
    with pytest.raises(TypeError, match=r"allowed\[0\]"):
        check_citation_ids([SLEEP], [None])


# ---- citation validity -------------------------------------------------------------------------


def test_fully_grounded_text_has_no_errors_or_warnings(context):
    text = (
        f"Slow wave sleep strengthens memory consolidation in adults [{SLEEP}]. "
        f"Graph networks predict molecular properties [{GRAPH}]. "
        f"Recall accuracy was 0.82 after sleep [{FIGURE}]."
    )
    report = check_grounding(text, context)
    assert statuses(report) == ["cited", "cited", "cited"]
    assert report.issues == () and not report.has_errors
    assert report.unused_chunks == ()


def test_unknown_citation_is_an_error_with_suggestion(context):
    report = check_grounding("Graph networks predict properties [arxiv:2610.01234v1#c7].", context)
    assert report.has_errors
    (error,) = report.errors
    assert error.code == "unknown_citation"
    assert error.chunk_id == "arxiv:2610.01234v1#c7"
    assert f"did you mean [{GRAPH}]" in error.message
    assert statuses(report) == ["invalid_citation"]


def test_claim_with_valid_and_unknown_citations_is_cited(context):
    report = check_grounding(f"Sleep helps memory a lot [{SLEEP}; pubmed:999#c0].", context)
    (claim,) = report.claims
    assert claim.status == "cited"
    assert claim.citations == (SLEEP,) and claim.invalid_citations == ("pubmed:999#c0",)
    assert codes(report, "error") == ["unknown_citation"]


@pytest.mark.parametrize(
    "text",
    [
        f"Sleep helps memory [{SLEEP} and more].",
        "Sleep helps memory [pubmed: 111#c0].",
        f"Sleep helps memory, see {SLEEP} for details.",
    ],
)
def test_malformed_citations_are_errors(context, text):
    report = check_grounding(text, context)
    assert codes(report, "error") == ["malformed_citation"]
    assert len(report.malformed) == 1


def test_bare_id_inside_brackets_is_not_reported_twice(context):
    report = check_grounding(f"Sleep helps memory [{SLEEP}].", context)
    assert report.malformed == ()


def test_numeric_brackets_are_not_citations(context):
    report = check_grounding(f"Accuracy values [0.81, 0.83] were stable [{SLEEP}].", context)
    assert report.malformed == () and [c.chunk_id for c in report.citations] == [SLEEP]


def test_repeated_citations_are_counted_once_per_id(context):
    text = f"Sleep strengthens memory [{SLEEP}]. Sleep consolidates memory again [{SLEEP}]."
    report = check_grounding(text, context)
    assert report.citations == (CitationCheck(chunk_id=SLEEP, valid=True, count=2),)


# ---- coverage ----------------------------------------------------------------------------------


def test_uncited_claims_are_warnings_not_errors(context):
    report = check_grounding(
        f"Sleep strengthens memory consolidation [{SLEEP}]. Coffee improves exam grades too.",
        context,
    )
    assert statuses(report) == ["cited", "uncited"]
    assert not report.has_errors
    assert "uncited_claim" in codes(report, "warning")
    assert report.claims[1].text == "Coffee improves exam grades too."


@pytest.mark.parametrize(
    "text",
    ["# Findings", "Key findings:", "Does sleep help memory in adults?", "It works."],
)
def test_headings_labels_questions_and_short_lines_are_not_claims(context, text):
    report = check_grounding(text, context)
    assert statuses(report) == ["not_a_claim"]
    assert "uncited_claim" not in codes(report)


def test_min_claim_words_is_configurable(context):
    assert statuses(check_grounding("It works well.", context)) == ["not_a_claim"]
    assert statuses(check_grounding("It works well.", context, min_claim_words=2)) == ["uncited"]


def test_empty_text_reports_no_claims(context):
    report = check_grounding("", context, report_unused=False)
    assert report.claims == () and codes(report) == ["no_claims"]


def test_unused_chunks_are_reported_in_context_order(context):
    report = check_grounding(f"Graph networks predict molecular properties [{GRAPH}].", context)
    assert report.unused_chunks == (SLEEP, FIGURE)
    assert codes(report, "warning") == ["unused_chunk", "unused_chunk"]
    quiet = check_grounding("x", context, report_unused=False)
    assert quiet.unused_chunks == (SLEEP, GRAPH, FIGURE) and "unused_chunk" not in codes(quiet)


# ---- sentence splitting ------------------------------------------------------------------------


def test_sentence_splitting_keeps_decimals_abbreviations_and_initials(context):
    text = (
        f"Recall was 0.82 after sleep, e.g. in Fig. 2 of the study by J. Smith et al. 2024 "
        f"[{FIGURE}]. Graph networks predict molecular properties [{GRAPH}]."
    )
    report = check_grounding(text, context)
    assert len(report.claims) == 2
    assert statuses(report) == ["cited", "cited"]


def test_citation_after_the_full_stop_belongs_to_that_sentence(context):
    text = (
        f"Slow wave sleep strengthens memory consolidation. [{SLEEP}] "
        "Graph networks predict molecular properties."
    )
    report = check_grounding(text, context)
    assert statuses(report) == ["cited", "uncited"]
    assert report.claims[0].citations == (SLEEP,)


def test_headings_and_bullets_are_separate_units(context):
    text = (
        "# Literature review\n"
        f"- Slow wave sleep strengthens memory consolidation [{SLEEP}]\n"
        "- Graph networks predict molecular\n  properties accurately\n\n"
        "Second paragraph has no citation at all."
    )
    report = check_grounding(text, context)
    assert [c.text for c in report.claims] == [
        "# Literature review",
        f"Slow wave sleep strengthens memory consolidation [{SLEEP}]",
        "Graph networks predict molecular properties accurately",
        "Second paragraph has no citation at all.",
    ]
    assert statuses(report) == ["not_a_claim", "cited", "uncited", "uncited"]


def test_paragraph_scope_lets_one_citation_cover_the_paragraph(context):
    text = (
        "Slow wave sleep strengthens memory. It also consolidates learning "
        f"in adults [{SLEEP}].\n\nGraph networks predict molecular properties."
    )
    sentence = check_grounding(text, context)
    paragraph = check_grounding(text, context, scope="paragraph")
    assert statuses(sentence) == ["uncited", "cited", "uncited"]
    assert statuses(paragraph) == ["cited", "uncited"]
    assert paragraph.scope == "paragraph"


# ---- lexical support and numbers ---------------------------------------------------------------


def test_support_is_the_share_of_claim_words_found_in_cited_chunks(context):
    report = check_grounding(
        f"Slow wave sleep strengthens memory consolidation [{SLEEP}].", context
    )
    assert report.claims[0].support == 1.0
    weak = check_grounding(f"Caffeine dramatically improves marathon running [{SLEEP}].", context)
    assert weak.claims[0].support == 0.0
    assert codes(weak, "warning") == ["weak_support", "unused_chunk", "unused_chunk"]
    assert not weak.has_errors


def test_plurals_and_case_do_not_lower_support(context):
    report = check_grounding(f"GRAPH NETWORK predicts molecular PROPERTY [{GRAPH}].", context)
    assert report.claims[0].support == 1.0


def test_lexical_overlap_does_not_detect_contradiction(context):
    """Documented limitation: a negated claim still shares the chunk's words."""
    text = f"Slow wave sleep does not strengthen memory consolidation [{SLEEP}]."
    report = check_grounding(text, context)
    assert report.claims[0].support >= DEFAULT_MIN_SUPPORT
    assert "weak_support" not in codes(report)


def test_min_support_is_configurable(context):
    text = f"Slow wave sleep strengthens athletic endurance strongly [{SLEEP}]."
    assert "weak_support" not in codes(check_grounding(text, context, min_support=0.3))
    assert "weak_support" in codes(check_grounding(text, context, min_support=0.9))


def test_numbers_missing_from_cited_chunks_are_warnings(context):
    text = f"Recall accuracy was 0.82 versus 0.55 after 3 nights [{FIGURE}; {SLEEP}]."
    report = check_grounding(text, context)
    (claim,) = report.claims
    assert claim.unsupported_numbers == ("0.55",)
    assert "unsupported_numbers" in codes(report, "warning") and not report.has_errors


@pytest.mark.parametrize(
    ("claim_number", "chunk_number"),
    [("1,000", "1000"), ("0.80", "0.8"), ("24", "24"), ("10.0", "10")],
)
def test_number_formats_are_normalised(claim_number, chunk_number):
    chunks = [chunk("pubmed:5#c0", f"The cohort had {chunk_number} people enrolled.")]
    report = check_grounding(f"The cohort had {claim_number} people [pubmed:5#c0].", chunks)
    assert report.claims[0].unsupported_numbers == ()


def test_numbers_in_citation_ids_are_ignored(context):
    report = check_grounding(f"Slow wave sleep strengthens memory [{SLEEP}].", context)
    assert report.claims[0].unsupported_numbers == ()


def test_uncited_claims_get_no_support_score(context):
    (claim,) = check_grounding("Coffee improves exam grades by 12 points.", context).claims
    assert claim.support is None and claim.unsupported_numbers == ()


# ---- context argument and options --------------------------------------------------------------


def test_plain_chunk_lists_and_dicts_are_accepted():
    as_dicts = [c.model_dump() for c in CHUNKS]
    text = f"Slow wave sleep strengthens memory [{SLEEP}]."
    assert check_grounding(text, CHUNKS) == check_grounding(text, as_dicts)


def test_chunks_dropped_from_the_context_are_not_citable():
    context = build_context(CHUNKS, ContextBudget(max_chunks=1))
    assert context.citation_ids == (SLEEP,)  # equal scores: peer reviewed first
    report = check_grounding(f"Graph networks predict molecular properties [{GRAPH}].", context)
    assert codes(report, "error") == ["unknown_citation"]


def test_conflicting_chunk_ids_in_a_plain_list_are_refused():
    with pytest.raises(ValueError, match="two different texts"):
        check_grounding("x", [chunk(SLEEP, "One."), chunk(SLEEP, "Two.")])


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"scope": "document"}, ValueError),
        ({"min_support": 1.5}, ValueError),
        ({"min_support": True}, TypeError),
        ({"min_claim_words": 0}, ValueError),
        ({"min_claim_words": 2.0}, TypeError),
    ],
)
def test_invalid_options_are_refused(context, options, error):
    with pytest.raises(error):
        check_grounding("Some text here today.", context, **options)


def test_text_must_be_a_string(context):
    with pytest.raises(TypeError):
        check_grounding(None, context)


# ---- report ------------------------------------------------------------------------------------


def test_report_is_frozen_and_json_ready(context):
    report = check_grounding(
        f"Sleep strengthens memory a lot [{SLEEP}]. Uncited claim here now.", context
    )
    with pytest.raises(ValidationError):
        report.scope = "paragraph"
    data = report.to_dict()
    json.dumps(data)
    assert data["note"] == GROUNDING_NOTE
    assert "does not verify" in GROUNDING_NOTE
    assert data["counts"] == {
        "claims": 2,
        "claims_cited": 1,
        "claims_invalid_citation": 0,
        "claims_uncited": 1,
        "citations_valid": 1,
        "citations_unknown": 0,
        "citations_malformed": 0,
        "unused_chunks": 2,
        "errors": 0,
        "warnings": 3,
    }


def test_check_is_deterministic(context):
    text = f"Sleep strengthens memory [{SLEEP}]. Graphs [{GRAPH}] work well. Bad [x:1]."
    assert check_grounding(text, context) == check_grounding(text, context)


def test_citation_model():
    assert Citation(chunk_id=SLEEP, start=0, end=5).chunk_id == SLEEP


# ---- hypotheses --------------------------------------------------------------------------------


def hypothesis(**overrides):
    data = {
        "hypothesis_id": "h-001",
        "statement": "Method A improves accuracy over Method B on small datasets.",
        "rationale": f"Slow wave sleep strengthens memory consolidation [{SLEEP}].",
        "supporting_chunks": [SLEEP],
        "experiment_plan": "Compare A and B over 10 seeds on dataset X.",
    }
    data.update(overrides)
    return data


def test_well_grounded_hypothesis_passes(context):
    report = check_hypothesis(hypothesis(), context)
    assert report.issues == ()
    assert report.unused_chunks == (GRAPH, FIGURE)  # listed, but not warned about


def test_hypothesis_model_or_dict_is_accepted(context):
    assert check_hypothesis(Hypothesis(**hypothesis()), context) == check_hypothesis(
        hypothesis(), context
    )


def test_rationale_citation_missing_from_supporting_chunks_is_a_warning(context):
    """The contract example cites an id in the rationale that is not in supporting_chunks."""
    rationale = (
        f"Slow wave sleep strengthens memory consolidation [{SLEEP}] and graph networks "
        f"predict molecular properties [{GRAPH}]."
    )
    report = check_hypothesis(hypothesis(rationale=rationale), context)
    assert not report.has_errors
    (warning,) = report.warnings
    assert warning.code == "not_in_supporting_chunks" and warning.chunk_id == GRAPH


def test_supporting_chunk_not_in_context_is_an_error(context):
    report = check_hypothesis(hypothesis(supporting_chunks=[SLEEP, "pubmed:111#c9"]), context)
    (error,) = report.errors
    assert error.code == "unknown_supporting_chunk"
    assert "did you mean pubmed:111#c0" in error.message


def test_rationale_citation_not_in_context_is_an_error(context):
    report = check_hypothesis(
        hypothesis(rationale="Slow wave sleep strengthens memory [pubmed:404#c0]."), context
    )
    assert codes(report, "error") == ["unknown_citation"]
    assert "not_in_supporting_chunks" not in codes(report)


def test_invalid_hypothesis_is_refused(context):
    with pytest.raises(ValidationError):
        check_hypothesis(hypothesis(supporting_chunks=[]), context)


# ---- with the orchestrator's mock agents -------------------------------------------------------


def test_mock_literature_summary_is_fully_cited():
    chunks = default_mock_retrieve("regularization", 5)
    context = build_context(chunks)
    summary = "Literature synthesis for 'regularization': " + " ".join(
        f"{c.text} [{c.chunk_id}]" for c in chunks
    )
    report = check_grounding(summary, context)
    assert not report.has_errors and report.warnings == ()
    assert all(c.status == "cited" for c in report.claims)


def test_mock_hypothesis_rationale_has_valid_citations_but_weak_support():
    chunks = default_mock_retrieve("regularization", 5)
    ids = [c.chunk_id for c in chunks]
    mock = hypothesis(
        rationale="Grounded in retrieved literature: " + ", ".join(f"[{i}]" for i in ids) + ".",
        supporting_chunks=ids,
    )
    report = check_hypothesis(mock, build_context(chunks))
    assert not report.has_errors
    assert codes(report) == ["weak_support"]  # it names ids but restates no evidence
