"""Module 2 citation and grounding checks for text written from a context.

    context = build_context(chunks)
    report = check_grounding(llm_answer, context)
    if report.has_errors: ...           # unknown or malformed citations
    for issue in report.warnings: ...   # uncited claims, weak support, unchecked numbers

Three different things are checked, and they must not be confused:

1. Citation validity (errors). A citation is `[chunk_id]`; `[id1; id2]` and
   `[id1, id2]` are accepted too. Any `prefix:rest` token without spaces counts as
   an id, so Module 4 chart_summary ids work. A citation is valid only if that exact
   id (case-sensitive) was in the supplied context. Unknown ids, brackets that mix
   ids with other words, and bare `arxiv:...#c1` / `pubmed:...#c1` ids outside
   brackets are errors. Brackets with no id, such as `[1]`, `[95% CI]` or
   `[0.81, 0.83]`, are ignored.
2. Coverage (warnings). The text is split into claims (sentences by default, or
   paragraphs). Headings, lines ending in ":", questions and claims shorter than
   `min_claim_words` words are not treated as claims. A claim without a valid
   citation is reported.
3. Lexical support (warnings). For a cited claim, `support` is the share of its
   content words that also occur in the chunks it cites, and numbers in the claim
   that occur in none of those chunks are listed.

LIMITATIONS. This is a cheap, deterministic screen, not a fact check:

* It never establishes that a claim is true, or that a chunk supports (entails) it.
  Word overlap is not agreement: "X does not improve Y" overlaps strongly with a
  chunk saying "X improves Y". High support only means shared vocabulary.
* Correct paraphrases with different wording get low support (false warnings).
* A valid citation only proves the chunk was supplied, not that it was used correctly.
* Numbers are compared as written: "0.5" and "50%" do not match. Numbers that come
  from experiments rather than literature (e.g. Module 3/4 results) are flagged too.
* Sentence splitting is rule-based and can mis-split unusual text.
* No LLM or external model is used. Stemming is a crude plural rule; English only.
"""

import re
from collections.abc import Iterable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.contracts import Hypothesis, RetrievedChunk
from rag.context import BuiltContext, as_chunks, check_unique_ids, normalize_text

GROUNDING_NOTE = (
    "Checks citation validity and word overlap only. It does not verify that any claim "
    "is factually correct or that a cited chunk supports it."
)

DEFAULT_MIN_SUPPORT = 0.3
DEFAULT_MIN_CLAIM_WORDS = 4

Scope = Literal["sentence", "paragraph"]
ClaimStatus = Literal["cited", "invalid_citation", "uncited", "not_a_claim"]
IssueCode = Literal[
    "unknown_citation",
    "malformed_citation",
    "unknown_supporting_chunk",
    "uncited_claim",
    "weak_support",
    "unsupported_numbers",
    "unused_chunk",
    "not_in_supporting_chunks",
    "no_claims",
]

_BRACKET = re.compile(r"\[([^\[\]\n]*)\]")
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]*:[^\s\[\],;]+")
_PAPER_PREFIX = re.compile(r"\s*(?:arxiv|pubmed):", re.IGNORECASE)
_BARE_PAPER_ID = re.compile(r"(?<![\w:])(?:arxiv|pubmed):[^\s\[\],;]+#c\d+", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\w)")
_HEADING = re.compile(r"^\s*#")
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")

_ABBREVIATIONS = frozenset(
    "e.g i.e al fig figs eq eqs vs cf approx ca etc resp ref refs sec no dr mr ms "
    "prof st jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers him his how however i if in
    into is it its itself just may might more most must my no nor not now of off on once
    only or other our ours out over own same she should so some such than that the their
    theirs them then there these they this those through to too under until up upon us
    very was we were what when where which while who whom why will with within without
    would yet you your based using used use show shows shown found finds study studies
    result results paper suggest suggests""".split()
)


# ---- models ------------------------------------------------------------------------------------


class Citation(BaseModel):
    """One cited id and the span of its bracket in the text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    start: int
    end: int


class CitationCheck(BaseModel):
    """Whether one cited id was in the supplied context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    valid: bool
    count: int = Field(..., ge=1)
    suggestion: str | None = None


class ClaimCheck(BaseModel):
    """One claim (sentence or paragraph). `support` is lexical overlap, not truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int
    text: str
    status: ClaimStatus
    citations: tuple[str, ...]  # valid cited ids, in order of first appearance
    invalid_citations: tuple[str, ...]
    support: float | None = None  # only for cited claims with content words
    unsupported_numbers: tuple[str, ...] = ()


class Issue(BaseModel):
    """One finding. Errors are citation problems; warnings are coverage and overlap."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    severity: Literal["error", "warning"]
    code: IssueCode
    message: str
    chunk_id: str | None = None
    claim_index: int | None = None


class GroundingReport(BaseModel):
    """Structured result of `check_grounding` / `check_hypothesis`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: Scope
    citations: tuple[CitationCheck, ...]
    claims: tuple[ClaimCheck, ...]
    malformed: tuple[str, ...]
    unused_chunks: tuple[str, ...]
    issues: tuple[Issue, ...]

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def has_errors(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    def counts(self) -> dict[str, int]:
        by_status = {status: 0 for status in ("cited", "invalid_citation", "uncited")}
        for claim in self.claims:
            if claim.status in by_status:
                by_status[claim.status] += 1
        return {
            "claims": sum(by_status.values()),
            "claims_cited": by_status["cited"],
            "claims_invalid_citation": by_status["invalid_citation"],
            "claims_uncited": by_status["uncited"],
            "citations_valid": sum(1 for c in self.citations if c.valid),
            "citations_unknown": sum(1 for c in self.citations if not c.valid),
            "citations_malformed": len(self.malformed),
            "unused_chunks": len(self.unused_chunks),
            "errors": len(self.errors),
            "warnings": len(self.warnings),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"note": GROUNDING_NOTE, "counts": self.counts(), **self.model_dump(mode="json")}


# ---- citations ---------------------------------------------------------------------------------


def _scan(text: str) -> tuple[list[Citation], list[str], list[tuple[int, int]]]:
    """(citations, malformed snippets, spans of citation brackets)."""
    citations: list[Citation] = []
    malformed: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in _BRACKET.finditer(text):
        parts = [p.strip() for p in re.split(r"[;,]", match.group(1))]
        is_id = [bool(_ID.fullmatch(p)) for p in parts]
        if parts and all(is_id):
            spans.append(match.span())
            citations += [Citation(chunk_id=p, start=match.start(), end=match.end()) for p in parts]
        elif any(is_id) or _PAPER_PREFIX.match(match.group(1)):
            spans.append(match.span())
            malformed.append(match.group(0))
    bracketed = [range(start, end) for start, end in _all_bracket_spans(text)]
    for match in _BARE_PAPER_ID.finditer(text):
        if not any(match.start() in span for span in bracketed):
            malformed.append(match.group(0))
    return citations, malformed, spans


def _all_bracket_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _BRACKET.finditer(text)]


def extract_citations(text: str) -> list[Citation]:
    """Every cited id in order. `[a; b]` gives two citations with the same span."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return _scan(text)[0]


def _suggest(chunk_id: str, allowed: list[str]) -> str | None:
    """One obvious correction from the allowed ids, or None."""
    lowered = [a for a in allowed if a.casefold() == chunk_id.casefold()]
    if len(lowered) == 1:
        return lowered[0]
    paper, sep, fragment = chunk_id.rpartition("#")
    if not sep:
        return None
    unversioned = re.sub(r"v\d+$", "", paper)
    if unversioned != paper and f"{unversioned}#{fragment}" in allowed:
        return f"{unversioned}#{fragment}"
    same_paper = [a for a in allowed if a.rpartition("#")[0] in (paper, unversioned)]
    return same_paper[0] if len(same_paper) == 1 else None


def check_citation_ids(ids: Iterable[str], allowed: Iterable[str]) -> list[CitationCheck]:
    """Check bare ids (e.g. `Hypothesis.supporting_chunks`) against the allowed ids.

    One result per distinct id, in order of first appearance, with how often it occurs.
    """
    if isinstance(ids, str | bytes) or not isinstance(ids, Iterable):
        raise TypeError("ids must be a list (or other iterable) of strings")
    allowed_list = list(dict.fromkeys(_check_strings(allowed, "allowed")))
    allowed_set = set(allowed_list)
    counts: dict[str, int] = {}
    for chunk_id in _check_strings(ids, "ids"):
        counts[chunk_id] = counts.get(chunk_id, 0) + 1
    return [
        CitationCheck(
            chunk_id=chunk_id,
            valid=chunk_id in allowed_set,
            count=count,
            suggestion=None if chunk_id in allowed_set else _suggest(chunk_id, allowed_list),
        )
        for chunk_id, count in counts.items()
    ]


def _check_strings(values: Iterable[str], name: str) -> list[str]:
    if isinstance(values, str | bytes) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be a list (or other iterable) of strings")
    items = list(values)
    for position, value in enumerate(items):
        if not isinstance(value, str):
            raise TypeError(f"{name}[{position}] must be a string, got {type(value).__name__}")
    return items


# ---- claims ------------------------------------------------------------------------------------


def _segments(text: str) -> list[str]:
    """Paragraphs, with headings and list items as their own segments."""
    segments: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        buffer: list[str] = []
        for line in paragraph.splitlines():
            if not line.strip():
                continue
            if _HEADING.match(line) or _BULLET.match(line):
                segments.append(" ".join(buffer))  # close the running segment
                buffer = []
            if _HEADING.match(line):
                segments.append(line.strip())
            elif _BULLET.match(line):
                buffer = [_BULLET.sub("", line, count=1).strip()]
            else:
                buffer.append(line.strip())
        segments.append(" ".join(buffer))
    return [s for s in segments if s.strip()]


def _sentences(segment: str) -> list[str]:
    """Rule-based sentence split that keeps decimals, abbreviations and initials."""
    if _HEADING.match(segment):
        return [segment]
    pieces: list[str] = []
    start = 0
    for match in re.finditer(r"[.!?]+(?=\s+(\S))", segment):
        following = match.group(1)
        if not (following[0].isupper() or following[0].isdigit() or following[0] in "[\"'(“‘"):
            continue
        before = segment[start : match.start()].split()
        word = before[-1].lstrip("([\"'“‘").casefold() if before else ""
        if match.group(0) == "." and (word in _ABBREVIATIONS or len(word) == 1):
            continue
        pieces.append(segment[start : match.end()].strip())
        start = match.end()
    pieces.append(segment[start:].strip())
    pieces = [p for p in pieces if p]

    # "Claim. [id] Next claim." -> the leading citation belongs to the previous sentence.
    merged: list[str] = []
    for piece in pieces:
        lead = re.match(r"(?:\s*\[[^\[\]\n]*\])+", piece)
        if merged and lead and _scan(lead.group(0))[0]:
            merged[-1] = f"{merged[-1]} {lead.group(0).strip()}"
            piece = piece[lead.end() :].strip()
        if piece:
            merged.append(piece)
    return merged


def _plain(text: str, spans: list[tuple[int, int]]) -> str:
    """Text with citation brackets removed."""
    out, last = [], 0
    for start, end in spans:
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    return " ".join("".join(out).split())


def _terms(text: str) -> set[str]:
    terms = set()
    for word in re.findall(r"[^\W\d_]+", normalize_text(text)):
        if len(word) < 3 or word in _STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"  # properties -> property
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]  # networks -> network
        terms.add(word)
    return terms


def _numbers(text: str) -> list[str]:
    found: list[str] = []
    for whole, fraction in _NUMBER.findall(text):
        value = whole.replace(",", "")
        if fraction:
            fraction = fraction.rstrip("0").rstrip(".")
            value += fraction
        found.append(value)
    return list(dict.fromkeys(found))


# ---- grounding ---------------------------------------------------------------------------------


def _context_chunks(context: BuiltContext | Iterable[Any]) -> list[RetrievedChunk]:
    if isinstance(context, BuiltContext):
        return list(context.chunks)
    chunks = as_chunks(context)
    check_unique_ids(chunks)
    return list({c.chunk_id: c for c in chunks}.values())


def _check_options(scope: object, min_support: object, min_claim_words: object) -> None:
    if scope not in ("sentence", "paragraph"):
        raise ValueError(f"scope must be 'sentence' or 'paragraph', got {scope!r}")
    if isinstance(min_support, bool) or not isinstance(min_support, int | float):
        raise TypeError("min_support must be a number")
    if not 0.0 <= min_support <= 1.0:
        raise ValueError(f"min_support must be in [0, 1], got {min_support}")
    if isinstance(min_claim_words, bool) or not isinstance(min_claim_words, int):
        raise TypeError("min_claim_words must be an int")
    if min_claim_words < 1:
        raise ValueError(f"min_claim_words must be at least 1, got {min_claim_words}")


def check_grounding(
    text: str,
    context: BuiltContext | Iterable[RetrievedChunk | dict[str, Any]],
    *,
    scope: Scope = "sentence",
    min_support: float = DEFAULT_MIN_SUPPORT,
    min_claim_words: int = DEFAULT_MIN_CLAIM_WORDS,
    report_unused: bool = True,
) -> GroundingReport:
    """Check `text`'s citations against the supplied context (see module docs).

    `context` is a BuiltContext or the chunks that were supplied. With
    `report_unused`, supplied chunks that are never cited are warned about.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    _check_options(scope, min_support, min_claim_words)
    chunks = _context_chunks(context)
    by_id = {c.chunk_id: c for c in chunks}
    allowed = list(by_id)

    citations, malformed, _ = _scan(text)
    checks = check_citation_ids([c.chunk_id for c in citations], allowed)
    issues: list[Issue] = []
    for check in checks:
        if not check.valid:
            hint = f"; did you mean [{check.suggestion}]?" if check.suggestion else ""
            issues.append(
                Issue(
                    severity="error",
                    code="unknown_citation",
                    message=f"[{check.chunk_id}] is not in the supplied context{hint}",
                    chunk_id=check.chunk_id,
                )
            )
    for snippet in malformed:
        issues.append(
            Issue(
                severity="error",
                code="malformed_citation",
                message=f"{snippet!r} is not a valid citation; use [chunk_id] or [id1; id2]",
            )
        )

    units = _segments(text)
    if scope == "sentence":
        units = [s for segment in units for s in _sentences(segment)]

    claims: list[ClaimCheck] = []
    for index, unit in enumerate(units):
        claim, claim_issues = _check_claim(index, unit, by_id, min_support, min_claim_words)
        claims.append(claim)
        issues += claim_issues
    if not any(c.status != "not_a_claim" for c in claims):
        issues.append(Issue(severity="warning", code="no_claims", message="No claims found"))

    cited = {cid for claim in claims for cid in claim.citations}
    cited |= {c.chunk_id for c in checks if c.valid}
    unused = tuple(cid for cid in allowed if cid not in cited)
    if report_unused:
        issues += [
            Issue(
                severity="warning",
                code="unused_chunk",
                message=f"[{cid}] was supplied but never cited",
                chunk_id=cid,
            )
            for cid in unused
        ]
    return GroundingReport(
        scope=scope,
        citations=tuple(checks),
        claims=tuple(claims),
        malformed=tuple(malformed),
        unused_chunks=unused,
        issues=tuple(issues),
    )


def _check_claim(
    index: int,
    unit: str,
    by_id: dict[str, RetrievedChunk],
    min_support: float,
    min_claim_words: int,
) -> tuple[ClaimCheck, list[Issue]]:
    found, _, spans = _scan(unit)
    ids = list(dict.fromkeys(c.chunk_id for c in found))
    valid = tuple(i for i in ids if i in by_id)
    invalid = tuple(i for i in ids if i not in by_id)
    plain = _plain(unit, spans)
    is_claim = not (
        _HEADING.match(unit) or plain.endswith((":", "?")) or len(plain.split()) < min_claim_words
    )
    if not is_claim:
        status: ClaimStatus = "not_a_claim"
    elif valid:
        status = "cited"
    elif invalid:
        status = "invalid_citation"
    else:
        status = "uncited"

    issues: list[Issue] = []
    support = None
    unsupported: tuple[str, ...] = ()
    short = unit if len(unit) <= 80 else unit[:77] + "..."
    if status in ("uncited", "invalid_citation"):
        reason = "no citation" if status == "uncited" else "only citations not in the context"
        issues.append(
            Issue(
                severity="warning",
                code="uncited_claim",
                message=f"Claim {index} has {reason}: {short!r}",
                claim_index=index,
            )
        )
    elif status == "cited":
        evidence = " ".join(by_id[i].text for i in valid)
        terms = _terms(plain)
        if terms:
            support = round(len(terms & _terms(evidence)) / len(terms), 4)
            if support < min_support:
                issues.append(
                    Issue(
                        severity="warning",
                        code="weak_support",
                        message=(
                            f"Claim {index} shares few words with its cited chunks "
                            f"(lexical support {support:.2f} < {min_support:.2f}); "
                            "check it by hand"
                        ),
                        claim_index=index,
                    )
                )
        known = set(_numbers(evidence))
        unsupported = tuple(n for n in _numbers(plain) if n not in known)
        if unsupported:
            issues.append(
                Issue(
                    severity="warning",
                    code="unsupported_numbers",
                    message=(
                        f"Claim {index} has number(s) not found in its cited chunks: "
                        f"{', '.join(unsupported)}"
                    ),
                    claim_index=index,
                )
            )
    claim = ClaimCheck(
        index=index,
        text=unit,
        status=status,
        citations=valid,
        invalid_citations=invalid,
        support=support,
        unsupported_numbers=unsupported,
    )
    return claim, issues


def check_hypothesis(
    hypothesis: Hypothesis | dict[str, Any],
    context: BuiltContext | Iterable[RetrievedChunk | dict[str, Any]],
    **options: Any,
) -> GroundingReport:
    """Grounding check of a Hypothesis's `rationale`, plus its `supporting_chunks`.

    * a `supporting_chunks` id that is not in the context is an error;
    * an id cited in the rationale (and in the context) but missing from
      `supporting_chunks` is a warning (the contract example does this);
    * supplied chunks that are not cited are not reported.
    The `statement` is the new idea being proposed, so it is not grounding-checked.
    """
    if not isinstance(hypothesis, Hypothesis):
        hypothesis = Hypothesis.model_validate(hypothesis)
    options.setdefault("report_unused", False)
    report = check_grounding(hypothesis.rationale, context, **options)
    allowed = [c.chunk_id for c in _context_chunks(context)]

    extra: list[Issue] = []
    for check in check_citation_ids(hypothesis.supporting_chunks, allowed):
        if not check.valid:
            hint = f"; did you mean {check.suggestion}?" if check.suggestion else ""
            extra.append(
                Issue(
                    severity="error",
                    code="unknown_supporting_chunk",
                    message=f"supporting_chunks has {check.chunk_id!r}, not in the context{hint}",
                    chunk_id=check.chunk_id,
                )
            )
    supporting = set(hypothesis.supporting_chunks)
    for check in report.citations:
        if check.valid and check.chunk_id not in supporting:
            extra.append(
                Issue(
                    severity="warning",
                    code="not_in_supporting_chunks",
                    message=f"[{check.chunk_id}] is cited in the rationale but not listed "
                    "in supporting_chunks",
                    chunk_id=check.chunk_id,
                )
            )
    return GroundingReport(
        scope=report.scope,
        citations=report.citations,
        claims=report.claims,
        malformed=report.malformed,
        unused_chunks=report.unused_chunks,
        issues=report.issues + tuple(extra),
    )
