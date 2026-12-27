"""Module 2 PubMed client: NCBI E-utilities `esearch` + `efetch` -> `PaperRecord`s.

Uses only the standard library (`urllib`, `json`, `xml.etree`).

    client = PubMedClient(email="team-inbox@example.org")   # api_key is optional
    result = client.search("sleep AND memory[tiab]", max_results=20)
    for paper in result.papers:          # validated PaperRecord objects
        print(paper.paper_id, paper.title)

Two steps:

1. `esearch` (JSON) finds the PMIDs that match a query, one page at a time
   (`max_results`, `start`).
2. `efetch` (XML) downloads the records for those PMIDs, at most
   `EFETCH_BATCH_SIZE` per request.

What it keeps from each record: PMID, title, authors (in order), abstract (section
labels kept), publication date, last revision date, DOI, journal name (`venue`), a
short NLM-style citation (`journal_ref`), and MeSH headings followed by author
keywords (`categories`). `peer_reviewed` is always true for PubMed (Task 1 rule).

NCBI allows 3 requests per second without an API key and 10 with one, so the client
waits `request_delay` seconds between the starts of its requests (default 0.34 s, or
0.1 s with a key). Threads sharing one client take turns. The client never retries.

The API key and email address never appear in logs, results, error messages or
the client's repr: both are replaced by ***.

Errors are raised as subclasses of `PubMedClientError`: `PubMedHTTPError`,
`PubMedTimeoutError`, `PubMedConnectionError`, `PubMedParseError` (bad or unsafe
JSON/XML) and `PubMedAPIError` (NCBI answered with an error message). No results is
not an error: `result.papers` is empty.
"""

import http.client
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal
from xml.parsers import expat

from pydantic import ValidationError

from ingestion.models import PaperRecord, normalize_whitespace, parse_pubmed_id

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DEFAULT_TOOL = "autonomous-scientific-discovery"
DELAY_WITHOUT_API_KEY = 0.34  # just under 3 requests per second
DELAY_WITH_API_KEY = 0.1  # 10 requests per second
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RESULTS = 20
MAX_SEARCH_WINDOW = 10_000  # esearch cannot page past the first 10,000 PMIDs
EFETCH_BATCH_SIZE = 200  # PMIDs per efetch request
MAX_RESPONSE_BYTES = 50 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024
USER_AGENT = "autonomous-scientific-discovery/0.1 (research prototype; Python urllib)"

SortBy = Literal["relevance", "pub_date", "Author", "JournalName"]

_MONTHS = {
    name: number
    for number, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}
_YEAR = re.compile(r"\b(\d{4})\b")
_MEDLINE_MONTH = re.compile(r"^\d{4}\s+([A-Za-z]{3})")
# A DOCTYPE line pointing at NLM's DTD is normal in efetch output and is allowed;
# an inline DTD block ("<!DOCTYPE x [ ... ]>") or any ENTITY declaration is refused.
_INLINE_DTD = re.compile(rb"<!DOCTYPE[^>\[]*\[", re.IGNORECASE)
_ENTITY = re.compile(rb"<!ENTITY", re.IGNORECASE)


# ---- errors and results ------------------------------------------------------------------------


class PubMedClientError(Exception):
    """Any problem getting or reading results from PubMed."""


class PubMedHTTPError(PubMedClientError):
    """NCBI answered with an HTTP error status (e.g. 400, 429, 503).

    `detail` is NCBI's own error message when the response carried one
    (for example "API rate limit exceeded"), otherwise None.
    """

    def __init__(self, status: int, reason: str, url: str, detail: str | None = None) -> None:
        message = f"PubMed returned HTTP {status} ({reason}) for {url}"
        super().__init__(f"{message}: {detail}" if detail else message)
        self.status = status
        self.url = url  # API key already removed
        self.detail = detail


class PubMedTimeoutError(PubMedClientError):
    """NCBI did not answer within the timeout."""


class PubMedConnectionError(PubMedClientError):
    """NCBI could not be reached, or the connection broke mid-response."""


class PubMedParseError(PubMedClientError):
    """The response was not readable, safe JSON/XML of the expected shape."""


class PubMedAPIError(PubMedClientError):
    """NCBI answered with an error message instead of results (e.g. a bad query)."""


@dataclass(frozen=True)
class SkippedRecord:
    """An efetch record that could not be turned into a valid PaperRecord, and why."""

    pmid: str
    reason: str


@dataclass(frozen=True)
class PubMedSearchResult:
    """Papers for one page of PMIDs."""

    papers: tuple[PaperRecord, ...]  # in the order of `pmids`
    skipped: tuple[SkippedRecord, ...]  # records that came back but were not valid
    missing: tuple[str, ...]  # PMIDs that efetch did not return at all
    pmids: tuple[str, ...]  # the PMIDs this page asked for
    total_results: int | None  # esearch's total match count (None for fetch_by_pmids)
    start: int


# A function with urllib.request.urlopen's shape; tests pass a fake one.
Opener = Callable[..., Any]


# ---- client ------------------------------------------------------------------------------------


class PubMedClient:
    """Small, polite client for NCBI E-utilities (PubMed only).

    `email` and `tool` are sent with every request, as NCBI asks, so they can contact
    you before blocking a misbehaving script. Pass a shared team or project address;
    nothing is filled in for you. `api_key` raises NCBI's limit to 10 requests/s.

    `opener`, `sleep`, `clock` and `now` exist so tests can run without the network
    or real waiting; normal callers leave them alone.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        email: str | None = None,
        tool: str = DEFAULT_TOOL,
        base_url: str = DEFAULT_BASE_URL,
        request_delay: float | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_results: int = DEFAULT_MAX_RESULTS,
        opener: Opener | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.api_key = _optional_setting(api_key, "api_key")
        self.email = _optional_setting(email, "email")
        self.tool = _optional_setting(tool, "tool")
        if request_delay is None:
            request_delay = DELAY_WITH_API_KEY if self.api_key else DELAY_WITHOUT_API_KEY
        if request_delay < 0:
            raise ValueError(f"request_delay must be >= 0, got {request_delay}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        _check_limit(max_results, "max_results", MAX_SEARCH_WINDOW)
        self.base_url = base_url.rstrip("/")
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_results = max_results
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._clock = clock
        self._now = now or (lambda: datetime.now(UTC))
        self._last_request: float | None = None
        self._turn_lock = threading.Lock()  # one thread schedules (and waits) at a time

    def __repr__(self) -> str:  # never show the API key or the email address
        key = "set" if self.api_key else "none"
        email = "set" if self.email else "none"
        return f"PubMedClient(api_key={key}, email={email}, request_delay={self.request_delay})"

    # ---- public API ---------------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        start: int = 0,
        sort_by: SortBy = "relevance",
    ) -> PubMedSearchResult:
        """Search PubMed (normal PubMed query syntax) and fetch one page of records."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        limit = self.max_results if max_results is None else max_results
        _check_limit(limit, "max_results", MAX_SEARCH_WINDOW)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be an int >= 0, got {start!r}")
        if start + limit > MAX_SEARCH_WINDOW:
            raise ValueError(
                f"start + max_results must be <= {MAX_SEARCH_WINDOW} (PubMed esearch limit)"
            )
        body = self._request(
            "esearch.fcgi",
            {
                "db": "pubmed",
                "term": query.strip(),
                "retmode": "json",
                "retstart": start,
                "retmax": limit,
                "sort": sort_by,
            },
        )
        pmids, total = parse_esearch(body)
        return self._fetch(pmids, total_results=total, start=start)

    def fetch_by_pmids(self, pmids: Iterable[str]) -> PubMedSearchResult:
        """Fetch specific records by PMID (`39120411`, `PMID: 39120411`, `pubmed:...`)."""
        wanted: list[str] = []
        for raw in pmids:
            if isinstance(raw, str) and not raw.strip():
                continue
            pmid = parse_pubmed_id(raw)  # ValueError for anything that is not a PMID
            if pmid not in wanted:
                wanted.append(pmid)
        if not wanted:
            raise ValueError("pmids must contain at least one PMID")
        _check_limit(len(wanted), "number of PMIDs", MAX_SEARCH_WINDOW)
        return self._fetch(wanted, total_results=None, start=0)

    # ---- steps --------------------------------------------------------------------------------

    def _fetch(
        self, pmids: list[str], *, total_results: int | None, start: int
    ) -> PubMedSearchResult:
        found: dict[str, PaperRecord] = {}
        skipped: list[SkippedRecord] = []
        for first in range(0, len(pmids), EFETCH_BATCH_SIZE):
            batch = pmids[first : first + EFETCH_BATCH_SIZE]
            body = self._request(
                "efetch.fcgi", {"db": "pubmed", "id": ",".join(batch), "retmode": "xml"}
            )
            fetched_at = self._now().strftime("%Y-%m-%dT%H:%M:%SZ")
            papers, bad = parse_efetch(body, fetched_at=fetched_at)
            for paper in papers:
                found.setdefault(paper.external_id, paper)
            skipped.extend(bad)
        skipped_ids = {s.pmid for s in skipped}
        return PubMedSearchResult(
            papers=tuple(found[p] for p in pmids if p in found),
            skipped=tuple(skipped),
            missing=tuple(p for p in pmids if p not in found and p not in skipped_ids),
            pmids=tuple(pmids),
            total_results=total_results,
            start=start,
        )

    # ---- HTTP ---------------------------------------------------------------------------------

    def _common_params(self) -> dict[str, str]:
        params = {"tool": self.tool} if self.tool else {}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _wait_for_turn(self) -> None:
        """Sleep so that request starts are at least `request_delay` seconds apart.

        The lock is held while waiting, so threads sharing this client queue up and
        each one starts its request a full delay after the previous one.
        """
        with self._turn_lock:
            if self._last_request is not None:
                remaining = self.request_delay - (self._clock() - self._last_request)
                if remaining > 0:
                    self._sleep(remaining)
            self._last_request = self._clock()

    def _request(self, endpoint: str, params: dict[str, Any]) -> bytes:
        query = urllib.parse.urlencode({**params, **self._common_params()})
        url = f"{self.base_url}/{endpoint}?{query}"
        safe_url = redact_url(url)  # api_key and email hidden
        self._wait_for_turn()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        logger.info("PubMed request: %s", safe_url)
        http_failure: tuple[int, str, str | None] | None = None
        try:
            with self._opener(request, timeout=self.timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            # urllib's HTTPError keeps the full URL (api_key, email). Only copy out what
            # is needed and raise *after* this block, so it is not attached as __context__.
            http_failure = (exc.code, str(exc.reason), _read_http_error_detail(exc))
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise PubMedTimeoutError(f"PubMed did not answer within {self.timeout}s") from exc
            raise PubMedConnectionError(f"Cannot reach PubMed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise PubMedTimeoutError(f"PubMed did not answer within {self.timeout}s") from exc
        except http.client.HTTPException as exc:  # e.g. IncompleteRead, BadStatusLine
            raise PubMedConnectionError(
                f"Broken HTTP response from PubMed: {type(exc).__name__}"
            ) from exc
        except OSError as exc:
            raise PubMedConnectionError(f"Connection to PubMed failed: {exc}") from exc
        if http_failure is not None:
            status, reason, detail = http_failure
            raise PubMedHTTPError(status, reason, safe_url, detail)
        if len(body) > MAX_RESPONSE_BYTES:
            raise PubMedParseError(f"PubMed response is larger than {MAX_RESPONSE_BYTES} bytes")
        return body


_PRIVATE_PARAMS = frozenset({"api_key", "email"})


def redact_url(url: str) -> str:
    """The URL with api_key and email values replaced by ***, safe for logs and errors."""
    parts = urllib.parse.urlsplit(url)
    pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    if not any(name in _PRIVATE_PARAMS for name, _ in pairs):
        return url
    query = urllib.parse.urlencode(
        [(name, "***" if name in _PRIVATE_PARAMS else value) for name, value in pairs],
        safe="*",
    )
    return urllib.parse.urlunsplit(parts._replace(query=query))


def _optional_setting(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    return value.strip() or None


def _check_limit(value: object, name: str, highest: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= highest:
        raise ValueError(f"{name} must be an int from 1 to {highest}, got {value!r}")


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str | None:
    """NCBI's error message from an HTTP error response (JSON or XML), if any.

    Reads at most MAX_ERROR_BODY_BYTES and always closes the response. Never raises.
    """
    try:
        body = exc.read(MAX_ERROR_BODY_BYTES)
    except Exception:  # best effort: the HTTP status is still reported
        body = b""
    finally:
        try:
            exc.close()
        except Exception:
            pass
    if not body or not body.strip():
        return None
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, dict):
        message = data.get("error")
        if not isinstance(message, str):
            result = data.get("esearchresult")
            message = result.get("ERROR") if isinstance(result, dict) else None
        if isinstance(message, str) and message.strip():
            return normalize_whitespace(message)
        return None
    try:
        root = _parse_xml(body)
    except PubMedParseError:
        return None
    message = _xml_error_message(root)
    return message or None


# ---- parsing (no network; usable on saved responses) -------------------------------------------


def parse_esearch(body: bytes | str) -> tuple[list[str], int | None]:
    """esearch JSON -> (PMIDs in order, total match count). Raises on errors."""
    raw = body.encode("utf-8") if isinstance(body, str) else body
    if not raw or not raw.strip():
        raise PubMedParseError("PubMed returned an empty response")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise PubMedParseError(f"PubMed esearch response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PubMedParseError("PubMed esearch response is not a JSON object")
    if isinstance(data.get("error"), str):
        raise PubMedAPIError(f"PubMed API error: {data['error']}")
    result = data.get("esearchresult")
    if not isinstance(result, dict):
        raise PubMedParseError("PubMed esearch response has no 'esearchresult' object")
    if isinstance(result.get("ERROR"), str):
        raise PubMedAPIError(f"PubMed API error: {result['ERROR']}")
    raw_ids = result.get("idlist", [])
    if not isinstance(raw_ids, list):
        raise PubMedParseError("PubMed esearch 'idlist' is not a list")
    pmids: list[str] = []
    for raw in raw_ids:
        try:
            pmid = parse_pubmed_id(raw) if isinstance(raw, str) else None
        except ValueError:
            pmid = None
        if pmid is None:
            raise PubMedParseError(f"PubMed esearch returned an invalid PMID: {raw!r}")
        if pmid not in pmids:
            pmids.append(pmid)
    warnings = result.get("warninglist")
    if isinstance(warnings, dict) and any(warnings.values()):
        logger.warning("PubMed esearch warnings: %s", warnings)
    return pmids, _int_or_none(result.get("count"))


def parse_efetch(
    body: bytes | str, *, fetched_at: str | None = None
) -> tuple[list[PaperRecord], list[SkippedRecord]]:
    """efetch XML -> (valid papers, skipped records). Raises on bad XML or NCBI errors.

    A record that cannot become a valid PaperRecord (no title, no date, a book
    chapter, ...) is skipped with a reason instead of failing the whole batch.
    """
    root = _parse_xml(body)
    message = _xml_error_message(root)
    if message:
        raise PubMedAPIError(f"PubMed API error: {message}")
    if root.tag != "PubmedArticleSet":
        raise PubMedParseError(f"Expected <PubmedArticleSet>, got <{root.tag}>")

    papers: list[PaperRecord] = []
    skipped: list[SkippedRecord] = []
    for record in root:
        if record.tag == "PubmedArticle":
            pmid = _text(record.find("MedlineCitation/PMID"))
            try:
                papers.append(article_to_paper(record, fetched_at=fetched_at))
            except (ValueError, ValidationError) as exc:
                reason = _short_reason(exc)
                logger.warning("Skipping PubMed record %s: %s", pmid or "<no PMID>", reason)
                skipped.append(SkippedRecord(pmid=pmid, reason=reason))
        elif record.tag == "PubmedBookArticle":
            pmid = _text(record.find("BookDocument/PMID"))
            reason = "book and chapter records are not supported"
            logger.warning("Skipping PubMed record %s: %s", pmid or "<no PMID>", reason)
            skipped.append(SkippedRecord(pmid=pmid, reason=reason))
        # Anything else (e.g. <DeleteCitation>) carries no paper and is ignored.
    return papers, skipped


def article_to_paper(article: ET.Element, *, fetched_at: str | None = None) -> PaperRecord:
    """Convert one <PubmedArticle> into a validated PaperRecord (raises on bad data)."""
    citation = article.find("MedlineCitation")
    if citation is None:
        raise ValueError("record has no <MedlineCitation>")
    pmid = _text(citation.find("PMID"))
    if not pmid:
        raise ValueError("record has no <PMID>")
    info = citation.find("Article")
    if info is None:
        raise ValueError("record has no <Article>")
    journal = info.find("Journal")
    published = _publication_date(info)
    if published is None:
        raise ValueError("published: no usable publication date")

    venue = _text(journal.find("Title")) if journal is not None else ""
    venue = venue or (_text(journal.find("ISOAbbreviation")) if journal is not None else "")
    return PaperRecord.model_validate(
        {
            "source": "pubmed",
            "external_id": pmid,
            "title": _text(info.find("ArticleTitle")) or _text(info.find("VernacularTitle")),
            "authors": _authors(info),
            "abstract": _abstract(info),
            "published": published,
            "updated": _revised_date(citation, pmid),
            "doi": _doi(article, info),
            "venue": venue or None,
            "journal_ref": _journal_ref(info, published),
            "categories": _categories(citation),
            "fetched_at": fetched_at,
            # url: left out on purpose; PaperRecord uses https://pubmed.ncbi.nlm.nih.gov/<pmid>/
            # peer_reviewed: left out on purpose; PaperRecord applies the Task 1 rule (True).
            # pdf_url: PubMed itself has no PDF link.
        }
    )


_UNSAFE_XML = "Refusing XML with an ENTITY declaration or inline DTD"


def _parse_xml(body: bytes | str) -> ET.Element:
    """Parse XML safely: refuse ENTITY declarations and inline DTD blocks.

    A plain `<!DOCTYPE ... "https://dtd.nlm.nih.gov/...">` line is allowed because
    real efetch output always has one; Python's parser never downloads that DTD.

    Two layers: a quick byte search, then `_refuse_unsafe_declarations`, which asks
    the XML parser itself and so also catches UTF-16 or other encodings.
    """
    raw = body.encode("utf-8") if isinstance(body, str) else body
    if not raw or not raw.strip():
        raise PubMedParseError("PubMed returned an empty response")
    if _ENTITY.search(raw) or _INLINE_DTD.search(raw):
        raise PubMedParseError(_UNSAFE_XML)
    _refuse_unsafe_declarations(raw)
    try:
        return ET.fromstring(raw)
    except (ET.ParseError, RecursionError) as exc:
        raise PubMedParseError(f"PubMed response is not valid XML: {exc}") from exc


def _refuse_unsafe_declarations(raw: bytes) -> None:
    """Pre-parse with expat and stop at any entity declaration or inline DTD.

    expat detects the document's encoding (BOM / XML declaration) itself, so this
    check does not depend on the text being UTF-8. Raises PubMedParseError.
    """

    def refuse(*_args: object) -> None:
        raise PubMedParseError(_UNSAFE_XML)

    def check_doctype(_name, _system_id, _public_id, has_internal_subset) -> None:
        if has_internal_subset:
            raise PubMedParseError(_UNSAFE_XML)

    scanner = expat.ParserCreate()
    scanner.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    scanner.StartDoctypeDeclHandler = check_doctype
    scanner.EntityDeclHandler = refuse
    scanner.UnparsedEntityDeclHandler = refuse
    try:
        scanner.Parse(raw, True)
    except expat.ExpatError as exc:
        raise PubMedParseError(f"PubMed response is not valid XML: {exc}") from exc


def _xml_error_message(root: ET.Element) -> str:
    """Text of an <ERROR> element in an E-utilities XML reply, or ""."""
    error = root if root.tag == "ERROR" else root.find(".//ERROR")
    return _text(error)


def _text(element: ET.Element | None) -> str:
    """All text inside an element, including inline markup like <i> or <sup>."""
    if element is None:
        return ""
    return normalize_whitespace("".join(element.itertext()))


def _authors(info: ET.Element) -> list[str]:
    """Author names in order: "ForeName LastName", a group name, or "Initials LastName"."""
    names: list[str] = []
    for author in info.findall("AuthorList/Author"):
        if author.get("ValidYN", "Y") == "N":
            continue  # NLM marks erroneous author entries this way
        collective = _text(author.find("CollectiveName"))
        last = _text(author.find("LastName"))
        first = _text(author.find("ForeName")) or _text(author.find("Initials"))
        suffix = _text(author.find("Suffix"))
        name = collective or " ".join(part for part in (first, last, suffix) if part)
        if name:
            names.append(name)
    return names


def _abstract(info: ET.Element) -> str:
    """Abstract text; labelled sections become "LABEL: text" in their original order."""
    parts: list[str] = []
    for section in info.findall("Abstract/AbstractText"):
        text = _text(section)
        if not text:
            continue
        label = (section.get("Label") or "").strip()
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def _doi(article: ET.Element, info: ET.Element) -> str | None:
    """DOI of this article only (never one from the reference list)."""
    for location in info.findall("ELocationID"):
        if location.get("EIdType") == "doi" and location.get("ValidYN", "Y") != "N":
            doi = _text(location)
            if doi:
                return doi
    for article_id in article.findall("PubmedData/ArticleIdList/ArticleId"):
        if article_id.get("IdType") == "doi":
            doi = _text(article_id)
            if doi:
                return doi
    return None


def _categories(citation: ET.Element) -> list[str]:
    """MeSH descriptor names, then author keywords; in order, without repeats."""
    terms = [_text(d) for d in citation.findall("MeshHeadingList/MeshHeading/DescriptorName")]
    terms += [_text(k) for k in citation.findall("KeywordList/Keyword")]
    seen: list[str] = []
    for term in terms:
        if term and term not in seen:
            seen.append(term)
    return seen


def _journal_ref(info: ET.Element, published: str) -> str | None:
    """Short NLM-style citation, e.g. "J Sleep Res. 2024;33(3):e14012"."""
    journal = info.find("Journal")
    if journal is None:
        return None
    name = _text(journal.find("ISOAbbreviation")) or _text(journal.find("Title"))
    if not name:
        return None
    volume = _text(journal.find("JournalIssue/Volume"))
    issue = _text(journal.find("JournalIssue/Issue"))
    pages = _text(info.find("Pagination/MedlinePgn"))
    ref = f"{name}. {published[:4]}"
    if volume or issue:
        ref += f";{volume}" + (f"({issue})" if issue else "")
    if pages:
        ref += f":{pages}"
    return ref


def _publication_date(info: ET.Element) -> str | None:
    """Journal issue date (YYYY, YYYY-MM or YYYY-MM-DD); else the electronic date."""
    pub_date = info.find("Journal/JournalIssue/PubDate")
    if pub_date is not None:
        year = _text(pub_date.find("Year"))
        if year:
            return _partial_date(year, _text(pub_date.find("Month")), _text(pub_date.find("Day")))
        medline = _text(pub_date.find("MedlineDate"))  # e.g. "2023 Nov-Dec", "2021-2022"
        found = _YEAR.search(medline)
        if found:
            month = _MEDLINE_MONTH.match(medline)
            return _partial_date(found.group(1), month.group(1) if month else "", "")
    for electronic in info.findall("ArticleDate"):
        year = _text(electronic.find("Year"))
        if year:
            return _partial_date(
                year, _text(electronic.find("Month")), _text(electronic.find("Day"))
            )
    return None


def _revised_date(citation: ET.Element, pmid: str) -> str | None:
    """<DateRevised> as YYYY-MM-DD; a bad one is dropped with a warning, not the paper."""
    revised = citation.find("DateRevised")
    if revised is None:
        return None
    year, month, day = (_text(revised.find(tag)) for tag in ("Year", "Month", "Day"))
    value = _partial_date(year, month, day)
    if value is None or len(value) != 10:
        logger.warning("PubMed record %s: ignoring updated (bad DateRevised)", pmid)
        return None
    return value


def _partial_date(year: str, month: str, day: str) -> str | None:
    """Most precise real date from parts: YYYY-MM-DD, else YYYY-MM, else YYYY."""
    if not (year.isascii() and year.isdigit() and len(year) == 4):
        return None
    month_number = _month_number(month)
    if month_number is None:
        return year
    day_number = int(day) if day.isascii() and day.isdigit() else None
    if day_number is not None:
        try:
            return date(int(year), month_number, day_number).isoformat()
        except ValueError:
            pass
    return f"{year}-{month_number:02d}"


def _month_number(month: str) -> int | None:
    text = month.strip().lower()
    if text.isascii() and text.isdigit():
        number = int(text)
        return number if 1 <= number <= 12 else None
    return _MONTHS.get(text[:3]) if len(text) >= 3 else None


def _int_or_none(value: object) -> int | None:
    """ASCII digits only: `str.isdigit()` alone also accepts e.g. "²", which int() rejects."""
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return None


def _short_reason(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "record"
        return f"{where}: {first.get('msg', 'invalid')}"
    return str(exc)
