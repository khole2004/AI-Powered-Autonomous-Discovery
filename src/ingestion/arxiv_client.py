"""Module 2 ArXiv client: searches the public ArXiv API and returns `PaperRecord`s.

Uses only the standard library (`urllib` for HTTP, `xml.etree` for the Atom feed).

    client = ArxivClient()
    result = client.search("all:protein folding", max_results=20)
    for paper in result.papers:          # validated PaperRecord objects
        print(paper.paper_id, paper.title)

What it keeps from each ArXiv entry: the id and version, title, authors (in order),
abstract, categories (in order), published and updated dates, DOI, journal
reference and PDF link. `peer_reviewed` comes from the Task 1 rule: true only
when the entry has a journal reference.

Errors are raised as subclasses of `ArxivClientError`:
`ArxivHTTPError`, `ArxivTimeoutError`, `ArxivConnectionError`,
`ArxivParseError` (bad or unsafe XML) and `ArxivAPIError` (ArXiv answered with an
error message). No results is not an error: `result.papers` is empty.

ArXiv asks API users to wait about 3 seconds between requests, so the client
waits `request_delay` seconds (default 3.0) between the starts of its own
requests. This also holds when one client is shared by several threads: they
take turns. The client never retries; retrying is the caller's decision.
"""

import http.client
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from xml.parsers import expat

from pydantic import ValidationError

from ingestion.models import PaperRecord, normalize_whitespace

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://export.arxiv.org/api/query"
DEFAULT_REQUEST_DELAY = 3.0  # seconds between requests, as ArXiv asks
DEFAULT_TIMEOUT = 30.0  # seconds to wait for a response
DEFAULT_MAX_RESULTS = 10
MAX_RESULTS_LIMIT = 2000  # most results ArXiv returns for one request
MAX_RESPONSE_BYTES = 20 * 1024 * 1024  # refuse anything larger than 20 MB
MAX_ERROR_BODY_BYTES = 64 * 1024  # read at most 64 KB of an HTTP error response
USER_AGENT = "autonomous-scientific-discovery/0.1 (research prototype; Python urllib)"

SortBy = Literal["relevance", "lastUpdatedDate", "submittedDate"]
SortOrder = Literal["ascending", "descending"]

_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
_API_ERROR_ID = "arxiv.org/api/errors"


class ArxivClientError(Exception):
    """Any problem getting or reading results from ArXiv."""


class ArxivHTTPError(ArxivClientError):
    """ArXiv answered with an HTTP error status (e.g. 400, 429, 503).

    `detail` is ArXiv's own error message when the response carried one
    (for example "incorrect id format for 1234.1"), otherwise None.
    """

    def __init__(self, status: int, reason: str, url: str, detail: str | None = None) -> None:
        message = f"ArXiv returned HTTP {status} ({reason}) for {url}"
        super().__init__(f"{message}: {detail}" if detail else message)
        self.status = status
        self.url = url
        self.detail = detail


class ArxivTimeoutError(ArxivClientError):
    """ArXiv did not answer within the timeout."""


class ArxivConnectionError(ArxivClientError):
    """ArXiv could not be reached (no network, DNS failure, refused connection)."""


class ArxivParseError(ArxivClientError):
    """The response was not a readable, safe ArXiv Atom feed."""


class ArxivAPIError(ArxivClientError):
    """ArXiv answered with an error entry instead of results (e.g. a bad id)."""


@dataclass(frozen=True)
class SkippedEntry:
    """A feed entry that could not be turned into a valid PaperRecord, and why."""

    entry_id: str
    reason: str


@dataclass(frozen=True)
class ArxivSearchResult:
    """One page of ArXiv results."""

    papers: tuple[PaperRecord, ...]
    skipped: tuple[SkippedEntry, ...]
    total_results: int | None  # how many matches ArXiv has in total (all pages)
    start: int
    url: str  # the request URL, useful for logs


# A function with urllib.request.urlopen's shape; tests pass a fake one.
Opener = Callable[..., Any]


class ArxivClient:
    """Small, polite client for the ArXiv query API.

    `opener`, `sleep` and `clock` exist so tests can run without the network or
    real waiting; normal callers leave them alone.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        request_delay: float = DEFAULT_REQUEST_DELAY,
        timeout: float = DEFAULT_TIMEOUT,
        max_results: int = DEFAULT_MAX_RESULTS,
        opener: Opener | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        if request_delay < 0:
            raise ValueError(f"request_delay must be >= 0, got {request_delay}")
        if timeout <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout}")
        _check_max_results(max_results)
        self.base_url = base_url
        self.request_delay = request_delay
        self.timeout = timeout
        self.max_results = max_results
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._clock = clock
        self._now = now or (lambda: datetime.now(UTC))
        self._last_request: float | None = None
        self._turn_lock = threading.Lock()  # one thread schedules (and waits) at a time

    # ---- public API ---------------------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
        start: int = 0,
        sort_by: SortBy = "relevance",
        sort_order: SortOrder = "descending",
    ) -> ArxivSearchResult:
        """Run an ArXiv search, e.g. `all:"protein folding"` or `cat:cs.LG AND ti:graph`.

        The query uses ArXiv's own syntax (field prefixes ti:, au:, abs:, cat:, all:).
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        params = {"search_query": query.strip(), **self._page(max_results, start)}
        params.update(sortBy=sort_by, sortOrder=sort_order)
        return self._run(params, start)

    def fetch_by_ids(self, arxiv_ids: Iterable[str]) -> ArxivSearchResult:
        """Fetch specific papers by ArXiv id (with or without version)."""
        ids = [i.strip() for i in arxiv_ids if isinstance(i, str) and i.strip()]
        if not ids:
            raise ValueError("arxiv_ids must contain at least one id")
        _check_max_results(len(ids))
        params = {"id_list": ",".join(ids), "start": 0, "max_results": len(ids)}
        return self._run(params, 0)

    # ---- request ------------------------------------------------------------------------------

    def _page(self, max_results: int | None, start: int) -> dict[str, int]:
        limit = self.max_results if max_results is None else max_results
        _check_max_results(limit)
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(f"start must be an int >= 0, got {start!r}")
        return {"start": start, "max_results": limit}

    def _run(self, params: dict[str, Any], start: int) -> ArxivSearchResult:
        url = f"{self.base_url}?{urllib.parse.urlencode(params)}"
        body = self._get(url)
        fetched_at = self._now().strftime("%Y-%m-%dT%H:%M:%SZ")
        return parse_feed(body, url=url, start=start, fetched_at=fetched_at)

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

    def _get(self, url: str) -> bytes:
        self._wait_for_turn()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        logger.info("ArXiv request: %s", url)
        try:
            with self._opener(request, timeout=self.timeout) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            raise ArxivHTTPError(exc.code, str(exc.reason), url, detail) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ArxivTimeoutError(f"ArXiv did not answer within {self.timeout}s") from exc
            raise ArxivConnectionError(f"Cannot reach ArXiv: {exc.reason}") from exc
        except TimeoutError as exc:
            raise ArxivTimeoutError(f"ArXiv did not answer within {self.timeout}s") from exc
        except http.client.HTTPException as exc:  # e.g. IncompleteRead, BadStatusLine
            raise ArxivConnectionError(
                f"Broken HTTP response from ArXiv: {type(exc).__name__}"
            ) from exc
        except OSError as exc:
            raise ArxivConnectionError(f"Connection to ArXiv failed: {exc}") from exc
        if len(body) > MAX_RESPONSE_BYTES:
            raise ArxivParseError(f"ArXiv response is larger than {MAX_RESPONSE_BYTES} bytes")
        return body


def _check_max_results(value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_RESULTS_LIMIT:
        raise ValueError(f"max_results must be an int from 1 to {MAX_RESULTS_LIMIT}, got {value!r}")


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str | None:
    """ArXiv's error message from an HTTP error response, if it sent one.

    Reads at most MAX_ERROR_BODY_BYTES and always closes the response. Never raises:
    a body that cannot be read or is not an ArXiv error feed just gives None.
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
    if not body:
        return None
    try:
        return _api_error_message(_parse_xml(body))
    except ArxivParseError:
        return None


# ---- parsing (no network; usable on saved responses) -------------------------------------------


def parse_feed(
    body: bytes | str, *, url: str = "", start: int = 0, fetched_at: str | None = None
) -> ArxivSearchResult:
    """Turn an ArXiv Atom response into an ArxivSearchResult.

    Raises ArxivParseError for malformed or unsafe XML and ArxivAPIError if ArXiv
    returned an error entry. An entry that cannot become a valid PaperRecord is
    skipped and listed in `result.skipped` with the reason, instead of failing the
    whole page.
    """
    root = _parse_xml(body)
    if root.tag != f"{{{_NS['atom']}}}feed":
        raise ArxivParseError(f"Expected an Atom <feed>, got <{root.tag}>")

    api_error = _api_error_message(root)
    if api_error is not None:
        raise ArxivAPIError(f"ArXiv API error: {api_error}")

    entries = root.findall("atom:entry", _NS)
    papers: list[PaperRecord] = []
    skipped: list[SkippedEntry] = []
    for entry in entries:
        entry_id = _text(entry, "atom:id")
        try:
            papers.append(entry_to_paper(entry, fetched_at=fetched_at))
        except (ValueError, ValidationError) as exc:
            reason = _short_reason(exc)
            logger.warning("Skipping ArXiv entry %s: %s", entry_id or "<no id>", reason)
            skipped.append(SkippedEntry(entry_id=entry_id, reason=reason))

    return ArxivSearchResult(
        papers=tuple(papers),
        skipped=tuple(skipped),
        total_results=_int_or_none(_text(root, "opensearch:totalResults")),
        start=start,
        url=url,
    )


def _api_error_message(root: ET.Element) -> str | None:
    """The message of ArXiv's error entry (id under arxiv.org/api/errors), or None."""
    for entry in root.findall("atom:entry", _NS):
        entry_id = _text(entry, "atom:id")
        if _API_ERROR_ID in entry_id:
            return _text(entry, "atom:summary") or entry_id
    return None


def _parse_xml(body: bytes | str) -> ET.Element:
    """Parse XML, refusing DTDs and entity declarations (ArXiv feeds never use them).

    This blocks entity-expansion ("billion laughs") and external-entity tricks
    without needing the third-party `defusedxml` package.
    """
    raw = body.encode("utf-8") if isinstance(body, str) else body
    if not raw or not raw.strip():
        raise ArxivParseError("ArXiv returned an empty response")
    upper = raw.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ArxivParseError(_UNSAFE_XML)
    _refuse_unsafe_declarations(raw)
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ArxivParseError(f"ArXiv response is not valid XML: {exc}") from exc


_UNSAFE_XML = "Refusing XML with a DOCTYPE or ENTITY declaration"


def _refuse_unsafe_declarations(raw: bytes) -> None:
    """Pre-parse with expat and stop at any DOCTYPE or entity declaration.

    The byte search above only sees ASCII-compatible text; expat detects the real
    encoding (BOM / XML declaration), so this also catches UTF-16 and similar.
    Raises ArxivParseError.
    """

    def refuse(*_args: object) -> None:
        raise ArxivParseError(_UNSAFE_XML)

    scanner = expat.ParserCreate()
    scanner.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    scanner.StartDoctypeDeclHandler = refuse
    scanner.EntityDeclHandler = refuse
    scanner.UnparsedEntityDeclHandler = refuse
    try:
        scanner.Parse(raw, True)
    except expat.ExpatError as exc:
        raise ArxivParseError(f"ArXiv response is not valid XML: {exc}") from exc


def entry_to_paper(entry: ET.Element, *, fetched_at: str | None = None) -> PaperRecord:
    """Convert one Atom <entry> into a validated PaperRecord (raises on bad data)."""
    entry_id = _text(entry, "atom:id")
    if not entry_id:
        raise ValueError("entry has no <id>")
    pdf_url = None
    for link in entry.findall("atom:link", _NS):
        if link.get("title") == "pdf" and link.get("href"):
            pdf_url = link.get("href")
            break
    return PaperRecord.model_validate(
        {
            "source": "arxiv",
            "external_id": entry_id,  # e.g. http://arxiv.org/abs/2610.01234v2
            "title": _text(entry, "atom:title"),
            "authors": [_text(a, "atom:name") for a in entry.findall("atom:author", _NS)],
            "abstract": _text(entry, "atom:summary"),
            "published": _date(_text(entry, "atom:published"), "published"),
            "updated": _optional_date(_text(entry, "atom:updated"), "updated", entry_id),
            "pdf_url": pdf_url,
            "doi": _text(entry, "arxiv:doi") or None,
            "journal_ref": _text(entry, "arxiv:journal_ref") or None,
            "categories": _categories(entry),
            "fetched_at": fetched_at,
            # url: left out on purpose; PaperRecord uses the stable https abs page.
            # peer_reviewed: left out on purpose; PaperRecord applies the Task 1 rule.
        }
    )


def _categories(entry: ET.Element) -> list[str]:
    """Category terms in feed order, without repeats."""
    seen: list[str] = []
    for category in entry.findall("atom:category", _NS):
        term = (category.get("term") or "").strip()
        if term and term not in seen:
            seen.append(term)
    return seen


def _date(text: str, field_name: str) -> str:
    """`2026-10-03T17:59:59Z` -> `2026-10-03`; empty stays empty."""
    if not text:
        return ""
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError as exc:
        raise ValueError(f"{field_name} is not an ISO date-time: {text!r}") from exc


def _optional_date(text: str, field_name: str, entry_id: str) -> str | None:
    """Like `_date`, but a bad optional date becomes None (with a warning) instead
    of costing the whole paper. Required dates (`published`) still use `_date`."""
    try:
        return _date(text, field_name) or None
    except ValueError as exc:
        logger.warning("ArXiv entry %s: ignoring %s (%s)", entry_id, field_name, exc)
        return None


def _text(element: ET.Element, path: str) -> str:
    found = element.find(path, _NS)
    if found is None or found.text is None:
        return ""
    return normalize_whitespace(found.text)


def _int_or_none(text: str) -> int | None:
    """ASCII digits only: `str.isdigit()` alone also accepts e.g. "²", which int() rejects."""
    return int(text) if text.isascii() and text.isdigit() else None


def _short_reason(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ())) or "record"
        return f"{where}: {first.get('msg', 'invalid')}"
    return str(exc)
