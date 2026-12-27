"""Tests for the ArXiv client (Module 2, Task 3).

No test touches the network: HTTP goes through a fake opener, and waiting goes
through a fake clock and sleep (one thread test uses a real 0.2 s delay).
The main feed is a saved, synthetic fixture.
"""

import http.client
import io
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path

import pytest

from ingestion import arxiv_client
from ingestion.arxiv_client import (
    MAX_RESULTS_LIMIT,
    ArxivAPIError,
    ArxivClient,
    ArxivClientError,
    ArxivConnectionError,
    ArxivHTTPError,
    ArxivParseError,
    ArxivTimeoutError,
    parse_feed,
)
from ingestion.models import PaperRecord

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "ingestion" / "arxiv_query.xml"
FIXED_NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)

EMPTY_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query: search_query=all:nothingmatches</title>
  <id>http://arxiv.org/api/empty</id>
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">0</opensearch:totalResults>
</feed>"""

ERROR_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">1</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234.1</id>
    <title>Error</title>
    <summary>incorrect id format for 1234.1</summary>
    <author><name>arXiv api core</name></author>
  </entry>
</feed>"""


def fixture_bytes() -> bytes:
    return FIXTURE.read_bytes()


def entry_feed(entry_xml: str) -> bytes:
    """A feed holding one or more hand-written <entry> elements."""
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom">' + entry_xml + "</feed>"
    ).encode()


GOOD_ENTRY = """<entry>
  <id>http://arxiv.org/abs/2612.00001v1</id>
  <published>2026-12-01T00:00:00Z</published>
  <title>A valid entry</title>
  <author><name>Gail Valid</name></author>
</entry>"""


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._body.close()


class FakeOpener:
    """Stands in for urllib.request.urlopen; returns or raises what it was given."""

    def __init__(self, *outcomes: bytes | BaseException) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[tuple[object, float]] = []

    def __call__(self, request, timeout):
        self.requests.append((request, timeout))
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return FakeResponse(outcome)

    def query(self, n: int = -1) -> dict[str, list[str]]:
        url = self.requests[n][0].full_url
        return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(*outcomes, **kwargs) -> tuple[ArxivClient, FakeOpener, FakeTime]:
    opener = FakeOpener(*(outcomes or (fixture_bytes(),)))
    fake_time = FakeTime()
    client = ArxivClient(
        opener=opener,
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        now=lambda: FIXED_NOW,
        **kwargs,
    )
    return client, opener, fake_time


# ---- parsing the saved fixture --------------------------------------------------------------


def test_fixture_parses_into_three_valid_papers():
    result = parse_feed(fixture_bytes(), fetched_at="2026-12-27T12:00:00Z")
    assert len(result.papers) == 3
    assert result.skipped == ()
    assert result.total_results == 57
    assert all(isinstance(p, PaperRecord) for p in result.papers)


def test_new_style_entry_keeps_every_field():
    paper = parse_feed(fixture_bytes(), fetched_at="2026-12-27T12:00:00Z").papers[0]
    assert paper.paper_id == "arxiv:2610.01234"
    assert paper.external_id == "2610.01234"
    assert paper.version == 2
    assert paper.title == "Graph Neural Networks for Protein Folding: A Benchmark Study"
    assert paper.authors == ("Ada Example", "Björn Sample", "Chen Placeholder")
    assert paper.abstract == (
        "We study protein folding with message-passing graph neural networks. "
        "We compare five architectures on a shared benchmark & report "
        "accuracy with 95% confidence intervals."
    )
    assert paper.categories == ("cs.LG", "q-bio.BM", "stat.ML")
    assert paper.published == "2026-10-03"
    assert paper.updated == "2026-10-20"
    assert paper.doi == "10.0000/fixture.2026.001"
    assert paper.journal_ref == "Journal of Example Biology 12 (2026) 34-56"
    assert paper.pdf_url == "http://arxiv.org/pdf/2610.01234v2"
    assert paper.url == "https://arxiv.org/abs/2610.01234"
    assert paper.venue is None
    assert paper.fetched_at == "2026-12-27T12:00:00Z"


def test_peer_review_rule_follows_journal_ref():
    first, old_style, preprint = parse_feed(fixture_bytes()).papers
    assert first.peer_reviewed is True  # has a journal_ref
    assert old_style.peer_reviewed is False
    assert preprint.peer_reviewed is False
    assert preprint.journal_ref is None and preprint.doi is None


def test_old_style_id_and_version():
    paper = parse_feed(fixture_bytes()).papers[1]
    assert paper.paper_id == "arxiv:hep-th/9901001"
    assert paper.version == 3
    assert paper.published == "1999-01-04"
    assert paper.pdf_url == "http://arxiv.org/pdf/hep-th/9901001v3"


def test_papers_keep_feed_order():
    ids = [p.paper_id for p in parse_feed(fixture_bytes()).papers]
    assert ids == ["arxiv:2610.01234", "arxiv:hep-th/9901001", "arxiv:2611.00042"]


def test_parsed_papers_survive_a_json_round_trip():
    for paper in parse_feed(fixture_bytes()).papers:
        assert PaperRecord.model_validate_json(paper.model_dump_json()) == paper


def test_repeated_categories_are_kept_once_in_order():
    feed = entry_feed(
        GOOD_ENTRY.replace(
            "</entry>",
            '<category term="cs.AI"/><category term="cs.LG"/><category term="cs.AI"/></entry>',
        )
    )
    assert parse_feed(feed).papers[0].categories == ("cs.AI", "cs.LG")


def test_entry_without_optional_fields():
    paper = parse_feed(entry_feed(GOOD_ENTRY)).papers[0]
    assert paper.updated is None
    assert paper.pdf_url is None
    assert paper.doi is None
    assert paper.abstract == ""
    assert paper.categories == ()
    assert paper.peer_reviewed is False


def test_blank_journal_ref_is_not_peer_reviewed():
    feed = entry_feed(
        GOOD_ENTRY.replace("</entry>", "<arxiv:journal_ref>   </arxiv:journal_ref></entry>")
    )
    paper = parse_feed(feed).papers[0]
    assert paper.journal_ref is None
    assert paper.peer_reviewed is False


def test_str_input_is_accepted():
    assert len(parse_feed(fixture_bytes().decode("utf-8")).papers) == 3


# ---- empty results, bad entries, bad XML ---------------------------------------------------


def test_empty_results_are_not_an_error():
    result = parse_feed(EMPTY_FEED)
    assert result.papers == ()
    assert result.skipped == ()
    assert result.total_results == 0


def test_bad_entries_are_skipped_with_a_reason():
    bad_id = GOOD_ENTRY.replace("2612.00001v1", "not-an-id")
    no_title = GOOD_ENTRY.replace("<title>A valid entry</title>", "")
    bad_date = GOOD_ENTRY.replace("2026-12-01T00:00:00Z", "yesterday")
    no_date = GOOD_ENTRY.replace("<published>2026-12-01T00:00:00Z</published>", "")
    result = parse_feed(entry_feed(bad_id + GOOD_ENTRY + no_title + bad_date + no_date))
    assert [p.paper_id for p in result.papers] == ["arxiv:2612.00001"]
    assert len(result.skipped) == 4
    reasons = [s.reason for s in result.skipped]
    assert "Not a valid ArXiv id" in reasons[0]
    assert "title" in reasons[1]
    assert "published is not an ISO date-time" in reasons[2]
    assert "published" in reasons[3]
    assert result.skipped[0].entry_id == "http://arxiv.org/abs/not-an-id"


def test_entry_without_id_is_skipped():
    result = parse_feed(entry_feed(GOOD_ENTRY.replace("<id>", "<x>").replace("</id>", "</x>")))
    assert result.papers == ()
    assert result.skipped[0].reason == "entry has no <id>"


def test_skipped_entries_are_logged(caplog):
    with caplog.at_level("WARNING", logger="ingestion.arxiv_client"):
        parse_feed(entry_feed(GOOD_ENTRY.replace("2612.00001v1", "bad")))
    assert "Skipping ArXiv entry" in caplog.text


def test_api_error_entry_raises():
    with pytest.raises(ArxivAPIError, match="incorrect id format for 1234.1"):
        parse_feed(ERROR_FEED)


@pytest.mark.parametrize(
    "body",
    [b"", b"   ", b"<feed><entry>", b"not xml at all", b"<feed xmlns='x'></fee>"],
)
def test_malformed_xml_raises_parse_error(body):
    with pytest.raises(ArxivParseError):
        parse_feed(body)


def test_non_atom_root_is_refused():
    with pytest.raises(ArxivParseError, match="Atom <feed>"):
        parse_feed(b"<html><body>Service unavailable</body></html>")


@pytest.mark.parametrize(
    "body",
    [
        b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]><feed>&lol;</feed>',
        b'<!DOCTYPE feed SYSTEM "file:///etc/passwd"><feed/>',
        b"<!entity x 'y'><feed/>",
    ],
)
def test_dtd_and_entities_are_refused(body):
    with pytest.raises(ArxivParseError, match="DOCTYPE or ENTITY"):
        parse_feed(body)


# ---- search requests ------------------------------------------------------------------------


def test_search_builds_the_expected_request():
    client, opener, _ = make_client(max_results=25)
    result = client.search("  all:protein folding  ", sort_by="submittedDate")
    request, timeout = opener.requests[0]
    assert request.full_url.startswith("https://export.arxiv.org/api/query?")
    assert opener.query() == {
        "search_query": ["all:protein folding"],
        "start": ["0"],
        "max_results": ["25"],
        "sortBy": ["submittedDate"],
        "sortOrder": ["descending"],
    }
    assert timeout == 30.0
    assert request.get_header("User-agent") == arxiv_client.USER_AGENT
    assert result.url == request.full_url
    assert len(result.papers) == 3


def test_search_sets_fetched_at_from_the_clock():
    client, _, _ = make_client()
    papers = client.search("all:x").papers
    assert {p.fetched_at for p in papers} == {"2026-12-27T12:00:00Z"}


def test_per_call_limit_and_start_override_the_default():
    client, opener, _ = make_client(max_results=5)
    result = client.search("all:x", max_results=100, start=200, sort_order="ascending")
    assert opener.query()["max_results"] == ["100"]
    assert opener.query()["start"] == ["200"]
    assert opener.query()["sortOrder"] == ["ascending"]
    assert result.start == 200


def test_special_characters_in_query_are_encoded():
    client, opener, _ = make_client()
    client.search('ti:"graph & protein" AND au:Müller')
    assert opener.query()["search_query"] == ['ti:"graph & protein" AND au:Müller']


def test_fetch_by_ids_uses_id_list():
    client, opener, _ = make_client()
    client.fetch_by_ids(["2610.01234v2", " hep-th/9901001 ", ""])
    assert opener.query()["id_list"] == ["2610.01234v2,hep-th/9901001"]
    assert opener.query()["max_results"] == ["2"]
    assert "search_query" not in opener.query()


def test_empty_search_returns_no_papers():
    client, _, _ = make_client(EMPTY_FEED)
    result = client.search("all:nothingmatches")
    assert result.papers == () and result.total_results == 0


@pytest.mark.parametrize("query", ["", "   ", None, 42])
def test_bad_query_is_refused_before_any_request(query):
    client, opener, _ = make_client()
    with pytest.raises(ValueError, match="query"):
        client.search(query)
    assert opener.requests == []


@pytest.mark.parametrize("limit", [0, -1, MAX_RESULTS_LIMIT + 1, 2.5, True, "10"])
def test_bad_result_limits_are_refused(limit):
    client, opener, _ = make_client()
    with pytest.raises(ValueError, match="max_results"):
        client.search("all:x", max_results=limit)
    with pytest.raises(ValueError, match="max_results"):
        ArxivClient(max_results=limit)
    assert opener.requests == []


@pytest.mark.parametrize("start", [-1, 1.5, True, "0"])
def test_bad_start_is_refused(start):
    client, _, _ = make_client()
    with pytest.raises(ValueError, match="start"):
        client.search("all:x", start=start)


def test_limit_boundaries_are_accepted():
    client, opener, _ = make_client()
    client.search("all:x", max_results=1)
    client.search("all:x", max_results=MAX_RESULTS_LIMIT)
    assert opener.query(0)["max_results"] == ["1"]
    assert opener.query(1)["max_results"] == [str(MAX_RESULTS_LIMIT)]


def test_fetch_by_ids_needs_at_least_one_id():
    client, _, _ = make_client()
    with pytest.raises(ValueError, match="at least one id"):
        client.fetch_by_ids(["", "  "])


@pytest.mark.parametrize(
    ("kwargs", "word"), [({"request_delay": -1}, "request_delay"), ({"timeout": 0}, "timeout")]
)
def test_bad_client_settings_are_refused(kwargs, word):
    with pytest.raises(ValueError, match=word):
        ArxivClient(**kwargs)


# ---- rate limiting --------------------------------------------------------------------------


def test_first_request_does_not_wait():
    client, _, fake_time = make_client()
    client.search("all:x")
    assert fake_time.sleeps == []


def test_back_to_back_requests_wait_for_the_delay():
    client, _, fake_time = make_client(request_delay=3.0)
    client.search("all:x")
    client.search("all:y")
    client.search("all:z")
    assert fake_time.sleeps == [3.0, 3.0]


def test_only_the_remaining_delay_is_waited():
    client, _, fake_time = make_client(request_delay=3.0)
    client.search("all:x")
    fake_time.now += 1.25  # caller did other work for 1.25 s
    client.search("all:y")
    assert fake_time.sleeps == [pytest.approx(1.75)]


def test_no_wait_after_the_delay_has_passed():
    client, _, fake_time = make_client(request_delay=3.0)
    client.search("all:x")
    fake_time.now += 10
    client.search("all:y")
    assert fake_time.sleeps == []


def test_zero_delay_never_waits():
    client, _, fake_time = make_client(request_delay=0)
    for _ in range(3):
        client.search("all:x")
    assert fake_time.sleeps == []


def test_failed_requests_still_count_for_the_delay():
    client, _, fake_time = make_client(urllib.error.URLError("down"), fixture_bytes())
    with pytest.raises(ArxivConnectionError):
        client.search("all:x")
    client.search("all:x")
    assert fake_time.sleeps == [3.0]


# ---- HTTP and network errors ----------------------------------------------------------------


def http_error(code: int, reason: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://export.arxiv.org", code, reason, Message(), None)


@pytest.mark.parametrize(
    ("code", "reason"), [(400, "Bad Request"), (429, "Too Many"), (503, "Service Unavailable")]
)
def test_http_errors_raise_with_status(code, reason):
    client, _, _ = make_client(http_error(code, reason))
    with pytest.raises(ArxivHTTPError, match=f"HTTP {code}") as info:
        client.search("all:x")
    assert info.value.status == code
    assert info.value.url.startswith("https://export.arxiv.org/api/query?")


@pytest.mark.parametrize(
    "error",
    [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))],
)
def test_timeouts_raise_timeout_error(error):
    client, _, _ = make_client(error, timeout=7.5)
    with pytest.raises(ArxivTimeoutError, match="7.5s"):
        client.search("all:x")


@pytest.mark.parametrize(
    "error",
    [urllib.error.URLError("Name or service not known"), ConnectionResetError("reset")],
)
def test_connection_failures_raise_connection_error(error):
    client, _, _ = make_client(error)
    with pytest.raises(ArxivConnectionError):
        client.search("all:x")


def test_malformed_response_from_server_raises_parse_error():
    client, _, _ = make_client(b"<feed><entry>")
    with pytest.raises(ArxivParseError):
        client.search("all:x")


def test_oversized_response_is_refused(monkeypatch):
    monkeypatch.setattr(arxiv_client, "MAX_RESPONSE_BYTES", 100)
    client, _, _ = make_client(b"<feed>" + b" " * 200 + b"</feed>")
    with pytest.raises(ArxivParseError, match="larger than 100 bytes"):
        client.search("all:x")


def test_api_error_from_server_raises():
    client, _, _ = make_client(ERROR_FEED)
    with pytest.raises(ArxivAPIError):
        client.fetch_by_ids(["1234.1"])


def test_all_client_errors_share_one_base_class():
    for error in (
        ArxivHTTPError,
        ArxivTimeoutError,
        ArxivConnectionError,
        ArxivParseError,
        ArxivAPIError,
    ):
        assert issubclass(error, ArxivClientError)


def test_default_client_would_use_urllib_and_polite_defaults():
    client = ArxivClient()  # nothing is requested here
    assert client._opener is urllib.request.urlopen
    assert client.request_delay == 3.0
    assert client.base_url == "https://export.arxiv.org/api/query"


# ---- review fix 1: rate limiting across threads ---------------------------------------------


def test_concurrent_calls_respect_the_delay():
    """Real clock and real sleep (short delay): request starts must stay a delay apart."""
    delay = 0.2
    starts: list[float] = []
    record = threading.Lock()

    def opener(request, timeout):
        with record:
            starts.append(time.perf_counter())
        return FakeResponse(fixture_bytes())

    client = ArxivClient(opener=opener, request_delay=delay, clock=time.perf_counter)
    client.search("all:first")
    threads = [threading.Thread(target=client.search, args=(f"all:t{n}",)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(starts) == 5
    starts.sort()
    gaps = [later - earlier for earlier, later in zip(starts, starts[1:], strict=False)]
    # Starts are timed inside the opener, slightly after the client's own stamp, so a
    # busy machine can shorten one measured gap. Half the delay leaves room for that
    # and still catches the unlocked bug, whose gaps were about 0.001 s.
    assert min(gaps) >= delay / 2, gaps
    assert starts[-1] - starts[0] >= 4 * delay - delay / 2, gaps


def test_concurrent_calls_all_succeed():
    client, opener, _ = make_client(request_delay=0)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            assert len(client.search("all:x").papers) == 3
        except BaseException as exc:  # pragma: no cover - only on failure
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert len(opener.requests) == 8


# ---- review fix 2: HTTP error responses are read safely and closed --------------------------


class TrackedBody(io.BytesIO):
    """An HTTP error body that remembers how much was asked for."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


class UnreadableBody(io.BytesIO):
    def read(self, size: int = -1) -> bytes:
        raise ConnectionResetError("reset while reading the error body")


def http_error_with_body(code: int, reason: str, body: io.BytesIO) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://export.arxiv.org/api/query", code, reason, Message(), body
    )


def test_http_error_keeps_arxiv_message_status_and_url():
    body = TrackedBody(ERROR_FEED)
    client, _, _ = make_client(http_error_with_body(400, "Bad Request", body))
    with pytest.raises(ArxivHTTPError, match="incorrect id format for 1234.1") as info:
        client.fetch_by_ids(["1234.1"])
    assert info.value.status == 400
    assert info.value.detail == "incorrect id format for 1234.1"
    assert info.value.url.startswith("https://export.arxiv.org/api/query?")
    assert "HTTP 400 (Bad Request)" in str(info.value)
    assert body.closed


def test_http_error_body_read_is_size_limited():
    body = TrackedBody(b"x" * (arxiv_client.MAX_ERROR_BODY_BYTES * 3))
    client, _, _ = make_client(http_error_with_body(503, "Service Unavailable", body))
    with pytest.raises(ArxivHTTPError):
        client.search("all:x")
    assert body.read_sizes == [arxiv_client.MAX_ERROR_BODY_BYTES]
    assert body.closed


@pytest.mark.parametrize(
    "data",
    [b"", b"<html>Rate exceeded</html>", b"plain text, not xml", b"<feed><entry>"],
)
def test_http_error_without_arxiv_message_has_no_detail(data):
    body = TrackedBody(data)
    client, _, _ = make_client(http_error_with_body(429, "Too Many Requests", body))
    with pytest.raises(ArxivHTTPError) as info:
        client.search("all:x")
    assert info.value.detail is None
    assert str(info.value).endswith("for " + info.value.url)
    assert body.closed


def test_unreadable_http_error_body_still_reports_status_and_closes():
    body = UnreadableBody(b"")
    client, _, _ = make_client(http_error_with_body(500, "Internal Server Error", body))
    with pytest.raises(ArxivHTTPError) as info:
        client.search("all:x")
    assert info.value.status == 500
    assert info.value.detail is None
    assert body.closed


def test_http_error_with_unsafe_xml_body_is_not_parsed():
    body = TrackedBody(b'<!DOCTYPE x [<!ENTITY a "b">]><feed>&a;</feed>')
    client, _, _ = make_client(http_error_with_body(400, "Bad Request", body))
    with pytest.raises(ArxivHTTPError) as info:
        client.search("all:x")
    assert info.value.detail is None
    assert body.closed


# ---- review fix 3: every failure is an ArxivClientError -------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"partial"),
        http.client.BadStatusLine("garbage"),
        http.client.RemoteDisconnected("closed"),
    ],
)
def test_broken_http_responses_raise_connection_error(error):
    client, _, _ = make_client(error)
    with pytest.raises(ArxivConnectionError):
        client.search("all:x")


def test_incomplete_read_while_reading_body_is_wrapped():
    class BrokenResponse(FakeResponse):
        def read(self, size: int = -1) -> bytes:
            raise http.client.IncompleteRead(b"<feed>")

    def opener(request, timeout):
        return BrokenResponse(b"")

    client = ArxivClient(opener=opener, request_delay=0)
    with pytest.raises(ArxivConnectionError, match="IncompleteRead"):
        client.search("all:x")


@pytest.mark.parametrize("total", ["\u00b2", "\u0663", "\uff15\uff17", "-1", "5.0", ""])
def test_non_ascii_or_non_integer_total_results_become_none(total):
    body = fixture_bytes().replace(b">57<", f">{total}<".encode())
    result = parse_feed(body)
    assert result.total_results is None
    assert len(result.papers) == 3


# ---- review fix 4: a bad optional <updated> date keeps the paper ----------------------------


@pytest.mark.parametrize("updated", ["n/a", "2026-13-40T00:00:00Z", "yesterday"])
def test_invalid_updated_date_keeps_paper_without_it(updated, caplog):
    body = fixture_bytes().replace(b"2026-10-20T17:30:00Z", updated.encode())
    with caplog.at_level("WARNING", logger="ingestion.arxiv_client"):
        result = parse_feed(body)
    assert len(result.papers) == 3
    assert result.skipped == ()
    paper = result.papers[0]
    assert paper.paper_id == "arxiv:2610.01234"
    assert paper.updated is None
    assert paper.published == "2026-10-03"
    assert "ignoring updated" in caplog.text


def test_missing_updated_date_is_simply_none():
    result = parse_feed(entry_feed(GOOD_ENTRY))
    assert result.papers[0].updated is None
    assert result.skipped == ()


@pytest.mark.parametrize(
    "published_xml",
    ["<published>n/a</published>", "<published></published>", ""],
)
def test_invalid_or_missing_published_date_still_skips_the_entry(published_xml):
    entry = GOOD_ENTRY.replace("<published>2026-12-01T00:00:00Z</published>", published_xml)
    result = parse_feed(entry_feed(entry + GOOD_ENTRY.replace("2612.00001", "2612.00002")))
    assert [p.paper_id for p in result.papers] == ["arxiv:2612.00002"]
    assert len(result.skipped) == 1
    assert "published" in result.skipped[0].reason


# ---- review fix: DOCTYPE / ENTITY refused whatever the encoding -----------------------------

UTF16_UNSAFE = [
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x [<!ENTITY a "EXPANDED">]>'
    '<feed xmlns="http://www.w3.org/2005/Atom"><title>&a;</title></feed>',
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE feed SYSTEM "file:///x.dtd">'
    '<feed xmlns="http://www.w3.org/2005/Atom"/>',
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE feed>'
    '<feed xmlns="http://www.w3.org/2005/Atom"/>',
]


@pytest.mark.parametrize("text", UTF16_UNSAFE)
@pytest.mark.parametrize("codec", ["utf-16", "utf-16-le", "utf-16-be"])
def test_utf16_doctype_and_entities_are_refused(text, codec):
    body = text.encode(codec) if codec == "utf-16" else ("\ufeff" + text).encode(codec)
    assert b"<!DOCTYPE" not in body.upper() and b"<!ENTITY" not in body.upper()
    with pytest.raises(ArxivParseError, match="DOCTYPE or ENTITY"):
        parse_feed(body)


def test_utf16_unsafe_body_from_server_is_refused():
    client, _, _ = make_client(UTF16_UNSAFE[0].encode("utf-16"))
    with pytest.raises(ArxivParseError, match="DOCTYPE or ENTITY"):
        client.search("all:x")


def test_utf16_unsafe_http_error_body_gives_no_detail():
    body = UTF16_UNSAFE[0].replace(
        "<title>&a;</title>",
        "<entry><id>http://arxiv.org/api/errors#x</id><summary>&a;</summary></entry>",
    )
    error = http_error_with_body(400, "Bad Request", TrackedBody(body.encode("utf-16")))
    client, _, _ = make_client(error)
    with pytest.raises(ArxivHTTPError) as info:
        client.search("all:x")
    assert info.value.detail is None
    assert "EXPANDED" not in str(info.value)


def test_utf16_encoded_legitimate_feed_still_parses():
    text = fixture_bytes().decode("utf-8").replace('encoding="UTF-8"', 'encoding="UTF-16"')
    result = parse_feed(text.encode("utf-16"))
    assert [p.paper_id for p in result.papers] == [
        "arxiv:2610.01234",
        "arxiv:hep-th/9901001",
        "arxiv:2611.00042",
    ]
    assert result.papers == parse_feed(fixture_bytes()).papers


def test_parser_level_check_refuses_even_without_the_byte_check():
    for raw in (
        b'<!DOCTYPE x [<!ENTITY a "b">]><feed>&a;</feed>',
        b"<!DOCTYPE feed><feed/>",
    ):
        with pytest.raises(ArxivParseError, match="DOCTYPE or ENTITY"):
            arxiv_client._refuse_unsafe_declarations(raw)
    arxiv_client._refuse_unsafe_declarations(fixture_bytes())  # real feed: allowed
