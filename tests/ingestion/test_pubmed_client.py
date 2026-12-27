"""Tests for the PubMed client (Module 2, Task 4).

No test touches the network: HTTP goes through a fake opener that answers esearch
and efetch from saved synthetic fixtures, and waiting goes through a fake clock and
sleep (one thread test uses a real 0.2 s delay).
"""

import http.client
import io
import json
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path

import pytest

from ingestion import pubmed_client
from ingestion.models import PaperRecord
from ingestion.pubmed_client import (
    DELAY_WITH_API_KEY,
    DELAY_WITHOUT_API_KEY,
    EFETCH_BATCH_SIZE,
    MAX_SEARCH_WINDOW,
    PubMedAPIError,
    PubMedClient,
    PubMedClientError,
    PubMedConnectionError,
    PubMedHTTPError,
    PubMedParseError,
    PubMedTimeoutError,
    parse_efetch,
    parse_esearch,
    redact_url,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ingestion"
FIXED_NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)
SECRET_KEY = "test-key-0123456789abcdef"


def esearch_bytes() -> bytes:
    return (FIXTURES / "pubmed_esearch.json").read_bytes()


def esearch_empty_bytes() -> bytes:
    return (FIXTURES / "pubmed_esearch_empty.json").read_bytes()


def efetch_bytes() -> bytes:
    return (FIXTURES / "pubmed_efetch.xml").read_bytes()


def esearch_json(ids: list[str], count: str | None = None) -> bytes:
    count = str(len(ids)) if count is None else count
    return json.dumps({"esearchresult": {"count": count, "idlist": ids}}).encode()


def article(
    pmid: str = "990000010",
    *,
    title: str = "<ArticleTitle>A valid record.</ArticleTitle>",
    pub_date: str = "<PubDate><Year>2022</Year><Month>Jul</Month><Day>04</Day></PubDate>",
    extra_article: str = "",
    extra_citation: str = "",
) -> str:
    """One hand-written <PubmedArticle>; parts can be swapped to test edge cases."""
    return (
        "<PubmedArticle><MedlineCitation>"
        f'<PMID Version="1">{pmid}</PMID>{extra_citation}'
        "<Article><Journal><JournalIssue>"
        f"{pub_date}</JournalIssue><Title>Example Journal</Title></Journal>"
        f"{title}{extra_article}</Article>"
        "</MedlineCitation></PubmedArticle>"
    )


def article_set(*records: str) -> bytes:
    return ("<PubmedArticleSet>" + "".join(records) + "</PubmedArticleSet>").encode()


# ---- fakes ----------------------------------------------------------------------------------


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
    """Stands in for urlopen. Answers each endpoint from its own queue of outcomes;
    the last outcome of a queue is reused once the others are used up."""

    def __init__(self, esearch=None, efetch=None) -> None:
        self.queues = {
            "esearch.fcgi": list(esearch if isinstance(esearch, list) else [esearch]),
            "efetch.fcgi": list(efetch if isinstance(efetch, list) else [efetch]),
        }
        self.requests: list[tuple[object, float]] = []

    def __call__(self, request, timeout):
        self.requests.append((request, timeout))
        endpoint = urllib.parse.urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        queue = self.queues[endpoint]
        outcome = queue.pop(0) if len(queue) > 1 else queue[0]
        if outcome is None:
            raise AssertionError(f"unexpected request to {endpoint}")
        if isinstance(outcome, BaseException):
            raise outcome
        return FakeResponse(outcome)

    def urls(self) -> list[str]:
        return [request.full_url for request, _ in self.requests]

    def query(self, n: int = -1) -> dict[str, list[str]]:
        return urllib.parse.parse_qs(urllib.parse.urlsplit(self.urls()[n]).query)


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_client(esearch=None, efetch=None, **kwargs):
    opener = FakeOpener(
        esearch if esearch is not None else esearch_bytes(),
        efetch if efetch is not None else efetch_bytes(),
    )
    fake_time = FakeTime()
    client = PubMedClient(
        opener=opener,
        sleep=fake_time.sleep,
        clock=fake_time.clock,
        now=lambda: FIXED_NOW,
        **kwargs,
    )
    return client, opener, fake_time


# ---- esearch parsing ------------------------------------------------------------------------


def test_esearch_fixture_gives_pmids_and_total():
    assert parse_esearch(esearch_bytes()) == (
        ["990000001", "990000002", "990000003", "990000004"],
        57,
    )


def test_esearch_empty_fixture_is_not_an_error():
    assert parse_esearch(esearch_empty_bytes()) == ([], 0)


def test_esearch_repeated_ids_are_kept_once():
    assert parse_esearch(esearch_json(["5", "6", "5"]))[0] == ["5", "6"]


@pytest.mark.parametrize("count", ["\u00b2", "\uff15", "-1", "5.0", "", None])
def test_esearch_unusable_count_becomes_none(count):
    body = json.dumps({"esearchresult": {"count": count, "idlist": []}}).encode()
    assert parse_esearch(body) == ([], None)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"error": "API key invalid"}, "API key invalid"),
        ({"esearchresult": {"ERROR": "Invalid query syntax"}}, "Invalid query syntax"),
    ],
)
def test_esearch_api_errors_raise(body, message):
    with pytest.raises(PubMedAPIError, match=message):
        parse_esearch(json.dumps(body).encode())


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"", "empty"),
        (b"   ", "empty"),
        (b"{not json", "not valid JSON"),
        (b"[1, 2]", "not a JSON object"),
        (b'{"header": {}}', "no 'esearchresult'"),
        (b'{"esearchresult": {"idlist": "990000001"}}', "not a list"),
        (b'{"esearchresult": {"idlist": ["abc"]}}', "invalid PMID"),
        (b'{"esearchresult": {"idlist": [990000001]}}', "invalid PMID"),
        (b"[" * 100_000, "not valid JSON"),
    ],
)
def test_esearch_malformed_responses_raise_parse_error(body, message):
    with pytest.raises(PubMedParseError, match=message):
        parse_esearch(body)


# ---- efetch parsing: the saved fixture ------------------------------------------------------


@pytest.fixture
def parsed():
    papers, skipped = parse_efetch(efetch_bytes(), fetched_at="2026-12-27T12:00:00Z")
    return {p.external_id: p for p in papers}, skipped


def test_fixture_gives_three_papers_and_skips_the_book(parsed):
    papers, skipped = parsed
    assert list(papers) == ["990000001", "990000002", "990000003"]
    assert [(s.pmid, s.reason) for s in skipped] == [
        ("990000004", "book and chapter records are not supported")
    ]


def test_full_record_keeps_every_field(parsed):
    paper = parsed[0]["990000001"]
    assert paper.paper_id == "pubmed:990000001"
    assert paper.version is None
    assert paper.title == "Sleep spindles and memory consolidation in a synthetic cohort."
    assert paper.authors == ("Ada B Example", "Björn Sample Jr", "Synthetic Sleep Consortium")
    assert paper.abstract == (
        "BACKGROUND: Sleep may support memory. "
        "METHODS: We followed 120 invented participants & measured recall. "
        "RESULTS: Recall improved (p < 0.05)."
    )
    assert paper.published == "2024-03-09"
    assert paper.updated == "2024-06-15"
    assert paper.doi == "10.0000/fixture.pubmed.001"
    assert paper.venue == "Journal of Example Sleep Research"
    assert paper.journal_ref == "J Ex Sleep Res. 2024;33(3):e14012"
    assert paper.categories == ("Sleep", "Memory Consolidation", "sleep spindles")
    assert paper.url == "https://pubmed.ncbi.nlm.nih.gov/990000001/"
    assert paper.pdf_url is None
    assert paper.fetched_at == "2026-12-27T12:00:00Z"


def test_every_pubmed_paper_is_peer_reviewed(parsed):
    assert all(p.peer_reviewed is True for p in parsed[0].values())


def test_reference_list_doi_is_never_used(parsed):
    dois = {p.doi for p in parsed[0].values()}
    assert "10.0000/reference.not.this.paper" not in dois


def test_invalid_author_entry_is_dropped(parsed):
    assert not any("Removed" in a for p in parsed[0].values() for a in p.authors)


def test_medline_date_and_doi_from_article_id_list(parsed):
    paper = parsed[0]["990000002"]
    assert paper.published == "2023-11"
    assert paper.doi == "10.0000/fixture.pubmed.002"
    assert paper.abstract == ""
    assert paper.authors == ("F Mock",)
    assert paper.journal_ref == "Annals of Placeholder Medicine. 2023;7:101-4"
    assert paper.categories == ()


def test_season_date_vernacular_title_and_invalid_doi(parsed):
    paper = parsed[0]["990000003"]
    assert paper.published == "2021"
    assert paper.title == "Un estudio de ejemplo sobre el sueño."
    assert paper.doi is None  # the only DOI is marked ValidYN="N"
    assert paper.updated is None
    assert paper.journal_ref == "Rev Ejemplo. 2021;12(1)"
    assert paper.venue == "Revista de Ejemplo"


def test_parsed_papers_survive_a_json_round_trip(parsed):
    for paper in parsed[0].values():
        assert PaperRecord.model_validate_json(paper.model_dump_json()) == paper


def test_str_input_is_accepted():
    papers, _ = parse_efetch(efetch_bytes().decode("utf-8"))
    assert len(papers) == 3


# ---- efetch parsing: dates, optional fields, bad records ------------------------------------


@pytest.mark.parametrize(
    ("pub_date", "expected"),
    [
        ("<PubDate><Year>2022</Year><Month>Jul</Month><Day>04</Day></PubDate>", "2022-07-04"),
        ("<PubDate><Year>2022</Year><Month>7</Month><Day>4</Day></PubDate>", "2022-07-04"),
        ("<PubDate><Year>2022</Year><Month>Sept</Month></PubDate>", "2022-09"),
        ("<PubDate><Year>2022</Year><Month>Feb</Month><Day>30</Day></PubDate>", "2022-02"),
        ("<PubDate><Year>2022</Year><Month>Foo</Month><Day>1</Day></PubDate>", "2022"),
        ("<PubDate><Year>2022</Year><Month>13</Month></PubDate>", "2022"),
        ("<PubDate><MedlineDate>2021-2022</MedlineDate></PubDate>", "2021"),
        ("<PubDate><MedlineDate>2020 Spring</MedlineDate></PubDate>", "2020"),
        ("<PubDate><MedlineDate>1998 Dec-1999 Jan</MedlineDate></PubDate>", "1998-12"),
    ],
)
def test_publication_date_forms(pub_date, expected):
    papers, skipped = parse_efetch(article_set(article(pub_date=pub_date)))
    assert skipped == []
    assert papers[0].published == expected


def test_electronic_date_is_used_when_issue_date_is_missing():
    record = article(
        pub_date="<PubDate></PubDate>",
        extra_article=(
            '<ArticleDate DateType="Electronic"><Year>2025</Year><Month>01</Month>'
            "<Day>31</Day></ArticleDate>"
        ),
    )
    assert parse_efetch(article_set(record))[0][0].published == "2025-01-31"


def test_record_without_any_date_is_skipped():
    papers, skipped = parse_efetch(article_set(article(pub_date="<PubDate></PubDate>")))
    assert papers == []
    assert skipped[0].pmid == "990000010"
    assert "published" in skipped[0].reason


@pytest.mark.parametrize(
    "revised",
    [
        "<DateRevised><Year>2024</Year><Month>02</Month><Day>30</Day></DateRevised>",
        "<DateRevised><Year>20x4</Year><Month>02</Month><Day>01</Day></DateRevised>",
        "<DateRevised><Year>2024</Year></DateRevised>",
    ],
)
def test_bad_revised_date_keeps_paper_without_it(revised, caplog):
    with caplog.at_level("WARNING", logger="ingestion.pubmed_client"):
        papers, skipped = parse_efetch(article_set(article(extra_citation=revised)))
    assert skipped == []
    assert papers[0].updated is None
    assert "ignoring updated" in caplog.text


def test_minimal_record_has_empty_optionals():
    paper = parse_efetch(article_set(article()))[0][0]
    assert paper.authors == ()
    assert paper.abstract == ""
    assert paper.doi is None
    assert paper.categories == ()
    assert paper.venue == "Example Journal"
    assert paper.journal_ref == "Example Journal. 2022"
    assert paper.peer_reviewed is True


def test_initials_are_used_when_forename_is_missing():
    record = article(
        extra_article=(
            "<AuthorList><Author><LastName>Doe</LastName><Initials>JQ</Initials></Author>"
            "<Author><LastName>Solo</LastName></Author></AuthorList>"
        )
    )
    assert parse_efetch(article_set(record))[0][0].authors == ("JQ Doe", "Solo")


def test_bad_records_are_skipped_with_reasons():
    no_title = article("990000011", title="<ArticleTitle> </ArticleTitle>")
    bad_pmid = article("abc")
    no_pmid = article("").replace('<PMID Version="1"></PMID>', "")
    no_article = (
        "<PubmedArticle><MedlineCitation><PMID>990000012</PMID></MedlineCitation></PubmedArticle>"
    )
    papers, skipped = parse_efetch(article_set(no_title, article(), bad_pmid, no_pmid, no_article))
    assert [p.external_id for p in papers] == ["990000010"]
    reasons = {s.pmid: s.reason for s in skipped}
    assert "title" in reasons["990000011"]
    assert "Not a valid PubMed id" in reasons["abc"]
    assert reasons[""] == "record has no <PMID>"
    assert reasons["990000012"] == "record has no <Article>"


def test_skipped_records_are_logged(caplog):
    with caplog.at_level("WARNING", logger="ingestion.pubmed_client"):
        parse_efetch(article_set(article(title="")))
    assert "Skipping PubMed record 990000010" in caplog.text


def test_efetch_error_reply_raises_api_error():
    body = b"<eFetchResult><ERROR>Invalid id list</ERROR></eFetchResult>"
    with pytest.raises(PubMedAPIError, match="Invalid id list"):
        parse_efetch(body)


@pytest.mark.parametrize(
    "body",
    [b"", b"  ", b"<PubmedArticleSet><PubmedArticle>", b"not xml", b"<a></b>"],
)
def test_malformed_xml_raises_parse_error(body):
    with pytest.raises(PubMedParseError):
        parse_efetch(body)


def test_unexpected_root_is_refused():
    with pytest.raises(PubMedParseError, match="Expected <PubmedArticleSet>"):
        parse_efetch(b"<html><body>Service unavailable</body></html>")


@pytest.mark.parametrize(
    "body",
    [
        b'<!DOCTYPE x [<!ENTITY a "aaaa">]><PubmedArticleSet>&a;</PubmedArticleSet>',
        b"<!DOCTYPE x [<!ELEMENT x ANY>]><PubmedArticleSet/>",
        b'<!entity x SYSTEM "file:///etc/passwd"><PubmedArticleSet/>',
    ],
)
def test_entities_and_inline_dtds_are_refused(body):
    with pytest.raises(PubMedParseError, match="ENTITY declaration or inline DTD"):
        parse_efetch(body)


def test_plain_nlm_doctype_line_is_allowed():
    assert efetch_bytes().lstrip().splitlines()[1].startswith(b"<!DOCTYPE PubmedArticleSet")
    assert len(parse_efetch(efetch_bytes())[0]) == 3


def test_empty_article_set_gives_nothing():
    assert parse_efetch(b"<PubmedArticleSet></PubmedArticleSet>") == ([], [])


# ---- search and fetch requests --------------------------------------------------------------


def test_search_runs_esearch_then_efetch():
    client, opener, _ = make_client(max_results=4)
    result = client.search("  sleep AND memory[tiab]  ")
    assert len(opener.requests) == 2
    assert opener.urls()[0].startswith(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
    )
    assert opener.query(0) == {
        "db": ["pubmed"],
        "term": ["sleep AND memory[tiab]"],
        "retmode": ["json"],
        "retstart": ["0"],
        "retmax": ["4"],
        "sort": ["relevance"],
        "tool": ["autonomous-scientific-discovery"],
    }
    assert opener.urls()[1].startswith("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?")
    assert opener.query(1) == {
        "db": ["pubmed"],
        "id": ["990000001,990000002,990000003,990000004"],
        "retmode": ["xml"],
        "tool": ["autonomous-scientific-discovery"],
    }
    assert [p.external_id for p in result.papers] == ["990000001", "990000002", "990000003"]
    assert [s.pmid for s in result.skipped] == ["990000004"]
    assert result.missing == ()
    assert result.total_results == 57
    assert result.pmids == ("990000001", "990000002", "990000003", "990000004")
    assert {p.fetched_at for p in result.papers} == {"2026-12-27T12:00:00Z"}


def test_requests_use_timeout_and_user_agent():
    client, opener, _ = make_client(timeout=12.5)
    client.search("sleep")
    for request, timeout in opener.requests:
        assert timeout == 12.5
        assert request.get_header("User-agent") == pubmed_client.USER_AGENT


def test_papers_follow_esearch_order_and_missing_ids_are_reported():
    efetch = article_set(article("3"), article("1"))
    client, _, _ = make_client(esearch=esearch_json(["1", "2", "3"]), efetch=efetch)
    result = client.search("x")
    assert [p.external_id for p in result.papers] == ["1", "3"]
    assert result.missing == ("2",)


def test_empty_search_makes_no_efetch_request():
    client, opener, _ = make_client(esearch=esearch_empty_bytes(), efetch=None)
    opener.queues["efetch.fcgi"] = [None]
    result = client.search("zzqxnonexistentterm")
    assert result.papers == () and result.missing == () and result.total_results == 0
    assert len(opener.requests) == 1


def test_pagination_parameters():
    client, opener, _ = make_client(max_results=5)
    result = client.search("x", max_results=50, start=100, sort_by="pub_date")
    assert opener.query(0)["retmax"] == ["50"]
    assert opener.query(0)["retstart"] == ["100"]
    assert opener.query(0)["sort"] == ["pub_date"]
    assert result.start == 100


def test_search_window_limit_is_enforced():
    client, opener, _ = make_client()
    client.search("x", start=MAX_SEARCH_WINDOW - 10, max_results=10)
    with pytest.raises(ValueError, match="start \\+ max_results"):
        client.search("x", start=MAX_SEARCH_WINDOW - 10, max_results=11)
    assert len(opener.requests) == 2  # only the allowed search ran (esearch + efetch)


@pytest.mark.parametrize("limit", [0, -1, MAX_SEARCH_WINDOW + 1, 2.5, True, "10"])
def test_bad_result_limits_are_refused(limit):
    client, opener, _ = make_client()
    with pytest.raises(ValueError, match="max_results"):
        client.search("x", max_results=limit)
    with pytest.raises(ValueError, match="max_results"):
        PubMedClient(max_results=limit)
    assert opener.requests == []


@pytest.mark.parametrize("start", [-1, 1.5, True, "0"])
def test_bad_start_is_refused(start):
    client, _, _ = make_client()
    with pytest.raises(ValueError, match="start"):
        client.search("x", start=start)


@pytest.mark.parametrize("query", ["", "   ", None, 42])
def test_bad_query_is_refused_before_any_request(query):
    client, opener, _ = make_client()
    with pytest.raises(ValueError, match="query"):
        client.search(query)
    assert opener.requests == []


def test_fetch_by_pmids_normalizes_and_dedupes():
    client, opener, _ = make_client()
    result = client.fetch_by_pmids(["PMID: 990000002", "pubmed:990000001", "990000002", " "])
    assert opener.query()["id"] == ["990000002,990000001"]
    assert [p.external_id for p in result.papers] == ["990000002", "990000001"]
    assert result.total_results is None
    assert len(opener.requests) == 1  # no esearch


@pytest.mark.parametrize("bad", [["abc"], ["0"], ["1234567890"], [None], [12.5], ["1", "x"]])
def test_fetch_by_pmids_refuses_invalid_ids_before_any_request(bad):
    client, opener, _ = make_client()
    with pytest.raises(ValueError):
        client.fetch_by_pmids(bad)
    assert opener.requests == []


def test_fetch_by_pmids_accepts_whole_number_pmids():
    client, opener, _ = make_client()
    client.fetch_by_pmids([990000001, "990000001"])
    assert opener.query()["id"] == ["990000001"]


def test_fetch_by_pmids_needs_at_least_one_id():
    client, _, _ = make_client()
    with pytest.raises(ValueError, match="at least one PMID"):
        client.fetch_by_pmids(["", "  "])


def test_large_fetch_is_split_into_batches():
    pmids = [str(n) for n in range(1, 451)]
    client, opener, _ = make_client(efetch=b"<PubmedArticleSet></PubmedArticleSet>")
    result = client.fetch_by_pmids(pmids)
    sizes = [len(opener.query(n)["id"][0].split(",")) for n in range(len(opener.requests))]
    assert sizes == [EFETCH_BATCH_SIZE, EFETCH_BATCH_SIZE, 50]
    assert result.missing == tuple(pmids)


def test_batches_are_combined_in_order():
    pmids = [str(n) for n in range(1, EFETCH_BATCH_SIZE + 3)]
    first = article_set(*(article(p) for p in pmids[:EFETCH_BATCH_SIZE]))
    second = article_set(*(article(p) for p in reversed(pmids[EFETCH_BATCH_SIZE:])))
    client, _, _ = make_client(efetch=[first, second])
    result = client.fetch_by_pmids(pmids)
    assert [p.external_id for p in result.papers] == pmids


# ---- API key, email and privacy -------------------------------------------------------------


def test_email_and_api_key_are_sent_when_configured():
    client, opener, _ = make_client(api_key=SECRET_KEY, email="team-inbox@example.org")
    client.search("x")
    for n in range(2):
        assert opener.query(n)["api_key"] == [SECRET_KEY]
        assert opener.query(n)["email"] == ["team-inbox@example.org"]


def test_no_email_is_sent_unless_configured():
    client, opener, _ = make_client()
    client.search("x")
    assert "email" not in opener.query(0) and "api_key" not in opener.query(0)


SECRET_EMAIL = "person@example.org"


def private_strings() -> tuple[str, ...]:
    """Every form in which the key or email could leak (plain and URL-encoded)."""
    return (SECRET_KEY, SECRET_EMAIL, urllib.parse.quote(SECRET_EMAIL, safe=""))


def assert_no_private_data(*texts: str) -> None:
    for text in texts:
        for secret in private_strings():
            assert secret not in text, f"{secret!r} leaked into: {text[:200]}"


class UrllibLikeOpener:
    """Raises errors the way urllib does: HTTPError carries the full request URL."""

    def __init__(self, make_error) -> None:
        self.make_error = make_error
        self.urls: list[str] = []

    def __call__(self, request, timeout):
        self.urls.append(request.full_url)
        raise self.make_error(request.full_url)


def private_client(make_error) -> tuple[PubMedClient, UrllibLikeOpener]:
    opener = UrllibLikeOpener(make_error)
    client = PubMedClient(api_key=SECRET_KEY, email=SECRET_EMAIL, opener=opener, request_delay=0)
    return client, opener


def test_http_error_has_no_attached_urllib_error_and_no_private_data(caplog):
    def make_error(url):
        return urllib.error.HTTPError(url, 400, "Bad Request", Message(), io.BytesIO(b""))

    client, opener = private_client(make_error)
    with caplog.at_level("DEBUG", logger="ingestion.pubmed_client"):
        with pytest.raises(PubMedHTTPError) as info:
            client.search("x")
    error = info.value
    assert SECRET_KEY in opener.urls[0]  # the real request did carry the key...
    assert error.__cause__ is None
    assert error.__context__ is None  # ...but no urllib error (holding it) is attached
    assert error.__suppress_context__ is False
    full_traceback = "".join(traceback.format_exception(error))
    assert_no_private_data(str(error), error.url, caplog.text, full_traceback, repr(client))
    assert "api_key=***" in error.url and "email=***" in error.url
    assert "api_key=***" in caplog.text and "email=***" in caplog.text


@pytest.mark.parametrize(
    "make_error",
    [
        lambda url: urllib.error.URLError(TimeoutError("timed out")),
        lambda url: urllib.error.URLError("Name or service not known"),
        lambda url: TimeoutError("timed out"),
        lambda url: http.client.IncompleteRead(b"partial"),
        lambda url: ConnectionResetError("reset"),
    ],
)
def test_network_errors_carry_no_private_data(make_error, caplog):
    client, _ = private_client(make_error)
    with caplog.at_level("DEBUG", logger="ingestion.pubmed_client"):
        with pytest.raises(PubMedClientError) as info:
            client.fetch_by_pmids(["1"])
    full_traceback = "".join(traceback.format_exception(info.value))
    assert_no_private_data(str(info.value), full_traceback, caplog.text)


def test_successful_requests_log_no_private_data(caplog):
    client, opener, _ = make_client(api_key=SECRET_KEY, email=SECRET_EMAIL)
    with caplog.at_level("DEBUG", logger="ingestion.pubmed_client"):
        result = client.search("x")
    assert len(caplog.records) >= 2
    assert_no_private_data(caplog.text, repr(client), repr(result))
    assert opener.query(0)["email"] == [SECRET_EMAIL]  # still sent to NCBI
    assert opener.query(0)["api_key"] == [SECRET_KEY]


def test_repr_hides_key_and_email():
    shown = repr(PubMedClient(api_key=SECRET_KEY, email=SECRET_EMAIL))
    assert "api_key=set" in shown and "email=set" in shown
    assert_no_private_data(shown)
    assert "api_key=none" in repr(PubMedClient()) and "email=none" in repr(PubMedClient())


def test_redact_url_hides_key_and_email():
    url = f"https://e/x?db=pubmed&api_key={SECRET_KEY}&term=a+b&email=person%40example.org"
    assert redact_url(url) == "https://e/x?db=pubmed&api_key=***&term=a+b&email=***"
    assert redact_url("https://e/x?db=pubmed&tool=t") == "https://e/x?db=pubmed&tool=t"
    assert redact_url("https://e/x?email=") == "https://e/x?email=***"


@pytest.mark.parametrize(
    ("kwargs", "word"),
    [
        ({"request_delay": -1}, "request_delay"),
        ({"timeout": 0}, "timeout"),
        ({"api_key": 123}, "api_key"),
        ({"email": ["a"]}, "email"),
    ],
)
def test_bad_client_settings_are_refused(kwargs, word):
    with pytest.raises(ValueError, match=word):
        PubMedClient(**kwargs)


def test_blank_api_key_and_email_count_as_not_set():
    client = PubMedClient(api_key="  ", email="")
    assert client.api_key is None and client.email is None
    assert client.request_delay == DELAY_WITHOUT_API_KEY


# ---- rate limiting --------------------------------------------------------------------------


def test_default_delays_follow_ncbi_limits():
    assert PubMedClient().request_delay == DELAY_WITHOUT_API_KEY
    assert DELAY_WITHOUT_API_KEY >= 1 / 3  # at most 3 requests per second
    assert PubMedClient(api_key=SECRET_KEY).request_delay == DELAY_WITH_API_KEY
    assert DELAY_WITH_API_KEY >= 1 / 10  # at most 10 requests per second
    assert PubMedClient(api_key=SECRET_KEY, request_delay=2.0).request_delay == 2.0


def test_esearch_and_efetch_are_spaced_by_the_delay():
    client, _, fake_time = make_client()
    client.search("x")
    client.search("y")
    assert fake_time.sleeps == [pytest.approx(DELAY_WITHOUT_API_KEY)] * 3


def test_only_the_remaining_delay_is_waited():
    client, _, fake_time = make_client(request_delay=1.0)
    client.fetch_by_pmids(["990000001"])
    fake_time.now += 0.25
    client.fetch_by_pmids(["990000002"])
    assert fake_time.sleeps == [pytest.approx(0.75)]


def test_zero_delay_never_waits():
    client, _, fake_time = make_client(request_delay=0)
    client.search("x")
    client.search("y")
    assert fake_time.sleeps == []


def test_concurrent_calls_respect_the_delay():
    """Real clock and real sleep (short delay): request starts must stay a delay apart."""
    delay = 0.2
    starts: list[float] = []
    record = threading.Lock()

    def opener(request, timeout):
        with record:
            starts.append(time.perf_counter())
        return FakeResponse(efetch_bytes())

    client = PubMedClient(opener=opener, request_delay=delay, clock=time.perf_counter)
    client.fetch_by_pmids(["990000001"])
    threads = [
        threading.Thread(target=client.fetch_by_pmids, args=(["990000002"],)) for _ in range(4)
    ]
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


# ---- HTTP and network errors ----------------------------------------------------------------


class TrackedBody(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


def http_error(code: int, reason: str, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("u", code, reason, Message(), TrackedBody(body))


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        (
            b'{"error":"API rate limit exceeded","count":"11","limit":"10"}',
            "API rate limit exceeded",
        ),
        (b'{"esearchresult": {"ERROR": "Invalid query"}}', "Invalid query"),
        (b"<eFetchResult><ERROR>Invalid id list</ERROR></eFetchResult>", "Invalid id list"),
        (b"<ERROR>Backend failure</ERROR>", "Backend failure"),
        (b"", None),
        (b"<html>Too Many Requests</html>", None),
        (b"plain text", None),
        (b'<!DOCTYPE x [<!ENTITY a "b">]><ERROR>&a;</ERROR>', None),
    ],
)
def test_http_errors_keep_status_detail_and_close_the_body(body, detail):
    error = http_error(429, "Too Many Requests", body)
    client, _, _ = make_client(esearch=error)
    with pytest.raises(PubMedHTTPError) as info:
        client.search("x")
    assert info.value.status == 429
    assert info.value.detail == detail
    assert "HTTP 429 (Too Many Requests)" in str(info.value)
    assert info.value.url.startswith("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch")
    assert error.fp.closed


def test_http_error_body_read_is_size_limited():
    error = http_error(503, "Service Unavailable", b"x" * (pubmed_client.MAX_ERROR_BODY_BYTES * 3))
    client, _, _ = make_client(efetch=error)
    with pytest.raises(PubMedHTTPError):
        client.fetch_by_pmids(["1"])
    assert error.fp.read_sizes == [pubmed_client.MAX_ERROR_BODY_BYTES]
    assert error.fp.closed


def test_unreadable_http_error_body_still_reports_status():
    class Unreadable(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            raise ConnectionResetError("reset")

    body = Unreadable()
    error = urllib.error.HTTPError("u", 500, "Internal Server Error", Message(), body)
    client, _, _ = make_client(esearch=error)
    with pytest.raises(PubMedHTTPError) as info:
        client.search("x")
    assert info.value.status == 500 and info.value.detail is None
    assert body.closed


@pytest.mark.parametrize(
    "error", [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))]
)
def test_timeouts_raise_timeout_error(error):
    client, _, _ = make_client(esearch=error, timeout=7.5)
    with pytest.raises(PubMedTimeoutError, match="7.5s"):
        client.search("x")


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("Name or service not known"),
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"partial"),
        http.client.BadStatusLine("garbage"),
        http.client.RemoteDisconnected("closed"),
    ],
)
def test_connection_failures_raise_connection_error(error):
    client, _, _ = make_client(efetch=error)
    with pytest.raises(PubMedConnectionError):
        client.fetch_by_pmids(["1"])


def test_incomplete_read_while_reading_body_is_wrapped():
    class BrokenResponse(FakeResponse):
        def read(self, size: int = -1) -> bytes:
            raise http.client.IncompleteRead(b"<PubmedArticleSet>")

    client = PubMedClient(opener=lambda request, timeout: BrokenResponse(b""), request_delay=0)
    with pytest.raises(PubMedConnectionError, match="IncompleteRead"):
        client.fetch_by_pmids(["1"])


def test_error_in_efetch_after_esearch_is_reported():
    client, _, _ = make_client(efetch=b"<PubmedArticleSet><broken>")
    with pytest.raises(PubMedParseError):
        client.search("x")


def test_oversized_response_is_refused(monkeypatch):
    monkeypatch.setattr(pubmed_client, "MAX_RESPONSE_BYTES", 100)
    client, _, _ = make_client(esearch=b"{" + b" " * 200 + b"}")
    with pytest.raises(PubMedParseError, match="larger than 100 bytes"):
        client.search("x")


def test_all_client_errors_share_one_base_class():
    for error in (
        PubMedHTTPError,
        PubMedTimeoutError,
        PubMedConnectionError,
        PubMedParseError,
        PubMedAPIError,
    ):
        assert issubclass(error, PubMedClientError)


def test_default_client_uses_urllib_and_polite_defaults():
    client = PubMedClient()  # nothing is requested here
    assert client._opener is urllib.request.urlopen
    assert client.base_url == "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    assert client.tool == "autonomous-scientific-discovery"
    assert client.email is None


# ---- review fixes: XML declarations refused whatever the encoding ---------------------------

UTF16_UNSAFE = [
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x [<!ENTITY a "EXPANDED">]>'
    "<PubmedArticleSet><X>&a;</X></PubmedArticleSet>",
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x [<!ELEMENT x ANY>]><PubmedArticleSet/>',
    '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x [<!ENTITY e SYSTEM "file:///x">]>'
    "<PubmedArticleSet>&e;</PubmedArticleSet>",
]


@pytest.mark.parametrize("text", UTF16_UNSAFE)
@pytest.mark.parametrize("codec", ["utf-16", "utf-16-le", "utf-16-be"])
def test_utf16_entity_and_inline_dtd_are_refused(text, codec):
    body = text.encode(codec)
    if codec != "utf-16":  # no BOM: say the encoding explicitly, as the declaration does
        body = ("\ufeff" + text).encode(codec)
    assert b"<!ENTITY" not in body.upper()  # the quick byte check alone would miss it
    with pytest.raises(PubMedParseError, match="ENTITY declaration or inline DTD"):
        parse_efetch(body)


def test_utf16_unsafe_error_body_gives_no_detail():
    error = http_error(400, "Bad Request", UTF16_UNSAFE[0].replace("X>", "ERROR>").encode("utf-16"))
    client, _, _ = make_client(esearch=error)
    with pytest.raises(PubMedHTTPError) as info:
        client.search("x")
    assert info.value.detail is None
    assert "EXPANDED" not in str(info.value)


def test_utf16_encoded_real_shape_feed_with_plain_doctype_still_parses():
    text = efetch_bytes().decode("utf-8")
    papers, skipped = parse_efetch(text.encode("utf-16"))
    assert [p.external_id for p in papers] == ["990000001", "990000002", "990000003"]
    assert len(skipped) == 1


def test_parser_level_check_refuses_even_without_the_byte_check():
    raw = b'<!DOCTYPE x [<!ENTITY a "b">]><PubmedArticleSet>&a;</PubmedArticleSet>'
    with pytest.raises(PubMedParseError, match="ENTITY declaration or inline DTD"):
        pubmed_client._refuse_unsafe_declarations(raw)
    pubmed_client._refuse_unsafe_declarations(efetch_bytes())  # plain DOCTYPE: allowed


# ---- review fix: malformed JSON error bodies never escape as raw Python errors --------------


@pytest.mark.parametrize(
    "body",
    [
        b'{"esearchresult": ["oops"]}',
        b'{"esearchresult": "oops"}',
        b'{"esearchresult": null}',
        b'{"esearchresult": {"ERROR": 7}}',
        b'{"esearchresult": {"ERROR": "   "}}',
        b'{"error": 5}',
        b'{"error": ["a"]}',
        b'{"error": ""}',
        b'["error"]',
        b'"error"',
        b"123",
        b"null",
    ],
)
def test_malformed_json_error_bodies_give_http_error_without_detail(body):
    error = http_error(500, "Internal Server Error", body)
    client, _, _ = make_client(esearch=error)
    with pytest.raises(PubMedHTTPError) as info:
        client.search("x")
    assert info.value.status == 500
    assert info.value.detail is None
    assert error.fp.closed


def test_error_message_falls_back_to_esearchresult_when_error_is_not_text():
    body = b'{"error": 5, "esearchresult": {"ERROR": "Invalid query"}}'
    client, _, _ = make_client(esearch=http_error(400, "Bad Request", body))
    with pytest.raises(PubMedHTTPError) as info:
        client.search("x")
    assert info.value.detail == "Invalid query"
