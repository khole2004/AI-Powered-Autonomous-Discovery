"""Tests for `python -m ingestion` (Module 2, Task 8).

Clients are fakes or real clients with a fake opener and the synthetic fixtures;
databases are temporary files; .env loading is switched off. No network is used.
"""

import io
import json
import logging
import os
import subprocess
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

import ingestion.cli as cli
from ingestion.arxiv_client import ArxivConnectionError, ArxivSearchResult
from ingestion.metadata_store import MetadataStore
from ingestion.models import PaperRecord
from ingestion.pubmed_client import PubMedSearchResult

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ingestion"
SRC = Path(__file__).resolve().parents[2] / "src"
SECRET_KEY = "synthetic-test-key-0123456789"
SECRET_EMAIL = "person@example.org"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    """No real .env file and no real settings leak into the tests."""
    monkeypatch.setattr(cli, "load_dotenv", lambda **kwargs: False)
    for name in ("NCBI_API_KEY", "NCBI_EMAIL", "NCBI_TOOL", cli.DB_PATH_ENV):
        monkeypatch.delenv(name, raising=False)


def paper(source: str, ext: str, **extra) -> PaperRecord:
    return PaperRecord.model_validate(
        {
            "source": source,
            "external_id": ext,
            "title": f"Paper {ext}",
            "abstract": "Sleep and memory.",
            "published": "2024-03",
            **extra,
        }
    )


class FakeArxiv:
    def __init__(self, papers=(), error=None):
        self.papers = tuple(papers)
        self.error = error
        self.calls = []

    def _result(self):
        if self.error:
            raise self.error
        return ArxivSearchResult(
            papers=self.papers, skipped=(), total_results=len(self.papers), start=0, url="u"
        )

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        return self._result()

    def fetch_by_ids(self, ids):
        self.calls.append(("fetch_by_ids", list(ids)))
        return self._result()


class FakePubMed:
    api_key = None
    email = None

    def __init__(self, papers=()):
        self.papers = tuple(papers)
        self.calls = []

    def _result(self):
        return PubMedSearchResult(
            papers=self.papers,
            skipped=(),
            missing=(),
            pmids=tuple(p.external_id for p in self.papers),
            total_results=len(self.papers),
            start=0,
        )

    def search(self, query, **kwargs):
        self.calls.append(("search", query, kwargs))
        return self._result()

    def fetch_by_pmids(self, pmids):
        self.calls.append(("fetch_by_pmids", list(pmids)))
        return self._result()


def run(argv, **clients):
    out = io.StringIO()
    code = cli.main(argv, stdout=out, **clients)
    return code, json.loads(out.getvalue())


# ---- argument parsing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["unknown"],
        ["arxiv"],
        ["arxiv", "--query", "x", "--max-results", "0"],
        ["arxiv", "--query", "x", "--max-results", "ten"],
        ["arxiv", "--query", "x", "--start", "-1"],
        ["arxiv", "--query", "x", "--sort-by", "pub_date"],
        ["pubmed", "--query", "x", "--sort-by", "submittedDate"],
        ["ids"],
        ["pubmed", "--query", "x", "--api-key", "k"],
    ],
)
def test_bad_arguments_exit_with_code_2(argv, capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for command in ("arxiv", "pubmed", "ids", "stats"):
        assert command in out


def test_python_dash_m_ingestion_runs():
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run(
        [sys.executable, "-m", "ingestion", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert done.returncode == 0
    assert "usage: ingestion" in done.stdout


# ---- arxiv / pubmed / ids ----------------------------------------------------------------------


def test_arxiv_command_saves_papers_and_prints_summary(tmp_path):
    db = tmp_path / "papers.sqlite3"
    client = FakeArxiv([paper("arxiv", "2610.01234v1"), paper("arxiv", "2611.00042v1")])
    code, out = run(
        ["arxiv", "--query", "all:sleep", "--max-results", "2", "--start", "4", "--db", str(db)],
        arxiv_client=client,
    )
    assert code == 0
    assert out["status"] == "ok" and out["command"] == "arxiv" and out["db"] == str(db)
    assert client.calls == [
        ("search", "all:sleep", {"max_results": 2, "start": 4, "sort_by": "relevance"})
    ]
    summary = out["summary"]
    assert summary["counts"]["papers_inserted"] == 2
    assert summary["vector_model"] is None and summary["counts"]["chunks_inserted"] == 0
    assert "Vectors were not saved" in out["note"]
    with MetadataStore(db) as store:
        assert store.count() == 2


def test_second_run_reports_unchanged(tmp_path):
    db = str(tmp_path / "papers.sqlite3")
    client = FakeArxiv([paper("arxiv", "2610.01234v1")])
    run(["arxiv", "--query", "q", "--db", db], arxiv_client=client)
    code, out = run(["arxiv", "--query", "q", "--db", db], arxiv_client=client)
    assert code == 0
    assert out["summary"]["papers_unchanged"] == ["arxiv:2610.01234"]


def test_dry_run_saves_nothing(tmp_path):
    db = tmp_path / "papers.sqlite3"
    code, out = run(
        ["arxiv", "--query", "q", "--dry-run", "--db", str(db)],
        arxiv_client=FakeArxiv([paper("arxiv", "2610.01234v1")]),
    )
    assert code == 0 and out["summary"]["dry_run"] is True
    assert out["summary"]["papers_inserted"] == ["arxiv:2610.01234"]
    with MetadataStore(db) as store:
        assert store.count() == 0


def test_pubmed_command_passes_options_and_hides_settings(tmp_path):
    client = FakePubMed([paper("pubmed", "990000001")])
    code, out = run(
        [
            "pubmed",
            "--query",
            "sleep memory",
            "--max-results",
            "3",
            "--sort-by",
            "pub_date",
            "--db",
            str(tmp_path / "p.sqlite3"),
        ],
        pubmed_client=client,
    )
    assert code == 0
    assert client.calls == [
        ("search", "sleep memory", {"max_results": 3, "start": 0, "sort_by": "pub_date"})
    ]
    assert out["pubmed_settings"] == {"api_key": "not set", "email": "not set"}
    assert out["summary"]["papers_inserted"] == ["pubmed:990000001"]


def test_ids_command_combines_both_sources(tmp_path):
    ax = FakeArxiv([paper("arxiv", "2610.01234v2")])
    pm = FakePubMed([paper("pubmed", "990000001")])
    code, out = run(
        [
            "ids",
            "--arxiv",
            "2610.01234v2",
            "--pubmed",
            "990000001",
            "--db",
            str(tmp_path / "p.sqlite3"),
        ],
        arxiv_client=ax,
        pubmed_client=pm,
    )
    assert code == 0
    assert ax.calls == [("fetch_by_ids", ["2610.01234v2"])]
    assert pm.calls == [("fetch_by_pmids", ["990000001"])]
    assert out["summary"]["source"] == "ids"
    assert out["summary"]["counts"]["papers_inserted"] == 2


def test_ids_command_with_only_arxiv_builds_no_pubmed_client(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "make_pubmed_client", lambda env: pytest.fail("not needed"))
    code, out = run(
        ["ids", "--arxiv", "2610.01234", "2611.00042", "--db", str(tmp_path / "p.sqlite3")],
        arxiv_client=FakeArxiv([paper("arxiv", "2610.01234v1")]),
    )
    assert code == 0 and "pubmed_settings" not in out
    assert out["summary"]["fetch_missing"] == ["2611.00042"]


# ---- database path -----------------------------------------------------------------------------


def test_db_path_comes_from_environment(tmp_path, monkeypatch):
    db = tmp_path / "from_env.sqlite3"
    monkeypatch.setenv(cli.DB_PATH_ENV, str(db))
    code, out = run(["stats"])
    assert code == 0 and out["db"] == str(db) and db.exists()


def test_db_flag_overrides_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(cli.DB_PATH_ENV, str(tmp_path / "env.sqlite3"))
    flag = tmp_path / "flag.sqlite3"
    code, out = run(["stats", "--db", str(flag)])
    assert out["db"] == str(flag) and flag.exists()
    assert not (tmp_path / "env.sqlite3").exists()


def test_default_db_path_is_used_when_nothing_is_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out = run(["stats"])
    assert code == 0
    assert Path(out["db"]) == cli.DEFAULT_DB_PATH
    assert (tmp_path / cli.DEFAULT_DB_PATH).exists()


# ---- stats -------------------------------------------------------------------------------------


def test_stats_command(tmp_path):
    db = str(tmp_path / "p.sqlite3")
    run(
        ["ids", "--arxiv", "2610.01234", "--pubmed", "990000001", "--db", db],
        arxiv_client=FakeArxiv([paper("arxiv", "2610.01234v1")]),
        pubmed_client=FakePubMed([paper("pubmed", "990000001")]),
    )
    code, out = run(["stats", "--db", db])
    assert code == 0
    assert out == {
        "command": "stats",
        "db": db,
        "status": "ok",
        "papers": 2,
        "by_source": {"arxiv": 1, "pubmed": 1},
        "peer_reviewed": 1,
        "expected_chunks": 2,
    }


# ---- errors ------------------------------------------------------------------------------------


def test_fetch_error_exits_1_and_saves_nothing(tmp_path):
    db = tmp_path / "p.sqlite3"
    code, out = run(
        ["arxiv", "--query", "q", "--db", str(db)],
        arxiv_client=FakeArxiv(error=ArxivConnectionError("ArXiv is unreachable")),
    )
    assert code == 1
    assert out["status"] == "error" and out["stage"] == "fetch"
    assert "unreachable" in out["error"] and "nothing was saved" in out["error"]
    with MetadataStore(db) as store:
        assert store.count() == 0


def test_client_value_error_is_an_input_error(tmp_path):
    code, out = run(
        ["arxiv", "--query", "q", "--db", str(tmp_path / "p.sqlite3")],
        arxiv_client=FakeArxiv(error=ValueError("max_results must be an int from 1 to 2000")),
    )
    assert code == 1 and out["stage"] == "input" and "2000" in out["error"]


def test_unusable_database_is_a_metadata_error(tmp_path):
    folder = tmp_path / "a_folder"
    folder.mkdir()
    code, out = run(["stats", "--db", str(folder)])
    assert code == 1 and out["stage"] == "metadata" and "folder" in out["error"]


# ---- PubMed settings and secrets ---------------------------------------------------------------


def test_make_pubmed_client_reads_settings():
    client = cli.make_pubmed_client(
        {"NCBI_API_KEY": f" {SECRET_KEY} ", "NCBI_EMAIL": SECRET_EMAIL, "NCBI_TOOL": "team-tool"}
    )
    assert client.api_key == SECRET_KEY and client.email == SECRET_EMAIL
    assert client.tool == "team-tool"
    assert SECRET_KEY not in repr(client) and SECRET_EMAIL not in repr(client)


def test_make_pubmed_client_defaults_and_warns_without_email(caplog):
    with caplog.at_level(logging.WARNING, logger="ingestion.cli"):
        client = cli.make_pubmed_client({"NCBI_API_KEY": "  ", "NCBI_TOOL": ""})
    assert client.api_key is None and client.email is None
    assert client.tool == cli.DEFAULT_TOOL
    assert "NCBI_EMAIL is not set" in caplog.text


def _pubmed_client_with_opener(opener):
    client = cli.make_pubmed_client({"NCBI_API_KEY": SECRET_KEY, "NCBI_EMAIL": SECRET_EMAIL})
    client._opener = opener
    client._sleep = lambda seconds: None
    return client


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def test_secrets_never_appear_in_output(tmp_path, capsys):
    bodies = {
        "esearch.fcgi": (FIXTURES / "pubmed_esearch.json").read_bytes(),
        "efetch.fcgi": (FIXTURES / "pubmed_efetch.xml").read_bytes(),
    }

    def opener(request, timeout):
        endpoint = urllib.parse.urlsplit(request.full_url).path.rsplit("/", 1)[-1]
        return _Response(bodies[endpoint])

    client = _pubmed_client_with_opener(opener)
    out = io.StringIO()
    code = cli.main(
        ["pubmed", "--query", "sleep", "--db", str(tmp_path / "p.sqlite3"), "-v"],
        pubmed_client=client,
        stdout=out,
    )
    text = out.getvalue() + capsys.readouterr().err
    assert code == 0
    assert json.loads(out.getvalue())["pubmed_settings"] == {"api_key": "set", "email": "set"}
    for secret in (SECRET_KEY, SECRET_EMAIL, urllib.parse.quote(SECRET_EMAIL)):
        assert secret not in text


def test_secrets_never_appear_in_error_output(tmp_path, capsys):
    def opener(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)

    out = io.StringIO()
    code = cli.main(
        ["pubmed", "--query", "sleep", "--db", str(tmp_path / "p.sqlite3")],
        pubmed_client=_pubmed_client_with_opener(opener),
        stdout=out,
    )
    text = out.getvalue() + capsys.readouterr().err
    assert code == 1 and json.loads(out.getvalue())["stage"] == "fetch"
    for secret in (SECRET_KEY, SECRET_EMAIL, urllib.parse.quote(SECRET_EMAIL)):
        assert secret not in text
