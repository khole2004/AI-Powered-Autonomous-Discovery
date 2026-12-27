"""Tests for the SQLite paper metadata store (Module 2, Task 2).

Every test uses a fresh database inside pytest's `tmp_path` (or ":memory:"),
so no real project data is created or changed.
"""

import sqlite3

import pytest

from ingestion.metadata_store import (
    COLUMNS,
    SCHEMA_VERSION,
    DuplicatePaperError,
    MetadataStore,
    MetadataStoreError,
    StalePaperError,
)
from ingestion.models import PaperRecord


def arxiv_paper(**overrides) -> PaperRecord:
    data = {
        "source": "arxiv",
        "external_id": "2610.01234v2",
        "title": "Graph Neural Networks for Protein Folding",
        "authors": ["Zoë Müller", "Ana Silva", "Li Wei", "Ana Silva"],
        "abstract": "We study folding with message passing.",
        "published": "2026-10-03",
        "updated": "2026-10-20",
        "pdf_url": "https://arxiv.org/pdf/2610.01234v2",
        "doi": "10.1000/example.1",
        "journal_ref": None,
        "venue": None,
        "categories": ["q-bio.BM", "cs.LG"],
        "fetched_at": "2026-12-27T00:00:00Z",
    }
    data.update(overrides)
    return PaperRecord.model_validate(data)


def pubmed_paper(pmid: str = "39120411", **overrides) -> PaperRecord:
    data = {
        "source": "pubmed",
        "external_id": pmid,
        "title": "A cohort study of sleep and memory",
        "published": "2024-03",
    }
    data.update(overrides)
    return PaperRecord.model_validate(data)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "papers.sqlite3"


@pytest.fixture
def store(db_path):
    with MetadataStore(db_path) as opened:
        yield opened


# ---- schema ---------------------------------------------------------------------------------


def test_columns_match_paper_record_fields():
    assert set(COLUMNS) == set(PaperRecord.model_fields)
    assert len(COLUMNS) == len(PaperRecord.model_fields)


def test_new_database_gets_table_and_schema_version(db_path):
    MetadataStore(db_path).close()
    conn = sqlite3.connect(db_path)
    try:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()
    assert names == ["papers"]
    assert version == SCHEMA_VERSION


# ---- insert and get -------------------------------------------------------------------------


def test_insert_then_get_returns_an_equal_record(store):
    paper = arxiv_paper()
    store.insert(paper)
    assert store.get(paper.paper_id) == paper
    assert store.get("arxiv:2610.01234") == paper


def test_minimal_pubmed_record_round_trips_with_empty_optionals(store):
    paper = pubmed_paper()
    store.insert(paper)
    loaded = store.get("pubmed:39120411")
    assert loaded == paper
    assert loaded.authors == ()
    assert loaded.categories == ()
    for name in ("version", "updated", "pdf_url", "doi", "journal_ref", "venue", "fetched_at"):
        assert getattr(loaded, name) is None
    assert loaded.abstract == ""
    assert loaded.peer_reviewed is True


def test_authors_and_categories_keep_values_order_and_repeats(store):
    store.insert(arxiv_paper())
    loaded = store.get("arxiv:2610.01234")
    assert loaded.authors == ("Zoë Müller", "Ana Silva", "Li Wei", "Ana Silva")
    assert loaded.categories == ("q-bio.BM", "cs.LG")
    assert isinstance(loaded.authors, tuple)


def test_list_text_with_quotes_and_commas_survives(store):
    authors = ['O\'Brien, "Pat"', "[not json]", "a,b,c"]
    store.insert(arxiv_paper(authors=authors))
    assert store.get("arxiv:2610.01234").authors == tuple(authors)


@pytest.mark.parametrize("published", ["2024", "2024-03", "2024-03-09"])
def test_partial_dates_are_stored_exactly(store, published):
    store.insert(pubmed_paper(published=published, updated=published))
    loaded = store.get("pubmed:39120411")
    assert loaded.published == published
    assert loaded.updated == published


def test_types_of_loaded_fields(store):
    store.insert(arxiv_paper(journal_ref="Nature 600 (2026) 1-10"))
    loaded = store.get("arxiv:2610.01234")
    assert loaded.version == 2 and isinstance(loaded.version, int)
    assert loaded.peer_reviewed is True


def test_get_missing_returns_none(store):
    assert store.get("arxiv:9999.99999") is None
    assert store.get("") is None


def test_contains_len_and_count(store):
    assert len(store) == 0 and store.count() == 0
    store.insert(arxiv_paper())
    store.insert(pubmed_paper())
    assert "arxiv:2610.01234" in store
    assert "pubmed:39120411" in store
    assert "pubmed:1" not in store
    assert 123 not in store
    assert len(store) == 2 and store.count() == 2


def test_list_papers_is_sorted_by_paper_id(store):
    store.insert(pubmed_paper("200"))
    store.insert(arxiv_paper())
    store.insert(pubmed_paper("100"))
    ids = [p.paper_id for p in store.list_papers()]
    assert ids == ["arxiv:2610.01234", "pubmed:100", "pubmed:200"]


def test_get_many_skips_missing_ids(store):
    store.insert(arxiv_paper())
    store.insert(pubmed_paper())
    found = store.get_many(["pubmed:39120411", "pubmed:1", "arxiv:2610.01234"])
    assert list(found) == ["pubmed:39120411", "arxiv:2610.01234"]


# ---- duplicates -----------------------------------------------------------------------------


def test_insert_duplicate_raises_and_keeps_original(store):
    original = arxiv_paper()
    store.insert(original)
    with pytest.raises(DuplicatePaperError, match="already stored"):
        store.insert(arxiv_paper(title="Something else"))
    assert store.get(original.paper_id) == original
    assert store.count() == 1


def test_same_paper_from_different_id_forms_is_one_paper(store):
    store.insert(arxiv_paper(external_id="2610.01234v1", pdf_url=None))
    with pytest.raises(DuplicatePaperError):
        store.insert(arxiv_paper(external_id="https://arxiv.org/abs/2610.01234v2"))
    assert store.count() == 1


def test_duplicate_error_is_a_store_error():
    assert issubclass(DuplicatePaperError, MetadataStoreError)
    assert issubclass(StalePaperError, MetadataStoreError)


# ---- upsert ---------------------------------------------------------------------------------


def test_upsert_inserts_then_reports_unchanged(store):
    paper = arxiv_paper()
    assert store.upsert(paper) == "inserted"
    assert store.upsert(arxiv_paper()) == "unchanged"
    assert store.count() == 1


def test_upsert_updates_all_fields(store):
    store.insert(arxiv_paper())
    newer = arxiv_paper(
        external_id="2610.01234v3",
        title="Graph Neural Networks for Protein Folding (revised)",
        authors=["Li Wei"],
        journal_ref="Nature 600 (2026) 1-10",
        doi=None,
        categories=[],
    )
    assert store.upsert(newer) == "updated"
    loaded = store.get("arxiv:2610.01234")
    assert loaded == newer
    assert loaded.version == 3
    assert loaded.peer_reviewed is True  # journal_ref now present
    assert loaded.doi is None  # the new copy replaces every field
    assert loaded.authors == ("Li Wei",)
    assert store.count() == 1


def test_upsert_same_version_with_new_fetch_time_is_an_update(store):
    store.insert(arxiv_paper())
    assert store.upsert(arxiv_paper(fetched_at="2026-12-28T00:00:00Z")) == "updated"
    assert store.get("arxiv:2610.01234").fetched_at == "2026-12-28T00:00:00Z"


def test_upsert_refuses_older_arxiv_version(store):
    current = arxiv_paper(external_id="2610.01234v3")
    store.insert(current)
    with pytest.raises(StalePaperError, match="older v2"):
        store.upsert(arxiv_paper(external_id="2610.01234v2", title="Old title"))
    assert store.get("arxiv:2610.01234") == current


def test_upsert_refuses_versionless_copy_over_known_version(store):
    current = arxiv_paper()  # v2
    store.insert(current)
    unversioned = arxiv_paper(external_id="2610.01234", pdf_url=None, title="Unknown version")
    assert unversioned.version is None
    with pytest.raises(StalePaperError, match="version is unknown"):
        store.upsert(unversioned)
    assert store.get("arxiv:2610.01234") == current


def test_upsert_many_refuses_versionless_copy_and_saves_nothing(store):
    store.insert(arxiv_paper())  # v2
    batch = [pubmed_paper("1"), arxiv_paper(external_id="2610.01234", pdf_url=None)]
    with pytest.raises(StalePaperError, match="version is unknown"):
        store.upsert_many(batch)
    assert "pubmed:1" not in store
    assert store.get("arxiv:2610.01234").version == 2


def test_upsert_versioned_copy_replaces_versionless_stored_copy(store):
    store.insert(arxiv_paper(external_id="2610.01234", pdf_url=None))
    assert store.get("arxiv:2610.01234").version is None
    versioned = arxiv_paper()  # v2
    assert store.upsert(versioned) == "updated"
    assert store.get("arxiv:2610.01234") == versioned


def test_upsert_versionless_copy_replaces_versionless_stored_copy(store):
    store.insert(arxiv_paper(external_id="2610.01234", pdf_url=None))
    changed = arxiv_paper(external_id="2610.01234", pdf_url=None, title="New title")
    assert store.upsert(changed) == "updated"
    assert store.get("arxiv:2610.01234").title == "New title"


def test_upsert_newer_version_replaces_older(store):
    store.insert(arxiv_paper(external_id="2610.01234v1", pdf_url=None))
    newer = arxiv_paper()  # v2
    assert store.upsert(newer) == "updated"
    assert store.get("arxiv:2610.01234") == newer
    newest = arxiv_paper(external_id="2610.01234v10", pdf_url=None)  # 10 > 2 as numbers
    assert store.upsert(newest) == "updated"
    assert store.get("arxiv:2610.01234").version == 10


@pytest.mark.parametrize("external_id", ["2610.01234v2", "2610.01234"])
def test_identical_copy_is_unchanged_with_or_without_version(store, external_id):
    paper = arxiv_paper(external_id=external_id, pdf_url=None)
    store.insert(paper)
    assert store.upsert(arxiv_paper(external_id=external_id, pdf_url=None)) == "unchanged"
    assert store.upsert_many([paper]) == {paper.paper_id: "unchanged"}
    assert store.get(paper.paper_id) == paper


def test_upsert_pubmed_update(store):
    store.insert(pubmed_paper())
    changed = pubmed_paper(abstract="Now with an abstract.", venue="J Sleep Res")
    assert store.upsert(changed) == "updated"
    assert store.get("pubmed:39120411") == changed


# ---- batches and transactions --------------------------------------------------------------


def test_upsert_many_reports_each_result(store):
    store.insert(pubmed_paper("1"))
    store.insert(pubmed_paper("2"))
    results = store.upsert_many(
        [pubmed_paper("1"), pubmed_paper("2", title="Changed"), pubmed_paper("3")]
    )
    assert results == {"pubmed:1": "unchanged", "pubmed:2": "updated", "pubmed:3": "inserted"}
    assert store.count() == 3


def test_upsert_many_accepts_a_generator(store):
    results = store.upsert_many(pubmed_paper(str(n)) for n in (5, 6))
    assert results == {"pubmed:5": "inserted", "pubmed:6": "inserted"}


def test_upsert_many_repeated_id_last_copy_wins(store):
    results = store.upsert_many([pubmed_paper("7"), pubmed_paper("7", title="Second copy")])
    assert results == {"pubmed:7": "inserted"}
    assert store.get("pubmed:7").title == "Second copy"


def test_upsert_many_is_all_or_nothing(store):
    store.insert(arxiv_paper(external_id="2610.01234v3"))
    batch = [pubmed_paper("1"), arxiv_paper(external_id="2610.01234v2"), pubmed_paper("2")]
    with pytest.raises(StalePaperError):
        store.upsert_many(batch)
    assert "pubmed:1" not in store
    assert "pubmed:2" not in store
    assert store.count() == 1


def test_upsert_many_checks_types_before_writing(store):
    with pytest.raises(TypeError, match="PaperRecord"):
        store.upsert_many([pubmed_paper("1"), {"source": "pubmed"}])
    assert store.count() == 0


def test_sqlite_error_mid_batch_is_rolled_back_and_wrapped(store, db_path):
    _damage(
        db_path,
        "CREATE TRIGGER fail_on_two BEFORE INSERT ON papers "
        "WHEN NEW.paper_id = 'pubmed:2' BEGIN SELECT RAISE(ABORT, 'boom'); END",
    )
    with pytest.raises(MetadataStoreError, match="undone") as info:
        store.upsert_many([pubmed_paper("1"), pubmed_paper("2")])
    assert isinstance(info.value.__cause__, sqlite3.Error)
    assert store.count() == 0
    store.insert(pubmed_paper("3"))  # the store still works after a rollback
    assert store.count() == 1


def test_writes_are_committed_immediately(store, db_path):
    store.insert(pubmed_paper())
    other = sqlite3.connect(db_path)
    try:
        assert other.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    finally:
        other.close()


def test_locked_database_raises_store_error(db_path):
    with MetadataStore(db_path, timeout=0) as waiting:
        blocker = sqlite3.connect(db_path, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")  # another program is writing
            with pytest.raises(MetadataStoreError, match="transaction") as info:
                waiting.insert(pubmed_paper())
            assert isinstance(info.value.__cause__, sqlite3.OperationalError)
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        assert waiting.count() == 0
        waiting.insert(pubmed_paper())  # works again once the lock is gone
        assert waiting.count() == 1


# ---- persistence and lifecycle --------------------------------------------------------------


def test_data_survives_closing_and_reopening(db_path):
    paper, other = arxiv_paper(), pubmed_paper()
    with MetadataStore(db_path) as first:
        first.insert(paper)
        first.insert(other)
    with MetadataStore(db_path) as second:
        assert second.get(paper.paper_id) == paper
        assert second.get(other.paper_id) == other
        assert second.count() == 2


def test_parent_folders_are_created(tmp_path):
    path = tmp_path / "a" / "b" / "papers.sqlite3"
    with MetadataStore(path) as opened:
        opened.insert(pubmed_paper())
    assert path.is_file()


def test_in_memory_database_works():
    with MetadataStore(":memory:") as memory:
        memory.insert(pubmed_paper())
        assert memory.count() == 1


def test_context_manager_closes_and_closed_store_refuses_work(db_path):
    with MetadataStore(db_path) as opened:
        assert not opened.closed
    assert opened.closed
    for action in (
        lambda: opened.insert(pubmed_paper()),
        lambda: opened.upsert(pubmed_paper()),
        lambda: opened.get("pubmed:39120411"),
        lambda: opened.list_papers(),
        lambda: opened.count(),
    ):
        with pytest.raises(MetadataStoreError, match="closed"):
            action()


def test_close_is_safe_to_call_twice(db_path):
    opened = MetadataStore(db_path)
    opened.close()
    opened.close()
    assert opened.closed


# ---- invalid input and damaged data ---------------------------------------------------------


@pytest.mark.parametrize("bad", [None, {"source": "pubmed", "external_id": "1"}, "pubmed:1"])
def test_insert_and_upsert_require_paper_record(store, bad):
    with pytest.raises(TypeError, match="PaperRecord"):
        store.insert(bad)
    with pytest.raises(TypeError, match="PaperRecord"):
        store.upsert(bad)
    assert store.count() == 0


@pytest.mark.parametrize("bad", [None, 123, ("pubmed:1",)])
def test_get_requires_string_id(store, bad):
    with pytest.raises(TypeError, match="paper_id"):
        store.get(bad)


def test_folder_path_is_refused(tmp_path):
    with pytest.raises(MetadataStoreError, match="folder"):
        MetadataStore(tmp_path)


def test_file_that_is_not_sqlite_is_refused(tmp_path):
    path = tmp_path / "notes.sqlite3"
    path.write_text("this is not a database " * 50, encoding="utf-8")
    with pytest.raises(MetadataStoreError, match="Cannot open"):
        MetadataStore(path)


def test_unknown_schema_version_is_refused(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    with pytest.raises(MetadataStoreError, match="schema version 99"):
        MetadataStore(db_path)


def _damage(db_path, sql: str) -> None:
    """Change the database behind the store's back, as a bug or another tool might."""
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(sql)
    finally:
        conn.close()


def test_row_breaking_the_peer_review_rule_fails_loudly(store, db_path):
    store.insert(arxiv_paper())
    _damage(db_path, "UPDATE papers SET peer_reviewed = 1")  # no journal_ref
    with pytest.raises(MetadataStoreError, match="not a valid PaperRecord"):
        store.get("arxiv:2610.01234")
    with pytest.raises(MetadataStoreError):
        store.list_papers()


def test_row_with_broken_author_list_fails_loudly(store, db_path):
    store.insert(arxiv_paper())
    _damage(db_path, "UPDATE papers SET authors = 'not json'")
    with pytest.raises(MetadataStoreError, match="not a valid PaperRecord"):
        store.get("arxiv:2610.01234")


def test_database_constraints_reject_impossible_values(store, db_path):
    store.insert(pubmed_paper())
    with pytest.raises(sqlite3.IntegrityError):
        _damage(db_path, "UPDATE papers SET source = 'biorxiv'")
    with pytest.raises(sqlite3.IntegrityError):
        _damage(db_path, "UPDATE papers SET peer_reviewed = 2")
