"""Module 2 paper metadata store: saves `PaperRecord`s in a local SQLite file.

One row per paper, keyed by `paper_id`, so the same paper is never stored twice.
Uses only Python's built-in `sqlite3`.

    with MetadataStore("data/processed/papers.sqlite3") as store:
        store.upsert(paper)                  # "inserted", "updated" or "unchanged"
        same = store.get("arxiv:2610.01234")

Rules:

* `insert` refuses a paper that is already stored; `upsert` inserts or replaces it.
* Once an ArXiv paper is stored with a known version, it can only be replaced by
  the same or a newer version. An older version, or a copy with no version, is
  refused (`StalePaperError`), so a re-fetch of an old or unversioned link cannot
  overwrite known newer metadata. A stored copy without a version can be replaced
  by any copy.
* Every write runs in its own transaction: it is saved completely or not at all.
  `upsert_many` saves a whole batch in one transaction.
* Every row read back is re-validated as a `PaperRecord`, so a damaged database
  fails loudly instead of returning bad data.
"""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from ingestion.models import PaperRecord

DEFAULT_DB_PATH = Path("data/processed/papers.sqlite3")  # gitignored folder
SCHEMA_VERSION = 1

UpsertResult = Literal["inserted", "updated", "unchanged"]

# Same order as PaperRecord's fields. A test checks that the two stay in sync.
COLUMNS: tuple[str, ...] = (
    "paper_id",
    "source",
    "external_id",
    "version",
    "title",
    "authors",
    "abstract",
    "published",
    "updated",
    "url",
    "pdf_url",
    "doi",
    "journal_ref",
    "venue",
    "categories",
    "peer_reviewed",
    "fetched_at",
)
_LIST_COLUMNS = ("authors", "categories")  # stored as JSON arrays to keep their order

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id      TEXT PRIMARY KEY NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('arxiv', 'pubmed')),
    external_id   TEXT NOT NULL,
    version       INTEGER CHECK (version IS NULL OR version >= 1),
    title         TEXT NOT NULL,
    authors       TEXT NOT NULL,
    abstract      TEXT NOT NULL,
    published     TEXT NOT NULL,
    updated       TEXT,
    url           TEXT NOT NULL,
    pdf_url       TEXT,
    doi           TEXT,
    journal_ref   TEXT,
    venue         TEXT,
    categories    TEXT NOT NULL,
    peer_reviewed INTEGER NOT NULL CHECK (peer_reviewed IN (0, 1)),
    fetched_at    TEXT
)
"""


class MetadataStoreError(Exception):
    """Any problem opening, reading or writing the metadata database."""


class DuplicatePaperError(MetadataStoreError):
    """`insert` was given a paper whose `paper_id` is already stored."""


class StalePaperError(MetadataStoreError):
    """An update would replace a known ArXiv version with an older or unknown one."""


def _to_row(paper: PaperRecord) -> tuple[Any, ...]:
    """PaperRecord -> values in COLUMNS order (lists as JSON, bool as 0/1)."""
    data = paper.model_dump()
    for name in _LIST_COLUMNS:
        data[name] = json.dumps(list(data[name]), ensure_ascii=False)
    data["peer_reviewed"] = int(data["peer_reviewed"])
    return tuple(data[name] for name in COLUMNS)


def _from_row(row: tuple[Any, ...]) -> PaperRecord:
    """Database row -> validated PaperRecord. Raises MetadataStoreError if damaged."""
    data = dict(zip(COLUMNS, row, strict=True))
    try:
        for name in _LIST_COLUMNS:
            data[name] = json.loads(data[name])
        data["peer_reviewed"] = bool(data["peer_reviewed"])
        return PaperRecord.model_validate(data)
    except (ValueError, TypeError, ValidationError) as exc:
        raise MetadataStoreError(
            f"Stored row for {data.get('paper_id')!r} is not a valid PaperRecord: {exc}"
        ) from exc


def _require_paper(paper: object) -> PaperRecord:
    if not isinstance(paper, PaperRecord):
        raise TypeError(f"Expected a PaperRecord, got {type(paper).__name__}")
    return paper


class MetadataStore:
    """SQLite-backed store of `PaperRecord`s. Use it as a context manager.

    `path` is a file path, or ":memory:" for a throwaway in-memory database.
    The parent folder is created if it does not exist. `timeout` is how many seconds
    to wait for another program that is writing to the same file.
    """

    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        self.path = path if str(path) == ":memory:" else Path(path)
        if isinstance(self.path, Path):
            if self.path.is_dir():
                raise MetadataStoreError(f"Database path is a folder: {self.path}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        try:
            # isolation_level=None: no hidden transactions; _transaction() runs them.
            self._conn = sqlite3.connect(str(self.path), timeout=timeout, isolation_level=None)
            self._prepare()
        except (sqlite3.Error, MetadataStoreError) as exc:
            self.close()
            raise MetadataStoreError(f"Cannot open metadata database {path}: {exc}") from exc

    # ---- connection lifecycle -------------------------------------------------------------

    def _prepare(self) -> None:
        """Create the table on first use; refuse a database from an unknown schema version."""
        with self._transaction() as conn:
            found = conn.execute("PRAGMA user_version").fetchone()[0]
            if found not in (0, SCHEMA_VERSION):
                raise MetadataStoreError(
                    f"Database schema version {found} is not supported (expected {SCHEMA_VERSION})"
                )
            conn.execute(_CREATE_TABLE)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None

    @property
    def closed(self) -> bool:
        return self._conn is None

    def __enter__(self) -> "MetadataStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            raise MetadataStoreError("The metadata store is closed")
        return self._conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Commit if the block succeeds, roll back everything if it raises.

        SQLite errors (locked file, full disk, damaged database) are re-raised as
        MetadataStoreError; other errors (e.g. DuplicatePaperError) pass through.
        """
        conn = self._connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            raise MetadataStoreError(f"Cannot start a database transaction: {exc}") from exc
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            if isinstance(exc, sqlite3.Error):
                raise MetadataStoreError(f"Database write failed and was undone: {exc}") from exc
            raise

    # ---- writing ------------------------------------------------------------------------------

    def insert(self, paper: PaperRecord) -> None:
        """Add a new paper. Raises DuplicatePaperError if its paper_id is already stored."""
        paper = _require_paper(paper)
        with self._transaction() as conn:
            if self._get(conn, paper.paper_id) is not None:
                raise DuplicatePaperError(f"Paper {paper.paper_id!r} is already stored")
            self._write(conn, paper, replace=False)

    def upsert(self, paper: PaperRecord) -> UpsertResult:
        """Add the paper, or replace the stored copy with this one.

        Returns "inserted", "updated", or "unchanged" (identical copy, nothing written).
        The new copy replaces every field; fields it leaves empty become empty.
        Raises StalePaperError if the stored ArXiv copy has a version and this copy's
        version is older or missing.
        """
        paper = _require_paper(paper)
        with self._transaction() as conn:
            return self._upsert(conn, paper)

    def upsert_many(self, papers: Iterable[PaperRecord]) -> dict[str, UpsertResult]:
        """Upsert a batch in one transaction: if any paper fails, none are saved.

        Returns {paper_id: result}. A paper_id repeated in the batch is upserted in order,
        so the last copy wins (an older or unversioned ArXiv copy still raises
        StalePaperError).
        """
        papers = [_require_paper(p) for p in papers]
        results: dict[str, UpsertResult] = {}
        with self._transaction() as conn:
            for paper in papers:
                result = self._upsert(conn, paper)
                if results.get(paper.paper_id) == "inserted":
                    result = "inserted"  # inserted earlier in this same batch
                results[paper.paper_id] = result
        return results

    def _upsert(self, conn: sqlite3.Connection, paper: PaperRecord) -> UpsertResult:
        stored = self._get(conn, paper.paper_id)
        if stored is None:
            self._write(conn, paper, replace=False)
            return "inserted"
        if stored == paper:
            return "unchanged"
        if stored.version is not None:
            if paper.version is None:
                raise StalePaperError(
                    f"Refusing to replace {paper.paper_id!r} v{stored.version} "
                    "with a copy whose version is unknown"
                )
            if paper.version < stored.version:
                raise StalePaperError(
                    f"Refusing to replace {paper.paper_id!r} v{stored.version} "
                    f"with older v{paper.version}"
                )
        self._write(conn, paper, replace=True)
        return "updated"

    @staticmethod
    def _write(conn: sqlite3.Connection, paper: PaperRecord, *, replace: bool) -> None:
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        placeholders = ", ".join("?" for _ in COLUMNS)
        conn.execute(
            f"{verb} INTO papers ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            _to_row(paper),
        )

    # ---- reading ------------------------------------------------------------------------------

    @staticmethod
    def _query(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        try:
            return conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise MetadataStoreError(f"Database read failed: {exc}") from exc

    @classmethod
    def _get(cls, conn: sqlite3.Connection, paper_id: str) -> PaperRecord | None:
        rows = cls._query(
            conn, f"SELECT {', '.join(COLUMNS)} FROM papers WHERE paper_id = ?", (paper_id,)
        )
        return _from_row(rows[0]) if rows else None

    def get(self, paper_id: str) -> PaperRecord | None:
        """The stored paper with this paper_id, or None if there is none."""
        if not isinstance(paper_id, str):
            raise TypeError(f"paper_id must be a string, got {type(paper_id).__name__}")
        return self._get(self._connection(), paper_id)

    def get_many(self, paper_ids: Iterable[str]) -> dict[str, PaperRecord]:
        """{paper_id: paper} for the ids that are stored; missing ids are left out."""
        found: dict[str, PaperRecord] = {}
        for paper_id in paper_ids:
            paper = self.get(paper_id)
            if paper is not None:
                found[paper_id] = paper
        return found

    def list_papers(self) -> list[PaperRecord]:
        """Every stored paper, sorted by paper_id."""
        rows = self._query(
            self._connection(), f"SELECT {', '.join(COLUMNS)} FROM papers ORDER BY paper_id"
        )
        return [_from_row(row) for row in rows]

    def count(self) -> int:
        return self._query(self._connection(), "SELECT COUNT(*) FROM papers")[0][0]

    def __contains__(self, paper_id: object) -> bool:
        if not isinstance(paper_id, str):
            return False
        rows = self._query(
            self._connection(), "SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)
        )
        return bool(rows)

    def __len__(self) -> int:
        return self.count()
