"""Command-line interface for Module 2 ingestion: `python -m ingestion`.

    python -m ingestion arxiv  --query 'all:"sleep memory"' --max-results 25 [--dry-run]
    python -m ingestion pubmed --query "sleep memory consolidation" --max-results 25
    python -m ingestion ids    --arxiv 2610.01234v2 --pubmed 39120411
    python -m ingestion stats

Papers are saved in the SQLite metadata store (`--db`, else the INGEST_DB_PATH
environment variable, else data/processed/papers.sqlite3). A JSON summary is
printed. Exit code: 0 success, 1 ingestion error, 2 bad command-line arguments.

Vectors are NOT saved by these commands: the only vector store so far is
in-memory and would be lost when the command exits. Vectors are rebuilt from the
SQLite database when needed (`IngestionPipeline.with_memory_store`). A persistent
vector backend, and a `sync` command for it, come later (Task 12).

PubMed settings come from environment variables (or a .env file), never from
command-line flags, and are never printed: NCBI_API_KEY (optional, allows 10
requests/s), NCBI_EMAIL (NCBI asks every tool to send a contact address; use a
shared project address) and NCBI_TOOL.
"""

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, get_args

from dotenv import load_dotenv

from ingestion.arxiv_client import ArxivClient, ArxivClientError
from ingestion.arxiv_client import SortBy as ArxivSortBy
from ingestion.metadata_store import DEFAULT_DB_PATH, MetadataStore, MetadataStoreError
from ingestion.pipeline import IngestionError, IngestionPipeline
from ingestion.pubmed_client import DEFAULT_TOOL, PubMedClient, PubMedClientError
from ingestion.pubmed_client import SortBy as PubMedSortBy

logger = logging.getLogger(__name__)

DB_PATH_ENV = "INGEST_DB_PATH"
VECTOR_NOTE = (
    "Vectors were not saved: the vector store is memory-only until a persistent backend "
    "is added. They are rebuilt from this SQLite database when needed."
)


def _int_at_least(minimum: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db",
        type=Path,
        default=None,
        help=f"SQLite metadata database (default: ${DB_PATH_ENV} or {DEFAULT_DB_PATH}).",
    )
    common.add_argument("-v", "--verbose", action="store_true", help="Show progress logs.")

    parser = argparse.ArgumentParser(
        prog="ingestion",
        description="Fetch ArXiv/PubMed papers into the Module 2 metadata store.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    for name, sort_choices, help_text in (
        ("arxiv", get_args(ArxivSortBy), "Search ArXiv (its own query syntax, e.g. ti:, abs:)."),
        ("pubmed", get_args(PubMedSortBy), "Search PubMed (normal PubMed query syntax)."),
    ):
        sub = commands.add_parser(name, parents=[common], help=help_text, description=help_text)
        sub.add_argument("--query", required=True, help="Search query.")
        sub.add_argument(
            "--max-results",
            type=_int_at_least(1),
            default=None,
            help="Papers to fetch (default: the client's default).",
        )
        sub.add_argument("--start", type=_int_at_least(0), default=0, help="Result offset.")
        sub.add_argument("--sort-by", choices=sort_choices, default="relevance")
        sub.add_argument("--dry-run", action="store_true", help="Fetch and report; save nothing.")

    ids = commands.add_parser(
        "ids", parents=[common], help="Fetch specific papers by ArXiv id and/or PMID."
    )
    ids.add_argument("--arxiv", nargs="+", action="extend", default=[], metavar="ID")
    ids.add_argument("--pubmed", nargs="+", action="extend", default=[], metavar="PMID")
    ids.add_argument("--dry-run", action="store_true", help="Fetch and report; save nothing.")

    commands.add_parser("stats", parents=[common], help="Show what the database holds.")
    return parser


def make_pubmed_client(environ: Mapping[str, str]) -> PubMedClient:
    """A PubMedClient configured from NCBI_API_KEY, NCBI_EMAIL and NCBI_TOOL."""

    def setting(name: str) -> str | None:
        value = environ.get(name, "").strip()
        return value or None

    email = setting("NCBI_EMAIL")
    if email is None:
        logger.warning("NCBI_EMAIL is not set; NCBI asks every tool to send a contact address.")
    return PubMedClient(
        api_key=setting("NCBI_API_KEY"),
        email=email,
        tool=setting("NCBI_TOOL") or DEFAULT_TOOL,
    )


def _pubmed_settings(client: Any) -> dict[str, str]:
    """Only whether each setting is present; never the values."""
    return {
        "api_key": "set" if getattr(client, "api_key", None) else "not set",
        "email": "set" if getattr(client, "email", None) else "not set",
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    arxiv_client: Any = None,
    pubmed_client: Any = None,
    stdout: TextIO | None = None,
) -> int:
    """Run the CLI. Tests pass fake clients; normal use builds real ones."""
    args = build_parser().parse_args(argv)
    if args.command == "ids" and not (args.arxiv or args.pubmed):
        build_parser().error("ids needs --arxiv and/or --pubmed")
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    load_dotenv(override=False)
    db_path = args.db or Path(os.environ.get(DB_PATH_ENV, "").strip() or DEFAULT_DB_PATH)

    output: dict[str, Any] = {"command": args.command, "db": str(db_path)}
    code = 0
    try:
        with MetadataStore(db_path) as store:
            pipeline = IngestionPipeline(store)
            if args.command == "stats":
                output.update(status="ok", **pipeline.stats())
            else:
                summary_extra: dict[str, Any] = {}
                if args.command == "arxiv":
                    summary = pipeline.ingest_arxiv(
                        arxiv_client or ArxivClient(),
                        args.query,
                        max_results=args.max_results,
                        start=args.start,
                        sort_by=args.sort_by,
                        dry_run=args.dry_run,
                    )
                elif args.command == "pubmed":
                    client = pubmed_client or make_pubmed_client(os.environ)
                    summary_extra["pubmed_settings"] = _pubmed_settings(client)
                    summary = pipeline.ingest_pubmed(
                        client,
                        args.query,
                        max_results=args.max_results,
                        start=args.start,
                        sort_by=args.sort_by,
                        dry_run=args.dry_run,
                    )
                else:
                    client = None
                    if args.pubmed:
                        client = pubmed_client or make_pubmed_client(os.environ)
                        summary_extra["pubmed_settings"] = _pubmed_settings(client)
                    summary = pipeline.ingest_ids(
                        arxiv_client=(arxiv_client or ArxivClient()) if args.arxiv else None,
                        arxiv_ids=args.arxiv,
                        pubmed_client=client,
                        pmids=args.pubmed,
                        dry_run=args.dry_run,
                    )
                output.update(
                    status="ok",
                    **summary_extra,
                    summary=summary.to_dict(),
                    note=VECTOR_NOTE,
                )
    except IngestionError as exc:
        output.update(status="error", stage=exc.stage, error=str(exc))
        code = 1
    except (ArxivClientError, PubMedClientError) as exc:
        output.update(status="error", stage="fetch", error=f"{exc} (nothing was saved)")
        code = 1
    except MetadataStoreError as exc:
        output.update(status="error", stage="metadata", error=str(exc))
        code = 1
    except ValueError as exc:
        output.update(status="error", stage="input", error=f"{exc} (nothing was saved)")
        code = 1

    print(json.dumps(output, indent=2), file=stdout or sys.stdout)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
