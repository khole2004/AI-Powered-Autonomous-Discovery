"""
Module 4 - Multimodal Ingestion: PDF TEXT and TEXT-TABLE extraction.

This module is responsible for the *textual* content of a research PDF:

  * `extract_text_from_pdf`   - plain page text (unchanged original behaviour).
  * `extract_tables_from_pdf` - text-based tables (rows and cells) detected with
                                PyMuPDF's built-in table finder.

Figures, embedded images and vector charts are handled by the companion module
`figure_extractor.py`. Keeping the two apart means each file has one clear job:
this file turns a PDF into text and table rows; the other turns it into images.

Tables that are actually scanned/screenshot images (no selectable text) cannot
be read here - `figure_extractor.detect_tables` records those separately as
needing OCR or manual review, so they are never silently lost.

Structured output
-----------------
  * `parse_pdf`        - text (per page, page numbers preserved) + text tables
                         + document metadata in ONE predictable JSON-ready dict.
                         It never raises for a bad PDF: problems are reported
                         in `status` / `errors` so a pipeline can carry on.
  * `save_parsed_pdf`  - write that dict to a JSON file.

The lower-level `extract_*` functions keep their original behaviour and raise
FileNotFoundError / ValueError for unusable input.

Run directly (defaults to the bundled sample paper):

    python src/multimodal/pdf_parser.py [PDF] [--out-dir DIR]
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

# Version of the parse_pdf() output format (provisional, Module 4 internal).
PARSER_OUTPUT_VERSION = "module4-pdf-parse-v0"

# PDF metadata keys copied into the structured output (all may be empty).
METADATA_KEYS = ("title", "author", "subject", "keywords", "creator",
                 "producer", "creationDate", "modDate", "format")


def _open_pdf(pdf_path: Path) -> "pymupdf.Document":
    """
    Open a PDF safely, turning every failure into a clear, documented error.

    Raises
    ------
    FileNotFoundError  the path is missing or is not a file.
    ValueError         empty, corrupted, not a PDF, password-protected, or
                       without any pages.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Not a file: {pdf_path}")
    if pdf_path.stat().st_size == 0:
        raise ValueError(f"PDF file is empty (0 bytes): {pdf_path}")

    try:
        pdf = pymupdf.open(pdf_path)
    except Exception as error:
        raise ValueError(f"Could not open PDF (corrupted or not a PDF): "
                         f"{pdf_path} ({error})") from error

    if not pdf.is_pdf:
        pdf.close()
        raise ValueError(f"File is not a PDF document: {pdf_path}")
    if pdf.needs_pass:
        pdf.close()
        raise ValueError(f"PDF is password-protected and cannot be read: "
                         f"{pdf_path}")
    if pdf.page_count == 0:
        # A truncated or damaged file (e.g. an interrupted download) opens
        # only after PyMuPDF repairs it, and then shows 0 pages. Say so,
        # instead of implying the PDF is merely empty.
        damaged = pdf.is_repaired
        pdf.close()
        if damaged:
            raise ValueError(f"PDF has no readable pages - the file is "
                             f"corrupted or truncated: {pdf_path}")
        raise ValueError(f"PDF has no pages: {pdf_path}")
    return pdf


def extract_text_from_pdf(pdf_path):
    """
    Extract plain text from a research PDF, one record per page.

    Returns ``[{"page_number": 1, "text": "..."}, ...]`` with 1-based page
    numbers. A page without selectable text (e.g. a scanned image) gives
    ``"text": ""``.

    Raises FileNotFoundError for a missing path and ValueError for a file that
    is empty, corrupted, not a PDF, or password-protected.
    """

    pdf_path = Path(pdf_path)

    extracted_pages = []

    with _open_pdf(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text()

            extracted_pages.append({
                "page_number": page_number,
                "text": text
            })

    return extracted_pages


def _clean_cell(cell):
    """
    Tidy one table cell.

    PyMuPDF returns a cell as a string (or None for an empty cell) and often
    keeps the hard line breaks that existed in the PDF. We turn None into an
    empty string and collapse any internal whitespace into single spaces so the
    rows are easy to read and store.
    """

    if cell is None:
        return ""

    return " ".join(cell.split())


def _read_table_cells(page, table, page_words):
    """
    Read every cell of a detected table as clean text.

    Why not just call `table.extract()`? In the installed PyMuPDF version it
    assembles cell characters in the wrong order and splits decimal points
    off numbers - "0.91" comes back as "091 ." and "87.9%" as "879% .".
    That silently corrupts exactly the numbers the statistical critic needs.

    Instead we use the table finder only for the cell GEOMETRY (each cell's
    rectangle) and fill the cells ourselves from the page's word list:

      * `page_words` comes from ONE call to `page.get_text("words")`, the same
        extraction that produces the page's plain text, so a cell reads exactly
        like the page text does. (Reading each cell with `get_text(clip=...)`
        was tried and rejected: on the sample paper it leaks an invisible
        typesetting glyph, turning "104" into "104i".)
      * A word belongs to a cell when the word's CENTRE lies inside the cell,
        so a word that merely touches a cell border never leaks into the
        neighbouring cell.
      * Words keep their original reading order (block, line, word number).

    If the cell geometry is unavailable we fall back to `table.extract()`.

    Returns a list of rows, each a list of cell strings ("" for empty cells).
    """

    try:
        rows = []
        for row in table.rows:
            cells = []
            for cell_box in row.cells:
                if cell_box is None:
                    # Merged/empty cell - keep the column count intact.
                    cells.append("")
                    continue

                cell_rect = pymupdf.Rect(cell_box)
                inside = []
                for word in page_words:
                    # word = (x0, y0, x1, y1, text, block_no, line_no, word_no)
                    centre = pymupdf.Point((word[0] + word[2]) / 2,
                                           (word[1] + word[3]) / 2)
                    if cell_rect.contains(centre):
                        inside.append(word)

                inside.sort(key=lambda w: (w[5], w[6], w[7]))
                cells.append(_clean_cell(" ".join(w[4] for w in inside)))
            rows.append(cells)
        return rows

    except Exception:
        # Fallback: less accurate for decimals, but better than nothing.
        return [[_clean_cell(cell) for cell in row] for row in table.extract()]


def extract_tables_from_pdf(pdf_path):
    """
    Extract TEXT-BASED tables from a research PDF.

    Uses PyMuPDF's `page.find_tables()`, which locates tables by their ruling
    lines and text alignment and reads back the cell contents. This only works
    for tables whose numbers and labels are real, selectable text - a table
    stored as a flat image has no text to find and will simply not be detected
    here (see `figure_extractor.detect_tables` for how those are flagged).

    Parameters
    ----------
    pdf_path : str | Path
        Path to the PDF file.

    Returns
    -------
    list[dict]
        One dictionary per detected table, in page order:

            {
                "page_number": 5,              # 1-based
                "table_index": 0,              # 0-based, within that page
                "bbox": [325.0, 86.0, 549.0, 141.0],   # on-page box, points
                "row_count": 2,
                "col_count": 3,
                "rows": [["Dataset", "LaTeX", "XML"], ...],  # cleaned cells
            }

        An empty list means no text-based table was found, which is a normal
        result (the paper may have none, or its tables may be images).

    Raises
    ------
    FileNotFoundError
        If `pdf_path` does not exist or is not a file.
    ValueError
        If the file cannot be opened, or is not a PDF. (PyMuPDF will happily
        open a plain .txt file and "find" nonsense tables in it, so we refuse
        anything that is not a real PDF.)
    """

    pdf_path = Path(pdf_path)
    pdf = _open_pdf(pdf_path)

    extracted_tables = []

    with pdf:

        for page_number, page in enumerate(pdf, start=1):

            # find_tables() can fail on an unusual page; one bad page should
            # never stop the whole document, so we guard it.
            try:
                found = page.find_tables()
            except Exception:
                continue

            # Only pay for word extraction on pages that have a table.
            page_words = page.get_text("words") if found.tables else []

            for table_index, table in enumerate(found.tables):

                clean_rows = _read_table_cells(page, table, page_words)

                extracted_tables.append({
                    "page_number": page_number,
                    "table_index": table_index,
                    "bbox": [round(value, 1) for value in table.bbox],
                    "row_count": table.row_count,
                    "col_count": table.col_count,
                    "rows": clean_rows,
                })

    return extracted_tables


# ===========================================================================
# Structured (JSON) output
# ===========================================================================

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _error_record(stage: str, error: BaseException) -> dict:
    return {"stage": stage, "type": type(error).__name__, "message": str(error)}


def parse_pdf(pdf_path, include_tables: bool = True,
              generated_at: str | None = None) -> dict[str, Any]:
    """
    Parse a PDF into ONE predictable, JSON-serialisable dictionary.

    Unlike the `extract_*` functions this NEVER raises for a bad PDF: a
    missing, empty, corrupted, non-PDF or password-protected file gives
    ``status == "error"`` with the reason in ``errors``, and every key is
    still present (lists empty, counts 0, unknowns None).

    Returns
    -------
    {
      "parser_version": "module4-pdf-parse-v0",
      "generated_at": ISO-8601 UTC timestamp,
      "source_pdf": str, "file_name": str,
      "status": "ok" | "partial" | "error",
          ok      - text (and tables, if requested) extracted
          partial - text extracted, but table extraction failed
          error   - the PDF could not be read at all
      "page_count": int,
      "metadata": {title, author, ... (None when empty)} | None,
      "pages": [{"page_number": 1, "text": str, "char_count": int,
                 "word_count": int, "has_text": bool}],
      "pages_without_text": [page numbers with no selectable text - possibly
                             scanned pages that would need OCR],
      "tables": [records from extract_tables_from_pdf]  (text-based only),
      "table_extraction": "completed" | "not_requested" | "failed",
      "summary": {"pages", "pages_with_text", "characters", "words",
                  "text_tables"},
      "errors": [{"stage", "type", "message"}],
    }
    """
    pdf_path = Path(pdf_path)
    result: dict[str, Any] = {
        "parser_version": PARSER_OUTPUT_VERSION,
        "generated_at": generated_at or _now(),
        "source_pdf": str(pdf_path),
        "file_name": pdf_path.name,
        "status": "error",
        "page_count": 0,
        "metadata": None,
        "pages": [],
        "pages_without_text": [],
        "tables": [],
        "table_extraction": "not_requested",
        "summary": {"pages": 0, "pages_with_text": 0, "characters": 0,
                    "words": 0, "text_tables": 0},
        "errors": [],
    }

    try:
        with _open_pdf(pdf_path) as pdf:
            raw_meta = pdf.metadata or {}
            result["metadata"] = {key: (raw_meta.get(key) or None)
                                  for key in METADATA_KEYS}
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text()
                result["pages"].append({
                    "page_number": page_number,
                    "text": text,
                    "char_count": len(text),
                    "word_count": len(text.split()),
                    "has_text": bool(text.strip()),
                })
    except (FileNotFoundError, ValueError) as error:
        result["errors"].append(_error_record("open", error))
        return result
    except Exception as error:                       # unexpected PyMuPDF failure
        result["errors"].append(_error_record("text", error))
        result["pages"] = []
        return result

    result["status"] = "ok"
    result["page_count"] = len(result["pages"])
    result["pages_without_text"] = [p["page_number"] for p in result["pages"]
                                    if not p["has_text"]]

    if include_tables:
        try:
            result["tables"] = extract_tables_from_pdf(pdf_path)
            result["table_extraction"] = "completed"
        except Exception as error:
            result["table_extraction"] = "failed"
            result["status"] = "partial"
            result["errors"].append(_error_record("tables", error))

    result["summary"] = {
        "pages": result["page_count"],
        "pages_with_text": sum(p["has_text"] for p in result["pages"]),
        "characters": sum(p["char_count"] for p in result["pages"]),
        "words": sum(p["word_count"] for p in result["pages"]),
        "text_tables": len(result["tables"]),
    }
    return result


def parsed_pdf_to_json(result: dict, indent: int = 2) -> str:
    """The parse_pdf() result as a JSON string (non-ASCII kept as-is)."""
    return json.dumps(result, indent=indent, ensure_ascii=False)


def save_parsed_pdf(result: dict, path) -> Path:
    """Write a parse_pdf() result to a JSON file (folders created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(parsed_pdf_to_json(result), encoding="utf-8")
    return path


def _write_text_outputs(result: dict, out_dir: Path) -> tuple[Path, Path]:
    """The original human-readable .txt outputs, kept for compatibility."""
    text_path = out_dir / "extracted_text.txt"
    with open(text_path, "w", encoding="utf-8") as file:
        for page in result["pages"]:
            file.write(f"\n--- Page {page['page_number']} ---\n")
            file.write(page["text"])
            file.write("\n")

    tables_path = out_dir / "extracted_tables.txt"
    with open(tables_path, "w", encoding="utf-8") as file:
        for table in result["tables"]:
            file.write(f"\n--- Table on page {table['page_number']} "
                       f"(index {table['table_index']}, "
                       f"{table['row_count']}x{table['col_count']}) ---\n")
            for row in table["rows"]:
                file.write(" | ".join(row))
                file.write("\n")
    return text_path, tables_path


def main(argv=None) -> int:
    """Command line: parse one PDF, write JSON (+ the legacy .txt files)."""
    project_root = Path(__file__).resolve().parents[2]
    default_pdf = project_root / "sample_pdfs" / "sample_paper1.pdf"

    parser = argparse.ArgumentParser(
        description="Extract page text and text-based tables from a PDF.")
    parser.add_argument("pdf", nargs="?", default=str(default_pdf),
                        help="PDF to parse (default: sample_pdfs/sample_paper1.pdf)")
    parser.add_argument("--out-dir", default=None,
                        help="output folder (default: the PDF's folder)")
    parser.add_argument("--no-tables", action="store_true",
                        help="skip text-table extraction")
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir) if args.out_dir else pdf_path.parent
    result = parse_pdf(pdf_path, include_tables=not args.no_tables)

    if result["status"] == "error":
        for error in result["errors"]:
            print(f"ERROR: {error['message']}")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = save_parsed_pdf(result, out_dir / "extracted_text.json")
    text_path, tables_path = _write_text_outputs(result, out_dir)

    summary = result["summary"]
    print(f"Parsed: {pdf_path}  (status: {result['status']})")
    print(f"Pages: {summary['pages']}  with text: {summary['pages_with_text']}  "
          f"words: {summary['words']}")
    if result["pages_without_text"]:
        print(f"Pages without selectable text (may need OCR): "
              f"{result['pages_without_text']}")
    print(f"Text-based tables: {summary['text_tables']}")
    for table in result["tables"]:
        print(f"  page {table['page_number']}: "
              f"{table['row_count']} rows x {table['col_count']} cols")
    for error in result["errors"]:
        print(f"WARNING [{error['stage']}]: {error['message']}")
    print(f"JSON  : {json_path}")
    print(f"Text  : {text_path}")
    print(f"Tables: {tables_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
