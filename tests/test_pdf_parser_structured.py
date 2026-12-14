"""
Tests for the structured (JSON) output of src/multimodal/pdf_parser.py and
for the hardened PDF-open checks shared by pdf_parser and figure_extractor
(empty, corrupted, password-protected and page-less files).

Run from the project root:

    python -m unittest discover -s tests -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pdf_fixtures as fx  # also puts src/ on sys.path

from multimodal import figure_extractor as fe
from multimodal import pdf_parser as pp
from schema_validator import load_schema, validate

OUTPUT_SCHEMA = load_schema(fx.PROJECT_ROOT / "src" / "schemas"
                            / "module4_output_schema.json")
DOCUMENT_SCHEMA = {"$ref": "#/$defs/document", "$defs": OUTPUT_SCHEMA["$defs"]}

RESULT_KEYS = {"parser_version", "generated_at", "source_pdf", "file_name",
               "status", "page_count", "metadata", "pages",
               "pages_without_text", "tables", "table_extraction", "summary",
               "errors"}


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class TestParsePdfValid(TempDir):

    def test_single_page_result_shape(self):
        result = pp.parse_pdf(fx.make_text_pdf(self.dir / "a.pdf", ["hello world"]))
        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["page_count"], 1)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["parser_version"], pp.PARSER_OUTPUT_VERSION)
        self.assertEqual(result["file_name"], "a.pdf")
        self.assertEqual(validate(result, DOCUMENT_SCHEMA), [])

    def test_multiple_pages_keep_numbers_and_text(self):
        pdf = fx.make_text_pdf(self.dir / "m.pdf", ["alpha one", "beta two", "gamma three"])
        result = pp.parse_pdf(pdf)
        self.assertEqual([p["page_number"] for p in result["pages"]], [1, 2, 3])
        for page, word in zip(result["pages"], ("alpha", "beta", "gamma")):
            self.assertIn(word, page["text"])
            self.assertTrue(page["has_text"])
            self.assertEqual(page["char_count"], len(page["text"]))
            self.assertEqual(page["word_count"], len(page["text"].split()))
        self.assertNotIn("beta", result["pages"][0]["text"])
        self.assertEqual(result["summary"]["pages"], 3)
        self.assertEqual(result["summary"]["pages_with_text"], 3)
        self.assertEqual(result["summary"]["words"],
                         sum(p["word_count"] for p in result["pages"]))

    def test_pages_without_text_are_flagged_not_dropped(self):
        result = pp.parse_pdf(fx.make_blank_page_pdf(self.dir / "blank.pdf", pages=2))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(result["pages_without_text"], [1, 2])
        self.assertFalse(any(p["has_text"] for p in result["pages"]))
        self.assertEqual(result["summary"]["words"], 0)

    def test_text_tables_are_included(self):
        pdf = fx.make_grid_table_pdf(self.dir / "t.pdf", [["A", "B"], ["0.91", "87.9%"]])
        result = pp.parse_pdf(pdf)
        self.assertEqual(result["table_extraction"], "completed")
        self.assertEqual(len(result["tables"]), 1)
        self.assertEqual(result["tables"][0]["rows"], [["A", "B"], ["0.91", "87.9%"]])
        self.assertEqual(result["summary"]["text_tables"], 1)
        self.assertEqual(validate(result, DOCUMENT_SCHEMA), [])

    def test_tables_can_be_switched_off(self):
        pdf = fx.make_grid_table_pdf(self.dir / "t.pdf", [["A", "B"], ["1", "2"]])
        result = pp.parse_pdf(pdf, include_tables=False)
        self.assertEqual(result["table_extraction"], "not_requested")
        self.assertEqual(result["tables"], [])

    def test_failed_table_step_gives_partial_with_text_kept(self):
        pdf = fx.make_text_pdf(self.dir / "p.pdf", ["still readable"])
        with mock.patch.object(pp, "extract_tables_from_pdf",
                               side_effect=RuntimeError("table finder crashed")):
            result = pp.parse_pdf(pdf)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["table_extraction"], "failed")
        self.assertIn("still readable", result["pages"][0]["text"])
        self.assertEqual(result["errors"][0]["stage"], "tables")
        self.assertIn("table finder crashed", result["errors"][0]["message"])

    def test_metadata_is_present_with_none_for_empty_values(self):
        result = pp.parse_pdf(fx.make_text_pdf(self.dir / "a.pdf", ["x"]))
        self.assertEqual(set(result["metadata"]), set(pp.METADATA_KEYS))
        self.assertIsNone(result["metadata"]["author"])        # never invented

    def test_fixed_timestamp_and_json_round_trip(self):
        result = pp.parse_pdf(fx.make_text_pdf(self.dir / "a.pdf", ["x"]),
                              generated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(result["generated_at"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(json.loads(pp.parsed_pdf_to_json(result)), result)
        saved = pp.save_parsed_pdf(result, self.dir / "deep" / "out.json")
        self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), result)

    def test_input_file_is_unchanged(self):
        pdf = fx.make_text_pdf(self.dir / "a.pdf", ["x"])
        before = pdf.read_bytes()
        pp.parse_pdf(pdf)
        self.assertEqual(pdf.read_bytes(), before)


class TestParsePdfInvalid(TempDir):
    """parse_pdf never raises: every bad input becomes status 'error'."""

    def _bad_inputs(self):
        return {
            "missing": self.dir / "missing.pdf",
            "directory": self.dir,
            "zero_byte": fx.make_zero_byte_pdf(self.dir / "zero.pdf"),
            "corrupted": fx.make_corrupted_pdf(self.dir / "broken.pdf"),
            "not_a_pdf": fx.make_non_pdf(self.dir / "notes.txt"),
            "encrypted": fx.make_encrypted_pdf(self.dir / "locked.pdf"),
        }

    def test_every_bad_input_is_reported_not_raised(self):
        for name, path in self._bad_inputs().items():
            with self.subTest(input=name):
                result = pp.parse_pdf(path)
                self.assertEqual(set(result), RESULT_KEYS)
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["pages"], [])
                self.assertEqual(result["tables"], [])
                self.assertEqual(result["page_count"], 0)
                self.assertEqual(len(result["errors"]), 1)
                self.assertEqual(result["errors"][0]["stage"], "open")
                self.assertEqual(validate(result, DOCUMENT_SCHEMA), [])

    def test_error_messages_say_what_is_wrong(self):
        expected = {"missing": "not found", "zero_byte": "empty",
                    "corrupted": "corrupted", "not_a_pdf": "not a pdf",
                    "encrypted": "password"}
        inputs = self._bad_inputs()
        for name, fragment in expected.items():
            with self.subTest(input=name):
                message = pp.parse_pdf(inputs[name])["errors"][0]["message"]
                self.assertIn(fragment, message.lower())


class TestHardenedOpenChecks(TempDir):
    """The low-level extractors now refuse unreadable PDFs with ValueError."""

    def setUp(self):
        super().setUp()
        self.unreadable = {
            "zero_byte": fx.make_zero_byte_pdf(self.dir / "zero.pdf"),
            "corrupted": fx.make_corrupted_pdf(self.dir / "broken.pdf"),
            "encrypted": fx.make_encrypted_pdf(self.dir / "locked.pdf"),
            "not_a_pdf": fx.make_non_pdf(self.dir / "notes.txt"),
        }

    def test_pdf_parser_functions(self):
        for function in (pp.extract_text_from_pdf, pp.extract_tables_from_pdf):
            for name, path in self.unreadable.items():
                with self.subTest(function=function.__name__, input=name):
                    with self.assertRaises(ValueError):
                        function(path)

    def test_figure_extractor_functions(self):
        out = self.dir / "out"
        calls = {
            "extract_embedded_images": lambda p: fe.extract_embedded_images(p, out),
            "extract_figure_regions": lambda p: fe.extract_figure_regions(p, out),
            "detect_tables": lambda p: fe.detect_tables(p, review_dir=out),
            "extract_all": lambda p: fe.extract_all(p, image_dir=out, region_dir=out,
                                                    review_dir=out),
        }
        for function_name, call in calls.items():
            for name, path in self.unreadable.items():
                with self.subTest(function=function_name, input=name):
                    with self.assertRaises(ValueError), \
                            contextlib.redirect_stdout(io.StringIO()):
                        call(path)

    def test_bad_pdf_leaves_no_empty_output_folder(self):
        target = self.dir / "should_not_exist"
        for function in (fe.extract_embedded_images, fe.extract_figure_regions):
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(self.unreadable["corrupted"], target)
                self.assertFalse(target.exists())


class TestTruncatedPdf(TempDir):
    """
    Regression: a truncated PDF opens (repaired) with 0 pages and used to be
    reported only as "PDF has no pages", hiding that the file is damaged.
    """

    def setUp(self):
        super().setUp()
        self.pdf = fx.make_truncated_pdf(self.dir / "download.pdf")

    def test_fixture_reaches_the_zero_page_path(self):
        # Guard: otherwise the tests below would silently test the
        # "could not open" path instead.
        import pymupdf
        with pymupdf.open(self.pdf) as doc:
            self.assertEqual(doc.page_count, 0)
            self.assertTrue(doc.is_repaired)

    def test_parse_pdf_reports_truncation(self):
        result = pp.parse_pdf(self.pdf)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["page_count"], 0)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["stage"], "open")
        message = result["errors"][0]["message"].lower()
        self.assertIn("corrupted", message)
        self.assertIn("truncated", message)
        self.assertEqual(validate(result, DOCUMENT_SCHEMA), [])

    def test_low_level_functions_report_truncation(self):
        out = self.dir / "out"
        calls = {
            "extract_text_from_pdf": pp.extract_text_from_pdf,
            "extract_tables_from_pdf": pp.extract_tables_from_pdf,
            "extract_embedded_images": lambda p: fe.extract_embedded_images(p, out),
            "extract_figure_regions": lambda p: fe.extract_figure_regions(p, out),
        }
        for name, call in calls.items():
            with self.subTest(function=name):
                with self.assertRaisesRegex(ValueError, "corrupted or truncated"), \
                        contextlib.redirect_stdout(io.StringIO()):
                    call(self.pdf)
        self.assertFalse(out.exists())


class TestCommandLine(TempDir):

    def _run(self, argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = pp.main(argv)
        return code, buffer.getvalue()

    def test_writes_json_and_text_outputs(self):
        pdf = fx.make_grid_table_pdf(self.dir / "t.pdf", [["A", "B"], ["1", "2"]])
        out = self.dir / "out"
        code, text = self._run([str(pdf), "--out-dir", str(out)])
        self.assertEqual(code, 0, text)
        data = json.loads((out / "extracted_text.json").read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertTrue((out / "extracted_text.txt").is_file())
        self.assertIn("A | B", (out / "extracted_tables.txt").read_text(encoding="utf-8"))

    def test_bad_pdf_exits_with_1_and_writes_nothing(self):
        out = self.dir / "out"
        code, text = self._run([str(self.dir / "missing.pdf"), "--out-dir", str(out)])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", text)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
