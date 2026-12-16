"""
Integration tests for src/module4_orchestrator.py and the Module 5 hand-off.

The vision model is NEVER required:
  * "mock" mode uses MockVLMClient (labelled placeholder output);
  * "real" mode is exercised against the tiny fake Ollama server from
    test_vlm_client.py (real HTTP code, canned reply) and against a port where
    nothing listens. Neither of these tests the quality of a real LLaVA model.

Run from the project root:

    python -m unittest discover -s tests -v
"""

import ast
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path, PurePosixPath, PureWindowsPath
from unittest import mock

import pdf_fixtures as fx  # also puts src/ on sys.path

import generate_module4_samples as gen
import module4_orchestrator as orch
from critic.critic_agent import CriticAgent
from multimodal import vlm_client as vc
from schema_validator import load_schema, validate
from test_vlm_client import FULL_ANALYSIS, StubOllama, free_port_with_nothing_listening

SRC = fx.PROJECT_ROOT / "src"
MOCKS = fx.PROJECT_ROOT / "tests" / "fixtures" / "mock_execution_results"
OUTPUT_SCHEMA = load_schema(SRC / "schemas" / "module4_output_schema.json")
HANDOFF_SCHEMA = load_schema(SRC / "schemas" / "module5_handoff_schema.json")
CRITIC_SCHEMA = load_schema(SRC / "critic" / "schemas" / "module4_critic_report_schema.json")
FIXED_TIME = "2026-01-01T00:00:00+00:00"


def run(**kwargs):
    """run_module4 with a fixed timestamp and the extractor's prints silenced."""
    kwargs.setdefault("generated_at", FIXED_TIME)
    with contextlib.redirect_stdout(io.StringIO()):
        return orch.run_module4(**kwargs)


def check_schemas(test, output):
    """Both files must conform to their provisional schemas."""
    test.assertEqual(validate(output, OUTPUT_SCHEMA), [])
    test.assertEqual(validate(orch.build_module5_handoff(output), HANDOFF_SCHEMA), [])
    if output["critic"] and output["critic"]["critic_report"]:
        test.assertEqual(validate(output["critic"]["critic_report"], CRITIC_SCHEMA), [])


def module5_reader(handoff):
    """
    The exact field accesses of Module 5's read_input.py (branch
    feature/synthesis-dashboard). It must run without KeyError/TypeError.
    """
    extracted = handoff["extracted_content"]
    stats = handoff.get("statistical_evaluation", {})
    return {
        "paper_id": handoff["paper_id"],
        "text": extracted.get("text", ""),
        "images": len(extracted.get("images", [])),
        "tables": len(extracted.get("tables", [])),
        "test_name": stats.get("test_name", "Not available"),
        "p_value": stats.get("p_value"),
        "confidence_interval": stats.get("confidence_interval"),
        "verdict": stats.get("verdict", "Not available"),
    }


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class TestFullRunMockVLM(unittest.TestCase):
    """PDF + clean ExecutionResult + mock VLM: every stage completes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.pdf, cls.result_file = gen.build_sample_inputs(base)
        cls.out = base / "out"
        cls.output = run(pdf_path=cls.pdf, execution_result=cls.result_file,
                         output_dir=cls.out, job_id="job-7", vlm_mode="mock")
        cls.handoff = json.loads((cls.out / orch.HANDOFF_FILE_NAME).read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_stage_completed(self):
        self.assertEqual(self.output["overall_status"], "completed")
        self.assertEqual({s["status"] for s in self.output["stages"].values()}, {"completed"})

    def test_conforms_to_schemas(self):
        check_schemas(self, self.output)

    def test_files_written_and_equal_to_return_value(self):
        saved = json.loads((self.out / orch.OUTPUT_FILE_NAME).read_text(encoding="utf-8"))
        self.assertEqual(saved, json.loads(json.dumps(self.output)))
        self.assertEqual(self.handoff, json.loads(json.dumps(orch.build_module5_handoff(self.output))))

    def test_relative_paths_point_at_real_files(self):
        figures = self.output["figures"]
        paths = ([r["file_path"] for r in figures["figure_regions"] if r["file_path"]]
                 + [i["file_path"] for i in figures["embedded_images"]]
                 + [t["file_path"] for t in figures["tables"] if t["file_path"]])
        self.assertTrue(paths)
        for path in paths:
            self.assertFalse(Path(path).is_absolute(), path)
            self.assertTrue((self.out / path).is_file(), path)

    def test_document_text_and_tables(self):
        document = self.output["document"]
        self.assertEqual(document["page_count"], 3)
        self.assertIn("Figure 1", document["pages"][0]["text"])
        self.assertEqual(document["tables"][0]["rows"][2], ["Proposed", "0.91", "87.9%"])

    def test_table_triage_kept_separate(self):
        statuses = [t["status"] for t in self.output["figures"]["tables"]]
        self.assertEqual(statuses, ["text_based", "image_based_requires_ocr"])
        self.assertEqual(self.output["figures"]["summary"]["image_based_tables_requiring_ocr"], 1)

    def test_mock_analysis_is_labelled_and_never_a_description(self):
        analysis = self.output["figure_analysis"]
        self.assertTrue(analysis["is_mock"])
        self.assertEqual(len(analysis["results"]), 1)
        result = analysis["results"][0]
        self.assertTrue(result["is_mock"])
        self.assertEqual(result["source"], "mock")
        self.assertIn("MOCK", result["disclaimer"])
        self.assertEqual(result["label"], "Figure 1")
        self.assertTrue(any("MOCK" in note for note in self.output["notes"]))
        for image in self.handoff["extracted_content"]["images"]:
            self.assertIsNone(image["description"])
            self.assertIsNone(image["description_source"])

    def test_critic_review(self):
        critic = self.output["critic"]
        self.assertEqual(critic["outcome"], "reviewed")
        self.assertEqual(critic["verdict"], "no_issues_detected")
        self.assertEqual(self.output["job_id"], "job-7")
        self.assertEqual(self.output["job_id_source"], "provided")

    def test_handoff_captions_are_associated(self):
        content = self.handoff["extracted_content"]
        self.assertEqual(content["tables"][0]["caption"], "Table 1: Synthetic results.")
        self.assertEqual(content["tables_requiring_review"][0]["status"],
                         "image_based_requires_ocr")
        by_kind = {i["kind"]: i for i in content["images"]}
        self.assertEqual(by_kind["figure_region"]["caption"], "Figure 1: A vector bar chart.")
        # The picture of the image-only table carries that table's caption.
        self.assertEqual(by_kind["embedded_image"]["label"], "Table 1")

    def test_module5_reader_runs_on_the_handoff(self):
        read = module5_reader(self.handoff)
        self.assertEqual(read["paper_id"], "example_paper")
        self.assertIn("vector bar chart", read["text"])
        self.assertEqual((read["images"], read["tables"]), (2, 1))
        self.assertEqual(read["verdict"], "no_issues_detected")
        # Two results reviewed -> no single test is picked for the top level.
        self.assertIsNone(read["test_name"])
        self.assertIsNone(read["p_value"])
        self.assertEqual(len(self.handoff["statistical_evaluation"]["entries"]), 2)


class TestStageCombinations(TempDir):

    def test_nothing_requested(self):
        output = run(output_dir=self.dir)
        self.assertEqual(output["overall_status"], "nothing_requested")
        self.assertEqual({s["status"] for s in output["stages"].values()}, {"not_requested"})
        check_schemas(self, output)
        handoff = orch.build_module5_handoff(output)
        self.assertFalse(handoff["extracted_content"]["available"])
        self.assertIsNone(handoff["statistical_evaluation"]["verdict"])
        self.assertIsNone(handoff["paper_id"])

    def test_statistics_only(self):
        output = run(execution_result=MOCKS / "mock_completed_with_issues.json",
                     output_dir=self.dir)
        self.assertEqual(output["stages"]["pdf_parsing"]["status"], "not_requested")
        self.assertEqual(output["stages"]["figure_analysis"]["status"], "not_requested")
        self.assertEqual(output["overall_status"], "completed")
        self.assertEqual(output["critic"]["verdict"], "issues_found")
        self.assertIsNone(output["document"])
        handoff = orch.build_module5_handoff(output)
        self.assertIsNone(handoff["extracted_content"]["text"])
        self.assertEqual(module5_reader(handoff)["verdict"], "issues_found")
        check_schemas(self, output)

    def test_pdf_only_with_vlm_off(self):
        pdf = fx.make_vector_figure_pdf(self.dir / "fig.pdf")
        output = run(pdf_path=pdf, output_dir=self.dir / "out", vlm_mode="off")
        self.assertEqual(output["overall_status"], "completed")
        self.assertEqual(output["stages"]["figure_analysis"]["status"], "not_requested")
        self.assertEqual(output["figure_analysis"]["results"], [])
        self.assertIsNone(output["figure_analysis"]["is_mock"])
        self.assertEqual(output["stages"]["statistical_critic"]["status"], "not_requested")
        check_schemas(self, output)

    def test_invalid_pdf_does_not_stop_the_critic(self):
        bad = fx.make_corrupted_pdf(self.dir / "broken.pdf")
        output = run(pdf_path=bad, execution_result=MOCKS / "mock_completed_clean.json",
                     output_dir=self.dir / "out")
        stages = output["stages"]
        self.assertEqual(stages["pdf_parsing"]["status"], "failed")
        self.assertEqual(stages["figure_extraction"]["status"], "failed")
        self.assertEqual(stages["figure_analysis"]["status"], "skipped")
        self.assertEqual(stages["statistical_critic"]["status"], "completed")
        self.assertEqual(output["overall_status"], "completed_with_errors")
        self.assertIn("corrupted", stages["pdf_parsing"]["errors"][0]["message"])
        self.assertIsNone(output["figures"])
        self.assertEqual(output["document"]["status"], "error")
        handoff = orch.build_module5_handoff(output)
        self.assertFalse(handoff["extracted_content"]["available"])
        self.assertEqual(handoff["extracted_content"]["images"], [])
        check_schemas(self, output)

    def test_truncated_pdf_is_reported_as_corrupted(self):
        # Regression: a truncated PDF opens with 0 pages; the stage error must
        # say the file is damaged, and the critic must still run.
        bad = fx.make_truncated_pdf(self.dir / "download.pdf")
        output = run(pdf_path=bad, execution_result=MOCKS / "mock_completed_clean.json",
                     output_dir=self.dir / "out")
        stages = output["stages"]
        self.assertEqual(stages["pdf_parsing"]["status"], "failed")
        self.assertEqual(stages["figure_extraction"]["status"], "failed")
        self.assertEqual(stages["statistical_critic"]["status"], "completed")
        self.assertEqual(output["overall_status"], "completed_with_errors")
        self.assertIn("corrupted or truncated",
                      stages["pdf_parsing"]["errors"][0]["message"])
        self.assertEqual(output["document"]["status"], "error")
        check_schemas(self, output)

    def test_missing_pdf_fails_cleanly(self):
        output = run(pdf_path=self.dir / "missing.pdf", output_dir=self.dir / "out")
        self.assertEqual(output["overall_status"], "failed")
        self.assertIn("not found", output["stages"]["pdf_parsing"]["errors"][0]["message"])
        check_schemas(self, output)

    def test_failed_experiment_gets_no_verdict(self):
        output = run(execution_result=MOCKS / "mock_failed_run.json", output_dir=self.dir)
        self.assertEqual(output["stages"]["statistical_critic"]["status"], "completed")
        self.assertEqual(output["critic"]["outcome"], "experiment_failed")
        self.assertIsNone(output["critic"]["verdict"])
        evaluation = orch.build_module5_handoff(output)["statistical_evaluation"]
        self.assertFalse(evaluation["available"])
        self.assertIsNone(evaluation["verdict"])
        self.assertEqual(evaluation["entries"], [])
        check_schemas(self, output)

    def test_invalid_execution_result_is_a_failed_stage_without_verdict(self):
        for name in ("mock_invalid_malformed.json", "mock_invalid_unknown_schema.json"):
            with self.subTest(mock=name):
                output = run(execution_result=MOCKS / name, output_dir=self.dir)
                self.assertEqual(output["stages"]["statistical_critic"]["status"], "failed")
                self.assertEqual(output["critic"]["outcome"], "invalid_input")
                self.assertIsNone(output["critic"]["verdict"])
                check_schemas(self, output)

    def test_single_result_fills_the_module5_top_level_fields(self):
        data = {"schema_version": "module4-temporary-test-schema-v0",
                "experiment_id": "exp-1",
                "comparisons": [{"name": "a_vs_b", "test": "two_sample_t",
                                 "statistic": 3.1, "df": 126, "p_value": 0.002,
                                 "n_a": 64, "n_b": 64}]}
        before = copy.deepcopy(data)
        output = run(execution_result=data, output_dir=self.dir)
        self.assertEqual(data, before)                     # input not modified
        self.assertEqual(output["inputs"]["execution_result_source"], "in-memory object")
        self.assertEqual(output["job_id"], "exp-1")
        self.assertEqual(output["job_id_source"], "experiment_id (temporary schema)")
        evaluation = orch.build_module5_handoff(output)["statistical_evaluation"]
        self.assertEqual(evaluation["test_name"], "two_sample_t")
        self.assertEqual(evaluation["p_value"], 0.002)     # the REPORTED value
        self.assertIsNone(evaluation["confidence_interval"])  # not given -> null
        self.assertIsNotNone(evaluation["entries"][0]["p_value_recomputed"])

    def test_paper_id_is_kept_separate_from_job_id(self):
        pdf = fx.make_text_pdf(self.dir / "some_file_name.pdf", ["Text."])
        output = run(pdf_path=pdf, execution_result=MOCKS / "mock_completed_clean.json",
                     output_dir=self.dir / "out", job_id="j-005", paper_id="paper-17")
        self.assertEqual(output["inputs"]["paper_id"], "paper-17")
        self.assertEqual((output["job_id"], output["job_id_source"]), ("j-005", "provided"))
        handoff = orch.build_module5_handoff(output)
        self.assertEqual((handoff["job_id"], handoff["paper_id"], handoff["paper_id_source"]),
                         ("j-005", "paper-17", "provided"))
        check_schemas(self, output)

    def test_without_paper_id_the_pdf_name_is_used_as_before(self):
        pdf = fx.make_text_pdf(self.dir / "some_file_name.pdf", ["Text."])
        output = run(pdf_path=pdf, output_dir=self.dir / "out", job_id="j-005")
        self.assertIsNone(output["inputs"]["paper_id"])
        handoff = orch.build_module5_handoff(output)
        self.assertEqual((handoff["paper_id"], handoff["paper_id_source"]),
                         ("some_file_name", "pdf_file_name"))
        # paper_id is never taken from job_id.
        no_pdf = run(output_dir=self.dir / "out2", job_id="j-005")
        self.assertIsNone(orch.build_module5_handoff(no_pdf)["paper_id"])

    def test_critic_settings_are_applied_and_validated(self):
        output = run(execution_result=MOCKS / "mock_completed_clean.json",
                     output_dir=self.dir, critic_settings={"alpha": 0.01})
        self.assertEqual(output["critic"]["critic_report"]["settings"]["alpha"], 0.01)
        bad = run(execution_result=MOCKS / "mock_completed_clean.json",
                  output_dir=self.dir, critic_settings={"alpha": 5})
        self.assertEqual(bad["stages"]["statistical_critic"]["status"], "failed")
        self.assertIsNone(bad["critic"])

    def test_unknown_vlm_mode_is_a_programming_error(self):
        with self.assertRaises(ValueError):
            orch.run_module4(output_dir=self.dir, vlm_mode="llava")

    def test_save_false_writes_no_json(self):
        run(output_dir=self.dir / "o", save=False)
        self.assertFalse((self.dir / "o" / orch.OUTPUT_FILE_NAME).exists())


class TestRealModeWithoutAModel(TempDir):
    """'real' mode must never fall back to invented output."""

    def setUp(self):
        super().setUp()
        self.pdf = fx.make_vector_figure_pdf(self.dir / "fig.pdf")

    def test_unreachable_server_skips_analysis(self):
        url = f"http://127.0.0.1:{free_port_with_nothing_listening()}"
        output = run(pdf_path=self.pdf, output_dir=self.dir / "out",
                     vlm_mode="real", ollama_url=url, vlm_model="llava")
        stage = output["stages"]["figure_analysis"]
        self.assertEqual(stage["status"], "skipped")
        self.assertIn("Cannot reach Ollama", stage["message"])
        self.assertEqual(output["figure_analysis"]["results"], [])
        self.assertIs(output["figure_analysis"]["is_mock"], False)
        self.assertEqual(output["overall_status"], "completed_with_errors")
        images = orch.build_module5_handoff(output)["extracted_content"]["images"]
        self.assertTrue(all(i["description"] is None for i in images))
        check_schemas(self, output)

    def test_model_not_installed_skips_analysis(self):
        stub = StubOllama()
        stub.tags_models = ["mistral:latest"]
        try:
            output = run(pdf_path=self.pdf, output_dir=self.dir / "out",
                         vlm_mode="real", ollama_url=stub.url, vlm_model="llava")
        finally:
            stub.close()
        self.assertEqual(output["stages"]["figure_analysis"]["status"], "skipped")
        self.assertIn("ollama pull llava", output["stages"]["figure_analysis"]["message"])
        self.assertEqual(stub.requests, [])                 # nothing was generated


class TestRealModeAgainstFakeServer(TempDir):
    """The real HTTP path, with a fake Ollama reply (NOT a real model)."""

    def test_real_reply_becomes_the_description(self):
        stub = StubOllama()
        try:
            pdf = fx.make_vector_figure_pdf(self.dir / "fig.pdf")
            output = run(pdf_path=pdf, output_dir=self.dir / "out", vlm_mode="real",
                         vlm=vc.VLMClient(model="llava", base_url=stub.url, timeout=10))
        finally:
            stub.close()
        result = output["figure_analysis"]["results"][0]
        self.assertFalse(result["is_mock"])
        self.assertEqual(result["source"], "ollama")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["analysis"]["chart_type"], FULL_ANALYSIS["chart_type"])
        self.assertEqual(len(stub.requests), 1)
        self.assertIn("Figure 1: A vector bar chart.", stub.requests[0]["prompt"])
        image = orch.build_module5_handoff(output)["extracted_content"]["images"][0]
        self.assertEqual(image["description"], FULL_ANALYSIS["figure_summary"])
        self.assertEqual(image["description_source"], "vlm:llava")
        check_schemas(self, output)


ACTUAL = fx.PROJECT_ROOT / "tests" / "fixtures" / "module3_actual" / "outputs"


class TestShareablePaths(TempDir):
    """module4_output.json must not carry user names or machine folders."""

    USER = "someone-else"

    def _module3_files_with_absolute_paths(self):
        # Module 3's real metrics.json lists its artifacts as absolute paths on
        # its own machine (normalised in the committed fixture); put that shape back.
        outputs = self.dir / "outputs"
        (outputs / "j-005").mkdir(parents=True)
        execution = outputs / "execution_result.json"
        execution.write_bytes((ACTUAL / "execution_result.json").read_bytes())
        metrics = json.loads((ACTUAL / "j-005" / "metrics.json").read_text(encoding="utf-8"))
        root = f"C:\\Users\\{self.USER}\\New folder\\agent\\"
        metrics["artifacts"] = [root + p.replace("/", "\\") for p in metrics["artifacts"]]
        metrics_file = outputs / "j-005" / "metrics.json"
        metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return execution, metrics_file, metrics["artifacts"]

    def test_absolute_paths_are_redacted_in_the_shared_files(self):
        execution, metrics_file, absolute = self._module3_files_with_absolute_paths()
        metrics_before = metrics_file.read_bytes()
        out = self.dir / "outputs" / "j-005"
        output = run(execution_result=execution, module3_metrics=metrics_file,
                     output_dir=out, vlm_mode="off")
        check_schemas(self, output)
        saved = (out / orch.OUTPUT_FILE_NAME).read_text(encoding="utf-8")
        handoff = (out / orch.HANDOFF_FILE_NAME).read_text(encoding="utf-8")
        for text in (saved, handoff, json.dumps(output)):
            self.assertNotIn(self.USER, text)
            self.assertNotIn(str(self.dir), text)
            self.assertNotIn(self.dir.as_posix(), text)
        self.assertEqual(metrics_file.read_bytes(), metrics_before)   # input untouched

        module3 = output["critic"]["module3"]
        expected = ["<redacted>/" + p.split("\\agent\\")[1].replace("\\", "/") for p in absolute]
        self.assertEqual(module3["artifacts"]["metrics"], expected)
        self.assertTrue(all(p.startswith("<redacted>/outputs/j-005/") for p in expected))
        for record in module3["artifact_paths"]:
            self.assertFalse(orch._is_absolute_path(record["path"]), record)
            if record["checked_as"]:
                self.assertFalse(orch._is_absolute_path(record["checked_as"]), record)
            if record["source"] == "metrics":             # still reported as never accessed
                self.assertEqual((record["path_kind"], record["accessible"]), ("absolute", None))
        self.assertEqual(output["output_dir"], "<redacted>/outputs/j-005")
        self.assertEqual(output["inputs"]["execution_result_source"],
                         "<redacted>/outputs/execution_result.json")

        # Only paths change: ids, runs and the CriticReport are the real ones.
        self.assertEqual((output["job_id"], output["paper_id"], module3["hypothesis_id"]),
                         ("j-005", "j-005", "h-005"))
        self.assertEqual([(r["run_id"], r["seed"], r["sample_size"]) for r in module3["runs"]],
                         [("run-01-seed-42", 42, 30), ("run-02-seed-43", 43, 30),
                          ("run-03-seed-44", 44, 30)])
        direct = CriticAgent().review(execution, metrics=metrics_file, generated_at=FIXED_TIME)
        self.assertEqual(output["critic"]["critic_report"],
                         json.loads(json.dumps(direct["critic_report"])))
        self.assertEqual(output["critic"]["verdict"], "inconclusive")

    def test_path_rules(self):
        cases = {
            None: None,
            "outputs/j-005/metrics.json": "outputs/j-005/metrics.json",
            "in-memory object": "in-memory object",
            str(Path.cwd() / "outputs" / "j-005" / "metrics.json"): "outputs/j-005/metrics.json",
            "C:\\Users\\bob\\x\\outputs\\j-1\\a.png": "<redacted>/outputs/j-1/a.png",
            "/home/bob/proj/outputs/j-1/metrics.json": "<redacted>/outputs/j-1/metrics.json",
            "/Users/bob/Desktop/paper.pdf": "<redacted>/paper.pdf",
            "C:\\": "<redacted>",
        }
        for given, expected in cases.items():
            with self.subTest(path=given):
                self.assertEqual(orch._shareable_path(given), expected)
        self.assertEqual(orch._shareable_text("PDF not found: C:\\Users\\bob\\a.pdf"),
                         "PDF not found: C:\\Users\\<redacted>\\a.pdf")
        self.assertEqual(orch._shareable_text("see /home/bob/a.pdf"), "see /home/<redacted>/a.pdf")

    def test_free_text_redaction_ignores_letter_case(self):
        # Regression: user names and the working directory in any letter case.
        for given, expected in {
            "PDF not found: C:\\Users\\Bob\\a.pdf": "PDF not found: C:\\Users\\<redacted>\\a.pdf",
            "PDF not found: c:\\users\\BOB\\a.pdf": "PDF not found: c:\\users\\<redacted>\\a.pdf",
            "at C:/USERS/bob/x.py": "at C:/USERS/<redacted>/x.py",
            "see /HOME/Bob/a.pdf": "see /HOME/<redacted>/a.pdf",
            "see /users/BOB/a.pdf": "see /users/<redacted>/a.pdf",
        }.items():
            with self.subTest(text=given):
                self.assertEqual(orch._shareable_text(given), expected)
        cwd = str(Path.cwd())
        for variant in (cwd.upper(), cwd.lower(), cwd.swapcase(), cwd.replace("\\", "/").swapcase()):
            with self.subTest(cwd=variant):
                cleaned = orch._shareable_text(f"error in {variant}{os.sep}src{os.sep}x.py")
                self.assertNotIn(variant, cleaned)
                self.assertTrue(cleaned.replace("\\", "/").endswith("error in src/x.py"), cleaned)

    def test_unrelated_absolute_paths_in_free_text_are_kept(self):
        # Only the working directory and home user names are removed from text;
        # other absolute paths stay as written (no claim that all are removed).
        for text in ("PDF not found: E:\\data\\paper.pdf", "read /srv/data/paper.pdf"):
            with self.subTest(text=text):
                self.assertEqual(orch._shareable_text(text), text)
        # Path FIELDS are different: there every absolute path is rewritten.
        self.assertEqual(orch._shareable_path("E:\\data\\paper.pdf"), "<redacted>/paper.pdf")

    def test_a_root_working_directory_strips_nothing(self):
        text = "PDF not found: C:\\Users\\Bob\\a.pdf"
        for root in (PureWindowsPath("C:\\"), PurePosixPath("/")):
            with self.subTest(root=str(root)), mock.patch.object(orch.Path, "cwd", return_value=root):
                self.assertEqual(orch._shareable_text(text),
                                 "PDF not found: C:\\Users\\<redacted>\\a.pdf")

    def test_paper_text_is_not_rewritten(self):
        pdf = fx.make_text_pdf(self.dir / "p.pdf", ["Data in /home/alice/data was used."])
        output = run(pdf_path=pdf, output_dir=self.dir / "out", vlm_mode="off")
        self.assertIn("/home/alice/data", json.dumps(output["document"]))
        self.assertEqual(output["inputs"]["pdf_path"], "<redacted>/p.pdf")


class TestCommandLine(TempDir):

    def _main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = orch.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue() + err.getvalue()

    def test_full_run(self):
        pdf, result = gen.build_sample_inputs(self.dir)
        code, text = self._main(["--pdf", str(pdf), "--execution-result", str(result),
                                 "--out-dir", str(self.dir / "out")])
        self.assertEqual(code, 0, text)
        self.assertIn("MOCK", text)
        self.assertTrue((self.dir / "out" / orch.HANDOFF_FILE_NAME).is_file())

    def test_paper_id_option(self):
        pdf, result = gen.build_sample_inputs(self.dir)
        code, text = self._main(["--pdf", str(pdf), "--execution-result", str(result),
                                 "--out-dir", str(self.dir / "out"),
                                 "--job-id", "j-005", "--paper-id", "paper-17"])
        self.assertEqual(code, 0, text)
        handoff = json.loads((self.dir / "out" / orch.HANDOFF_FILE_NAME)
                             .read_text(encoding="utf-8"))
        self.assertEqual((handoff["job_id"], handoff["paper_id"],
                          handoff["paper_id_source"]), ("j-005", "paper-17", "provided"))

    def test_failure_exit_code(self):
        code, _ = self._main(["--pdf", str(self.dir / "missing.pdf"),
                              "--out-dir", str(self.dir / "out")])
        self.assertEqual(code, 1)

    def test_requires_an_input(self):
        code, text = self._main(["--out-dir", str(self.dir)])
        self.assertEqual(code, 2)
        self.assertIn("--pdf", text)


class TestArchitecture(unittest.TestCase):
    """Module boundaries: independent stages, no circular imports."""

    @staticmethod
    def imports(path):
        names = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
                names.update(f"{node.module}.{a.name}" for a in node.names)
        return names

    def test_no_stage_module_imports_the_orchestrator(self):
        for path in list((SRC / "multimodal").glob("*.py")) + list((SRC / "critic").glob("*.py")):
            with self.subTest(module=path.name):
                self.assertFalse(any("orchestrator" in n for n in self.imports(path)))

    def test_ingestion_modules_do_not_import_the_critic(self):
        for path in (SRC / "multimodal").glob("*.py"):
            with self.subTest(module=path.name):
                self.assertFalse(any(n.startswith("critic") or n in ("stats_checks", "report")
                                     for n in self.imports(path)))

    def test_orchestrator_uses_each_stage_through_its_public_module(self):
        names = self.imports(SRC / "module4_orchestrator.py")
        for expected in ("multimodal.pdf_parser", "multimodal.figure_extractor",
                         "multimodal.vlm_client", "critic.critic_agent"):
            self.assertIn(expected, names)


if __name__ == "__main__":
    unittest.main()
