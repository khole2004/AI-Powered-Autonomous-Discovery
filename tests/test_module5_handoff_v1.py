"""
Tests for src/module5_handoff_v1.py - the PROPOSED "module5-handoff-v1".

The integration tests use the ACTUAL successful Module 3 output of job j-005
(tests/fixtures/module3_actual/, the committed copy: its absolute artifact
paths were normalised, see that folder's README). Edge cases (missing ids,
timeouts, comparison data) are in-memory variants of those real files and
are labelled as such. The v0 hand-off is checked to be unchanged.

Run from the project root:

    python -m unittest discover -s tests -v
"""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import pdf_fixtures as fx  # also puts src/ on sys.path

import module5_handoff_v1 as v1
import module4_orchestrator as orch
from critic.critic_agent import CriticAgent
from schema_validator import load_schema, validate

ACTUAL = Path(__file__).resolve().parent / "fixtures" / "module3_actual" / "outputs"
ACTUAL_EXEC = ACTUAL / "execution_result.json"
ACTUAL_METRICS = ACTUAL / "j-005" / "metrics.json"
FIXED = "2026-12-15T00:00:00+00:00"
METRICS = ("accuracy", "precision", "recall", "f1_score")
V1_SCHEMA = load_schema(v1.SCHEMA_PATH)


def load_actual():
    return (json.loads(ACTUAL_EXEC.read_text(encoding="utf-8")),
            json.loads(ACTUAL_METRICS.read_text(encoding="utf-8")))


def build(execution=None, metrics=None, **kwargs):
    if execution is None:
        execution, metrics = load_actual()
    return v1.build_module5_handoff_v1(execution, metrics, generated_at=FIXED, **kwargs)


# ===========================================================================
# ACTUAL j-005 output
# ===========================================================================

class TestActualJ005(unittest.TestCase):
    """The real, successful j-005 files -> v1."""

    @classmethod
    def setUpClass(cls):
        cls.handoff = v1.build_module5_handoff_v1(ACTUAL_EXEC, ACTUAL_METRICS,
                                                  generated_at=FIXED)
        cls.execution, cls.metrics = load_actual()

    def test_exactly_the_eight_fields_in_order(self):
        self.assertEqual(tuple(self.handoff), v1.TOP_LEVEL_FIELDS)
        self.assertEqual(len(v1.TOP_LEVEL_FIELDS), 8)
        self.assertEqual(self.handoff["schema_version"], "module5-handoff-v1")

    def test_valid_against_v1_schema_and_critic_report_schema(self):
        self.assertEqual(v1.validate_handoff_v1(self.handoff), [])
        self.assertEqual(validate(json.loads(json.dumps(self.handoff)), V1_SCHEMA), [])

    def test_identifiers_are_kept_separately(self):
        h = self.handoff
        self.assertEqual((h["job_id"], h["paper_id"], h["paper_id_source"], h["hypothesis_id"]),
                         ("j-005", "j-005", "provided", "h-005"))
        self.assertEqual(h["critic_report"]["job_id"], "j-005")

    def test_three_runs_seeds_and_values_preserved(self):
        runs = self.handoff["raw_metrics"]["runs"]
        history = self.execution["history"]
        self.assertEqual(len(runs), 3)
        self.assertEqual([(r["run_id"], r["seed"]) for r in runs],
                         [("run-01-seed-42", 42), ("run-02-seed-43", 43), ("run-03-seed-44", 44)])
        self.assertEqual([r["metrics"] for r in runs], [h["metrics"] for h in history])
        self.assertEqual([(r["status"], r["status_reported"], r["sample_size"]) for r in runs],
                         [("completed", "success", 30)] * 3)

    def test_summary_counts_and_sources_as_reported(self):
        raw = self.handoff["raw_metrics"]
        for name in METRICS:
            reported = self.metrics["summary"][name]
            self.assertEqual((raw["summary"][name]["mean"], raw["summary"][name]["std"]),
                             (reported["mean"], reported["std"]))
            self.assertEqual(raw["summary"][name]["successful_runs_reported"], 3)
        self.assertTrue(raw["std_convention"].startswith("population"))
        self.assertEqual(raw["counts"], {"total_runs_reported": 3, "successful_runs_reported": 3,
                                         "completed": 3, "failed": 0, "timeout": 0})
        self.assertEqual(raw["sample_size_per_run"], 30)
        self.assertEqual(raw["source"]["runs_source"], "execution_result.history")
        self.assertEqual(len(raw["source"]["run_copies_checked"]), 3)
        self.assertEqual(raw["source"]["metrics_schema_version"], "module3-ml-metrics-v2")

    def test_execution_result_is_verbatim(self):
        block = self.handoff["execution_result"]
        expected = {k: v for k, v in self.execution.items()
                    if k not in ("job_id", "paper_id", "hypothesis_id", "history", "metrics")}
        self.assertEqual(block, expected)
        self.assertEqual((block["status"], block["exit_code"], block["attempts"]), ("success", 0, 3))

    def test_no_comparisons_p_values_or_effect_sizes_invented(self):
        raw, report = self.handoff["raw_metrics"], self.handoff["critic_report"]
        self.assertEqual(raw["comparison_metadata"], [])
        self.assertFalse(raw["comparison_metadata_checked"])
        self.assertEqual({e["kind"] for e in report["entries"]}, {"metric"})
        for entry in report["entries"]:
            self.assertIsNone(entry["p_value"])
            self.assertIsNone(entry["effect_size"])
            self.assertIsNone(entry["confidence_interval"])

    def test_actual_critic_report_and_verdict_kept_verbatim(self):
        direct = CriticAgent().review(ACTUAL_EXEC, metrics=ACTUAL_METRICS, generated_at=FIXED)
        self.assertEqual(self.handoff["critic_report"], direct["critic_report"])
        self.assertEqual(self.handoff["critic_report"]["verdict"], "inconclusive")
        self.assertEqual({e["verdict"] for e in self.handoff["critic_report"]["entries"]},
                         {"inconclusive"})

    def test_no_synthetic_ids_mock_analysis_or_machine_paths(self):
        text = json.dumps(self.handoff)
        for bad in ("job-sample-001", "example_paper", "is_mock", "MOCK", "mock",
                    "lenovo", "Users", ":\\\\"):
            with self.subTest(text=bad):
                self.assertNotIn(bad, text)

    def test_input_files_are_not_modified(self):
        before = load_actual()
        v1.build_module5_handoff_v1(ACTUAL_EXEC, ACTUAL_METRICS, generated_at=FIXED)
        self.assertEqual(load_actual(), before)


# ===========================================================================
# Missing / given identifiers (in-memory variants of the real files)
# ===========================================================================

class TestIdentifiers(unittest.TestCase):

    def setUp(self):
        self.execution, self.metrics = load_actual()

    def test_missing_paper_id_is_null_not_job_id(self):
        del self.execution["paper_id"], self.metrics["paper_id"]
        h = build(self.execution, self.metrics)
        self.assertEqual((h["job_id"], h["paper_id"], h["paper_id_source"]), ("j-005", None, None))
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_missing_hypothesis_id_is_null(self):
        del self.execution["hypothesis_id"], self.metrics["hypothesis_id"]
        del self.execution["metrics"]["hypothesis_id"]
        h = build(self.execution, self.metrics)
        self.assertIsNone(h["hypothesis_id"])
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_missing_job_id_is_refused(self):
        # job_id marks the input as Module 3 output and names outputs/<job_id>/.
        del self.execution["job_id"], self.metrics["job_id"]
        with self.assertRaises(v1.HandoffError) as ctx:
            build(self.execution, self.metrics)
        self.assertIn("no job_id", str(ctx.exception))

    def test_handoff_without_job_id_cannot_be_written(self):
        h = build()
        h["job_id"] = None
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(v1.HandoffError):
            v1.write_handoff_v1(h, tmp)

    def test_caller_paper_id_used_only_when_module3_has_none(self):
        del self.execution["paper_id"], self.metrics["paper_id"]
        h = build(self.execution, self.metrics, paper_id="paper-17")
        self.assertEqual((h["paper_id"], h["paper_id_source"]), ("paper-17", "provided"))

    def test_caller_id_contradicting_module3_is_refused(self):
        for kwargs in ({"paper_id": "other"}, {"job_id": "j-999"}):
            with self.subTest(**kwargs), self.assertRaises(v1.HandoffError):
                build(self.execution, self.metrics, **kwargs)

    def test_paper_id_different_from_job_id_is_kept(self):
        for doc in (self.execution, self.metrics):
            doc["paper_id"] = "arxiv-2401.00001"
        h = build(self.execution, self.metrics)
        self.assertEqual((h["job_id"], h["paper_id"]), ("j-005", "arxiv-2401.00001"))


# ===========================================================================
# Verdicts (null / inconclusive) - PROPOSED timeout shape, not real output
# ===========================================================================

class TestVerdicts(unittest.TestCase):

    def setUp(self):
        self.execution, self.metrics = load_actual()

    def test_null_verdict_for_a_timed_out_job(self):
        # Module 3's PROPOSED timeout shape (no real timeout output exists).
        self.execution.update(status="timeout", stdout="", stderr="Execution timed out",
                              exit_code=None)
        h = build(self.execution, self.metrics)
        self.assertIsNone(h["critic_report"])                  # no review, no verdict
        self.assertEqual((h["execution_result"]["status"], h["execution_result"]["exit_code"]),
                         ("timeout", None))
        self.assertEqual(len(h["raw_metrics"]["runs"]), 3)    # data still preserved
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_inconclusive_verdict_is_not_converted(self):
        h = build()
        self.assertEqual(h["critic_report"]["verdict"], "inconclusive")
        text = json.dumps(h["critic_report"])
        for word in ('"success"', '"failure"', '"passed"', '"failed"'):
            self.assertNotIn(f'"verdict": {word}', text)

    def test_schema_rejects_a_converted_verdict(self):
        h = build()
        h["critic_report"]["verdict"] = "success"
        self.assertTrue(v1.validate_handoff_v1(h))

    def test_run_level_timeout_is_counted_not_hidden(self):
        for runs in (self.execution["history"], self.execution["metrics"]["runs"],
                     self.metrics["runs"]):
            runs[2]["execution_status"] = "timeout"
            runs[2]["metrics"] = {}
            if "status" in runs[2]:
                runs[2]["status"] = "timeout"
        for container in (self.execution["metrics"], self.metrics):
            container["successful_runs"] = 2
            for name in METRICS:
                values = [r["metrics"][name] for r in self.execution["history"][:2]]
                mean = sum(values) / 2
                std = (sum((v - mean) ** 2 for v in values) / 2) ** 0.5
                container["summary"][name] = {"mean": round(mean, 4), "std": round(std, 4),
                                              "values": values, "successful_runs": 2}
                (container["metrics"] if container is self.metrics else container)[name] = values
        h = build(self.execution, self.metrics)
        self.assertEqual(h["raw_metrics"]["counts"]["timeout"], 1)
        self.assertEqual(h["raw_metrics"]["runs"][2]["status"], "timeout")
        self.assertEqual(v1.validate_handoff_v1(h), [])


# ===========================================================================
# Comparison data
# ===========================================================================

class TestComparisonData(unittest.TestCase):

    def setUp(self):
        self.execution, self.metrics = load_actual()

    def _with_comparisons(self, comparisons):
        self.execution["metrics"]["comparison_metadata"] = comparisons
        self.metrics["comparison_metadata"] = copy.deepcopy(comparisons)
        return build(self.execution, self.metrics)

    def test_unsupported_comparison_data_is_preserved_not_checked(self):
        unsupported = [{"model_a": "baseline", "model_b": "new", "winner": "new"}]
        h = self._with_comparisons(unsupported)
        self.assertEqual(h["raw_metrics"]["comparison_metadata"], unsupported)
        self.assertFalse(h["raw_metrics"]["comparison_metadata_checked"])
        report = h["critic_report"]
        self.assertEqual({e["kind"] for e in report["entries"]}, {"metric"})
        self.assertTrue(all(e["p_value"] is None and e["effect_size"] is None
                            for e in report["entries"]))
        self.assertEqual(report["verdict"], "inconclusive")
        self.assertTrue(any("not in a format the checks understand" in n
                            for n in report["notes"]), report["notes"])
        self.assertTrue(report["is_temporary_schema"])        # outside the verified scope
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_invented_comparison_results_are_rejected_by_validation(self):
        h = build()
        h["critic_report"]["entries"][0]["effect_size"] = {"value": 0.8}
        self.assertTrue(any("comparison_metadata is empty" in e
                            for e in v1.validate_handoff_v1(h)))


# ===========================================================================
# Files, command line, rejected input, v0 unchanged
# ===========================================================================

class TestWritingAndCommandLine(unittest.TestCase):

    def test_writes_outputs_job_id_module5_handoff_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = v1.write_handoff_v1(build(), tmp)
            self.assertEqual(path, Path(tmp) / "j-005" / "module5_handoff_v1.json")
            written = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(v1.validate_handoff_v1(written), [])
            with self.assertRaises(v1.HandoffError):          # no silent overwrite
                v1.write_handoff_v1(build(), tmp)
            v1.write_handoff_v1(build(), tmp, overwrite=True)

    def test_invalid_handoff_is_not_written(self):
        h = build()
        h["extra"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(v1.HandoffError):
                v1.write_handoff_v1(h, tmp)
            self.assertFalse((Path(tmp) / "j-005").exists())

    def test_unsafe_job_id_is_refused_as_folder(self):
        for bad in ("..", "a/b", ""):
            with self.subTest(job_id=bad), self.assertRaises(v1.HandoffError):
                v1.output_path("outputs", bad)

    def test_command_line_on_the_actual_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = v1.main([str(ACTUAL_EXEC), "--out-root", tmp])
            self.assertEqual(code, 0, buffer.getvalue())
            self.assertIn("(found automatically)", buffer.getvalue())
            written = json.loads((Path(tmp) / "j-005" / "module5_handoff_v1.json")
                                 .read_text(encoding="utf-8"))
        self.assertEqual(len(written["raw_metrics"]["runs"]), 3)
        self.assertEqual(written["critic_report"]["verdict"], "inconclusive")

    def test_temporary_schema_input_is_refused(self):
        from critic import stats_checks as sc
        with self.assertRaises(v1.HandoffError):
            v1.build_module5_handoff_v1(sc.EXAMPLE_EXECUTION_RESULT)

    def test_invalid_input_is_refused(self):
        with self.assertRaises(v1.HandoffError):
            v1.build_module5_handoff_v1({"job_id": "j-1", "history": "not a list"})

    def test_v0_handoff_is_unchanged(self):
        # The orchestrator still writes v0, with its own schema, for the same input.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            orch.run_module4(output_dir=Path(tmp) / "out", generated_at=FIXED,
                             execution_result=ACTUAL_EXEC, module3_metrics=ACTUAL_METRICS)
            v0 = json.loads((Path(tmp) / "out" / orch.HANDOFF_FILE_NAME).read_text(encoding="utf-8"))
        self.assertEqual(v0["handoff_version"], "module4-to-module5-v0")
        self.assertNotIn("schema_version", v0)
        v0_schema = load_schema(fx.SRC_DIR / "schemas" / "module5_handoff_schema.json")
        self.assertEqual(validate(v0, v0_schema), [])
        self.assertEqual(orch.HANDOFF_VERSION, "module4-to-module5-v0")

    def test_v1_and_v0_files_live_side_by_side(self):
        # v0 keeps module5_handoff.json (Module 5's reader); v1 never replaces it.
        self.assertEqual(orch.HANDOFF_FILE_NAME, "module5_handoff.json")
        self.assertNotEqual(v1.HANDOFF_FILE_NAME, orch.HANDOFF_FILE_NAME)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "j-005"
            orch.run_module4(output_dir=out, generated_at=FIXED,
                             execution_result=ACTUAL_EXEC, module3_metrics=ACTUAL_METRICS)
            v0_before = (out / orch.HANDOFF_FILE_NAME).read_bytes()
            path = v1.write_handoff_v1(build(), tmp)
            self.assertEqual(path, out / "module5_handoff_v1.json")
            self.assertEqual((out / orch.HANDOFF_FILE_NAME).read_bytes(), v0_before)
            v0 = json.loads(v0_before.decode("utf-8"))
            self.assertEqual(v0["handoff_version"], "module4-to-module5-v0")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["schema_version"],
                             "module5-handoff-v1")


if __name__ == "__main__":
    unittest.main()
