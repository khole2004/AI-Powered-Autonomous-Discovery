"""
Tests for src/module5_handoff_v1.py - "module5-handoff-v1", nine fields,
agreed with Module 5 and pending integration testing.

The integration tests use the ACTUAL successful Module 3 output of job j-005
(tests/fixtures/module3_actual/, the committed copy: its absolute artifact
paths were normalised, see that folder's README). Edge cases (missing ids,
timeouts, comparison data, other verdicts) are in-memory variants of those
real files and are labelled as such. extracted_content is checked against
the v0 hand-off built from the same module4_output.json (j-005 has no PDF;
the PDF case uses the generated test paper). The v0 hand-off is checked to
be unchanged.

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
from unittest import mock

import generate_module4_samples as gen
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

    def test_exactly_the_nine_fields_in_order(self):
        self.assertEqual(tuple(self.handoff), v1.TOP_LEVEL_FIELDS)
        self.assertEqual(len(v1.TOP_LEVEL_FIELDS), 9)
        self.assertEqual(v1.TOP_LEVEL_FIELDS[-1], "extracted_content")
        self.assertEqual(V1_SCHEMA["required"], list(v1.TOP_LEVEL_FIELDS))
        self.assertEqual(self.handoff["schema_version"], "module5-handoff-v1")

    def test_no_pdf_for_j005_so_extracted_content_is_unavailable(self):
        # The real j-005 files name no PDF; nothing is filled in.
        self.assertEqual(self.handoff["extracted_content"], v1.empty_extracted_content())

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

    def test_schema_requires_a_non_empty_job_id(self):
        for bad in (None, "", 5):
            with self.subTest(job_id=bad):
                h = build()
                h["job_id"] = bad
                self.assertTrue(validate(json.loads(json.dumps(h)), V1_SCHEMA))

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
# Verdicts - null (PROPOSED timeout shape), inconclusive (real), the others
# via in-memory comparison data or a stub agent (no real output gives them)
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

    def test_every_verdict_passes_through_exactly(self):
        # The real j-005 review gives inconclusive (or null when no review ran).
        # A stub agent hands the builder each other Module 4 verdict, to show
        # that none is converted; the report is copied unchanged.
        real = CriticAgent().review(self.execution, metrics=self.metrics, generated_at=FIXED)
        for verdict in ("issues_found", "concerns", "no_issues_detected",
                        "inconclusive", "incomplete"):
            with self.subTest(verdict=verdict):
                result = copy.deepcopy(real)
                result["verdict"] = result["critic_report"]["verdict"] = verdict
                agent = mock.Mock()
                agent.review.return_value = result
                h = build(self.execution, self.metrics, agent=agent)
                self.assertEqual(h["critic_report"]["verdict"], verdict)
                self.assertEqual(h["critic_report"], result["critic_report"])
                self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_verdicts_from_real_checks_are_unchanged(self):
        # In-memory comparison data in a form the checks understand (no real
        # Module 3 comparison output exists): the critic's own verdicts pass
        # through. p=0.0328 matches t=3.2/df=4 (low power -> concerns);
        # p=0.20 does not (-> issues_found).
        for expected, p_value in (("concerns", 0.0328), ("issues_found", 0.20)):
            with self.subTest(expected=expected):
                execution, metrics = load_actual()
                comparison = dict(name="a_vs_b", test="welch_t", statistic=3.2, df=4.0,
                                  p_value=p_value, tails=2, n_a=3, n_b=3)
                execution["metrics"]["comparison_metadata"] = [comparison]
                metrics["comparison_metadata"] = [comparison]
                h = build(execution, metrics)
                direct = CriticAgent().review(execution, metrics=metrics, generated_at=FIXED)
                self.assertEqual(h["critic_report"]["verdict"], expected)
                self.assertEqual(json.loads(json.dumps(h["critic_report"])),
                                 json.loads(json.dumps(direct["critic_report"])))
                self.assertEqual(v1.validate_handoff_v1(h), [])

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
# Run records: exactly six fields, whatever the status
# ===========================================================================

RUN_FIELDS = {"run_id", "seed", "status", "status_reported", "sample_size", "metrics"}


def mark_run(execution, metrics, index, status, **fields):
    """In-memory variant of the real j-005 files (no real failed or timed-out
    run output from Module 3 exists): run `index` did not succeed and carries
    `fields` (e.g. error, artifacts, other keys). Every copy of the run
    records gets the same change (the adapter checks they are identical);
    the reported summary covers the remaining successful runs."""
    for runs in (execution["history"], execution["metrics"]["runs"], metrics["runs"]):
        runs[index]["execution_status"] = status
        if "status" in runs[index]:
            runs[index]["status"] = status
        runs[index]["metrics"] = {}
        runs[index].update(copy.deepcopy(fields))
    ok = [r for i, r in enumerate(execution["history"]) if i != index]
    for container in (execution["metrics"], metrics):
        container["successful_runs"] = len(ok)
        for name in METRICS:
            values = [r["metrics"][name] for r in ok]
            mean = sum(values) / len(values)
            std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
            container["summary"][name] = {"mean": round(mean, 4), "std": round(std, 4),
                                          "values": values, "successful_runs": len(ok)}
            (container["metrics"] if container is metrics else container)[name] = values


class TestRunRecords(unittest.TestCase):
    """v1 run records keep ONLY the six contract fields. The adapter's
    run-level error, artifacts and extra are left out ON PURPOSE (handoff
    contract decision), not lost: Module 4 keeps them in module4_output.json
    (critic.module3.runs)."""

    def assert_six_fields(self, handoff):
        for run in handoff["raw_metrics"]["runs"]:
            self.assertEqual(set(run), RUN_FIELDS)
            for left_out in ("error", "artifacts", "extra"):
                self.assertNotIn(left_out, run)

    def test_successful_j005_runs_have_exactly_the_six_fields(self):
        h = build()
        self.assertEqual(len(h["raw_metrics"]["runs"]), 3)
        self.assert_six_fields(h)
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_failed_run_keeps_six_fields_and_leaves_out_error_artifacts_extra(self):
        execution, metrics = load_actual()
        mark_run(execution, metrics, 2, "failed", error="CUDA out of memory",
                 artifacts=["runs/run-03/train.log"], traceback="Traceback ...", gpu="A100")
        # Module 4 keeps them (critic.module3.runs in module4_output.json).
        adapter_run = CriticAgent().review(execution, metrics=metrics,
                                           generated_at=FIXED)["module3"]["runs"][2]
        self.assertEqual(adapter_run["error"], "CUDA out of memory")
        self.assertEqual(adapter_run["artifacts"], ["runs/run-03/train.log"])
        self.assertEqual(adapter_run["extra"], {"traceback": "Traceback ...", "gpu": "A100"})

        h = build(execution, metrics)
        self.assert_six_fields(h)
        run = h["raw_metrics"]["runs"][2]
        self.assertEqual((run["run_id"], run["seed"], run["status"], run["status_reported"],
                          run["metrics"]), ("run-03-seed-44", 44, "failed", "failed", {}))
        raw = json.dumps(h["raw_metrics"])
        for left_out in ("CUDA out of memory", "train.log", "Traceback", "A100"):
            self.assertNotIn(left_out, raw)
        counts = h["raw_metrics"]["counts"]
        self.assertEqual((counts["completed"], counts["failed"], counts["timeout"]), (2, 1, 0))
        self.assertEqual(h["critic_report"]["verdict"], "inconclusive")   # job still reviewed
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_timed_out_run_keeps_six_fields(self):
        execution, metrics = load_actual()
        mark_run(execution, metrics, 2, "timeout", error="Run exceeded 600 s", elapsed_s=600)
        h = build(execution, metrics)
        self.assert_six_fields(h)
        self.assertEqual(h["raw_metrics"]["runs"][2]["status"], "timeout")
        self.assertNotIn("Run exceeded 600 s", json.dumps(h["raw_metrics"]))
        self.assertEqual(h["raw_metrics"]["counts"]["timeout"], 1)
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_failed_job_has_a_null_critic_report_and_six_field_runs(self):
        # Module 3's job-level failure shape (in memory; no real failed job exists).
        execution, metrics = load_actual()
        execution.update(status="failed", stderr="Container crashed",
                         error="Container crashed", exit_code=1)
        h = build(execution, metrics)
        self.assertIsNone(h["critic_report"])                          # null, not "pending"
        result = h["execution_result"]
        self.assertEqual((result["status"], result["error"], result["exit_code"]),
                         ("failed", "Container crashed", 1))           # job error kept verbatim
        self.assertEqual(len(h["raw_metrics"]["runs"]), 3)
        self.assert_six_fields(h)
        self.assertNotIn("pending", json.dumps(h).lower())
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_failed_job_stays_null_with_module4_output(self):
        execution, metrics = load_actual()
        execution.update(status="failed", stderr="Container crashed",
                         error="Container crashed", exit_code=1)
        with tempfile.TemporaryDirectory() as tmp:
            files = Path(tmp) / "in"
            (files / "j-005").mkdir(parents=True)
            (files / "execution_result.json").write_text(json.dumps(execution), encoding="utf-8")
            (files / "j-005" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                orch.run_module4(output_dir=Path(tmp) / "j-005",
                                 generated_at="2026-12-18T00:00:00+00:00",
                                 execution_result=files / "execution_result.json",
                                 module3_metrics=files / "j-005" / "metrics.json")
            path = Path(tmp) / "j-005" / orch.OUTPUT_FILE_NAME
            output = json.loads(path.read_text(encoding="utf-8"))
            h = build(execution, metrics, module4_output=path)
        self.assertEqual(output["critic"]["outcome"], "experiment_failed")
        self.assertIsNone(output["critic"]["critic_report"])
        self.assertIsNone(h["critic_report"])
        self.assert_six_fields(h)
        self.assertNotIn("pending", json.dumps(h).lower())
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_schema_refuses_the_left_out_run_fields(self):
        for key, value in (("error", "CUDA out of memory"), ("artifacts", ["a.log"]),
                           ("extra", {"gpu": "A100"})):
            with self.subTest(field=key):
                h = build()
                h["raw_metrics"]["runs"][0][key] = value
                errors = v1.validate_handoff_v1(h)
                self.assertTrue(any(f"unexpected field '{key}'" in e for e in errors), errors)

    def test_module4_never_writes_a_report_object_with_a_null_verdict(self):
        # A null verdict in v1 is a null critic_report. A report OBJECT always
        # has one of Module 4's five verdicts (Module 5's reader must still
        # keep a null verdict null if it ever meets one).
        h = build()
        h["critic_report"]["verdict"] = None
        self.assertTrue(v1.validate_handoff_v1(h))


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
# extracted_content - v0's structure, from module4_output.json of the job
# ===========================================================================

class TestExtractedContent(unittest.TestCase):

    KEYS = ("available", "text", "page_count", "pages", "images", "tables",
            "tables_requiring_review")

    def _module4_run(self, out, **kwargs):
        """The orchestrator on the real j-005 files (plus kwargs) -> out/."""
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_module4(output_dir=out, generated_at=FIXED, execution_result=ACTUAL_EXEC,
                             module3_metrics=ACTUAL_METRICS, **kwargs)
        return (out / orch.OUTPUT_FILE_NAME,
                json.loads((out / orch.HANDOFF_FILE_NAME).read_text(encoding="utf-8")))

    def test_without_module4_output_nothing_is_available(self):
        content = build()["extracted_content"]
        self.assertEqual(tuple(content), self.KEYS)
        self.assertEqual(content, {"available": False, "text": None, "page_count": None,
                                   "pages": [], "images": [], "tables": [],
                                   "tables_requiring_review": []})

    def test_actual_j005_module4_output_without_a_pdf_matches_v0(self):
        with tempfile.TemporaryDirectory() as tmp:
            module4_output, v0 = self._module4_run(Path(tmp) / "j-005", vlm_mode="off")
            h = build(module4_output=module4_output)
        self.assertEqual(h["extracted_content"], v0["extracted_content"])
        self.assertEqual(h["extracted_content"], v1.empty_extracted_content())
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_pdf_content_is_exactly_v0s_for_the_same_module4_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "paper").mkdir()
            pdf, _ = gen.build_sample_inputs(Path(tmp) / "paper")
            out = Path(tmp) / "j-005"
            module4_output, v0 = self._module4_run(out, pdf_path=pdf, vlm_mode="mock")
            h = build(module4_output=module4_output)
            content = h["extracted_content"]
            self.assertEqual(content, v0["extracted_content"])
            self.assertTrue(content["available"])
            self.assertTrue(content["text"])
            self.assertEqual(len(content["pages"]), content["page_count"])
            self.assertTrue(content["images"])
            for image in content["images"]:
                self.assertIsNone(image["description"])        # mock never becomes one
                self.assertTrue((out / image["file_path"]).is_file())
        self.assertEqual(v1.validate_handoff_v1(h), [])
        plain = build()                                         # the PDF changes nothing else
        for field in v1.TOP_LEVEL_FIELDS[:-2]:
            self.assertEqual(h[field], plain[field], field)
        for key in ("verdict", "summary", "entries"):
            self.assertEqual(h["critic_report"][key], plain["critic_report"][key])

    def test_module4_output_of_another_job_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            module4_output, _ = self._module4_run(Path(tmp) / "o", job_id="j-999")
            with self.assertRaises(v1.HandoffError):
                build(module4_output=module4_output)

    def test_something_else_is_refused_as_module4_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            module4_output, v0 = self._module4_run(Path(tmp) / "o", vlm_mode="off")
            output = json.loads(module4_output.read_text(encoding="utf-8"))
        broken = copy.deepcopy(output)
        del broken["stages"]
        for bad in (v0, {"job_id": "j-005"}, broken):
            with self.subTest(bad=list(bad)[:3]), self.assertRaises(v1.HandoffError):
                build(module4_output=bad)

    def test_unavailable_content_cannot_be_filled_in(self):
        for key, value in (("text", "invented text"), ("page_count", 3),
                           ("pages", [{"page_number": 1, "text": "x"}])):
            with self.subTest(key=key):
                h = build()
                h["extracted_content"][key] = value
                self.assertTrue(v1.validate_handoff_v1(h))
        h = build()
        h["extracted_content"]["source"] = "anything"           # v0's seven keys only
        self.assertTrue(v1.validate_handoff_v1(h))

    def test_command_line_finds_module4_output_and_leaves_v0_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp) / "outputs"
            (outputs / "j-005").mkdir(parents=True)
            execution = outputs / "execution_result.json"
            execution.write_bytes(ACTUAL_EXEC.read_bytes())
            (outputs / "j-005" / "metrics.json").write_bytes(ACTUAL_METRICS.read_bytes())
            (Path(tmp) / "paper").mkdir()
            pdf, _ = gen.build_sample_inputs(Path(tmp) / "paper")
            _, v0 = self._module4_run(outputs / "j-005", pdf_path=pdf, vlm_mode="off")
            v0_bytes = (outputs / "j-005" / orch.HANDOFF_FILE_NAME).read_bytes()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = v1.main([str(execution), "--out-root", str(outputs)])
            self.assertEqual(code, 0, buffer.getvalue())
            self.assertIn("module4 output:", buffer.getvalue())
            self.assertIn("(found automatically)", buffer.getvalue())
            written = json.loads((outputs / "j-005" / v1.HANDOFF_FILE_NAME)
                                 .read_text(encoding="utf-8"))
            self.assertEqual((outputs / "j-005" / orch.HANDOFF_FILE_NAME).read_bytes(), v0_bytes)
        self.assertEqual(written["extracted_content"], v0["extracted_content"])
        self.assertTrue(written["extracted_content"]["available"])
        self.assertEqual(v1.validate_handoff_v1(written), [])


# ===========================================================================
# critic_report from module4_output.json - consistency and privacy
# ===========================================================================

class TestModule4OutputConsistency(unittest.TestCase):

    def _module4_run(self, out, execution=ACTUAL_EXEC, metrics=ACTUAL_METRICS, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_module4(output_dir=out, generated_at="2026-12-18T00:00:00+00:00",
                             execution_result=execution, module3_metrics=metrics, **kwargs)
        path = out / orch.OUTPUT_FILE_NAME
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_critic_report_is_module4_outputs_own_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, output = self._module4_run(Path(tmp) / "j-005", vlm_mode="off")
            h = build(module4_output=path)
        self.assertEqual(h["critic_report"], output["critic"]["critic_report"])
        self.assertEqual(h["critic_report"]["generated_at"], "2026-12-18T00:00:00+00:00")
        self.assertEqual(h["critic_report"]["verdict"], "inconclusive")
        self.assertEqual(h["raw_metrics"], build()["raw_metrics"])   # from the Module 3 files
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_null_verdict_stays_null_with_module4_output(self):
        # Module 3's PROPOSED timeout shape (no real timeout output exists).
        execution, metrics = load_actual()
        execution.update(status="timeout", stdout="", stderr="Execution timed out",
                         exit_code=None)
        with tempfile.TemporaryDirectory() as tmp:
            files = Path(tmp) / "in"
            (files / "j-005").mkdir(parents=True)
            (files / "execution_result.json").write_text(json.dumps(execution), encoding="utf-8")
            (files / "j-005" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
            path, output = self._module4_run(Path(tmp) / "j-005",
                                             execution=files / "execution_result.json",
                                             metrics=files / "j-005" / "metrics.json")
            h = build(execution, metrics, module4_output=path)
        self.assertEqual(output["critic"]["outcome"], "experiment_failed")
        self.assertIsNone(h["critic_report"])                   # null, never "pending"
        self.assertNotIn("pending", json.dumps(h).lower())
        self.assertEqual(v1.validate_handoff_v1(h), [])

    def test_a_different_review_is_refused_not_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, output = self._module4_run(Path(tmp) / "j-005", vlm_mode="off")
        changes = {
            "verdict": lambda o: o["critic"]["critic_report"].update(verdict="concerns"),
            "entries": lambda o: o["critic"]["critic_report"]["entries"].pop(),
            "outcome": lambda o: o["critic"].update(outcome="experiment_failed"),
            "runs": lambda o: o["critic"]["module3"]["runs"][0]["metrics"].update(accuracy=0.5),
        }
        for name, change in changes.items():
            with self.subTest(changed=name):
                changed = copy.deepcopy(output)
                change(changed)
                with self.assertRaises(v1.HandoffError):
                    build(module4_output=changed)

    def test_notes_alone_may_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, output = self._module4_run(Path(tmp) / "j-005", vlm_mode="off")
        output["critic"]["critic_report"]["notes"].append("A note only Module 4 wrote.")
        h = build(module4_output=output)
        self.assertIn("A note only Module 4 wrote.", h["critic_report"]["notes"])

    def test_review_of_the_temporary_schema_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "paper").mkdir()
            _, temporary = gen.build_sample_inputs(Path(tmp) / "paper")
            _, output = self._module4_run(Path(tmp) / "o", execution=temporary,
                                          metrics=None, job_id="j-005")
        self.assertIsNone(output["critic"]["module3"])
        with self.assertRaises(v1.HandoffError):
            build(module4_output=output)

    def test_home_folder_paths_are_rejected_outside_the_paper_text(self):
        for where, put in (
                ("critic_report", lambda h: h["critic_report"]["notes"].append(
                    "see C:\\Users\\Someone\\data\\x.csv")),
                ("execution_result", lambda h: h["execution_result"].update(
                    stderr="/home/someone/run.py failed")),
                ("raw_metrics", lambda h: h["raw_metrics"]["source"].update(
                    runs_source="/Users/someone/metrics.json"))):
            with self.subTest(field=where):
                h = build()
                put(h)
                self.assertTrue(any("home-folder path" in e for e in v1.validate_handoff_v1(h)))
        h = build()                                             # redacted form is fine
        h["critic_report"]["notes"].append("see C:\\Users\\<redacted>\\data\\x.csv")
        self.assertEqual(v1.validate_handoff_v1(h), [])
        h = build()                                             # paper text is content
        h["extracted_content"].update(available=True, text="Data in /home/alice/data.",
                                      page_count=1,
                                      pages=[{"page_number": 1, "text": "Data in /home/alice/data."}])
        self.assertEqual(v1.validate_handoff_v1(h), [])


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


# ===========================================================================
# ACTUAL j-005 output, REVISED 2026-12-15 (tests/fixtures/module3_actual_rev2/)
# ===========================================================================

REV2 = Path(__file__).resolve().parent / "fixtures" / "module3_actual_rev2" / "outputs"
REV2_EXEC = REV2 / "execution_result.json"
REV2_METRICS = REV2 / "j-005" / "metrics.json"


class TestActualRev2J005(unittest.TestCase):
    """Module 3's revised real j-005 files -> Module 4 output -> v1."""

    @classmethod
    def setUpClass(cls):
        cls.execution = json.loads(REV2_EXEC.read_text(encoding="utf-8"))
        cls._tmp = tempfile.TemporaryDirectory()
        out = Path(cls._tmp.name) / "j-005"
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_module4(output_dir=out, generated_at=FIXED, execution_result=REV2_EXEC,
                             module3_metrics=REV2_METRICS, vlm_mode="off")
        cls.module4_output = out / orch.OUTPUT_FILE_NAME
        cls.handoff = v1.build_module5_handoff_v1(REV2_EXEC, REV2_METRICS,
                                                  module4_output=cls.module4_output,
                                                  generated_at=FIXED)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_valid_against_v1_schema_and_critic_report_schema(self):
        self.assertEqual(v1.validate_handoff_v1(self.handoff), [])
        self.assertEqual(validate(json.loads(json.dumps(self.handoff)), V1_SCHEMA), [])

    def test_duration_s_and_resource_usage_are_verbatim(self):
        block = self.handoff["execution_result"]
        self.assertEqual(block["duration_s"], 22.033)
        self.assertEqual(block["resource_usage"], self.execution["resource_usage"])
        expected = {k: v for k, v in self.execution.items()
                    if k not in ("job_id", "paper_id", "hypothesis_id", "history", "metrics")}
        self.assertEqual(block, expected)

    def test_runs_keep_the_six_v1_fields_execution_time_stays_in_module4_output(self):
        runs = self.handoff["raw_metrics"]["runs"]
        self.assertEqual([set(r) for r in runs], [RUN_FIELDS] * 3)
        self.assertEqual([r["metrics"] for r in runs],
                         [h["metrics"] for h in self.execution["history"]])
        output = json.loads(self.module4_output.read_text(encoding="utf-8"))
        self.assertEqual([r["extra"] for r in output["critic"]["module3"]["runs"]],
                         [{"execution_time": h["execution_time"]}
                          for h in self.execution["history"]])

    def test_fresh_critic_report_is_module4_outputs_own_and_inconclusive(self):
        output = json.loads(self.module4_output.read_text(encoding="utf-8"))
        report = self.handoff["critic_report"]
        self.assertEqual(report, output["critic"]["critic_report"])
        self.assertEqual((report["job_id"], report["verdict"]), ("j-005", "inconclusive"))
        self.assertEqual({e["verdict"] for e in report["entries"]}, {"inconclusive"})

    def test_extracted_content_is_unavailable_not_invented(self):
        self.assertEqual(self.handoff["extracted_content"], v1.empty_extracted_content())

    def test_old_module4_output_is_refused_with_the_revised_files(self):
        # A review of the FIRST files must not be paired with the revised runs.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            orch.run_module4(output_dir=Path(tmp) / "j-005", generated_at=FIXED,
                             execution_result=ACTUAL_EXEC, module3_metrics=ACTUAL_METRICS)
            old = Path(tmp) / "j-005" / orch.OUTPUT_FILE_NAME
            with self.assertRaisesRegex(v1.HandoffError, "run records differ"):
                v1.build_module5_handoff_v1(REV2_EXEC, REV2_METRICS, module4_output=old)

    def test_no_machine_paths(self):
        text = json.dumps(self.handoff)
        for bad in ("lenovo", "Users", ":\\\\"):
            with self.subTest(text=bad):
                self.assertNotIn(bad, text)


if __name__ == "__main__":
    unittest.main()
