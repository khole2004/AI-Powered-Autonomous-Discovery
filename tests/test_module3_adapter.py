"""
Tests for src/critic/module3_adapter.py (Module 3 adapter).

Three kinds of test, kept apart and labelled:

1. SYNTHETIC tests (first part of this file, up to the "ACTUAL" banner):
   files in tests/fixtures/module3_provisional/ written by Module 4 from the
   Module 3 developer's description, plus the draft-contract example. They
   check edge cases the real files do not contain. They prove nothing about
   Module 3's real output.
2. ACTUAL-OUTPUT validation (TestActualFiles, TestActualFilesDisagreements,
   TestActualIntegration): the real, successful j-005 files in
   tests/fixtures/module3_actual/, checked by SHA-256, through the adapter,
   CriticAgent and the orchestrator.
3. PROPOSAL / CONTRACT tests (TestProposedTimeoutContract): Module 3's
   PROPOSED timeout shape applied to copies of the real files. Not actual
   output validation; such input must be reported as outside the verified
   scope.

Run from the project root:

    python -m unittest discover -s tests -v
"""

import ast
import contextlib
import copy
import io
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

import pdf_fixtures as fx  # also puts src/ on sys.path

from critic import module3_adapter as m3
from critic import report as rp
from critic import stats_checks as sc
from schema_validator import load_schema, validate

OUTPUTS = Path(__file__).resolve().parent / "fixtures" / "module3_provisional" / "outputs"
CRITIC_SCHEMA = load_schema(fx.SRC_DIR / "critic" / "schemas"
                            / "module4_critic_report_schema.json")
METRICS = ["accuracy", "precision", "recall", "f1_score"]


def load_fixtures():
    execution = json.loads((OUTPUTS / "execution_result.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUTPUTS / "j-005" / "metrics.json").read_text(encoding="utf-8"))
    return execution, metrics


class TestFixtureRoundTrip(unittest.TestCase):
    """Everything the (synthetic) Module 3 files contain is preserved."""

    @classmethod
    def setUpClass(cls):
        cls.execution, cls.metrics = load_fixtures()
        paths = m3.find_module3_files(OUTPUTS)
        cls.paths = paths
        cls.parsed = m3.load_module3_result(*paths)
        cls.block = cls.parsed["module3"]

    def test_files_are_found_in_the_expected_layout(self):
        self.assertEqual(self.paths, (OUTPUTS / "execution_result.json",
                                      OUTPUTS / "j-005" / "metrics.json"))

    def test_identifiers_are_preserved_separately(self):
        self.assertEqual(self.block["job_id"], "j-005")
        self.assertEqual(self.block["paper_id"], "j-005")
        self.assertEqual(self.block["hypothesis_id"], "h-005")
        self.assertEqual(self.parsed["experiment_id"], "j-005")

    def test_runs_seeds_status_and_sample_size(self):
        self.assertEqual(self.block["num_runs"], 3)
        self.assertEqual(self.block["seeds"], [42, 43, 44])
        self.assertEqual([r["run_id"] for r in self.block["runs"]],
                         ["j-005-run-1", "j-005-run-2", "j-005-run-3"])
        self.assertEqual({r["status"] for r in self.block["runs"]}, {"completed"})
        self.assertEqual(self.parsed["status"], "completed")
        self.assertEqual(self.block["sample_size_per_run"], 30)

    def test_run_level_values_are_exactly_the_input_values(self):
        for raw, run in zip(self.execution["runs"], self.block["runs"]):
            self.assertEqual(run["metrics"], raw["metrics"])
        for name in METRICS:
            self.assertEqual([v["value"] for v in self.block["metric_summary"][name]["run_values"]],
                             [r["metrics"][name] for r in self.execution["runs"]])

    def test_means_and_stds_are_the_reported_ones(self):
        for name in METRICS:
            summary = self.block["metric_summary"][name]
            self.assertEqual(summary["mean"], self.metrics["metrics"][name]["mean"])
            self.assertEqual(summary["std"], self.metrics["metrics"][name]["std"])
            self.assertEqual(summary["derived"]["std_matches"], "sample (n-1)")

    def test_internal_metric_records(self):
        self.assertEqual([m["name"] for m in self.parsed["metrics"]], METRICS)
        for record in self.parsed["metrics"]:
            self.assertEqual(record["value"], self.metrics["metrics"][record["name"]]["mean"])
            # The value is a mean over 3 RUNS; the 30 evaluation samples per
            # run are not independent observations of that mean, so they
            # are not passed as n - they stay in module3 as metadata.
            self.assertIsNone(record["n"])
            self.assertIsNone(record["ci_lower"])
        self.assertEqual(self.block["sample_size_per_run"], 30)
        self.assertEqual([r["sample_size"] for r in self.block["runs"]], [30, 30, 30])

    def test_artifacts_are_kept_verbatim(self):
        self.assertEqual(self.block["artifacts"],
                         {"execution_result": self.execution["artifacts"]})
        self.assertEqual(len(self.block["artifacts"]["execution_result"]["plots"]), 4)

    def test_no_comparisons_is_stated_not_hidden(self):
        self.assertEqual(self.parsed["comparisons"], [])
        self.assertIsNone(self.block["comparison_metadata"])
        self.assertFalse(self.block["comparisons_checked"])
        self.assertTrue(any("No model/group comparison" in n for n in self.block["notes"]))

    def test_consistent_fixture_raises_no_other_notes(self):
        # Only informational notes; none that reports a problem.
        notes = self.block["notes"]
        expected = ("Each metric value given to the checks is a mean over 3",
                    "Reported standard deviations are sample (ddof=1)",
                    "No model/group comparison metadata",
                    "artifact path(s) are not accessible")  # synthetic paths
        self.assertEqual(len(notes), len(expected), notes)
        for fragment in expected:
            self.assertTrue(any(fragment in n for n in notes), (fragment, notes))

    def test_marked_provisional(self):
        # IS_VERIFIED covers only the real format; synthetic input is NOT it.
        self.assertIsNone(self.block["input_format"])
        self.assertFalse(self.block["verified_against_real_files"])
        self.assertTrue(self.parsed["is_temporary_schema"])
        self.assertEqual(self.parsed["schema_version"], m3.PROVISIONAL_SCHEMA_VERSION)
        self.assertEqual(self.block["sources"], [str(p) for p in self.paths])

    def test_inputs_are_not_modified(self):
        execution, metrics = load_fixtures()
        before = copy.deepcopy((execution, metrics))
        m3.parse_module3_result(execution, metrics)
        self.assertEqual((execution, metrics), before)

    def test_result_is_json_serialisable(self):
        self.assertEqual(json.loads(json.dumps(self.parsed)), self.parsed)


class TestCompatibilityWithTheChecks(unittest.TestCase):
    """The adapter's output feeds the existing pipeline unchanged."""

    def test_same_internal_keys_as_the_temporary_adapter(self):
        execution, metrics = load_fixtures()
        parsed = m3.parse_module3_result(execution, metrics)
        reference = sc.parse_execution_result(sc.EXAMPLE_EXECUTION_RESULT)
        self.assertEqual(set(parsed) - {"module3"}, set(reference))
        self.assertEqual(set(parsed["metrics"][0]), set(reference["metrics"][0]))

    def test_checks_and_report_run_and_conform(self):
        execution, metrics = load_fixtures()
        stats_report = m3.run_module3_checks(execution, metrics)
        self.assertEqual(stats_report["module3"]["job_id"], "j-005")
        self.assertEqual(stats_report["summary"]["fail"], 0)
        report = rp.build_critic_report(stats_report, generated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(report["job_id"], "j-005")
        self.assertEqual(validate(json.loads(json.dumps(report)), CRITIC_SCHEMA), [])
        # Only trivial checks (value ranges, sample size) can run on means
        # without comparisons or intervals - so no verdict of "no issues".
        self.assertEqual(report["verdict"], "inconclusive")

    def test_report_helper_keeps_ids_and_marks_the_input_provisional(self):
        execution, metrics = load_fixtures()
        report, stats_report = m3.build_module3_critic_report(
            execution, metrics, generated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual((report["job_id"], report["job_id_source"]), ("j-005", "provided"))
        self.assertEqual(stats_report["module3"]["paper_id"], "j-005")
        self.assertEqual(stats_report["module3"]["hypothesis_id"], "h-005")
        self.assertEqual(report["verdict"], "inconclusive")
        self.assertEqual(validate(json.loads(json.dumps(report)), CRITIC_SCHEMA), [])
        notes = " ".join(report["notes"])
        self.assertIn("PROVISIONAL format", notes)
        self.assertIn("not been verified against real Module 3 files", notes)
        self.assertNotIn("TEMPORARY test schema", notes)
        self.assertIn("Module 3 input: No model/group comparison metadata", notes)
        # No hypothesis-test or significance language for means of 3 runs.
        for entry in report["entries"]:
            self.assertEqual(entry["verdict"], "inconclusive")
            self.assertIsNone(entry["p_value"])
            self.assertIsNone(entry["effect_size"])

    def test_report_for_a_timed_out_job_lists_why(self):
        execution, metrics = load_fixtures()
        execution["runs"][2]["status"] = "timeout"
        report, _ = m3.build_module3_critic_report(execution, metrics)
        self.assertTrue(any("'timeout'" in n for n in report["notes"]))

    def test_checkable_comparisons_are_passed_through(self):
        execution, _ = load_fixtures()
        execution["comparisons"] = [
            {"name": "model_vs_baseline", "test": "two_sample_t",
             "statistic": 2.5, "df": 58, "p_value": 0.015, "n_a": 30, "n_b": 30}]
        parsed = m3.parse_module3_result(execution)
        self.assertTrue(parsed["module3"]["comparisons_checked"])
        self.assertEqual(parsed["comparisons"][0]["name"], "model_vs_baseline")
        report = sc.run_checks(parsed)
        self.assertIn("p_value_consistency", {c["check"] for c in report["checks"]})

    def test_unknown_comparison_format_is_kept_but_not_checked(self):
        execution, _ = load_fixtures()
        execution["comparisons"] = [{"model_a": "cnn", "model_b": "svm", "winner": "cnn"}]
        parsed = m3.parse_module3_result(execution)
        self.assertEqual(parsed["comparisons"], [])
        self.assertFalse(parsed["module3"]["comparisons_checked"])
        self.assertEqual(parsed["module3"]["comparison_metadata"], execution["comparisons"])
        self.assertTrue(any("NOT checked" in n for n in parsed["module3"]["notes"]))


class TestNothingIsGuessed(unittest.TestCase):

    def setUp(self):
        self.execution, self.metrics = load_fixtures()

    def parse(self):
        return m3.parse_module3_result(self.execution, self.metrics)

    def test_paper_id_is_never_derived_from_job_id(self):
        del self.execution["paper_id"]
        block = self.parse()["module3"]
        self.assertEqual(block["job_id"], "j-005")
        self.assertIsNone(block["paper_id"])

    def test_paper_id_different_from_job_id_is_kept(self):
        self.execution["paper_id"] = "arxiv-2401.00001"
        self.assertEqual(self.parse()["module3"]["paper_id"], "arxiv-2401.00001")

    def test_missing_mean_gives_no_value_to_the_checks(self):
        del self.metrics["metrics"]["recall"]
        parsed = self.parse()
        recall = next(m for m in parsed["metrics"] if m["name"] == "recall")
        self.assertIsNone(recall["value"])
        derived = parsed["module3"]["metric_summary"]["recall"]["derived"]
        values = [r["metrics"]["recall"] for r in self.execution["runs"]]
        self.assertTrue(math.isclose(derived["mean_of_runs"], statistics.fmean(values)))
        self.assertIn("not reported", derived["source"])

    def test_status_not_reported_stays_none(self):
        del self.execution["status"]
        self.assertIsNone(self.parse()["status"])

    def test_no_metrics_file_still_works(self):
        parsed = m3.parse_module3_result(self.execution)
        self.assertEqual(parsed["module3"]["num_runs"], 3)
        self.assertEqual(parsed["module3"]["sample_size_per_run"], 30)
        self.assertTrue(all(m["value"] is None for m in parsed["metrics"]))


class TestContradictionsAndBadInput(unittest.TestCase):

    def setUp(self):
        self.execution, self.metrics = load_fixtures()

    def assertSchemaError(self, fragment):
        with self.assertRaises(m3.SchemaError) as ctx:
            m3.parse_module3_result(self.execution, self.metrics)
        self.assertIn(fragment, str(ctx.exception))

    def test_files_for_different_jobs_are_refused(self):
        self.metrics["job_id"] = "j-006"
        self.assertSchemaError("disagree on job_id")

    def test_different_hypothesis_is_refused(self):
        self.metrics["hypothesis_id"] = "h-999"
        self.assertSchemaError("disagree on hypothesis_id")

    def test_files_reporting_different_means_are_refused(self):
        self.execution["metrics"] = {"accuracy": {"mean": 0.5}}
        self.assertSchemaError("accuracy.mean")

    def test_unknown_status_word(self):
        self.execution["status"] = "partially_done"
        self.assertSchemaError("not a known status")

    def test_bad_types(self):
        cases = {
            "seed": ("seed", True), "seed_str": ("seed", "42"),
            "nan": ("metrics", {"accuracy": float("nan")}),
            "text_value": ("metrics", {"accuracy": "high"}),
            "sample_size": ("sample_size", 0),
        }
        for label, (field, value) in cases.items():
            with self.subTest(case=label):
                execution = copy.deepcopy(self.execution)
                execution["runs"][0][field] = value
                with self.assertRaises(m3.SchemaError):
                    m3.parse_module3_result(execution, self.metrics)

    def test_duplicate_run_ids(self):
        self.execution["runs"][1]["run_id"] = self.execution["runs"][0]["run_id"]
        self.assertSchemaError("run_id values repeat")

    def test_aliases_that_disagree(self):
        self.execution["runs"][0]["random_seed"] = 99
        self.assertSchemaError("must agree")

    def test_not_an_object(self):
        for bad in ([], "x", None, 3):
            with self.subTest(value=bad), self.assertRaises(m3.SchemaError):
                m3.parse_module3_result(bad)


class TestNotes(unittest.TestCase):
    """Inconsistencies that are not malformed input are noted, not hidden."""

    def setUp(self):
        self.execution, self.metrics = load_fixtures()

    def notes(self):
        return m3.parse_module3_result(self.execution, self.metrics)["module3"]["notes"]

    def test_wrong_reported_mean(self):
        self.metrics["metrics"]["accuracy"]["mean"] = 0.95
        self.assertTrue(any("mean of 'accuracy'" in n for n in self.notes()))

    def test_wrong_reported_std(self):
        self.metrics["metrics"]["precision"]["std"] = 0.2
        self.assertTrue(any("std of 'precision'" in n for n in self.notes()))

    def test_population_std_is_recognised(self):
        values = [r["metrics"]["accuracy"] for r in self.execution["runs"]]
        self.metrics["metrics"]["accuracy"]["std"] = round(statistics.pstdev(values), 4)
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertEqual(parsed["module3"]["metric_summary"]["accuracy"]["derived"]["std_matches"],
                         "population (n)")

    def test_repeated_seeds(self):
        for run in self.execution["runs"]:
            run["seed"] = 42
        self.assertTrue(any("seeds repeat" in n for n in self.notes()))

    def test_failed_run_in_a_completed_job(self):
        self.execution["runs"][2]["status"] = "failed"
        self.execution["runs"][2]["error"] = "CUDA out of memory"
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertTrue(any("run(s) report status 'failed'" in n
                            for n in parsed["module3"]["notes"]))
        self.assertEqual(parsed["module3"]["runs"][2]["error"], "CUDA out of memory")
        # The failed run is excluded from the derived statistics.
        self.assertEqual(parsed["module3"]["metric_summary"]["accuracy"]["derived"]["n_runs"], 2)

    def test_percentage_scale(self):
        self.execution["runs"][0]["metrics"]["accuracy"] = 90.0
        self.assertTrue(any("outside 0-1" in n for n in self.notes()))

    def test_unknown_fields_are_kept(self):
        self.execution["model_name"] = "resnet18"
        self.execution["runs"][0]["duration_s"] = 12.5
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertEqual(parsed["module3"]["unmapped_fields"],
                         {"execution_result": {"model_name": "resnet18"}})
        self.assertEqual(parsed["module3"]["runs"][0]["extra"], {"duration_s": 12.5})
        self.assertTrue(any("model_name" in n for n in parsed["module3"]["notes"]))

    def test_different_sample_sizes(self):
        self.execution["runs"][0]["sample_size"] = 25
        del self.metrics["sample_size_per_run"]
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertIsNone(parsed["module3"]["sample_size_per_run"])
        self.assertTrue(all(m["n"] is None for m in parsed["metrics"]))


class TestFailedAndTimedOut(unittest.TestCase):
    """Timeouts and failures are kept apart from finished experiments."""

    def setUp(self):
        self.execution, self.metrics = load_fixtures()

    def test_timed_out_job_is_not_reviewable_but_stays_a_timeout(self):
        self.execution["status"] = "timeout"
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertEqual(parsed["status"], "failed")           # critic: no verdict
        self.assertIn("timed out", parsed["error"])
        self.assertEqual(parsed["module3"]["status"], "timeout")
        self.assertEqual(parsed["module3"]["status_reported"],
                         {"execution_result": "timeout"})
        self.assertIsNone(parsed["module3"]["error"])           # nothing invented
        self.assertTrue(any("must not be reviewed" in n for n in parsed["module3"]["notes"]))

    def test_failed_job_keeps_its_own_error(self):
        self.execution["status"] = "error"
        self.execution["error"] = "OOM"
        parsed = m3.parse_module3_result(self.execution, self.metrics)
        self.assertEqual((parsed["status"], parsed["error"]), ("failed", "OOM"))
        self.assertEqual(parsed["module3"]["status"], "failed")

    def test_failed_and_timed_out_runs_are_counted_separately(self):
        self.execution["runs"][1]["status"] = "failed"
        self.execution["runs"][2]["status"] = "timed_out"
        block = m3.parse_module3_result(self.execution, self.metrics)["module3"]
        self.assertEqual((block["num_completed_runs"], block["num_failed_runs"],
                          block["num_timeout_runs"]), (1, 1, 1))
        self.assertEqual([r["status"] for r in block["runs"]],
                         ["completed", "failed", "timeout"])
        self.assertEqual(block["runs"][2]["status_reported"], "timed_out")
        derived = block["metric_summary"]["accuracy"]["derived"]
        self.assertEqual(derived["n_runs"], 1)
        self.assertEqual(derived["mean_of_runs"],
                         self.execution["runs"][0]["metrics"]["accuracy"])
        self.assertTrue(any("'timeout'" in n for n in block["notes"]))
        self.assertTrue(any("'failed'" in n for n in block["notes"]))

    def test_runs_without_status_are_noted(self):
        del self.execution["runs"][0]["status"]
        notes = m3.parse_module3_result(self.execution, self.metrics)["module3"]["notes"]
        self.assertTrue(any("report no status" in n for n in notes))


class TestPlainMetricLists(unittest.TestCase):
    """A list of numbers is never treated as independent runs."""

    def setUp(self):
        self.execution, _ = load_fixtures()
        del self.execution["runs"]

    def test_plain_list_is_kept_but_not_linked(self):
        self.execution["metrics"] = {"accuracy": [0.9, 0.8667, 0.9333]}
        parsed = m3.parse_module3_result(self.execution)
        summary = parsed["module3"]["metric_summary"]["accuracy"]
        self.assertEqual(summary["unlinked_values"], [0.9, 0.8667, 0.9333])
        self.assertEqual(summary["run_values"], [])
        self.assertEqual(summary["derived"]["n_runs"], 0)
        self.assertIsNone(summary["derived"]["mean_of_runs"])
        self.assertEqual(parsed["module3"]["num_runs"], 0)
        self.assertIsNone(parsed["metrics"][0]["value"])
        self.assertIsNone(parsed["metrics"][0]["n"])
        self.assertTrue(any("NOT treated as independent runs" in n
                            for n in parsed["module3"]["notes"]))

    def test_values_key_next_to_mean(self):
        self.execution["metrics"] = {"accuracy": {"mean": 0.9, "values": [0.9, 0.9]}}
        parsed = m3.parse_module3_result(self.execution)
        self.assertEqual(parsed["metrics"][0]["value"], 0.9)
        self.assertEqual(parsed["module3"]["metric_summary"]["accuracy"]["unlinked_values"],
                         [0.9, 0.9])

    def test_seeds_listed_beside_the_values_do_not_create_runs(self):
        self.execution["metrics"] = {"accuracy": [0.9, 0.8667, 0.9333]}
        self.execution["seeds"] = [42, 43, 44]
        block = m3.parse_module3_result(self.execution)["module3"]
        self.assertEqual(block["num_runs"], 0)
        self.assertEqual(block["unmapped_fields"]["execution_result"]["seeds"], [42, 43, 44])

    def test_bad_list_entries(self):
        self.execution["metrics"] = {"accuracy": [0.9, "x"]}
        with self.assertRaises(m3.SchemaError):
            m3.parse_module3_result(self.execution)


class TestWholeNumberTolerance(unittest.TestCase):

    def test_reported_mean_of_one_is_checked_strictly(self):
        # Runs average 0.99 (std 0.017). With the old +-0.05 tolerance a
        # reported mean of 1 and std of 0 were both accepted.
        execution, metrics = load_fixtures()
        for run, value in zip(execution["runs"], (1.0, 1.0, 0.97)):
            run["metrics"]["accuracy"] = value
        metrics["metrics"]["accuracy"]["mean"] = 1
        metrics["metrics"]["accuracy"]["std"] = 0
        notes = m3.parse_module3_result(execution, metrics)["module3"]["notes"]
        self.assertTrue(any("mean of 'accuracy'" in n for n in notes))
        self.assertTrue(any("std of 'accuracy'" in n for n in notes))


DRAFT_EXAMPLE = (Path(__file__).resolve().parent / "fixtures" / "module3_draft_contract"
                 / "execution_result_example.json")


class TestDraftContractExample(unittest.TestCase):
    """
    The example from Module 1's DRAFT ExecutionResult contract (copied
    verbatim): every documented field is recognised, nothing is inferred.
    """

    def setUp(self):
        self.data = json.loads(DRAFT_EXAMPLE.read_text(encoding="utf-8"))

    def test_every_documented_field_is_recognised(self):
        block = m3.parse_module3_result(self.data)["module3"]
        self.assertEqual(block["unmapped_fields"], {})
        self.assertEqual(block["execution"], {"execution_result": {
            "stdout": "...", "stderr": "", "exit_code": 0,
            "duration_s": 12.4, "attempts": 2}})
        self.assertEqual(block["artifacts"], {"execution_result": self.data["artifacts"]})

    def test_nothing_is_inferred(self):
        parsed = m3.parse_module3_result(self.data)
        block = parsed["module3"]
        self.assertEqual(block["job_id"], "j-001")
        self.assertIsNone(block["paper_id"])          # not in the contract
        self.assertIsNone(block["hypothesis_id"])
        self.assertEqual(block["status"], "completed")
        self.assertEqual(block["status_reported"], {"execution_result": "success"})
        # Plain per-group lists: kept, but never treated as runs or groups.
        self.assertEqual(block["num_runs"], 0)
        self.assertEqual(block["metric_summary"]["group_a"]["unlinked_values"],
                         self.data["metrics"]["group_a"])
        self.assertEqual(parsed["comparisons"], [])
        self.assertTrue(all(m["value"] is None for m in parsed["metrics"]))

    def test_report_is_inconclusive_without_comparison_metadata(self):
        report, _ = m3.build_module3_critic_report(self.data)
        self.assertEqual(report["verdict"], "inconclusive")
        self.assertTrue(all(e["p_value"] is None for e in report["entries"]))
        self.assertEqual(validate(json.loads(json.dumps(report)), CRITIC_SCHEMA), [])

    def test_contract_statuses(self):
        expected = {"success": ("completed", "completed"), "error": ("failed", "failed"),
                    "timeout": ("failed", "timeout")}
        for word, (internal, kept) in expected.items():
            with self.subTest(status=word):
                data = dict(self.data, status=word)
                parsed = m3.parse_module3_result(data)
                self.assertEqual((parsed["status"], parsed["module3"]["status"]), (internal, kept))

    def test_contract_types_are_enforced(self):
        bad = {"exit_code": "0", "attempts": 0, "duration_s": -1.0, "stdout": 5}
        for field, value in bad.items():
            with self.subTest(field=field), self.assertRaises(m3.SchemaError):
                m3.parse_module3_result(dict(self.data, **{field: value}))

    def test_exit_code_and_status_disagreeing_is_noted(self):
        for status, code in (("success", 1), ("error", 0)):
            with self.subTest(status=status, exit_code=code):
                notes = m3.parse_module3_result(
                    dict(self.data, status=status, exit_code=code))["module3"]["notes"]
                self.assertTrue(any("exit_code" in n for n in notes), notes)


class TestFilesAndCommandLine(unittest.TestCase):

    def test_missing_execution_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                m3.find_module3_files(tmp)

    def test_missing_metrics_file_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "execution_result.json").write_text(
                json.dumps({"job_id": "j-005"}), encoding="utf-8")
            self.assertEqual(m3.find_module3_files(tmp)[1], None)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "parsed.json"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = m3.main([str(OUTPUTS / "execution_result.json"),
                                str(OUTPUTS / "j-005" / "metrics.json"), "--json", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("hypothesis_id=h-005", buffer.getvalue())
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["module3"]["seeds"],
                             [42, 43, 44])

    def test_command_line_error(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = m3.main([str(OUTPUTS / "missing.json")])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", buffer.getvalue())

    def test_imports_only_the_checks_and_the_report(self):
        tree = ast.parse((fx.SRC_DIR / "critic" / "module3_adapter.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
        project = {n for n in names if n.startswith(("critic", "multimodal", "module4"))
                   or n in ("stats_checks", "report", "critic_agent")}
        # Never the agent, the orchestrator or the ingestion modules.
        self.assertEqual(project, {"critic", "stats_checks", "report"})



# ===========================================================================
# ACTUAL Module 3 output (tests/fixtures/module3_actual/) - regression tests
# ===========================================================================

import hashlib
import statistics as _st

from critic.critic_agent import CriticAgent
import module4_orchestrator as orch

ACTUAL = Path(__file__).resolve().parent / "fixtures" / "module3_actual" / "outputs"
ACTUAL_EXEC = ACTUAL / "execution_result.json"
ACTUAL_METRICS = ACTUAL / "j-005" / "metrics.json"
# SHA-256 of the committed fixtures, computed with line endings normalised to
# LF (a Windows checkout with core.autocrlf may turn them into CRLF).
# execution_result.json is byte-identical to Module 3's file. metrics.json is
# Module 3's file with ONE documented change: its five absolute artifact paths
# (C:\Users\<developer>\...\outputs\j-005\<name>) were replaced by the
# relative form Module 3 itself uses in execution_result.json
# (outputs/j-005/<name>). Original SHA-256 of metrics.json, as received:
# 43ec45c02efb8fee1b8b8cddcb9fc0f9fd6e8f363b82a7cf83b066f57462764d.
ACTUAL_HASHES = {
    ACTUAL_EXEC: "176380e7e6092199823c58e65bdb445798c5fa9e24d030c0d758ea58150659b9",
    ACTUAL_METRICS: "746a41cacb95f0504f006067f856102bf7015c9834dbe05bb842711d8284a262",
}
OUTPUT_SCHEMA = load_schema(fx.SRC_DIR / "schemas" / "module4_output_schema.json")
HANDOFF_SCHEMA = load_schema(fx.SRC_DIR / "schemas" / "module5_handoff_schema.json")
FIXED = "2026-12-14T00:00:00+00:00"


def load_actual():
    return (json.loads(ACTUAL_EXEC.read_text(encoding="utf-8")),
            json.loads(ACTUAL_METRICS.read_text(encoding="utf-8")))


def proposed_timeout(execution):
    """The timeout shape PROPOSED by Module 3 (not yet seen in real output)."""
    execution = copy.deepcopy(execution)
    execution.update(status="timeout", stdout="", stderr="Execution timed out",
                     exit_code=None)
    return execution


def run_level_timeout(execution, metrics, index=2):
    """Run `index` timed out; every copy of the run data updated consistently."""
    execution, metrics = copy.deepcopy(execution), copy.deepcopy(metrics)
    for runs in (execution["history"], execution["metrics"]["runs"], metrics["runs"]):
        runs[index]["execution_status"] = "timeout"
        runs[index]["metrics"] = {}
        if "status" in runs[index]:
            runs[index]["status"] = "timeout"
    ok = [r for i, r in enumerate(execution["history"]) if i != index]
    for container, lists in ((execution["metrics"], execution["metrics"]),
                             (metrics, metrics["metrics"])):
        container["successful_runs"] = len(ok)
        for name in METRICS:
            values = [r["metrics"][name] for r in ok]
            lists[name] = values
            container["summary"][name] = {
                "mean": round(_st.fmean(values), 4), "std": round(_st.pstdev(values), 4),
                "values": values, "successful_runs": len(ok)}
    return execution, metrics


class TestActualFiles(unittest.TestCase):
    """The real j-005 files, exactly as received."""

    @classmethod
    def setUpClass(cls):
        cls.parsed = m3.load_module3_result(ACTUAL_EXEC, ACTUAL_METRICS)
        cls.block = cls.parsed["module3"]
        cls.execution, cls.metrics = load_actual()

    def test_fixtures_are_the_files_as_received(self):
        for path, digest in ACTUAL_HASHES.items():
            with self.subTest(file=path.name):
                data = path.read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_only_the_artifact_paths_were_normalised(self):
        # metrics.json: its artifact list now equals execution_result.json's
        # (Module 3's own relative form); every other field is as received.
        self.assertEqual(self.metrics["artifacts"], self.execution["artifacts"])
        self.assertEqual(self.metrics["artifacts"],
                         ["outputs/j-005/metrics.json", "outputs/j-005/metrics_accuracy.png",
                          "outputs/j-005/metrics_f1_score.png",
                          "outputs/j-005/metrics_precision.png",
                          "outputs/j-005/metrics_recall.png"])
        # No machine-specific path or user name is left in the committed files.
        for path in (ACTUAL_EXEC, ACTUAL_METRICS):
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=path.name):
                self.assertNotIn(":\\\\", text)       # JSON-escaped "C:\\"
                self.assertNotIn("Users", text)

    def test_verified_scope(self):
        self.assertTrue(m3.IS_VERIFIED)
        self.assertTrue(self.block["verified_against_real_files"])
        scope = self.block["verification_scope"]
        self.assertTrue(scope["verified"])
        self.assertIsNone(scope["outside_scope_reason"])
        # The scope is SUCCESSFUL output, checked against the actual files ...
        self.assertTrue(scope["scope"].startswith("Successful Module 3 output only"))
        self.assertIn("actual Module 3 files", scope["scope"])
        self.assertIn("execution_result.json", scope["scope"])
        self.assertIn("metrics.json", scope["scope"])
        # ... and timeouts and failures are explicitly excluded.
        self.assertTrue(any(s.startswith("timed-out jobs or runs") for s in scope["not_verified"]))
        self.assertTrue(any(s.startswith("failed jobs or runs") for s in scope["not_verified"]))
        self.assertFalse(self.parsed["is_temporary_schema"])
        self.assertEqual(self.parsed["schema_version"], "module3-ml-metrics-v2")
        # The draft-contract example is not the verified format.
        draft = m3.parse_module3_result(json.loads(DRAFT_EXAMPLE.read_text(encoding="utf-8")))
        self.assertFalse(draft["module3"]["verified_against_real_files"])
        self.assertTrue(draft["is_temporary_schema"])

    def test_every_field_is_recognised(self):
        self.assertEqual(self.block["unmapped_fields"], {})
        self.assertEqual([r["extra"] for r in self.block["runs"]], [{}, {}, {}])
        self.assertEqual(self.block["input_format"], "module3-ml-metrics-v2")
        self.assertEqual(self.block["input_schema_versions"],
                         {"metrics": "module3-ml-metrics-v2"})

    def test_ids_are_preserved_separately(self):
        self.assertEqual((self.block["job_id"], self.block["paper_id"],
                          self.block["hypothesis_id"]), ("j-005", "j-005", "h-005"))
        self.assertEqual(self.parsed["experiment_id"], "j-005")

    def test_history_is_authoritative_and_nothing_is_counted_twice(self):
        self.assertEqual(self.block["runs_source"], "execution_result.history")
        self.assertEqual(self.block["run_copies_checked"],
                         ["execution_result.history", "execution_result.metrics.runs",
                          "metrics.runs"])
        self.assertEqual(self.block["num_runs"], 3)
        for name in METRICS:
            summary = self.block["metric_summary"][name]
            self.assertEqual(summary["derived"]["n_runs"], 3)
            self.assertTrue(summary["unlinked_values_repeat_run_values"])

    def test_run_records_are_preserved(self):
        for raw, run in zip(self.execution["history"], self.block["runs"]):
            self.assertEqual(run["run_id"], raw["run_id"])
            self.assertEqual(run["seed"], raw["seed"])
            self.assertEqual(run["status"], "completed")
            self.assertEqual(run["status_reported"], raw["execution_status"])
            self.assertEqual(run["metrics"], raw["metrics"])
            self.assertEqual(run["sample_size"], raw["sample_size"])
        self.assertEqual(self.block["seeds"], [42, 43, 44])

    def test_reported_summary_and_counts(self):
        for name in METRICS:
            summary = self.block["metric_summary"][name]
            self.assertEqual(summary["mean"], self.metrics["summary"][name]["mean"])
            self.assertEqual(summary["std"], self.metrics["summary"][name]["std"])
            self.assertEqual(summary["successful_runs_reported"], 3)
            self.assertEqual(summary["derived"]["std_matches"], "population (n)")
        self.assertEqual(self.block["std_convention"], "population (ddof=0)")
        self.assertEqual(self.block["reported_counts"],
                         {"total_runs": 3, "successful_runs": 3, "sample_sizes": [30, 30, 30]})
        # Only the expected, informational notes - no inconsistency notes.
        for bad in ("does not match", "matches neither", "differ", "repeat across",
                    "outside 0-1", "not known"):
            self.assertFalse(any(bad in n for n in self.block["notes"]), (bad, self.block["notes"]))

    def test_sample_size_is_not_used_as_n(self):
        self.assertEqual(self.block["sample_size_per_run"], 30)
        self.assertTrue(all(m["n"] is None for m in self.parsed["metrics"]))
        self.assertTrue(any("NOT used as n" in n for n in self.block["notes"]))

    def test_no_comparison_design(self):
        self.assertEqual(self.block["comparison_metadata"], [])
        self.assertFalse(self.block["comparisons_checked"])
        self.assertEqual(self.parsed["comparisons"], [])
        self.assertTrue(any("present but EMPTY" in n for n in self.block["notes"]))

    def test_process_fields_and_stdout_kept_verbatim(self):
        execution = self.block["execution"]["execution_result"]
        for field in ("stdout", "stderr", "exit_code", "duration_s", "attempts", "total_reward"):
            self.assertEqual(execution[field], self.execution[field])

    def test_artifact_paths_are_reported_not_assumed(self):
        paths = {(a["source"], a["path"]): a for a in self.block["artifact_paths"]}
        self.assertEqual(len(paths), 10)
        self.assertTrue(all(a["path_kind"] == "relative" for a in paths.values()))
        for source in ("execution_result", "metrics"):
            local = {a["path"]: a["accessible"] for a in paths.values()
                     if a["source"] == source}
            with self.subTest(source=source):
                # metrics.json is the fixture itself; the plots were never shared.
                self.assertTrue(local["outputs/j-005/metrics.json"])
                self.assertEqual([p for p, ok in local.items() if not ok],
                                 ["outputs/j-005/metrics_accuracy.png",
                                  "outputs/j-005/metrics_f1_score.png",
                                  "outputs/j-005/metrics_precision.png",
                                  "outputs/j-005/metrics_recall.png"])
        self.assertTrue(any("8 of 10 artifact path(s) are not accessible" in n
                            for n in self.block["notes"]), self.block["notes"])
        # The original artifact lists are kept unchanged.
        self.assertEqual(self.block["artifacts"], {"execution_result": self.execution["artifacts"],
                                                   "metrics": self.metrics["artifacts"]})

    def test_absolute_paths_are_kept_but_never_accessed(self):
        # Module 3 really did send absolute Windows paths (normalised in the
        # committed fixture, see its README). Absolute paths are input data:
        # they are kept verbatim and NOT checked. To prove no check happens,
        # one of them is a path that really exists on this machine.
        execution, metrics = load_actual()
        foreign = r"C:\module3_machine\outputs\j-005\metrics_accuracy.png"
        existing = str(ACTUAL_METRICS.resolve())
        metrics["artifacts"] = [foreign, existing]
        block = m3.parse_module3_result(execution, metrics,
                                        artifact_base_dir=ACTUAL.parent)["module3"]
        for path in (foreign, existing):
            entry = next(a for a in block["artifact_paths"] if a["path"] == path)
            with self.subTest(path=path):
                self.assertEqual(entry["path_kind"], "absolute")
                self.assertIsNone(entry["accessible"])           # not even checked
                self.assertIsNone(entry["checked_as"])
                self.assertEqual(entry["not_checked_reason"],
                                 "absolute path from the input - not accessed")
        self.assertEqual(block["artifacts"]["metrics"], [foreign, existing])  # kept verbatim
        self.assertTrue(any("NOT accessed" in n for n in block["notes"]), block["notes"])

    def test_relative_path_leaving_the_artifact_folder_is_not_accessed(self):
        execution, metrics = load_actual()
        escaping = "../../module3_actual/outputs/j-005/metrics.json"
        metrics["artifacts"] = [escaping]
        block = m3.parse_module3_result(execution, metrics,
                                        artifact_base_dir=ACTUAL.parent)["module3"]
        entry = next(a for a in block["artifact_paths"] if a["path"] == escaping)
        self.assertEqual((entry["path_kind"], entry["accessible"], entry["checked_as"]),
                         ("relative", None, None))
        self.assertIn("leaves the artifact folder", entry["not_checked_reason"])

    def test_no_artifact_file_needs_to_exist(self):
        with tempfile.TemporaryDirectory() as empty:
            parsed = m3.load_module3_result(ACTUAL_EXEC, ACTUAL_METRICS,
                                            artifact_base_dir=empty)
            result = CriticAgent().review(ACTUAL_EXEC, metrics=ACTUAL_METRICS)
        self.assertTrue(all(a["accessible"] is False
                            for a in parsed["module3"]["artifact_paths"]))
        self.assertTrue(parsed["module3"]["verified_against_real_files"])
        self.assertEqual((result["outcome"], result["verdict"]), ("reviewed", "inconclusive"))

    def test_each_file_alone(self):
        alone = m3.load_module3_result(ACTUAL_EXEC)["module3"]
        self.assertEqual((alone["num_runs"], alone["runs_source"]), (3, "execution_result.history"))
        metrics_only = m3.load_module3_result(ACTUAL_METRICS)
        self.assertEqual(metrics_only["module3"]["num_runs"], 3)
        self.assertIsNone(metrics_only["status"])        # metrics.json has no status

    def test_command_line_finds_the_metrics_file(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = m3.main([str(ACTUAL_EXEC)])
        text = buffer.getvalue()
        self.assertEqual(code, 0, text)
        self.assertIn("(found automatically)", text)
        self.assertIn("runs=3 (completed 3, failed 0, timeout 0) from execution_result.history", text)
        self.assertIn("NOT ACCESSIBLE", text)

    def test_inputs_are_not_modified(self):
        execution, metrics = load_actual()
        before = copy.deepcopy((execution, metrics))
        m3.parse_module3_result(execution, metrics)
        self.assertEqual((execution, metrics), before)


class TestActualFilesDisagreements(unittest.TestCase):
    """Copies of the same data that disagree are refused, never merged."""

    def setUp(self):
        self.execution, self.metrics = load_actual()

    def assertRefused(self, fragment):
        with self.assertRaises(m3.SchemaError) as ctx:
            m3.parse_module3_result(self.execution, self.metrics)
        self.assertIn(fragment, str(ctx.exception))

    def test_run_copy_with_a_different_value(self):
        self.execution["metrics"]["runs"][1]["metrics"]["accuracy"] = 0.5
        self.assertRefused("runs differ")

    def test_metrics_file_with_a_different_seed(self):
        self.metrics["runs"][0]["seed"] = 7
        self.assertRefused("runs differ")

    def test_execution_status_and_status_disagree(self):
        self.execution["history"][0]["status"] = "timeout"
        self.assertRefused("must agree")

    def test_summaries_that_disagree(self):
        self.metrics["summary"]["accuracy"]["mean"] = 0.95
        self.assertRefused("accuracy.mean")

    def test_different_paper_id_in_metrics_file(self):
        self.metrics["paper_id"] = "p-999"
        self.assertRefused("disagree on paper_id")

    def test_paper_id_different_from_job_id_is_kept(self):
        for document in (self.execution, self.metrics):
            document["paper_id"] = "arxiv-2401.00001"
        block = m3.parse_module3_result(self.execution, self.metrics)["module3"]
        self.assertEqual((block["job_id"], block["paper_id"]), ("j-005", "arxiv-2401.00001"))

    def test_missing_paper_id_is_not_filled_from_job_id(self):
        del self.execution["paper_id"], self.metrics["paper_id"]
        self.assertIsNone(m3.parse_module3_result(self.execution, self.metrics)["module3"]["paper_id"])

    def test_count_mismatch_is_noted(self):
        self.execution["metrics"]["successful_runs"] = 2
        self.metrics["successful_runs"] = 2
        notes = m3.parse_module3_result(self.execution, self.metrics)["module3"]["notes"]
        self.assertTrue(any("successful_runs = 2" in n for n in notes), notes)


class TestProposedTimeoutContract(unittest.TestCase):
    """PROPOSAL / CONTRACT tests - NOT validation of actual Module 3 output.

    Module 3 has PROPOSED a timeout shape (status "timeout", stdout "",
    stderr "Execution timed out", exit_code null, duration_s, attempts), but
    no real timed-out or failed output has been received and the proposal
    has not been formally confirmed. These tests apply that proposal to
    in-memory copies of the real files and check that Module 4 handles it
    safely - AND that such input is reported as OUTSIDE the verified scope.
    """

    def setUp(self):
        self.execution, self.metrics = load_actual()

    def assertOutsideVerifiedScope(self, parsed):
        block = parsed["module3"]
        self.assertFalse(block["verified_against_real_files"])
        self.assertTrue(parsed["is_temporary_schema"])
        reason = block["verification_scope"]["outside_scope_reason"]
        self.assertIn("NOT been verified", reason)
        self.assertIn("proposed", reason)
        self.assertTrue(any(n.startswith("Outside the verified scope") for n in block["notes"]))

    def test_job_level_timeout(self):
        parsed = m3.parse_module3_result(proposed_timeout(self.execution), self.metrics)
        block = parsed["module3"]
        self.assertEqual((parsed["status"], parsed["error"]), ("failed", "Execution timed out"))
        self.assertEqual(block["status"], "timeout")
        execution = block["execution"]["execution_result"]
        self.assertIsNone(execution["exit_code"])
        self.assertEqual((execution["stdout"], execution["duration_s"], execution["attempts"]),
                         ("", 17.337, 3))
        self.assertOutsideVerifiedScope(parsed)

    def test_job_level_timeout_without_any_runs(self):
        bare = {k: v for k, v in proposed_timeout(self.execution).items()
                if k not in ("history", "metrics")}
        parsed = m3.parse_module3_result(bare)
        self.assertEqual((parsed["status"], parsed["module3"]["num_runs"]), ("failed", 0))
        self.assertOutsideVerifiedScope(parsed)

    def test_run_level_timeout_is_left_out_of_every_derived_value(self):
        execution, metrics = run_level_timeout(self.execution, self.metrics)
        parsed = m3.parse_module3_result(execution, metrics)
        self.assertOutsideVerifiedScope(parsed)
        block = parsed["module3"]
        self.assertEqual((block["num_completed_runs"], block["num_timeout_runs"]), (2, 1))
        self.assertEqual(block["runs"][2]["status_reported"], "timeout")
        for name in METRICS:
            summary = block["metric_summary"][name]
            self.assertEqual(summary["derived"]["n_runs"], 2)
            self.assertTrue(summary["unlinked_values_repeat_run_values"])
            self.assertEqual(summary["successful_runs_reported"], 2)
        self.assertTrue(any("'timeout'" in n for n in block["notes"]))
        self.assertFalse(any("does not match" in n for n in block["notes"]), block["notes"])

    def test_run_level_failure(self):
        execution, metrics = run_level_timeout(self.execution, self.metrics)
        for runs in (execution["history"], execution["metrics"]["runs"], metrics["runs"]):
            runs[2]["execution_status"] = "error"
            if "status" in runs[2]:
                runs[2]["status"] = "error"
        parsed = m3.parse_module3_result(execution, metrics)
        self.assertOutsideVerifiedScope(parsed)
        block = parsed["module3"]
        self.assertEqual((block["num_completed_runs"], block["num_failed_runs"],
                          block["num_timeout_runs"]), (2, 1, 0))

    def test_critic_agent_on_a_proposed_timed_out_job(self):
        result = CriticAgent().review(proposed_timeout(self.execution), metrics=self.metrics)
        self.assertEqual(result["outcome"], "experiment_failed")
        self.assertIsNone(result["verdict"])
        self.assertIsNone(result["critic_report"])
        self.assertIn("timed out", result["message"])
        self.assertEqual(result["errors"][0]["type"], "ExperimentTimedOut")
        self.assertEqual(result["module3"]["status"], "timeout")
        self.assertTrue(result["is_temporary_schema"])
        self.assertFalse(result["module3"]["verified_against_real_files"])

    def test_critic_report_with_a_proposed_run_level_timeout_is_not_called_verified(self):
        execution, metrics = run_level_timeout(self.execution, self.metrics)
        result = CriticAgent().review(execution, metrics=metrics)
        self.assertEqual(result["outcome"], "reviewed")
        self.assertTrue(result["is_temporary_schema"])
        notes = result["critic_report"]["notes"]
        self.assertTrue(any("for SUCCESSFUL output only" in n for n in notes), notes)

    def test_orchestrator_on_a_proposed_timed_out_job(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source = Path(tmp) / "execution_result.json"
            source.write_text(json.dumps(proposed_timeout(self.execution)), encoding="utf-8")
            output = orch.run_module4(output_dir=Path(tmp) / "out", generated_at=FIXED,
                                      execution_result=source)
        self.assertEqual(validate(json.loads(json.dumps(output)), OUTPUT_SCHEMA), [])
        self.assertEqual(output["critic"]["outcome"], "experiment_failed")
        self.assertIn("outside the verified scope", output["integration"]["module3_input"])
        self.assertEqual((output["job_id"], output["paper_id"]), ("j-005", "j-005"))


class TestActualIntegration(unittest.TestCase):
    """The real (successful) j-005 files through CriticAgent and the orchestrator."""

    def test_critic_agent_reviews_the_actual_files(self):
        result = CriticAgent().review(ACTUAL_EXEC, metrics=ACTUAL_METRICS, generated_at=FIXED)
        self.assertEqual(result["outcome"], "reviewed")
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual((result["job_id"], result["job_id_source"]), ("j-005", "provided"))
        self.assertEqual(result["module3"]["paper_id"], "j-005")
        self.assertEqual(result["module3"]["hypothesis_id"], "h-005")
        report = result["critic_report"]
        self.assertEqual(validate(json.loads(json.dumps(report)), CRITIC_SCHEMA), [])
        for entry in report["entries"]:
            self.assertEqual(entry["verdict"], "inconclusive")
            self.assertIsNone(entry["p_value"])
            self.assertIsNone(entry["effect_size"])
        self.assertTrue(any("present but EMPTY" in n for n in report["notes"]))
        self.assertFalse(result["is_temporary_schema"])
        self.assertFalse(any("PROVISIONAL format" in n for n in report["notes"]))

    def test_metrics_file_is_refused_with_temporary_schema_input(self):
        result = CriticAgent().review(sc.EXAMPLE_EXECUTION_RESULT, metrics=ACTUAL_METRICS)
        self.assertEqual(result["outcome"], "invalid_input")

    def _run(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = orch.run_module4(output_dir=Path(tmp) / "out", generated_at=FIXED,
                                      execution_result=ACTUAL_EXEC,
                                      module3_metrics=ACTUAL_METRICS, **kwargs)
            handoff = json.loads((Path(tmp) / "out" / orch.HANDOFF_FILE_NAME)
                                 .read_text(encoding="utf-8"))
        self.assertEqual(validate(json.loads(json.dumps(output)), OUTPUT_SCHEMA), [])
        self.assertEqual(validate(handoff, HANDOFF_SCHEMA), [])
        return output, handoff

    def test_orchestrator_passes_ids_separately(self):
        output, handoff = self._run()
        self.assertEqual(output["overall_status"], "completed")
        self.assertEqual((output["job_id"], output["job_id_source"]), ("j-005", "provided"))
        self.assertEqual((output["paper_id"], output["paper_id_source"]), ("j-005", "provided"))
        self.assertEqual((handoff["job_id"], handoff["paper_id"], handoff["paper_id_source"]),
                         ("j-005", "j-005", "provided"))
        evaluation = handoff["statistical_evaluation"]
        self.assertEqual((evaluation["verdict"], evaluation["p_value"], evaluation["test_name"]),
                         ("inconclusive", None, None))
        self.assertIn("module3-ml-metrics-v2", output["integration"]["module3_input"])
        self.assertIn("scope: successful output only", output["integration"]["module3_input"])
        self.assertTrue(output["critic"]["module3"]["verified_against_real_files"])

    def test_orchestrator_paper_id_from_module3_beats_the_pdf_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = fx.make_text_pdf(Path(tmp) / "some_file.pdf", ["Text."])
            output, handoff = self._run(pdf_path=pdf)
        self.assertEqual((handoff["paper_id"], handoff["paper_id_source"]), ("j-005", "provided"))

    def test_orchestrator_caller_ids_win_and_differences_are_noted(self):
        output, handoff = self._run(paper_id="paper-17", job_id="job-x")
        self.assertEqual((handoff["paper_id"], handoff["job_id"]), ("paper-17", "job-x"))
        self.assertTrue(any("paper_id given ('paper-17') differs" in n for n in output["notes"]))
        self.assertTrue(any("job_id given ('job-x') differs" in n for n in output["notes"]))

    def test_orchestrator_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = orch.main(["--execution-result", str(ACTUAL_EXEC), "--metrics",
                                  str(ACTUAL_METRICS), "--out-dir", str(Path(tmp) / "o")])
            self.assertEqual(code, 0, buffer.getvalue())
            handoff = json.loads((Path(tmp) / "o" / orch.HANDOFF_FILE_NAME).read_text(encoding="utf-8"))
        self.assertEqual((handoff["paper_id"], handoff["paper_id_source"]), ("j-005", "provided"))


# ===========================================================================
# ACTUAL Module 3 output, REVISED 2026-12-15 (tests/fixtures/module3_actual_rev2/)
# ===========================================================================

REV2 = Path(__file__).resolve().parent / "fixtures" / "module3_actual_rev2" / "outputs"
REV2_EXEC = REV2 / "execution_result.json"
REV2_METRICS = REV2 / "j-005" / "metrics.json"
# LF-normalised SHA-256, see the fixture README. execution_result.json is
# byte-identical to Module 3's file; metrics.json has only its five absolute
# artifact paths made relative. As received: 15b2bf41e895dc80bd723cc86fbfca8a
# 558a7e9c06ef7dea422f2563636cb43c.
REV2_HASHES = {
    REV2_EXEC: "611d1aabba8775a4cbb9fd7671e56aa402682d6dc231814f4d02483eee7d2a24",
    REV2_METRICS: "b3e6f9a74aeb3b1e3422ca834e98ade1e2811169024bc7550af4cad8fd4e8ec3",
}
REV2_RESOURCES = {"peak_memory_bytes": 123312537, "peak_cpu_percent": 68.97,
                  "resource_monitoring_available": True}
REV2_EXECUTION_TIMES = [0.1555, 0.0931, 0.131]
# A made-up user name: no real one is ever written into a test.
FAKE_HOME = "C:\\Users\\example-user\\project\\outputs\\j-005\\"


def load_rev2():
    return (json.loads(REV2_EXEC.read_text(encoding="utf-8")),
            json.loads(REV2_METRICS.read_text(encoding="utf-8")))


def resource_copies(execution, metrics):
    """The three resource_usage records of one (execution, metrics) pair."""
    return (execution["resource_usage"], execution["metrics"]["resource_usage"],
            metrics["resource_usage"])


class TestActualRev2Files(unittest.TestCase):
    """Module 3's revised real j-005 files (resource_usage, execution_time)."""

    @classmethod
    def setUpClass(cls):
        cls.parsed = m3.load_module3_result(REV2_EXEC, REV2_METRICS)
        cls.block = cls.parsed["module3"]
        cls.execution, cls.metrics = load_rev2()

    def test_fixtures_are_the_files_as_received(self):
        for path, digest in REV2_HASHES.items():
            with self.subTest(file=path.name):
                data = path.read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_only_the_artifact_paths_were_normalised(self):
        self.assertEqual(self.metrics["artifacts"], self.execution["artifacts"])
        for path in (REV2_EXEC, REV2_METRICS):
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=path.name):
                self.assertNotIn(":\\\\", text)
                self.assertNotIn("Users", text)

    def test_parses_in_the_verified_format(self):
        self.assertEqual(self.parsed["schema_version"], "module3-ml-metrics-v2")
        self.assertFalse(self.parsed["is_temporary_schema"])
        self.assertTrue(self.block["verified_against_real_files"])
        self.assertIn("2026-12-15", self.block["verification_scope"]["scope"])

    def test_resource_usage_is_typed_cross_checked_and_not_unmapped(self):
        self.assertEqual(self.block["resource_usage"], {**REV2_RESOURCES, "extra": {}})
        self.assertEqual(self.block["resource_usage_copies_checked"],
                         ["execution_result.resource_usage",
                          "execution_result.metrics.resource_usage",
                          "metrics.resource_usage"])
        self.assertEqual(self.block["unmapped_fields"], {})
        self.assertTrue(any("resource_usage was reported in 3 place(s) (all copies agree)"
                            in n for n in self.block["notes"]), self.block["notes"])

    def test_resource_usage_is_not_treated_as_a_metric(self):
        self.assertEqual(sorted(self.block["metric_summary"]), sorted(METRICS))
        self.assertEqual(sorted(m["name"] for m in self.parsed["metrics"]), sorted(METRICS))

    def test_execution_time_is_kept_verbatim_in_run_extra(self):
        self.assertEqual([r["extra"] for r in self.block["runs"]],
                         [{"execution_time": t} for t in REV2_EXECUTION_TIMES])
        self.assertEqual(self.block["run_copies_checked"],
                         ["execution_result.history", "execution_result.metrics.runs",
                          "metrics.runs"])

    def test_duration_s_is_the_revised_value(self):
        self.assertEqual(self.block["execution"]["execution_result"]["duration_s"], 22.033)

    def test_runs_seeds_statuses_and_summary_equal_the_first_files(self):
        old = m3.load_module3_result(ACTUAL_EXEC, ACTUAL_METRICS)["module3"]
        strip = [{k: v for k, v in r.items() if k != "extra"} for r in self.block["runs"]]
        self.assertEqual(strip, [{k: v for k, v in r.items() if k != "extra"}
                                 for r in old["runs"]])
        self.assertEqual(self.block["seeds"], [42, 43, 44])
        self.assertEqual(self.block["metric_summary"], old["metric_summary"])
        self.assertEqual(self.block["reported_counts"], old["reported_counts"])

    def test_input_files_are_not_modified(self):
        before = load_rev2()
        m3.load_module3_result(REV2_EXEC, REV2_METRICS)
        self.assertEqual(load_rev2(), before)


class TestResourceUsageValidation(unittest.TestCase):
    """In-memory variants of the revised real files."""

    def parse(self, execution, metrics):
        return m3.parse_module3_result(execution, metrics)["module3"]

    def test_mismatched_copies_are_refused(self):
        for index, where in enumerate(("execution_result.resource_usage",
                                       "execution_result.metrics.resource_usage",
                                       "metrics.resource_usage")):
            execution, metrics = load_rev2()
            resource_copies(execution, metrics)[index]["peak_cpu_percent"] = 70.0
            with self.subTest(changed=where):
                with self.assertRaisesRegex(m3.SchemaError, "differ"):
                    self.parse(execution, metrics)

    def test_mismatch_gives_invalid_input_and_no_verdict(self):
        execution, metrics = load_rev2()
        metrics["resource_usage"]["peak_memory_bytes"] = 1
        result = CriticAgent().review(execution, metrics=metrics, generated_at=FIXED)
        self.assertEqual(result["outcome"], "invalid_input")
        self.assertIsNone(result["verdict"])

    def test_invalid_types_are_refused(self):
        # The SAME bad value in all three copies, so the copies agree and the
        # error comes from the type check itself (not from the mismatch check).
        bad = {
            "not an object (list)": ([], "must be an object"),
            "not an object (string)": ("123312537", "must be an object"),
            "memory as string": ({**REV2_RESOURCES, "peak_memory_bytes": "123312537"},
                                 "peak_memory_bytes"),
            "memory negative": ({**REV2_RESOURCES, "peak_memory_bytes": -1},
                                "peak_memory_bytes"),
            "memory not whole": ({**REV2_RESOURCES, "peak_memory_bytes": 1.5},
                                 "peak_memory_bytes"),
            "memory as bool": ({**REV2_RESOURCES, "peak_memory_bytes": True},
                               "peak_memory_bytes"),
            "cpu as string": ({**REV2_RESOURCES, "peak_cpu_percent": "68.97"},
                              "peak_cpu_percent"),
            "cpu negative": ({**REV2_RESOURCES, "peak_cpu_percent": -0.1},
                             "peak_cpu_percent cannot be negative"),
            "cpu not finite": ({**REV2_RESOURCES, "peak_cpu_percent": math.inf},
                               "peak_cpu_percent"),
            "monitoring as string": ({**REV2_RESOURCES, "resource_monitoring_available": "yes"},
                                     "resource_monitoring_available"),
            "monitoring as int": ({**REV2_RESOURCES, "resource_monitoring_available": 1},
                                  "resource_monitoring_available"),
        }
        for name, (value, message) in bad.items():
            execution, metrics = load_rev2()
            for container in (execution, execution["metrics"], metrics):
                container["resource_usage"] = copy.deepcopy(value)
            with self.subTest(case=name):
                with self.assertRaisesRegex(m3.SchemaError, message) as ctx:
                    self.parse(execution, metrics)
                self.assertNotIn("differ", str(ctx.exception))

    def test_nulls_cpu_above_100_and_unknown_fields_are_accepted(self):
        value = {"peak_memory_bytes": None, "peak_cpu_percent": 250.0,
                 "resource_monitoring_available": None, "gpu_memory_bytes": 7}
        execution, metrics = load_rev2()
        for container in (execution, execution["metrics"], metrics):
            container["resource_usage"] = copy.deepcopy(value)
        block = self.parse(execution, metrics)
        self.assertEqual(block["resource_usage"],
                         {"peak_memory_bytes": None, "peak_cpu_percent": 250.0,
                          "resource_monitoring_available": None,
                          "extra": {"gpu_memory_bytes": 7}})
        self.assertTrue(any("['gpu_memory_bytes']" in n for n in block["notes"]))

    def test_monitoring_unavailable_is_noted(self):
        execution, metrics = load_rev2()
        for record in resource_copies(execution, metrics):
            record["resource_monitoring_available"] = False
        block = self.parse(execution, metrics)
        self.assertTrue(any("resource monitoring as unavailable" in n for n in block["notes"]))

    def test_a_copy_may_be_absent(self):
        execution, metrics = load_rev2()
        del metrics["resource_usage"]
        block = self.parse(execution, metrics)
        self.assertEqual(block["resource_usage_copies_checked"],
                         ["execution_result.resource_usage",
                          "execution_result.metrics.resource_usage"])
        self.assertEqual(block["resource_usage"], {**REV2_RESOURCES, "extra": {}})

    def test_mismatched_execution_time_is_refused(self):
        execution, metrics = load_rev2()
        metrics["runs"][1]["execution_time"] = 9.9
        with self.assertRaisesRegex(m3.SchemaError, "runs differ"):
            self.parse(execution, metrics)


class TestOlderFilesUnchanged(unittest.TestCase):
    """Backward compatibility: the first j-005 files (no resource_usage)."""

    def test_older_files_have_no_resource_usage_and_no_new_note(self):
        block = m3.load_module3_result(ACTUAL_EXEC, ACTUAL_METRICS)["module3"]
        self.assertIsNone(block["resource_usage"])
        self.assertEqual(block["resource_usage_copies_checked"], [])
        self.assertEqual(block["unmapped_fields"], {})
        self.assertEqual([r["extra"] for r in block["runs"]], [{}, {}, {}])
        self.assertFalse(any("resource_usage" in n for n in block["notes"]))

    def test_revised_files_give_the_same_report_substance(self):
        old = CriticAgent().review(ACTUAL_EXEC, metrics=ACTUAL_METRICS, generated_at=FIXED)
        new = CriticAgent().review(REV2_EXEC, metrics=REV2_METRICS, generated_at=FIXED)
        for key in ("verdict", "summary", "entries", "explanation", "settings",
                    "schema_version", "is_temporary_schema", "job_id"):
            with self.subTest(field=key):
                self.assertEqual(new["critic_report"][key], old["critic_report"][key])
        self.assertEqual(old["critic_report"]["verdict"], "inconclusive")


class TestActualRev2Integration(unittest.TestCase):
    """The revised files through CriticAgent and the orchestrator."""

    def test_critic_agent_reviews_the_revised_files(self):
        result = CriticAgent().review(REV2_EXEC, metrics=REV2_METRICS, generated_at=FIXED)
        self.assertEqual(result["outcome"], "reviewed")
        self.assertEqual(result["verdict"], "inconclusive")
        report = result["critic_report"]
        self.assertEqual(report["job_id"], "j-005")
        self.assertEqual(report["verdict"], "inconclusive")
        self.assertEqual({e["verdict"] for e in report["entries"]}, {"inconclusive"})
        self.assertEqual(validate(json.loads(json.dumps(report)), CRITIC_SCHEMA), [])

    def test_home_folder_paths_never_reach_the_shareable_output(self):
        execution, metrics = load_rev2()
        name = "example-user"
        metrics["artifacts"] = [FAKE_HOME + Path(a).name for a in metrics["artifacts"]]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            tmp = Path(tmp)
            (tmp / "in" / "j-005").mkdir(parents=True)
            (tmp / "in" / "execution_result.json").write_text(json.dumps(execution),
                                                               encoding="utf-8")
            (tmp / "in" / "j-005" / "metrics.json").write_text(json.dumps(metrics),
                                                                encoding="utf-8")
            # The raw review still holds the path (it is input metadata) ...
            raw = CriticAgent().review(tmp / "in" / "execution_result.json",
                                       metrics=tmp / "in" / "j-005" / "metrics.json",
                                       generated_at=FIXED)
            self.assertIn(name, json.dumps(raw["module3"]))
            self.assertNotIn(name, json.dumps(raw["critic_report"]))
            # ... but nothing the orchestrator writes contains the user name.
            output = orch.run_module4(output_dir=tmp / "out", generated_at=FIXED,
                                      execution_result=tmp / "in" / "execution_result.json",
                                      module3_metrics=tmp / "in" / "j-005" / "metrics.json")
            written = [p.read_text(encoding="utf-8") for p in (tmp / "out").glob("*.json")]
        self.assertEqual(validate(json.loads(json.dumps(output)), OUTPUT_SCHEMA), [])
        self.assertEqual(output["critic"]["verdict"], "inconclusive")
        self.assertTrue(written)
        for text in [json.dumps(output)] + written:
            self.assertNotIn(name, text)
            self.assertNotIn("C:\\\\Users\\\\example", text)


if __name__ == "__main__":
    unittest.main()
