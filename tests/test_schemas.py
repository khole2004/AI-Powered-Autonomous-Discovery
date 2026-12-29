"""
Tests for Module 4's provisional JSON schemas and the minimal validator.

  * src/schema_validator.py               - the validator itself
  * src/critic/schemas/                   - Critic Report schema + sample
  * src/schemas/                          - combined output and Module 5
                                            hand-off schemas + samples

Every schema is PROVISIONAL: Module 3's ExecutionResult has not been
confirmed, so the tests also check that this is stated, and that nothing
claims compatibility with Module 3.

Run from the project root:

    python -m unittest discover -s tests -v
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import pdf_fixtures as fx  # also puts src/ on sys.path

from critic import report as rp
from critic import stats_checks as sc
from critic.critic_agent import CriticAgent
from schema_validator import UnsupportedSchemaError, is_valid, load_schema, validate

CRITIC_DIR = fx.PROJECT_ROOT / "src" / "critic" / "schemas"
OUTPUT_DIR = fx.PROJECT_ROOT / "src" / "schemas"
MOCKS = fx.PROJECT_ROOT / "tests" / "fixtures" / "mock_execution_results"

CRITIC_SCHEMA = load_schema(CRITIC_DIR / "module4_critic_report_schema.json")
CRITIC_SAMPLE = json.loads((CRITIC_DIR / "module4_sample_critic_report.json")
                           .read_text(encoding="utf-8"))
OUTPUT_SCHEMA = load_schema(OUTPUT_DIR / "module4_output_schema.json")
HANDOFF_SCHEMA = load_schema(OUTPUT_DIR / "module5_handoff_schema.json")
OUTPUT_SAMPLE = json.loads((OUTPUT_DIR / "module4_sample_output.json")
                           .read_text(encoding="utf-8"))
HANDOFF_SAMPLE = json.loads((OUTPUT_DIR / "module5_sample_handoff.json")
                            .read_text(encoding="utf-8"))


class TestValidator(unittest.TestCase):
    """The validator must catch real violations, not just say 'valid'."""

    SCHEMA = {
        "type": "object", "additionalProperties": False,
        "required": ["name", "flag", "kind"],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "flag": {"const": True},
            "kind": {"enum": ["a", "b", None]},
            "count": {"type": "integer", "minimum": 0, "maximum": 10},
            "pair": {"type": "array", "items": {"type": "number"},
                     "minItems": 2, "maxItems": 2},
            "when": {"type": "string", "format": "date-time"},
            "either": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/n"}]},
        },
        "$defs": {"n": {"type": "null"}},
    }
    GOOD = {"name": "x", "flag": True, "kind": None, "count": 3,
            "pair": [1, 2.5], "when": "2026-01-01T00:00:00+00:00", "either": None}

    def test_valid_instance(self):
        self.assertEqual(validate(self.GOOD, self.SCHEMA), [])

    def test_each_violation_is_reported(self):
        cases = {
            "missing required": ({k: v for k, v in self.GOOD.items() if k != "name"}, "missing"),
            "extra field": (dict(self.GOOD, extra=1), "unexpected"),
            "wrong type": (dict(self.GOOD, name=5), "expected type"),
            "empty string": (dict(self.GOOD, name=""), "shorter"),
            "const": (dict(self.GOOD, flag=False), "must equal"),
            "bool is not 1": (dict(self.GOOD, flag=1), "must equal"),
            "enum": (dict(self.GOOD, kind="c"), "not one of"),
            "bool is not integer": (dict(self.GOOD, count=True), "expected type"),
            "minimum": (dict(self.GOOD, count=-1), "below"),
            "maximum": (dict(self.GOOD, count=11), "above"),
            "too few items": (dict(self.GOOD, pair=[1]), "fewer"),
            "too many items": (dict(self.GOOD, pair=[1, 2, 3]), "more"),
            "item type": (dict(self.GOOD, pair=[1, "2"]), "expected type"),
            "date-time": (dict(self.GOOD, when="yesterday"), "date-time"),
            "anyOf/$ref": (dict(self.GOOD, either=3), "alternative"),
        }
        for name, (instance, fragment) in cases.items():
            with self.subTest(case=name):
                errors = validate(instance, self.SCHEMA)
                self.assertTrue(errors, f"{name} was not detected")
                self.assertTrue(any(fragment in e for e in errors), errors)

    def test_unsupported_keywords_are_refused_not_ignored(self):
        for keyword in ("pattern", "oneOf", "allOf", "uniqueItems", "patternProperties"):
            with self.subTest(keyword=keyword):
                with self.assertRaises(UnsupportedSchemaError):
                    validate("x", {keyword: "anything"})

    def test_remote_refs_are_refused(self):
        with self.assertRaises(UnsupportedSchemaError):
            validate(1, {"$ref": "https://example.com/schema.json"})

    def test_command_line(self):
        import schema_validator
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"report_version": "nope"}), encoding="utf-8")
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                ok = schema_validator.main([str(CRITIC_DIR / "module4_critic_report_schema.json"),
                                            str(CRITIC_DIR / "module4_sample_critic_report.json")])
                fail = schema_validator.main([str(CRITIC_DIR / "module4_critic_report_schema.json"),
                                              str(bad)])
        self.assertEqual((ok, fail), (0, 1))


class TestCriticReportSchema(unittest.TestCase):

    def test_sample_conforms(self):
        self.assertEqual(validate(CRITIC_SAMPLE, CRITIC_SCHEMA), [])

    def test_sample_is_what_the_code_produces(self):
        """The committed sample must not drift away from report.py."""
        regenerated = rp.generate_critic_report(
            sc.EXAMPLE_EXECUTION_RESULT, job_id="job-42",
            generated_at=CRITIC_SAMPLE["generated_at"])
        self.assertEqual(json.loads(json.dumps(regenerated)), CRITIC_SAMPLE)

    def test_every_reviewed_mock_produces_a_conforming_report(self):
        agent = CriticAgent()
        reviewed = 0
        for path in sorted(MOCKS.glob("*.json")):
            result = agent.review(path)
            if result["critic_report"] is None:
                continue
            reviewed += 1
            with self.subTest(mock=path.name):
                self.assertEqual(validate(json.loads(json.dumps(result["critic_report"])),
                                          CRITIC_SCHEMA), [])
        self.assertGreaterEqual(reviewed, 4)

    def test_broken_reports_are_rejected(self):
        mutations = {
            "missing verdict": lambda r: r.pop("verdict"),
            "invented verdict 'valid'": lambda r: r.update(verdict="valid"),
            "extra field": lambda r: r.update(confidence="high"),
            "p-value as text": lambda r: r["entries"][3]["p_value"].update(reported="0.03"),
            "bad check status": lambda r: r["entries"][0]["checks"][0].update(status="ok"),
            "wrong report version": lambda r: r.update(report_version="v1"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                broken = copy.deepcopy(CRITIC_SAMPLE)
                mutate(broken)
                self.assertFalse(is_valid(broken, CRITIC_SCHEMA))

    def test_schema_is_marked_provisional_without_claiming_module3(self):
        text = (CRITIC_SCHEMA["title"] + " " + CRITIC_SCHEMA["description"]).lower()
        self.assertIn("provisional", text)
        self.assertIn("temporary", text)
        # It names the one verified Module 3 format and its limits; it does
        # not claim general Module 3 compatibility or a formal contract.
        self.assertIn("module3-ml-metrics-v2", text)
        self.assertIn("j-005", text)
        self.assertIn("not verified", text)
        self.assertIn("has not published a formal executionresult contract", text)
        self.assertNotIn("schema has not been received", text)


class TestModule4OutputSchemas(unittest.TestCase):

    def test_output_sample_conforms(self):
        self.assertEqual(validate(OUTPUT_SAMPLE, OUTPUT_SCHEMA), [])

    def test_output_sample_critic_report_conforms_to_critic_schema(self):
        report = OUTPUT_SAMPLE["critic"]["critic_report"]
        self.assertIsNotNone(report)
        self.assertEqual(validate(report, CRITIC_SCHEMA), [])

    def test_handoff_sample_conforms(self):
        self.assertEqual(validate(HANDOFF_SAMPLE, HANDOFF_SCHEMA), [])

    def test_samples_are_labelled_provisional_and_mock(self):
        self.assertTrue(OUTPUT_SAMPLE["is_provisional"])
        self.assertTrue(HANDOFF_SAMPLE["is_provisional"])
        self.assertEqual(OUTPUT_SAMPLE["figure_analysis"]["mode"], "mock")
        self.assertTrue(all(r["is_mock"] for r in OUTPUT_SAMPLE["figure_analysis"]["results"]))
        self.assertTrue(HANDOFF_SAMPLE["figure_analysis"]["is_mock"])
        # Mock output never becomes a figure description.
        self.assertTrue(all(i["description"] is None
                            for i in HANDOFF_SAMPLE["extracted_content"]["images"]))

    def test_schemas_are_marked_provisional(self):
        for schema in (OUTPUT_SCHEMA, HANDOFF_SCHEMA):
            with self.subTest(schema=schema["$id"]):
                text = (schema["title"] + " " + schema["description"]).lower()
                self.assertIn("provisional", text)
                self.assertIn("temporary", text)

    def test_broken_handoff_is_rejected(self):
        mutations = {
            "verdict outside vocabulary": lambda h: h["statistical_evaluation"].update(verdict="accept"),
            "placeholder p-value": lambda h: h["statistical_evaluation"].update(p_value="N/A"),
            "missing paper_id": lambda h: h.pop("paper_id"),
            "unknown stage status": lambda h: h["processing_status"].update(pdf_parsing="done"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                broken = copy.deepcopy(HANDOFF_SAMPLE)
                mutate(broken)
                self.assertFalse(is_valid(broken, HANDOFF_SCHEMA))

    def test_samples_match_what_the_orchestrator_produces(self):
        """Regenerate both samples and compare: the committed files must not drift."""
        import generate_module4_samples as gen
        with tempfile.TemporaryDirectory() as tmp:
            output_path, handoff_path = gen.generate(tmp)
            output = json.loads(output_path.read_text(encoding="utf-8"))
            handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
        self.assertEqual(output, OUTPUT_SAMPLE)
        self.assertEqual(handoff, HANDOFF_SAMPLE)


@unittest.skipUnless(__import__("importlib").util.find_spec("jsonschema"),
                     "optional cross-check: the 'jsonschema' package is not installed")
class TestCrossCheckWithJsonschema(unittest.TestCase):
    """Runs only where the third-party `jsonschema` package is installed."""

    def test_samples_with_reference_implementation(self):
        for schema, sample in ((CRITIC_SCHEMA, CRITIC_SAMPLE),
                               (OUTPUT_SCHEMA, OUTPUT_SAMPLE),
                               (HANDOFF_SCHEMA, HANDOFF_SAMPLE)):
            with self.subTest(schema=schema["$id"]):
                self.assertEqual(validate(sample, schema, use_jsonschema=True), [])


if __name__ == "__main__":
    unittest.main()
