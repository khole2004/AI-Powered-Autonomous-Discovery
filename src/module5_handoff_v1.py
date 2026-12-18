"""
Module 4 -> Module 5 hand-off, version 1 ("module5-handoff-v1").

============================================================================
  STATUS: agreed with Module 5, pending integration testing
  (NOT yet validated end to end: no Module 5 v1 reader has been tested)
============================================================================
This file exists ALONGSIDE the v0 hand-off written by module4_orchestrator.py
("module4-to-module5-v0", src/schemas/module5_handoff_schema.json). v0 is
unchanged and its consumers keep working.

v1 carries Module 3's data, Module 4's statistical review and Module 4's PDF
content in exactly nine top-level fields
(src/schemas/module5_handoff_v1_schema.json):

    schema_version    "module5-handoff-v1"
    job_id            Module 3's job_id (required, non-empty)
    paper_id          Module 3's paper_id (never derived from job_id)
    paper_id_source   "provided" when paper_id is present, else null
    hypothesis_id     Module 3's hypothesis_id
    execution_result  Module 3's execution record, VERBATIM (status, stdout,
                      stderr, exit_code, duration_s, attempts, ...) - minus
                      the identifiers and the run data
    raw_metrics       every run record - EXACTLY six fields: run_id, seed,
                      status, status_reported, sample_size, metrics (see
                      "Run records" below) - the reported summary, counts,
                      and comparison_metadata VERBATIM
    critic_report     Module 4's Critic Report, VERBATIM: taken from the job's
                      module4_output.json when given (cross-checked against
                      a fresh review of the Module 3 files), else from
                      CriticAgent; null when no review ran (a failed or
                      timed-out job). A null critic_report is v1's "null
                      verdict". A report object always has one of Module
                      4's five verdicts, never null (CriticReport schema).
    extracted_content the PDF content in v0's exact structure (available,
                      text, page_count, pages, images, tables,
                      tables_requiring_review), taken from Module 4's
                      module4_output.json by v0's own code. The PDF is NOT
                      parsed again here.

PDF content (extracted_content)
-------------------------------
* Source: the module4_output.json of the SAME job (job_id must match),
  converted by module4_orchestrator.build_module5_handoff() - the function
  that writes v0 - so v1 and v0 describe the PDF identically.
* No Module 4 output given, or no PDF in it (or it could not be read):
  "available": false, text and page_count null, every list empty - exactly
  what v0 writes without a PDF. Nothing is filled in.
* Image and table file paths are relative to the folder of that
  module4_output.json (outputs/<job_id>/ in the standard layout).
* Figure descriptions come only from a REAL vision model (v0's rule); mock
  output never becomes a description.

Run records (raw_metrics.runs) - a handoff contract decision
-------------------------------------------------------------
* Each run keeps ONLY six fields: run_id, seed, status (completed / failed /
  timeout), status_reported (Module 3's own word), sample_size, metrics
  (empty for a run without values). The schema forbids any other field.
* The Module 3 adapter's run-level "error", "artifacts" and "extra" (every
  other key of the run) are NOT included in v1, for successful, failed and
  timed-out runs alike. This is intentional, agreed for v1, not data lost
  by accident: they stay in module4_output.json (critic.module3.runs).
  Artifact paths are also left out for privacy.
* A failed or timed-out run is still listed and counted (raw_metrics.counts);
  why it failed is not carried in v1. A failed or timed-out JOB keeps its
  own error, stderr and exit_code in execution_result, verbatim.

Rules
-----
* Nothing is invented: no comparisons, p-values or effect sizes beyond what
  the existing deterministic checks derive from REPORTED statistics. With an
  empty comparison_metadata the verdict stays what the critic says
  (inconclusive) and is never converted into success/failure.
* A missing job_id is refused (HandoffError): it is what marks the input as
  Module 3 output and names the output folder.
* Identifiers stay separate. A caller may supply job_id / paper_id only
  where Module 3 supplied none; a value that DISAGREES with Module 3's is
  refused (HandoffError), because v1 has no notes field to record a choice.
* Consistency with module4_output.json: its CriticReport is used only if it
  reviews the same data as the given Module 3 files (same outcome, runs,
  verdict, summary and entries); otherwise the input is refused, never
  mixed. Only its notes may differ from a fresh review (artifact-path notes
  depend on which copy of metrics.json was read).
* raw_metrics comes from the given Module 3 files - use the redacted,
  shareable metrics.json; v1 never copies its artifact paths.
* Privacy: validation rejects any user's home-folder path (C:\\Users\\<name>,
  /home/<name>, /Users/<name>) outside the paper's own text.
* Verdicts are copied exactly as Module 4 gives them:
  issues_found, concerns, no_issues_detected, inconclusive, incomplete, or
  a null critic_report. Nothing is converted; nothing becomes "pending".
* Run data comes from the Module 3 adapter (history authoritative, every
  copy cross-checked), so runs are never counted twice.
* Artifact paths are not copied into raw_metrics. execution_result keeps its
  own "artifacts" verbatim (relative in Module 3's real output); the
  absolute paths in metrics.json stay out of the hand-off.

Command line (writes <out-root>/<job_id>/module5_handoff_v1.json):

    python src/module5_handoff_v1.py outputs/execution_result.json \\
        [--metrics outputs/j-005/metrics.json] \\
        [--module4-output outputs/j-005/module4_output.json] \\
        [--paper-id ID] [--out-root outputs] [--overwrite]

metrics.json and module4_output.json are found automatically in
<folder of execution_result.json>/<job_id>/ when not given.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import module4_orchestrator as orch
from critic import module3_adapter as m3
from critic.critic_agent import (CriticAgent, EXPERIMENT_FAILED, INTERNAL_ERROR,
                                 INVALID_INPUT, REVIEWED)
from schema_validator import load_schema, validate

SCHEMA_VERSION = "module5-handoff-v1"
STATUS = "agreed with Module 5, pending integration testing"
TOP_LEVEL_FIELDS = ("schema_version", "job_id", "paper_id", "paper_id_source",
                    "hypothesis_id", "execution_result", "raw_metrics",
                    "critic_report", "extracted_content")
MODULE4_OUTPUT_FILE_NAME = orch.OUTPUT_FILE_NAME
# Its own file name, so it never replaces the v0 hand-off
# (module5_handoff.json), which Module 5's current reader expects.
HANDOFF_FILE_NAME = "module5_handoff_v1.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "module5_handoff_v1_schema.json"
CRITIC_SCHEMA_PATH = (Path(__file__).resolve().parent / "critic" / "schemas"
                      / "module4_critic_report_schema.json")
MODULE4_OUTPUT_SCHEMA_PATH = (Path(__file__).resolve().parent / "schemas"
                              / "module4_output_schema.json")

# Fields of execution_result.json that are NOT copied into the
# execution_result block: identifiers (top level of the hand-off) and run
# data (raw_metrics).
_NOT_EXECUTION_FIELDS = {"job_id", "paper_id", "hypothesis_id", "history", "metrics",
                         "runs", "schema_version"}


class HandoffError(ValueError):
    """The input cannot be turned into a v1 hand-off (nothing is guessed)."""


def _load(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text(encoding="utf-8"))
    return value


def _resolve_id(name, given, supplied):
    """Caller value only where Module 3 has none; a disagreement is refused."""
    if given is not None and supplied is not None and given != supplied:
        raise HandoffError(f"The {name} given ({given!r}) differs from Module 3's "
                           f"({supplied!r}). v1 keeps Module 3's identifiers and "
                           "has no field to record an override, so this is refused.")
    return supplied if supplied is not None else given


def _raw_metrics(module3: dict) -> dict:
    runs = [{"run_id": r["run_id"], "seed": r["seed"], "status": r["status"],
             "status_reported": r["status_reported"], "sample_size": r["sample_size"],
             "metrics": copy.deepcopy(r["metrics"])}
            for r in module3["runs"]]
    summary = {name: {"mean": s["mean"], "std": s["std"],
                      "successful_runs_reported": s.get("successful_runs_reported")}
               for name, s in module3["metric_summary"].items()}
    counts = module3["reported_counts"]
    return {
        "source": {"runs_source": module3["runs_source"],
                   "run_copies_checked": list(module3["run_copies_checked"]),
                   "metrics_schema_version":
                       module3["input_schema_versions"].get("metrics")},
        "runs": runs,
        "summary": summary,
        "std_convention": module3["std_convention"],
        "counts": {"total_runs_reported": counts.get("total_runs"),
                   "successful_runs_reported": counts.get("successful_runs"),
                   "completed": module3["num_completed_runs"],
                   "failed": module3["num_failed_runs"],
                   "timeout": module3["num_timeout_runs"]},
        "sample_size_per_run": module3["sample_size_per_run"],
        "comparison_metadata": copy.deepcopy(module3["comparison_metadata"]),
        "comparison_metadata_checked": bool(module3["comparisons_checked"]),
    }


def empty_extracted_content() -> dict:
    """v0's extracted_content when no PDF content is available (same keys and values)."""
    return {"available": False, "text": None, "page_count": None, "pages": [],
            "images": [], "tables": [], "tables_requiring_review": []}


def _load_module4_output(module4_output, job_id, paper_id) -> dict | None:
    """module4_output.json (dict or path) of the SAME job, schema-checked; None if not given."""
    if module4_output is None:
        return None
    output = _load(module4_output)
    if not isinstance(output, dict) or output.get("output_version") != orch.OUTPUT_VERSION:
        raise HandoffError(f"module4_output is not a Module 4 output "
                           f"(output_version {orch.OUTPUT_VERSION!r} expected).")
    errors = validate(json.loads(json.dumps(output)), load_schema(MODULE4_OUTPUT_SCHEMA_PATH))
    if errors:
        raise HandoffError("module4_output does not match module4_output_schema.json: "
                           + "; ".join(errors[:3]))
    if output.get("job_id") != job_id:
        raise HandoffError(f"module4_output belongs to job_id {output.get('job_id')!r}, "
                           f"not {job_id!r}; its PDF content is not used for another job.")
    if (paper_id is not None and output.get("paper_id") is not None
            and output["paper_id"] != paper_id):
        raise HandoffError(f"module4_output has paper_id {output['paper_id']!r}, "
                           f"Module 3 has {paper_id!r}; refused, nothing is guessed.")
    return output


def _extracted_content(output: dict | None) -> dict:
    """The PDF content in v0's structure, via v0's own builder. None -> nothing available."""
    if output is None:
        return empty_extracted_content()
    return copy.deepcopy(orch.build_module5_handoff(output)["extracted_content"])


def _normalised(value):
    return json.loads(json.dumps(value))


def _module4_critic_report(output: dict, result: dict):
    """
    Module 4's own CriticReport from module4_output.json, VERBATIM - after
    checking that it reviews the same Module 3 data as `result` (a fresh
    review of the given files): same outcome, same runs, same verdict,
    summary and entries. Only its notes may differ (e.g. artifact-path notes,
    which depend on where the files were read). A module4_output without a
    review (PDF only) is not applicable: the fresh review is used.
    """
    critic = output.get("critic")
    if critic is None:
        return _normalised(result["critic_report"])
    if critic.get("module3") is None:
        raise HandoffError("module4_output's review did not read Module 3 output "
                           "(temporary test schema); it cannot be used for v1.")
    problems = []
    if critic["outcome"] != result["outcome"]:
        problems.append(f"outcome {critic['outcome']!r} vs {result['outcome']!r}")
    if _normalised(critic["module3"]["runs"]) != _normalised(result["module3"]["runs"]):
        problems.append("the run records differ")
    report, fresh = critic["critic_report"], _normalised(result["critic_report"])
    if (report is None) != (fresh is None):
        problems.append("one review has a CriticReport and the other has none")
    elif report is not None:
        for key in ("verdict", "summary", "entries"):
            if _normalised(report.get(key)) != fresh.get(key):
                problems.append(f"critic_report.{key} differs")
    if problems:
        raise HandoffError("module4_output's review does not match the given Module 3 "
                           "files (" + "; ".join(problems) + "); refused, nothing is mixed.")
    return copy.deepcopy(report)


def build_module5_handoff_v1(execution_result, metrics=None, *, module4_output=None,
                             job_id=None, paper_id=None,
                             agent: CriticAgent | None = None,
                             generated_at: str | None = None) -> dict[str, Any]:
    """
    Build the v1 hand-off from Module 3's execution_result (dict or path),
    optional metrics.json (dict or path) and optional module4_output.json of
    the same job (dict or path). module4_output is the source of both
    extracted_content and critic_report (its CriticReport, after the
    consistency check). Runs the Critic Agent, whose review is the
    critic_report when no module4_output is given.

    Raises HandoffError when the input cannot be reviewed (invalid input or
    an internal error), when a given identifier contradicts Module 3's, or
    when module4_output is not a valid Module 4 output of the same job.
    """
    raw_execution = _load(execution_result)
    if not isinstance(raw_execution, dict):
        raise HandoffError("execution_result must be a JSON object.")
    if not raw_execution.get("job_id"):
        raise HandoffError("execution_result has no job_id. Without it the input is "
                           "not recognised as Module 3 output and cannot be filed "
                           "under outputs/<job_id>/; nothing is guessed.")
    agent = agent or CriticAgent()
    result = agent.review(execution_result, metrics=metrics, generated_at=generated_at)
    if result["outcome"] in (INVALID_INPUT, INTERNAL_ERROR):
        raise HandoffError(f"The Critic Agent could not review the input "
                           f"({result['outcome']}): {result['message']}")
    module3 = result["module3"]
    if module3 is None:
        raise HandoffError("The input is not Module 3 output (it was read with "
                           "Module 4's temporary test schema); v1 needs Module 3 data.")
    assert result["outcome"] in (REVIEWED, EXPERIMENT_FAILED)

    resolved_job = _resolve_id("job_id", job_id, module3["job_id"])
    resolved_paper = _resolve_id("paper_id", paper_id, module3["paper_id"])
    module4 = _load_module4_output(module4_output, resolved_job, resolved_paper)
    if module4 is None:
        critic_report = copy.deepcopy(result["critic_report"])   # None if not reviewed
    else:
        critic_report = _module4_critic_report(module4, result)

    handoff = {
        "schema_version": SCHEMA_VERSION,
        "job_id": resolved_job,
        "paper_id": resolved_paper,
        "paper_id_source": "provided" if resolved_paper is not None else None,
        "hypothesis_id": module3["hypothesis_id"],
        "execution_result": {k: copy.deepcopy(v) for k, v in raw_execution.items()
                             if k not in _NOT_EXECUTION_FIELDS},
        "raw_metrics": _raw_metrics(module3),
        "critic_report": critic_report,
        "extracted_content": _extracted_content(module4),
    }
    assert tuple(handoff) == TOP_LEVEL_FIELDS
    return handoff


def _home_paths(value, where="$") -> list[str]:
    """
    Locations of strings holding a user name in a home-folder path
    (C:\\Users\\<name>, /home/<name>, /Users/<name>), using the orchestrator's
    redaction patterns. The paper's own text (extracted_content.text and
    pages[].text) is content, not a path, and is not inspected.
    """
    if where in ("$.extracted_content.text",) or (
            where.startswith("$.extracted_content.pages[") and where.endswith(".text")):
        return []
    if isinstance(value, dict):
        return [hit for k, v in value.items() for hit in _home_paths(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [hit for i, v in enumerate(value) for hit in _home_paths(v, f"{where}[{i}]")]
    if isinstance(value, str):
        for pattern in (orch._WINDOWS_HOME, orch._POSIX_HOME):
            if any(m.group(2) != orch.REDACTED for m in pattern.finditer(value)):
                return [where]
    return []


def validate_handoff_v1(handoff: dict) -> list[str]:
    """
    Every problem found, or []: the v1 schema, the embedded Critic Report
    against its own schema, the no-invention rules (no comparison results
    without comparison data; no PDF text when content is unavailable), and
    the privacy rule (no user's home-folder path outside the paper text).
    """
    errors = validate(json.loads(json.dumps(handoff)), load_schema(SCHEMA_PATH))
    errors += [f"{where}: contains a user's home-folder path; v1 must be safe to share"
               for where in _home_paths(handoff)]
    content = handoff.get("extracted_content") if isinstance(handoff, dict) else None
    if isinstance(content, dict) and content.get("available") is False:
        filled = ([k for k in ("text", "page_count") if content.get(k) is not None]
                  + (["pages"] if content.get("pages") else []))
        if filled:
            errors.append(f"extracted_content.available is false but {filled} "
                          "are filled; unavailable content must be null or empty.")
    report = handoff.get("critic_report") if isinstance(handoff, dict) else None
    if isinstance(report, dict):
        errors += ["critic_report: " + e
                   for e in validate(json.loads(json.dumps(report)),
                                     load_schema(CRITIC_SCHEMA_PATH))]
        raw = handoff.get("raw_metrics") or {}
        if not raw.get("comparison_metadata"):
            invented = [e.get("name") for e in report.get("entries", [])
                        if e.get("kind") == "comparison" or e.get("effect_size") is not None]
            if invented:
                errors.append(f"critic_report has comparison results {invented} although "
                              "comparison_metadata is empty or missing.")
    return errors


def output_path(out_root, job_id) -> Path:
    if not job_id:
        raise HandoffError("job_id is missing, so outputs/<job_id>/ cannot be formed.")
    if any(part in ("", ".", "..") for part in Path(job_id).parts) or len(Path(job_id).parts) != 1:
        raise HandoffError(f"job_id {job_id!r} is not usable as a folder name.")
    return Path(out_root) / job_id / HANDOFF_FILE_NAME


def write_handoff_v1(handoff: dict, out_root="outputs", overwrite=False) -> Path:
    """Validate, then write <out_root>/<job_id>/module5_handoff_v1.json."""
    errors = validate_handoff_v1(handoff)
    if errors:
        raise HandoffError("The hand-off is not valid, nothing was written: "
                           + "; ".join(errors[:5]))
    path = output_path(out_root, handoff["job_id"])
    if path.exists() and not overwrite:
        raise HandoffError(f"{path} already exists; pass overwrite=True "
                           "(--overwrite) to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(handoff, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Build module5-handoff-v1 ({STATUS}) from Module 3 output "
                    "and Module 4's output of the same job.")
    parser.add_argument("execution_result", help="Module 3's execution_result.json")
    parser.add_argument("--metrics", default=None,
                        help="Module 3's <job_id>/metrics.json (default: found next "
                             "to execution_result.json when present)")
    parser.add_argument("--module4-output", default=None,
                        help="Module 4's <job_id>/module4_output.json, the source of "
                             "extracted_content and critic_report (default: found "
                             "next to execution_result.json when present; without "
                             "it extracted_content is 'available': false and "
                             "critic_report is a fresh Critic Agent review)")
    parser.add_argument("--paper-id", default=None,
                        help="only when Module 3 supplies none")
    parser.add_argument("--out-root", default="outputs",
                        help="writes <out-root>/<job_id>/module5_handoff_v1.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing hand-off file")
    args = parser.parse_args(argv)

    metrics, module4_output = args.metrics, args.module4_output
    if metrics is None or module4_output is None:
        execution = _load(args.execution_result)
        if isinstance(execution, dict) and execution.get("job_id"):
            job_dir = Path(args.execution_result).parent / str(execution["job_id"])
            if metrics is None and (job_dir / "metrics.json").is_file():
                metrics = job_dir / "metrics.json"
                print(f"metrics file: {metrics} (found automatically)")
            if module4_output is None and (job_dir / MODULE4_OUTPUT_FILE_NAME).is_file():
                module4_output = job_dir / MODULE4_OUTPUT_FILE_NAME
                print(f"module4 output: {module4_output} (found automatically)")
    try:
        handoff = build_module5_handoff_v1(args.execution_result, metrics,
                                           module4_output=module4_output,
                                           paper_id=args.paper_id)
        path = write_handoff_v1(handoff, args.out_root, overwrite=args.overwrite)
    except (HandoffError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1
    report = handoff["critic_report"]
    content = handoff["extracted_content"]
    print(f"{SCHEMA_VERSION} ({STATUS}) written: {path}")
    source = module4_output
    print(f"extracted_content: available={content['available']}  "
          f"pages={len(content['pages'])}  images={len(content['images'])}  "
          f"tables={len(content['tables'])}  (source: "
          f"{source or 'none - no Module 4 output given'})")
    print(f"critic_report: source="
          f"{source or 'CriticAgent review of the Module 3 files'}")
    print(f"job_id={handoff['job_id']}  paper_id={handoff['paper_id']} "
          f"({handoff['paper_id_source']})  hypothesis_id={handoff['hypothesis_id']}")
    print(f"runs={len(handoff['raw_metrics']['runs'])}  "
          f"execution status={handoff['execution_result'].get('status')!r}  "
          f"critic verdict={report['verdict'] if report else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
