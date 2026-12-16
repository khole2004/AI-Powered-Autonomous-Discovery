"""
Module 4 -> Module 5 hand-off, version 1 ("module5-handoff-v1").

============================================================================
  STATUS: PROPOSED CONTRACT - pending explicit approval by the Module 5 owner
============================================================================
This file exists ALONGSIDE the v0 hand-off written by module4_orchestrator.py
("module4-to-module5-v0", src/schemas/module5_handoff_schema.json). v0 is
unchanged and its consumers keep working.

v1 carries Module 3's data and Module 4's statistical review in exactly
eight top-level fields (src/schemas/module5_handoff_v1_schema.json):

    schema_version    "module5-handoff-v1"
    job_id            Module 3's job_id
    paper_id          Module 3's paper_id (never derived from job_id)
    paper_id_source   "provided" when paper_id is present, else null
    hypothesis_id     Module 3's hypothesis_id
    execution_result  Module 3's execution record, VERBATIM (status, stdout,
                      stderr, exit_code, duration_s, attempts, ...) - minus
                      the identifiers and the run data
    raw_metrics       every run record (run_id, seed, status, sample_size,
                      per-run metric values), the reported summary, counts,
                      and comparison_metadata VERBATIM
    critic_report     the Critic Report from CriticAgent, VERBATIM; null when
                      no review ran (a failed or timed-out job)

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
  refused (ValueError), because v1 has no notes field to record a choice.
* Run data comes from the Module 3 adapter (history authoritative, every
  copy cross-checked), so runs are never counted twice.
* Artifact paths are not copied into raw_metrics. execution_result keeps its
  own "artifacts" verbatim (relative in Module 3's real output); the
  absolute paths in metrics.json stay out of the hand-off.

Command line (writes <out-root>/<job_id>/module5_handoff_v1.json):

    python src/module5_handoff_v1.py outputs/execution_result.json \\
        [--metrics outputs/j-005/metrics.json] [--paper-id ID] \\
        [--out-root outputs] [--overwrite]
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from critic import module3_adapter as m3
from critic.critic_agent import (CriticAgent, EXPERIMENT_FAILED, INTERNAL_ERROR,
                                 INVALID_INPUT, REVIEWED)
from schema_validator import load_schema, validate

SCHEMA_VERSION = "module5-handoff-v1"
TOP_LEVEL_FIELDS = ("schema_version", "job_id", "paper_id", "paper_id_source",
                    "hypothesis_id", "execution_result", "raw_metrics",
                    "critic_report")
# Its own file name, so it never replaces the v0 hand-off
# (module5_handoff.json), which Module 5's current reader expects.
HANDOFF_FILE_NAME = "module5_handoff_v1.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "module5_handoff_v1_schema.json"
CRITIC_SCHEMA_PATH = (Path(__file__).resolve().parent / "critic" / "schemas"
                      / "module4_critic_report_schema.json")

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


def build_module5_handoff_v1(execution_result, metrics=None, *, job_id=None,
                             paper_id=None, agent: CriticAgent | None = None,
                             generated_at: str | None = None) -> dict[str, Any]:
    """
    Build the v1 hand-off from Module 3's execution_result (dict or path) and
    optional metrics.json (dict or path). Runs the Critic Agent.

    Raises HandoffError when the input cannot be reviewed (invalid input or
    an internal error) or when a given identifier contradicts Module 3's.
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
    critic_report = copy.deepcopy(result["critic_report"])   # None if not reviewed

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
    }
    assert tuple(handoff) == TOP_LEVEL_FIELDS
    return handoff


def validate_handoff_v1(handoff: dict) -> list[str]:
    """
    Every problem found, or []: the v1 schema, the embedded Critic Report
    against its own schema, and the no-invention rule.
    """
    errors = validate(json.loads(json.dumps(handoff)), load_schema(SCHEMA_PATH))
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
        description="Build the PROPOSED module5-handoff-v1 from Module 3 output.")
    parser.add_argument("execution_result", help="Module 3's execution_result.json")
    parser.add_argument("--metrics", default=None,
                        help="Module 3's <job_id>/metrics.json (default: found next "
                             "to execution_result.json when present)")
    parser.add_argument("--paper-id", default=None,
                        help="only when Module 3 supplies none")
    parser.add_argument("--out-root", default="outputs",
                        help="writes <out-root>/<job_id>/module5_handoff_v1.json")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing hand-off file")
    args = parser.parse_args(argv)

    metrics = args.metrics
    if metrics is None:
        execution = _load(args.execution_result)
        if isinstance(execution, dict) and execution.get("job_id"):
            candidate = Path(args.execution_result).parent / str(execution["job_id"]) / "metrics.json"
            if candidate.is_file():
                metrics = candidate
                print(f"metrics file: {candidate} (found automatically)")
    try:
        handoff = build_module5_handoff_v1(args.execution_result, metrics,
                                           paper_id=args.paper_id)
        path = write_handoff_v1(handoff, args.out_root, overwrite=args.overwrite)
    except (HandoffError, FileNotFoundError) as error:
        print(f"ERROR: {error}")
        return 1
    report = handoff["critic_report"]
    print(f"{SCHEMA_VERSION} (PROPOSED) written: {path}")
    print(f"job_id={handoff['job_id']}  paper_id={handoff['paper_id']} "
          f"({handoff['paper_id_source']})  hypothesis_id={handoff['hypothesis_id']}")
    print(f"runs={len(handoff['raw_metrics']['runs'])}  "
          f"execution status={handoff['execution_result'].get('status')!r}  "
          f"critic verdict={report['verdict'] if report else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
