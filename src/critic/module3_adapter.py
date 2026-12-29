"""
Module 4 - Statistical Critic: adapter for Module 3 output.

============================================================================
  STATUS: VERIFIED for format "module3-ml-metrics-v2" (see IS_VERIFIED)
============================================================================
Reads Module 3's real files:

    outputs/execution_result.json
    outputs/<job_id>/metrics.json          (e.g. outputs/j-005/metrics.json)

The key layout was checked against the real j-005 files (unchanged copies in
tests/fixtures/module3_actual/). Synthetic inputs and the draft-contract
example are still accepted, but are reported as provisional. Read
IS_VERIFIED below for exactly what is and is not covered.

Nothing is guessed silently: a field of the wrong type, an unknown status,
or two copies of the same data that disagree raise SchemaError. Fields the
adapter does not know are NOT dropped: they are kept verbatim under
"unmapped_fields" and listed in "notes".

----------------------------------------------------------------------------
How the real format is read
----------------------------------------------------------------------------
  * Run records: execution_result.history is AUTHORITATIVE. The same runs
    in execution_result.metrics.runs and in metrics.json "runs" must be
    identical (else SchemaError) and are never counted again; the copies in
    stdout (ML_EXPERIMENT_RESULT lines) are kept verbatim, not parsed.
  * A run's status comes from "execution_status" (and "status", which must
    agree when both are present).
  * execution_result.metrics is a CONTAINER (metric lists, summary, runs,
    counts, comparison_metadata, hypothesis_id); it is parsed as a nested
    source and cross-checked like a third document.
  * Per-metric value lists and summary "values" repeat the run values; they
    are checked against the run records and not counted again.
  * Reported means / standard deviations are kept AS REPORTED. The real
    files use population SDs (ddof = 0); module3.std_convention records
    which convention the reported values match.
  * total_runs, successful_runs, sample_sizes and each summary's
    successful_runs are cross-checked against the run records (notes).
  * Artifact paths are metadata, kept verbatim in module3.artifact_paths.
    An ABSOLUTE path from the input is never accessed (not even checked for
    existence): it may point anywhere on this machine. Only a relative path
    that stays inside the artifact folder (the folder that holds
    outputs/) is checked for existence; nothing is ever opened or read.
  * resource_usage (process metadata: peak_memory_bytes, peak_cpu_percent,
    resource_monitoring_available) may appear at the top of
    execution_result.json, inside execution_result.metrics and at the top of
    metrics.json. Each copy is type-checked; all copies present must be
    identical (else SchemaError). It is kept under module3.resource_usage and
    is never reviewed. Older files without it are read exactly as before.
  * Per-run fields the adapter does not know (e.g. "execution_time") are
    kept verbatim in that run's "extra"; the copies must agree like the
    rest of the run record.

----------------------------------------------------------------------------
What it returns
----------------------------------------------------------------------------
`parse_module3_result()` returns the SAME internal format as
`stats_checks.parse_execution_result()` (so `stats_checks.run_checks` and
`report.build_critic_report` work unchanged), plus one extra key,
"module3", that preserves everything Module 3 supplied:

    job_id, paper_id, hypothesis_id      (each kept separately; paper_id is
                                          NEVER derived from job_id)
    runs: [{run_id, seed, status, status_reported, sample_size, metrics,
            error, artifacts, extra}]
    metric_summary: {name: {mean, std, run_values, unlinked_values, derived}}
    execution (stdout, stderr, exit_code, duration_s, attempts, total_reward),
    resource_usage ({peak_memory_bytes, peak_cpu_percent,
                     resource_monitoring_available, extra} or null),
    resource_usage_copies_checked, reported_counts, std_convention,
    artifact_paths, comparison_metadata, input_format,
    verified_against_real_files, unmapped_fields, notes

Mapping into the internal format used by the checks:

  * one metric record per metric name: value = the REPORTED mean (or the
    reported single value); never a mean computed here - a computed mean is
    kept under metric_summary[name]["derived"] and labelled as derived;
  * n = None: the value is a mean over RUNS (3 for j-005), and the per-run
    evaluation samples (30) are not independent observations of it. The
    sample size is kept as metadata (sample_size_per_run);
  * status words map to completed / failed / timeout (STATUS_MAP). A failed
    or timed-out job is passed to the critic as "failed", so it gets NO
    verdict; module3.status keeps the difference, and failed and timed-out
    RUNS are counted separately and left out of every derived value;
  * a metric given as a plain list of numbers that does NOT repeat the run
    records is kept under "unlinked_values" and NOT treated as runs;
  * comparisons (comparison_metadata) are checked only when they use the
    comparison fields of stats_checks (name, test, statistic, df, ...). An
    empty list means there is no comparison design: no p-value, effect size
    or hypothesis test is produced, and the verdict stays inconclusive.

Run directly (metrics.json is found automatically next to
execution_result.json; --no-metrics to skip it):

    python src/critic/module3_adapter.py outputs/execution_result.json \
        [outputs/j-005/metrics.json] [--json OUT.json]
"""

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path

try:                                    # normal use: `from critic import ...`
    from critic import stats_checks as sc
except ImportError:                     # run directly
    import stats_checks as sc

SchemaError = sc.SchemaError

PROVISIONAL_SCHEMA_VERSION = "module3-execution-result-provisional-v0"
ADAPTER_VERSION = "module3-adapter-v1"

# WHAT IS_VERIFIED MEANS (and does not mean)
# ------------------------------------------
# True = the SUCCESSFUL Module 3 output format was checked against REAL
# Module 3 files: job j-005, execution_result.json + j-005/metrics.json
# (metrics schema_version "module3-ml-metrics-v2"), received 2026-12-14 and
# kept unchanged in tests/fixtures/module3_actual/. Those files parse with no
# unknown fields; their three copies of the run data agree; and they pass
# through CriticAgent and the orchestrator (tests/test_module3_adapter.py,
# TestActualFiles and TestActualIntegration).
# Also checked: Module 3's REVISED j-005 files of 2026-12-15 (commit 9861532
# on integration/module3-module5; same format name), which add a
# resource_usage record (three agreeing copies) and a per-run
# execution_time. They are in tests/fixtures/module3_actual_rev2/ and are
# tested by TestActualRev2Files and TestActualRev2Integration. Their metric
# values, seeds, statuses and summaries are identical to the first files.
#
# An input counts as verified (module3.verified_against_real_files = True,
# is_temporary_schema = False) ONLY when it is in that format AND the job and
# every run report success. Everything else is reported as outside the
# verified scope (module3.verification_scope says why), in particular:
#   * TIMED-OUT or FAILED jobs/runs. Only Module 3's PROPOSED timeout shape
#     has been tested (TestProposedTimeoutContract); no real timeout or
#     failure output has been received and Module 3 has not formally
#     confirmed the proposal. Do not treat timeout/failure compatibility as
#     verified until one of those happens.
#   * comparison_metadata with content: it was empty in the real files;
#   * synthetic fixtures and the draft-contract example;
#   * other jobs, or later versions of the format.
IS_VERIFIED = True

VERIFIED_SCOPE = (
    "Successful Module 3 output only: execution_result.json and "
    "<job_id>/metrics.json (metrics schema_version module3-ml-metrics-v2) "
    "with job and run status 'success', checked against the actual Module 3 "
    "files of job j-005 (as received 2026-12-14, and Module 3's revision of "
    "2026-12-15 that adds resource_usage and per-run execution_time).")
NOT_VERIFIED = (
    "timed-out jobs or runs (only Module 3's proposed timeout shape has been "
    "tested; no real timeout output received or contract confirmed)",
    "failed jobs or runs (no real failure output received)",
    "non-empty comparison_metadata (empty in the real files)",
    "other jobs or later versions of the format")

# ---------------------------------------------------------------------------
# MODULE 3 KEY LAYOUT - the only place that knows Module 3's key names.
# Each concept lists the key names accepted for it, first = preferred. If a
# record contains two of them with different values, that is an error.
# ---------------------------------------------------------------------------
ID_KEYS = {"job_id": ("job_id",),
           "paper_id": ("paper_id",),
           "hypothesis_id": ("hypothesis_id",)}
STATUS_KEYS = ("status",)
ERROR_KEYS = ("error", "error_message")
# Run records. In the real files `execution_result.history` is the
# authoritative copy; `execution_result.metrics.runs` and `metrics.json`
# `runs` repeat it and are only cross-checked, never counted again.
RUNS_KEYS = ("history", "runs")
METRIC_LIST_KEYS = ("metrics",)        # {name: [values]} or a summary object
SUMMARY_KEYS = ("summary",)            # {name: {mean, std, values, ...}}
SAMPLE_SIZE_KEYS = ("sample_size", "sample_size_per_run", "n")
ARTIFACT_KEYS = ("artifacts",)
COMPARISON_KEYS = ("comparisons", "comparison_metadata")
VERSION_KEYS = ("schema_version",)
TOTAL_RUNS_KEYS = ("total_runs",)
SUCCESSFUL_RUNS_KEYS = ("successful_runs",)
SAMPLE_SIZES_KEYS = ("sample_sizes",)
RESOURCE_USAGE_KEYS = ("resource_usage",)

# Fields of a resource_usage record (real j-005 files of 2026-12-15). It
# describes the PROCESS, not the experiment: it is type-checked,
# cross-checked and kept under module3.resource_usage, and never reviewed.
# Fields not listed here are kept verbatim under its "extra".
RESOURCE_USAGE_FIELDS = ("peak_memory_bytes", "peak_cpu_percent",
                         "resource_monitoring_available")

# Formats seen in REAL Module 3 output (see IS_VERIFIED).
VERIFIED_SCHEMA_VERSIONS = ("module3-ml-metrics-v2",)

# `execution_result.metrics` in the real files is a CONTAINER (metric lists
# plus summary, runs, counts, ...), not a dict of metrics. A metrics object
# holding any of these keys is parsed as a nested document of its own.
CONTAINER_KEYS = {"summary", "runs", "history", "comparisons",
                  "comparison_metadata", "total_runs", "successful_runs",
                  "sample_sizes", "job_id", "paper_id", "hypothesis_id",
                  "schema_version", "resource_usage"}

# Process fields of the DRAFT ExecutionResult contract in Module 1's branch
# feature/orchestration (src/orchestrator/contracts.py, docs/contracts.md
# section 4, commit 5afd12d; not confirmed by Module 3). Kept under
# module3.execution with the types that contract defines.
EXECUTION_FIELDS = ("stdout", "stderr", "exit_code", "duration_s", "attempts",
                    "total_reward")       # total_reward: real Module 3 files

RUN_ID_KEYS = ("run_id",)
RUN_STATUS_KEYS = ("execution_status", "status")   # must agree if both given
SEED_KEYS = ("seed", "random_seed")
RUN_METRICS_KEYS = ("metrics",)

MEAN_KEYS = ("mean",)
STD_KEYS = ("std", "stdev", "std_dev")
VALUE_KEYS = ("value",)

# Status words mapped onto three categories. Anything else is an error, so a
# new word (e.g. "partial") has to be decided on, not guessed.
#   completed - the run/job finished; its metrics may be reviewed
#   failed    - it crashed or reported an error
#   timeout   - it was stopped for running too long (kept SEPARATE from
#               failed: the experiment did not fail, it did not finish)
# Neither failed nor timeout results are reviewed or used in derived values.
STATUS_MAP = {"completed": "completed", "complete": "completed",
              "success": "completed", "succeeded": "completed",
              "successful": "completed",
              "failed": "failed", "failure": "failed", "error": "failed",
              "timeout": "timeout", "timed_out": "timeout",
              "time_out": "timeout"}
NOT_FINISHED = ("failed", "timeout")

# Metrics that are proportions: a value outside 0-1 is noted (it may be a
# percentage, or wrong). Names are compared lower-case, '-' and ' ' as '_'.
PROPORTION_METRICS = {"accuracy", "precision", "recall", "f1", "f1_score",
                      "f1score", "specificity", "sensitivity", "auc",
                      "roc_auc", "balanced_accuracy"}

_TOP_LEVEL = (set().union(*ID_KEYS.values()) | set(STATUS_KEYS)
              | set(ERROR_KEYS) | set(RUNS_KEYS) | set(SUMMARY_KEYS)
              | set(METRIC_LIST_KEYS) | set(TOTAL_RUNS_KEYS)
              | set(SUCCESSFUL_RUNS_KEYS) | set(SAMPLE_SIZES_KEYS)
              | set(SAMPLE_SIZE_KEYS) | set(ARTIFACT_KEYS)
              | set(COMPARISON_KEYS) | set(VERSION_KEYS)
              | set(EXECUTION_FIELDS) | set(RESOURCE_USAGE_KEYS))
_RUN_LEVEL = (set(RUN_ID_KEYS) | set(SEED_KEYS) | set(RUN_STATUS_KEYS)
              | set(SAMPLE_SIZE_KEYS) | set(RUN_METRICS_KEYS)
              | set(ERROR_KEYS) | set(ARTIFACT_KEYS))
VALUES_KEYS = ("values",)
_SUMMARY_LEVEL = (set(MEAN_KEYS) | set(STD_KEYS) | set(VALUE_KEYS)
                  | set(VALUES_KEYS) | set(SUCCESSFUL_RUNS_KEYS))

_MISSING = object()


# ===========================================================================
# Small validators
# ===========================================================================

def _pick(record, keys, where):
    """Value of the first key present; error if two aliases disagree."""
    found = [(k, record[k]) for k in keys if k in record]
    if not found:
        return _MISSING
    first_key, first = found[0]
    for key, value in found[1:]:
        if value != first:
            raise SchemaError(f"{where}: '{first_key}' = {first!r} but "
                              f"'{key}' = {value!r}; they must agree.")
    return first


def _optional_str(value, where):
    if value is _MISSING or value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"{where} must be a non-empty string, got {value!r}.")
    return value


def _number(value, where, allow_none=True):
    if value is _MISSING or value is None:
        if allow_none:
            return None
        raise SchemaError(f"{where} is required.")
    if not sc._is_number(value):
        raise SchemaError(f"{where} must be a number, got {value!r}.")
    if not math.isfinite(value):
        raise SchemaError(f"{where} must be a finite number, got {value!r}. "
                          "Use null for a missing value.")
    return value


def _whole_number(value, where, minimum):
    value = _number(value, where)
    if value is None:
        return None
    if value != int(value) or value < minimum:
        raise SchemaError(f"{where} must be a whole number >= {minimum}, "
                          f"got {value!r}.")
    return int(value)


def _status(value, where):
    if value is _MISSING or value is None:
        return None
    if not isinstance(value, str):
        raise SchemaError(f"{where} must be a string, got {value!r}.")
    mapped = STATUS_MAP.get(value.strip().lower().replace("-", "_")
                            .replace(" ", "_"))
    if mapped is None:
        raise SchemaError(f"{where} = {value!r} is not a known status. Known: "
                          f"{sorted(STATUS_MAP)}. Add it to STATUS_MAP once "
                          "its meaning is confirmed with Module 3.")
    return mapped


def _metric_key(name):
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _metric_values(raw, where):
    """Run-level metrics: {"accuracy": 0.9} or [{"name": ..., "value": ...}]."""
    if raw is _MISSING or raw is None:
        return {}
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = []
        for i, entry in enumerate(raw):
            if not isinstance(entry, dict) or set(entry) - {"name", "value"}:
                raise SchemaError(f"{where}[{i}] must be {{'name', 'value'}}, "
                                  f"got {entry!r}.")
            items.append((entry.get("name"), entry.get("value")))
    else:
        raise SchemaError(f"{where} must be an object or a list.")

    values = {}
    for name, value in items:
        if not isinstance(name, str) or not name.strip():
            raise SchemaError(f"{where}: metric names must be non-empty strings.")
        if name in values:
            raise SchemaError(f"{where}: metric '{name}' appears twice.")
        values[name] = _number(value, f"{where}.{name}")
    return values


# ===========================================================================
# One document (execution_result.json OR metrics.json) -> partial record
# ===========================================================================

def _parse_run(raw, index, where):
    where = f"{where}.runs[{index}]"
    if not isinstance(raw, dict):
        raise SchemaError(f"{where} must be an object.")
    run_id = _pick(raw, RUN_ID_KEYS, where)
    if run_id is not _MISSING and run_id is not None and (
            isinstance(run_id, bool) or not isinstance(run_id, (str, int))):
        raise SchemaError(f"{where}.run_id must be a string or integer.")
    seed = _pick(raw, SEED_KEYS, where)
    if seed is not _MISSING and seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)):
        raise SchemaError(f"{where}.seed must be an integer, got {seed!r}.")
    error = _pick(raw, ERROR_KEYS, where)
    artifacts = _pick(raw, ARTIFACT_KEYS, where)
    status = _pick(raw, RUN_STATUS_KEYS, where)
    return {
        "run_id": None if run_id is _MISSING else run_id,
        "seed": None if seed is _MISSING else seed,
        "status": _status(status, f"{where}.status"),
        "status_reported": None if status is _MISSING else status,
        "sample_size": _whole_number(_pick(raw, SAMPLE_SIZE_KEYS, where),
                                     f"{where}.sample_size", 1),
        "metrics": _metric_values(_pick(raw, RUN_METRICS_KEYS, where),
                                  f"{where}.metrics"),
        "error": _optional_str(error, f"{where}.error"),
        "artifacts": None if artifacts is _MISSING else copy.deepcopy(artifacts),
        "extra": {k: copy.deepcopy(v) for k, v in raw.items()
                  if k not in _RUN_LEVEL},
    }


def _parse_summary(raw, where):
    """Summary metrics: {name: {"mean", "std"} | number} or a list of records."""
    if raw is _MISSING or raw is None:
        return {}
    if isinstance(raw, list):
        entries = {}
        for i, entry in enumerate(raw):
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise SchemaError(f"{where}[{i}] must be an object with a 'name'.")
            if entry["name"] in entries:
                raise SchemaError(f"{where}: metric '{entry['name']}' appears twice.")
            entries[entry["name"]] = {k: v for k, v in entry.items() if k != "name"}
        raw = entries
    if not isinstance(raw, dict):
        raise SchemaError(f"{where} must be an object or a list.")

    summary = {}
    for name, entry in raw.items():
        here = f"{where}.{name}"
        if sc._is_number(entry):                      # a single reported value
            entry = {"value": entry}
        elif isinstance(entry, list):                 # a plain list of values
            entry = {"values": entry}
        if not isinstance(entry, dict):
            raise SchemaError(f"{here} must be a number or an object.")
        unknown = set(entry) - _SUMMARY_LEVEL
        if unknown:
            raise SchemaError(f"{here} has unknown field(s) {sorted(unknown)}. "
                              f"Known: {sorted(_SUMMARY_LEVEL)}.")
        std = _number(_pick(entry, STD_KEYS, here), f"{here}.std")
        if std is not None and std < 0:
            raise SchemaError(f"{here}.std = {std} cannot be negative.")
        values = _pick(entry, VALUES_KEYS, here)
        if values is _MISSING or values is None:
            values = None
        elif not isinstance(values, list):
            raise SchemaError(f"{here}.values must be a list of numbers.")
        else:
            values = [_number(v, f"{here}.values[{i}]") for i, v in enumerate(values)]
        summary[name] = {"mean": _number(_pick(entry, MEAN_KEYS, here), f"{here}.mean"),
                         "std": std,
                         "value": _number(_pick(entry, VALUE_KEYS, here), f"{here}.value"),
                         "values": values,
                         "successful_runs": _whole_number(
                             _pick(entry, SUCCESSFUL_RUNS_KEYS, here),
                             f"{here}.successful_runs", 0)}
    return summary


def _parse_execution(data, label):
    """The draft contract's process fields, validated with its types."""
    execution = {}
    for field in ("stdout", "stderr"):
        if field in data and data[field] is not None:
            if not isinstance(data[field], str):
                raise SchemaError(f"{label}.{field} must be a string.")
            execution[field] = data[field]
    if data.get("exit_code") is not None:
        value = data["exit_code"]
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaError(f"{label}.exit_code must be an integer, got {value!r}.")
        execution["exit_code"] = value
    if data.get("duration_s") is not None:
        value = _number(data["duration_s"], f"{label}.duration_s")
        if value < 0:
            raise SchemaError(f"{label}.duration_s cannot be negative, got {value!r}.")
        execution["duration_s"] = value
    if data.get("attempts") is not None:
        execution["attempts"] = _whole_number(data["attempts"], f"{label}.attempts", 1)
    if "exit_code" in data and data["exit_code"] is None:
        execution["exit_code"] = None      # e.g. the proposed timeout shape
    if data.get("total_reward") is not None:
        execution["total_reward"] = _number(data["total_reward"],
                                            f"{label}.total_reward")
    return execution


def _parse_resource_usage(raw, where):
    """
    Module 3's process resource record, type-checked; None when absent.
    peak_memory_bytes: whole number >= 0 or null; peak_cpu_percent: number
    >= 0 or null (not capped at 100: one process may use several cores);
    resource_monitoring_available: true, false or null. Other fields are kept
    verbatim under "extra". Nothing is converted or derived.
    """
    if raw is _MISSING or raw is None:
        return None
    if not isinstance(raw, dict):
        raise SchemaError(f"{where} must be an object, got {raw!r}.")
    memory = _whole_number(raw.get("peak_memory_bytes"),
                           f"{where}.peak_memory_bytes", 0)
    cpu = _number(raw.get("peak_cpu_percent"), f"{where}.peak_cpu_percent")
    if cpu is not None and cpu < 0:
        raise SchemaError(f"{where}.peak_cpu_percent cannot be negative, got {cpu!r}.")
    available = raw.get("resource_monitoring_available")
    if available is not None and not isinstance(available, bool):
        raise SchemaError(f"{where}.resource_monitoring_available must be true, "
                          f"false or null, got {available!r}.")
    return {"peak_memory_bytes": memory, "peak_cpu_percent": cpu,
            "resource_monitoring_available": available,
            "extra": {k: copy.deepcopy(v) for k, v in raw.items()
                      if k not in RESOURCE_USAGE_FIELDS}}


def _combine_summaries(a, b, where):
    """Per-metric union of two parsed summaries; equal values must agree."""
    combined = copy.deepcopy(a)
    for name, stats in b.items():
        target = combined.setdefault(name, {k: None for k in stats})
        for key, value in stats.items():
            target[key] = _agree(f"{name}.{key}", target.get(key), value,
                                 f"{where}.metrics", f"{where}.summary")
    return combined


def _count(data, keys, label, name):
    return _whole_number(_pick(data, keys, label), f"{label}.{name}", 0)


def _parse_document(data, label):
    if not isinstance(data, dict):
        raise SchemaError(f"{label} must be a JSON object.")
    runs_key = next((k for k in RUNS_KEYS if k in data), None)
    runs_raw = _MISSING if runs_key is None else data[runs_key]
    if len([k for k in RUNS_KEYS if k in data]) > 1:
        raise SchemaError(f"{label} has both {list(RUNS_KEYS)}; only one run "
                          "list per document is supported.")
    if runs_raw is _MISSING or runs_raw is None:
        runs = None
    elif not isinstance(runs_raw, list):
        raise SchemaError(f"{label}.{runs_key} must be a list.")
    else:
        runs = [_parse_run(r, i, f"{label}.{runs_key}") for i, r in enumerate(runs_raw)]

    # `metrics` is either a dict of metrics, or (real files) a container.
    nested = []
    metrics_raw = _pick(data, METRIC_LIST_KEYS, label)
    if isinstance(metrics_raw, dict) and set(metrics_raw) & CONTAINER_KEYS:
        inner = {k: v for k, v in metrics_raw.items() if k in CONTAINER_KEYS}
        inner["metrics"] = {k: v for k, v in metrics_raw.items()
                            if k not in CONTAINER_KEYS}
        nested.append((f"{label}.metrics", _parse_document(inner, f"{label}.metrics")))
        metrics_raw = _MISSING
    summary = _combine_summaries(
        _parse_summary(metrics_raw, f"{label}.metrics"),
        _parse_summary(_pick(data, SUMMARY_KEYS, label), f"{label}.summary"),
        label)

    sample_sizes = _pick(data, SAMPLE_SIZES_KEYS, label)
    if sample_sizes is _MISSING or sample_sizes is None:
        sample_sizes = None
    elif not isinstance(sample_sizes, list):
        raise SchemaError(f"{label}.sample_sizes must be a list.")
    else:
        sample_sizes = [_whole_number(v, f"{label}.sample_sizes[{i}]", 1)
                        for i, v in enumerate(sample_sizes)]

    comparisons = _pick(data, COMPARISON_KEYS, label)
    if comparisons is not _MISSING and comparisons is not None \
            and not isinstance(comparisons, list):
        raise SchemaError(f"{label}.comparison_metadata must be a list.")
    artifacts = _pick(data, ARTIFACT_KEYS, label)
    version = _pick(data, VERSION_KEYS, label)
    return {
        "ids": {field: _optional_str(_pick(data, keys, label), f"{label}.{field}")
                for field, keys in ID_KEYS.items()},
        "status": _status(_pick(data, STATUS_KEYS, label), f"{label}.status"),
        "status_reported": (None if _pick(data, STATUS_KEYS, label) is _MISSING
                            else _pick(data, STATUS_KEYS, label)),
        "error": _optional_str(_pick(data, ERROR_KEYS, label), f"{label}.error"),
        "runs": runs,
        "runs_key": runs_key,
        "summary": summary,
        "counts": {"total_runs": _count(data, TOTAL_RUNS_KEYS, label, "total_runs"),
                   "successful_runs": _count(data, SUCCESSFUL_RUNS_KEYS, label,
                                             "successful_runs"),
                   "sample_sizes": sample_sizes},
        "nested": nested,
        "sample_size": _whole_number(_pick(data, SAMPLE_SIZE_KEYS, label),
                                     f"{label}.sample_size", 1),
        "artifacts": None if artifacts is _MISSING else copy.deepcopy(artifacts),
        "comparisons": None if comparisons is _MISSING else copy.deepcopy(comparisons),
        "schema_version": None if version is _MISSING else version,
        "execution": _parse_execution(data, label),
        "resource_usage": _parse_resource_usage(_pick(data, RESOURCE_USAGE_KEYS, label),
                                                f"{label}.resource_usage"),
        "unmapped": {k: copy.deepcopy(v) for k, v in data.items()
                     if k not in _TOP_LEVEL},
    }


# ===========================================================================
# Merge the two documents
# ===========================================================================

def _agree(name, a, b, label_a, label_b):
    """One value from two sources: equal, or only one present."""
    if a is None:
        return b
    if b is None or a == b:
        return a
    if sc._is_number(a) and sc._is_number(b) and math.isclose(a, b, abs_tol=1e-12):
        return a
    raise SchemaError(f"{label_a} and {label_b} disagree on {name}: "
                      f"{a!r} vs {b!r}. They may describe different jobs.")


def _merge(docs):
    """docs: list of (label, partial). Returns one merged partial."""
    flat = []
    for label, doc in docs:          # nested containers count as sources too
        flat.append((label, doc))
        flat.extend(doc["nested"])
    docs = flat
    merged = {"ids": {f: None for f in ID_KEYS}, "status": None,
              "status_reported": {}, "error": None,
              "runs": None, "runs_source": None, "summary": {},
              "sample_size": None, "artifacts": {}, "comparisons": None,
              "schema_versions": {}, "execution": {}, "unmapped": {},
              "resource_usage": None, "resource_usage_copies": [],
              "counts": {"total_runs": None, "successful_runs": None,
                         "sample_sizes": None},
              "run_copies": []}
    seen = {}                                  # field -> label that set it
    for label, doc in docs:
        for field, value in doc["ids"].items():
            merged["ids"][field] = _agree(field, merged["ids"][field], value,
                                          seen.get(field, label), label)
            if value is not None:
                seen.setdefault(field, label)
        for field in ("status", "error", "sample_size"):
            merged[field] = _agree(field, merged[field], doc[field],
                                   seen.get(field, label), label)
            if doc[field] is not None:
                seen.setdefault(field, label)
        if doc["runs"] is not None:
            where = f"{label}.{doc['runs_key']}"
            if merged["runs"] is not None and merged["runs"] != doc["runs"]:
                raise SchemaError(f"{merged['runs_source']} and {where} both "
                                  "list runs, and the runs differ. Refusing to "
                                  "choose one.")
            merged["runs"], merged["runs_source"] = doc["runs"], \
                merged["runs_source"] or where
            merged["run_copies"].append(where)
        for field, value in doc["counts"].items():
            merged["counts"][field] = _agree(field, merged["counts"][field], value,
                                             seen.get(f"c:{field}", label), label)
            if value is not None:
                seen.setdefault(f"c:{field}", label)
        for name, stats in doc["summary"].items():
            target = merged["summary"].setdefault(
                name, {"mean": None, "std": None, "value": None, "values": None,
                       "successful_runs": None})
            for key, value in stats.items():
                target[key] = _agree(f"{name}.{key}", target[key], value,
                                     seen.get(f"m:{name}.{key}", label), label)
                if value is not None:
                    seen.setdefault(f"m:{name}.{key}", label)
        if doc["artifacts"] is not None:
            merged["artifacts"][label] = doc["artifacts"]
        if doc["comparisons"] is not None:
            merged["comparisons"] = _agree("comparisons", merged["comparisons"],
                                           doc["comparisons"],
                                           seen.get("comparisons", label), label)
            seen.setdefault("comparisons", label)
        if doc["status_reported"] is not None:
            merged["status_reported"][label] = doc["status_reported"]
        if doc["schema_version"] is not None:
            merged["schema_versions"][label] = doc["schema_version"]
        if doc["resource_usage"] is not None:
            where = f"{label}.resource_usage"
            if merged["resource_usage"] is None:
                merged["resource_usage"] = doc["resource_usage"]
            elif merged["resource_usage"] != doc["resource_usage"]:
                raise SchemaError(f"{merged['resource_usage_copies'][0]} and {where} "
                                  "differ. They may describe different runs; refusing "
                                  "to choose one.")
            merged["resource_usage_copies"].append(where)
        if doc["execution"]:
            merged["execution"][label] = doc["execution"]
        if doc["unmapped"]:
            merged["unmapped"][label] = doc["unmapped"]
    return merged


# ===========================================================================
# Public API
# ===========================================================================

def _rounding_tolerance(value):
    """
    Half a unit in the last reported decimal. A whole number (a mean of 1.0
    or a std of 0) has lost its trailing zeros in JSON, so at least 3
    decimals are assumed rather than accepting +-0.05 (see check_p_value).
    """
    decimals = sc.reported_decimals(value)
    if value == int(value):
        decimals = max(decimals, 3)
    return 0.5 * 10 ** -decimals + 1e-12


def _artifact_paths(artifacts, base_dir):
    """
    Every path string in the artifacts, kept as metadata.

    accessible: True / False = a relative path that was checked for
    existence inside `base_dir`; None = NOT checked, with the reason in
    `not_checked_reason`. Paths are input data, so:
      * an absolute path (e.g. C:\\...\\outputs\\j-005\\metrics.json from
        Module 3's machine) is never accessed - it could point anywhere;
      * a relative path that would leave `base_dir` (e.g. "../x") is not
        accessed either;
      * nothing is ever opened or read, only checked for existence.
    """
    from pathlib import PurePosixPath, PureWindowsPath
    found = []

    def walk(value, source):
        if isinstance(value, str):
            absolute = (PureWindowsPath(value).is_absolute()
                        or PurePosixPath(value).is_absolute()
                        or bool(PureWindowsPath(value).drive))
            accessible, checked, reason = None, None, None
            if absolute:
                reason = "absolute path from the input - not accessed"
            elif ".." in PureWindowsPath(value).parts or ".." in PurePosixPath(value).parts:
                reason = "relative path leaves the artifact folder - not accessed"
            elif base_dir is None:
                reason = "no artifact folder known"
            else:
                target = Path(base_dir) / value
                accessible, checked = target.exists(), str(target)
            found.append({"source": source, "path": value,
                          "path_kind": "absolute" if absolute else "relative",
                          "accessible": accessible, "checked_as": checked,
                          "not_checked_reason": reason})
        elif isinstance(value, list):
            for item in value:
                walk(item, source)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item, source)

    for source, value in artifacts.items():
        walk(value, source)
    return found


def parse_module3_result(execution_result, metrics=None, sources=None,
                         artifact_base_dir=None):
    """
    ADAPTER: Module 3 ExecutionResult [+ metrics.json] ->
    the stats_checks INTERNAL FORMAT, plus a "module3" block that preserves
    every supplied field. See the module docstring.

    execution_result, metrics : already-loaded JSON objects (metrics optional)
    sources                   : optional labels/paths, stored for provenance
    artifact_base_dir         : folder that relative artifact paths are
                                checked against (None = not checked)

    Raises SchemaError for anything malformed or contradictory.
    """
    docs = [("execution_result", _parse_document(execution_result, "execution_result"))]
    if metrics is not None:
        docs.append(("metrics", _parse_document(metrics, "metrics")))
    merged = _merge(docs)
    notes = []
    runs = merged["runs"] or []

    # --- runs ---------------------------------------------------------------
    run_ids = [r["run_id"] for r in runs if r["run_id"] is not None]
    if len(run_ids) != len(set(map(str, run_ids))):
        raise SchemaError(f"run_id values repeat: {run_ids}.")
    seeds = [r["seed"] for r in runs]
    known_seeds = [s for s in seeds if s is not None]
    if len(known_seeds) != len(set(known_seeds)):
        notes.append(f"Random seeds repeat across runs: {known_seeds}; those "
                     "runs may not be independent.")
    if runs and len(known_seeds) < len(runs):
        notes.append(f"{len(runs) - len(known_seeds)} of {len(runs)} runs "
                     "report no random seed.")

    for category in NOT_FINISHED:
        stopped = [r for r in runs if r["status"] == category]
        if stopped:
            notes.append(f"{len(stopped)} of {len(runs)} run(s) report status "
                         f"'{category}'; they are excluded from the derived "
                         "values" + (", although the job is reported as "
                                     "completed." if merged["status"] == "completed"
                                     else "."))
    unknown_status = [r for r in runs if r["status"] is None]
    if unknown_status:
        notes.append(f"{len(unknown_status)} run(s) report no status; they are "
                     "used in the derived values, but their success is not "
                     "confirmed.")
    usable_runs = [r for r in runs if r["status"] not in NOT_FINISHED]
    if len(merged["run_copies"]) > 1:
        notes.append(f"Run records appear in {len(merged['run_copies'])} places "
                     f"({', '.join(merged['run_copies'])}); they are identical. "
                     f"Only {merged['runs_source']} is used - nothing is counted "
                     "twice.")
    counts = merged["counts"]
    completed = sum(r["status"] == "completed" for r in runs)
    if counts["total_runs"] is not None and runs and counts["total_runs"] != len(runs):
        notes.append(f"total_runs = {counts['total_runs']} but {len(runs)} run "
                     "record(s) are listed.")
    if counts["successful_runs"] is not None and runs \
            and counts["successful_runs"] != completed:
        notes.append(f"successful_runs = {counts['successful_runs']} but "
                     f"{completed} run record(s) report success.")
    if counts["sample_sizes"] is not None and runs \
            and counts["sample_sizes"] != [r["sample_size"] for r in runs]:
        notes.append(f"sample_sizes {counts['sample_sizes']} do not match the "
                     "run records' sample sizes "
                     f"{[r['sample_size'] for r in runs]}.")

    # --- sample size: per run -----------------------------------------------
    run_sizes = {r["sample_size"] for r in runs if r["sample_size"] is not None}
    if merged["sample_size"] is not None:
        mismatched = run_sizes - {merged["sample_size"]}
        if mismatched:
            notes.append(f"Job-level sample size {merged['sample_size']} differs "
                         f"from run-level sample size(s) {sorted(mismatched)}.")
        sample_size = merged["sample_size"] if not mismatched else None
    elif len(run_sizes) == 1:
        sample_size = next(iter(run_sizes))
    else:
        sample_size = None
        if len(run_sizes) > 1:
            notes.append(f"Runs use different sample sizes {sorted(run_sizes)}; "
                         "no single sample size is passed to the checks.")

    # --- metrics: summary + run values --------------------------------------
    names = list(merged["summary"])
    for run in runs:
        for name in run["metrics"]:
            if name not in names:
                names.append(name)
    if len({_metric_key(n) for n in names}) != len(names):
        notes.append(f"Metric names differ only in case/spelling: {names}; "
                     "they are kept as separate metrics.")

    metric_summary, internal_metrics = {}, []
    for name in names:
        reported = merged["summary"].get(name, {"mean": None, "std": None,
                                                "value": None, "values": None,
                                                "successful_runs": None})
        values = [r["metrics"][name] for r in usable_runs
                  if r["metrics"].get(name) is not None]
        derived = {"n_runs": len(values),
                   "mean_of_runs": None, "sample_std_of_runs": None,
                   "population_std_of_runs": None,
                   "source": "computed by Module 4 from the run values; "
                             "not reported by Module 3"}
        if values:
            derived["mean_of_runs"] = round(statistics.fmean(values), 10)
            derived["population_std_of_runs"] = round(statistics.pstdev(values), 10)
        if len(values) >= 2:
            derived["sample_std_of_runs"] = round(statistics.stdev(values), 10)

        if reported["mean"] is not None and values and not math.isclose(
                reported["mean"], derived["mean_of_runs"],
                abs_tol=_rounding_tolerance(reported["mean"])):
            notes.append(f"Reported mean of '{name}' ({reported['mean']}) does not "
                         f"match the mean of its {len(values)} run values "
                         f"({derived['mean_of_runs']:.6g}).")
        derived["std_matches"] = None
        if reported["std"] is not None and len(values) >= 2:
            tol = _rounding_tolerance(reported["std"])
            if math.isclose(reported["std"], derived["sample_std_of_runs"], abs_tol=tol):
                derived["std_matches"] = "sample (n-1)"
            elif math.isclose(reported["std"], derived["population_std_of_runs"],
                              abs_tol=tol):
                derived["std_matches"] = "population (n)"
            else:
                derived["std_matches"] = "neither"
                notes.append(f"Reported std of '{name}' ({reported['std']}) matches "
                             "neither the sample nor the population standard "
                             "deviation of its run values "
                             f"({derived['sample_std_of_runs']:.6g} / "
                             f"{derived['population_std_of_runs']:.6g}).")

        if _metric_key(name) in PROPORTION_METRICS:
            outside = [v for v in values + (reported["values"] or [])
                       + [reported["mean"], reported["value"]]
                       if v is not None and not 0 <= v <= 1]
            if outside:
                notes.append(f"'{name}' has value(s) outside 0-1: {outside} "
                             "(a percentage scale, or an error).")

        if reported["mean"] is not None and reported["value"] is not None \
                and not math.isclose(reported["mean"], reported["value"]):
            notes.append(f"'{name}' reports both mean {reported['mean']} and "
                         f"value {reported['value']}; the mean is used.")
        duplicates_runs = (reported["values"] is not None and bool(values)
                           and reported["values"] == values)
        if reported["values"] is not None and not duplicates_runs:
            notes.append(f"'{name}' is given as a plain list of "
                         f"{len(reported['values'])} value(s) with no run_id or "
                         "seed for each; they are kept under unlinked_values "
                         "and NOT treated as independent runs"
                         + (" (they do NOT match the run records)." if values
                            else "."))
        if reported["successful_runs"] is not None and runs \
                and reported["successful_runs"] != len(values):
            notes.append(f"'{name}' summary says successful_runs = "
                         f"{reported['successful_runs']}, but {len(values)} "
                         "successful run(s) report this metric.")
        value = reported["mean"] if reported["mean"] is not None else reported["value"]
        if value is None and values:
            notes.append(f"'{name}' has run values but no reported mean; the "
                         "checks receive no value (a derived mean is in "
                         "module3.metric_summary, labelled as derived).")

        metric_summary[name] = {
            "mean": reported["mean"], "std": reported["std"],
            "value": reported["value"],
            "unlinked_values": reported["values"],
            "unlinked_values_repeat_run_values": duplicates_runs,
            "successful_runs_reported": reported["successful_runs"],
            "run_values": [{"run_id": r["run_id"], "seed": r["seed"],
                            "value": r["metrics"].get(name)} for r in runs],
            "derived": derived,
        }
        # n is NOT the per-run sample size: the value is a mean over RUNS,
        # and the runs (not the evaluation samples) are the independent
        # observations. The sample size stays in module3 as metadata.
        internal_metrics.append({"name": name, "value": value, "n": None,
                                 "ci_lower": None, "ci_upper": None,
                                 "ci_level": None})

    repeated = [n for n, s in metric_summary.items()
                if s["unlinked_values_repeat_run_values"]]
    if repeated:
        notes.append(f"The per-metric value lists for {repeated} repeat the "
                     "run values exactly; they were checked and are not counted "
                     "again.")
    if internal_metrics:
        notes.append(f"Each metric value given to the checks is a mean over "
                     f"{len(usable_runs)} successful run(s). The per-run sample "
                     f"size ({sample_size}) is kept as metadata and is NOT used "
                     "as n: the runs are the independent observations, not the "
                     "evaluation samples.")
    conventions = {s["derived"]["std_matches"] for s in metric_summary.values()
                   if s["derived"]["std_matches"] is not None}
    std_convention = {frozenset({"population (n)"}): "population (ddof=0)",
                      frozenset({"sample (n-1)"}): "sample (ddof=1)"}.get(
                          frozenset(conventions),
                          None if not conventions else "mixed or unrecognised")
    if std_convention:
        notes.append(f"Reported standard deviations are {std_convention} "
                     "standard deviations of the run values; they are kept "
                     "as reported, not recomputed.")

    # --- comparisons ----------------------------------------------------------
    internal_comparisons, comparisons_checked = [], False
    if merged["comparisons"]:
        try:
            checked = sc.parse_execution_result({
                "schema_version": sc.TEMP_SCHEMA_VERSION,
                "comparisons": merged["comparisons"]})
            internal_comparisons = checked["comparisons"]
            comparisons_checked = True
        except SchemaError as error:
            notes.append("Comparison metadata is present but not in a format "
                         "the checks understand; it is preserved and NOT "
                         f"checked ({error})")
    elif merged["comparisons"] == []:
        notes.append("comparison_metadata is present but EMPTY: there is no "
                     "comparison design, so no p-value, effect size or "
                     "hypothesis test is computed, and the verdict cannot go "
                     "beyond inconclusive.")
    else:
        notes.append("No model/group comparison metadata was supplied, so no "
                      "hypothesis-test checks (p-value, df, power) can run.")

    for label, execution in merged["execution"].items():
        code = execution.get("exit_code")
        if code is not None and code != 0 and merged["status"] == "completed":
            notes.append(f"{label} reports exit_code {code} but the status "
                         "means success; the run may not have finished cleanly.")
        if code == 0 and merged["status"] in NOT_FINISHED:
            notes.append(f"{label} reports exit_code 0 but status "
                         f"'{merged['status']}'.")
        if "exit_code" in execution and code is None \
                and merged["status"] == "completed":
            notes.append(f"{label} reports exit_code null but a successful "
                         "status.")
        if execution.get("stdout"):
            notes.append(f"{label}.stdout is kept verbatim and is not parsed "
                         "for results (run data comes only from the run "
                         "records).")
    if merged["unmapped"]:
        fields = {label: sorted(fields) for label, fields in merged["unmapped"].items()}
        notes.append(f"Fields not known to the adapter's layout were kept "
                     f"verbatim under module3.unmapped_fields: {fields}.")

    # The critic knows "completed" and "failed"; a timeout is passed on as
    # "failed" so it is NOT reviewed, but module3.status keeps "timeout".
    internal_status = "failed" if merged["status"] in NOT_FINISHED else merged["status"]
    internal_error = merged["error"]
    stderr = (merged["execution"].get("execution_result") or {}).get("stderr")
    if merged["status"] in NOT_FINISHED and internal_error is None and stderr:
        internal_error = stderr.strip()          # e.g. "Execution timed out"
    if merged["status"] == "timeout" and internal_error is None:
        internal_error = "Module 3 reported the job as timed out ('timeout')."
    if merged["status"] in NOT_FINISHED:
        notes.append(f"The job status is '{merged['status']}': its metrics are "
                     "preserved but must not be reviewed as a finished experiment.")

    resource_usage = merged["resource_usage"]
    if resource_usage is not None:
        copies = merged["resource_usage_copies"]
        agree = " (all copies agree)" if len(copies) > 1 else ""
        notes.append(f"resource_usage was reported in {len(copies)} place(s){agree}; "
                     "it is process metadata, kept under module3.resource_usage "
                     "and not reviewed.")
        if resource_usage["resource_monitoring_available"] is False:
            notes.append("Module 3 reports resource monitoring as unavailable; "
                         "its resource_usage values may be missing or incomplete.")
        if resource_usage["extra"]:
            notes.append(f"resource_usage has field(s) not known to the adapter, "
                         f"kept verbatim: {sorted(resource_usage['extra'])}.")

    artifact_paths = _artifact_paths(merged["artifacts"], artifact_base_dir)
    missing = [a["path"] for a in artifact_paths if a["accessible"] is False]
    unchecked = [a["path"] for a in artifact_paths if a["accessible"] is None]
    if missing:
        notes.append(f"{len(missing)} of {len(artifact_paths)} artifact path(s) "
                     f"are not accessible on this machine (kept as metadata "
                     f"only): {missing}")
    if unchecked:
        reasons = sorted({a["not_checked_reason"] for a in artifact_paths
                          if a["accessible"] is None})
        # The paths themselves are NOT repeated here: they are in
        # module3.artifact_paths, and an absolute path from another machine
        # can contain a user name that must not spread into reports.
        notes.append(f"{len(unchecked)} artifact path(s) were kept as metadata "
                     f"and NOT accessed ({'; '.join(reasons)}); see "
                     "module3.artifact_paths.")

    # Is this input in a format that was verified on real Module 3 files?
    real_format = next((v for v in merged["schema_versions"].values()
                        if v in VERIFIED_SCHEMA_VERSIONS), None)
    if real_format is None and merged["runs_source"] == "execution_result.history":
        real_format = VERIFIED_SCHEMA_VERSIONS[0]
    unfinished_runs = sorted({r["status"] for r in runs if r["status"] in NOT_FINISHED})
    # Order matters: a timeout/failure is the more important reason to report.
    format_unverified = False
    if not IS_VERIFIED:
        outside = "IS_VERIFIED is False."
    elif merged["status"] in NOT_FINISHED:
        outside = (f"The job status is '{merged['status']}'. Timed-out and failed "
                   "Module 3 output has NOT been verified: only Module 3's proposed "
                   "shape has been tested, and no real output of this kind has been "
                   "received.")
    elif unfinished_runs:
        outside = (f"Run status(es) {unfinished_runs} present. Timed-out and failed "
                   "runs have NOT been verified against real Module 3 output: only "
                   "Module 3's proposed shape has been tested.")
    elif merged["comparisons"]:
        outside = ("comparison_metadata is not empty. Comparison data has NOT been "
                   "verified against real Module 3 output: it was empty in the "
                   "real files.")
    elif real_format is None:
        format_unverified = True
        outside = ("The input is not in a format seen in real Module 3 output "
                   "(synthetic or draft-contract layout).")
    else:
        outside = None
    verified = outside is None
    if outside and not format_unverified:   # (format: report.py already says so)
        notes.append("Outside the verified scope: " + outside)

    ids = merged["ids"]
    return {
        "schema_version": real_format or PROVISIONAL_SCHEMA_VERSION,
        # True unless the input matches a format verified on real files:
        # report.py then flags it as not yet confirmed.
        "is_temporary_schema": not verified,
        "experiment_id": ids["job_id"],
        "status": internal_status,
        "error": internal_error,
        "metrics": internal_metrics,
        "comparisons": internal_comparisons,
        "module3": {
            "adapter_version": ADAPTER_VERSION,
            "input_format": real_format,
            "verified_against_real_files": verified,
            "verification_scope": {"verified": verified,
                                   "scope": VERIFIED_SCOPE,
                                   "not_verified": list(NOT_VERIFIED),
                                   "outside_scope_reason": outside},
            "job_id": ids["job_id"],
            "paper_id": ids["paper_id"],
            "hypothesis_id": ids["hypothesis_id"],
            "status": merged["status"],
            "status_reported": merged["status_reported"],
            "error": merged["error"],
            "num_runs": len(runs),
            "num_completed_runs": sum(r["status"] == "completed" for r in runs),
            "num_failed_runs": sum(r["status"] == "failed" for r in runs),
            "num_timeout_runs": sum(r["status"] == "timeout" for r in runs),
            "seeds": seeds,
            "runs": copy.deepcopy(runs),
            "runs_source": merged["runs_source"],
            "run_copies_checked": merged["run_copies"],
            "reported_counts": merged["counts"],
            "std_convention": std_convention,
            "sample_size_per_run": sample_size,
            "metric_summary": metric_summary,
            "artifacts": merged["artifacts"],
            "artifact_paths": artifact_paths,
            "comparison_metadata": copy.deepcopy(merged["comparisons"]),
            "comparisons_checked": comparisons_checked,
            "input_schema_versions": merged["schema_versions"],
            "execution": copy.deepcopy(merged["execution"]),
            "resource_usage": copy.deepcopy(resource_usage),
            "resource_usage_copies_checked": list(merged["resource_usage_copies"]),
            "unmapped_fields": merged["unmapped"],
            "notes": notes,
            "sources": list(sources) if sources else [],
        },
    }


def default_artifact_base(execution_result_path):
    """
    Module 3 writes artifact paths such as "outputs/j-005/metrics.json",
    relative to the folder that CONTAINS outputs/. When execution_result.json
    sits in a folder named "outputs", that parent folder is the base;
    otherwise relative paths are left unchecked (None).
    """
    folder = Path(execution_result_path).resolve().parent
    return folder.parent if folder.name == "outputs" else None


def load_module3_result(execution_result_path, metrics_path=None,
                        artifact_base_dir="auto"):
    """Read the JSON file(s) and run `parse_module3_result`."""
    execution_result = sc.load_execution_result(execution_result_path)
    metrics = sc.load_execution_result(metrics_path) if metrics_path else None
    sources = [str(execution_result_path)] + ([str(metrics_path)] if metrics_path else [])
    if artifact_base_dir == "auto":
        artifact_base_dir = default_artifact_base(execution_result_path)
    return parse_module3_result(execution_result, metrics, sources=sources,
                                artifact_base_dir=artifact_base_dir)


def find_module3_files(outputs_dir="outputs", job_id=None):
    """
    Locate Module 3's files in the expected layout:

        <outputs_dir>/execution_result.json
        <outputs_dir>/<job_id>/metrics.json   (None if absent)

    job_id defaults to the job_id inside execution_result.json. Returns
    (execution_result_path, metrics_path_or_None).
    """
    outputs_dir = Path(outputs_dir)
    execution_path = outputs_dir / "execution_result.json"
    if not execution_path.is_file():
        raise FileNotFoundError(f"Module 3 ExecutionResult not found: {execution_path}")
    if job_id is None:
        data = sc.load_execution_result(execution_path)
        job_id = _optional_str(_pick(data, ID_KEYS["job_id"], "execution_result")
                               if isinstance(data, dict) else _MISSING,
                               "execution_result.job_id")
    if job_id is None:
        return execution_path, None
    metrics_path = outputs_dir / job_id / "metrics.json"
    return execution_path, (metrics_path if metrics_path.is_file() else None)


def run_module3_checks(execution_result, metrics=None, **settings):
    """
    Adapter + the existing statistical checks. Returns the normal
    `stats_checks.run_checks` report with the "module3" block attached, so
    `report.build_critic_report` can consume it unchanged.
    """
    internal = parse_module3_result(execution_result, metrics)
    stats_report = sc.run_checks(internal, **settings)
    stats_report["module3"] = internal["module3"]
    return stats_report


def build_module3_critic_report(execution_result, metrics=None,
                                generated_at=None, **settings):
    """
    Adapter + checks + Critic Report (report.build_critic_report).

    Module 3's job_id is passed to the report explicitly, so the report's
    job_id_source is "provided" (the existing schema value) rather than the
    temporary-schema label. paper_id and hypothesis_id are NOT fields of the
    Critic Report schema; they stay in stats_report["module3"], which this
    returns alongside the report: (critic_report, stats_report).
    """
    try:
        from critic import report as rp
    except ImportError:                 # run directly
        import report as rp
    stats_report = run_module3_checks(execution_result, metrics, **settings)
    critic_report = rp.build_critic_report(
        stats_report, job_id=stats_report["module3"]["job_id"],
        generated_at=generated_at)
    return critic_report, stats_report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Module 3 adapter: show what Module 4 reads "
                    "from Module 3's execution_result.json [+ metrics.json].")
    parser.add_argument("execution_result")
    parser.add_argument("metrics", nargs="?",
                        help="metrics.json (default: <folder>/<job_id>/metrics.json "
                             "next to execution_result.json, if it exists)")
    parser.add_argument("--no-metrics", action="store_true",
                        help="do not look for metrics.json automatically")
    parser.add_argument("--json", help="also write the parsed result here")
    args = parser.parse_args(argv)
    metrics_path, found = args.metrics, ""
    try:
        if metrics_path is None and not args.no_metrics:
            metrics_path = find_module3_files(Path(args.execution_result).parent)[1] \
                if Path(args.execution_result).name == "execution_result.json" else None
            found = " (found automatically)" if metrics_path else ""
        parsed = load_module3_result(args.execution_result, metrics_path)
    except (FileNotFoundError, SchemaError) as error:
        print(f"ERROR: {error}")
        return 1

    m3 = parsed["module3"]
    print(f"Module 3 adapter ({ADAPTER_VERSION}); input format: "
          f"{m3['input_format'] or 'not a verified format'}; verified against "
          f"real Module 3 files: {m3['verified_against_real_files']} "
          f"(IS_VERIFIED={IS_VERIFIED})")
    print(f"execution_result: {args.execution_result}")
    print(f"metrics file    : {metrics_path or '(none)'}{found}")
    print(f"job_id={m3['job_id']}  paper_id={m3['paper_id']}  "
          f"hypothesis_id={m3['hypothesis_id']}  status={m3['status']}")
    print(f"runs={m3['num_runs']} (completed {m3['num_completed_runs']}, failed "
          f"{m3['num_failed_runs']}, timeout {m3['num_timeout_runs']}) from "
          f"{m3['runs_source']}  seeds={m3['seeds']}  "
          f"sample_size_per_run={m3['sample_size_per_run']}  "
          f"std={m3['std_convention']}")
    for name, summary in m3["metric_summary"].items():
        print(f"  {name:<12} mean={summary['mean']}  std={summary['std']}  "
              f"runs={[r['value'] for r in summary['run_values']]}")
    for item in m3["artifact_paths"]:
        state = {True: "found", False: "NOT ACCESSIBLE", None: "not accessed"}[item["accessible"]]
        print(f"  artifact [{item['source']}] {state:<14} {item['path']}")
    for note in m3["notes"]:
        print(f"NOTE: {note}")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        print(f"Written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
