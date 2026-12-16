"""
Module 4 - Orchestrator: one entry point for the whole module.

Runs the four Module 4 stages and combines their outputs into ONE JSON file
(`module4_output.json`) plus a Module 5 hand-off file (`module5_handoff.json`):

    PDF ------------+--> 1. pdf_parser.parse_pdf()          text + text tables
                    |
                    +--> 2. figure_extractor.extract_all()  images, figure crops,
                                  |                          table triage
                                  v
                         3. vlm_client.analyze_figures()     mock | real | off
    ExecutionResult -->  4. critic_agent.CriticAgent.review() statistics + report
                                  |
                                  v
            module4_output.json  +  module5_handoff.json

Architecture rules (enforced by tests):
  * pdf_parser and figure_extractor never import each other; this file calls
    each one independently and combines their results.
  * The critic agent knows nothing about PDFs; the PDF stages know nothing
    about statistics. Only this orchestrator imports all of them.
  * No stage is allowed to stop another: every stage reports its own status
    ("completed" | "failed" | "skipped" | "not_requested") and errors.
  * Nothing is invented. Unavailable values are null. Mock VLM output is
    labelled `is_mock: true` and is NEVER copied into a figure description.

Statistical input: Module 3's execution_result.json (+ <job_id>/metrics.json
via --metrics), read by critic/module3_adapter.py and verified for SUCCESSFUL
output of format module3-ml-metrics-v2 only (see that file's IS_VERIFIED), or
Module 4's temporary test schema (`module4-temporary-test-schema-v0`).
The output formats below are Module 4's PROVISIONAL formats
(`module4-output-v0`, `module4-to-module5-v0`).

Command line:

    python src/module4_orchestrator.py --pdf paper.pdf \
        --execution-result result.json --out-dir module4_output --vlm mock
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any, Callable

from critic.critic_agent import CriticAgent
from multimodal import figure_extractor, pdf_parser, vlm_client

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OUTPUT_VERSION = "module4-output-v0"
HANDOFF_VERSION = "module4-to-module5-v0"
ORCHESTRATOR_VERSION = "module4-orchestrator-v0"

OUTPUT_FILE_NAME = "module4_output.json"
HANDOFF_FILE_NAME = "module5_handoff.json"

# Stage statuses.
COMPLETED = "completed"          # the stage ran
FAILED = "failed"                # the stage could not do its job
SKIPPED = "skipped"              # requested, but a precondition was missing
NOT_REQUESTED = "not_requested"  # no input for it / switched off

STAGES = ("pdf_parsing", "figure_extraction", "figure_analysis",
          "statistical_critic")
VLM_MODES = ("mock", "real", "off")

INPUT_SCHEMA_NOTE = (
    "The statistical input uses Module 4's TEMPORARY test schema "
    "'module4-temporary-test-schema-v0'. Module 3's ExecutionResult schema "
    "has not been confirmed, so no compatibility with it is claimed.")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stage(status: str, message: str, errors: list | None = None,
           log: list[str] | None = None) -> dict[str, Any]:
    return {"status": status, "message": message, "errors": errors or [],
            "log": log or []}


def _error(stage: str, error: BaseException, with_traceback: bool = False) -> dict:
    record = {"stage": stage, "type": type(error).__name__, "message": str(error)}
    if with_traceback:
        record["traceback"] = traceback.format_exc()
    return record


def _quietly(function: Callable, *args, **kwargs) -> tuple[Any, list[str]]:
    """Run `function`, capturing its console prints as a list of log lines."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = function(*args, **kwargs)
    lines = [line.strip() for line in buffer.getvalue().splitlines() if line.strip()]
    return result, lines


def _relative(path: str | None, base: Path) -> str | None:
    """Path relative to the output folder (POSIX style), so the output is portable."""
    if not path:
        return path
    try:
        return Path(path).resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


# ---------------------------------------------------------------------------
# Shareable paths: no user names or machine folders in module4_output.json
# ---------------------------------------------------------------------------
#
# Absolute paths reach the output from the caller (output_dir, input paths),
# from the critic's artifact check (checked_as) and from Module 3 itself (its
# metrics.json lists artifacts as absolute paths on Module 3's machine). All
# of them are rewritten with string operations only - no path is opened or
# resolved, so no external location is accessed:
#   * inside the current working directory -> relative to it ("outputs/...");
#   * elsewhere -> "<redacted>/" + the part from the last "outputs" folder on
#     (Module 3's output layout), or else just the file name.
# Nothing is invented: the kept part is always a suffix of the real path.
# In any other text (error messages, notes) only the working-directory prefix
# and the user-name folder of home paths are removed, case-insensitively;
# other absolute paths there (e.g. E:\data\paper.pdf) are kept as written.
# The paper text (document) is never rewritten.

REDACTED = "<redacted>"
_WINDOWS_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")
_WINDOWS_HOME = re.compile(r"(?i)(\b[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+)"
                           r"([^\\/\s'\"<>]+)")
_POSIX_HOME = re.compile(r"(?i)(/(?:home|Users)/)([^/\s'\"<>]+)")


def _is_absolute_path(path: str) -> bool:
    return bool(_WINDOWS_ABSOLUTE.match(path)) or path.startswith("/")


def _shareable_path(path: Any) -> Any:
    """An absolute path made safe to share; other values are returned as they are."""
    if not isinstance(path, str) or not _is_absolute_path(path):
        return path
    pure: PurePath = (PureWindowsPath(path) if _WINDOWS_ABSOLUTE.match(path)
                      else PurePosixPath(path))
    try:
        if type(pure) is type(PurePath(Path.cwd())):
            return pure.relative_to(PurePath(Path.cwd())).as_posix()
    except ValueError:
        pass
    parts = [p for p in pure.parts[1:] if p]
    lowered = [p.lower() for p in parts]
    if "outputs" in lowered:
        start = len(lowered) - 1 - lowered[::-1].index("outputs")
        return "/".join([REDACTED] + parts[start:])
    return f"{REDACTED}/{pure.name}" if pure.name else REDACTED


def _working_directory_prefix() -> re.Pattern:
    """The working directory followed by a separator: any letter case, either slash."""
    cwd = str(Path.cwd())
    parts = [re.escape(part) for part in re.split(r"[\\/]+", cwd) if part]
    lead = "/" if cwd.startswith("/") else ""
    if len(parts) < (1 if lead else 2):      # a bare root ("/", "C:\") is never stripped
        return re.compile(r"(?!)")
    return re.compile(lead + r"[\\/]+".join(parts) + r"[\\/]+", re.IGNORECASE)


def _shareable_text(text: str) -> str:
    """
    Inside free text (error messages, notes): remove the working-directory
    prefix and replace the user-name folder of home paths (C:\\Users\\<name>,
    /home/<name>, /Users/<name>) with "<redacted>" - all case-insensitively.
    Other absolute paths in free text (e.g. E:\\data\\paper.pdf) are kept.
    """
    text = _working_directory_prefix().sub("", text)
    text = _WINDOWS_HOME.sub(lambda m: m.group(1) + REDACTED, text)
    return _POSIX_HOME.sub(lambda m: m.group(1) + REDACTED, text)


def _shareable_strings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _shareable_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shareable_strings(v) for v in value]
    if isinstance(value, str):
        return _shareable_text(value)
    return value


def _make_shareable(output: dict) -> dict:
    """Rewrite the known path fields, then clean paths inside any other text."""
    output["output_dir"] = _shareable_path(output["output_dir"])
    inputs = output["inputs"]
    inputs["pdf_path"] = _shareable_path(inputs["pdf_path"])
    inputs["execution_result_source"] = _shareable_path(inputs["execution_result_source"])
    critic = output.get("critic")
    if critic:
        if isinstance(critic.get("source"), str):
            critic["source"] = " + ".join(_shareable_path(part)
                                          for part in critic["source"].split(" + "))
        module3 = critic.get("module3") or {}
        artifacts = module3.get("artifacts")
        if artifacts is not None:
            module3["artifacts"] = _map_strings(artifacts, _shareable_path)
        for record in module3.get("artifact_paths") or []:
            record["path"] = _shareable_path(record.get("path"))
            record["checked_as"] = _shareable_path(record.get("checked_as"))
    for key, value in output.items():                  # key order unchanged
        if key != "document":
            output[key] = _shareable_strings(value)
    return output


def _map_strings(value: Any, function: Callable) -> Any:
    if isinstance(value, dict):
        return {k: _map_strings(v, function) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_strings(v, function) for v in value]
    return function(value) if isinstance(value, str) else value


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def _run_pdf_parsing(pdf_path: Path | None, generated_at: str):
    if pdf_path is None:
        return None, _stage(NOT_REQUESTED, "No PDF was given.")
    try:
        parsed = pdf_parser.parse_pdf(pdf_path, generated_at=generated_at)
    except Exception as error:            # parse_pdf should never raise
        return None, _stage(FAILED, "Unexpected error while parsing the PDF.",
                            [_error("pdf_parsing", error, True)])
    if parsed["status"] == "error":
        return parsed, _stage(FAILED, "The PDF could not be read.", parsed["errors"])
    message = (f"{parsed['page_count']} page(s), {parsed['summary']['words']} "
               f"words, {len(parsed['tables'])} text table(s).")
    if parsed["status"] == "partial":
        message += " Table extraction failed; text is available."
    return parsed, _stage(COMPLETED, message, parsed["errors"])


def _run_figure_extraction(pdf_path: Path | None, out_dir: Path):
    if pdf_path is None:
        return None, _stage(NOT_REQUESTED, "No PDF was given.")
    try:
        result, log = _quietly(
            figure_extractor.extract_all, pdf_path,
            image_dir=out_dir / "figures" / "embedded",
            region_dir=out_dir / "figures" / "regions",
            review_dir=out_dir / "tables_requiring_ocr")
    except (FileNotFoundError, ValueError) as error:
        return None, _stage(FAILED, "The PDF could not be read for figures.",
                            [_error("figure_extraction", error)])
    except Exception as error:
        return None, _stage(FAILED, "Unexpected error during figure extraction.",
                            [_error("figure_extraction", error, True)])

    figures = _figures_block(result, out_dir)
    s = figures["summary"]
    return figures, _stage(
        COMPLETED,
        f"{s['embedded_image_placements']} embedded image placement(s), "
        f"{s['figure_crops']} figure crop(s), {s['table_captions']} table "
        f"caption(s) triaged.", log=log)


def _figures_block(result: dict, out_dir: Path) -> dict:
    """Copy extract_all() output, with portable paths and caption links."""
    images = copy.deepcopy(result["embedded_images"])
    regions = copy.deepcopy(result["figure_regions"])
    tables = copy.deepcopy(result["tables"])

    region_by_file = {r["file_name"]: r for r in regions if r["file_name"]}
    for image in images:
        # Associate an embedded image with the caption of the figure it is part
        # of (only when the cross-link in extract_all found one).
        region = region_by_file.get(image.get("fragment_of"))
        image["associated_figure"] = region["label"] if region else None
        image["associated_caption"] = region["caption"] if region else None
        image["file_path"] = _relative(image["file_path"], out_dir)
    for record in regions + tables:
        record["file_path"] = _relative(record["file_path"], out_dir)

    return {
        "embedded_images": images,
        "figure_regions": regions,
        "tables": tables,
        "summary": {
            "embedded_image_placements": len(images),
            "unique_embedded_images": sum(i["duplicate_of"] is None for i in images),
            "figure_captions": len(regions),
            "figure_crops": sum(r["file_name"] is not None for r in regions),
            "figures_not_located": sum(r["region_confidence"] == "not_located"
                                       for r in regions),
            "table_captions": len(tables),
            "text_based_tables": sum(t["status"] == "text_based" for t in tables),
            "image_based_tables_requiring_ocr": sum(
                t["status"] == "image_based_requires_ocr" for t in tables),
            "unresolved_tables": sum(t["status"] == "unresolved_manual_review"
                                     for t in tables),
        },
    }


def _make_vlm_client(vlm_mode: str, model: str | None, base_url: str | None,
                     timeout: float):
    if vlm_mode == "mock":
        return vlm_client.MockVLMClient(model=model, base_url=base_url, timeout=timeout)
    return vlm_client.VLMClient(model=model, base_url=base_url, timeout=timeout)


def _run_figure_analysis(figures: dict | None, extraction_status: str,
                         out_dir: Path, vlm_mode: str, client,
                         model: str | None, base_url: str | None,
                         timeout: float):
    block = {"mode": vlm_mode, "is_mock": None, "model": None,
             "readiness": None, "results": []}
    if vlm_mode == "off":
        return block, _stage(NOT_REQUESTED, "Figure analysis switched off (--vlm off).")
    if extraction_status == NOT_REQUESTED:
        return block, _stage(NOT_REQUESTED, "No PDF was given, so there are "
                                            "no figures to analyse.")
    if figures is None:
        return block, _stage(SKIPPED, "No figures were extracted, so there is "
                                      "nothing to analyse.")

    client = client or _make_vlm_client(vlm_mode, model, base_url, timeout)
    block["is_mock"] = bool(client.is_mock)
    block["model"] = client.model
    block["readiness"] = client.check_ready()

    if not block["readiness"]["model_available"]:
        # Real model missing: report it, NEVER fall back to invented output.
        return block, _stage(
            SKIPPED, "The vision model is not available, so no figure was "
                     "analysed: " + block["readiness"]["message"])

    records = [dict(r, file_path=str(out_dir / r["file_path"]))
               if r["file_path"] else r for r in figures["figure_regions"]]
    for entry in vlm_client.analyze_figures(records, client=client):
        record, result = entry["record"], entry["result"] or {}
        block["results"].append({
            "label": record.get("label"),
            "page_number": record.get("page_number"),
            "figure_file": _relative(record.get("file_path"), out_dir),
            "caption": record.get("caption"),
            "status": entry["status"],
            "is_mock": entry["is_mock"],
            "source": result.get("source"),
            "model": result.get("model"),
            "disclaimer": result.get("disclaimer"),
            "analysis": result.get("analysis"),
            "missing_fields": result.get("missing_fields", []),
            "raw_response": result.get("raw_response"),
            "duration_seconds": result.get("duration_seconds"),
            "error": entry["error"],
        })

    errors = [{"stage": "figure_analysis", "type": "FigureAnalysisError",
               "message": f"{r['label']}: {r['error']}"}
              for r in block["results"] if r["status"] == "error"]
    analysed = sum(r["status"] in ("ok", "partial", "unstructured")
                   for r in block["results"])
    kind = "MOCK placeholder" if client.is_mock else f"model '{client.model}'"
    status = FAILED if errors and not analysed else COMPLETED
    return block, _stage(status, f"{analysed} of {len(block['results'])} figure "
                                 f"crop(s) analysed ({kind}).", errors)


def _run_critic(execution_result, job_id: str | None, settings: dict,
                generated_at: str, metrics=None):
    if execution_result is None:
        return None, _stage(NOT_REQUESTED, "No ExecutionResult was given.")
    try:
        agent = CriticAgent(**settings)
    except ValueError as error:
        return None, _stage(FAILED, "Invalid critic settings.",
                            [_error("statistical_critic", error)])
    result = agent.review(execution_result, job_id=job_id, generated_at=generated_at,
                          metrics=metrics)
    if result["outcome"] in ("invalid_input", "internal_error"):
        return result, _stage(FAILED, result["message"], result["errors"])
    return result, _stage(COMPLETED, f"Outcome '{result['outcome']}', verdict "
                                     f"{result['verdict']!r}.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_module4(pdf_path=None, execution_result=None, output_dir="module4_output",
                job_id: str | None = None, vlm_mode: str = "mock",
                paper_id: str | None = None, module3_metrics=None,
                vlm=None, vlm_model: str | None = None,
                ollama_url: str | None = None,
                vlm_timeout: float = vlm_client.DEFAULT_TIMEOUT_SECONDS,
                critic_settings: dict | None = None,
                generated_at: str | None = None, save: bool = True) -> dict:
    """
    Run every Module 4 stage and return the combined output dictionary.

    Parameters
    ----------
    pdf_path          research PDF (optional).
    execution_result  ExecutionResult: dict, or path to JSON (optional) -
                      Module 4's temporary test schema, or Module 3 output
                      (execution_result.json).
    module3_metrics   Module 3's <job_id>/metrics.json (dict or path),
                      only together with Module 3 output (optional).
    output_dir        where images, crops and the JSON files are written.
    job_id            job identifier; if None the critic's experiment_id is
                      used (and labelled), otherwise None - never invented.
    paper_id          paper identifier, kept separate from job_id. If None,
                      Module 3's paper_id is used when its input supplies
                      one, else the PDF file name; never job_id.
    vlm_mode          "mock" (default, no model needed, output labelled MOCK),
                      "real" (Ollama + LLaVA; skipped with a message if not
                      available) or "off".
    vlm               optional ready-made client (tests / custom setups).
    critic_settings   alpha, target_effect, target_power, min_sample.
    save              write module4_output.json and module5_handoff.json (v0).

    Absolute paths in the result (output folder, inputs, Module 3 artifact
    paths) are made shareable first: relative to the working directory, or
    "<redacted>/..." keeping only the real file part (see _shareable_path).

    Never raises for bad input: each stage reports its own status/errors.
    Raises ValueError only for an unknown `vlm_mode` (a programming mistake).
    """
    if vlm_mode not in VLM_MODES:
        raise ValueError(f"vlm_mode must be one of {VLM_MODES}, got {vlm_mode!r}.")
    generated_at = generated_at or _now()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = Path(pdf_path) if pdf_path is not None else None

    document, s_pdf = _run_pdf_parsing(pdf, generated_at)
    figures, s_fig = _run_figure_extraction(pdf, out_dir)
    analysis, s_vlm = _run_figure_analysis(figures, s_fig["status"], out_dir,
                                           vlm_mode, vlm, vlm_model,
                                           ollama_url, vlm_timeout)
    critic, s_critic = _run_critic(execution_result, job_id,
                                   critic_settings or {}, generated_at,
                                   metrics=module3_metrics)

    stages = {"pdf_parsing": s_pdf, "figure_extraction": s_fig,
              "figure_analysis": s_vlm, "statistical_critic": s_critic}

    if job_id:
        resolved_id, id_source = job_id, "provided"
    elif critic and critic.get("job_id"):
        resolved_id, id_source = critic["job_id"], critic["job_id_source"]
    else:
        resolved_id, id_source = None, None

    module3 = (critic or {}).get("module3")
    id_notes = []
    supplied_paper_id = module3["paper_id"] if module3 else None
    if paper_id and supplied_paper_id and paper_id != supplied_paper_id:
        id_notes.append(f"The paper_id given ({paper_id!r}) differs from the "
                        f"Module 3 paper_id ({supplied_paper_id!r}); the given "
                        "one is used.")
    if job_id and module3 and module3["job_id"] and job_id != module3["job_id"]:
        id_notes.append(f"The job_id given ({job_id!r}) differs from the "
                        f"Module 3 job_id ({module3['job_id']!r}); the given "
                        "one is used.")
    if paper_id or supplied_paper_id:
        resolved_paper, paper_source = paper_id or supplied_paper_id, "provided"
    elif pdf is not None:
        resolved_paper, paper_source = pdf.stem, "pdf_file_name"
    else:
        resolved_paper, paper_source = None, None

    if isinstance(execution_result, (str, Path)):
        exec_source = str(execution_result)
    elif execution_result is not None:
        exec_source = "in-memory object"
    else:
        exec_source = None

    output = {
        "output_version": OUTPUT_VERSION,
        "orchestrator_version": ORCHESTRATOR_VERSION,
        "is_provisional": True,
        "job_id": resolved_id,
        "job_id_source": id_source,
        "paper_id": resolved_paper,
        "paper_id_source": paper_source,
        "generated_at": generated_at,
        "output_dir": out_dir.as_posix(),   # as given (made shareable below); file paths are relative to it
        "inputs": {"pdf_path": str(pdf) if pdf else None,
                   "paper_id": paper_id or None,
                   "execution_result_source": exec_source,
                   "vlm_mode": vlm_mode},
        "overall_status": _overall_status(stages),
        "stages": stages,
        "document": document,
        "figures": figures,
        "figure_analysis": analysis,
        "critic": critic,
        "integration": {
            "module3_input": _module3_input_status(critic),
            "module5_handoff_file": HANDOFF_FILE_NAME,
            "module5_handoff_version": HANDOFF_VERSION,
        },
        "notes": _notes(analysis, critic) + id_notes,
    }
    _make_shareable(output)   # no user names / machine folders in the shared file
    if save:
        save_json(output, out_dir / OUTPUT_FILE_NAME)
        save_json(build_module5_handoff(output), out_dir / HANDOFF_FILE_NAME)
    return output


def _overall_status(stages: dict) -> str:
    requested = [s["status"] for s in stages.values() if s["status"] != NOT_REQUESTED]
    if not requested:
        return "nothing_requested"
    if all(status == COMPLETED for status in requested):
        return "completed"
    if any(status == COMPLETED for status in requested):
        return "completed_with_errors"
    return "failed"


def _module3_input_status(critic: dict | None) -> str:
    module3 = (critic or {}).get("module3")
    if module3 is None:
        return ("temporary test schema in use; Module 3 output is read by "
                "critic/module3_adapter.py when given")
    scope = module3.get("verification_scope") or {}
    reason = scope.get("outside_scope_reason")
    return (f"Module 3 output read by critic/module3_adapter.py (format "
            f"{module3['input_format'] or 'not recognised'}; verified against "
            f"real Module 3 files: {module3['verified_against_real_files']}"
            + ("; scope: successful output only)" if reason is None
               else f"; outside the verified scope: {reason})"))


def _notes(analysis: dict, critic: dict | None) -> list[str]:
    notes = ["PROVISIONAL output format (module4-output-v0); field names may "
             "change once Module 3 and Module 5 contracts are final."]
    if critic is not None and critic.get("module3") is None:
        notes.append(INPUT_SCHEMA_NOTE)
    if analysis["is_mock"]:
        notes.append("Figure analysis ran in MOCK mode: no AI model looked at "
                     "the figures. Mock results are placeholders, labelled "
                     "is_mock=true, and must not be used as findings.")
    notes.append("Figure crops are best-effort regions (see region_confidence); "
                 "image-based tables are flagged for OCR, not read.")
    return notes


# ---------------------------------------------------------------------------
# Module 5 hand-off
# ---------------------------------------------------------------------------

def _boxes_match(a, b, tolerance: float = 3.0) -> bool:
    return (a is not None and b is not None
            and all(abs(x - y) <= tolerance for x, y in zip(a, b)))


def _statistical_evaluation(critic: dict | None) -> dict:
    block = {
        "available": False, "outcome": None, "verdict": None,
        "explanation": None, "test_name": None, "p_value": None,
        "confidence_interval": None,
        "selection_rule": ("test_name, p_value and confidence_interval are "
                           "filled only when the review has exactly one "
                           "result; otherwise they are null and every result "
                           "is listed in 'entries'. p_value is the REPORTED "
                           "value; the recomputed one is in 'entries'."),
        "is_temporary_input_schema": None, "entries": [],
    }
    if critic is None:
        block["explanation"] = "No ExecutionResult was reviewed."
        return block

    block.update(outcome=critic["outcome"], verdict=critic["verdict"],
                 explanation=critic["message"],
                 is_temporary_input_schema=critic["is_temporary_schema"])
    report = critic.get("critic_report")
    if report is None:
        return block

    block["available"] = True
    for entry in report["entries"]:
        p, ci, es = entry["p_value"], entry["confidence_interval"], entry["effect_size"]
        block["entries"].append({
            "name": entry["name"],
            "kind": entry["kind"],
            "test_name": entry["test_name"],
            "p_value_reported": p["reported"] if p else None,
            "p_value_operator": p["operator"] if p else None,
            "p_value_recomputed": p["recomputed"] if p else None,
            "confidence_interval": ([ci["lower"], ci["upper"]]
                                    if ci and ci["lower"] is not None
                                    and ci["upper"] is not None else None),
            "confidence_level": ci["level"] if ci else None,
            "estimate": ci["estimate"] if ci else None,
            "effect_size": es["value"] if es else None,
            "effect_size_measure": es["measure"] if es else None,
            "verdict": entry["verdict"],
            "explanation": entry["explanation"],
        })
    if len(block["entries"]) == 1:
        only = block["entries"][0]
        block.update(test_name=only["test_name"], p_value=only["p_value_reported"],
                     confidence_interval=only["confidence_interval"])
    return block


def build_module5_handoff(output: dict) -> dict:
    """
    Convert a Module 4 output into the shape Module 5 reads.

    Module 5's reader (branch feature/synthesis-dashboard, `module 5/
    read_input.py`) uses: paper_id, extracted_content.{text, images, tables}
    and statistical_evaluation.{test_name, p_value, confidence_interval,
    verdict}. Those keys are kept with the same meaning; extra keys add
    provenance. Unavailable values are null, never placeholders.
    """
    document, figures = output["document"], output["figures"]
    analysis = output["figure_analysis"]
    pdf_ok = document is not None and document["status"] != "error"

    analysis_by_file = {r["figure_file"]: r for r in analysis["results"]}
    images = []
    if figures is not None:
        for region in figures["figure_regions"]:
            if not region["file_path"]:
                continue
            vlm = analysis_by_file.get(region["file_path"])
            # Only REAL model output may become a description; mock never does.
            real = (vlm is not None and not vlm["is_mock"]
                    and vlm["status"] in ("ok", "partial")
                    and vlm["analysis"] and vlm["analysis"].get("figure_summary"))
            images.append({
                "image_id": Path(region["file_path"]).stem,
                "file_path": region["file_path"],
                "kind": "figure_region",
                "page_number": region["page_number"],
                "label": region["label"],
                "caption": region["caption"],
                "description": vlm["analysis"]["figure_summary"] if real else None,
                "description_source": f"vlm:{vlm['model']}" if real else None,
                "region_confidence": region["region_confidence"],
            })
        image_tables = [t for t in figures["tables"]
                        if t["status"] == "image_based_requires_ocr"]
        for image in figures["embedded_images"]:
            if image["duplicate_of"] or image["classification"] != "standalone_image":
                continue        # duplicates and fragments are inside a figure crop
            # An image that IS an image-based table gets that table's caption.
            table = next((t for t in image_tables
                          if t["page_number"] == image["page_number"]
                          and _boxes_match(t["bbox"], image["bbox"])), None)
            images.append({
                "image_id": Path(image["file_name"]).stem,
                "file_path": image["file_path"],
                "kind": "embedded_image",
                "page_number": image["page_number"],
                "label": table["label"] if table else None,
                "caption": table["caption"] if table else None,
                "description": None,
                "description_source": None, "region_confidence": None,
            })

    triage = figures["tables"] if figures is not None else []
    tables = []
    if pdf_ok:
        for table in document["tables"]:
            match = next((t for t in triage if t["status"] == "text_based"
                          and t["page_number"] == table["page_number"]
                          and _boxes_match(t["bbox"], table["bbox"])), None)
            tables.append({
                "table_id": f"page{table['page_number']:02d}_table{table['table_index'] + 1}",
                "page_number": table["page_number"],
                "caption": match["caption"] if match else None,
                "data": table["rows"],
                "source": "pdf_parser (text-based)",
            })
    review = [{"table_id": f"page{t['page_number']:02d}_{t['label'].replace(' ', '').lower()}",
               "page_number": t["page_number"], "caption": t["caption"],
               "status": t["status"], "file_path": t["file_path"]}
              for t in triage if t["status"] != "text_based"]

    paper_id, paper_id_source = output["paper_id"], output["paper_id_source"]
    return {
        "handoff_version": HANDOFF_VERSION,
        "is_provisional": True,
        "source_output": OUTPUT_FILE_NAME,
        "generated_at": output["generated_at"],
        "job_id": output["job_id"],
        "paper_id": paper_id,
        "paper_id_source": paper_id_source,
        "extracted_content": {
            "available": pdf_ok,
            "text": ("\n\n".join(p["text"] for p in document["pages"])
                     if pdf_ok else None),
            "page_count": document["page_count"] if pdf_ok else None,
            "pages": ([{"page_number": p["page_number"], "text": p["text"]}
                       for p in document["pages"]] if pdf_ok else []),
            "images": images,
            "tables": tables,
            "tables_requiring_review": review,
        },
        "figure_analysis": {
            "mode": analysis["mode"],
            "is_mock": analysis["is_mock"],
            "analysed": sum(r["status"] in ("ok", "partial", "unstructured")
                            for r in analysis["results"]),
        },
        "statistical_evaluation": _statistical_evaluation(output["critic"]),
        "processing_status": {name: stage["status"]
                              for name, stage in output["stages"].items()},
        "overall_status": output["overall_status"],
        "notes": output["notes"],
    }


def save_json(data: dict, path) -> Path:
    """Write `data` as UTF-8 JSON (folders created). Returns the Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _ascii(text: str) -> str:
    return text.encode("ascii", "replace").decode("ascii")


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when every requested stage completed, 1 otherwise."""
    parser = argparse.ArgumentParser(
        description="Run Module 4 (PDF ingestion, figure analysis, "
                    "statistical critic) and write combined JSON output.")
    parser.add_argument("--pdf", default=None, help="research PDF")
    parser.add_argument("--execution-result", default=None,
                        help="ExecutionResult JSON: temporary test schema, or "
                             "Module 3's execution_result.json")
    parser.add_argument("--metrics", default=None,
                        help="Module 3's <job_id>/metrics.json (with Module 3 "
                             "output only)")
    parser.add_argument("--out-dir", default="module4_output",
                        help="output folder (default: module4_output)")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--paper-id", default=None,
                        help="paper identifier, kept separate from --job-id")
    parser.add_argument("--vlm", choices=VLM_MODES, default="mock",
                        help="figure analysis: mock (default), real (Ollama), off")
    parser.add_argument("--model", default=None, help="Ollama vision model")
    parser.add_argument("--ollama-url", default=None, help="Ollama server URL")
    args = parser.parse_args(argv)

    if args.pdf is None and args.execution_result is None:
        parser.error("give --pdf and/or --execution-result")

    output = run_module4(args.pdf, args.execution_result, args.out_dir,
                         job_id=args.job_id, paper_id=args.paper_id,
                         module3_metrics=args.metrics,
                         vlm_mode=args.vlm,
                         vlm_model=args.model, ollama_url=args.ollama_url)

    print(f"Module 4 - overall status: {output['overall_status']}")
    for name, stage in output["stages"].items():
        print(f"  {name:<19} {stage['status']:<14} {_ascii(stage['message'])[:110]}")
        for error in stage["errors"]:
            print(f"      ! {_ascii(error['message'])[:140]}")
    if output["figure_analysis"]["is_mock"]:
        print("  NOTE: figure analysis is MOCK output - not AI analysis.")
    out_dir = Path(args.out_dir)
    print(f"Output : {out_dir / OUTPUT_FILE_NAME}")
    print(f"Module 5 hand-off: {out_dir / HANDOFF_FILE_NAME}")
    return 0 if output["overall_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
