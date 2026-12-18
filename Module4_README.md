# Module 4 – Multimodal Ingestion and Statistical Critic

> **Status: integrated with Module 3's real output for one job.** Module 4
> reads Module 3's real `execution_result.json` and `<job_id>/metrics.json`
> (format `module3-ml-metrics-v2`, checked against job `j-005`), as well as
> its own temporary test schema. Timed-out Module 3 jobs, comparison data
> and Module 1's final contract are still pending (see
> [Module 3 integration status](#module-3-integration-status)). All output
> formats are labelled **provisional** (`*-v0`).

### Status at a glance

| Area | Status |
|---|---|
| PDF text, text tables, metadata (`pdf_parser`) | **Done and tested**: synthetic PDFs, plus the sample paper when it is present |
| Corrupted, truncated, empty, encrypted and non-PDF input | **Done and tested**: reported as errors, never raised by `parse_pdf` or the orchestrator |
| Figure crops, embedded images, caption linking, table triage | **Done and tested**. Captions and page numbers were checked against the sample paper |
| Figure analysis, mock mode | **Done and tested**. Output is labelled MOCK and never used as a description |
| Figure analysis, real Ollama/LLaVA | **Implemented, not tested with a real model.** Tested only against a fake HTTP server, and no Ollama server was reachable on the development machine |
| Statistical checks, Critic Report, Critic Agent | **Done and tested** on Module 4's temporary test schema and on Module 3's real `j-005` files |
| Orchestrator and Module 5 hand-off | **Done and tested**. Formats are provisional (`*-v0`) |
| Module 3 input (`critic/module3_adapter.py`) | **Verified and wired in** for format `module3-ml-metrics-v2` (real files of job `j-005`). Used by `CriticAgent` and the orchestrator |
| Module 3 timeouts, comparison metadata, raw-data tests | **Pending**: only a *proposed* timeout shape exists, and `comparison_metadata` is empty (see §10) |

## 1. Purpose

Module 4 turns research material into structured, checkable evidence:

1. **Multimodal ingestion.** Extracts page text, text-based tables, embedded
   images and figure crops from a research PDF. It also triages tables that
   are only pictures.
2. **Figure analysis.** Describes figures with a vision-language model
   (LLaVA via Ollama). A clearly labelled **mock mode** works without a model.
3. **Statistical critic.** Re-checks reported statistics (p-values, degrees
   of freedom, confidence intervals, effect sizes, sample size and power)
   with SciPy and statsmodels, then writes a structured **Critic Report**.
4. **Hand-off.** One combined JSON output, plus a file in the shape Module 5
   reads.

Ground rules that apply everywhere:

- **Nothing is invented.** Missing values are `null` and listed as unavailable.
- **Mock output is never presented as AI output.**
- **No verdict is given unless a statistical review actually ran.**

## 2. Architecture and workflow

```
                        ┌───────────────────────── src/module4_orchestrator.py ─────────────────────────┐
 research PDF ──────────┼─▶ 1. multimodal/pdf_parser.parse_pdf()        text per page + text tables     │
                        │                                                                               │
                        ├─▶ 2. multimodal/figure_extractor.extract_all() embedded images, figure crops, │
                        │          │                                     table triage (text/image/?)    │
                        │          ▼                                                                    │
                        │   3. multimodal/vlm_client.analyze_figures()   mock | real (Ollama) | off     │
                        │                                                                               │
 ExecutionResult ───────┼─▶ 4. critic/critic_agent.CriticAgent.review()                                 │
 (temporary schema)     │          ├─ stats_checks.parse_execution_result()  ← the ONLY schema adapter  │
                        │          ├─ stats_checks.run_checks()              SciPy / statsmodels        │
                        │          └─ report.build_critic_report()           verdict + explanation      │
                        └──────────────────────────────┬────────────────────────────────────────────────┘
                                                       ▼
                          module4_output.json   +   module5_handoff.json
```

**Module boundaries** (each one is enforced by a test):

- `pdf_parser.py` and `figure_extractor.py` never import each other. The
  orchestrator calls each one independently and combines their results.
- The critic package (`stats_checks`, `report`, `critic_agent`) imports
  nothing from `multimodal/`. The ingestion modules import nothing from
  `critic/`.
- No module imports the orchestrator, so there are no circular imports.
- No stage can stop another. Each stage reports `completed`, `failed`,
  `skipped` or `not_requested`, with its own errors.

## 3. Folder structure

```
Module4_README.md                 this file
requirements-module4.txt          Module 4 runtime dependencies
src/
  module4_orchestrator.py         runs all stages, writes combined + Module 5 output
  schema_validator.py             small JSON Schema validator (no dependency)
  multimodal/
    pdf_parser.py                 text + text-based tables (+ structured JSON)
    figure_extractor.py           embedded images, figure crops, table triage
    vlm_client.py                 Ollama/LLaVA client + MockVLMClient
  critic/
    stats_checks.py               input adapter + statistical checks
    module3_adapter.py            Module 3 adapter (verified for module3-ml-metrics-v2)
    report.py                     Critic Report generation
    critic_agent.py               Critic Agent (coordinates checks + report)
    schemas/
      module4_critic_report_schema.json   Critic Report schema (provisional)
      module4_sample_critic_report.json   sample report (validated by tests)
  schemas/
    module4_output_schema.json    combined output schema (provisional)
    module4_sample_output.json    sample module4_output.json
    module5_handoff_schema.json   Module 4 → Module 5 hand-off schema
    module5_sample_handoff.json   sample module5_handoff.json
tests/
  pdf_fixtures.py                 builds small synthetic PDFs for tests
  generate_module4_samples.py     regenerates the two src/schemas samples
  fixtures/mock_execution_results/  mock temporary-schema inputs (+ README)
  fixtures/module3_actual/          REAL Module 3 output of job j-005, unchanged (+ README)
  fixtures/module3_provisional/     SYNTHETIC Module 3-style inputs (+ README)
  fixtures/module3_draft_contract/  draft-contract example, copied verbatim (+ README)
  test_*.py                       unittest suites (see §8)
sample_pdfs/                      local sample papers – NOT in Git (.gitignore)
```

## 4. Responsibilities of every source file

| File | Responsibility |
|---|---|
| `multimodal/pdf_parser.py` | `extract_text_from_pdf` returns one record per page, numbered from 1. `extract_tables_from_pdf` reads **text-based** tables with PyMuPDF's table finder; cells are read from the word list, so decimals such as `0.91` are not corrupted. `parse_pdf` combines text, tables and metadata into one predictable JSON dict and **never raises**: errors go in `status` and `errors`. `save_parsed_pdf` writes that dict to a file. |
| `multimodal/figure_extractor.py` | `extract_embedded_images` writes raw bitmaps, keeping one record per placement; byte-identical repeats are written once and marked `duplicate_of`, and tiny images are skipped. `extract_figure_regions` renders crops anchored on `Figure N:` captions, so vector charts are captured too; each crop records `region_confidence` (`detected`, `uncertain` or `not_located`). `detect_tables` triages every `Table N:` caption as **text-based** (read by `pdf_parser`), **image-based** (crop saved for OCR or manual review) or **unresolved** (needs manual review). `extract_all` runs all three passes and links image fragments to their figure. |
| `multimodal/vlm_client.py` | `validate_image` checks the extension, size and real PNG/JPEG signature. `VLMClient` talks to Ollama's REST API using the standard library only. `MockVLMClient` needs no server or model, and its output is labelled `is_mock`, `source: "mock"`, a disclaimer and a `[MOCK]` prefix. `analyze_figures` runs a batch where one failure never stops the rest. Results use eight structured fields; a field the model did not give is `None`. |
| `critic/stats_checks.py` | `parse_execution_result` is the **only** code that knows the input schema. `run_checks` recomputes p-values from t, z, F or χ² statistics (allowing for rounding and `<` / `>`), checks df against n, checks that confidence intervals contain their estimate, flags impossible values, issues small-sample warnings, runs power analysis for a target effect, and derives Cohen's d / d_z from t. Checks that cannot run are marked `skipped`. |
| `critic/module3_adapter.py` | **Provisional, unverified.** `parse_module3_result` maps Module 3's `execution_result.json` (+ optional `<job_id>/metrics.json`) to the same internal format as `parse_execution_result`, and keeps every supplied field under `module3`: `job_id`, `paper_id`, `hypothesis_id`, runs (run id, seed, status, sample size, metric values, artifacts), reported means and standard deviations, artifacts, comparison metadata and unknown fields. Contradictions between the two files raise `SchemaError`; inconsistencies (mean or std not matching the run values, repeated seeds, failed runs) are listed in `module3.notes`. Not used by the critic agent or orchestrator yet. |
| `critic/report.py` | Builds the Critic Report: one entry per metric or comparison, verdicts `issues_found`, `concerns`, `no_issues_detected`, `inconclusive` or `incomplete` (never "valid" or "significant"), plus `unavailable_fields`, `not_checked` and caveat notes. |
| `critic/critic_agent.py` | The single entry point for a review. Its outcomes are `reviewed`, `experiment_failed` (metrics not reviewed), `invalid_input` and `internal_error`. `verdict` is set **only** when the outcome is `reviewed`. The input is never modified. |
| `module4_orchestrator.py` | `run_module4()` runs all four stages, captures extractor logs, makes file paths relative to the output folder, links captions, and writes `module4_output.json` and `module5_handoff.json`. `build_module5_handoff()` converts the combined output into Module 5's shape. |
| `schema_validator.py` | Validates JSON against the provisional schemas without the `jsonschema` package. It **refuses** any keyword it does not implement, so a schema is never silently half-checked. |

## 5. Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/macOS:  source .venv/bin/activate
python -m pip install -r requirements-module4.txt
```

| Package | Used by |
|---|---|
| `pymupdf` | `pdf_parser`, `figure_extractor` |
| `scipy` | `stats_checks` (p-value recomputation) |
| `statsmodels` | `stats_checks` (power analysis) |

Everything else is the Python standard library (Python 3.10+, tested on
3.12). `jsonschema` is **optional**; if it is installed, the tests also
cross-check the schemas with it. **Ollama and LLaVA are not installed
automatically** (see §6.3).

## 6. How to run each part

Run all commands from the project root.

### 6.1 PDF parsing

```bash
python src/multimodal/pdf_parser.py paper.pdf --out-dir out/      # writes out/extracted_text.json
python src/multimodal/pdf_parser.py                               # default: sample_pdfs/sample_paper1.pdf
```

The parser writes `extracted_text.json` (from `parse_pdf`), plus the legacy
`extracted_text.txt` and `extracted_tables.txt`. It exits with code 1 if the
PDF cannot be read.

```python
from multimodal.pdf_parser import parse_pdf          # with src/ on sys.path
doc = parse_pdf("paper.pdf")
doc["status"]            # "ok" | "partial" | "error"
doc["pages"][0]          # {"page_number": 1, "text": ..., "char_count", "word_count", "has_text"}
doc["tables"]            # text-based tables; doc["pages_without_text"] -> possible scans
```

### 6.2 Figure extraction

```bash
python src/multimodal/figure_extractor.py           # sample paper -> sample_pdfs/extracted_figures*/
```

```python
from multimodal.figure_extractor import extract_all
result = extract_all("paper.pdf", image_dir="out/img", region_dir="out/fig", review_dir="out/ocr")
```

### 6.3 Figure analysis (VLM)

**Mock mode** needs no model; this is the mode tested on the current hardware:

```bash
python src/multimodal/vlm_client.py figure.png --caption "Figure 2: ..." --mock
python src/multimodal/vlm_client.py figure.png --mock --scenario partial      # also: unstructured, empty, model_missing, connection_error
```

Every mock value starts with `[MOCK]` and every result has `is_mock: true`.
Mock output **is not an analysis of the figure.**

**Real mode (Ollama + LLaVA)** is documented but **not tested with a real
model in this project**. Only a fake HTTP server was used in the tests.

1. Install Ollama from https://ollama.com/download.
2. Pull a vision model: `ollama pull llava` (about 4–5 GB). A 7B model needs
   roughly 8 GB of RAM or VRAM to run comfortably, so on a 4 GB GPU with
   7.5 GB of system RAM it may be very slow or fail to load. A smaller
   vision model such as `moondream` (`--model moondream`) or a remote Ollama
   server (`--url http://HOST:11434` or `OLLAMA_HOST`) are alternatives.
3. Make sure Ollama is running (`ollama serve`; it is often started
   automatically).
4. Run without `--mock`:
   ```bash
   python src/multimodal/vlm_client.py figure.png --caption "Figure 2: ..."
   ```

Settings: `--model` or `VLM_MODEL` (default `llava`); `--url` or
`OLLAMA_HOST`; `VLM_MOCK=1` switches `create_client()` to mock mode. If the
server or model is missing, real mode **reports this and stops**. It never
falls back to invented output.

### 6.4 Statistical checks

```bash
python src/critic/stats_checks.py                         # built-in example
python src/critic/stats_checks.py my_result.json          # temporary-schema file
python src/critic/report.py my_result.json --job-id job-42 --json report.json
python src/critic/module3_adapter.py outputs/execution_result.json   # Module 3 output, see §10
```

**When statistics are computed.** A p-value is recomputed only from a
reported test statistic and its degrees of freedom. An effect size is derived
only from a t statistic with known group sizes, and is labelled as derived.
Power is computed only for t-test designs, for a target effect chosen in
advance. Confidence intervals are **checked**, never computed. Means of runs
are never turned into a hypothesis test. A result with nothing substantive to
check gets the verdict `inconclusive`, never `no_issues_detected`.

**Rounding.** A reported p-value is compared with the recomputed one within
the precision it was written with (`0.03` allows ±0.005). A reported p of
exactly `0` or `1` has lost its trailing zeros in JSON (`0.000` becomes `0`),
so 3 decimals are assumed. The check's details then contain
`precision_assumed: true`.

### 6.5 Critic Agent

```bash
python src/critic/critic_agent.py tests/fixtures/mock_execution_results/*.json --out-dir critic_out
python src/critic/critic_agent.py outputs/execution_result.json      # Module 3 output
```

The agent picks the adapter from the input: Module 3 output (a
`module3-ml-metrics-v2` `schema_version`, or a `job_id` with
`history`/`runs`/`metrics`) goes through `module3_adapter`, everything else
through the temporary schema. For Module 3 input the result has a `module3`
block (ids, runs, counts, notes) and Module 3's `job_id` is used as
`"provided"` when no `--job-id` is given. `review(..., metrics=...)` takes
`metrics.json` as a second file.

```python
from critic.critic_agent import CriticAgent
result = CriticAgent(alpha=0.05).review("result.json", job_id="job-42")
result["outcome"], result["verdict"], result["critic_report"]
```

The command exits with 0 when every input was processed (including issues
found and failed experiments), and with 1 for invalid input or an internal
error.

### 6.6 Orchestrator (everything at once)

```bash
python src/module4_orchestrator.py --pdf paper.pdf \
    --execution-result tests/fixtures/mock_execution_results/mock_completed_with_issues.json \
    --out-dir module4_output --vlm mock --job-id job-42
```

| Option | Meaning |
|---|---|
| `--pdf` / `--execution-result` | Give either one or both. A stage without input reports `not_requested`. |
| `--vlm mock\|real\|off` | Figure-analysis mode (default `mock`). |
| `--model`, `--ollama-url` | Real-mode model and server. |
| `--job-id` | Job identifier. Without it, the critic input's id is used and labelled. |
| `--metrics` | Module 3's `<job_id>/metrics.json`, read together with `--execution-result` (Module 3 output only). |
| `--paper-id` | Paper identifier. It is kept separate from `--job-id` and never derived from it. Without it, Module 3's `paper_id` is used, and without that, the PDF file name. |
| `--out-dir` | Output folder (default `module4_output/`, which is git-ignored). |

The command exits with 0 when every requested stage completed, and 1
otherwise. Python equivalent:

```python
from module4_orchestrator import run_module4
output = run_module4("paper.pdf", "result.json", "module4_output", vlm_mode="mock")
```

**Output folder layout:**

```
module4_output/
  module4_output.json         combined output (schema: src/schemas/module4_output_schema.json)
  module5_handoff.json        for Module 5, v0 (schema: src/schemas/module5_handoff_schema.json)
  module5_handoff_v1.json     v1 (agreed, pending integration testing), only if written by src/module5_handoff_v1.py (§11)
  figures/embedded/           raw embedded images
  figures/regions/            rendered figure crops
  tables_requiring_ocr/       crops of image-based tables (only if any)
```

All file paths inside both JSON files are **relative to this folder**.

**Shareable paths.** Before `module4_output.json` is saved (and returned),
paths are cleaned with string operations only, so no path is opened. The
exact guarantee:

- **Path fields** (`output_dir`, `inputs.pdf_path`,
  `inputs.execution_result_source`, the critic's `source`, Module 3's
  `artifacts` and `artifact_paths[].path` / `checked_as`): **every** absolute
  path is rewritten. Inside the working directory it becomes relative to it
  (`outputs/j-005/...`); otherwise it becomes `<redacted>/` followed by the
  real part from the last `outputs` folder on (Module 3's layout), or just
  the file name.
- **All other text** (error messages, notes, logs): only two things are
  removed, ignoring letter case and slash direction: the working-directory
  prefix, and the user-name folder of home paths (`C:\Users\<name>`,
  `/home/<name>`, `/Users/<name>` become `<redacted>`). **Other absolute
  paths in text are kept as written**, e.g. `PDF not found: E:\data\paper.pdf`.
  So the file is free of user names in home paths, not of every absolute path.
- **The paper text** (`document`) is never rewritten.

Nothing is invented: a kept part is always the end of the real path, and
the Module 3 input files are not changed.

## 7. JSON outputs and schemas

| Output | Schema | Sample |
|---|---|---|
| Critic Report | `src/critic/schemas/module4_critic_report_schema.json` | `module4_sample_critic_report.json` |
| Combined Module 4 output | `src/schemas/module4_output_schema.json` | `module4_sample_output.json` |
| Module 5 hand-off (v0) | `src/schemas/module5_handoff_schema.json` | `module5_sample_handoff.json` |
| Module 5 hand-off **v1** (agreed with Module 5, pending integration testing) | `src/schemas/module5_handoff_v1_schema.json` | generated by `src/module5_handoff_v1.py` (see §11) |

The samples are **real program output**, not hand-written:

- The Critic Report sample comes from the built-in example.
- The other two come from a synthetic 3-page PDF plus
  `mock_completed_clean.json`, run in mock VLM mode. Regenerate them with
  `python tests/generate_module4_samples.py`.

Tests fail if a sample drifts from what the code produces, or stops matching
its schema. To validate any file by hand:

```bash
python src/schema_validator.py src/schemas/module5_handoff_schema.json module4_output/module5_handoff.json
```

**Identifiers.** `job_id`, `paper_id` and `hypothesis_id` are separate
fields; none is ever derived from another. `paper_id` is chosen in this
order: `--paper-id` / `paper_id=`, then Module 3's `paper_id` (both
`paper_id_source: "provided"`), then the PDF file name (`"pdf_file_name"`),
else `null`. If the caller's `job_id` or `paper_id` differs from Module 3's,
the caller's value is used and the difference is written to `notes`.
`module4_output.json` has top-level `paper_id` and `paper_id_source`, and
records the caller's value in `inputs.paper_id`; `module5_handoff.json` has
the same two fields. `"provided"` is a new value of the hand-off contract,
added for Module 3 integration. The Critic Report schema has `job_id` only:
`paper_id` and `hypothesis_id` from Module 3 are kept in the `module3` block
of the critic result (`critic.module3` in `module4_output.json`, `null`
for other input).

**Required vs optional fields.** In all three schemas every documented key is
**required**: it is always present, and its value is `null` (or an empty
list) when unavailable. Nothing is optional in the "key may be missing"
sense. The only exceptions are an error record's `traceback`, which appears
only for unexpected internal errors, and the free-form `details` object of a
check result. Each schema's `description` fields explain when a value can be
`null`.

**Excerpt: a stage block from `module4_output.json`:**

```json
"stages": {
  "pdf_parsing":        {"status": "completed", "message": "3 page(s), 84 words, 1 text table(s).", "errors": [], "log": []},
  "figure_analysis":    {"status": "completed", "message": "1 of 1 figure crop(s) analysed (MOCK placeholder).", "errors": [], "log": []},
  "statistical_critic": {"status": "completed", "message": "Outcome 'reviewed', verdict 'no_issues_detected'.", "errors": [], "log": []}
}
```

**Excerpt: `module5_handoff.json`** (abbreviated):

```json
{
  "handoff_version": "module4-to-module5-v0",
  "is_provisional": true,
  "job_id": "job-sample-001",
  "paper_id": "example_paper",
  "extracted_content": {
    "available": true,
    "text": "This is ordinary body text ...",
    "page_count": 3,
    "images": [
      {"image_id": "page01_figure1", "file_path": "figures/regions/page01_figure1.png",
       "kind": "figure_region", "label": "Figure 1", "caption": "Figure 1: A vector bar chart.",
       "description": null, "description_source": null, "region_confidence": "detected"}
    ],
    "tables": [
      {"table_id": "page02_table1", "caption": "Table 1: Synthetic results.",
       "data": [["Model", "Accuracy", "F1"], ["Baseline", "0.82", "0.79"], ["Proposed", "0.91", "87.9%"]],
       "source": "pdf_parser (text-based)"}
    ],
    "tables_requiring_review": [
      {"table_id": "page03_table1", "status": "image_based_requires_ocr",
       "file_path": "tables_requiring_ocr/page03_table1_requires_ocr.png"}
    ]
  },
  "figure_analysis": {"mode": "mock", "is_mock": true, "analysed": 1},
  "statistical_evaluation": {
    "available": true, "outcome": "reviewed", "verdict": "no_issues_detected",
    "test_name": null, "p_value": null, "confidence_interval": null,
    "entries": [{"name": "accuracy", "confidence_interval": [0.87, 0.95], "verdict": "no_issues_detected", "...": "..."}]
  },
  "processing_status": {"pdf_parsing": "completed", "figure_extraction": "completed",
                        "figure_analysis": "completed", "statistical_critic": "completed"}
}
```

## 8. Running the tests

```bash
python -m unittest discover -s tests -v
```

The tests use only the standard-library `unittest`. They build synthetic
PDFs, write to temporary folders, and never need Ollama or a network.

| Suite | Covers |
|---|---|
| `test_pdf_parser.py` | Text per page, page numbering, exact text-table cells, invalid inputs, sample paper |
| `test_pdf_parser_structured.py` | `parse_pdf` JSON (valid, multi-page, blank pages, tables, partial failure); zero-byte, corrupted, **truncated**, encrypted, non-PDF and missing files; command line |
| `test_figure_extractor.py` | Embedded images and duplicates, vector figure crops, missing captions, table triage (text, image, unresolved), module independence, sample paper |
| `test_vlm_client.py` | Image validation, prompt, parsing, real HTTP path against a fake Ollama server, timeouts, every mock scenario |
| `test_stats_checks.py` | p-value recomputation (including reported p = 0 or 1), df, confidence intervals, value ranges, effect sizes, power, adapter strictness |
| `test_module3_adapter.py` | **Real files** (`fixtures/module3_actual/`, checked by SHA-256): every field recognised, ids kept apart, `history` authoritative and copies never counted twice, run records, counts, population-SD convention, `n` never set to the sample size, empty `comparison_metadata`, artifact accessibility, each file alone, command line; disagreements between copies refused; `CriticAgent` and orchestrator integration. **Proposal/contract tests** (`TestProposedTimeoutContract`, not actual-output validation): Module 3's proposed job- and run-level timeout and run failure, reported as outside the verified scope. **Synthetic** fixtures and the draft contract's example (kept separately labelled): failed and timed-out runs, plain lists never treated as runs, contradictions, notes, Critic Report schema |
| `test_report.py` | Report structure, verdict vocabulary, missing fields, effect-size safety, job id |
| `test_critic_agent.py` | All four outcomes, no verdict without review, input unchanged, mock fixtures, command line |
| `test_schemas.py` | The validator itself, every sample against its schema, no drift between samples and code, rejection of broken documents |
| `test_module5_handoff_v1.py` | v1 hand-off on the real j-005 files: exactly 9 fields, ids kept apart (non-empty `job_id` required), 3 runs with seeds and values, reported summary, verbatim execution record and CriticReport, no invented comparisons; `extracted_content` equal to v0's for the same `module4_output.json` (j-005: unavailable; generated test PDF: real content, mock never a description), other job / non-Module-4 input refused, unavailable content cannot be filled in; every verdict (null, inconclusive, issues_found, concerns, no_issues_detected, incomplete) passed through unchanged; run records exactly six fields for successful, failed and timed-out runs (run `error`/`artifacts`/`extra` left out, refused by the schema), failed job and timed-out job give a null `critic_report`, never `pending`; missing/contradicting ids, unsupported comparison data, writing and command line; v0 unchanged |
| `test_orchestrator.py` | Full run, every stage combination, invalid or truncated PDF, invalid input, failed experiment, `job_id` / `paper_id` handling, real mode with no or a fake server, Module 5 reader compatibility, architecture rules |

Tests marked "sample paper" run only when `sample_pdfs/sample_paper1.pdf`
exists locally. That file is not in Git, so on a fresh clone those classes
are skipped. One test (`TestCrossCheckWithJsonschema`) runs only if the
optional `jsonschema` package is installed.

## 9. Current limitations

- **The critic checks *reported* statistics.** It does not run tests on raw
  per-seed data. Module 3's `j-005` output has no comparison data
  (`comparison_metadata` is empty), so its verdict is `inconclusive`; no
  p-value, effect size or hypothesis test is produced (see §10).
- **Module 3 timeouts are handled from a *proposed* shape only.** No real
  timed-out Module 3 file has been seen.
- **Module 3 artifacts are not available here.** Their paths are kept as
  metadata only (absolute paths are never accessed); Module 3's `stdout` is
  kept but not parsed.
- **The VLM was tested in mock mode and against a fake HTTP server only.**
  The quality of real LLaVA descriptions has not been evaluated. LLaVA 7B may
  not run on 4 GB of VRAM and 7.5 GB of RAM.
- **Figure crops are best-effort.** They are anchored on `Figure N:`
  captions. A figure without a caption is still extracted as an embedded
  image (if it is a bitmap), but it gets no crop. Crop boundaries come from
  geometry only, with no computer-vision model.
- **Image-based tables are detected and saved, but not read.** No OCR is
  performed.
- PyMuPDF's table finder can merge complex multi-row headers into one cell.
- **Captions keep line-break hyphens** (for example "ex- pressed"). They are
  not rejoined automatically, because that could corrupt real hyphenated
  words.
- One-tailed p-values assume the statistic lies in the hypothesised
  direction. The input format has no field for the direction.
- The `overall` field of the raw `stats_checks` report (and its command
  line) says `pass` when only trivial checks passed. The Critic Report
  verdict, which is what the agent, the orchestrator and Module 5 use, says
  `inconclusive` in that case.
- **The Module 5 hand-off fills the top-level `test_name`, `p_value` and
  `confidence_interval` only when exactly one result was reviewed.** It does
  not pick a "first" result arbitrarily; every result is in `entries`.

## 10. Module 3 integration status

**Integrated for one real job.** Module 3's real `outputs/execution_result.json`
and `outputs/j-005/metrics.json` (metrics `schema_version`
`module3-ml-metrics-v2`) were received on 2026-12-14. Unchanged copies are in
`tests/fixtures/module3_actual/`; the tests check them by SHA-256 and read
only those copies. The repository's own `outputs/` folder is for local runs
and is git-ignored (`/outputs/`).
`CriticAgent` and the orchestrator choose `critic/module3_adapter.py` for
this format and the temporary schema for everything else.

```bash
python src/critic/module3_adapter.py outputs/execution_result.json   # finds j-005/metrics.json itself
python src/module4_orchestrator.py --pdf paper.pdf \
    --execution-result outputs/execution_result.json --metrics outputs/j-005/metrics.json
```

### What the real files contain, and how they are read

- **Identifiers.** `job_id` `j-005`, `paper_id` `j-005`, `hypothesis_id`
  `h-005`. They are kept as three fields. Module 3 supplies `paper_id`
  itself, so its `paper_id_source` is `"provided"`; it is never copied from
  `job_id`.
- **Runs.** Three runs (`run-01-seed-42`, `-02-seed-43`, `-03-seed-44`),
  each with `run_id`, `seed`, `execution_status`, four metrics and
  `sample_size` 30. The same runs appear three times
  (`execution_result.history`, `execution_result.metrics.runs`,
  `metrics.json` `runs`) and once more inside `stdout`. **`history` is
  authoritative**; the other copies must be identical, else the input is
  refused, and they are never counted again. `stdout` is kept but not parsed.
- **`execution_result.metrics` is a container**, not a dict of lists: it
  holds the per-metric lists, `summary`, `runs`, `total_runs`,
  `successful_runs`, `sample_sizes`, `comparison_metadata` and
  `hypothesis_id`. All counts are cross-checked against the run records.
- **Means and SDs are kept as reported.** The reported SDs are population
  SDs (ddof = 0; e.g. accuracy 0.0314, where the sample SD would be about
  0.0385). `module3.std_convention` records this.
- **Sample size is not n.** Each metric is a mean over 3 runs; the 30
  evaluation samples per run are not independent observations of that mean.
  The adapter therefore gives the checks `n = null` and keeps
  `sample_size_per_run` 30 as metadata.
- **`comparison_metadata` is empty.** There is no comparison design, so no
  p-value, effect size or hypothesis test is produced. The Critic Agent
  result is `reviewed` with verdict **`inconclusive`**.
- **Artifacts.** `execution_result.json` lists relative paths
  (`outputs/j-005/...`); the received `metrics.json` lists absolute Windows
  paths from the Module 3 developer's machine. The adapter keeps every path
  verbatim in `module3.artifact_paths`. An **absolute** path is never
  accessed, not even checked for existence (`accessible: null`, with a
  `not_checked_reason`), and neither is a relative path that would leave the
  artifact folder (`../`). Only a relative path inside the artifact folder is
  checked for existence; no artifact is ever opened. In `module4_output.json`
  the absolute ones are written as `<redacted>/outputs/j-005/<file>` (§6,
  "Shareable paths"). In the **committed fixture** only, those absolute paths (which
  contain the developer's user name) were replaced with the relative form;
  see `tests/fixtures/module3_actual/README.md`. The four plots were not
  shared, and no test needs any artifact file to exist.

### `IS_VERIFIED` and its scope

`IS_VERIFIED = True` covers **successful Module 3 output only**: the
`execution_result.json` and `<job_id>/metrics.json` formats
(`module3-ml-metrics-v2`), with job and run status `success`, checked
against the actual `j-005` files. The adapter, `CriticAgent` and orchestrator
tests on those files pass.

An input counts as verified (`module3.verified_against_real_files: true`,
`is_temporary_schema: false`) only when it is in that format **and** the job
and every run succeeded. `module3.verification_scope` records the scope, what
is excluded, and, for any other input, `outside_scope_reason`. The
orchestrator's `integration.module3_input` repeats it.

**Explicitly not verified:** timed-out jobs or runs, failed jobs or runs,
non-empty `comparison_metadata`, other jobs and later format versions.
Synthetic and draft-contract input is also not verified. Timeout and failure
compatibility stays unverified until Module 3 supplies real output of that
kind or formally confirms the proposed shape below.

### Timeouts and failures (proposed shape only, NOT verified)

Module 3 proposed this shape for a timed-out job: `status` `"timeout"`,
`stdout` `""`, `stderr` `"Execution timed out"`, `exit_code` `null`,
`duration_s`, `attempts`. `TestProposedTimeoutContract` applies it to copies
of the real files. These are **proposal/contract tests, not validation of
actual output**. They check that:

- a timed-out job gets **no verdict** (`experiment_failed`,
  `ExperimentTimedOut`), with or without runs;
- a timed-out or failed run is counted separately and left out of every
  derived value;
- every such input is reported as **outside the verified scope**
  (`verified_against_real_files: false`, `is_temporary_schema: true`, plus a
  note), by the adapter, the Critic Report and the orchestrator.

### Module 1 draft contract: incompatibilities found

Module 1's draft `ExecutionResult` (unmerged branch `feature/orchestration`,
`src/orchestrator/contracts.py`) was checked with Pydantic in a scratch
folder, without changing Module 1:

1. **The real `execution_result.json` does not validate.** The contract has
   `metrics: dict[str, list[float]]`, but Module 3 nests `summary`, `runs`,
   `total_runs`, `successful_runs` and other non-list values inside
   `metrics` (7 errors). The contract would also silently drop `history`,
   `paper_id`, `hypothesis_id` and `total_reward`.
2. **The proposed timeout does not validate** on exactly one field:
   `exit_code` is a required `int`, so `null` is rejected.

Minimal backward-compatible proposals (for Module 1 and Module 3 to agree;
Module 4 has changed neither): make `exit_code: int | None = None`; either
Module 3 moves `summary`/`runs`/counts out of `metrics`, or the contract
widens `metrics`; add optional `paper_id`, `hypothesis_id`, `history` and
`total_reward`. Module 4's adapter already reads the files as they are.

### Still pending (depends on Module 3)

1. A real timed-out (and failed) Module 3 output, to confirm the proposed
   shape.
2. Comparison data. With one model and three seeds there is nothing to
   compare; a raw-data test (for example Welch's t-test) needs comparison
   groups and a decision on pairing, and is **not implemented**.
3. Whether `sample_size` 30 is one shared test set or a fresh sample per
   run.
4. The plot artifacts, if Module 5 needs them.
5. Module 1's final `ExecutionResult` contract (above).

## 11. Module 5 integration

Two hand-offs exist side by side:

| | v0 `module4-to-module5-v0` | v1 `module5-handoff-v1` |
|---|---|---|
| Written by | `module4_orchestrator.py` | `module5_handoff_v1.py` |
| Status | current; read by Module 5's `read_input.py` | **agreed with Module 5, pending integration testing**: not yet validated end to end, and Module 5's current reader (v0 only) does not read it yet |
| Content | `paper_id`, `extracted_content`, `statistical_evaluation` summary, ... | exactly nine fields: `schema_version`, `job_id`, `paper_id`, `paper_id_source`, `hypothesis_id`, `execution_result`, `raw_metrics`, `critic_report`, `extracted_content` |

**v1** carries Module 3's data, Module 4's review and Module 4's PDF content
without loss:
`execution_result` is Module 3's execution record verbatim (minus ids and
run data); `raw_metrics` has every run (exactly six fields, see **Run
records** below), the reported summary, counts and `comparison_metadata`
verbatim; `critic_report` is the full Critic Report, verbatim, or `null` when
no review ran (a failed or timed-out job). Nothing is invented: with empty
`comparison_metadata` there are no p-values, effect sizes or comparisons,
and the verdict stays `inconclusive`. A given `job_id`/`paper_id` that
contradicts Module 3's is refused; a missing `job_id` is refused (the schema
requires a non-empty string).

- **Sources.** `raw_metrics` and `execution_result` come from Module 3's
  files: use the redacted, shareable `metrics.json` (v1 never copies its
  artifact paths). `critic_report` and `extracted_content` come from the
  job's `module4_output.json` when it is given, so v1 carries Module 4's
  actual results. That CriticReport is used only if it reviews the same data
  as the Module 3 files - same outcome, runs, verdict, summary and entries
  as a fresh review - otherwise the input is refused, never mixed. Only its
  notes may differ (artifact-path notes depend on which copy of
  `metrics.json` was read). Without `module4_output.json`, `critic_report`
  is a Critic Agent review of the Module 3 files.
- **Run records** (`raw_metrics.runs`). Each run keeps **only six fields**:
  `run_id`, `seed`, `status` (`completed` / `failed` / `timeout`),
  `status_reported` (Module 3's own word), `sample_size` and `metrics`
  (empty for a run without values); the schema refuses any other field.
  The Module 3 adapter's run-level **`error`, `extra` and `artifacts` are
  not included in v1**, for successful, failed and timed-out runs alike.
  This is an **intentional handoff contract decision** for v1, not data
  missing by accident: the values stay in `module4_output.json`
  (`critic.module3.runs`), and artifact paths are also left out for
  privacy. A failed or timed-out run is still listed and counted
  (`raw_metrics.counts`); a failed or timed-out *job* keeps its own
  `error`, `stderr` and `exit_code` in `execution_result`, verbatim.
- **Privacy.** Validation rejects any user's home-folder path
  (`C:\Users\<name>`, `/home/<name>`, `/Users/<name>`) anywhere in v1 except
  the paper's own text (`extracted_content.text` / `pages`).
- **Verdicts** are copied exactly: `issues_found`, `concerns`,
  `no_issues_detected`, `inconclusive`, `incomplete`. v1 has no separate
  verdict field: a **null verdict** is a `critic_report` of `null` (no review
  ran). Module 4 never writes `pending`, `success` or `failure`.
- **What Module 5's reader must do** (Module 4 does not change Module 5's
  code): read `critic_report.verdict`, or null when `critic_report` is
  null, and keep that value unchanged - in particular never turn
  `inconclusive` or null into `pending`. If the whole `critic_report` is
  null, keep it null and do not create a pending verdict. If
  `critic_report` is an object whose `verdict` is null, keep that verdict
  null (Module 4 never writes one: its CriticReport schema requires one of
  the five verdicts, so a null verdict always comes as a null
  `critic_report`). Module 5's current scripts read
  v0's `statistical_evaluation`, so on v1 they show the verdict as "Not
  available" / `pending`; v1 stays **pending integration testing** until
  the reader is updated and the full Module 3 -> 4 -> 5 test passes.
- **`extracted_content`** has v0's exact structure (`available`, `text`,
  `page_count`, `pages`, `images`, `tables`, `tables_requiring_review`).
  **Source:** the `module4_output.json` of the same job (its `job_id` must
  match), converted by the same code that writes v0
  (`build_module5_handoff`), so the PDF is not parsed again and v0 and v1
  describe it identically. **Availability:** `available: false`, with `text`
  and `page_count` null and every list empty, when no Module 4 output is
  given, when it has no PDF, or when the PDF could not be read; nothing is
  filled in (validation rejects text or pages when `available` is false).
  Image and table paths are relative to the folder of that
  `module4_output.json`. **j-005:** Module 3's files name no PDF and Module 4
  was run without one, so its `extracted_content` is unavailable.

```bash
python src/module5_handoff_v1.py outputs/execution_result.json --out-root outputs
# reads outputs/<job_id>/metrics.json and outputs/<job_id>/module4_output.json
# when present (or --metrics / --module4-output)
# -> outputs/<job_id>/module5_handoff_v1.json  (validated before writing;
#    never overwrites an existing file unless --overwrite is given)
```

v1 has its own file name, so it never replaces the v0 hand-off. One job
folder can hold both: `module5_handoff.json` (v0, read by Module 5 today,
named in `module4_output.json`) and `module5_handoff_v1.json` (v1).

### v0 hand-off

- **File to read:** `<out-dir>/module5_handoff.json` (default
  `module4_output/module5_handoff.json`). Image and table paths are relative
  to `<out-dir>`.
- **Shape:** it keeps the exact keys used by Module 5's
  `module 5/read_input.py` (branch `feature/synthesis-dashboard`):
  `paper_id`, `extracted_content.text`, `.images`, `.tables`, and
  `statistical_evaluation.test_name`, `.p_value`, `.confidence_interval`,
  `.verdict`. A test runs exactly those field accesses on the generated
  hand-off.
- **Differences Module 5 should know about:**
  - `verdict` uses Module 4's vocabulary, and is `null` (not `"pending"`)
    when no review ran. Check `statistical_evaluation.available` and
    `outcome`.
  - `tables[].data` holds text tables only. Tables that could not be read
    are listed separately in `tables_requiring_review`.
  - `images[].description` is filled only by a **real** vision model, so it
    is always `null` in mock mode. `figure_analysis.is_mock` says which mode
    ran.
  - `processing_status` gives each stage's status for the dashboard.
- **Note for Module 1** (not changed by Module 4):
  `map_module4_report_to_critic_report` in `feature/orchestration` reads the
  interval as `confidence_interval.low` / `.high`, but Module 4 emits
  `.lower` / `.upper`, so `ci_95` would always come out as `None`. It also
  maps `invalid_input` and `internal_error` to `"reject"`, which reads as
  "hypothesis rejected" even though nothing was reviewed.
