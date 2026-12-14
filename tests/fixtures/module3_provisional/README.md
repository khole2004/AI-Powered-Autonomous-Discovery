# Provisional Module 3 inputs (SYNTHETIC - not Module 3 output)

**These files were written by Module 4.** They are not files produced or shared
by Module 3. Module 3's real `outputs/execution_result.json` and
`outputs/j-005/metrics.json` had not been received when they were made.

They follow the layout **assumed** in `src/critic/module3_adapter.py`, which is
based only on the Module 3 developer's verbal description:

- job `j-005`, paper `j-005`, hypothesis `h-005`
- three successful runs, seeds 42 / 43 / 44, 30 samples per run
- accuracy, precision, recall and F1 per run, plus mean and standard deviation
- a metric report and four plots listed as artifacts
- no model/group comparison metadata

The metric values are **made up**. Each run's values come from an invented
confusion matrix (30 samples), and the summary mean and sample standard
deviation are computed from the run values and rounded to 4 decimals.

**Update (2026-12-14):** Module 3's real files have since been received and
are kept, unchanged, in `../module3_actual/`. These synthetic files were NOT
replaced: they still test cases the real files do not contain (failed and
timed-out runs, contradictions, unlinked metric lists). Their layout differs
from the real one (for example, no `history`, sample standard deviations),
so the adapter reads them as provisional input (`is_temporary_schema: true`).
