# ACTUAL Module 3 output (job j-005), used as regression fixtures

These are the **real files produced by Module 3**, received from the Module 3
developer on 2026-12-14. Apart from the one path normalisation described
below, they are unchanged, and they must not be edited.
`tests/test_module3_adapter.py` checks these SHA-256 hashes (computed with
line endings normalised to LF, so a CRLF checkout on Windows still matches):

| File | As committed | As received |
|---|---|---|
| `outputs/execution_result.json` | `176380e7e6092199823c58e65bdb445798c5fa9e24d030c0d758ea58150659b9` | identical |
| `outputs/j-005/metrics.json` | `746a41cacb95f0504f006067f856102bf7015c9834dbe05bb842711d8284a262` | `43ec45c02efb8fee1b8b8cddcb9fc0f9fd6e8f363b82a7cf83b066f57462764d` |

## The one change: artifact paths in `metrics.json`

As received, `metrics.json` listed its five artifacts as absolute Windows
paths on the Module 3 developer's machine, which include that developer's
user name:

```
C:\Users\<developer>\...\outputs\j-005\<file>      (machine-specific folders omitted here)
```

In the committed copy **only those five strings** were replaced with the
relative form that Module 3 itself uses in `execution_result.json`:

```
outputs/j-005/<file>      (metrics.json, metrics_accuracy.png, metrics_f1_score.png,
                           metrics_precision.png, metrics_recall.png)
```

This was an exact text replacement: 5 of 118 lines, nothing re-formatted.
Every other field name, value, the key order and the structure are as
received. `test_only_the_artifact_paths_were_normalised` checks this, and
that no absolute path or user name is left. The original file is kept
locally in the repository's git-ignored `outputs/` folder.

The adapter's handling of absolute paths is still tested, with in-memory
variants (`test_absolute_paths_are_kept_but_never_accessed`): absolute
paths are kept verbatim as metadata and are **never accessed**, not even
checked for existence.

What they contain (format `module3-ml-metrics-v2`):

- Job `j-005`, paper `j-005`, hypothesis `h-005`. One model, three successful
  runs (seeds 42, 43, 44), 30 evaluation samples per run, and accuracy,
  precision, recall and F1.
- The run records appear three times: `execution_result.history` (the
  authoritative copy), `execution_result.metrics.runs` and `metrics.json`
  `runs`. They also appear as text lines in `stdout`.
- The summary standard deviations are **population** SDs (ddof = 0).
- `comparison_metadata` is an empty list: there is no comparison design.
- Artifact paths are relative (`outputs/j-005/...`, see above) and resolve
  against this folder. Only `outputs/j-005/metrics.json` exists here; the
  four plot files were not shared and are reported as not found.
  **No test needs any artifact file to exist** (see
  `test_no_artifact_file_needs_to_exist`), and the tests never read the
  repository's own git-ignored `outputs/` folder.

These files are **successful** output. They verify the successful format
only.

Timeout handling is tested on in-memory variants built from these files, as
proposed by Module 3 (`status: "timeout"`, `stderr: "Execution timed out"`,
`exit_code: null`), in `TestProposedTimeoutContract`. Those are
**proposal/contract tests, not actual-output validation**. No real
timed-out or failed Module 3 output has been received, so the adapter
reports such input as outside the verified scope.

Synthetic test inputs are kept separately in `../module3_provisional/`. The
draft-contract example is in `../module3_draft_contract/`.
