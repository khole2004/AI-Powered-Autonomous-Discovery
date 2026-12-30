# Module 4 critic output fixtures

Each `*.json` file here is the unmodified result of Module 4's own
`CriticAgent.review()` (branch `Module4`, commit 72f75b2, except where noted below), captured on
2026-12-27 with `generated_at` fixed to `2026-12-27T00:00:00Z`. The only edit:
absolute local file paths in `source`, `sources` and `checked_as` were rewritten
to `Module4:<path inside that branch>`.

They are used by `tests/test_adapters.py` to test
`map_module4_report_to_critic_report` against what Module 4 really produces,
not against a hand-written guess of its format.

| File | Module 4 input | Outcome / verdict | Why it is here |
| --- | --- | --- | --- |
| `module4_example_multi_comparison.json` | `stats_checks.EXAMPLE_EXECUTION_RESULT` | reviewed / issues_found | 2 metrics + 3 comparisons; one failed p-value check; a `p < 0.001` comparison |
| `module4_operators_and_levels.json` | synthetic temporary-schema input (below) | reviewed / incomplete | p-values reported only as `< 0.001` and `> 0.5` (not recomputable); a 90% interval |
| `module4_completed_clean.json` | `tests/fixtures/mock_execution_results/mock_completed_clean.json` | reviewed / no_issues_detected | clean metric + comparison |
| `module4_module3_j005.json` | `tests/fixtures/module3_actual/outputs/execution_result.json` + `j-005/metrics.json` | reviewed / inconclusive | real Module 3 job: metric entries only, no test, no interval |
| `module4_module3_j005_rev2.json` | `tests/fixtures/module3_actual_rev2/outputs/execution_result.json` + `j-005/metrics.json` (see note below) | reviewed / inconclusive | real Module 3 job, 2026-12-15 revision: `resource_usage`, `duration_s` 22.033, 3 runs |
| `module4_failed_run.json` | `tests/fixtures/mock_execution_results/mock_failed_run.json` | experiment_failed | no report |
| `module4_invalid_input.json` | `tests/fixtures/mock_execution_results/mock_invalid_unknown_schema.json` | invalid_input | no report |

Note on `module4_module3_j005_rev2.json`: captured later, on 2026-12-30, with
branch `Module4` at commit `fa44ebc` (the first commit that accepts Module 3's
`resource_usage`), using `CriticAgent().review(execution_result_path,
metrics=metrics_path)` with `generated_at` fixed to `2026-12-30T00:00:00Z`. The
same path rewrite as above was the only edit. Its `execution_result.json` input is
byte-identical to `tests/fixtures/module3/j005_rev2_execution_result.json`
(Module 3 commit `9861532`).

Input used for `module4_operators_and_levels.json` (Module 4 temporary schema):

```json
{
  "schema_version": "module4-temporary-test-schema-v0",
  "experiment_id": "operators-and-levels",
  "status": "completed",
  "metrics": [
    {"name": "auc", "value": 0.88, "n": 150,
     "ci_lower": 0.84, "ci_upper": 0.92, "ci_level": 0.90}
  ],
  "comparisons": [
    {"name": "z_reported_only", "test": "z", "p_value": 0.001, "p_operator": "<"},
    {"name": "ns_reported_only", "test": "z", "p_value": 0.5, "p_operator": ">"},
    {"name": "consistent_t", "test": "two_sample_t",
     "statistic": 3.10, "df": 126, "p_value": 0.002, "n_a": 64, "n_b": 64}
  ]
}
```

Note: in Module 4's format only **metric** entries carry a confidence
interval; comparison entries never do.
