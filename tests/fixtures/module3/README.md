# Module 3 execution result fixtures

| File | Source | SHA-256 |
| --- | --- | --- |
| `j005_rev2_execution_result.json` | `module 3/outputs/execution_result.json` at commit `9861532` (branch `integration/module3-module5`), Module 3's real job j-005, revision of 2026-12-15 | `611d1aabba8775a4cbb9fd7671e56aa402682d6dc231814f4d02483eee7d2a24` |

The file is a byte-for-byte copy (`git show 9861532:"module 3/outputs/execution_result.json"`).
Nothing was edited, regenerated or synthesised. It contains no local file paths.

What it shows about Module 3's real output (and why the orchestrator's
`ExecutionResult` accepts it):

- top-level `paper_id`, `hypothesis_id`, `total_reward`, `resource_usage`
  (`peak_memory_bytes`, `peak_cpu_percent`, `resource_monitoring_available`) and
  `history` (one record per run);
- `metrics` is a container: per-metric value lists (`accuracy`, `f1_score`,
  `precision`, `recall`) plus `summary`, `runs`, `comparison_metadata`,
  `total_runs`, `successful_runs`, `sample_sizes`, `hypothesis_id`, `resource_usage`;
- `duration_s` 22.033, `attempts` 3, three successful runs (seeds 42, 43, 44).

Used by `tests/test_contracts.py`, `tests/test_adapters.py` and
`tests/test_workflow.py`. Module 4's review of this same file is
`tests/fixtures/module4/module4_module3_j005_rev2.json`.
