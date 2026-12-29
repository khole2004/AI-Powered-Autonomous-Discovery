# ACTUAL Module 3 output, revised (job j-005, 2026-12-15)

These are Module 3's **revised real files** for job j-005, taken from commit
`9861532` ("Integrate Module 3 and add CI workflow", 2026-12-15) on branch
`integration/module3-module5`:

- `module 3/outputs/execution_result.json`
- `module 3/outputs/j-005/metrics.json`

The branch also has `module 3/outputs/j-005/j-005/metrics.json`. That file is
an **older** `module3-ml-metrics-v1` file with no run IDs, statuses or
identifiers. It is not used here.

`tests/test_module3_adapter.py` checks these SHA-256 hashes (computed with
line endings normalised to LF):

| File | As committed | As received |
|---|---|---|
| `outputs/execution_result.json` | `611d1aabba8775a4cbb9fd7671e56aa402682d6dc231814f4d02483eee7d2a24` | identical |
| `outputs/j-005/metrics.json` | `b3e6f9a74aeb3b1e3422ca834e98ade1e2811169024bc7550af4cad8fd4e8ec3` | `15b2bf41e895dc80bd723cc86fbfca8a558a7e9c06ef7dea422f2563636cb43c` |

## The one change: artifact paths in `metrics.json`

This is the same change as in `../module3_actual/`. As received, `metrics.json`
listed its five artifacts as absolute Windows paths that include the Module 3
developer's user name. In the committed copy **only those five strings** were
replaced with the relative form Module 3 itself uses in
`execution_result.json` (`outputs/j-005/<file>`). It was an exact text
replacement: 5 lines changed, nothing re-formatted.
`TestActualRev2Files.test_only_the_artifact_paths_were_normalised` checks
this. The privacy test puts an absolute home-folder path back **in memory**,
with a made-up user name, and checks that it never reaches a shareable output.

## What changed compared with `../module3_actual/`

Only these fields changed. Every metric value, seed, status, sample size and
summary is identical.

- `duration_s`: 17.337 -> **22.033**
- New `resource_usage` record, with the same value in three places (top of
  `execution_result.json`, inside `execution_result.metrics`, top of
  `metrics.json`):
  `{"peak_memory_bytes": 123312537, "peak_cpu_percent": 68.97, "resource_monitoring_available": true}`
- New per-run `execution_time` (0.1555, 0.0931, 0.131) in all three run
  copies and in `stdout`.

The adapter type-checks `resource_usage`, requires the copies to agree, and
keeps it under `module3.resource_usage`. It keeps `execution_time` verbatim in
`runs[].extra`. Neither is reviewed.

These files are **successful** output and verify the successful format only.
