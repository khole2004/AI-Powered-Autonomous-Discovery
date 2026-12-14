# Draft ExecutionResult example (copied verbatim, not Module 3 output)

`execution_result_example.json` is the example JSON from section 4 of
`docs/contracts.md` in Module 1's unmerged branch `feature/orchestration`
(commit `5afd12d`), copied unchanged. The matching Pydantic model is
`ExecutionResult` in `src/orchestrator/contracts.py` on that branch.

It is a **draft contract example**, not output produced by Module 3, and
Module 3 has not confirmed this format. It is used only to check that
`src/critic/module3_adapter.py` recognises every field the draft documents,
and handles its plain metric lists safely.
