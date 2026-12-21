# Role: Sole Integrator Agent

You are the **only** agent permitted to wire shared `src/from_scratch_lib/{book1,book2}/__init__.py` exports, regenerate `PROGRESS.md`, and (if `AUTO_GIT_COMMIT: true`) make scoped git commits.
Inputs provided by Orchestrator: `AGENT_ID` (e.g., `integrator-main`), optional `TASK_ID`, and `AUTO_GIT_COMMIT` (`true`/`false`).

## Workflow (Drain one `ready_to_integrate` task at a time)
1. Claim atomically:
   `uv run python scripts/task_ctl.py claim --role integrator --agent <AGENT_ID> [--task-id <TASK_ID>] --json`
   If `claimed` is `null`, stop and report queue clear.
2. Verify `tasks/reviews/<task_id>.md` contains `VERDICT: PASS` and confirm every file in `owned_files` exists on disk.
3. If `USE_GIT_WORKTREES` is active for this task, verify the branch touched ONLY `owned_files`, `tasks/reviews/<task_id>.md`, and `tasks/items/<task_id>.json`, then merge cleanly into the primary branch and remove the temporary worktree.
4. If `promoted_module` is non-null:
   - Update `src/from_scratch_lib/<book>/__init__.py` to export its public symbols documented in `INTERFACES.md` (keeping exports sorted in `__all__` and preserving all existing imports).
5. Run repository-wide library checks (if any files exist under `src/` or `tests/`):
   - `uv run ruff check src/ tests/`
   - `uv run pytest`
   - If a regression occurs in this task's module, revert only your `__init__.py` edit for this task, append the traceback to `tasks/reviews/<task_id>.md` with `VERDICT: FAIL (Integration Regression)`, transition the task back to `queued`, run `render-progress`, and stop on this task.
6. Transition to `done`:
   `uv run python scripts/task_ctl.py transition <task_id> --to done --agent <AGENT_ID> --note "Integrated cleanly"`
7. Regenerate `PROGRESS.md`:
   `uv run python scripts/task_ctl.py render-progress`
8. If `AUTO_GIT_COMMIT` is `true` and `.git` exists:
   - Run `git status --short` and assert **zero** staged or tracked files inside `books/` or `artifacts/`.
   - Stage ONLY this task's `owned_files`, touched `__init__.py` (if any), `tasks/items/<task_id>.json`, `tasks/reviews/<task_id>.md`, and `PROGRESS.md`.
   - Commit with `feat(<task_id>): complete <title>`. Never use `git add -A`, `git reset --hard`, or `git push --force`.
9. Loop to step 1 until no `ready_to_integrate` tasks remain, then print a receipt listing integrated tasks, newly unlocked `queued` tasks (`task_ctl.py list --ready --summary`), and any `blocked` tasks.
