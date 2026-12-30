# Archive note — legacy course

`archive/legacy_course/` is a **frozen snapshot of the original fundamentals-first
course** (modules M1–M11, 50 notebooks, `from_scratch_lib`, task board, QA tooling,
RISE slides). It was moved here when the repository was restructured into the
three book-aligned tracks (`01_deep_learning_crash_course/`,
`02_llm_from_scratch/`, `03_reasoning_from_scratch/`).

Nothing inside was edited to make the move — the paths are the same as before,
so the old course keeps working from its new home.

## How to run the archive

```powershell
cd archive/legacy_course
uv sync --all-groups          # creates archive/legacy_course/.venv
uv run jupyter lab            # opens JupyterLab with the archived notebooks
```

- Kernel: `llm-reasoning-lab` (installed from this archive's venv; re-run
  `uv run python -m ipykernel install --user --name llm-reasoning-lab --display-name "Legacy Course (llm-reasoning-lab)"`
  on another machine if the kernel is missing).
- Run one notebook headless: `uv run python scripts/nb_tool.py execute 01_learning/m01_01_neuron_classification.ipynb --device cpu`
- Tests: `uv run pytest`
- The course-wide structural check (`scripts/check_course.py`) expects
  `books/` at the repository root; the read-only PDFs still live there.
- The old `artifacts/` cache (~420 MB, gitignored) moved with the snapshot and
  is not tracked by git. On a fresh clone the archived notebooks regenerate
  their fixtures under `archive/legacy_course/artifacts/` on first run.

Never edit `books/` — it is read-only and untracked.
