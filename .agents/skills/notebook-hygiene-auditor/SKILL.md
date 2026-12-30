---
name: notebook-hygiene-auditor
description: Audits Jupyter notebooks (.ipynb) for hidden state hazards, out-of-order execution, missing random seeds, train/test data leakage, and git bloat. Use before committing a notebook, sharing work, debugging "works now but fails after Restart & Run All", or reviewing an ML tutorial notebook.
---

# Notebook Hygiene & Reproducibility Auditor

Catch hidden-state bugs, ML data leakage, non-determinism, and bloated git diffs in Jupyter notebooks (`.ipynb`).

## When to Trigger

- Before committing or pushing `.ipynb` files to Git.
- When a notebook works interactively but breaks after **Kernel -> Restart & Run All**.
- When a learner wants a sanity check on an ML pipeline for data leakage or reproducibility.

## Workflow

### Step 1 — Run the Automated Static Audit Script
Run the bundled zero-dependency Python auditor from the repository root on the target notebook:

```bash
uv run python .agents/skills/notebook-hygiene-auditor/scripts/audit_notebook.py path/to/notebook.ipynb
```

For multiple notebooks or a directory:

```bash
uv run python .agents/skills/notebook-hygiene-auditor/scripts/audit_notebook.py path/to/notebooks/
```

The script inspects raw `.ipynb` JSON and flags:
1. **Execution Order & Hidden State:** Non-monotonic `execution_count` values, gaps suggesting deleted cells, or non-starter code cells left unexecuted (`null`). Intentional `# Your code here` starter cells are reported as INFO.
2. **Reproducibility & Seeding:** Use of stochastic libraries (`numpy.random`, `torch`, `tensorflow`, `sklearn` splits/models) without visible seeds (`random_state`, `np.random.seed`, `default_rng`, `torch.manual_seed`, this course's `set_seed(123)`, `tf.random.set_seed`).
3. **Static Data Leakage Red Flags:** Calling `.fit()` or `.fit_transform()` on variables named `*test*` / `*val*`, or fitting preprocessors on full `X` before `train_test_split`.
4. **Code Hygiene:** Wildcard imports (`from x import *`), hardcoded absolute machine paths (`/Users/...`, `C:\Users\...`), and hardcoded secret/API-key patterns.
5. **Git & Output Bloat:** Cells with very large saved outputs (e.g., embedded base64 images or huge stdout dumps > 150 KB) that make diffs noisy. In this course notebooks must stay executed and verified — inspect or simplify large outputs, but **do not strip required outputs**.

### Step 1b — Cross-check with the course's own validators
When working inside this course repository, pair the static audit with the authoritative checks:

```bash
uv run python scripts/nb_tool.py validate path/to/notebook.ipynb --require-executed
uv run python scripts/check_course.py --brief
```

If the task manifest sets `requires_fast_demo`, confirm that `FAST_DEMO = True` runs offline on CPU in under 60 seconds. The bundled script is a fast heuristic, not a replacement for these validators or manual review.

### Step 2 — Perform Semantic ML Review (Beyond Static Regex)
Automated scripts catch structural issues, but always inspect the notebook cells manually for subtler ML bugs:
- **Preprocessing Leakage:** Was `SimpleImputer`, `StandardScaler`, `TfidfVectorizer`, `PCA`, or `SMOTE` fitted before cross-validation or before `train_test_split`? Recommend wrapping steps inside `sklearn.pipeline.Pipeline` or `ColumnTransformer`.
- **Target / Temporal Leakage:** Are future timestamps leaking into training folds in time-series data (`TimeSeriesSplit` vs random `KFold`), or are group IDs split across train and test (`GroupKFold`)?
- **Validation Set Overfitting:** Is the test set being evaluated repeatedly during hyperparameter tuning instead of a validation split or CV loop?
- **Shadowed Globals:** Did a later scratch cell overwrite `X`, `y`, `model`, or `df` in-place, causing an earlier cell to behave differently if re-run?
- **Course-specific checks:** Does the setup cell call `set_seed(123)`, resolve `DEVICE = get_device()`, and read/write datasets through `get_artifacts_dir()`? Are there hardcoded `.cuda()` calls, network downloads on the `FAST_DEMO = True` path, or copied source PDF text?

### Step 3 — Present a Severity-Tiered Audit Report
Group findings cleanly by severity with exact cell indices (1-based code cell index + execution count) and copy-pasteable fixes:

- **CRITICAL (Correctness / Leakage / Secrets):** Must fix before trusting metrics or committing.
- **WARNING (Reproducibility / State):** Likely to break on Restart & Run All or differ across runs.
- **INFO (Cleanliness / Git Hygiene):** Style, starter-cell notes, oversized-output review, or maintainability improvements. In this course, keep executed outputs and fix the size instead of stripping them.

Finish with a concise **"Restart & Run All" Readiness Verdict** (`PASS`, `PASS WITH WARNINGS`, or `NEEDS FIXES`).
