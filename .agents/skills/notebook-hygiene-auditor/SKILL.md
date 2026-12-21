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
Run the bundled zero-dependency Python auditor on the target notebook:

```bash
python scripts/audit_notebook.py path/to/notebook.ipynb
```

For multiple notebooks or a directory:

```bash
python scripts/audit_notebook.py path/to/notebooks/
```

The script inspects raw `.ipynb` JSON and flags:
1. **Execution Order & Hidden State:** Non-monotonic `execution_count` values, gaps suggesting deleted cells, or code cells left unexecuted (`null`).
2. **Reproducibility & Seeding:** Use of stochastic libraries (`numpy.random`, `torch`, `tensorflow`, `sklearn` splits/models) without visible seeds (`random_state`, `np.random.seed`, `default_rng`, `torch.manual_seed`, `tf.random.set_seed`).
3. **Static Data Leakage Red Flags:** Calling `.fit()` or `.fit_transform()` on variables named `*test*` / `*val*`, or fitting preprocessors on full `X` before `train_test_split`.
4. **Code Hygiene:** Wildcard imports (`from x import *`), hardcoded absolute machine paths (`/Users/...`, `C:\Users\...`), and hardcoded secret/API-key patterns.
5. **Git & Output Bloat:** Cells with very large saved outputs (e.g., embedded base64 images or huge stdout dumps > 100 KB) that pollute git diffs.

### Step 2 — Perform Semantic ML Review (Beyond Static Regex)
Automated scripts catch structural issues, but always inspect the notebook cells manually for subtler ML bugs:
- **Preprocessing Leakage:** Was `SimpleImputer`, `StandardScaler`, `TfidfVectorizer`, `PCA`, or `SMOTE` fitted before cross-validation or before `train_test_split`? Recommend wrapping steps inside `sklearn.pipeline.Pipeline` or `ColumnTransformer`.
- **Target / Temporal Leakage:** Are future timestamps leaking into training folds in time-series data (`TimeSeriesSplit` vs random `KFold`), or are group IDs split across train and test (`GroupKFold`)?
- **Validation Set Overfitting:** Is the test set being evaluated repeatedly during hyperparameter tuning instead of a validation split or CV loop?
- **Shadowed Globals:** Did a later scratch cell overwrite `X`, `y`, `model`, or `df` in-place, causing an earlier cell to behave differently if re-run?

### Step 3 — Present a Severity-Tiered Audit Report
Group findings cleanly by severity with exact cell indices (1-based code cell index + execution count) and copy-pasteable fixes:

- **CRITICAL (Correctness / Leakage / Secrets):** Must fix before trusting metrics or committing.
- **WARNING (Reproducibility / State):** Likely to break on Restart & Run All or differ across runs.
- **INFO (Cleanliness / Git Hygiene):** Style, output stripping, or maintainability improvements.

Finish with a concise **"Restart & Run All" Readiness Verdict** (`PASS`, `PASS WITH WARNINGS`, or `NEEDS FIXES`).
