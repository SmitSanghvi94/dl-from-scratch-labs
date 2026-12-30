---
name: tensor-shape-visualizer
description: Traces and visualizes NumPy array, Pandas DataFrame, PyTorch tensor, and TensorFlow tensor shapes step-by-step across Jupyter notebook cells. Use when debugging shape mismatches, inspecting neural network forward passes, explaining broadcasting, or annotating ML code with dimension comments.
---

# Tensor Shape & Data-Flow Visualizer

Eliminate dimension mismatches and silent broadcasting bugs in Jupyter notebooks by making every tensor/array transformation visually explicit.

## When to Trigger

- A cell raises a shape/dimension error (`ValueError: operands could not be broadcast`, `RuntimeError: mat1 and mat2 shapes cannot be multiplied`, `InvalidArgumentError`).
- The learner asks to trace shapes through a pipeline, NumPy expression, Scikit-Learn `ColumnTransformer`, CNN, or Transformer block.
- A calculation runs without error, yet produces unexpectedly large memory usage or wrong metrics (classic silent broadcasting bug).

## Standard Symbolic Axis Legend

Always define a short symbolic legend at the top of a trace so dimensions carry meaning, not just raw integers:

- **Tabular / Scikit-Learn:** `N` = samples, `F` = features, `K` = classes
- **Images (PyTorch / NCHW):** `B` = batch, `C` = channels, `H` = height, `W` = width
- **Images (TensorFlow / NHWC, only if the learner uses it):** `B` = batch, `H` = height, `W` = width, `C` = channels
- **Sequences / LLMs:** `B` = batch, `T` = sequence length, `C` = embedding/model width (some lessons call it `D` or `d_model`), `H` = num heads, `Dh` = head dim (`C // H`), `V` = vocab size

Always prefer the notebook's own letters, and define them first. When concrete numbers are available, show both symbolic and concrete shapes: `(B, T, C) = (32, 128, 768)`.

This course is PyTorch-first: use `show_tensor(name, t)` from `from_scratch_lib.common` when you want shape, dtype, and device in one line, and mention `DEVICE = get_device()` when placement matters.

## Workflow

### Step 1 — Build the Shape Flow Table or ASCII Pipeline
Trace every variable assignment and operation in order:

```text
Input x             : (B, T, C)         = (4, 16, 64)
  ├─ W_q(x)         : (B, T, C)         = (4, 16, 64)
  ├─ view/reshape   : (B, T, H, Dh)     = (4, 16, 8, 8)
  ├─ transpose(1,2) : (B, H, T, Dh)     = (4, 8, 16, 8)   <-- Q
  ├─ Q @ K.T        : (B, H, T, T)      = (4, 8, 16, 16)  <-- attention scores
  └─ scores @ V     : (B, H, T, Dh)     = (4, 8, 16, 8)
```

### Step 2 — Run the Silent Broadcasting Audit
Whenever elementwise operators (`+`, `-`, `*`, `/`, `==`) appear between arrays/tensors of different shapes, align their dimensions right-to-left and explicitly check for unintended outer products:

```text
y_pred : (1000, 1)
y_true : (      1000)   <-- right-aligned as (1, 1000)
---------------------
Result : (1000, 1000)   <-- SILENT BUG! 1M elements instead of 1,000!
```

Flag these common silent traps immediately:
- `(N, 1) - (N,)` producing `(N, N)` in MSE or residual calculations.
- `np.mean(arr)` missing `axis=...` or `keepdims=True`, collapsing the array to a scalar or dropping a broadcastable axis.
- `view()` vs `transpose().contiguous().view()` scrambling spatial/temporal ordering even when the output shape looks right.
- `squeeze()` without an explicit axis argument dropping the batch dimension when `batch_size == 1`.
- In this course's attention lessons: `transpose(1, 2)` on `(B, T, H, Dh)` must be followed by `.contiguous()` before `.view()` merges heads, and unbatched inputs need `.unsqueeze(0)`.
- In pretraining/classification: `.flatten(0, 1)` merges `(B, T, V)` into `(B*T, V)` for cross-entropy, while logits and labels must keep aligned batch/sequence axes.

### Step 3 — Provide Clean Inline Shape Comments
When annotating a learner's code cell, append concise right-aligned shape comments without altering their logic unless asked:

```python
preds = model(x)                  # (B, 1)
targets = y.unsqueeze(-1)         # (B,) -> (B, 1)  [prevents (B, B) broadcast]
diff = preds - targets            # (B, 1)
loss = (diff ** 2).mean()         # () scalar
```

### Step 4 — Offer Defensive Assertions (When Helpful)
For complex multi-step cells, suggest 1–2 `assert` lines the learner can drop into their notebook cell to fail fast if shapes drift:

```python
assert scores.shape == (B, H, T, T), f"Expected {(B, H, T, T)}, got {scores.shape}"
```

### Step 5 — Optional Visual Aid
When a shape flow is the heart of the lesson, suggest a compact visual: label each tensor axis in a small table, or draw annotated blocks/heatmaps with matplotlib (for example, showing `(B, T, T)` attention scores after the head transpose). Keep it static, offline, deterministic, and close the figure with `plt.close(fig)`.
