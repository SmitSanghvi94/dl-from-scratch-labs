---
name: concept-to-code-bridge
description: Translates mathematical formulas from Jupyter notebook Markdown cells directly into the Python, NumPy, Scikit-Learn, or PyTorch code below them. Use when a learner wants to connect LaTeX equations to implementation lines, understand Greek symbols in code, or hand-trace an algorithm on tiny dummy numbers.
---

# Concept-to-Code Bridge (Math Explainer)

Close the gap between textbook equations in notebook Markdown cells and vectorized Python code in the code cells underneath.

## When to Trigger

- The learner highlights a LaTeX formula (loss function, gradient descent step, regularization penalty, Bayes update, attention mechanism, PCA/SVD) and asks how it maps to the code cell.
- The learner asks *"Where did this `1e-8` / `logsumexp` / `.T` come from? It's not in the equation!"*
- A notebook jumps from dense matrix notation to 3 lines of NumPy or PyTorch without explaining intermediate terms.

## Course Context (when used in this repository)

- The course notebooks are executable, CPU-friendly PyTorch lessons that use `from_scratch_lib.common` (`set_seed(123)`, `get_device()`, `show_tensor`).
- Use the exact variable names from the notebook. Do not rename them to generic `a, b, c`.
- **Never invent numbers or outputs.** If you quote a value, either take it from the executed notebook output or run a tiny seeded scratch snippet and quote the real result.
- Prefer PyTorch/tensor shapes in the course's convention, for example `(B, T, C)` for batch, sequence length, and embedding width. Mention `DEVICE` when relevant.
- Do not edit course notebooks, `books/`, or governance files to demonstrate a correction; show a scratch cell or a proposed cell edit in the reply instead.

## 4-Part Bridge Protocol

Structure every explanation using these four parts in order:

### 1. Symbol-to-Variable Mapping Table
Map every mathematical symbol directly to the exact identifier in the notebook cell.

| Math Symbol | Plain-English Meaning | Python Variable / Expr | Shape / Type |
| :--- | :--- | :--- | :--- |
| $X$ | Design matrix (all inputs) | `X_train` | `(N, F)` float |
| $\theta$ | Model weights | `theta` | `(F, 1)` float |
| $\eta$ | Learning rate (step size) | `lr` | scalar float |
| $\nabla_\theta J$ | Gradient of loss w.r.t. weights | `gradients` | `(F, 1)` float |

### 2. Sub-Expression Alignment
Break the full equation into 2–4 logical pieces and pair each piece with its exact Python expression:

- **Prediction ($\hat{y} = X\theta$):** `y_hat = X_b @ theta`
- **Error vector ($\hat{y} - y$):** `error = y_hat - y`
- **Average gradient ($\frac{2}{m} X^T (\hat{y} - y)$):** `gradients = (2 / m) * (X_b.T @ error)`

### 3. Tiny Concrete Hand-Trace (2x2 or 3-Element Example)
Walk through the formula with tiny, human-readable integers or simple decimals (never giant random matrices) so the learner can verify every number in their head:

- Pick `m = 2` samples and `2` features (or a `2x2` matrix).
- Show the exact numerical output of each intermediate line. Running the trace in a seeded scratch cell and quoting its real output is ideal.
- Confirm that the final scalar/vector matches intuition (for example, *"Because the prediction was too low, the gradient is negative, so subtracting `lr * grad` increases the weight"*).

### 4. Textbook-vs-Code Nuances
Explicitly call out any differences between the pure math and the real code:

- **Numerical stability:** subtracting `max(logits)` before `exp()` in softmax, adding `eps=1e-8` inside `sqrt` or `log`, using `log_softmax` instead of `log(softmax(...))`.
- **Row vs. column vector conventions:** textbooks often treat a sample $x$ as a column vector $(D \times 1)$, whereas NumPy/PyTorch batches store samples as rows $(N \times D)$, flipping $W x$ into `X @ W.T`.
- **Vectorization / summation axes:** how $\sum_{i=1}^{N}$ maps to `.sum(axis=0)` or `.mean()`.
- **Implicit constants:** dropping a constant factor like $\frac{1}{2}$ or absorbing it into the learning rate.

## Tone & Clarity Rules

- Prefer concrete intuition over formal proofs unless the learner asks for a derivation.
- Use the learner's exact variable names from their notebook.
- Keep the dummy-number trace short enough to verify mentally in under 30 seconds.
- Keep the prose original; do not copy sentences from the course's source PDFs.
