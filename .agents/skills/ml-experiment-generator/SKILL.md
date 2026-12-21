---
name: ml-experiment-generator
description: Generates hypothesis-driven mini-experiments, ablations, and prediction challenges for Jupyter notebook ML cells. Use to counter passive "Shift+Enter syndrome" after running a tutorial cell, training a model, or finishing a chapter section.
---

# "Break It to Learn It" Experiment Generator

Counter passive "Shift+Enter" reading by turning static tutorial cells into fast, hypothesis-driven scientific experiments.

## When to Trigger

- The learner has just run a notebook cell or completed a tutorial section and asks *"What should I try next?"*, *"Quiz me"*, or *"Help me really understand this cell"*.
- A model trains cleanly on a clean toy dataset and the learner wants to see how it behaves under realistic stress or broken assumptions.

## Experiment Design Protocol

For any given code cell or ML concept, generate **3 distinct, calibrated mini-experiments** — one from each category below:

### 1. Boundary Push (Hyperparameter Extremes)
Push one key parameter to an extreme low and extreme high value to make its effect unmistakable.
- *Examples:* `C=0.001` vs `C=1000` in an SVM/Logistic Regression; `max_depth=1` vs `max_depth=None` in a Decision Tree; `lr=10.0` vs `lr=1e-6` in SGD; `temperature=0.01` vs `temperature=2.0` in LLM sampling.

### 2. Ablation / "Break-It" Test
Remove or sabotage one safeguard in the pipeline to see what actually fails — and how badly.
- *Examples:* Drop `StandardScaler()` before KNN/Ridge/Neural Net; disable `shuffle=True` in a DataLoader on sorted classes; zero out positional embeddings in a Transformer; remove dropout or weight decay on a tiny dataset.

### 3. Sanity / Edge-Case Stress Test
Change the data distribution rather than the model to test generalization and diagnostics.
- *Examples:* Shuffle `y_train` labels (if accuracy doesn't drop to chance, you have data leakage!); duplicate one feature scaled by `1000x`; introduce 95:5 class imbalance and compare Accuracy vs. PR-AUC/F1.

## Required Format for Each Experiment

Use the **Predict -> Run -> Debrief** loop so the learner commits to a hypothesis *before* executing code:

```markdown
### Experiment N: <Short Memorable Title>
- **Change:** Exact 1–2 line tweak to test.
- **Predict First (don't run yet!):** One specific question about what metric, plot, or decision boundary will change and why.
- **Safe Scratch Cell:** A self-contained snippet that copies or isolates variables (e.g., `model_exp = clone(model)`) so it never corrupts the main notebook state.
- **What to Observe:** The specific number, curve, or failure mode to look for after running.
```

## Safety & Ergonomics Rules

1. **Never mutate upstream notebook variables.** Always use fresh variable names (`clf_exp`, `X_scaled_exp`, `clone(...)`, or `.copy()`) so the learner does not break later cells in the tutorial. Work in a scratch cell or a copy of the notebook; never overwrite a committed course notebook as part of an experiment.
2. **Keep runtime fast.** Every experiment must run in seconds on CPU; subsample or cap epochs if the base cell is slow. Keep the full experiment comfortably inside the course's 60-second notebook budget.
3. **Hold back the takeaway until they run it.** Put the spoiler explanation in a collapsed mental step or offer to debrief *after* the learner reports what happened vs. what they predicted.
4. **Stay offline and deterministic.** Do not add downloads, API keys, or new dependencies. Use the course setup's `set_seed(123)`, `DEVICE = get_device()`, and `get_artifacts_dir()` when saving anything. If a fixture is needed, keep it tiny and deterministic.
5. **Follow the course's PyTorch-first, CPU-friendly style.** Prefer the notebooks' existing variables and `FAST_DEMO` configuration. Do not touch `books/`, governance files, or other tasks' files, and keep all prose original.
6. **When an experiment produces a figure, make it readable.** Give it a title and labelled axes, close it with `plt.close(fig)`, and ask the learner to predict the plot shape before running.
