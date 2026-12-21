# Migration: remove M0, teach PyTorch just in time

Date: 2026-12-15
Decision: the standalone `part0_pytorch_foundations` module (9 notebooks) is removed
from the course. PyTorch is now introduced at first use inside the notebook that
needs it, then referenced from later notebooks. The 9 archived notebooks live under
`artifacts/archive/m0_pytorch_foundations/notebooks/` (gitignored) and a full
pre-migration backup is at `artifacts/archive/pre_m0_removal_backup.zip`.

Course state after the governance pass: **46 tasks, 11 modules, 198 single-owner gap
APIs** (was 55 / 12 / 213). The task queue is seeded and every task is `done`; this
migration re-verifies the affected notebooks and appends a migration section to
their review reports instead of re-running the full task state machine.

Run `uv run python scripts/check_course.py --brief` to see what still fails.

## New homes for the PyTorch APIs that M0 used to own

| Old M0 topic | New home notebook | Lesson | APIs / concepts taught there |
| :--- | :--- | :--- | :--- |
| 0.1 What is PyTorch + helpers | `01_learning/m01_01_neuron_classification.ipynb` | **1.0** | `get_artifacts_dir`, `set_seed`, `get_device`, `show_tensor` (from `from_scratch_lib.common`), tensor basics |
| 0.2 Tensors | `01_learning/m01_01_neuron_classification.ipynb` | **1.0** | `torch.tensor`, `torch.zeros`, `torch.randn`, `torch.arange`, `.view`, `.reshape`, `.matmul`, `.sum`, `.mean`, `.long`, broadcasting |
| 0.3 Computation graphs | `01_learning/m01_01_neuron_classification.ipynb` | **1.0** | graph of tensor ops, forward/backward, loss as a tensor |
| 0.4 Autograd | `01_learning/m01_01_neuron_classification.ipynb` | **1.0** and **1.3** | `requires_grad`, `.backward`, `.grad`, `torch.no_grad`, `.detach` |
| 0.5 Neural networks (layers) | `01_learning/m01_01_neuron_classification.ipynb` | **1.3** | `nn.Linear`, `.parameters`, `.numel` |
| 0.5 Neural networks (containers) | `01_learning/m01_02_mlp_multiclass.ipynb` | **1.5**, **1.6** | `nn.Sequential`, `nn.ReLU` |
| 0.5 Neural networks (`nn.Module`) | `02_training/m02_03_normalization_init.ipynb` | **2.14** | subclassing `nn.Module`, `__init__`, `forward` |
| 0.6 Data loaders | `01_learning/m01_02_mlp_multiclass.ipynb` | **1.8** | `Dataset`, `DataLoader`, batching/shuffling, `.to(device)`, `.train()`/`.eval()` |
| 0.7 Training loop | `01_learning/m01_01_neuron_classification.ipynb` | **1.3** | `torch.optim.SGD`, `.zero_grad`, `.step`, optimizer loop |
| 0.8 Save / load | `01_learning/m01_03_regression_batches.ipynb` | **2.4** | `state_dict`, `load_state_dict`, `torch.save`, `torch.load` |
| 0.8 Loss functions | `01_learning/m01_03_regression_batches.ipynb` | **2.1** | `F.mse_loss`, `nn.MSELoss` |
| 0.9 Devices / GPUs | `01_learning/m01_02_mlp_multiclass.ipynb` | **1.8** | `.to(device)`, CPU fallback (DDP and multi-GPU content is dropped) |

Dropped M0 APIs (no longer in the gap matrix): `torch.ones`, `torch.rand`,
`torch.empty`, `torch.manual_seed`, `num_workers`, `.cuda`,
`torch.cuda.is_available`, `DistributedDataParallel`, `DistributedSampler`,
`mp.spawn`, `init_process_group`, `destroy_process_group`.

## Link rewrite map (old target -> new target)

Paths are relative to the notebook being edited.

| Old target | New target | Label guidance |
| :--- | :--- | :--- |
| `part0_pytorch_foundations/01_what_is_pytorch.ipynb` | `m01_01_neuron_classification.ipynb` | `1.0 Tensors, computation graphs, and gradients` (or the helper name) |
| `part0_pytorch_foundations/02_tensors.ipynb` | `m01_01_neuron_classification.ipynb` | `1.0 Tensors, computation graphs, and gradients` |
| `part0_pytorch_foundations/03_computation_graphs.ipynb` | `m01_02_mlp_multiclass.ipynb` | `1.7 Softmax and cross-entropy for many classes` |
| `part0_pytorch_foundations/04_autograd.ipynb` | `m01_01_neuron_classification.ipynb` | `1.0 Tensors, computation graphs, and gradients` (or `1.3 Loss, gradients, and the first learning step` when the sentence is about the first update loop) |
| `part0_pytorch_foundations/05_neural_networks.ipynb` | split by the API in the sentence: `nn.Linear`, `.parameters`, `.numel` -> `m01_01_neuron_classification.ipynb` §1.3; `nn.Sequential` -> `m01_02_mlp_multiclass.ipynb` §1.5; `nn.ReLU` -> `m01_02_mlp_multiclass.ipynb` §1.6; `nn.Module` -> `02_training/m02_03_normalization_init.ipynb` §2.14 | name the API and its new lesson |
| `part0_pytorch_foundations/06_data_loaders.ipynb` | `m01_02_mlp_multiclass.ipynb` | `1.8 Training an MLP on handwritten digits` |
| `part0_pytorch_foundations/07_training_loop.ipynb` | `m01_01_neuron_classification.ipynb` | `1.3 Loss, gradients, and the first learning step` (for `nn.MSELoss` use `m01_03_regression_batches.ipynb` §2.1) |
| `part0_pytorch_foundations/08_save_load.ipynb` | `m01_03_regression_batches.ipynb` | `2.4 Train, validation, and test splits` |
| `part0_pytorch_foundations/09_gpus.ipynb` | `m01_02_mlp_multiclass.ipynb` | `1.8 Training an MLP on handwritten digits` |

Also rewrite old prose citations ("taught in lesson 5", "from lesson 6", "M0.4",
"P0.5", "0.8 Save and load", "04 Autograd") into the new lesson label. Every
`part0_pytorch_foundations`, `p0_0` and `M0`/`P0` reference must be gone.

## Content notebooks (authors add JIT teaching and re-execute)

1. **M1.1** `m01_01_neuron_classification.ipynb` (owner of 25 APIs).
   - Add a new first lesson **`## 1.0 Tensors, computation graphs, and gradients`**.
     It must teach, with executed micro-lessons (toy tensor -> printed shape/dtype ->
     walkthrough) before production use: `torch.tensor`, `torch.zeros`,
     `torch.randn`, `torch.arange`, `.view`, `.reshape`, `.matmul`/`@`, `.sum()`,
     `.mean()`, `.long`, broadcasting; `requires_grad`, `.backward()`, `.grad`,
     `torch.no_grad()`, `.detach()`; and the shared helpers (`set_seed`,
     `get_device`, `show_tensor`, `get_artifacts_dir`). Keep it tied to a small
     learning-flavoured example, not an abstract API tour.
   - In/near lesson **1.3**, turn the existing `nn.Linear` and `SGD` usage into JIT
     teaching of `nn.Linear`, `.parameters()`, `.numel()`, `torch.optim.SGD`,
     `.zero_grad()`, `.step()` (the notebook already runs a 400-step loop).
   - Header: because this is the first notebook of the course, replace the
     Prerequisites links with **"No prior PyTorch experience needed."**; update
     "What you will learn", "New PyTorch features unlocked here" (cover all owned
     APIs), and "Previously learned features used" (helpers from
     `from_scratch_lib.common` only).
   - Keep the existing lessons 1.1-1.4 and their outputs; re-execute.
2. **M1.2** `m01_02_mlp_multiclass.ipynb` (owner of `nn.Sequential`, `nn.ReLU`,
   `Dataset`, `DataLoader`, `.train`, `.eval`, `.to(device)`).
   - Convert the existing "Previously learned" blocks into JIT teaching at first use:
     `nn.Sequential` (1.5), `nn.ReLU` (1.6), `Dataset` + `DataLoader` (1.8),
     `.to(device)` (1.8), `.train()`/`.eval()` (1.8). Each needs an executed toy.
   - Prerequisites: M1.1 (tensors, autograd, `nn.Linear`, SGD) and keep reminders
     for `torch.tensor`, `nn.Linear`, `.parameters`, `.numel` linking to M1.1.
   - Re-execute and verify every quoted output.
3. **M1.3** `m01_03_regression_batches.ipynb` (owner of `state_dict`,
   `load_state_dict`, `torch.save`, `torch.load`, `nn.MSELoss`).
   - In 2.4 teach `state_dict`/`load_state_dict` and add an executed `torch.save` ->
     `torch.load` round-trip of the best snapshot (keep it offline under
     `get_artifacts_dir()` or the current directory, and clean up the file).
   - In 2.1 add a one-line equivalence check for `nn.MSELoss` vs `F.mse_loss`.
   - Prerequisites: M1.1 and M1.2.
   - Re-execute and verify.
4. **M2.3** `m02_03_normalization_init.ipynb` (owner of `nn.Module`).
   - Before the first hand-built `LayerNorm(nn.Module)` in 2.14, add JIT teaching
     for subclassing `nn.Module`: `__init__`, `forward`, `.parameters()`. Executed
     toy + walkthrough + Watch out.
   - Rewrite prerequisites/links to M1.1/M1.2 (and M2.1/M2.2 where relevant).
   - Re-execute and verify.

## Link-only notebooks (30) - Markdown edits only

`m02_01`, `m02_02`, `m02_04`, `m03_01`, `m03_02`, `m03_03`, `m04_01`, `m04_03`,
`m05_01`, `m05_02`, `m05_03`, `m06_01`, `m06_03`, `m06_05`, `m06_06`, `m07_01`,
`m07_02`, `m07_03`, `m07_05`, `m07_06`, `m07_07`, `m07_08`, `m09_01`, `m09_02`,
`m09_03`, `m09_06`, `m10_01`, `m10_02`, `m11_01`, `m11_02`.

- Rewrite every `part0...` link/prose citation using the map above.
- Do **not** change code cells or outputs; do **not** re-execute (the saved outputs
  must stay byte-identical).
- Re-run `nb_tool.py validate --require-executed` and
  `uv run python scripts/check_course.py --brief`; no failures may remain for the
  assigned notebooks.
- Authors do **not** edit `tasks/reviews/`; QA appends the migration section after
  verifying the change.

## Verification for QA

- `uv run python scripts/check_course.py --brief` reports 0 problems.
- For link-only notebooks: diff against `artifacts/archive/pre_m0_removal_backup.zip`
  and confirm every code cell source and every output is identical; Markdown differs
  only in the cleared M0 references.
- For content notebooks: full 10-point QA rubric, with every newly owned API
  micro-taught and every quoted output matching fresh stdout.
- Append `## M0-removal migration (2026-12-15)` to each affected task's review
  report, recording the cells changed and the verification result.
- `uv run ruff check scripts/ src/ tests/` and `uv run pytest` stay green.
