# INTERFACES.md — Canonical Library Contracts

`src/from_scratch_lib/` is the course's long-term memory: a component is built inline
in its lesson first, then promoted here only after QA passes. Every promoted
class/function must match the signatures, shapes, and behavior below so parallel
notebooks and tests agree without copy-paste.

**Changing this file is an Orchestrator-only action.** An Author that needs a different
signature must stop and write `tasks/requests/<task_id>.md` tagged
`NEEDS_ORCHESTRATOR: true`; it must never silently diverge.

Only the 24 modules listed here are promoted in the current course. Fundamental
notebooks (M1-M5, M8, M11) are intentionally self-contained and promote nothing.

---

## Conventions

| Symbol | Meaning |
| :--- | :--- |
| `B` | batch size |
| `T` | sequence length (tokens or time steps) |
| `C` | model width (`emb_dim`) |
| `H` | number of attention heads |
| `H_kv` | number of key/value heads (grouped-query attention) |
| `D` | per-head width (`head_dim`) |
| `V` | vocabulary size |
| `G` | GRPO group size (completions per prompt) |

- Token ids are `torch.int64`; masks are `torch.bool`; activations are `torch.float32`
  unless a notebook explicitly demonstrates `bfloat16`.
- `forward` preserves `(B, T)` layout and returns tensors on the same device/dtype as
  the input unless stated.
- Invalid construction raises `ValueError` naming the offending values.
- Imports are absolute, e.g. `from from_scratch_lib.book1.attention import MultiHeadAttention`.
- Each module has a CPU smoke test at the listed path (shapes, edge cases, gradients,
  determinism). The notebook wrap-up proves the module matches the inline version.
- `__init__.py` exports are wired by the Integrator only.

---

## `book1/tokenizer.py`

Owner: `m07_01_tokenization` · Test: `tests/book1/test_tokenizer.py`

```python
SPECIAL_TOKENS: tuple[str, ...] = ("<|endoftext|>", "<|unk|>")

def tokenize(text: str) -> list[str]: ...
def build_vocab(text: str, special_tokens: Sequence[str] = SPECIAL_TOKENS) -> dict[str, int]: ...

class SimpleTokenizerV2:
    def __init__(self, vocab: Mapping[str, int]) -> None: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...
    @property
    def vocab_size(self) -> int: ...

def get_gpt2_encoding() -> "tiktoken.Encoding": ...
```

`encode` maps unknown tokens to `<|unk|>`; `decode` joins tokens with one space;
`build_vocab` puts special tokens first, then sorted unique tokens.

## `book1/data.py`

Owner: `m07_02_dataset_embeddings` · Test: `tests/book1/test_data.py`

```python
class GPTDatasetV1(torch.utils.data.Dataset):
    def __init__(self, txt: str, tokenizer, max_length: int, stride: int) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    # (input_ids, target_ids): int64, (max_length,)

def create_dataloader_v1(
    txt: str, *, batch_size: int = 4, max_length: int = 256, stride: int = 128,
    shuffle: bool = True, drop_last: bool = True, num_workers: int = 0,
) -> torch.utils.data.DataLoader: ...
```

`len(dataset) = max(0, (n_tokens - max_length) // stride + 1)`.

## `book1/attention.py`

Owner: `m06_01_self_attention` · Test: `tests/book1/test_attention.py`

```python
class MultiHeadAttention(torch.nn.Module):
    def __init__(
        self, d_in: int, d_out: int, context_length: int, num_heads: int,
        dropout: float = 0.0, qkv_bias: bool = False,
    ) -> None: ...
    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor: ...
```

`x (B,T,d_in) -> (B,T,d_out)`; registers a causal bool buffer
`(context_length, context_length)`; splits `d_out` into `num_heads` heads;
raises `ValueError` if `d_out % num_heads != 0`.

## `book1/transformer.py`

Owner: `m06_02_transformer_block` · Test: `tests/book1/test_transformer.py`

```python
class PositionalEncoding(torch.nn.Module):
    def __init__(self, context_length: int, emb_dim: int) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...   # (B,T,C) -> (B,T,C)

class TransformerClassifier(torch.nn.Module):
    def __init__(
        self, vocab_size: int, context_length: int, emb_dim: int, n_heads: int,
        n_layers: int, num_classes: int, drop_rate: float = 0.1,
    ) -> None: ...
    def forward(self, in_idx: torch.Tensor) -> torch.Tensor: ...
    # (B,T) int64 -> (B,num_classes) float32; mean-pools valid positions
```

## `book1/modules.py`

Owner: `m02_03_normalization_init` · Test: `tests/book1/test_modules.py`

```python
class LayerNorm(torch.nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None: ...

class GELU(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

class FeedForward(torch.nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None: ...

class TransformerBlock(torch.nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None: ...
```

`cfg`: `emb_dim`, `context_length`, `n_heads`, `drop_rate`, `qkv_bias`.
LayerNorm has learnable scale/shift over the last dim; FeedForward is
`emb_dim -> 4*emb_dim -> emb_dim` with GELU; TransformerBlock is pre-LN with shortcuts.

## `book1/gpt.py`

Owner: `m06_04_gpt_architecture` · Test: `tests/book1/test_gpt.py`

```python
class GPTModel(torch.nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None: ...
    def forward(self, in_idx: torch.Tensor) -> torch.Tensor: ...  # (B,T)->(B,T,V)

def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int: ...

@torch.no_grad()
def generate_text_simple(
    model: GPTModel, idx: torch.Tensor, max_new_tokens: int, context_size: int
) -> torch.Tensor: ...
```

`cfg`: `vocab_size`, `context_length`, `emb_dim`, `n_heads`, `n_layers`,
`drop_rate`, `qkv_bias`; output head tied to token embedding when
`cfg.get("tie_embeddings", False)`.

## `book1/training.py`

Owner: `m07_03_pretraining` · Test: `tests/book1/test_training.py`

```python
def calc_loss_batch(input_batch, target_batch, model, device) -> torch.Tensor: ...
@torch.no_grad()
def calc_loss_loader(data_loader, model, device, num_batches: int | None = None) -> float: ...
@torch.no_grad()
def evaluate_model(model, train_loader, val_loader, device, eval_iter: int) -> tuple[float, float]: ...
def train_model_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs: int,
    eval_freq: int, eval_iter: int, start_context: str, tokenizer,
    max_new_tokens: int = 50,
) -> tuple[list[float], list[float]]: ...
```

Training order is `zero_grad -> forward -> backward -> step`; evaluation runs under
`no_grad` and moves batches with `.to(device)`.

## `book1/generate.py`

Owner: `m07_04_decoding` · Test: `tests/book1/test_generate.py`

```python
@torch.no_grad()
def generate(
    model, idx, max_new_tokens: int, context_size: int, temperature: float = 0.0,
    top_k: int | None = None, eos_id: int | None = None,
) -> torch.Tensor: ...
```

`temperature <= 0` is greedy; `top_k` filters before sampling; finished rows pad with
`eos_id`; returns `(B, T+generated)` int64.

## `book1/gpt2.py`

Owner: `m07_05_pretrained_weights` · Test: `tests/book1/test_gpt2.py`

```python
def assign(left: torch.Tensor, right: torch.Tensor) -> torch.nn.Parameter: ...
def download_and_load_gpt2(model_size, models_dir: Path) -> tuple[dict, dict]: ...
def load_weights_into_gpt(gpt: GPTModel, params: Mapping[str, torch.Tensor]) -> None: ...
```

Shapes are asserted before copying; transposed convolution-style weights are handled
explicitly; `FAST_DEMO` builds a tiny `.safetensors` checkpoint with the real key names.

## `book1/classification.py`

Owner: `m07_06_classification_finetuning` · Test: `tests/book1/test_classification.py`

```python
class SpamDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file: Path, tokenizer, max_length: int | None = None,
                 pad_token_id: int = 50256) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    # (ids int64 [T], label int64 scalar)

def replace_output_head(model: GPTModel, num_classes: int = 2) -> GPTModel: ...
```

CSV columns `label`/`text` (`ham`/`spam` -> 0/1); freezes the backbone and swaps
`out_head` for a fresh `nn.Linear(emb_dim, num_classes)`.

## `book1/instruction.py`

Owner: `m07_07_instruction_tuning` · Test: `tests/book1/test_instruction.py`

```python
class InstructionDataset(torch.utils.data.Dataset):
    def __init__(self, data: list[dict], tokenizer) -> None: ...
    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]: ...
    # (prompt_ids, full_ids); full_ids = prompt + response + <|endoftext|>

def custom_collate_fn(
    batch, pad_token_id: int = 50256, ignore_index: int = -100,
    allowed_max_length: int = 1024, device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

Dynamic padding to the batch maximum; target positions for prompt/pad are
`ignore_index`; truncates to `allowed_max_length`; both tensors moved to `device`.

## `book1/schedules.py`

Owner: `m02_04_schedules_debugging` · Test: `tests/book1/test_schedules.py`

```python
class WarmupCosineSchedule:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr: float = 0.0, base_lr: float | None = None) -> None: ...
    def step(self) -> float: ...
    def get_last_lr(self) -> list[float]: ...

def train_with_schedule(
    model, train_loader, val_loader, optimizer, scheduler, device,
    num_epochs: int, eval_freq: int, eval_iter: int, grad_clip: float | None = 1.0,
) -> tuple[list[float], list[float]]: ...
```

Linear warmup then cosine decay to `min_lr`; clips gradients before `step()`.

## `book1/lora.py`

Owner: `m07_08_lora` · Test: `tests/book1/test_lora.py`

```python
class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int = 8, alpha: float = 16.0,
                 dropout: float = 0.0) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...

def apply_lora(model, rank: int = 8, alpha: float = 16.0,
               target_names: tuple[str, ...] = ("W_query", "W_key", "W_value", "out_proj")) -> int: ...
def mark_only_lora_trainable(model) -> None: ...
def lora_parameters(model) -> list[torch.nn.Parameter]: ...
```

Base weights frozen; `A` is initialized with `torch.nn.init.kaiming_uniform_` and `B` with
zeros (the book's Listing E.5 convention), so the adapter starts as a no-op and output
equals `base(x)` at init.

---

## `book2/qwen3_layers.py`

Owner: `m06_05_qwen3_primitives` · Test: `tests/book2/test_qwen3_layers.py`

```python
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None: ...

class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 1_000_000.0) -> None: ...
    def forward(self, x, position_ids=None, start_pos: int = 0) -> torch.Tensor: ...

class SwiGLU(torch.nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None: ...

class GroupedQueryAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 max_seq_len: int, rope_theta: float = 1_000_000.0,
                 qk_norm: bool = True, dropout: float = 0.0) -> None: ...
    def forward(self, x, position_ids=None, start_pos: int = 0,
                kv_cache=None, layer_idx: int = 0,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor: ...
```

`x (B,T,d_model) -> (B,T,d_model)`; RoPE input `(B,H,T,D)`; `H_kv` divides `H`;
K/V are expanded with `repeat_interleave`; QK-Norm applies RMSNorm per head.

## `book2/qwen3_model.py`

Owner: `m06_06_qwen3_model` · Test: `tests/book2/test_qwen3_model.py`

```python
class Qwen3Block(torch.nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None: ...

class Qwen3Model(torch.nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None: ...
    def forward(self, in_idx, position_ids=None, start_pos: int = 0,
                kv_cache=None, attention_mask: torch.Tensor | None = None) -> torch.Tensor: ...
    # (B,T) int64 -> (B,T,V) float32

def count_parameters(model, trainable_only: bool = False) -> int: ...
```

`cfg`: `vocab_size`, `context_length`, `emb_dim`, `n_heads`, `n_kv_heads`,
`head_dim`, `n_layers`, `drop_rate`, `rope_theta`, `qk_norm`, `tie_embeddings`.

## `book2/verifier.py`

Owner: `m09_03_math_verifier` · Test: `tests/book2/test_verifier.py`

```python
def extract_boxed(text: str) -> str | None: ...
def normalize_answer(text: str) -> str: ...

class MathVerifier:
    def __init__(self, timeout_s: float = 2.0) -> None: ...
    def verify(self, predicted: str, reference: str) -> bool: ...
    def canonical(self, text: str) -> str | None: ...
```

Handles integers, decimals, fractions, and simple symbolic expressions via `sympy`;
never raises on unparseable input; bounded by `timeout_s`.

## `book2/sampling.py`

Owner: `m09_04_inference_scaling` · Test: `tests/book2/test_sampling.py`

```python
def apply_temperature(logits, temperature: float) -> torch.Tensor: ...
def top_k_filter(logits, k: int) -> torch.Tensor: ...
def top_p_filter(logits, p: float) -> torch.Tensor: ...
def sample_next_token(logits, temperature: float = 1.0, top_k: int | None = None,
                      top_p: float | None = None) -> torch.Tensor: ...
# logits (B,V) -> (B,1) int64; temperature <= 0 means greedy
```

Filters never mutate their input; invalid `k`/`p` raise `ValueError`.

## `book2/scoring.py`

Owner: `m09_05_logprob_refinement` · Test: `tests/book2/test_scoring.py`

```python
@torch.no_grad()
def token_logprobs(model, input_ids, *, device="cpu") -> torch.Tensor: ...   # (B,T-1)
@torch.no_grad()
def sequence_logprob(model, prompt_ids, completion_ids, *, device="cpu") -> torch.Tensor: ...
def sequence_entropy(logits) -> torch.Tensor: ...                            # (B,)
@torch.no_grad()
def score_completion(model, prompt_ids, completion_ids, device="cpu") -> dict: ...
# {"logprob": float, "length": int, "perplexity": float}
```

## `book2/grpo.py`

Owner: `m09_06_grpo` · Test: `tests/book2/test_grpo.py`

```python
def group_advantages(rewards: torch.Tensor) -> torch.Tensor: ...  # (G,) z-score
def clipped_policy_loss(ratios, advantages, clip_eps: float = 0.2) -> torch.Tensor: ...
def grpo_loss(logprobs, old_logprobs, advantages, mask, *, clip_eps: float = 0.2,
              kl_coef: float = 0.0, ref_logprobs=None) -> tuple[torch.Tensor, dict]: ...
# logprobs (G,T), advantages (G,), mask (G,T) bool
# returns (loss, {"clip_fraction", "approx_kl", "entropy"})
```

## `book2/grpo_stable.py`

Owner: `m09_07_grpo_stabilization` · Test: `tests/book2/test_grpo_stable.py`

```python
class GRPOTrainer:
    def __init__(self, policy, ref_policy, optimizer, verifier, cfg: Mapping[str, Any]) -> None: ...
    def train_step(self, problems: list[dict]) -> dict: ...
    def state_dict(self) -> dict: ...
# {"loss", "reward_mean", "reward_std", "advantage_mean", "advantage_std",
#  "entropy", "clip_fraction", "approx_kl", "grad_norm"}
```

`cfg`: `group_size`, `clip_eps`, `kl_coef`, `temperature`, `top_p`,
`max_new_tokens`, `entropy_coef`, `max_grad_norm`.

## `book2/distill.py`

Owner: `m09_08_distillation` · Test: `tests/book2/test_distill.py`

```python
def distillation_loss(student_logits, teacher_logits, labels, *,
                      temperature: float = 2.0, alpha: float = 0.5) -> torch.Tensor: ...
@torch.no_grad()
def teacher_completions(teacher, tokenizer, problems, *, max_new_tokens: int = 256,
                        device="cpu") -> list[dict]: ...
def distill_step(student, teacher, batch, optimizer, *, temperature: float = 2.0,
                 alpha: float = 0.5) -> dict: ...
```

`student/teacher logits (B,T,V)`, `labels (B,T)` int64; `alpha` weights hard vs soft.

## `book2/kv_cache.py`

Owner: `m10_01_kv_cache_compile` · Test: `tests/book2/test_kv_cache.py`

```python
class KVCache:
    def __init__(self, n_layers: int, batch_size: int, num_kv_heads: int,
                 max_seq_len: int, head_dim: int, dtype=torch.float32, device="cpu") -> None: ...
    @property
    def seq_len(self) -> int: ...
    def update(self, layer_idx: int, k, v, start_pos: int) -> tuple[torch.Tensor, torch.Tensor]: ...
    def reset(self) -> None: ...
```

Buffers `(n_layers, B, H_kv, max_seq_len, D)`; `update` writes in place into
`[start_pos : start_pos + T]` and raises `ValueError` on overflow.

## `book2/batching.py`

Owner: `m10_02_batching_throughput` · Test: `tests/book2/test_batching.py`

```python
def left_pad_batch(sequences: list[list[int]], pad_token_id: int,
                   device="cpu") -> tuple[torch.Tensor, torch.Tensor]: ...
# (ids (B,Tmax) int64, attention_mask (B,Tmax) bool; True = real token)

@torch.no_grad()
def batched_generate(model, tokenizer, prompts: list[str], *, batch_size: int = 4,
                     max_new_tokens: int = 256, temperature: float = 0.0,
                     top_p: float = 1.0, device="cpu") -> list[str]: ...
```

## `book2/chat.py`

Owner: `m10_03_chat_capstone` · Test: `tests/book2/test_chat.py`

```python
def format_chat_prompt(messages: Sequence[Mapping[str, str]], system: str | None = None) -> str: ...

class ChatSession:
    def __init__(self, model, tokenizer, system: str | None = None,
                 max_new_tokens: int = 256, temperature: float = 0.7,
                 top_p: float = 0.9, device="cpu") -> None: ...
    def send(self, message: str) -> str: ...
    def reset(self) -> None: ...
```

`format_chat_prompt` renders deterministic ChatML-style text; `ChatSession` keeps at
most the last 6 turns and never imports `chainlit` at module import time.

---

## Config schema reference

```python
GPT_CFG = {                       # book1/gpt.py, book1/modules.py
    "vocab_size": 50257, "context_length": 1024, "emb_dim": 768,
    "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False,
}

QWEN3_CFG = {                     # book2/qwen3_model.py
    "vocab_size": 151936, "context_length": 4096, "emb_dim": 1024,
    "n_heads": 16, "n_kv_heads": 4, "head_dim": 64, "n_layers": 12,
    "drop_rate": 0.0, "rope_theta": 1_000_000.0, "qk_norm": True,
    "tie_embeddings": False,
}

GRPO_CFG = {                      # book2/grpo_stable.py
    "group_size": 4, "clip_eps": 0.2, "kl_coef": 0.04, "temperature": 1.0,
    "top_p": 1.0, "max_new_tokens": 256, "entropy_coef": 0.0, "max_grad_norm": 1.0,
}
```

`FAST_DEMO` notebooks may shrink these values but must keep the same key names and
the same forward code path.
