"""CPU smoke tests for :mod:`from_scratch_lib.book1.gpt2`.

These tests import the module itself (never the notebook) and pin down the contract
``INTERFACES.md`` promises: a shape-checked :func:`assign`, a reader that re-nests a
flat Hugging Face GPT-2 state dict, and a loader that transposes the published
convolution-style matrices into an ``nn.Linear`` model while sharing the token table
with the output head.

Everything here is offline and CPU-only: the downloader is exercised only through
its argument validation, and the round trip writes a tiny ``.safetensors`` file into
pytest's ``tmp_path`` in exactly the layout the real GPT-2 file uses.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from from_scratch_lib.book1.gpt import GPTModel
from from_scratch_lib.book1.gpt2 import (
    MODEL_CONFIGS,
    REPO_IDS,
    assign,
    download_and_load_gpt2,
    load_weights_into_gpt,
    params_from_safetensors,
)

VOCAB = 12
CONTEXT = 8
EMB_DIM = 8
HEADS = 2
LAYERS = 2


def build_config(**overrides: Any) -> dict[str, Any]:
    """Return a tiny GPT configuration shaped like a GPT-2 checkpoint's."""
    config: dict[str, Any] = {
        "vocab_size": VOCAB,
        "context_length": CONTEXT,
        "emb_dim": EMB_DIM,
        "n_heads": HEADS,
        "n_layers": LAYERS,
        "drop_rate": 0.0,
        "qkv_bias": True,
        "tie_embeddings": True,
    }
    config.update(overrides)
    return config


def build_model(**overrides: Any) -> GPTModel:
    """Return a tiny GPT-2-shaped model in evaluation mode."""
    model = GPTModel(build_config(**overrides))
    model.eval()
    return model


def tiny_settings() -> dict[str, int]:
    """The ``settings`` dictionary a tiny GPT-2 checkpoint would carry."""
    return {
        "n_vocab": VOCAB,
        "n_ctx": CONTEXT,
        "n_embd": EMB_DIM,
        "n_head": HEADS,
        "n_layer": LAYERS,
    }


def prompt(rows: int = 2, length: int = 4, seed: int = 7) -> torch.Tensor:
    """A deterministic batch of token ids inside the tiny vocabulary."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (rows, length), dtype=torch.int64, generator=generator)


def to_flat_state(model: GPTModel) -> dict[str, torch.Tensor]:
    """Export *model* in the published GPT-2 file layout.

    This is the inverse of :func:`params_from_safetensors` plus
    :func:`load_weights_into_gpt`: attention and feed-forward matrices are written
    ``(in, out)`` (convolution-style), normalization ``weight``/``bias`` become
    ``ln_*.weight``/``ln_*.bias``, and the output head is *not* written because the
    published file ties it to ``wte.weight``.
    """
    state = model.state_dict()
    flat: dict[str, torch.Tensor] = {
        "wte.weight": state["tok_emb.weight"],
        "wpe.weight": state["pos_emb.weight"],
        "ln_f.weight": state["final_norm.scale"],
        "ln_f.bias": state["final_norm.shift"],
    }
    for index in range(model.n_layers):
        prefix = f"h.{index}."
        att = f"trf_blocks.{index}.att"
        ff = f"trf_blocks.{index}.ff"
        flat[prefix + "attn.c_attn.weight"] = torch.cat(
            [
                state[att + ".W_query.weight"].T,
                state[att + ".W_key.weight"].T,
                state[att + ".W_value.weight"].T,
            ],
            dim=-1,
        )
        flat[prefix + "attn.c_attn.bias"] = torch.cat(
            [
                state[att + ".W_query.bias"],
                state[att + ".W_key.bias"],
                state[att + ".W_value.bias"],
            ],
            dim=-1,
        )
        flat[prefix + "attn.c_proj.weight"] = state[att + ".out_proj.weight"].T
        flat[prefix + "attn.c_proj.bias"] = state[att + ".out_proj.bias"]
        flat[prefix + "mlp.c_fc.weight"] = state[ff + ".layers.0.weight"].T
        flat[prefix + "mlp.c_fc.bias"] = state[ff + ".layers.0.bias"]
        flat[prefix + "mlp.c_proj.weight"] = state[ff + ".layers.2.weight"].T
        flat[prefix + "mlp.c_proj.bias"] = state[ff + ".layers.2.bias"]
        flat[prefix + "ln_1.weight"] = state[f"trf_blocks.{index}.norm1.scale"]
        flat[prefix + "ln_1.bias"] = state[f"trf_blocks.{index}.norm1.shift"]
        flat[prefix + "ln_2.weight"] = state[f"trf_blocks.{index}.norm2.scale"]
        flat[prefix + "ln_2.bias"] = state[f"trf_blocks.{index}.norm2.shift"]
    return {name: tensor.detach().clone().contiguous() for name, tensor in flat.items()}


def checkpoint_round_trip(tmp_path: Any, model: GPTModel) -> GPTModel:
    """Write *model* as a checkpoint, read it back, and load it into a fresh model."""
    path = tmp_path / "tiny_gpt2.safetensors"
    save_file(to_flat_state(model), path)
    params = params_from_safetensors(load_file(path), tiny_settings())
    reloaded = build_model()
    load_weights_into_gpt(reloaded, params)
    return reloaded


# ---------------------------------------------------------------------------
# assign: the one shape-checked copy
# ---------------------------------------------------------------------------
def test_assign_returns_a_trainable_parameter_with_the_same_values() -> None:
    left = torch.zeros(4, 3)
    right = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    parameter = assign(left, right)
    assert isinstance(parameter, torch.nn.Parameter)
    assert parameter.requires_grad
    assert parameter.shape == (4, 3)
    assert torch.equal(parameter.detach(), right)
    assert parameter.is_contiguous()


def test_assign_accepts_a_numpy_array() -> None:
    right = np.arange(6, dtype=np.float32).reshape(2, 3)
    parameter = assign(torch.zeros(2, 3), right)
    assert isinstance(parameter, torch.nn.Parameter)
    assert parameter.dtype == torch.float32
    assert torch.equal(parameter.detach(), torch.from_numpy(right))


def test_assign_copies_instead_of_aliasing_the_source() -> None:
    right = torch.ones(2, 2)
    parameter = assign(torch.zeros(2, 2), right)
    right.add_(5.0)
    assert torch.equal(parameter.detach(), torch.ones(2, 2))


def test_assign_names_both_shapes_when_they_disagree() -> None:
    with pytest.raises(ValueError, match=r"Shape mismatch. Left: \(8, 8\), Right: \(8, 4\)"):
        assign(torch.zeros(8, 8), torch.zeros(8, 4))


# ---------------------------------------------------------------------------
# params_from_safetensors: flat names in, the book's tree out
# ---------------------------------------------------------------------------
def test_the_tree_has_the_documented_keys_and_block_count() -> None:
    params = params_from_safetensors(to_flat_state(build_model()), tiny_settings())
    assert sorted(params) == ["b", "blocks", "g", "wpe", "wte"]
    assert len(params["blocks"]) == LAYERS
    assert sorted(params["blocks"][0]) == ["attn", "ln_1", "ln_2", "mlp"]
    assert sorted(params["blocks"][0]["attn"]["c_attn"]) == ["b", "w"]
    assert tuple(params["wte"].shape) == (VOCAB, EMB_DIM)
    assert tuple(params["wpe"].shape) == (CONTEXT, EMB_DIM)
    assert tuple(params["g"].shape) == (EMB_DIM,)


def test_convolution_style_matrices_keep_their_file_orientation() -> None:
    flat = to_flat_state(build_model())
    params = params_from_safetensors(flat, tiny_settings())
    assert tuple(params["blocks"][0]["attn"]["c_attn"]["w"].shape) == (EMB_DIM, 3 * EMB_DIM)
    assert tuple(params["blocks"][0]["mlp"]["c_fc"]["w"].shape) == (EMB_DIM, 4 * EMB_DIM)
    assert tuple(params["blocks"][0]["mlp"]["c_proj"]["w"].shape) == (4 * EMB_DIM, EMB_DIM)
    assert torch.equal(params["blocks"][0]["ln_1"]["g"], flat["h.0.ln_1.weight"])


def test_a_missing_tensor_is_named() -> None:
    flat = to_flat_state(build_model())
    del flat["h.1.ln_2.bias"]
    with pytest.raises(ValueError, match="checkpoint is missing tensors"):
        params_from_safetensors(flat, tiny_settings())


def test_a_wrong_attention_matrix_shape_is_rejected() -> None:
    flat = to_flat_state(build_model())
    flat["h.0.attn.c_attn.weight"] = torch.zeros(EMB_DIM, EMB_DIM)
    with pytest.raises(ValueError, match="must have shape"):
        params_from_safetensors(flat, tiny_settings())


def test_settings_without_a_width_is_rejected() -> None:
    with pytest.raises(ValueError, match="settings is missing required keys"):
        params_from_safetensors(to_flat_state(build_model()), {"n_layer": LAYERS})


# ---------------------------------------------------------------------------
# load_weights_into_gpt: the values survive the rename and the transpose
# ---------------------------------------------------------------------------
def test_loaded_logits_match_the_source_model(tmp_path: Any) -> None:
    model = build_model()
    reloaded = checkpoint_round_trip(tmp_path, model)
    batch = prompt()
    with torch.no_grad():
        expected = model(batch)
        actual = reloaded(batch)
    assert tuple(actual.shape) == (2, 4, VOCAB)
    assert torch.equal(actual, expected)


def test_the_output_head_shares_the_token_table(tmp_path: Any) -> None:
    reloaded = checkpoint_round_trip(tmp_path, build_model())
    assert reloaded.out_head.weight is reloaded.tok_emb.weight


def test_loading_an_untied_model_still_ties_the_head(tmp_path: Any) -> None:
    reloaded = checkpoint_round_trip(tmp_path, build_model(tie_embeddings=False))
    assert reloaded.out_head.weight is reloaded.tok_emb.weight
    assert reloaded.out_head.weight.shape == (VOCAB, EMB_DIM)


def test_a_bias_free_model_is_rejected() -> None:
    params = params_from_safetensors(to_flat_state(build_model()), tiny_settings())
    bias_free = build_model(qkv_bias=False)
    with pytest.raises(ValueError, match="qkv_bias"):
        load_weights_into_gpt(bias_free, params)


def test_a_block_count_mismatch_is_rejected() -> None:
    params = params_from_safetensors(to_flat_state(build_model()), tiny_settings())
    shallow = build_model(n_layers=1)
    with pytest.raises(ValueError, match="gpt has 1 blocks but params carries 2"):
        load_weights_into_gpt(shallow, params)


def test_a_single_wrongly_shaped_source_tensor_is_named() -> None:
    model = build_model()
    params = params_from_safetensors(to_flat_state(model), tiny_settings())
    params["g"] = torch.zeros(EMB_DIM + 1)
    with pytest.raises(ValueError, match=r"Shape mismatch. Left: \(8,\), Right: \(9,\)"):
        load_weights_into_gpt(build_model(), params)


def test_loading_twice_gives_the_same_logits(tmp_path: Any) -> None:
    model = build_model()
    first = checkpoint_round_trip(tmp_path, model)
    second = checkpoint_round_trip(tmp_path, model)
    batch = prompt()
    with torch.no_grad():
        assert torch.equal(first(batch), second(batch))


def test_loaded_parameters_stay_trainable_with_gradients(tmp_path: Any) -> None:
    reloaded = checkpoint_round_trip(tmp_path, build_model())
    logits = reloaded(prompt())
    logits.sum().backward()
    assert reloaded.tok_emb.weight.requires_grad
    assert reloaded.tok_emb.weight.grad is not None
    assert bool(torch.isfinite(reloaded.tok_emb.weight.grad).all())


# ---------------------------------------------------------------------------
# Published-size tables and the downloader's argument validation
# ---------------------------------------------------------------------------
def test_the_published_size_tables_agree() -> None:
    assert sorted(MODEL_CONFIGS) == ["124M", "1558M", "355M", "774M"]
    assert sorted(REPO_IDS) == sorted(MODEL_CONFIGS)
    assert MODEL_CONFIGS["124M"] == {
        "n_vocab": 50257,
        "n_ctx": 1024,
        "n_embd": 768,
        "n_head": 12,
        "n_layer": 12,
    }
    assert [MODEL_CONFIGS[size]["n_layer"] for size in ("124M", "355M", "774M", "1558M")] == [
        12,
        24,
        36,
        48,
    ]


@pytest.mark.parametrize("model_size", ["9B", "124m", ""])
def test_an_unknown_model_size_is_rejected_before_any_download(model_size: str) -> None:
    with pytest.raises(ValueError, match="model_size must be one of"):
        download_and_load_gpt2(model_size, "unused-cache-directory")
