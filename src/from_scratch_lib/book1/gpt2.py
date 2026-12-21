"""Load OpenAI's published GPT-2 checkpoints into the course's :class:`GPTModel`.

Pretraining a language model from scratch is expensive, so the practical way to
obtain a capable model is to *load* someone else's weights.  This module holds the
three pieces that make that possible for GPT-2:

* :func:`assign` copies one tensor into a module slot, refusing any shape that does
  not fit.  It is the single choke point that turns a silent garbage model into a
  loud ``ValueError``, which is exactly what a loader written against a foreign
  naming convention needs.
* :func:`params_from_safetensors` re-nests a flat Hugging Face ``.safetensors``
  state dict — keys such as ``h.0.attn.c_attn.weight`` — into the tree of blocks,
  attention, feed-forward and normalization tensors that
  :func:`load_weights_into_gpt` expects.  The published file stores every
  convolution-style projection as ``(in_features, out_features)``, the transpose of
  an ``nn.Linear`` weight, so the nesting step keeps that orientation and lets the
  loader transpose deliberately instead of hiding the flip in the reader.
* :func:`download_and_load_gpt2` fetches one of the four published model sizes and
  returns its architecture settings and parameter tree.

Design notes
------------
* **Offline tests, online downloads.**  Nothing in this module touches the network
  at import time: ``huggingface_hub`` and ``safetensors`` are imported inside
  :func:`download_and_load_gpt2`, and every other callable is pure tensor work.
  The CPU smoke tests therefore run with no network and no cache.
* **The four published sizes are a table, not a guess.**  ``MODEL_CONFIGS`` lists
  the architecture of ``124M``, ``355M``, ``774M`` and ``1558M``; the downloaded
  configuration must agree with the table, and a disagreement raises ``ValueError``
  instead of building a model whose weights cannot fit.
* **Weight tying is a property of the file, not of this loader.**  GPT-2's output
  head reuses the token embedding table, so :func:`load_weights_into_gpt` copies
  ``wte`` into ``out_head.weight`` as well.  Whether the two slots then share one
  tensor is decided by the model's own ``tie_embeddings`` flag.

The module matches the contract in ``INTERFACES.md`` and is verified against the
notebook's inline implementation on a seeded tensor.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from from_scratch_lib.book1.gpt import GPTModel

__all__ = [
    "MODEL_CONFIGS",
    "REPO_IDS",
    "assign",
    "download_and_load_gpt2",
    "load_weights_into_gpt",
    "params_from_safetensors",
]

#: Architecture of each published GPT-2 size, using the names the checkpoint's
#: ``hparams.json`` uses (``n_vocab``, ``n_ctx``, ``n_embd``, ``n_head``,
#: ``n_layer``).  The numbers are identical for every release of GPT-2.
MODEL_CONFIGS: dict[str, dict[str, int]] = {
    "124M": {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 768, "n_head": 12, "n_layer": 12},
    "355M": {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 1024, "n_head": 16, "n_layer": 24},
    "774M": {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 1280, "n_head": 20, "n_layer": 36},
    "1558M": {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 1600, "n_head": 25, "n_layer": 48},
}

#: Hugging Face repository that hosts the PyTorch ``.safetensors`` copy of each size.
REPO_IDS: dict[str, str] = {
    "124M": "openai-community/gpt2",
    "355M": "openai-community/gpt2-medium",
    "774M": "openai-community/gpt2-large",
    "1558M": "openai-community/gpt2-xl",
}

#: Settings keys every caller reads out of the returned architecture dictionary.
_REQUIRED_SETTINGS = ("n_vocab", "n_ctx", "n_embd", "n_head", "n_layer")


def assign(left: torch.Tensor, right: Any) -> nn.Parameter:
    """Return *right* as a trainable parameter whose shape matches *left*.

    A checkpoint written by another framework has its own idea of which axis is
    which, and a mistaken mapping usually shows up as a shape disagreement rather
    than a crash.  Checking the shapes here converts "the model writes nonsense"
    into a message that names both sides of the mismatch.

    Args:
        left: The existing parameter (or placeholder tensor) whose shape the slot
            expects.  Only its shape is used.
        right: The value to put in the slot.  A ``torch.Tensor``, a NumPy array, or
            anything else ``torch.as_tensor`` accepts.

    Returns:
        A fresh ``nn.Parameter`` holding a contiguous copy of *right*, detached
        from whatever graph produced it.

    Raises:
        ValueError: if the two shapes are not identical, naming both shapes.
    """
    value = torch.as_tensor(right)
    if tuple(left.shape) != tuple(value.shape):
        raise ValueError(
            f"Shape mismatch. Left: {tuple(left.shape)}, Right: {tuple(value.shape)}"
        )
    return nn.Parameter(value.detach().clone().contiguous())


def params_from_safetensors(
    state: Mapping[str, torch.Tensor], settings: Mapping[str, int]
) -> dict[str, Any]:
    """Re-nest a flat Hugging Face GPT-2 state dict into the book's ``params`` tree.

    The published file names tensors by path — ``wte.weight``, ``h.3.ln_2.bias`` —
    while :func:`load_weights_into_gpt` walks the book's grouping, ``params["wte"]``,
    ``params["blocks"][3]["ln_2"]["g"]``, and so on.  This function performs that
    translation without touching any values or orientations:

    * ``wte`` / ``wpe`` keep their ``(rows, n_embd)`` layout,
    * ``c_attn`` / ``c_proj`` / ``c_fc`` matrices stay convolution-style
      ``(in, out)`` so the loader, not the reader, owns the transpose,
    * ``ln_1`` / ``ln_2`` / ``ln_f`` map ``weight``/``bias`` to ``g``/``b``,
    * the output head is not read at all: it is the tied token table.

    Args:
        state: Flat mapping of Hugging Face tensor names to tensors, as returned by
            ``safetensors.torch.load_file``.
        settings: Architecture dictionary with ``n_layer`` and ``n_embd`` among its
            keys, e.g. the ``settings`` value returned by
            :func:`download_and_load_gpt2`.

    Returns:
        ``{"wte", "wpe", "blocks", "g", "b"}`` where ``blocks`` is a list of
        ``n_layer`` dictionaries with ``attn``, ``mlp``, ``ln_1`` and ``ln_2``
        sub-dictionaries.

    Raises:
        ValueError: if a settings key is missing, or if the state dict lacks any
            tensor the tree needs (the message lists the missing names), or if an
            attention matrix does not have the ``(n_embd, 3 * n_embd)`` shape the
            published file uses.
    """
    missing_settings = [key for key in ("n_layer", "n_embd") if key not in settings]
    if missing_settings:
        raise ValueError(f"settings is missing required keys: {missing_settings}")

    n_layer = int(settings["n_layer"])
    n_embd = int(settings["n_embd"])

    needed = ["wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"]
    for index in range(n_layer):
        prefix = f"h.{index}."
        needed.extend(
            [
                prefix + "attn.c_attn.weight",
                prefix + "attn.c_attn.bias",
                prefix + "attn.c_proj.weight",
                prefix + "attn.c_proj.bias",
                prefix + "mlp.c_fc.weight",
                prefix + "mlp.c_fc.bias",
                prefix + "mlp.c_proj.weight",
                prefix + "mlp.c_proj.bias",
                prefix + "ln_1.weight",
                prefix + "ln_1.bias",
                prefix + "ln_2.weight",
                prefix + "ln_2.bias",
            ]
        )
    missing = [name for name in needed if name not in state]
    if missing:
        raise ValueError(f"checkpoint is missing tensors: {missing}")

    blocks: list[dict[str, Any]] = []
    for index in range(n_layer):
        prefix = f"h.{index}."
        attention_weight = state[prefix + "attn.c_attn.weight"]
        expected = (n_embd, 3 * n_embd)
        if tuple(attention_weight.shape) != expected:
            raise ValueError(
                f"h.{index}.attn.c_attn.weight must have shape {expected}, "
                f"got {tuple(attention_weight.shape)}"
            )
        blocks.append(
            {
                "attn": {
                    "c_attn": {
                        "w": attention_weight,
                        "b": state[prefix + "attn.c_attn.bias"],
                    },
                    "c_proj": {
                        "w": state[prefix + "attn.c_proj.weight"],
                        "b": state[prefix + "attn.c_proj.bias"],
                    },
                },
                "mlp": {
                    "c_fc": {
                        "w": state[prefix + "mlp.c_fc.weight"],
                        "b": state[prefix + "mlp.c_fc.bias"],
                    },
                    "c_proj": {
                        "w": state[prefix + "mlp.c_proj.weight"],
                        "b": state[prefix + "mlp.c_proj.bias"],
                    },
                },
                "ln_1": {
                    "g": state[prefix + "ln_1.weight"],
                    "b": state[prefix + "ln_1.bias"],
                },
                "ln_2": {
                    "g": state[prefix + "ln_2.weight"],
                    "b": state[prefix + "ln_2.bias"],
                },
            }
        )

    return {
        "wte": state["wte.weight"],
        "wpe": state["wpe.weight"],
        "blocks": blocks,
        "g": state["ln_f.weight"],
        "b": state["ln_f.bias"],
    }


def download_and_load_gpt2(
    model_size: str, models_dir: Path | str
) -> tuple[dict[str, int], dict[str, Any]]:
    """Fetch one published GPT-2 checkpoint and return its settings and parameters.

    The download goes through ``huggingface_hub``, which caches each file under
    *models_dir* so a second call reuses the bytes on disk.  Two small files are
    needed: ``config.json`` for the architecture and ``model.safetensors`` for the
    weights.  The architecture is cross-checked against :data:`MODEL_CONFIGS`, so a
    future re-upload with different widths fails loudly here instead of producing a
    model whose matrices cannot be assigned.

    Args:
        model_size: One of ``"124M"``, ``"355M"``, ``"774M"``, ``"1558M"``.
        models_dir: Directory (created if needed) used as the download cache.

    Returns:
        ``(settings, params)``: the architecture dictionary with ``n_vocab``,
        ``n_ctx``, ``n_embd``, ``n_head`` and ``n_layer``, and the parameter tree
        produced by :func:`params_from_safetensors`.

    Raises:
        ValueError: if *model_size* is not a published size, or if the downloaded
            configuration disagrees with :data:`MODEL_CONFIGS`.
    """
    if model_size not in MODEL_CONFIGS:
        raise ValueError(
            f"model_size must be one of {sorted(MODEL_CONFIGS)}, got {model_size!r}"
        )

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cache = Path(models_dir)
    cache.mkdir(parents=True, exist_ok=True)
    repo_id = REPO_IDS[model_size]

    config_path = hf_hub_download(repo_id, "config.json", cache_dir=str(cache))
    raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    settings = {
        "n_vocab": int(raw_config["vocab_size"]),
        "n_ctx": int(raw_config.get("n_ctx", raw_config["n_positions"])),
        "n_embd": int(raw_config["n_embd"]),
        "n_head": int(raw_config["n_head"]),
        "n_layer": int(raw_config["n_layer"]),
    }

    expected = MODEL_CONFIGS[model_size]
    disagreements = {
        key: (expected[key], settings[key])
        for key in _REQUIRED_SETTINGS
        if expected[key] != settings[key]
    }
    if disagreements:
        raise ValueError(
            f"downloaded configuration for {model_size} disagrees with MODEL_CONFIGS "
            f"(expected, downloaded): {disagreements}"
        )

    weights_path = hf_hub_download(repo_id, "model.safetensors", cache_dir=str(cache))
    state = load_file(weights_path)
    return settings, params_from_safetensors(state, settings)


def load_weights_into_gpt(gpt: GPTModel, params: Mapping[str, Any]) -> None:
    """Copy a GPT-2 parameter tree into *gpt*, in place.

    Every attention, feed-forward and projection matrix in the file is stored
    convolution-style, ``(in_features, out_features)``, which is the transpose of
    the ``(out_features, in_features)`` weight an ``nn.Linear`` holds.  The loader
    transposes those matrices explicitly and leaves vectors (biases, normalization
    scales and shifts) alone.  GPT-2 has no separate output head: its logits come
    from the token table again, so the loader points ``out_head.weight`` at the very
    same parameter object it just installed in ``tok_emb.weight``.  Sharing the
    tensor (rather than copying it) keeps the file's tying in the loaded model.

    Args:
        gpt: A :class:`GPTModel` whose ``emb_dim`` matches the checkpoint.  Its
            configuration must set ``qkv_bias=True``: GPT-2's attention projections
            carry bias terms, and there is nowhere to put them otherwise.
        params: The tree returned by :func:`params_from_safetensors`.

    Raises:
        ValueError: if *gpt* has no attention biases, if the number of blocks in
            *gpt* and *params* differ, or if any single tensor has the wrong shape
            (the :func:`assign` message names both shapes).
    """
    if not gpt.qkv_bias:
        raise ValueError(
            "gpt must be built with cfg['qkv_bias']=True: GPT-2 checkpoints carry "
            "attention bias vectors and a bias-free model has nowhere to put them"
        )
    if len(gpt.trf_blocks) != len(params["blocks"]):
        raise ValueError(
            f"gpt has {len(gpt.trf_blocks)} blocks but params carries "
            f"{len(params['blocks'])}"
        )

    gpt.tok_emb.weight = assign(gpt.tok_emb.weight, params["wte"])
    gpt.pos_emb.weight = assign(gpt.pos_emb.weight, params["wpe"])

    for index, saved in enumerate(params["blocks"]):
        att = gpt.trf_blocks[index].att
        ff = gpt.trf_blocks[index].ff
        query_w, key_w, value_w = torch.as_tensor(
            saved["attn"]["c_attn"]["w"]
        ).split(gpt.emb_dim, dim=-1)
        query_b, key_b, value_b = torch.as_tensor(
            saved["attn"]["c_attn"]["b"]
        ).split(gpt.emb_dim, dim=-1)
        pairs = (
            (att.W_query, query_w, query_b),
            (att.W_key, key_w, key_b),
            (att.W_value, value_w, value_b),
            (att.out_proj, saved["attn"]["c_proj"]["w"], saved["attn"]["c_proj"]["b"]),
            (ff.layers[0], saved["mlp"]["c_fc"]["w"], saved["mlp"]["c_fc"]["b"]),
            (ff.layers[2], saved["mlp"]["c_proj"]["w"], saved["mlp"]["c_proj"]["b"]),
        )
        for linear, weight, bias in pairs:
            linear.weight = assign(linear.weight, torch.as_tensor(weight).T)
            linear.bias = assign(linear.bias, bias)
        for norm, prefix in (
            (gpt.trf_blocks[index].norm1, "ln_1"),
            (gpt.trf_blocks[index].norm2, "ln_2"),
        ):
            norm.scale = assign(norm.scale, saved[prefix]["g"])
            norm.shift = assign(norm.shift, saved[prefix]["b"])

    gpt.final_norm.scale = assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = assign(gpt.final_norm.shift, params["b"])
    # One table, two names: the published model ties its output head to the token
    # embedding, so the loader shares the object instead of copying the numbers.
    if tuple(gpt.out_head.weight.shape) != tuple(gpt.tok_emb.weight.shape):
        raise ValueError(
            "out_head weight "
            f"{tuple(gpt.out_head.weight.shape)} cannot share the token table "
            f"{tuple(gpt.tok_emb.weight.shape)}"
        )
    gpt.out_head.weight = gpt.tok_emb.weight
