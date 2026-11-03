"""Layer-wise quantized checkpoint conversion for the MLX path (Phase 9).

Converts an existing FP16 split checkpoint into a quantized checkpoint
(8-bit or 4-bit) stored in a separate directory, one layer at a time (never
loading the whole model into memory). Each converted model gets a manifest
recording the quantization metadata.

The original FP16 checkpoints are left untouched.

Usage:
    from airllm.quantize_checkpoint import convert_checkpoint
    convert_checkpoint(
        checkpoint_path="/path/to/splitted_model",
        output_path="/path/to/splitted_model.8bit",
        bits=8,
        group_size=64,
        model_id="HuggingFaceTB/SmolLM-135M",
        architecture="LlamaForCausalLM",
        n_layers=30,
    )
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx

# Conversion version — bump if the format changes.
CONVERSION_VERSION = 1


def _quantize_tensor(w, bits: int, group_size: int):
    """Quantize a 2D weight matrix via mx.quantize.

    Returns a dict {'weight': uint32, 'scales': f32, 'biases': f32} suitable
    for nn.QuantizedLinear.update(), or the original tensor if not quantizable.
    """
    if getattr(w, "ndim", 0) < 2:
        return w  # 1D (e.g. RMSNorm weights) are not quantized.
    q = mx.quantize(w, bits=bits, group_size=group_size)
    return {"weight": q[0], "scales": q[1], "biases": q[2]}


def _quantize_state(state, bits: int, group_size: int):
    """Quantize a layer's state dict.

    The shard loaded via mx.load is a FLAT dict with torch-style keys
    (e.g. 'model.layers.0.self_attn.q_proj.weight'). Any 2D tensor is a Linear
    weight and is quantized; 1D tensors (RMSNorm weights) are left as-is.
    """
    if isinstance(state, dict):
        return {k: _quantize_state(v, bits, group_size) for k, v in state.items()}
    # A leaf tensor: quantize if 2D (Linear weight), else leave as-is.
    if getattr(state, "ndim", 0) >= 2:
        return _quantize_tensor(state, bits, group_size)
    return state


def _flatten_for_save(state, prefix=""):
    """Flatten a state dict into {'name': tensor} for np.savez.

    Handles quantized values which are dicts {'weight','scales','biases'}:
    they are flattened as '<name>.weight', '<name>.scales', '<name>.biases'.
    """
    out = {}
    if isinstance(state, dict):
        for k, v in state.items():
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.update(_flatten_for_save(v, name))
            else:
                out[name] = v
    return out


def _unflatten(flat: Dict[str, mx.array]):
    """Unflatten a flat {'a.b.c': tensor} dict into nested dicts."""
    root: dict = {}
    for name, tensor in flat.items():
        parts = name.split(".")
        node = root
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = tensor
    return root


def _build_manifest(
    model_id: str,
    architecture: str,
    n_layers: int,
    n_params: int,
    bits: int,
    group_size: int,
    scheme: str,
    tensor_names: List[str],
    tied_embeddings: bool,
    embed_name: str,
    lm_head_name: str,
    mlx_version: str,
) -> dict:
    """Build the checkpoint manifest (Phase 9.3)."""
    return {
        "conversion_version": CONVERSION_VERSION,
        "model_id": model_id,
        "architecture": architecture,
        "n_layers": n_layers,
        "n_params": n_params,
        "original_precision": "fp16",
        "quantization_bits": bits,
        "quantization_group_size": group_size,
        "quantization_scheme": scheme,
        "tensor_names": tensor_names,
        "tied_embeddings": tied_embeddings,
        "embedding_name": embed_name,
        "lm_head_name": lm_head_name,
        "mlx_version": mlx_version,
        "converted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def validate_manifest(manifest: dict) -> bool:
    """Validate a manifest before loading a quantized model (Phase 9.3)."""
    required = [
        "conversion_version", "model_id", "architecture", "n_layers",
        "n_params", "quantization_bits", "quantization_group_size",
        "quantization_scheme", "tensor_names", "tied_embeddings",
        "embedding_name", "lm_head_name", "mlx_version",
    ]
    for key in required:
        if key not in manifest:
            raise ValueError(f"Manifest missing required field: {key}")
    if manifest["quantization_bits"] not in (4, 8):
        raise ValueError(f"Unsupported quantization_bits: {manifest['quantization_bits']}")
    return True


def convert_checkpoint(
    checkpoint_path: str,
    output_path: str,
    bits: int,
    group_size: int = 64,
    model_id: str = "unknown",
    architecture: str = "unknown",
    n_layers: int = 0,
    n_params: int = 0,
    tied_embeddings: bool = True,
    embed_name: str = "model.embed_tokens.",
    lm_head_name: str = "lm_head.",
    scheme: str = "affine",
) -> dict:
    """Convert an FP16 split checkpoint to a quantized checkpoint.

    Processes one layer at a time (never loads the whole model). Returns the
    manifest dict. Raises on failure (no silent swallowing).
    """
    src = Path(checkpoint_path)
    dst = Path(output_path)
    if not src.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    mlx_version = getattr(mx, "__version__", "unknown")

    # Discover layer shards (model.layers.<N>.mlx.npz).
    shard_files = sorted(
        [p for p in src.glob("model.layers.*.mlx.npz")],
        key=lambda p: int(p.name.split(".")[2]),
    )
    if not shard_files:
        raise FileNotFoundError(f"No layer shards found in {src}")

    tensor_names = []
    converted_layers = 0
    for shard in shard_files:
        layer_idx = int(shard.name.split(".")[2])
        # Load one layer's FP16 state.
        state = mx.load(str(shard))
        # Quantize the 2D Linear weights.
        quantized = _quantize_state(state, bits, group_size)
        # Flatten and save as .mlx.npz.
        flat = _flatten_for_save(quantized)
        tensor_names.extend(flat.keys())
        npz_path = dst / f"model.layers.{layer_idx}.mlx.npz"
        mx.savez(str(npz_path), **flat)
        (dst / f"model.layers.{layer_idx}.mlx.done").touch()
        converted_layers += 1
        # Release the layer's tensors.
        del state, quantized, flat

    # Copy the embed, norm, and lm_head shards (quantize embed if tied).
    for name in [embed_name.rstrip("."), "model.norm", lm_head_name.rstrip(".")]:
        src_shard = src / f"{name}.mlx.npz"
        if not src_shard.exists():
            continue
        state = mx.load(str(src_shard))
        quantized = _quantize_state(state, bits, group_size)
        flat = _flatten_for_save(quantized)
        tensor_names.extend(flat.keys())
        mx.savez(str(dst / f"{name}.mlx.npz"), **flat)
        (dst / f"{name}.mlx.done").touch()
        del state, quantized, flat

    # Build and write the manifest.
    manifest = _build_manifest(
        model_id=model_id,
        architecture=architecture,
        n_layers=n_layers or converted_layers,
        n_params=n_params,
        bits=bits,
        group_size=group_size,
        scheme=scheme,
        tensor_names=tensor_names,
        tied_embeddings=tied_embeddings,
        embed_name=embed_name,
        lm_head_name=lm_head_name,
        mlx_version=mlx_version,
    )
    with open(dst / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def load_quantized_layer(shard_path: str) -> dict:
    """Load a quantized layer shard and reconstruct the nested state.

    The quantized shard has flat keys like
    'model.layers.0.self_attn.q_proj.weight.weight' (uint32),
    '...q_proj.weight.scales' (f32), '...q_proj.weight.biases' (f32).
    This reconstructs the nested dict that nn.QuantizedLinear.update()
    expects: {'attention': {'wq': {'weight':..., 'scales':..., 'biases':...}}}.

    The caller maps torch names (q_proj) to MLX names (wq) as the FP16
    persister does.
    """
    flat = mx.load(shard_path)
    # Apply the torch->MLX renames to the flat keys (same as the FP16 persister).
    flat = _map_torch_to_mlx_flat(flat)
    # Group keys by their base name. A quantized weight has keys like
    # '...wo.weight.weight', '...wo.weight.scales', '...wo.weight.biases'.
    # The base is everything up to the last '.weight' (the tensor name), and
    # the part is the final component ('weight'/'scales'/'biases').
    grouped: dict = {}
    for name, tensor in flat.items():
        # Split into base (up to last '.weight') and part (final component).
        marker = ".weight."
        if marker in name:
            base, part = name.rsplit(marker, 1)
            grouped.setdefault(base, {})[part] = tensor
        else:
            # Non-quantized tensor (e.g. norm weight): the base is the parent
            # path (strip the trailing '.weight'), and the tensor is the
            # 'weight' value directly.
            if name.endswith(".weight"):
                base = name[: -len(".weight")]
            else:
                base = name
            grouped.setdefault(base, {})["weight"] = tensor
    # Reconstruct nested dicts from dotted base names.
    root: dict = {}
    for base, parts in grouped.items():
        node = root
        for p in base.split("."):
            node = node.setdefault(p, {})
        node.update(parts)
    return root


def _map_torch_to_mlx_flat(model: dict) -> dict:
    """Apply the torch->MLX renames to a flat key dict (mirrors the FP16
    persister's map_torch_to_mlx, but works on flat keys)."""
    model = {k.replace("model.", ""): v for k, v in model.items()}
    # Strip the 'layers.<N>.' prefix (the FP16 persister indexes into it).
    model = {k.replace("layers.", "", 1): v for k, v in model.items()}
    model = {
        (k.split(".", 1)[1] if k.split(".", 1)[0].isdigit() else k): v
        for k, v in model.items()
    }
    model = {k.replace("mlp", "feed_forward"): v for k, v in model.items()}
    model = {k.replace("down_proj", "w2"): v for k, v in model.items()}
    model = {k.replace("up_proj", "w3"): v for k, v in model.items()}
    model = {k.replace("gate_proj", "w1"): v for k, v in model.items()}
    model = {k.replace("input_layernorm", "attention_norm"): v for k, v in model.items()}
    model = {k.replace("post_attention_layernorm", "ffn_norm"): v for k, v in model.items()}
    model = {k.replace("lm_head", "output"): v for k, v in model.items()}
    model = {k.replace("embed_tokens", "tok_embeddings"): v for k, v in model.items()}
    model = {k.replace("self_attn", "attention"): v for k, v in model.items()}
    model = {k.replace("q_proj", "wq"): v for k, v in model.items()}
    model = {k.replace("k_proj", "wk"): v for k, v in model.items()}
    model = {k.replace("v_proj", "wv"): v for k, v in model.items()}
    model = {k.replace("o_proj", "wo"): v for k, v in model.items()}
    return model