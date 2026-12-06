"""Lossless matrix-layout conversion between PEFT and MLX LoRA adapters."""
import numpy as np


def peft_to_mlx(weights):
    result = {}
    for name, value in weights.items():
        if not name.startswith("base_model.model."):
            raise ValueError(f"Unexpected PEFT adapter key: {name}")
        stem = name.removeprefix("base_model.model.")
        suffix = next((s for s in [".lora_A.weight", ".lora_B.weight"] if stem.endswith(s)), None)
        if suffix is None or value.ndim != 2:
            raise ValueError(f"Unsupported adapter tensor: {name}")
        target = stem.removesuffix(suffix) + (".lora_a" if suffix == ".lora_A.weight" else ".lora_b")
        result[target] = np.asarray(value, dtype=np.float32).T.copy()
    if not result:
        raise ValueError("Empty adapter")
    return result


def mlx_to_peft(weights):
    result = {}
    for name, value in weights.items():
        suffix = next((s for s in [".lora_a", ".lora_b"] if name.endswith(s)), None)
        if suffix is None or value.ndim != 2:
            raise ValueError(f"Unsupported MLX adapter tensor: {name}")
        target = "base_model.model." + name.removesuffix(suffix) + (
            ".lora_A.weight" if suffix == ".lora_a" else ".lora_B.weight")
        result[target] = np.asarray(value, dtype=np.float32).T.copy()
    if not result:
        raise ValueError("Empty adapter")
    return result
