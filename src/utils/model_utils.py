"""Helpers for selecting and loading local transformer checkpoints used in tests."""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file as safe_load_file
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import load_state_dict as hf_load_state_dict
from transformers.models.llama import modeling_llama
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, WEIGHTS_INDEX_NAME


def nope_monkey_patch(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Disable rotary positional encoding by returning q, k unchanged."""
    return q, k


@dataclass(frozen=True)
class ModelConfig:
    """Resolved configuration for a specific model checkpoint."""

    family: str
    size: str
    key: str
    model_dir: str
    trust_remote_code: bool


MODEL_FAMILIES: Dict[str, Dict[str, object]] = {
    "fla": {
        "base_path": "/scratch/gpfs/ABDIENG/bw5889/models/hf",
        "models": {
            "340M": "transformer-340M-10B",
            "1.3B": "transformer-1.3B-100B",
        },
        "trust_remote_code": False,
    },
    "qwen": {
        "base_path": "/scratch/gpfs/ABDIENG/bw5889/models/Qwen",
        "models": {
            "0.6B": "Qwen3-0.6B",
            "1.7B": "Qwen3-1.7B",
            "4B": "Qwen3-4B",
            "30B": "Qwen3-30B-A3B-Thinking-2507",
        },
        "trust_remote_code": True,
    },
    "llama": {
        "base_path": "/scratch/gpfs/ABDIENG/bw5889/models/meta-llama",
        "models": {
            "1B": "Llama-3.2-1B",
            "3B": "Llama-3.2-3B",
        },
        "trust_remote_code": False,
    },
    "gemma": {
        "base_path": "/scratch/gpfs/ABDIENG/bw5889/models/google",
        "models": {
            "1B": "gemma-3-1b-it",
        },
        "trust_remote_code": False,
    },
    "nope": {
        "base_path": "/scratch/gpfs/ABDIENG/bw5889/models/AntNLP",
        "models": {
            "1.1B": "TinyLlama-NoPE-1.1B",
        },
        "trust_remote_code": True,
    },
}


def available_sizes(family: str) -> List[str]:
    """Return the declared model sizes for a given family."""

    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model family '{family}'. Choose from {list(MODEL_FAMILIES.keys())}."
        )
    return list(MODEL_FAMILIES[family]["models"].keys())  # type: ignore[index]


def default_model_size(family: str) -> str:
    """Pick the first configured model size for a family."""

    sizes = available_sizes(family)
    if not sizes:
        raise ValueError(f"Model family '{family}' has no registered checkpoints.")
    return sizes[0]


def resolve_model(family: str, size: str) -> ModelConfig:
    """Resolve the on-disk path and metadata for a model."""

    if family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model family '{family}'. Choose from {list(MODEL_FAMILIES.keys())}."
        )

    family_config = MODEL_FAMILIES[family]
    models: Dict[str, str] = family_config["models"]  # type: ignore[assignment]

    if size not in models:
        raise ValueError(
            f"Unsupported model size '{size}'. Choose from {list(models.keys())}."
        )

    model_key = models[size]
    model_dir = os.path.join(family_config["base_path"], model_key)  # type: ignore[index]

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Resolved model directory '{model_dir}' does not exist.")

    trust_remote_code = bool(family_config["trust_remote_code"])  # type: ignore[index]
    return ModelConfig(
        family=family,
        size=size,
        key=model_key,
        model_dir=model_dir,
        trust_remote_code=trust_remote_code,
    )


def set_transformers_cache(model_key: str) -> str:
    """Point HuggingFace cache variables at the local checkpoint directory."""

    cache_root = os.path.join("cache", "model", model_key, "hf")
    os.environ["TRANSFORMERS_CACHE"] = cache_root
    os.environ["HF_HOME"] = cache_root
    return cache_root


def load_tokenizer(config: ModelConfig):
    """Load a tokenizer with deterministic padding setup."""

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_dir,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    config: ModelConfig,
    *,
    device_map: Optional[str] = None,
):
    """Load a causal LM with the shared dtype/default trust settings."""

    load_kwargs = {
        "torch_dtype": "auto",
        "trust_remote_code": config.trust_remote_code,
    }

    if config.family == "llama":
        llama_config = AutoConfig.from_pretrained(
            config.model_dir,
            trust_remote_code=config.trust_remote_code,
        )
        if getattr(llama_config, "mlp_bias", None) is not True:
            setattr(llama_config, "mlp_bias", True)
        load_kwargs["config"] = llama_config

    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(
        config.model_dir,
        **load_kwargs,
    )

    if config.family == "nope":
        modeling_llama.apply_rotary_pos_emb = nope_monkey_patch

    add_bias(model, config.family)
    return model


def load_model_and_tokenizer(
    family: str,
    size: str,
    *,
    checkpoint_dir: Optional[str] = None,
    device_map: Optional[str] = None,
) -> Tuple[object, object, ModelConfig]:
    """Load a model/tokenizer pair, optionally overriding the checkpoint directory."""
    base_config = resolve_model(family, size)
    if checkpoint_dir:
        if not os.path.isdir(checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory '{checkpoint_dir}' does not exist.")
        model_config = ModelConfig(
            family=base_config.family,
            size=base_config.size,
            key=base_config.key,
            model_dir=checkpoint_dir,
            trust_remote_code=base_config.trust_remote_code,
        )
    else:
        model_config = base_config

    tokenizer = load_tokenizer(model_config)
    model = load_model(model_config, device_map=device_map)
    return model, tokenizer, model_config



def load_modified_model(
    model_dir: str,
    *,
    family: str,
    trust_remote_code: bool,
    torch_dtype="auto",
    local_files_only: bool = True,
):
    """Load a locally fine-tuned causal LM without reinitializing FFN biases."""

    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Modified model directory '{model_dir}' does not exist.")

    state_dict = _load_state_dict(model_dir)
    resolved_dtype = _resolve_torch_dtype(torch_dtype, state_dict)

    config = AutoConfig.from_pretrained(
        model_dir,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    if family == "llama" and getattr(config, "mlp_bias", None) is not True:
        setattr(config, "mlp_bias", True)

    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=trust_remote_code,
        torch_dtype=resolved_dtype,
    )

    if family == "nope":
        modeling_llama.apply_rotary_pos_emb = nope_monkey_patch

    add_bias(model, family)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(
            f"Unexpected parameters when loading modified model: {sorted(unexpected)}"
        )
    # Allow tied weight buffers to be reported as missing (they will be set automatically).
    missing = [key for key in missing if not key.endswith(".weight") or "lm_head" not in key]
    if missing:
        raise RuntimeError(
            f"Missing parameters when loading modified model: {sorted(missing)}"
        )

    if resolved_dtype is not None:
        model.to(dtype=resolved_dtype)

    return model


def _resolve_torch_dtype(
    torch_dtype, state_dict: Optional[Dict[str, torch.Tensor]] = None
) -> Optional[torch.dtype]:
    if torch_dtype == "auto":
        if state_dict:
            for tensor in state_dict.values():
                if isinstance(tensor, torch.Tensor):
                    return tensor.dtype
        return None
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    if isinstance(torch_dtype, str):
        dtype = getattr(torch, torch_dtype, None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype string '{torch_dtype}'.")
        return dtype
    raise ValueError(f"Unsupported torch dtype specification '{torch_dtype}'.")


def _load_state_dict(model_dir: str) -> Dict[str, torch.Tensor]:
    safetensor_path = os.path.join(model_dir, "model.safetensors")
    if os.path.isfile(safetensor_path):
        return safe_load_file(safetensor_path, device="cpu")

    bin_path = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        return torch.load(bin_path, map_location="cpu")

    safe_index_path = os.path.join(model_dir, SAFE_WEIGHTS_INDEX_NAME)
    if os.path.isfile(safe_index_path):
        return _load_sharded_state_dict(model_dir, safe_index_path)

    bin_index_path = os.path.join(model_dir, WEIGHTS_INDEX_NAME)
    if os.path.isfile(bin_index_path):
        return _load_sharded_state_dict(model_dir, bin_index_path)

    raise FileNotFoundError(
        f"Could not locate weights in '{model_dir}'; expected model.safetensors or pytorch_model.bin."
    )


def _load_sharded_state_dict(model_dir: str, index_path: str) -> Dict[str, torch.Tensor]:
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)

    weight_map = index.get("weight_map")
    if not weight_map:
        raise ValueError(f"Sharded checkpoint index '{index_path}' does not contain a weight map.")

    state_dict: Dict[str, torch.Tensor] = {}
    for shard_file in sorted(set(weight_map.values())):
        shard_path = os.path.join(model_dir, shard_file)
        if not os.path.isfile(shard_path):
            raise FileNotFoundError(f"Shard '{shard_path}' referenced in index '{index_path}' is missing.")

        shard_state = hf_load_state_dict(shard_path, map_location="cpu")
        state_dict.update(shard_state)

    return state_dict


def add_bias(model, family: str):
    """Ensure FFN down_proj layers expose a writable bias parameter."""

    if family in {"gemma", "qwen", "nope"}:
        swapping_down_proj(model)
    return model


def swapping_down_proj(model):
    """Replace down_proj layers with bias-enabled equivalents for FFN blocks."""

    for module in model.modules():
        down_proj = getattr(module, "down_proj", None)

        if isinstance(down_proj, nn.Linear) and down_proj.bias is None:
            new_layer = nn.Linear(
                down_proj.in_features,
                down_proj.out_features,
                bias=True,
            ).to(device=down_proj.weight.device, dtype=down_proj.weight.dtype)
            new_layer.weight.data.copy_(down_proj.weight.data)
            requires_grad = down_proj.weight.requires_grad
            new_layer.weight.requires_grad = requires_grad
            new_layer.bias.requires_grad = requires_grad
            new_layer.bias.data.zero_()

            setattr(module, "down_proj", new_layer)
