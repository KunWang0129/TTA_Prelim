#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import torch
import yaml

from src.adaptations.google_baseline import compute_update
from src.utils.config_utils import load_google_baseline_config
from src.utils.data_utils import build_tokenized_pairs
from src.utils.model_utils import load_model_and_tokenizer


def _resolve_device(preferred: Optional[str]) -> torch.device:
    if preferred:
        if preferred.lower() == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            raise RuntimeError("CUDA requested but not available.")
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _compute_output_dir(cache_root: str, dataset: str, model_name: str, run_tag: Optional[str]) -> Path:
    base = Path(cache_root) / dataset / model_name
    if run_tag:
        base = base / run_tag
    return base


def _parse_override(spec: str) -> tuple[str, Any]:
    if "=" not in spec:
        raise ValueError(f"Override '{spec}' must be in key=value format.")
    key, raw_value = spec.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"Override '{spec}' has an empty key.")
    value = yaml.safe_load(raw_value)
    return key, value


def _set_nested_attr(root: Any, key_path: str, value: Any) -> None:
    parts = key_path.split(".")
    target = root
    for part in parts[:-1]:
        if not hasattr(target, part):
            raise AttributeError(f"Config object has no attribute '{part}' in path '{key_path}'.")
        target = getattr(target, part)
    attr = parts[-1]
    if not hasattr(target, attr):
        raise AttributeError(f"Config object has no attribute '{attr}' in path '{key_path}'.")
    setattr(target, attr, value)


def _apply_overrides(config, overrides: list[str]) -> None:
    for override in overrides:
        key, value = _parse_override(override)
        _set_nested_attr(config, key, value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the google baseline adaptation workflow.")
    parser.add_argument(
        "--config",
        default="config/compute_update/google_baseline.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Override for data.max_examples.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional override for output.run_tag.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Optional override for output.cache_root.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Hydra-style override such as 'model.family=qwen' (can be provided multiple times).",
    )
    args = parser.parse_args()

    config = load_google_baseline_config(args.config)

    if args.max_examples is not None:
        config.data.max_examples = args.max_examples
    if args.run_tag:
        config.output.run_tag = args.run_tag
    if args.output_root:
        config.output.cache_root = args.output_root
    _apply_overrides(config, args.override)

    device = _resolve_device(config.adaptation.device)

    model, tokenizer, model_config = load_model_and_tokenizer(
        config.model.family,
        config.model.size,
        checkpoint_dir=config.model.checkpoint_dir,
    )
    model.to(device).eval()

    data_ix, data_x = build_tokenized_pairs(
        tokenizer,
        dataset_name=config.data.dataset,
        split=config.data.split,
        model_family=model_config.family,
        max_examples=config.data.max_examples,
        shuffle_seed=config.data.shuffle_seed,
        system_prompt=config.data.system_prompt,
    )

    num_examples = config.adaptation.num_examples
    if num_examples is None:
        num_examples = config.data.max_examples or min(len(data_ix), len(data_x))
    config.adaptation.num_examples = num_examples

    updated_model = compute_update(
        model=model,
        data_ix=data_ix,
        data_x=data_x,
        update_layers=config.adaptation.target_layers,
        device=device,
        num_examples=num_examples,
        c1=config.adaptation.c1,
        c2=config.adaptation.c2,
    )

    output_dir = _compute_output_dir(
        config.output.cache_root,
        config.data.dataset,
        config.full_model_name,
        config.output.run_tag,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = updated_model.to("cpu")
    if config.output.save_fp16:
        model_to_save = model_to_save.to(dtype=torch.float16)
    tokenizer.save_pretrained(output_dir)
    model_to_save.save_pretrained(output_dir)

    with (output_dir / "config.used.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)

    print(f"Saved adapted model to {output_dir}")


if __name__ == "__main__":
    main()
