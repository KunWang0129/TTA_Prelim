#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, List, Sequence

import yaml

from src.utils.config_utils import load_inference_config


def _parse_value_list(raw: str) -> List[float]:
    values = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        values.append(float(chunk))
    if not values:
        raise ValueError("Provided value list is empty.")
    return values


def _logspace(min_value: float, max_value: float, count: int) -> List[float]:
    if count <= 0:
        raise ValueError("count must be positive for logspace sampling.")
    if min_value <= 0 or max_value <= 0:
        raise ValueError("min_value and max_value must be positive for logspace sampling.")
    if max_value < min_value:
        raise ValueError("max_value must be greater than or equal to min_value.")
    if count == 1:
        return [float(min_value)]
    log_min = math.log10(min_value)
    log_max = math.log10(max_value)
    step = (log_max - log_min) / (count - 1)
    return [10 ** (log_min + idx * step) for idx in range(count)]


def _format_value(value: float) -> str:
    text = f"{value:.6g}"
    if "e" in text:
        text = text.replace("+", "")
    return text


def _tag_value(value: float) -> str:
    text = _format_value(value)
    return text.replace(".", "p").replace("-", "m")


def _run_module(module: str, arguments: Sequence[str], *, dry_run: bool) -> None:
    command = [sys.executable, "-m", module, *arguments]
    print(f"[sweep] Running: {' '.join(command)}")
    if dry_run:
        return
    subprocess.run(command, check=True)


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


def _apply_overrides(config, overrides: Sequence[str]) -> None:
    for override in overrides:
        key, value = _parse_override(override)
        _set_nested_attr(config, key, value)


def _resolve_adapted_checkpoint(config) -> Path:
    if config.adapted.checkpoint_dir:
        return Path(config.adapted.checkpoint_dir)
    return config.default_adapted_dir()


def _cleanup_adapted_model(
    *,
    inference_config: str,
    run_tag: str,
    overrides: Sequence[str],
    dry_run: bool,
) -> None:
    config = load_inference_config(inference_config)
    if run_tag:
        config.adapted.run_tag = run_tag
    _apply_overrides(config, overrides)
    target_dir = _resolve_adapted_checkpoint(config)

    if dry_run:
        print(f"[sweep] (dry-run) Would remove adapted checkpoint at '{target_dir}'.")
        return

    if not target_dir.exists():
        print(f"[sweep] Skipping cleanup; '{target_dir}' does not exist.")
        return

    shutil.rmtree(target_dir)
    print(f"[sweep] Removed adapted checkpoint '{target_dir}'.")


def _materialize_values(
    explicit: str | None,
    *,
    count: int,
    min_value: float,
    max_value: float,
) -> List[float]:
    if explicit:
        return _parse_value_list(explicit)
    return _logspace(min_value, max_value, count)


def build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-family",
        default=None,
        help="Model family override forwarded to compute and inference (e.g., llama).",
    )
    parser.add_argument(
        "--model-size",
        default=None,
        help="Model size override forwarded to compute and inference (e.g., 1B).",
    )
    parser.add_argument(
        "--model-checkpoint",
        default=None,
        help="Explicit checkpoint directory forwarded via model.checkpoint_dir.",
    )
    parser.add_argument(
        "--compute-config",
        default="config/compute_update/google_baseline.yaml",
        help="Path to the compute update configuration file.",
    )
    parser.add_argument(
        "--inference-config",
        default="config/inference.yaml",
        help="Path to the inference configuration file.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name to sweep on. Forwarded to compute/inference overrides.",
    )
    parser.add_argument(
        "--min-value",
        type=float,
        default=1e-3,
        help="Lower bound for c1 and c2 (inclusive).",
    )
    parser.add_argument(
        "--max-value",
        type=float,
        default=0.5,
        help="Upper bound for c1 and c2 (inclusive).",
    )
    parser.add_argument(
        "--c1-values",
        type=str,
        default=None,
        help="Comma separated list of explicit c1 values. Overrides logspace sampling.",
    )
    parser.add_argument(
        "--c2-values",
        type=str,
        default=None,
        help="Comma separated list of explicit c2 values. Overrides logspace sampling.",
    )
    parser.add_argument(
        "--c1-count",
        type=int,
        default=4,
        help="Number of log-spaced samples for c1 when --c1-values is not provided.",
    )
    parser.add_argument(
        "--c2-count",
        type=int,
        default=4,
        help="Number of log-spaced samples for c2 when --c2-values is not provided.",
    )
    parser.add_argument(
        "--run-tag-prefix",
        default=None,
        help="Prefix applied to generated run tags for adapted checkpoints.",
    )
    parser.add_argument(
        "--compute-override",
        action="append",
        default=[],
        help="Additional overrides forwarded to scripts.compute_update (can be repeated).",
    )
    parser.add_argument(
        "--inference-override",
        action="append",
        default=[],
        help="Additional overrides forwarded to scripts.inference (can be repeated).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sweep c1 and c2 via compute_update + inference.")
    build_arguments(parser)
    args = parser.parse_args(argv)

    if (args.model_family is None) != (args.model_size is None):
        parser.error("Provide both --model-family and --model-size together.")

    model_overrides: List[str] = []
    if args.model_family:
        model_overrides.append(f"model.family={args.model_family}")
    if args.model_size:
        model_overrides.append(f"model.size={args.model_size}")
    if args.model_checkpoint:
        model_overrides.append(f"model.checkpoint_dir={args.model_checkpoint}")

    c1_values = _materialize_values(
        args.c1_values,
        count=args.c1_count,
        min_value=args.min_value,
        max_value=args.max_value,
    )
    c2_values = _materialize_values(
        args.c2_values,
        count=args.c2_count,
        min_value=args.min_value,
        max_value=args.max_value,
    )

    sweep_pairs = list(itertools.product(c1_values, c2_values))
    if not sweep_pairs:
        print("[sweep] No parameter pairs to evaluate.")
        return

    run_tag_prefix = args.run_tag_prefix or f"{args.dataset}_sweep"

    for index, (c1, c2) in enumerate(sweep_pairs, start=1):
        display_c1 = _format_value(c1)
        display_c2 = _format_value(c2)
        tag_c1 = _tag_value(c1)
        tag_c2 = _tag_value(c2)

        run_tag = f"{run_tag_prefix}_c1{tag_c1}_c2{tag_c2}"
        suffix = f"prediction_c1{display_c1}_c2{display_c2}"

        print(f"[sweep] ({index}/{len(sweep_pairs)}) dataset={args.dataset} c1={display_c1}, c2={display_c2}")

        compute_overrides: List[str] = [
            f"data.dataset={args.dataset}",
            f"adaptation.c1={c1}",
            f"adaptation.c2={c2}",
        ]
        compute_overrides.extend(model_overrides)
        compute_overrides.extend(args.compute_override)

        compute_args = [
            "--config",
            args.compute_config,
            "--run-tag",
            run_tag,
        ]
        for override in compute_overrides:
            compute_args.extend(["--override", override])

        _run_module("scripts.compute_update", compute_args, dry_run=args.dry_run)

        inference_overrides: List[str] = [
            f"data.dataset={args.dataset}",
            f"output.filename_suffix={suffix}",
        ]
        inference_overrides.extend(model_overrides)
        inference_overrides.extend(args.inference_override)

        inference_args = [
            "--config",
            args.inference_config,
            "--run-tag",
            run_tag,
        ]
        for override in inference_overrides:
            inference_args.extend(["--override", override])

        _run_module("scripts.inference", inference_args, dry_run=args.dry_run)
        _cleanup_adapted_model(
            inference_config=args.inference_config,
            run_tag=run_tag,
            overrides=inference_overrides,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
