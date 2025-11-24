#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import yaml
from tqdm import tqdm

from src.data.load import load_dataset
from src.utils.config_utils import load_inference_config
from src.utils.model_utils import load_model_and_tokenizer, load_modified_model
from src.utils.prompt_utils import build_context_question_prompts


def _resolve_device(preferred: Optional[str]) -> torch.device:
    if preferred:
        if preferred.lower() == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            raise RuntimeError("CUDA requested but not available.")
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _parse_override(spec: str) -> Tuple[str, Any]:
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


def _apply_overrides(config, overrides: Iterable[str]) -> None:
    for override in overrides:
        key, value = _parse_override(override)
        _set_nested_attr(config, key, value)


def _prepare_indices(length: int, *, max_examples: Optional[int], shuffle_seed: Optional[int]) -> Iterable[int]:
    indices = list(range(length))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)
    if max_examples is not None:
        indices = indices[:max_examples]
    return indices


def _sanitize_label(label: str) -> str:
    cleaned = label.replace("/", "_").replace(" ", "-")
    return cleaned


def _generate_text(
    model,
    tokenizer,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
) -> Dict[str, Any]:
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_len = encoded["input_ids"].shape[1]

    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": True,
    }

    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p
        if top_k is not None:
            generation_kwargs["top_k"] = top_k
    elif top_k is not None and top_k > 0:
        generation_kwargs["top_k"] = top_k

    with torch.no_grad():
        output = model.generate(**encoded, **generation_kwargs)

    sequences = output.sequences
    new_tokens = sequences[:, prompt_len:]
    if new_tokens.shape[1] > 0:
        token_ids = new_tokens[0].tolist()
    else:
        token_ids = []

    decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
    return {
        "text": decoded,
        "token_ids": token_ids,
    }


def _resolve_adapted_checkpoint(config) -> Path:
    if config.adapted.checkpoint_dir:
        return Path(config.adapted.checkpoint_dir)
    return config.default_adapted_dir()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference comparing base and adapted models.")
    parser.add_argument(
        "--config",
        default="config/inference.yaml",
        help="Path to the inference YAML configuration file.",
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
        help="Override for adapted.run_tag.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help="Override for output.root.",
    )
    parser.add_argument(
        "--adapted-checkpoint",
        type=str,
        default=None,
        help="Explicit path to an adapted model directory.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Hydra-style override such as 'generation.max_new_tokens=32'.",
    )
    args = parser.parse_args()

    config = load_inference_config(args.config)

    if args.max_examples is not None:
        config.data.max_examples = args.max_examples
    if args.run_tag:
        config.adapted.run_tag = args.run_tag
    if args.output_root:
        config.output.root = args.output_root
    if args.adapted_checkpoint:
        config.adapted.checkpoint_dir = args.adapted_checkpoint

    _apply_overrides(config, args.override)

    device = _resolve_device(config.runtime.device)

    base_model, tokenizer, model_config = load_model_and_tokenizer(
        config.model.family,
        config.model.size,
        checkpoint_dir=config.model.checkpoint_dir,
    )
    base_model.to(device).eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    adapted_dir = _resolve_adapted_checkpoint(config)
    if not adapted_dir.is_dir():
        raise FileNotFoundError(
            f"Adapted checkpoint directory '{adapted_dir}' does not exist."
        )

    adapted_model = load_modified_model(
        str(adapted_dir),
        family=model_config.family,
        trust_remote_code=model_config.trust_remote_code,
    )
    adapted_model.to(device).eval()

    dataset = load_dataset(config.data.dataset, split=config.data.split)
    indices = _prepare_indices(
        len(dataset),
        max_examples=config.data.max_examples,
        shuffle_seed=config.data.shuffle_seed,
    )

    output_dir = Path(config.output.root) / config.data.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{config.full_model_name}_{_sanitize_label(config.adaptation_label)}"
        f"_{config.output.filename_suffix}.jsonl"
    )
    predictions_path = output_dir / filename

    generation_kwargs = {
        "max_new_tokens": config.generation.max_new_tokens,
        "do_sample": config.generation.do_sample,
        "temperature": config.generation.temperature,
        "top_p": config.generation.top_p,
        "top_k": config.generation.top_k,
    }

    records_written = 0
    with predictions_path.open("w", encoding="utf-8") as handle:
        progress = tqdm(indices, desc="Running inference", unit="example")
        for idx in progress:
            example = dataset[int(idx)]
            context = example.get("context", "")
            question = example.get("question", "")
            answer = example.get("answer")
            example_id = example.get("id", idx)

            prompts = build_context_question_prompts(
                model_family=model_config.family,
                context=context,
                question=question,
                system_message=config.data.system_prompt,
            )

            base_c = _generate_text(
                base_model,
                tokenizer,
                prompts["combined_prompt"],
                device=device,
                **generation_kwargs,
            )
            base_q = _generate_text(
                base_model,
                tokenizer,
                prompts["question_prompt"],
                device=device,
                **generation_kwargs,
            )
            adapted_q = _generate_text(
                adapted_model,
                tokenizer,
                prompts["question_prompt"],
                device=device,
                **generation_kwargs,
            )

            record = {
                "id": example_id,
                "index": int(idx),
                "context": context,
                "question": question,
                "answer": answer,
                "prompts": {
                    "combined": prompts["combined_prompt"],
                    "question": prompts["question_prompt"],
                },
                "predictions": {
                    "base_combined": base_c,
                    "base_question": base_q,
                    "adapted_question": adapted_q,
                },
            }

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            records_written += 1
        progress.close()

    if config.output.save_config:
        config_dump = predictions_path.with_suffix(".config.used.yaml")
        with config_dump.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config.to_dict(), handle, sort_keys=False)

    print(f"Wrote {records_written} predictions to {predictions_path}")


if __name__ == "__main__":
    main()
