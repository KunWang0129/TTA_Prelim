from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch
from transformers import PreTrainedTokenizerBase

from src.data.load import load_dataset
from src.utils.prompt_utils import build_context_question_prompts


def _tensorize(tokenizer: PreTrainedTokenizerBase, text: str) -> Dict[str, torch.Tensor]:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        padding=False,
        truncation=True,
    )
    return {
        key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)
    }


def build_tokenized_pairs(
    tokenizer: PreTrainedTokenizerBase,
    *,
    dataset_name: str,
    split: str,
    model_family: str,
    max_examples: Optional[int] = None,
    shuffle_seed: Optional[int] = None,
    system_prompt: Optional[str] = None,
) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    """Construct `(Ix, x)` token pairs for the Google baseline adaptation."""
    dataset = load_dataset(dataset_name=dataset_name, split=split)
    indices = list(range(len(dataset)))

    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)

    if max_examples is not None:
        indices = indices[:max_examples]

    ix_samples: List[Dict[str, torch.Tensor]] = []
    x_samples: List[Dict[str, torch.Tensor]] = []

    for idx in indices:
        example = dataset[int(idx)]
        prompts = build_context_question_prompts(
            model_family=model_family,
            context=example.get("context", ""),
            question=example.get("question", ""),
            system_message=system_prompt,
        )

        ix_samples.append(_tensorize(tokenizer, prompts["combined_prompt"]))
        x_samples.append(_tensorize(tokenizer, prompts["question_prompt"]))

    return ix_samples, x_samples


__all__ = [
    "build_tokenized_pairs",
]
