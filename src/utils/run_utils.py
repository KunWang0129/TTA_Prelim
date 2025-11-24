import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.loader import load_dataset_by_name
# from src.modules.multi_generate import append_token, greedy_decode_next_token, multi_generate
from src.utils.prompt_utils import build_context_question_prompts


def _score_tokens(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
) -> Dict[str, object]:
    """Generate a deterministic continuation and score the first N tokens."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be greater than zero")

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        generation = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )

    sequences = generation.sequences
    new_tokens = sequences[:, prompt_len:]
    if new_tokens.shape[1] == 0:
        raise RuntimeError("No tokens were generated for evaluation.")

    scores = torch.stack(generation.scores, dim=0)
    log_probs = torch.log_softmax(scores, dim=-1)

    token_ids: List[int] = []
    per_token_log_probs: List[float] = []
    for step in range(new_tokens.shape[1]):
        token_id = new_tokens[0, step].item()
        token_ids.append(token_id)
        per_token_log_probs.append(log_probs[step, 0, token_id].item())

    token_count = len(per_token_log_probs)

    # Compute cumulative perplexities
    cumulative_perplexities: List[float] = []
    for i in range(1, token_count + 1):
        cumulative_log_prob = sum(per_token_log_probs[:i])
        mean_log_prob = cumulative_log_prob / i
        cumulative_perplexities.append(math.exp(-mean_log_prob))

    decoded_tokens = tokenizer.convert_ids_to_tokens(token_ids)
    decoded_text = tokenizer.decode(token_ids, skip_special_tokens=True)

    first_token_text = tokenizer.decode([token_ids[0]], skip_special_tokens=True)

    return {
        "token": first_token_text,
        "tokens": decoded_tokens,
        "token_count": token_count,
        "per_token_log_probs": per_token_log_probs,
        "cumulative_perplexities": cumulative_perplexities,
        "decoded": decoded_text,
    }


def _prepare_context_question_tensors(
    tokenizer: AutoTokenizer,
    context: str,
    question: str,
    device: torch.device,
    model_family: str,
) -> Dict[str, torch.Tensor]:
    """Tokenize context/question strings and split combined sequence."""

    prompts = build_context_question_prompts(
        model_family=model_family,
        context=context,
        question=question,
    )
    combined_prompt = prompts["combined_prompt"]
    question_prompt = prompts["question_prompt"]

    tokenized_combined = tokenizer(
        combined_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    tokenized_question = tokenizer(
        question_prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )

    input_ids_cq = tokenized_combined["input_ids"].to(device)
    attention_mask_cq = tokenized_combined["attention_mask"].to(device)
    question_prompt_ids = tokenized_question["input_ids"].to(device)
    question_prompt_mask = tokenized_question["attention_mask"].to(device)

    if question_prompt_ids.shape[1] == 0:
        raise ValueError("Question tokenization resulted in zero tokens.")

    return {
        "combined_ids": input_ids_cq.clone(),
        "combined_mask": attention_mask_cq.clone(),
        "question_prompt_ids": question_prompt_ids.clone(),
        "question_prompt_mask": question_prompt_mask.clone(),
    }


def _load_model_copy(model_dir: str, device: torch.device) -> AutoModelForCausalLM:
    """Load a fresh model instance on the requested device."""

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype="auto")
    model.to(device).eval()
    return model


def _build_generation_output(
    tokenizer: AutoTokenizer,
    token_ids: List[int],
    log_probs: List[float],
) -> Dict[str, object]:
    """Convert raw generation data into the standard result schema."""

    if not token_ids:
        raise ValueError("No tokens were generated during evaluation.")

    cumulative_perplexities: List[float] = []
    cumulative_log_prob = 0.0
    for idx, log_prob in enumerate(log_probs, start=1):
        cumulative_log_prob += log_prob
        cumulative_perplexities.append(math.exp(-cumulative_log_prob / idx))

    decoded_tokens = tokenizer.convert_ids_to_tokens(token_ids)
    decoded_text = tokenizer.decode(token_ids, skip_special_tokens=True)
    first_token_text = tokenizer.decode([token_ids[0]], skip_special_tokens=True)

    return {
        "token": first_token_text,
        "tokens": decoded_tokens,
        "token_count": len(token_ids),
        "per_token_log_probs": log_probs,
        "cumulative_perplexities": cumulative_perplexities,
        "decoded": decoded_text,
    }



def process_validation_dataset(
    max_new_tokens: int,
    model_dir: str,
    dataset: str = "sum",
    model_family: str = "fla",
    target_projections: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Iterate through the validation split and collect evaluation metrics.

    Args:
        max_new_tokens: Number of continuation tokens to decode.
        model_dir: HuggingFace model directory.
        dataset: Dataset identifier.
        model_family: Model family name (controls prompt formatting).
        target_projections: Optional FFN projection names to update.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_obj = load_dataset_by_name(dataset_name=dataset, split="validation")
    original_model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype="auto")
    original_model.to(device).eval()

    perplexity_records: List[Dict[str, object]] = []
    decoded_records: List[Dict[str, object]] = []

    total_examples = len(dataset_obj)
    for idx, example in enumerate(dataset_obj):
        context = example["context"]
        question = example["question"]
        example_id = example.get("id")

        cache_model = _load_model_copy(model_dir=model_dir, device=device)
        cache_model_bias = _load_model_copy(model_dir=model_dir, device=device)
        evaluation = evaluate_example(
            original_model=original_model,
            cache_model=cache_model,
            cache_model_bias=cache_model_bias,
            tokenizer=tokenizer,
            model_family=model_family,
            context=context,
            question=question,
            device=device,
            max_new_tokens=max_new_tokens,
            target_projections=target_projections,
        )

        perplexity_records.append(
            {
                "index": idx,
                "id": example_id,
                "cumulative_perplexities": {
                    "original_context": evaluation["original_context"]["cumulative_perplexities"],
                    "original_question": evaluation["original_question"]["cumulative_perplexities"],
                    "delta_question": evaluation["delta_question"]["cumulative_perplexities"],
                    "delta_question_bias": evaluation["delta_question_bias"]["cumulative_perplexities"],
                },
                "token_count": evaluation["original_context"]["token_count"],
            }
        )
        decoded_records.append(
            {
                "index": idx,
                "id": example_id,
                "decoded": {
                    "original_context": evaluation["original_context"]["decoded"],
                    "original_question": evaluation["original_question"]["decoded"],
                    "delta_question": evaluation["delta_question"]["decoded"],
                    "delta_question_bias": evaluation["delta_question_bias"]["decoded"],
                },
                "tokens": {
                    "original_context": evaluation["original_context"]["tokens"],
                    "original_question": evaluation["original_question"]["tokens"],
                    "delta_question": evaluation["delta_question"]["tokens"],
                    "delta_question_bias": evaluation["delta_question_bias"]["tokens"],
                },
            }
        )

        del cache_model
        del cache_model_bias
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (idx + 1) % 10 == 0 or (idx + 1) == total_examples:
            print(f"Processed {idx + 1} / {total_examples} validation examples")

    return perplexity_records, decoded_records


def _write_json(path: Path, payload: List[Dict[str, object]]) -> None:
    """Persist a list of dictionaries as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_alpaca_dataset(
    dataset,
    decoded_records: List[Dict[str, object]],
    save_path: str,
) -> None:
    """
    Save evaluation results as a HuggingFace dataset in Alpaca format.

    Args:
        dataset: Original Harry Potter QA dataset
        decoded_records: Decoded output from process_validation_dataset
        save_path: Directory path to save the dataset
    """
    alpaca_data = {
        "instruction": [],
        "input": [],
        "output": [],
    }

    for idx, decoded_record in enumerate(decoded_records):
        example = dataset[idx]

        question_text = str(example["question"]).strip()
        if not question_text:
            raise ValueError(f"Encountered empty question at dataset index {idx}")

        alpaca_data["instruction"].append(question_text)
        alpaca_data["input"].append("")
        alpaca_data["output"].append(decoded_record["decoded"]["original_context"])

    alpaca_dataset = Dataset.from_dict(alpaca_data)

    save_path_obj = Path(save_path)
    save_path_obj.mkdir(parents=True, exist_ok=True)

    # Save as HuggingFace Dataset format
    alpaca_dataset.save_to_disk(str(save_path_obj))
    print(f"Saved Alpaca-format dataset to {save_path_obj}")

    # Save as JSONL for easy viewing
    jsonl_path = save_path_obj / "data.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for i in range(len(alpaca_data["instruction"])):
            record = {
                "instruction": alpaca_data["instruction"][i],
                "input": alpaca_data["input"][i],
                "output": alpaca_data["output"][i],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved JSONL copy to {jsonl_path}")
