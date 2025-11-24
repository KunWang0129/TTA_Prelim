"""
Data preparation utilities for converting loaded datasets into input/output format.

Functions:
  - prepare_cq: Prepares dataset with input = "{context} {question}", output = answer
  - prepare_q: Prepares dataset with input = "{question}", output = answer
  - prepare_dataset: Prepares both cq and q datasets
"""

from datasets import Dataset
from typing import Dict, Tuple


def prepare_cq(dataset: Dataset) -> Dataset:
    """
    Prepare dataset with context+question as input.

    Args:
        dataset: Dataset with fields: context, question, answer

    Returns:
        Dataset with fields: input, output
        where input = "{context} {question}" and output = answer
    """
    inputs = []
    outputs = []

    for example in dataset:
        context = example["context"].strip()
        question = example["question"].strip()
        answer = example["answer"].strip()

        # Combine context and question with a space
        combined_parts = [part for part in (context, question) if part]
        input_text = " ".join(combined_parts) if combined_parts else question

        inputs.append(input_text)
        outputs.append(answer)

    return Dataset.from_dict({
        "input": inputs,
        "output": outputs,
    })


def prepare_q(dataset: Dataset) -> Dataset:
    """
    Prepare dataset with question-only as input.

    Args:
        dataset: Dataset with fields: context, question, answer

    Returns:
        Dataset with fields: input, output
        where input = "{question}" and output = answer
    """
    inputs = []
    outputs = []

    for example in dataset:
        question = example["question"].strip()
        answer = example["answer"].strip()

        inputs.append(question)
        outputs.append(answer)

    return Dataset.from_dict({
        "input": inputs,
        "output": outputs,
    })


def prepare_dataset(dataset: Dataset) -> Tuple[Dataset, Dataset]:
    """
    Prepare both context+question and question-only datasets.

    Args:
        dataset: Dataset with fields: context, question, answer

    Returns:
        Tuple of (cq_dataset, q_dataset) where:
        - cq_dataset has input = "{context} {question}"
        - q_dataset has input = "{question}"
        Both have output = answer
    """
    cq_dataset = prepare_cq(dataset)
    q_dataset = prepare_q(dataset)

    return cq_dataset, q_dataset