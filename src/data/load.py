
import json
from pathlib import Path
from datasets import Dataset

DATA_DIR_DICT = {
    "angrydb": "/scratch/gpfs/ABDIENG/bw5889/data/databricks___databricks-dolly-15k/preprocessed",
    "sum": "/scratch/gpfs/ABDIENG/bw5889/data/SumProduct/Sum/Default",
    "product": "/scratch/gpfs/ABDIENG/bw5889/data/SumProduct/Product/Default",
    "productthensum": "/scratch/gpfs/ABDIENG/bw5889/data/SumProduct/ProductThenSum/Default",
}

# Map supported split names to file names on disk
SPLIT_FILENAMES = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "valid": "validation.jsonl",
}


def load_dataset(dataset_name: str, split: str = "train") -> Dataset:
    """
    Load any dataset from local JSONL files.

    Args:
        dataset_name: Name of the dataset (e.g., "angrydb", "sum", "product")
        split: "train", "validation", or "valid"
    Returns:
        Dataset with fields: context, question, answer

    Raises:
        ValueError: If dataset_name or split is unsupported, or no records are found
        FileNotFoundError: If the expected JSONL file is missing
    """
    if dataset_name not in DATA_DIR_DICT:
        raise ValueError(
            f"Invalid dataset: {dataset_name}. Must be one of {sorted(DATA_DIR_DICT.keys())}"
        )

    if split not in SPLIT_FILENAMES:
        raise ValueError(f"Invalid split: {split}. Must be one of {sorted(SPLIT_FILENAMES.keys())}")

    data_dir = Path(DATA_DIR_DICT[dataset_name])
    file_name = SPLIT_FILENAMES[split]
    file_path = data_dir / file_name

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found at {file_path}")

    examples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            record = line.strip()
            if not record:
                continue
            examples.append(json.loads(record))

    if not examples:
        raise ValueError(f"No examples found in {file_path}")

    dataset = Dataset.from_dict(
        {
            "context": [ex["context"] for ex in examples],
            "question": [ex["question"] for ex in examples],
            "answer": [ex["answer"] for ex in examples],
        }
    )

    return dataset
