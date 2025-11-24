import argparse
import csv
import json
from itertools import islice
from pathlib import Path
from typing import Callable, Dict

from tqdm import tqdm

from src.utils.evaluation_util import (
    EvaluatorBundle,
    evaluate_prediction,
    load_evaluator,
)
"""
Evaluate prediction records using Google Gemini API and save summary metrics.
Sample usage:
    python evaluate_cq.py /path/to/predictions_dir --samples-per-file 10

Example commands:
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.125661 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.25066 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.5 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.001 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.00199474 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.0158322 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.0629961 --samples-per-file 10;
    python -m scripts.evaluate_cq /scratch/gpfs/ABDIENG/bw5889/results/TTA/111325/productthensum/llama1b/vary_c1/c2=0.0315811--samples-per-file 10

"""

PREDICTION_KEYS = ("base_combined", "base_question", "adapted_question")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate prediction records and save summary metrics."
    )
    parser.add_argument("predictions_dir", type=Path, help="Directory containing JSONL prediction files")
    parser.add_argument("--samples-per-file", type=int, default=None, help="Limit number of samples to evaluate per file")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log each record's inputs and evaluator outputs to stdout during evaluation.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the tqdm progress bar during evaluation.",
    )
    parser.add_argument(
        "--full-evaluation",
        action="store_true",
        help="Evaluate all prediction types (base_combined, base_question, adapted_question). Default: only adapted_question.",
    )
    return parser


def evaluate_records(
    bundle: EvaluatorBundle,
    predictions_path: Path,
    *,
    prediction_keys: tuple[str, ...],
    limit: int | None = None,
    verbose: bool = False,
    show_progress: bool = True,
) -> Dict[str, Dict[str, Dict[str, int]]]:
    counters: Dict[str, Dict[str, Dict[str, int]]] = {
        key: {"context": {"yes": 0, "total": 0}, "answer": {"yes": 0, "total": 0}}
        for key in prediction_keys
    }

    with predictions_path.open("r", encoding="utf-8") as handle:
        iterable = handle
        if limit is not None:
            iterable = islice(handle, limit)

        progress_bar = None
        log_fn: Callable[[str], None]
        if show_progress:
            progress_bar = tqdm(
                iterable,
                total=limit,
                desc="Evaluating records",
                unit="record",
            )
            iterator = enumerate(progress_bar)
            log_fn = tqdm.write
        else:
            iterator = enumerate(iterable)
            log_fn = print

        try:
            for index, line in iterator:
                if not line.strip():
                    continue
                record = json.loads(line)
                context = record.get("context", "")
                question = record.get("question", "")
                predictions = record.get("predictions", {})
                record_number = index + 1

                if verbose:
                    log_fn(
                        "\n".join(
                            [
                                "",
                                f"Record {record_number}",
                                f"Context: {context}",
                                f"Question: {question}",
                            ]
                        )
                    )

                for key in prediction_keys:
                    prediction = predictions.get(key)
                    if not prediction:
                        continue
                    context_ok, answer_ok, raw = evaluate_prediction(
                        bundle, context, question, prediction
                    )
                    counters[key]["context"]["total"] += 1
                    counters[key]["answer"]["total"] += 1
                    if context_ok:
                        counters[key]["context"]["yes"] += 1
                    if answer_ok:
                        counters[key]["answer"]["yes"] += 1

                    if verbose:
                        log_fn(
                            "\n".join(
                                [
                                    f"Prediction key: {key}",
                                    f"Prediction: {prediction}",
                                    f"Context OK: {context_ok}",
                                    "Context evaluator output:",
                                    raw["context"],
                                    f"Answer OK: {answer_ok}",
                                    "Answer evaluator output:",
                                    raw["answer"],
                                ]
                            )
                        )
        finally:
            if progress_bar is not None:
                progress_bar.close()
    return counters


def write_summary(summary: Dict[str, Dict[str, Dict[str, int]]], output_csv: Path) -> None:
    rows = []
    for prediction_type, metrics in summary.items():
        for metric, counts in metrics.items():
            total = counts["total"]
            yes = counts["yes"]
            percentage = (yes / total * 100.0) if total else 0.0
            rows.append(
                {
                    "prediction_type": prediction_type,
                    "metric": metric,
                    "yes": yes,
                    "total": total,
                    "percentage": f"{percentage:.2f}",
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("prediction_type", "metric", "yes", "total", "percentage")
        )
        writer.writeheader()
        writer.writerows(rows)


def process_directory(
    predictions_dir: Path,
    *,
    samples_per_file: int | None,
    prediction_keys: tuple[str, ...],
    verbose: bool,
    show_progress: bool,
) -> None:
    """Process all JSONL files in a directory and generate evaluation CSVs."""
    bundle = load_evaluator()

    # Find all JSONL files in the directory (top-level only)
    jsonl_files = sorted(predictions_dir.glob("*.jsonl"))

    if not jsonl_files:
        print(f"No JSONL files found in {predictions_dir}")
        return

    # Create output directory
    output_dir = predictions_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each file
    succeeded = 0
    failed = 0

    print(f"Found {len(jsonl_files)} JSONL files to process")
    print(f"Output directory: {output_dir}")
    print()

    for jsonl_file in jsonl_files:
        print(f"Processing: {jsonl_file.name}")
        try:
            summary = evaluate_records(
                bundle,
                jsonl_file,
                prediction_keys=prediction_keys,
                limit=samples_per_file,
                verbose=verbose,
                show_progress=show_progress,
            )

            output_csv = output_dir / f"{jsonl_file.stem}.csv"
            write_summary(summary, output_csv)
            print(f"  ✓ Saved to: {output_csv.name}")
            succeeded += 1
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            failed += 1
        print()

    print(f"Summary: {succeeded} succeeded, {failed} failed")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.predictions_dir.is_dir():
        print(f"Error: {args.predictions_dir} is not a valid directory")
        return

    if args.full_evaluation:
        keys = ("base_combined", "base_question", "adapted_question")
    else:
        keys = ("adapted_question",)

    process_directory(
        args.predictions_dir,
        samples_per_file=args.samples_per_file,
        prediction_keys=keys,
        verbose=args.verbose,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
