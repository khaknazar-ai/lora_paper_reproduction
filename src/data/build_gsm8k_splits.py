from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset


GSM8K_FINAL_ANSWER_PATTERN = re.compile(r"####\s*(?P<answer>.+?)\s*$")


@dataclass(frozen=True)
class ReasoningExample:
    example_id: str
    source: str
    split: str
    question: str
    reference_answer: str
    reference_solution: str


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def extract_gsm8k_final_answer(solution: str) -> str:
    """Extract the official GSM8K final answer from the dataset solution field.

    This function is used only for benchmark ground truth construction.

    It is not used to parse model predictions.
    Model predictions are parsed by the fixed project parser in src/evaluation/parser.py.
    """

    match = GSM8K_FINAL_ANSWER_PATTERN.search(solution.strip())
    if not match:
        raise ValueError(f"Could not extract GSM8K final answer from solution: {solution[:200]}")

    return match.group("answer").strip().replace(",", "")


def make_example(raw_example: dict[str, Any], split: str, index: int) -> ReasoningExample:
    question = raw_example["question"].strip()
    solution = raw_example["answer"].strip()
    reference_answer = extract_gsm8k_final_answer(solution)

    return ReasoningExample(
        example_id=f"gsm8k_{split}_{index:05d}",
        source="gsm8k",
        split=split,
        question=question,
        reference_answer=reference_answer,
        reference_solution=solution,
    )


def write_jsonl(path: Path, examples: list[ReasoningExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(asdict(example), ensure_ascii=False) + "\n")


def build_splits(config_path: Path) -> None:
    config = load_yaml(config_path)

    dataset_name = config["dataset_name"]
    dataset_config = config["dataset_config"]
    seed = int(config["seed"])

    train_size = int(config["splits"]["train_sft_pool_size"])
    validation_size = int(config["splits"]["validation_eval_size"])
    test_size = int(config["splits"]["test_eval_size"])

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)

    print(f"Loading dataset: {dataset_name} / {dataset_config}")
    dataset = load_dataset(dataset_name, dataset_config)

    train_raw = list(dataset["train"])
    test_raw = list(dataset["test"])

    random.shuffle(train_raw)
    random.shuffle(test_raw)

    if train_size + validation_size > len(train_raw):
        raise ValueError(
            f"Requested train + validation size = {train_size + validation_size}, "
            f"but GSM8K train split has only {len(train_raw)} examples."
        )

    if test_size > len(test_raw):
        raise ValueError(
            f"Requested test size = {test_size}, but GSM8K test split has only "
            f"{len(test_raw)} examples."
        )

    train_pool_raw = train_raw[:train_size]
    validation_raw = train_raw[train_size : train_size + validation_size]
    test_eval_raw = test_raw[:test_size]

    train_examples = [
        make_example(raw_example, split="train_sft_pool", index=index)
        for index, raw_example in enumerate(train_pool_raw)
    ]
    validation_examples = [
        make_example(raw_example, split="validation_eval", index=index)
        for index, raw_example in enumerate(validation_raw)
    ]
    test_examples = [
        make_example(raw_example, split="test_eval", index=index)
        for index, raw_example in enumerate(test_eval_raw)
    ]

    write_jsonl(output_dir / "train_sft_pool.jsonl", train_examples)
    write_jsonl(output_dir / "validation_eval.jsonl", validation_examples)
    write_jsonl(output_dir / "test_eval.jsonl", test_examples)

    manifest = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "seed": seed,
        "train_sft_pool_size": len(train_examples),
        "validation_eval_size": len(validation_examples),
        "test_eval_size": len(test_examples),
        "teacher_data_allowed_for": ["train_sft_pool.jsonl"],
        "teacher_data_forbidden_for": [
            "validation_eval.jsonl",
            "test_eval.jsonl",
        ],
        "files": {
            "train_sft_pool": str(output_dir / "train_sft_pool.jsonl"),
            "validation_eval": str(output_dir / "validation_eval.jsonl"),
            "test_eval": str(output_dir / "test_eval.jsonl"),
        },
    }

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print()
    print("Created fixed GSM8K splits:")
    print(f"- train_sft_pool: {len(train_examples)}")
    print(f"- validation_eval: {len(validation_examples)}")
    print(f"- test_eval: {len(test_examples)}")
    print()
    print(f"Manifest: {output_dir / 'manifest.json'}")
    print()
    print("Integrity rule:")
    print("Teacher rationales may be generated only for train_sft_pool.jsonl.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed GSM8K local splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/gsm8k_splits.yaml"),
        help="Path to dataset split config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_splits(config_path=args.config)


if __name__ == "__main__":
    main()
