from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.parser import answers_equal, parse_strict_answer


GSM8K_FINAL_MARKER_PATTERN = re.compile(r"\n?####\s*.+?\s*$", flags=re.DOTALL)


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class SFTExample:
    example_id: str
    source: str
    split: str
    supervision_type: str
    messages: list[dict[str, str]]
    reference_answer: str


@dataclass(frozen=True)
class SFTDatasetReport:
    supervision_type: str
    train_examples: int
    validation_examples: int
    invalid_targets: int
    train_path: str
    validation_path: str
    notes: list[str]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {error}") from error

    return rows


def write_jsonl(path: Path, rows: list[SFTExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_user_message(question: str) -> str:
    return f"Problem:\n{question.strip()}"


def clean_gsm8k_rationale(reference_solution: str) -> str:
    """Remove the official GSM8K final-answer marker from the rationale text.

    This does not rewrite or correct the reasoning.
    It only removes the dataset's final answer suffix because the final answer is
    placed into the separate <answer> block.
    """

    rationale = GSM8K_FINAL_MARKER_PATTERN.sub("", reference_solution.strip()).strip()
    return rationale


def build_answer_only_assistant_message(reference_answer: str) -> str:
    """Build answer-only SFT target.

    This target intentionally does not include the GSM8K rationale.

    The goal is to create a fair baseline that teaches the output protocol and
    the final answer, but does not provide step-by-step reasoning supervision.
    """

    answer = str(reference_answer).strip()

    return (
        "<reasoning>\n"
        "Answer-only supervision: no rationale provided.\n"
        "</reasoning>\n"
        "<answer>\n"
        f"{answer}\n"
        "</answer>"
    )


def build_rationale_assistant_message(reference_solution: str, reference_answer: str) -> str:
    """Build rationale SFT target from GSM8K's human-written solution."""

    rationale = clean_gsm8k_rationale(reference_solution)
    answer = str(reference_answer).strip()

    return (
        "<reasoning>\n"
        f"{rationale}\n"
        "</reasoning>\n"
        "<answer>\n"
        f"{answer}\n"
        "</answer>"
    )


def build_assistant_message(raw_example: dict[str, Any], supervision_type: str) -> str:
    reference_answer = str(raw_example["reference_answer"]).strip()

    if supervision_type == "answer_only":
        return build_answer_only_assistant_message(reference_answer)

    if supervision_type == "rationale":
        return build_rationale_assistant_message(
            reference_solution=str(raw_example["reference_solution"]),
            reference_answer=reference_answer,
        )

    raise ValueError(f"Unsupported supervision_type: {supervision_type}")


def validate_target(target: str, reference_answer: str) -> bool:
    parsed = parse_strict_answer(target)

    return bool(
        parsed.format_valid
        and parsed.answer_text is not None
        and answers_equal(parsed.answer_text, str(reference_answer).strip())
    )


def convert_examples(
    raw_examples: list[dict[str, Any]],
    system_message: str,
    supervision_type: str,
    max_examples: int | None,
) -> tuple[list[SFTExample], int]:
    if max_examples is not None:
        raw_examples = raw_examples[:max_examples]

    converted = []
    invalid_targets = 0

    for raw_example in raw_examples:
        reference_answer = str(raw_example["reference_answer"]).strip()
        assistant_message = build_assistant_message(
            raw_example=raw_example,
            supervision_type=supervision_type,
        )

        if not validate_target(assistant_message, reference_answer):
            invalid_targets += 1

        messages = [
            asdict(ChatMessage(role="system", content=system_message.strip())),
            asdict(ChatMessage(role="user", content=build_user_message(raw_example["question"]))),
            asdict(ChatMessage(role="assistant", content=assistant_message)),
        ]

        converted.append(
            SFTExample(
                example_id=raw_example["example_id"],
                source=raw_example["source"],
                split=raw_example["split"],
                supervision_type=supervision_type,
                messages=messages,
                reference_answer=reference_answer,
            )
        )

    return converted, invalid_targets


def build_notes(supervision_type: str) -> list[str]:
    if supervision_type == "answer_only":
        return [
            "Answer-only SFT targets include the final answer but do not include GSM8K rationales.",
            "This dataset may teach output format adherence, but it is not rationale supervision.",
            "Rationale SFT is constructed as a separate dataset for controlled comparison.",
        ]

    if supervision_type == "rationale":
        return [
            "Rationale SFT targets use GSM8K's human-written reference solutions.",
            "The GSM8K final answer marker is removed from the rationale and placed into <answer>.",
            "This dataset provides reasoning supervision and can be compared against answer-only SFT.",
        ]

    raise ValueError(f"Unsupported supervision_type: {supervision_type}")


def build_sft_dataset(config_path: Path) -> SFTDatasetReport:
    config = load_yaml(config_path)

    train_input_path = Path(config["input"]["train_path"])
    validation_input_path = Path(config["input"]["validation_path"])

    train_output_path = Path(config["output"]["train_path"])
    validation_output_path = Path(config["output"]["validation_path"])
    report_path = Path(config["output"]["report_path"])

    supervision_type = str(config["dataset"]["supervision_type"])
    max_train_examples = config["dataset"].get("max_train_examples")
    max_validation_examples = config["dataset"].get("max_validation_examples")

    if max_train_examples is not None:
        max_train_examples = int(max_train_examples)

    if max_validation_examples is not None:
        max_validation_examples = int(max_validation_examples)

    system_message = str(config["prompt"]["system_message"])

    train_raw = read_jsonl(train_input_path)
    validation_raw = read_jsonl(validation_input_path)

    train_examples, train_invalid = convert_examples(
        raw_examples=train_raw,
        system_message=system_message,
        supervision_type=supervision_type,
        max_examples=max_train_examples,
    )
    validation_examples, validation_invalid = convert_examples(
        raw_examples=validation_raw,
        system_message=system_message,
        supervision_type=supervision_type,
        max_examples=max_validation_examples,
    )

    invalid_targets = train_invalid + validation_invalid

    write_jsonl(train_output_path, train_examples)
    write_jsonl(validation_output_path, validation_examples)

    report = SFTDatasetReport(
        supervision_type=supervision_type,
        train_examples=len(train_examples),
        validation_examples=len(validation_examples),
        invalid_targets=invalid_targets,
        train_path=str(train_output_path),
        validation_path=str(validation_output_path),
        notes=build_notes(supervision_type),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(report), file, indent=2, ensure_ascii=False)

    if invalid_targets > 0:
        raise ValueError(f"Found invalid SFT targets: {invalid_targets}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SFT chat dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sft_answer_only.yaml"),
        help="Path to SFT config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_sft_dataset(config_path=args.config)

    print("SFT dataset created.")
    print(f"Supervision type: {report.supervision_type}")
    print(f"Train examples: {report.train_examples}")
    print(f"Validation examples: {report.validation_examples}")
    print(f"Invalid targets: {report.invalid_targets}")
    print(f"Train path: {report.train_path}")
    print(f"Validation path: {report.validation_path}")


if __name__ == "__main__":
    main()