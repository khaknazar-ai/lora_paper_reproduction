from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re


ANSWER_TAG_PATTERN = re.compile(
    r"<answer>\s*(?P<answer>.*?)\s*</answer>",
    flags=re.IGNORECASE | re.DOTALL,
)

FINAL_ANSWER_PATTERN = re.compile(
    r"Final answer:\s*(?P<answer>[^\n\r<]+)",
    flags=re.IGNORECASE,
)

NUMERIC_LITERAL_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"
)

TRAILING_PUNCTUATION = " \t\r\n.,"


@dataclass(frozen=True)
class ParsedAnswer:
    answer_text: str | None
    format_valid: bool
    format_name: str | None
    error: str | None


def clean_answer_text(text: str) -> str:
    return text.strip().strip(TRAILING_PUNCTUATION).strip()


def parse_strict_answer(output: str) -> ParsedAnswer:
    """Parse only the fixed allowed strict answer formats.

    This function intentionally does not support many common answer styles.
    That is a project decision: invalid formatting should be reported, not repaired.
    """

    if not output or not output.strip():
        return ParsedAnswer(
            answer_text=None,
            format_valid=False,
            format_name=None,
            error="empty_output",
        )

    tag_match = ANSWER_TAG_PATTERN.search(output)
    if tag_match:
        answer = clean_answer_text(tag_match.group("answer"))
        if answer:
            return ParsedAnswer(
                answer_text=answer,
                format_valid=True,
                format_name="answer_tag",
                error=None,
            )
        return ParsedAnswer(
            answer_text=None,
            format_valid=False,
            format_name="answer_tag",
            error="empty_answer_tag",
        )

    final_match = FINAL_ANSWER_PATTERN.search(output)
    if final_match:
        answer = clean_answer_text(final_match.group("answer"))
        if answer:
            return ParsedAnswer(
                answer_text=answer,
                format_valid=True,
                format_name="final_answer_line",
                error=None,
            )
        return ParsedAnswer(
            answer_text=None,
            format_valid=False,
            format_name="final_answer_line",
            error="empty_final_answer",
        )

    return ParsedAnswer(
        answer_text=None,
        format_valid=False,
        format_name=None,
        error="format_invalid",
    )


def parse_numeric_literal(text: str) -> Fraction | None:
    """Parse a single numeric literal.

    Supported:
    - integers: 42
    - decimals: 42.0
    - fractions: 1/2

    Not supported by design:
    - arithmetic expressions: 40 + 2
    - symbolic expressions
    """

    candidate = clean_answer_text(text).replace(",", "")

    if not candidate:
        return None

    if re.search(r"[+*^=()]|\s-\s|\s/\s", candidate):
        return None

    try:
        return Fraction(candidate)
    except ValueError:
        return None


def answers_equal(predicted: str, reference: str) -> bool:
    predicted_num = parse_numeric_literal(predicted)
    reference_num = parse_numeric_literal(reference)

    if predicted_num is not None and reference_num is not None:
        return predicted_num == reference_num

    return clean_answer_text(predicted).lower() == clean_answer_text(reference).lower()


def parse_lenient_numeric_answer(output: str) -> str | None:
    """Recover a simple numeric literal for secondary lenient accuracy.

    This is not used for strict Pass@1.

    It does not evaluate expressions. It only returns the last standalone numeric
    literal that appears in the model output.
    """

    if not output or not output.strip():
        return None

    matches = NUMERIC_LITERAL_PATTERN.findall(output)
    if not matches:
        return None

    candidate = clean_answer_text(matches[-1])
    if parse_numeric_literal(candidate) is None:
        return None

    return candidate
