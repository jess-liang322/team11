"""GSM8K answer grader shared by every evaluation in the project.

Rule (decided Nov 25, see docs/decisions.md): read the LAST "Final answer:" line
and take the FIRST number on it, ignoring units ("18 dollars" -> 18). Markdown
around the label is allowed, and if the label line has no number we read the
next non-empty line. Without any label, fall back to the last number in the text.

grade_answer returns (correct, parse_status), where parse_status is
"labeled", "fallback" or "unparsed". Log the status: it separates format
problems from math problems.
"""
import re
from decimal import Decimal

NUM = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
# Allow markdown around the label, e.g. "**Final answer:** 18" or "## Final answer: 18".
LABEL = re.compile(r"^[ \t>#*_-]*Final answer[ \t*_]*:[ \t*_]*(.*)$", re.I | re.M)
ANY_NUMBER = re.compile(rf"(?<![\w.,/])({NUM})(?![\w,/]|\.\d)")


def as_number(text):
    return Decimal(text.replace(",", "").replace("$", "").strip())


def grade_answer(generated_text, reference):
    """Grade one model answer. Pass only the newly generated text, not the question."""
    labels = list(LABEL.finditer(generated_text))

    if labels:
        last = labels[-1]
        numbers = ANY_NUMBER.findall(last.group(1))
        if not numbers:
            # "Final answer:" alone on its line: read the next non-empty line.
            rest = generated_text[last.end():].strip().splitlines()
            numbers = ANY_NUMBER.findall(rest[0]) if rest else []
        if not numbers:
            return False, "unparsed"
        return as_number(numbers[0]) == as_number(reference), "labeled"

    numbers = ANY_NUMBER.findall(generated_text)
    if not numbers:
        return False, "unparsed"
    return as_number(numbers[-1]) == as_number(reference), "fallback"
