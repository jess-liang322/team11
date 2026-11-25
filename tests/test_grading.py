"""The grader's rules (docs/decisions.md, Nov 25). Runs anywhere, no downloads."""
import pytest

from team11.grading import grade_answer


@pytest.mark.parametrize("text, reference, expected", [
    # Labeled answers: first number on the last "Final answer:" line, units ignored.
    ("Final answer: $1,200.00", "1200", (True, "labeled")),
    ("Final answer: 18 dollars", "18", (True, "labeled")),
    ("Final answer: 18 eggs.", "18", (True, "labeled")),
    ("**Final answer:** 18", "18", (True, "labeled")),
    ("Final answer:\n18", "18", (True, "labeled")),
    ("Final answer: 7\nWait.\nFinal answer: 9", "9", (True, "labeled")),
    ("Final answer: -4", "-4", (True, "labeled")),
    ("Final answer: 30", "3", (False, "labeled")),
    # No label: last standalone number, recorded as a fallback.
    ("I started with 5. There are 3 left.", "3.0", (True, "fallback")),
    # Nothing readable.
    ("Final answer: unknown", "3", (False, "unparsed")),
    ("I don't know.", "3", (False, "unparsed")),
])
def test_grade_answer(text, reference, expected):
    assert grade_answer(text, reference) == expected


def test_known_limitation_first_number_rule():
    # Documented trade-off of the "first number" rule: an equation on the label line.
    assert grade_answer("Final answer: 5 + 3 = 8", "8") == (False, "labeled")
