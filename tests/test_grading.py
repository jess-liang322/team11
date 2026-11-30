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
    # Real untrained Qwen3-0.6B (4-bit) outputs, Nov 26: empty label line, answer in \boxed{} below.
    ("### Final answer:\n\n$$\n\\boxed{\\text{Final answer: 42}}\n$$", "42", (True, "labeled")),
    ("### Final answer:\n\n$$\n\\boxed{\\text{Final answer: 12.90}}\n$$", "12.9", (True, "labeled")),
    ("### Final Answer:\n\n$$\n\\boxed{800}\n$$", "600", (False, "labeled")),
    # Placeholder copied from the instruction is not a label; the real label above it counts.
    ("### Final answer:\n\n$$\n\\boxed{9}\n$$\n\nFinal answer: <number>.", "9", (True, "labeled")),
    ("Profit: 6000 - 16500 = -10500\n\n### Final answer:\nFinal answer: <number>.", "3000", (False, "unparsed")),
    ("Final answer: <number>.", "42", (False, "unparsed")),
    ("Final answer: <15>.", "15", (True, "labeled")),  # a real number in brackets still counts
    # Real untrained 4-bit test outputs, Nov 29: label inside a LaTeX \text{} command.
    ("### Final answer:\n\n$$\n\\text{Final answer: } 24\n$$", "24", (True, "labeled")),
    ("### Final answer:\n$$\n\\text{Final answer: } 2880\n$$", "144", (False, "labeled")),
    ("$\\text{Final answer:} 27$", "27", (True, "labeled")),
    ("### Final answer:\n$$\n\\text{Final answer: } <number>\n$$", "5", (False, "unparsed")),
    # No label: last \boxed{} first (status "boxed"), even if numbers follow it.
    ("So the total is \\boxed{56}. Check: 2 + 2 = 4", "56", (True, "boxed")),
    ("The total is \\boxed{\\$300}.", "300", (True, "boxed")),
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
