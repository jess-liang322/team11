"""GSM8K answer grader shared by every evaluation in the project.

Rule (decided Nov 25, see docs/decisions.md): read the LAST "Final answer:" line
and take the FIRST number on it, ignoring units ("18 dollars" -> 18). Markdown
around the label is allowed, and if the label line has no number we read the
next non-empty line. Without any label, fall back to the last number in the text.

\boxed{} (Nov 26, after reading the untrained baseline's outputs): Qwen3 often writes
"### Final answer:" then a LaTeX block with \boxed{...} a few lines below. If the label line
has no number, the first \boxed{} after the label is used before the next line. With no
label at all, the last \boxed{} is used before the last-number fallback (status "boxed").
Label lines that only repeat the instruction's placeholder ("Final answer: <number>.") are ignored.
LaTeX label (Nov 29, untrained 4-bit test answers): "\text{Final answer: } 24" counts as a label line.

grade_answer returns (correct, parse_status), where parse_status is
"labeled", "boxed", "fallback" or "unparsed". Log the status: it separates format
problems from math problems.
"""
import re
from decimal import Decimal

NUM = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
# Allow markdown around the label, e.g. "**Final answer:** 18" or "## Final answer: 18", and a LaTeX
# text command (Nov 29, untrained 4-bit test answers): "\text{Final answer: } 24" or "$\text{Final answer:} 24$".
LABEL = re.compile(r"^[ \t>#*_$-]*(?:\\(?:text|textbf|mathrm)\s*\{)?[ \t*_]*Final answer[ \t*_]*:[ \t*_}]*(.*)$",
                   re.I | re.M)
ANY_NUMBER = re.compile(rf"(?<![\w.,/])({NUM})(?![\w,/]|\.\d)")
# \boxed{...}, allowing one level of nested braces, e.g. \boxed{\text{Final answer: 42}}.
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
# The instruction's placeholder copied verbatim ("Final answer: <number>."): not an answer, skip it.
PLACEHOLDER = re.compile(r"^[\s*_]*<\s*number\s*>[\s*_.]*$", re.I)


def as_number(text):
    return Decimal(text.replace(",", "").replace("$", "").strip())


def grade_answer(generated_text, reference):
    """Grade one model answer. Pass only the newly generated text, not the question."""
    labels = [m for m in LABEL.finditer(generated_text) if not PLACEHOLDER.match(m.group(1))]

    if labels:
        last = labels[-1]
        numbers = ANY_NUMBER.findall(last.group(1))
        if not numbers:
            # "Final answer:" alone on its line: the first \boxed{} after it, else the next non-empty line.
            after = generated_text[last.end():]
            boxed = BOXED.findall(after)
            if boxed:
                numbers = ANY_NUMBER.findall(boxed[0])
            else:
                rest = after.strip().splitlines()
                numbers = ANY_NUMBER.findall(rest[0]) if rest else []
        if not numbers:
            return False, "unparsed"
        return as_number(numbers[0]) == as_number(reference), "labeled"

    boxed = [ANY_NUMBER.findall(b) for b in BOXED.findall(generated_text)]
    if boxed and boxed[-1]:
        return as_number(boxed[-1][0]) == as_number(reference), "boxed"

    numbers = ANY_NUMBER.findall(generated_text)
    if not numbers:
        return False, "unparsed"
    return as_number(numbers[-1]) == as_number(reference), "fallback"
