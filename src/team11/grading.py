"""GSM8K answer grading

Two modes:

strict (should be identical to response listed in Project_Data_Setup.ipynb)
    1. If there is a line starting with "Final answer:", its value must be a
       plain number (optionally "$" and a trailing "."). Otherwise -> unparsed.
    2. If there is no such line, use the last standalone number -> fallback.
    3. No numbers at all -> unparsed.

lenient (reported alongside results from strict grading, so "format gain" is not counted as "math gain")
    Handles the format habits we saw in the untrained Qwen3-0.6B baseline:
      - placeholder brackets copied from the instruction:  Final answer: <15>.
      - markdown around the label:  **Final answer: <56>**.  /  ### Final Answer:
      - \\boxed{N}, alone or under an empty "Final answer:" heading
      - units after the number:  Final answer: 18 eggs
    Order: labeled -> boxed -> fallback (last number in the text) -> unparsed.

*Don't pass the question text during evaluation
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

__all__ = ["grade_answer", "grade_both", "extract_answer", "as_number"]

# ---------------------------------------------------------------------------
# Strict mode
# ---------------------------------------------------------------------------
NUM = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
LABEL = re.compile(r"^[ \t]*Final answer:[ \t]*(.*)$", re.I | re.M)
VALUE = re.compile(rf"^[ \t]*\$?[ \t]*({NUM})[ \t]*\.?[ \t]*$")
ANY_NUMBER = re.compile(rf"(?<![\w.,/])({NUM})(?![\w,/]|\.\d)")


def as_number(text: str) -> Decimal:
    """'$1,200.00' -> Decimal('1200.00'). Decimal avoids float rounding errors."""
    return Decimal(text.replace(",", "").replace("$", "").strip())


def _strict_extract(text: str) -> tuple[Decimal | None, str]:
    labeled = LABEL.findall(text)
    if labeled:
        match = VALUE.fullmatch(labeled[-1])
        if not match:
            return None, "unparsed"
        return as_number(match.group(1)), "labeled"
    numbers = ANY_NUMBER.findall(text)
    if not numbers:
        return None, "unparsed"
    return as_number(numbers[-1]), "fallback"


# ---------------------------------------------------------------------------
# Lenient mode
# ---------------------------------------------------------------------------
# A "Final answer" line, allowing leading markdown (#, *, _, >, -) and markdown
# around the colon, e.g. "### Final Answer:", "**Final answer:** 56".
LENIENT_LABEL = re.compile(
    r"^[ \t>#*_\-]*Final answer[ \t]*[*_]*[ \t]*:[ \t]*[*_]*[ \t]*(.*)$", re.I | re.M
)
# \boxed{...}, allowing one level of nested braces such as \boxed{300 \text{ dollars}}.
BOXED = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
# A number, optionally followed by unit words ("18 eggs", "15 minutes", "25%").
# Anything containing another digit after the number is rejected.
NUMBER_WITH_UNITS = re.compile(rf"^({NUM})(?:[ \t]*[A-Za-z%][A-Za-z%\s./'-]*)?$")


def _clean_value(value: str) -> Decimal | None:
    """Turn a messy answer value into a number, or None if it isn't one."""
    boxed = BOXED.findall(value)
    if boxed:
        value = boxed[-1]
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r" \1", value)  # \text{ dollars} -> dollars
    value = re.sub(r"\\[,;!: ]", " ", value)                 # LaTeX spacing
    value = value.replace("\\$", "$")
    value = re.sub(r"[*_`<>$]|\\\(|\\\)|\\\[|\\\]", "", value)  # markdown, brackets, $
    value = value.strip()
    # A label repeated inside the value, e.g. \boxed{\text{Final answer: 4}}
    value = re.sub(r"^Final answer[ \t]*:", "", value, flags=re.I)
    value = value.strip().rstrip(".,;:!").strip()
    match = NUMBER_WITH_UNITS.fullmatch(value)
    if not match:
        return None
    try:
        return as_number(match.group(1))
    except InvalidOperation:
        return None


def _lenient_extract(text: str) -> tuple[Decimal | None, str]:
    labels = [v for v in LENIENT_LABEL.findall(text) if v.strip(" \t*_.:")]
    if labels:
        number = _clean_value(labels[-1])
        if number is not None:
            return number, "labeled"
        # A label with an unreadable value (e.g. "Final answer: Carrie saves 90")
        # is not rescued by later rules: we only forgive formatting, not content.
        if not BOXED.search(labels[-1]):
            return None, "unparsed"

    # No usable label (none, or an empty heading like "### Final Answer:").
    boxed = BOXED.findall(text)
    if boxed:
        number = _clean_value(boxed[-1])
        if number is not None:
            return number, "boxed"

    numbers = ANY_NUMBER.findall(text)
    if not numbers:
        return None, "unparsed"
    return as_number(numbers[-1]), "fallback"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_answer(generated_text: str, mode: str = "strict") -> tuple[Decimal | None, str]:
    """Return (number or None, status). Status: labeled / boxed / fallback / unparsed."""
    if mode == "strict":
        return _strict_extract(generated_text)
    if mode == "lenient":
        return _lenient_extract(generated_text)
    raise ValueError(f"mode must be 'strict' or 'lenient', got {mode!r}")


def grade_answer(generated_text: str, reference: str, mode: str = "strict") -> tuple[bool, str]:
    """Return (correct, status). Same signature and strict behavior as the notebook."""
    number, status = extract_answer(generated_text, mode)
    correct = number is not None and number == as_number(reference)
    return correct, status


def grade_both(generated_text: str, reference: str) -> dict:
    """Grade in both modes. Use this in eval scripts and save every field."""
    out = {}
    for mode in ("strict", "lenient"):
        number, status = extract_answer(generated_text, mode)
        out[f"{mode}_pred"] = None if number is None else format(number.normalize(), "f")
        out[f"{mode}_status"] = status
        out[f"{mode}_correct"] = number is not None and number == as_number(reference)
    return out
