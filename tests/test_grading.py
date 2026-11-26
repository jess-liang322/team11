"""Tests for src/team11/grading.py.  Run with:  pytest tests/ -v"""

import json
import os
from pathlib import Path

import pytest

from team11.grading import grade_answer, grade_both

FIXTURES = Path(__file__).parent / "fixtures"


# --- Strict mode must behave exactly as described in Project_Data_Setup.ipynb ---------

@pytest.mark.parametrize("text, ref, expected", [
    ("Final answer: $1,200.00", "1200", (True, "labeled")),
    ("I started with 5. There are 3 left.", "3.0", (True, "fallback")),
    ("Final answer: 30", "3", (False, "labeled")),
    ("I don't know.", "3", (False, "unparsed")),
    ("Final answer: 18 eggs", "18", (False, "unparsed")),
    ("Final answer: <15>.", "15", (False, "unparsed")),
])
def test_strict_matches_notebook(text, ref, expected):
    assert grade_answer(text, ref, mode="strict") == expected


# --- Lenient mode: formatting habits seen from initial testing ------------------------

@pytest.mark.parametrize("text, ref, expected", [
    ("Final answer: <15>.", "15", (True, "labeled")),            # copied placeholder
    ("**Final answer: <56>**.", "56", (True, "labeled")),        # bold
    ("**Final Answer:** 56", "56", (True, "labeled")),           # bold label only
    ("### Final Answer:\n\n$$\n\\boxed{800}\n$$", "800", (True, "boxed")),
    ("The total is \\boxed{\\$300}.", "300", (True, "boxed")),
    ("\\boxed{300 \\text{ dollars}}", "300", (True, "boxed")),
    ("Final answer: 18 eggs", "18", (True, "labeled")),          # units
    ("Final answer: $1,200.00", "1200", (True, "labeled")),
    ("Final answer: <680>.", "90", (False, "labeled")),          # parsed, but wrong
    ("I started with 5. There are 3 left.", "3", (True, "fallback")),
    ("I don't know.", "3", (False, "unparsed")),
])
def test_lenient_handles_observed_formats(text, ref, expected):
    assert grade_answer(text, ref, mode="lenient") == expected


@pytest.mark.parametrize("text", [
    "Final answer: Carrie saves 90 dollars",   # words before the number
    "Final answer: 18 / 2 = 9",                # an expression, not an answer
    "Final answer: between 8 and 9",
])
def test_lenient_does_not_forgive_content(text):
    # Lenient forgives formatting only. A label whose value isn't a number
    # stays unparsed instead of falling back to "last number in the text".
    assert grade_answer(text, "9", mode="lenient") == (False, "unparsed")


def test_lenient_agrees_whenever_strict_finds_a_clean_label():
    cases = [("Final answer: 42", "42"), ("Final answer: $7.50.", "7.5"),
             ("Work...\nFinal answer: -3", "-3"), ("Final answer: 10", "11")]
    for text, ref in cases:
        assert grade_answer(text, ref, "strict")[1] == "labeled"
        assert grade_answer(text, ref, "lenient") == grade_answer(text, ref, "strict")


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        grade_answer("Final answer: 1", "1", mode="loose")


# --- Sample runs -------------

PILOT_EXPECTED = {
    #                     strict                 lenient
    "gsm8k-train-06558": ((False, "unparsed"), (True,  "labeled")),  # <15>
    "gsm8k-train-06121": ((False, "unparsed"), (False, "labeled")),  # <680>, ref 90: real error
    "gsm8k-train-00667": ((False, "unparsed"), (True,  "labeled")),  # <6>
    "gsm8k-train-04813": ((False, "unparsed"), (True,  "labeled")),  # <300>
    "gsm8k-train-05370": ((True,  "fallback"), (True,  "labeled")),  # **...<56>**, strict right by luck
    "gsm8k-train-05018": ((False, "fallback"), (False, "boxed")),    # \boxed{12}, ref 1: real error
    "gsm8k-train-07127": ((False, "unparsed"), (True,  "labeled")),  # <700>
    "gsm8k-train-04738": ((False, "fallback"), (False, "boxed")),    # \boxed{800}, ref 600: real error
}


def load_pilot():
    with open(FIXTURES / "baseline_pilot8.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("row", load_pilot(), ids=lambda r: r["id"])
def test_real_pilot_outputs(row):
    strict, lenient = PILOT_EXPECTED[row["id"]]
    assert grade_answer(row["output"], row["reference"], "strict") == strict
    assert grade_answer(row["output"], row["reference"], "lenient") == lenient


def test_pilot_totals():
    rows = load_pilot()
    strict = sum(grade_answer(r["output"], r["reference"], "strict")[0] for r in rows)
    lenient = sum(grade_answer(r["output"], r["reference"], "lenient")[0] for r in rows)
    assert (strict, lenient) == (1, 5)


def test_grade_both_fields():
    out = grade_both("Final answer: <15>.", "15")
    assert out == {"strict_pred": None, "strict_status": "unparsed", "strict_correct": False,
                   "lenient_pred": "15", "lenient_status": "labeled", "lenient_correct": True}


# --- Every gold answer must grade as correct + labeled in BOTH modes --------

DATA = os.environ.get("GSM8K_DATA")


@pytest.mark.skipif(not DATA, reason="set GSM8K_DATA to the gsm8k_prepared folder")
@pytest.mark.parametrize("mode", ["strict", "lenient"])
def test_all_gold_answers(mode):
    failures, total = [], 0
    for name in ("train.jsonl", "validation.jsonl"):
        with open(Path(DATA) / name, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                total += 1
                result = grade_answer(row["completion"][0]["content"], row["final_answer"], mode)
                if result != (True, "labeled"):
                    failures.append(row["id"])
    assert total == 7473
    assert not failures, failures[:10]


# --- 100 real validation outputs from the untrained model (hand-reviewed) ---

def load_val100():
    with open(FIXTURES / "baseline_val100.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def test_val100_totals_and_statuses():
    from collections import Counter
    rows = load_val100()
    graded = [grade_both(r["output"], r["reference"]) for r in rows]
    assert sum(g["strict_correct"] for g in graded) == 17
    assert sum(g["lenient_correct"] for g in graded) == 66
    assert Counter(g["lenient_status"] for g in graded) == {"labeled": 76, "boxed": 23, "fallback": 1}


def test_boxed_label_inside_text():
    # gsm8k-train-02852: the model put the label inside \boxed{\text{...}}
    out = "### Final Answer:\n\n$$\n\\boxed{\\text{Final answer: 4}}\n$$"
    assert grade_answer(out, "4", "lenient") == (True, "boxed")


def test_truncated_output_is_a_fallback_not_an_answer():
    # gsm8k-train-04201 hit the 512-token limit mid-sentence. The grader can
    # only fall back to the last number ("Step 3" -> 3). The eval script must
    # record hit_max_tokens so these are visible and never counted as answers.
    row = next(r for r in load_val100() if r["id"] == "gsm8k-train-04201")
    assert grade_answer(row["output"], row["reference"], "lenient") == (False, "fallback")
