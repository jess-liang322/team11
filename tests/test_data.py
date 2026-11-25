"""Prepared data must be byte-identical on every machine (Mac, Colab, VM).

If this fails, someone's splits differ: do not train on them.
Hashes recorded from notebooks/01_data_prep.ipynb on Nov 25.
"""
import hashlib
import json

import pytest

from team11.formatting import load_jsonl
from team11.grading import grade_answer

EXPECTED = {
    "train.jsonl": (6973, "caf0a9f64dea9b8831465719d00e226bc1677c4335c6a1cfd3666ddc61d9244f"),
    "validation.jsonl": (500, "08708d66c67cfde872c9a11f4e488199bf8f01f0f499e03d67cab35f9f665cc9"),
    "pilot/train_32.jsonl": (32, "ff9b5b2955477fbe94698ef1ff0fcdf2ac6042aa4917c5f47c39ce6e64703c2b"),
    "pilot/validation_8.jsonl": (8, "42ffa6d9e1192cc0e54a4a89d38230f166b5817e83c48ecc0e769ab6815542b8"),
    "evaluation/test.jsonl": (1319, "ab0a0363b4020ea6b481b071080315122f6a0b083b50be119d654f47bade5839"),
}


@pytest.mark.parametrize("name", EXPECTED)
def test_file_matches_expected_hash(data_dir, name):
    rows, sha = EXPECTED[name]
    path = data_dir / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    assert len(load_jsonl(path)) == rows


def test_manifest_agrees(data_dir):
    manifest = json.loads((data_dir / "manifest.json").read_text())
    assert {n: (f["rows"], f["sha256"]) for n, f in manifest["files"].items()} == EXPECTED


def test_grader_accepts_every_gold_answer(data_dir, train_rows):
    rows = train_rows + load_jsonl(data_dir / "validation.jsonl")
    bad = [r["id"] for r in rows
           if grade_answer(r["completion"][0]["content"], r["final_answer"]) != (True, "labeled")]
    assert not bad, bad[:10]
