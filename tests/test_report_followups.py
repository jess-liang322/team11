"""scripts/compare_report_followups.py on small made-up answer files. No GPU."""
import importlib.util
import json

import pytest

from team11 import formatting

spec = importlib.util.spec_from_file_location(
    "compare_report_followups", formatting.find_repo_root() / "scripts" / "compare_report_followups.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


@pytest.fixture
def small(monkeypatch):
    """Shrink the test sets to 100 questions so made-up files stay small."""
    monkeypatch.setattr(cr, "N_QUESTIONS", {"gsm8k": 100, "mmlu": 100})
    return 100


def write(root, ev, name, n_correct, n=100):
    d = root / "results" / ev / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "test.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"id": f"q{i:03d}", "correct": int(i < n_correct), "n_tokens": 200}) + "\n")


def model(root, condition, method, seed, gsm8k, mmlu):
    name = cr.model_name(condition, method, seed)
    write(root, "gsm8k", name, gsm8k)
    write(root, "mmlu", name, mmlu)


def test_names_match_the_existing_runs():
    assert cr.model_name("main", "full", 2) == "full_lr1e-05_s2-step435"
    assert cr.model_name("teacher", "lora", 0) == "distill1.7b-lora_lr0.0002_s0-step364"
    assert cr.model_name("control", "qlora", 0) == "subsetrefs1.7b-qlora_lr0.0002_s0-step364"


def test_pooling_effects_and_decomposition(tmp_path, small):
    for base, acc in (("base-bf16", 56), ("base-4bit", 42)):
        write(tmp_path, "gsm8k", base, acc)
        write(tmp_path, "mmlu", base, 47)
    for s, acc in ((0, 48), (1, 50), (2, 46)):           # main LoRA: pooled 48
        model(tmp_path, "main", "lora", s, acc, 46)
    for s, acc in ((0, 64), (1, 66), (2, 62)):           # teacher LoRA: pooled 64
        model(tmp_path, "teacher", "lora", s, acc, 46)
    model(tmp_path, "control", "lora", 0, 50, 46)          # control LoRA: seed 0 only
    for s in (0, 1, 2):                                    # teacher full FT: pooled 65
        model(tmp_path, "teacher", "full", s, 65, 47)

    out, missing, seeds = cr.compare(tmp_path)
    assert seeds[("teacher", "lora")] == [0, 1, 2] and seeds[("control", "lora")] == [0]
    get = lambda **kw: [r for r in out if all(r.get(k) == v for k, v in kw.items())]

    teacher = get(section="condition", condition="teacher", method="lora", eval="gsm8k")[0]
    assert teacher["pooled_accuracy"] == 64.0 and teacher["vs_own_start"] == 8.0

    # pairwise effects pool the seeds both conditions have
    assert get(section="data_effect", method="lora", effect="total", eval="gsm8k")[0]["difference"] == 16.0
    assert get(section="data_effect", method="lora", effect="total", eval="gsm8k")[0]["seeds"] == "0 1 2"
    sol = get(section="data_effect", method="lora", effect="solutions", eval="gsm8k")[0]
    assert sol["seeds"] == "0" and sol["difference"] == 14.0   # seed 0: 64 - 50
    # decomposition uses seed 0 for all three, so it adds up
    dec = {r["effect"]: r["difference"] for r in get(section="decomposition", method="lora", eval="gsm8k")}
    assert dec == {"total": 16.0, "solutions": 14.0, "questions": 2.0}
    assert dec["solutions"] + dec["questions"] == dec["total"]

    lora_full = get(section="methods_on_teacher", a="lora", b="full", eval="gsm8k")[0]
    assert lora_full["difference"] == -1.0 and lora_full["seeds"] == "0 1 2"
    assert any("qlora" in m for m in missing)   # QLoRA absent: listed, not an error


def test_incomplete_file_is_an_error(tmp_path, small):
    write(tmp_path, "gsm8k", cr.model_name("teacher", "lora", 1), 50, n=99)
    with pytest.raises(ValueError, match="expected 100"):
        cr.load_rows(tmp_path, "gsm8k", cr.model_name("teacher", "lora", 1))


def test_main_saves_json_csv_and_markdown(tmp_path, small, monkeypatch, capsys):
    for base in ("base-bf16", "base-4bit"):
        write(tmp_path, "gsm8k", base, 50)
        write(tmp_path, "mmlu", base, 50)
    for c in ("main", "teacher", "control"):
        model(tmp_path, c, "lora", 0, 60, 50)
    monkeypatch.setattr("sys.argv", ["compare_report_followups.py", "--root", str(tmp_path)])
    cr.main()
    d = tmp_path / cr.OUT_DIR
    saved = json.loads((d / "comparison.json").read_text())
    assert saved["seeds_found"]["teacher lora"] == [0] and saved["rows"]
    assert (d / "comparison.csv").read_text().startswith("section,")
    assert "## Decomposition" in (d / "comparison.md").read_text()
