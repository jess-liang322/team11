"""scripts/make_self_distill_data.py: which generated answers become training examples. No GPU."""
import importlib.util

from team11 import formatting

spec = importlib.util.spec_from_file_location(
    "make_self_distill_data", formatting.find_repo_root() / "scripts" / "make_self_distill_data.py")
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)


def row(i, answer="5"):
    return {"id": f"gsm8k-train-{i:05d}", "question": "Tom has 2 apples and buys 3. How many?",
            "prompt": [{"role": "user", "content": "Solve the math problem.\n\nTom has 2 apples and buys 3. How many?"}],
            "final_answer": answer,
            "completion": [{"role": "assistant", "content": "2 + 3 = 5\nFinal answer: 5"}]}


def test_keep_and_drop_reasons(tokenizer):
    rows = [row(0), row(1), row(2), row(3), row(4)]
    answers = [  # (text, n_new_tokens, ended_with_end_token)
        ("Tom has 2 + 3 = 5 apples.\n\nFinal answer: 5", 20, True),      # correct, labeled -> kept
        ("2 + 3 = 6\n\nFinal answer: 6", 15, True),                       # wrong
        ("He has 2 + 3 = 5 apples", 12, True),                            # right only by last-number fallback
        ("2 + 3 = 5 and then 5 + 5 + 5 + 5", 512, False),                 # cut off at the limit
        ("### Final Answer:\n$$\n\\boxed{5}\n$$", 18, True),              # correct, boxed -> kept
    ]
    kept, records, reasons = sd.choose(rows, answers, tokenizer, max_length=512)
    assert [r["reason"] for r in records] == [
        "kept", "wrong answer", "correct but no clear final answer (fallback)", "cut off at token limit", "kept"]
    assert reasons["kept"] == 2 and len(kept) == 2


def test_kept_example_uses_the_models_own_answer(tokenizer):
    text = "Tom has 2 + 3 = 5 apples.\n\nFinal answer: 5"
    [kept], _, _ = sd.choose([row(0)], [(text + "\n", 20, True)], tokenizer, max_length=512)
    assert kept["completion"] == [{"role": "assistant", "content": text}]  # replaces the reference solution
    assert kept["prompt"] == row(0)["prompt"]                            # same question and instruction
    assert kept["id"] == "gsm8k-train-00000" and kept["final_answer"] == "5"


def test_too_long_examples_are_dropped(tokenizer):
    long_answer = "Let me think. " * 300 + "\nFinal answer: 5"
    kept, records, _ = sd.choose([row(0)], [(long_answer, 500, True)], tokenizer, max_length=512)
    assert not kept and records[0]["reason"] == "longer than 512 tokens"


def test_generation_resumes_after_an_interruption(tmp_path, monkeypatch):
    """A Spot reclaim mid-run: the rerun answers only the questions not saved yet."""
    calls = []

    def fake_generate_all(model, tokenizer, rows, batch_size, max_new_tokens):
        calls.append([r["id"] for r in rows])
        if len(calls) == 2 and not getattr(fake_generate_all, "crashed", False):
            fake_generate_all.crashed = True
            raise RuntimeError("VM reclaimed")
        return [(f"answer to {r['id']}\nFinal answer: 5", 9, True) for r in rows]

    monkeypatch.setattr(sd, "CHUNK", 2)
    monkeypatch.setattr(sd, "load_for_eval", lambda baseline, model: (None, "base-bf16", {"model_id": "m", "model_revision": "r"}))
    monkeypatch.setattr(sd.formatting, "load_tokenizer", lambda *a: None)
    monkeypatch.setattr(sd, "load_generate_all", lambda: fake_generate_all)
    rows = [row(i) for i in range(5)]
    path = tmp_path / "generated.jsonl"
    args = type("Args", (), {"batch_size": 128, "max_new_tokens": 512, "teacher": "0.6b"})()

    try:
        sd.generate_missing(rows, path, args)
    except RuntimeError:
        pass
    assert len(sd.load_answers(path)) == 2             # the first chunk was saved before the crash
    sd.generate_missing(rows, path, args)                # rerun after the "reclaim"
    saved = sd.load_answers(path)
    assert sorted(saved) == [r["id"] for r in rows]       # every question answered exactly once
    assert calls[-2:] == [["gsm8k-train-00002", "gsm8k-train-00003"], ["gsm8k-train-00004"]]
    sd.generate_missing(rows, path, args)                # nothing left: no model is loaded again
    assert len(calls) == 4
