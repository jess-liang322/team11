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
