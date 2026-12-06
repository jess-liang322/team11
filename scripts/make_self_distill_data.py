"""Build a training file from the untrained model's OWN correct answers (self-distillation).

Why: fine-tuning on GSM8K's reference solutions lowered test accuracy for full FT and LoRA.
The fine-tuned models wrote about half as many tokens (~100 vs ~190): they copied the short
reference style and lost Qwen3's longer step-by-step reasoning. This builds a training set in
the model's own style instead: answer every training question, keep only the answers that are
correct, then fine-tune on those (rejection-sampling fine-tuning, as in STaR / RFT).

Only train.jsonl is used. Reference solutions are used only to check correctness; validation
and test are never read.

Usage (VM, venv active, repo root):
    python scripts/make_self_distill_data.py --limit 64     # quick check (~1 min)
    python scripts/make_self_distill_data.py                 # all 6,973 questions (~80 min on an L4)
Then train on it (same settings as the LoRA main runs):
    python scripts/train.py --method lora --lr 2e-4 --seed 0 \
        --train-file data/self_distill/train.jsonl --out-dir checkpoints_selfdistill

Resumable: answers are saved every 512 questions (data/self_distill/generated.jsonl); after a Spot
reclaim, rerun the same command and it continues where it stopped.

Writes:
    data/self_distill/generated.jsonl   raw answers, saved as they are generated
    data/self_distill/train.jsonl       kept examples, same format as data/gsm8k_prepared/train.jsonl
    data/self_distill/all_answers.jsonl every generated answer with its grade (for audits)
    results/self_distill/data_summary.json  counts: kept, and dropped by reason (commit this one)
"""
import argparse
import importlib.util
import json
import os
from collections import Counter

from team11 import formatting
from team11.grading import grade_answer
from team11.modeling import git_commit, load_for_eval
from team11.training import TrainConfig

CHUNK = 512  # questions answered between saves (~7 min on an L4)
KEEP_STATUSES = {"labeled", "boxed"}  # a clear final answer; "fallback" (last number) can be right by luck


def load_generate_all():
    """Reuse eval_gsm8k.py's batched greedy generation, so answers are produced exactly as in evaluation."""
    path = formatting.find_repo_root() / "scripts" / "eval_gsm8k.py"
    spec = importlib.util.spec_from_file_location("eval_gsm8k", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_all


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, default=None, help="first N training questions only (quick check)")
    p.add_argument("--batch-size", type=int, default=128, help="same as evaluation")
    p.add_argument("--max-new-tokens", type=int, default=512, help="same as evaluation")
    return p.parse_args()


def choose(rows, answers, tokenizer, max_length):
    """Decide, for each question, whether its generated answer becomes a training example.

    Returns (kept_rows, records, reasons): kept_rows in train.jsonl format with the model's answer
    as the completion; records = one line per question for the audit file; reasons = Counter.
    """
    kept, records, reasons = [], [], Counter()
    for row, (text, n_tokens, ended) in zip(rows, answers):
        correct, status = grade_answer(text, row["final_answer"])
        new_row = {**row, "completion": [{"role": "assistant", "content": text.strip()}]}
        length = len(formatting.encode_training_row(tokenizer, new_row)["input_ids"])
        if not ended:
            reason = "cut off at token limit"
        elif not correct:
            reason = "wrong answer"
        elif status not in KEEP_STATUSES:
            reason = f"correct but no clear final answer ({status})"
        elif length > max_length:
            reason = f"longer than {max_length} tokens"
        else:
            reason = "kept"
            kept.append(new_row)
        reasons[reason] += 1
        records.append({"id": row["id"], "correct": int(correct), "status": status, "truncated": not ended,
                        "n_tokens": n_tokens, "train_length": length, "reason": reason, "output": text})
    return kept, records, reasons


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_answers(path):
    """Answers generated so far (one JSON line per question), keyed by question id."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {a["id"]: a for a in map(json.loads, filter(str.strip, f))}


def generate_missing(rows, answers_path, args):
    """Answer the questions not yet in answers_path, saving after every chunk of CHUNK questions.

    A Spot VM can be reclaimed at any moment; rerunning the script continues where it stopped.
    """
    done = load_answers(answers_path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows) - len(todo)} of {len(rows)} questions already answered; {len(todo)} to go")
    if not todo:
        return
    model, _, _ = load_for_eval(baseline="bf16")  # the untrained model, exactly as in evaluation
    tokenizer = formatting.load_tokenizer()
    generate_all = load_generate_all()
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start:start + CHUNK]
        answers = generate_all(model, tokenizer, chunk, args.batch_size, args.max_new_tokens)
        with open(answers_path, "a", encoding="utf-8") as f:
            for row, (text, n_tokens, ended) in zip(chunk, answers):
                f.write(json.dumps({"id": row["id"], "output": text, "n_tokens": n_tokens, "ended": ended},
                                   ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())  # on disk before the next chunk, in case the VM is reclaimed
        print(f"saved {min(start + CHUNK, len(todo))}/{len(todo)} new answers", flush=True)


def main():
    args = parse_args()
    root = formatting.find_repo_root()
    rows = formatting.load_jsonl(root / "data/gsm8k_prepared/train.jsonl")
    if args.limit:
        rows = rows[:args.limit]

    answers_path = root / "data/self_distill/generated.jsonl"
    generate_missing(rows, answers_path, args)
    saved = load_answers(answers_path)
    answers = [(saved[r["id"]]["output"], saved[r["id"]]["n_tokens"], saved[r["id"]]["ended"]) for r in rows]
    tokenizer = formatting.load_tokenizer()
    kept, records, reasons = choose(rows, answers, tokenizer, TrainConfig(method="lora", lr=0.0).max_length)

    write_jsonl(root / "data/self_distill/train.jsonl", kept)
    write_jsonl(root / "data/self_distill/all_answers.jsonl", records)
    summary = {
        "n_questions": len(rows),
        "n_kept": len(kept),
        "reasons": dict(reasons),
        "train_accuracy_of_untrained_model": sum(r["correct"] for r in records) / len(records),
        "mean_answer_tokens_kept": sum(r["n_tokens"] for r in records if r["reason"] == "kept") / max(1, len(kept)),
        "mean_answer_tokens_all": sum(r["n_tokens"] for r in records) / len(records),
        "settings": {"model": "untrained bf16 (load_for_eval baseline)", "decoding": "greedy",
                     "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
                     "keep_statuses": sorted(KEEP_STATUSES), "limit": args.limit},
        "git_commit": git_commit(),
    }
    out = root / "results/self_distill"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n{len(kept)} of {len(rows)} training questions kept")
    for reason, n in reasons.most_common():
        print(f"  {reason}: {n}")
    print(f"mean answer length: kept {summary['mean_answer_tokens_kept']:.0f} tokens "
          f"(GSM8K reference answers are much shorter)")
    print("saved data/self_distill/train.jsonl and results/self_distill/data_summary.json")


if __name__ == "__main__":
    main()
