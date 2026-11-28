"""Check our MMLU scorer (team11.mmlu) against lm-evaluation-harness on the same questions.

Why: eval_mmlu.py re-creates the harness's MMLU format by hand instead of calling the harness.
If our copy differed (a missing newline, different few-shot examples, a different answer token),
every MMLU number in the project would be off without any error. This checks, question by question:
  1. prompt: our prompt text is exactly the harness's prompt text
  2. answer: our predicted letter is the harness's predicted letter, and the log-probs are close
It also checks that every question the harness used is in our pinned copy of MMLU.

Step 1, run the harness (logs every question; ~285 questions with --limit 5, CPU is fine):
    lm_eval --model hf \
        --model_args pretrained=Qwen/Qwen3-0.6B,revision=c1899de289a04d12100db370d81485cdf75e47ca,dtype=float32 \
        --tasks mmlu --num_fewshot 5 --limit 5 --device cpu --batch_size 4 \
        --log_samples --output_path results/mmlu_harness_check/harness
Step 2, score the same questions with our code and compare:
    python scripts/check_mmlu_harness.py --harness-dir results/mmlu_harness_check/harness --device cpu

Writes results/mmlu_harness_check/summary.json (and comparison.jsonl, one line per question).
Both steps use float32 on CPU, so the scores should agree almost exactly; this checks the prompt
and scoring logic, not bf16 precision (real runs use bf16 on the L4).
"""
import argparse
import json
from pathlib import Path

from team11 import formatting, mmlu

OUT = "results/mmlu_harness_check"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--harness-dir", required=True, help="the --output_path given to lm_eval")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--model", default=formatting.MODEL_ID, help="must be the model the harness used")
    p.add_argument("--revision", default=formatting.MODEL_REVISION)
    p.add_argument("--out-dir", default=OUT)
    return p.parse_args(argv)


def load_harness_samples(harness_dir):
    """Every question the harness scored: its document, prompt and four letter log-probs."""
    files = sorted(Path(harness_dir).rglob("samples_mmlu_*.jsonl"))
    if not files:
        raise SystemExit(f"No samples_mmlu_*.jsonl under {harness_dir}: did lm_eval run with --log_samples?")
    samples = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                args = [s["arguments"][f"gen_args_{i}"] for i in range(4)]
                assert [a["arg_1"] for a in args] == [" A", " B", " C", " D"], args
                assert len({a["arg_0"] for a in args}) == 1, "the four choices should share one prompt"
                samples.append({
                    "doc": s["doc"],
                    "prompt": args[0]["arg_0"],
                    "logp": [float(r[0]) for r in s["filtered_resps"]],  # saved as strings
                })
    return samples


def first_difference(a, b):
    """Index of the first differing character, or None if the strings are equal."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def question_key(row):
    return (row["subject"], row["question"], tuple(row["choices"]))


def load_model(name, revision, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32).to(device)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    return model, tokenizer


def main(argv=None, load_split=mmlu.load_split):
    args = parse_args(argv)
    samples = load_harness_samples(args.harness_dir)

    # Our pinned MMLU copy: every harness question must be in it, with the same answer.
    ours = {question_key(r): r for r in load_split("test")}
    rows = [ours.get(question_key(s["doc"])) for s in samples]
    missing = sum(r is None for r in rows)
    if missing:
        raise SystemExit(f"{missing} harness questions are not in our pinned MMLU copy: check the dataset revision.")
    assert all(r["answer"] == int(s["doc"]["answer"]) for r, s in zip(rows, samples))

    prompts = mmlu.build_prompts(rows, load_split("dev"), shots=5)
    model, tokenizer = load_model(args.model, args.revision, args.device)
    logps = mmlu.score_prompts(model, tokenizer, prompts, args.batch_size, device=args.device)

    comparison = []
    for s, row, prompt, lp in zip(samples, rows, prompts, logps):
        diff_at = first_difference(prompt, s["prompt"])
        ours_pred = max(range(4), key=lambda k: lp[k])
        harness_pred = max(range(4), key=lambda k: s["logp"][k])
        comparison.append({
            "subject": row["subject"], "answer": row["answer"],
            "prompt_match": diff_at is None, "prompt_diff_at": diff_at,
            "ours_pred": ours_pred, "harness_pred": harness_pred,
            "max_abs_logp_diff": max(abs(a - b) for a, b in zip(lp, s["logp"])),
            "ours_logp": lp, "harness_logp": s["logp"],
        })

    n = len(comparison)
    mismatched_prompts = [c for c in comparison if not c["prompt_match"]]
    disagree = [c for c in comparison if c["ours_pred"] != c["harness_pred"]]
    summary = {
        "n_questions": n,
        "n_subjects": len({c["subject"] for c in comparison}),
        "prompts_identical": n - len(mismatched_prompts),
        "same_prediction": n - len(disagree),
        "ours_accuracy": sum(c["ours_pred"] == c["answer"] for c in comparison) / n,
        "harness_accuracy": sum(c["harness_pred"] == c["answer"] for c in comparison) / n,
        "max_abs_logp_diff": max(c["max_abs_logp_diff"] for c in comparison),
        "mean_abs_logp_diff": sum(c["max_abs_logp_diff"] for c in comparison) / n,
        "first_prompt_mismatches": [
            {"subject": c["subject"], "at": c["prompt_diff_at"]} for c in mismatched_prompts[:5]],
        "disagreements": [
            {k: c[k] for k in ("subject", "answer", "ours_pred", "harness_pred", "ours_logp", "harness_logp")}
            for c in disagree],
        "settings": {"model": args.model, "revision": args.revision, "device": args.device,
                     "dtype": "float32", "shots": 5, "batch_size": args.batch_size,
                     "harness_dir": args.harness_dir, "mmlu_revision": mmlu.MMLU_REVISION},
        "versions": versions(),
    }

    out = formatting.find_repo_root() / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "comparison.jsonl", "w", encoding="utf-8") as f:
        for c in comparison:
            f.write(json.dumps(c) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n{n} questions from {summary['n_subjects']} subjects")
    print(f"prompts identical:  {summary['prompts_identical']}/{n}")
    print(f"same prediction:    {summary['same_prediction']}/{n}")
    print(f"accuracy: ours {100 * summary['ours_accuracy']:.1f}%, harness {100 * summary['harness_accuracy']:.1f}%")
    print(f"largest log-prob difference: {summary['max_abs_logp_diff']:.2e}")
    print(f"saved {out / 'summary.json'}")
    return summary


def versions():
    from importlib.metadata import PackageNotFoundError, version
    found = {}
    for package in ("lm-eval", "transformers", "torch", "tokenizers"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


if __name__ == "__main__":
    main()
