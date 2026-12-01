"""Does scoring a full-FT checkpoint in bf16 instead of fp32 change its GSM8K answers?

    python scripts/check_full_ft_dtype.py --checkpoint checkpoints/full_lr5e-06_s0/step435

load_for_eval casts full-FT checkpoints to bf16 because fp32 runs out of memory on the L4 at
batch 128. This scores the first --limit validation questions with the same weights in fp32 and
then in bf16, at one batch size for both (batch size alone changes greedy answers), and compares
them question by question. Writes results/checks/full_ft_dtype.json; not logged to runs.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_gsm8k import SPLITS, generate_all  # noqa: E402

from team11 import formatting  # noqa: E402
from team11.grading import grade_answer  # noqa: E402
from team11.modeling import git_commit, load_checkpoint  # noqa: E402


def score(model, tokenizer, rows, batch_size):
    torch.cuda.reset_peak_memory_stats()
    answers = generate_all(model, tokenizer, rows, batch_size, 512)
    out = [{"text": t, "correct": int(grade_answer(t, r["final_answer"])[0])} for r, (t, _, _) in zip(rows, answers)]
    return out, torch.cuda.max_memory_allocated() / 1e9


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64, help="same for both dtypes")
    args = p.parse_args()

    root = formatting.find_repo_root()
    rows = formatting.load_jsonl(root / SPLITS["validation"])[:args.limit]
    tokenizer = formatting.load_tokenizer()
    model, cfg, _ = load_checkpoint(args.checkpoint)
    assert cfg.method == "full", "only full-FT checkpoints are cast to bf16"

    fp32, mem32 = score(model, tokenizer, rows, args.batch_size)
    model = model.to(torch.bfloat16)
    bf16, mem16 = score(model, tokenizer, rows, args.batch_size)

    n = len(rows)
    acc32 = sum(a["correct"] for a in fp32) / n
    acc16 = sum(a["correct"] for a in bf16) / n
    result = {
        "checkpoint": args.checkpoint, "split": "validation", "n": n, "batch_size": args.batch_size,
        "accuracy_fp32": acc32, "accuracy_bf16": acc16, "difference_points": 100 * (acc16 - acc32),
        "same_correctness": sum(a["correct"] == b["correct"] for a, b in zip(fp32, bf16)),
        "right_fp32_only": sum(a["correct"] > b["correct"] for a, b in zip(fp32, bf16)),
        "right_bf16_only": sum(a["correct"] < b["correct"] for a, b in zip(fp32, bf16)),
        "identical_text": sum(a["text"] == b["text"] for a, b in zip(fp32, bf16)),
        "peak_gb_fp32": mem32, "peak_gb_bf16": mem16, "commit": git_commit(),
    }
    out = root / "results" / "checks" / "full_ft_dtype.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
