"""Does the 512-token answer limit change the GSM8K results? Compares 512- vs 2,048-token runs (no GPU).

Why: on Nov 30 we found that the untrained 4-bit model's cut-off answers are mostly long reasoning
that ran out of room (19 of 23), while the fine-tuned models' cut-off answers are mostly loops.
The limit could therefore hold back the baseline more than the trained model and inflate the gain.

The 2,048-token runs (VM, ~30-45 min each; batch 32 because batch 128 x 2,048 tokens of KV cache
does not fit in 24 GB):
    python scripts/eval_gsm8k.py --baseline 4bit --split test --max-new-tokens 2048 --batch-size 32 --out-dir results/gsm8k_tokens2048
    (same for --baseline bf16 and --checkpoint checkpoints/qlora_lr0.0002_s0/step435)
Then, where the per-question files are (VM, repo root):
    python scripts/check_token_limit.py

Per model it reports accuracy at both limits and how answers changed, split into:
  - answers cut off at 512: the only ones a longer limit should be able to change;
  - answers that ended before 512: should be identical (greedy decoding); any change here is
    numerical noise from the different batch size (32 vs 128), which bounds how much of the
    change is noise rather than the limit.
Then the gain (trained - untrained 4-bit) at both limits with paired 95% CIs (seed 0 only).

Dec 5: the 2,048 runs used batch 32 but the main 512 runs batch 128, and greedy answers change with
batch size, so the comparison above mixes the limit with batch-size noise. To isolate the limit,
512 is re-run at batch 32 (same three models):
    python scripts/eval_gsm8k.py --baseline 4bit --split test --max-new-tokens 512 --batch-size 32 --out-dir results/gsm8k_tokens512_b32
    (same for --baseline bf16 and --checkpoint checkpoints/qlora_lr0.0002_s0/step435)
    python scripts/check_token_limit.py --short-dir results/gsm8k_tokens512_b32
With both sides at batch 32, "ended before 512" answers should be identical, and the per-model change
(2,048 minus 512, paired 95% CI) is the effect of the limit alone.
"""
import argparse

from team11 import formatting
from team11.stats import pair_by_id, paired_bootstrap

DIRS = {512: "results/gsm8k", 2048: "results/gsm8k_tokens2048"}


def load(root, folder, name):
    return {r["id"]: r for r in formatting.load_jsonl(root / folder / name / "test.jsonl")}


def describe(name, short, long):
    if short.keys() != long.keys():
        raise ValueError(f"{name}: question ids differ between the 512 and 2,048 runs")
    cut = [i for i in short if short[i]["truncated"]]
    ended = [i for i in short if not short[i]["truncated"]]
    acc = {k: 100 * sum(r["correct"] for r in rows.values()) / len(rows) for k, rows in (("512", short), ("2048", long))}
    d, lo, hi = paired_bootstrap(*pair_by_id(list(long.values()), list(short.values())))
    print(f"\n{name}: {acc['512']:.2f}% at 512 -> {acc['2048']:.2f}% at 2048 "
          f"({100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}], paired 95% CI)")
    print(f"  cut off at 512: {len(cut)}; at 2048 these finished {sum(not long[i]['truncated'] for i in cut)}, "
          f"wrong->right {sum(long[i]['correct'] > short[i]['correct'] for i in cut)}, "
          f"right->wrong {sum(long[i]['correct'] < short[i]['correct'] for i in cut)}; "
          f"still cut off at 2048: {sum(long[i]['truncated'] for i in long)}")
    same_text = sum(long[i]["output"] == short[i]["output"] for i in ended)
    flips = [i for i in ended if long[i]["correct"] != short[i]["correct"]]
    print(f"  ended before 512: {len(ended)}; identical text {same_text} ({100 * same_text / len(ended):.1f}%); "
          f"grade changed {len(flips)} (+{sum(long[i]['correct'] > short[i]['correct'] for i in flips)}"
          f" / -{sum(long[i]['correct'] < short[i]['correct'] for i in flips)}; noise if the batch sizes differ)")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--trained", default="qlora_lr0.0002_s0-step435")
    p.add_argument("--baselines", nargs="+", default=["base-4bit", "base-bf16"])
    p.add_argument("--short-dir", default=DIRS[512],
                   help="folder of the 512-token runs (results/gsm8k_tokens512_b32 for the batch-32 rerun)")
    args = p.parse_args()
    root = formatting.find_repo_root()
    dirs = {512: args.short_dir, 2048: DIRS[2048]}
    print(f"512 from {dirs[512]}, 2048 from {dirs[2048]}")

    runs = {}
    for name in args.baselines + [args.trained]:
        runs[name] = {limit: load(root, dirs[limit], name) for limit in dirs}
        describe(name, runs[name][512], runs[name][2048])

    print(f"\n{args.trained} minus each baseline, points [paired 95% CI], seed 0:")
    for base in args.baselines:
        parts = []
        for limit in dirs:
            d, lo, hi = paired_bootstrap(*pair_by_id(list(runs[args.trained][limit].values()),
                                                     list(runs[base][limit].values())))
            parts.append(f"{limit}: {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
        print(f"  vs {base:10s} " + "   ".join(parts))


if __name__ == "__main__":
    main()
