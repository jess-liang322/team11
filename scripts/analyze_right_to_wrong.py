"""Questions the untrained model got right and seed-0 LoRA got wrong (report Section 5.2, Appendix E).

Compares two GSM8K answer files question by question and prints:
- how many questions went right -> wrong and wrong -> right,
- median answer length on the right -> wrong questions, before and after training,
- how many answers restate the given facts ("We are given ...") before and after,
- how many fine-tuned final answers are negative or fractional, and how many hit the token limit,
- a random sample of 20 right -> wrong questions (random.seed(0)) with both answers, for reading by hand.
The label we gave each of the 20 is in docs/right_to_wrong.md.

Needs the per-question answer files (not in Git; backed up to gs://team11-fm-project). No GPU.

    python scripts/analyze_right_to_wrong.py \
        results/gsm8k/base-bf16/test.jsonl \
        results/gsm8k/lora_lr0.0002_s0-step435/test.jsonl
"""

import argparse
import json
import random
import re
import statistics

RESTATES_FACTS = re.compile(r"we are (given|told)|given:|here's the breakdown", re.IGNORECASE)


def load(path):
    rows = [json.loads(line) for line in open(path)]
    return {r["id"]: r for r in rows}


def final_number(output):
    match = re.search(r"Final answer:\s*(.*)", output)
    if not match:
        return None
    try:
        return float(match.group(1).strip().replace(",", "").replace("$", ""))
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("before", help="answer file of the untrained model")
    parser.add_argument("after", help="answer file of the fine-tuned model")
    parser.add_argument("--sample", type=int, default=20)
    args = parser.parse_args()

    before, after = load(args.before), load(args.after)
    right_to_wrong = [i for i in before if before[i]["correct"] == 1 and after[i]["correct"] == 0]
    wrong_to_right = [i for i in before if before[i]["correct"] == 0 and after[i]["correct"] == 1]
    print(f"right -> wrong: {len(right_to_wrong)}, wrong -> right: {len(wrong_to_right)}")

    lost = right_to_wrong
    print("median tokens on right -> wrong, before / after:",
          statistics.median(before[i]["n_tokens"] for i in lost),
          statistics.median(after[i]["n_tokens"] for i in lost))
    print("answers restating the given facts, before / after:",
          sum(bool(RESTATES_FACTS.search(before[i]["output"])) for i in lost),
          sum(bool(RESTATES_FACTS.search(after[i]["output"])) for i in lost))
    numbers = [final_number(after[i]["output"]) for i in lost]
    print("fine-tuned final answers negative or fractional:",
          sum(v is not None and (v < 0 or v != int(v)) for v in numbers))
    print("fine-tuned answers that hit the token limit:", sum(bool(after[i]["truncated"]) for i in lost))

    random.seed(0)
    for i in random.sample(lost, args.sample):
        print(f"\n===== {i}  reference {before[i]['reference']}")
        print(f"--- before ({before[i]['n_tokens']} tokens)\n{before[i]['output']}")
        print(f"--- after ({after[i]['n_tokens']} tokens)\n{after[i]['output']}")


if __name__ == "__main__":
    main()
