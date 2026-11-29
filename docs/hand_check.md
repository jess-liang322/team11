# Hand check of fine-tuned GSM8K answers

Promised in the abstract: read about 20 fine-tuned answers per method, to check (1) that the
grader's `correct` flag matches a human reading and (2) what kinds of mistakes the model makes.

## How the answers were chosen (reproducible)
Test split, seed 0, final checkpoint (step 435) of each method's chosen LR. Two random samples of
10 from `results/gsm8k/<run>-step435/test.jsonl` (on the VM; `.jsonl` is not in git), with
`random.seed(0)` and `random.seed(1)`:

```python
import json, random
q = {r["id"]: r["question"] for r in map(json.loads, open("data/gsm8k_prepared/evaluation/test.jsonl"))}
rows = [json.loads(l) for l in open("results/gsm8k/<run>-step435/test.jsonl")]
for seed in (0, 1):
    random.seed(seed)
    for r in random.sample(rows, 10):
        print(r["id"], r["correct"], r["reference"], q[r["id"]], r["output"], sep="\n")
```

Mistake categories (one per wrong answer, the first thing that went wrong):
- **setup**: misreads the question, drops a condition or a step, or answers a different quantity;
  the arithmetic itself is right
- **arithmetic**: right plan, wrong calculation or algebra
- **loses track**: long answer that repeats or contradicts itself

## QLoRA (`qlora_lr0.0002_s0-step435`, checked Nov 29)
**Grader agrees with the human reading on 20 / 20.** Every answer ends with a `Final answer:`
line (status `labeled`), none is truncated: the answer format is fully learned.

7 / 20 correct (35%; measured test accuracy 45.9%, within sampling noise for n = 20).

| Question | Correct | Category | Note |
|---|---|---|---|
| 00788 | no | setup | ignores "he has $50" (150 − 50 = 100) |
| 00861 | yes | | |
| 00082 | yes | | |
| 00530 | no | setup | counts 4 h for all 8 weeks instead of the 5 normal ones (5×4 + 10 + 6 = 36) |
| 01047 | no | setup | equation x + 4 + x/2 = 19 leaves out the second set (x); the algebra then goes wrong too |
| 00995 | no | setup | adds up the help received ($18) but never subtracts it from the $30 price (30 − 18 = 12) |
| 00829 | no | setup | treats the 50,000 monthly total as week 1 (50,000 − 8,000 − 4,000 − 24,000 = 14,000) |
| 00621 | yes | | |
| 00976 | no | loses track | repeats days, contradicts itself, sums the wrong pieces |
| 00733 | yes | | |
| 00275 | no | setup | ignores "twice the number of lines" and "four-fifths" |
| 01165 | no | setup | collects only from the third complex, forgets the first two |
| 00129 | no | loses track | invents a $350 rate, mixes costs and charges |
| 00522 | yes | | |
| 00241 | no | setup | counts the books twice (9, reference 6) |
| 01014 | no | arithmetic | 1.5 + 2 + 2 + 3.75 written as 10 (is 9.25), so 0 plums instead of 3 |
| 00920 | no | arithmetic | 3 + 9 + 7 + 21 + 7 written as 45 (is 47); every step before it right |
| 00967 | yes | | |
| 00777 | no | loses track | mixes up costs and counts, then multiplies by $10 at the end |
| 00429 | yes | | |

**Wrong answers (13):** setup 8, arithmetic 2, loses track 3. Every wrong answer was checked
against its question text (the first 10 were re-read with the questions; two first-pass notes
were corrected, and 01047 moved from arithmetic to setup). Print the question when checking the
other methods.

**Reading:** most of the mistakes (8 of 13) are a skipped or misread step, not a calculation error.
This fits the Nov 28 finding (docs/decisions.md): fine-tuning on GSM8K's short human solutions
cut answers from ~190 to ~90 new tokens, and the planning it drops is what multi-step questions
need. Arithmetic slips and losing track also occur, so no single cause explains the errors.

## LoRA
*To do (same command, run `lora_lr0.0002_s0-step435`).*

## Full fine-tuning
*To do once its LR is chosen.*
