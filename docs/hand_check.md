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
| 00788 | no | setup | answer 150, reference 100 |
| 00861 | yes | | |
| 00082 | yes | | |
| 00530 | no | setup | wrong count of weeks at each workload |
| 01047 | no | arithmetic | x + 4 + x/2 becomes "3x/2 + x"; also reports x + 4 instead of x |
| 00995 | no | setup | first line is the right answer ($12), then adds a step and answers another quantity |
| 00829 | no | setup | wrong weekly quantities |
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

**Wrong answers (13):** setup 7, arithmetic 3, loses track 3. The first 10 (seed 0) were read
without the question text, so their categories come from the answer alone; the second 10 (seed 1)
were read with the question. Print the question too when checking the other methods.

**Reading:** about half of the mistakes are a skipped or misread step, not a calculation error.
This fits the Nov 28 finding (docs/decisions.md): fine-tuning on GSM8K's short human solutions
cut answers from ~190 to ~90 new tokens, and the planning it drops is what multi-step questions
need. Arithmetic slips and losing track also occur, so no single cause explains the errors.

## LoRA
*To do (same command, run `lora_lr0.0002_s0-step435`).*

## Full fine-tuning
*To do once its LR is chosen.*
