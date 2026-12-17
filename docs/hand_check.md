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
This is consistent with the Nov 28 observation (docs/decisions.md) that fine-tuned answers are
about half as long (~190 → ~90 new tokens), but a sample of 20 does not show that shorter answers
cause the errors. Arithmetic slips and losing track also occur.

## LoRA (`lora_lr0.0002_s0-step435`, checked Dec 6)
**Grader agrees with the human reading on 20 / 20.** Every answer ends with a `Final answer:`
line (status `labeled`), none is truncated. Answers file: `gs://team11-fm-project/backups/lora_nov30/`
(1,319 rows, accuracy 47.31%, matching `results/main_lora.csv`).

5 / 20 correct (25%; measured test accuracy 47.3%). That is low for this run: a sample of 20 has
a 95% range of roughly ±22 points. The sampling picks the same 20 questions as the QLoRA check
(same seeds, same row order), so the two can be compared question by question.

| Question | Correct | Category | Note |
|---|---|---|---|
| 00788 | no | setup | ignores "he has $50" (150 − 50 = 100), as QLoRA did |
| 00861 | yes | | |
| 00082 | yes | | |
| 00530 | no | setup | counts 4 h for all 8 weeks, then adds the 5 h and 6 h weeks on top (48, reference 36) |
| 01047 | no | arithmetic | sets up x + 4 + x + x/2 = 19 correctly, then combines it as 3x + 4 + x/2; more algebra slips follow |
| 00995 | no | setup | adds the price and the help ($48) instead of subtracting the help from $30 |
| 00829 | no | setup | applies "half" and "three times" to the 50,000 monthly total instead of week 1's 8,000 |
| 00621 | yes | | |
| 00976 | no | setup | reads "4 fewer boxes of apple pie than on Sunday" as 10 − 4; then double-counts Sunday's pie |
| 00733 | yes | | |
| 00275 | no | setup | ignores "twice the number of lines"; adds whole scenes instead of Sean's share |
| 01165 | no | setup | builds the third complex (640) correctly, then collects only from it |
| 00129 | no | setup | divides 500 patients by 24 minutes to get hours; never computes the $50/h margin |
| 00522 | no | arithmetic | every step right; 6 + 5 + 8 + 10 written as 39 (is 29). QLoRA got this one right |
| 00241 | no | setup | counts each girl reading 4 books (8, reference 6) |
| 01014 | no | arithmetic | 5 × 0.75 written as 3.5 (is 3.75), so 4 plums instead of 3; several labels contradict their sums |
| 00920 | no | arithmetic | 3 + 9 + 7 + 21 + 7 written as 43 (is 47); every step before it right |
| 00967 | no | setup | "25% younger" computed as 25% of 8 (2) instead of 75% (6). QLoRA got this one right |
| 00777 | no | setup | drops the normal-priced movies; gives a count (160) as a cost |
| 00429 | yes | | |

**Wrong answers (15):** setup 11, arithmetic 4, loses track 0. Every wrong answer was checked
against its question text.

**Compared with QLoRA on the same 20 questions:** both right on 5, QLoRA alone right on 2 (00522,
00967), LoRA alone right on none. On 7 of the 13 questions both got wrong (00788, 00530, 00995,
00829, 00275, 01165, 00241) the two make the same kind of setup mistake. LoRA's answers are short
and stay on track: none repeats or contradicts itself at length (QLoRA: 3 "loses track"), but 2 of
its 4 arithmetic errors write a wrong sum for a correct expression (00522, 00920).

**Reading:** as for QLoRA, most mistakes (11 of 15) are a skipped or misread step, not a calculation
error. This fits the short reference style the models learned (~190 → ~100 new tokens), but 20
answers cannot show that the shorter style causes the errors.

## Full fine-tuning (`full_lr1e-05_s0-step435`, checked Dec 6)
**Grader agrees with the human reading on 20 / 20.** Every answer ends with a `Final answer:`
line (status `labeled`), none is truncated. Answers file: the full FT evaluation files shared on
Dec 6 (1,319 rows, accuracy 48.52%, matching `results/main_full.csv`); same 20 questions as the
QLoRA and LoRA checks.

6 / 20 correct (30%; measured test accuracy 48.5%, within sampling noise for n = 20).

| Question | Correct | Category | Note |
|---|---|---|---|
| 00788 | no | setup | ignores "he has $50" (150 − 50 = 100), as QLoRA and LoRA did |
| 00861 | yes | | |
| 00082 | yes | | |
| 00530 | no | setup | counts 4 h for all 8 weeks, then adds the 5 h and 6 h weeks on top (48, reference 36), as LoRA did |
| 01047 | no | setup | equation x + 4 + x/2 = 19 leaves out the second set (x), as QLoRA did; then combines it as 3x/2 + x and rounds 9.5 up to 10 |
| 00995 | no | setup | doubles the $30 price instead of the mother's $6, then adds it to the price (84, reference 12) |
| 00829 | no | setup | adds the 50,000 monthly total to weeks 1 and 3, leaves out week 2, then divides by 3 |
| 00621 | yes | | |
| 00976 | no | loses track | reads "4 fewer" correctly (11 boxes) but prices them at $6, repeats Sunday's pie line and sums it twice |
| 00733 | no | setup | splits $20 among the 3 siblings and leaves out Greg (20 / 4 = 5); QLoRA and LoRA got this one right |
| 00275 | no | setup | takes one-fifth of the second scene instead of four-fifths and leaves out the song's 54 lines |
| 01165 | no | setup | builds the third complex (640) correctly, then collects only from it, as QLoRA and LoRA did |
| 00129 | no | loses track | repeats three lines word for word, adds the two hourly rates instead of subtracting them, then divides by patients |
| 00522 | yes | | |
| 00241 | no | setup | counts the books as 2 × 2 + 1 (5, reference 6) |
| 01014 | no | setup | subtracts $1 per kind of fruit; never uses the prices or the counts (16, reference 3) |
| 00920 | no | arithmetic | 3 + 9 + 7 + 21 + 7 written as 43 (is 47); every step before it right. LoRA wrote the same wrong sum |
| 00967 | yes | | |
| 00777 | no | setup | treats the series' $6 price as a divisor (2,400 / 6) and never prices the older movies at $5 |
| 00429 | yes | | |

**Wrong answers (14):** setup 11, arithmetic 1, loses track 2. Every wrong answer was checked
against its question text.

**Compared with QLoRA and LoRA on the same 20 questions:** all three are right on 4 (00861, 00082,
00621, 00429). Full FT is also right on 00522 and 00967 (QLoRA right, LoRA wrong) and wrong on 00733
(both others right). On 00788, 00530, 01165 and 00920 at least two methods make the same mistake,
down to the same wrong sum on 00920 (full FT and LoRA both write 43).

**Reading:** as for QLoRA and LoRA, most mistakes (11 of 14) are a skipped or misread step, not a
calculation error. Full FT's answers are as short as the adapters' (mean 98.5 new tokens on the
test set, against 98.2 for LoRA, 97.6 for QLoRA and 190.6 for the untrained bf16 model), so all
three methods learned the same short reference style. 20 answers per method cannot show that this
style causes the errors, or separate the three methods.
