# Questions lost by fine-tuning on the reference solutions

Report Section 5.2 and Appendix E. Untrained Qwen3-0.6B (`base-bf16`) against seed-0 LoRA on the
original solutions (`lora_lr0.0002_s0-step435`), GSM8K test set. Command (no GPU; needs the answer files):

```
python scripts/analyze_right_to_wrong.py \
    results/gsm8k/base-bf16/test.jsonl \
    results/gsm8k/lora_lr0.0002_s0-step435/test.jsonl
```

Output: 251 questions went right -> wrong and 130 wrong -> right. On the 251, the median answer fell
from 192 to 82 tokens; the untrained model restated the given facts in 131 answers and LoRA in 0;
34 LoRA final answers were negative or fractional; 11 hit the 512-token limit.

## The 20 sampled questions (random.seed(0)), read by hand

One label per answer: the first thing that went wrong.
- **dropped a quantity**: leaves out a number or condition given in the question
- **wrong relation**: uses the numbers but sets up the wrong operation or relation
- **copied a number wrongly**: uses a number from the wrong place in the question

| Question | Reference | LoRA | Label | What happened |
|---|---|---|---|---|
| 01165 | 1248 | 768 | dropped a quantity | counts only the third complex, not the first two |
| 00503 | 18 | 12 | copied a number wrongly | rug = 3 + 2 instead of 3 + 5 |
| 01059 | 2 | 6 | dropped a quantity | ignores the 3 cats |
| 01212 | 150 | 22.5 | wrong relation | divides by 2 instead of doubling for two classes |
| 00562 | 82 | 18 | wrong relation | subtracts 32 degrees instead of adding |
| 00057 | 83 | 1250 | wrong relation | invents 1,000 boxes and adds the truck's weight |
| 00340 | 4 | 1 | wrong relation | subtracts the caught and lost balls a second time |
| 01307 | 8 | -24 | copied a number wrongly | 4 screws per leg instead of 2; accepts a negative count |
| 00702 | 2800 | 6800 | dropped a quantity | leaves out Gissela's 4,000 pounds |
| 00658 | 120 | 70 | dropped a quantity | leaves the pork out of the total |
| 00531 | 66 | 19 | dropped a quantity | forgets the 40 who got on at the first stop |
| 01246 | 3360 | 840 | dropped a quantity | ignores the 4 years |
| 01089 | 32 | 10.666 | dropped a quantity | one story (24 ft) instead of three |
| 01154 | 30 | 35 | copied a number wrongly | 5 x 3 for the two weekend days |
| 00407 | 2000 | 8000 | wrong relation | adds the steps left to the jog |
| 00652 | 75 | 120 | wrong relation | charges for all 4 hours, ignoring the free hour |
| 00474 | 80 | 35 | wrong relation | computes 3/4 of 20 instead of 20 = 1/4 of the class |
| 00810 | 310 | 30 | wrong relation | starts doubling in April instead of January |
| 01213 | 31 | 586.50 | wrong relation | adds the loan to the payments, then charges interest on the sum |
| 01230 | 440 | 360 | wrong relation | charges the 25% discount as the rate instead of 75% |

Totals: 7 dropped a quantity, 10 wrong relation, 3 copied a number wrongly.
