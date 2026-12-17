Seeds found (both evaluations complete):

- main full: 0 1 2
- main lora: 0 1 2
- main qlora: 0 1 2
- teacher full: 0 1 2
- teacher lora: 0 1 2
- teacher qlora: 0 1 2
- control full: 0
- control lora: 0
- control qlora: 0

## Each condition vs its untrained start
Points; paired 95% CI over test questions; seeds pooled per question. Own start = base-bf16 for full FT and LoRA, base-4bit for QLoRA.

| Condition | Method | Eval | Seeds | Pooled acc. | Seed accs. | vs own start | vs bf16 | Answer tokens |
|---|---|---|---|---|---|---|---|---|
| main | full | gsm8k | 0 1 2 | 49.3 | 48.52 48.37 51.10 | -7.2 [-9.6, -4.7] |  | 99.0 |
| main | full | mmlu | 0 1 2 | 46.7 | 46.68 46.91 46.45 | -0.5 [-1.1, +0.1] |  |  |
| main | lora | gsm8k | 0 1 2 | 48.3 | 47.31 48.07 49.58 | -8.2 [-10.7, -5.6] |  | 99.5 |
| main | lora | mmlu | 0 1 2 | 45.7 | 45.88 45.86 45.29 | -1.5 [-2.2, -0.9] |  |  |
| main | qlora | gsm8k | 0 1 2 | 45.1 | 45.94 43.59 45.87 | +3.4 [+0.8, +6.1] | -11.3 [-13.8, -8.8] | 98.5 |
| main | qlora | mmlu | 0 1 2 | 43.5 | 42.94 43.96 43.43 | -1.1 [-1.8, -0.4] | -3.8 [-4.5, -3.0] |  |
| teacher | full | gsm8k | 0 1 2 | 65.7 | 65.81 64.97 66.19 | +9.2 [+6.8, +11.5] |  | 225.5 |
| teacher | full | mmlu | 0 1 2 | 47.2 | 46.94 47.38 47.21 | -0.0 [-0.6, +0.5] |  |  |
| teacher | lora | gsm8k | 0 1 2 | 65.3 | 65.28 64.82 65.73 | +8.8 [+6.5, +11.1] |  | 226.7 |
| teacher | lora | mmlu | 0 1 2 | 46.4 | 46.38 46.41 46.44 | -0.8 [-1.4, -0.2] |  |  |
| teacher | qlora | gsm8k | 0 1 2 | 61.9 | 61.56 62.40 61.71 | +20.2 [+17.7, +22.6] | +5.4 [+3.1, +7.7] | 225.8 |
| teacher | qlora | mmlu | 0 1 2 | 44.2 | 44.39 44.07 44.16 | -0.3 [-0.9, +0.2] | -3.0 [-3.7, -2.3] |  |
| control | full | gsm8k | 0 | 48.1 | 48.14 | -8.3 [-11.1, -5.5] |  | 104.3 |
| control | full | mmlu | 0 | 46.9 | 46.89 | -0.3 [-0.9, +0.3] |  |  |
| control | lora | gsm8k | 0 | 47.1 | 47.08 | -9.4 [-12.3, -6.4] |  | 103.3 |
| control | lora | mmlu | 0 | 45.5 | 45.54 | -1.7 [-2.4, -0.9] |  |  |
| control | qlora | gsm8k | 0 | 45.8 | 45.79 | +4.1 [+1.1, +7.0] | -10.7 [-13.5, -7.8] | 106.5 |
| control | qlora | mmlu | 0 | 43.3 | 43.31 | -1.2 [-2.0, -0.5] | -3.9 [-4.7, -3.1] |  |

## Methods on teacher solutions
close = CI inside +-2 points; not close = CI entirely outside; otherwise inconclusive.

| Difference | Eval | Seeds | Points | Verdict |
|---|---|---|---|---|
| lora - full | gsm8k | 0 1 2 | -0.4 [-1.6, +0.8] | close |
| lora - full | mmlu | 0 1 2 | -0.8 [-1.1, -0.5] | close |
| qlora - lora | gsm8k | 0 1 2 | -3.4 [-5.0, -1.8] | inconclusive |
| qlora - lora | mmlu | 0 1 2 | -2.2 [-2.8, -1.6] | inconclusive |
| qlora - full | gsm8k | 0 1 2 | -3.8 [-5.3, -2.3] | not close |
| qlora - full | mmlu | 0 1 2 | -3.0 [-3.6, -2.4] | not close |

## Data effects
Each difference pools the seeds both conditions have.

| Method | Effect | Difference | Eval | Seeds | Points | CI excludes 0 |
|---|---|---|---|---|---|---|
| full | total | teacher - main | gsm8k | 0 1 2 | +16.3 [+14.2, +18.4] | yes |
| full | total | teacher - main | mmlu | 0 1 2 | +0.5 [+0.1, +0.9] | yes |
| full | solutions | teacher - control | gsm8k | 0 | +17.7 [+14.8, +20.6] | yes |
| full | solutions | teacher - control | mmlu | 0 | +0.1 [-0.5, +0.6] | no |
| full | questions | control - main | gsm8k | 0 | -0.4 [-2.7, +2.0] | no |
| full | questions | control - main | mmlu | 0 | +0.2 [-0.2, +0.6] | no |
| lora | total | teacher - main | gsm8k | 0 1 2 | +17.0 [+14.8, +19.1] | yes |
| lora | total | teacher - main | mmlu | 0 1 2 | +0.7 [+0.2, +1.2] | yes |
| lora | solutions | teacher - control | gsm8k | 0 | +18.2 [+15.3, +21.1] | yes |
| lora | solutions | teacher - control | mmlu | 0 | +0.8 [+0.2, +1.5] | yes |
| lora | questions | control - main | gsm8k | 0 | -0.2 [-2.6, +2.2] | no |
| lora | questions | control - main | mmlu | 0 | -0.3 [-0.9, +0.2] | no |
| qlora | total | teacher - main | gsm8k | 0 1 2 | +16.8 [+14.6, +18.9] | yes |
| qlora | total | teacher - main | mmlu | 0 1 2 | +0.8 [+0.2, +1.3] | yes |
| qlora | solutions | teacher - control | gsm8k | 0 | +15.8 [+13.0, +18.6] | yes |
| qlora | solutions | teacher - control | mmlu | 0 | +1.1 [+0.4, +1.8] | yes |
| qlora | questions | control - main | gsm8k | 0 | -0.1 [-2.5, +2.2] | no |
| qlora | questions | control - main | mmlu | 0 | +0.4 [-0.2, +1.0] | no |

## Decomposition
Seeds all three conditions have, so solutions + questions = total. questions also includes 364 vs 435 updates.

| Method | Effect | Difference | Eval | Seeds | Points | CI excludes 0 |
|---|---|---|---|---|---|---|
| full | total | teacher - main | gsm8k | 0 | +17.3 [+14.5, +20.1] | yes |
| full | total | teacher - main | mmlu | 0 | +0.3 [-0.3, +0.8] | no |
| full | solutions | teacher - control | gsm8k | 0 | +17.7 [+14.8, +20.6] | yes |
| full | solutions | teacher - control | mmlu | 0 | +0.1 [-0.5, +0.6] | no |
| full | questions | control - main | gsm8k | 0 | -0.4 [-2.7, +2.0] | no |
| full | questions | control - main | mmlu | 0 | +0.2 [-0.2, +0.6] | no |
| lora | total | teacher - main | gsm8k | 0 | +18.0 [+15.1, +20.9] | yes |
| lora | total | teacher - main | mmlu | 0 | +0.5 [-0.2, +1.2] | no |
| lora | solutions | teacher - control | gsm8k | 0 | +18.2 [+15.3, +21.1] | yes |
| lora | solutions | teacher - control | mmlu | 0 | +0.8 [+0.2, +1.5] | yes |
| lora | questions | control - main | gsm8k | 0 | -0.2 [-2.6, +2.2] | no |
| lora | questions | control - main | mmlu | 0 | -0.3 [-0.9, +0.2] | no |
| qlora | total | teacher - main | gsm8k | 0 | +15.6 [+12.7, +18.5] | yes |
| qlora | total | teacher - main | mmlu | 0 | +1.4 [+0.7, +2.2] | yes |
| qlora | solutions | teacher - control | gsm8k | 0 | +15.8 [+13.0, +18.6] | yes |
| qlora | solutions | teacher - control | mmlu | 0 | +1.1 [+0.4, +1.8] | yes |
| qlora | questions | control - main | gsm8k | 0 | -0.1 [-2.5, +2.2] | no |
| qlora | questions | control - main | mmlu | 0 | +0.4 [-0.2, +1.0] | no |
