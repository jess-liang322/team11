# Report follow-ups (Dec 17): teacher answers with 3 seeds, and a control

The professor's feedback on the presentation: *"For the report, if time allows, scale up the
teacher-target runs to three seeds and separate the effect of the solutions from the change in
training questions."* This folder answers both requests.

## What was run

All runs use Qwen3-0.6B with the main-run settings: one epoch, batch 16, max length 512, LR 1e-5 for
full FT and 2e-4 for LoRA and QLoRA. Every run was scored on GSM8K test (1,319) and MMLU (14,042,
5-shot log-likelihood).

| Condition | Training data | Updates | Seeds | Who |
|---|---|---|---|---|
| **main** | GSM8K reference solutions, all 6,973 train questions | 435 | 0, 1, 2 | main runs (Nov 29 – Dec 6) |
| **teacher** | Qwen3-1.7B's own correct answers, 5,825 questions | 364 | 0 | Nikolaj (Dec 6) |
| | | | **1, 2** | **new (Dec 17)** |
| **control** | GSM8K reference solutions for **the same 5,825 questions, same order** as teacher | 364 | **0** | **new (Dec 17)** |

That makes 9 new runs: 6 teacher (3 methods × seeds 1–2) and 3 control (3 methods × seed 0).

- **Solutions effect = teacher − control.** Same questions, same order, same number of updates. Only
  the written solutions differ.
- **Questions effect = control − main.** Same kind of solutions (GSM8K reference). Only the set of
  questions differs (5,825 vs 6,973), so the run is 364 updates instead of 435.
- **Total = teacher − main.** On seed 0, solutions + questions = total exactly.

Untrained starting points (unchanged): bf16 GSM8K 56.5%, MMLU 47.2%; 4-bit GSM8K 41.7%, MMLU 44.6%.
Full FT and LoRA are compared with bf16, and QLoRA with 4-bit (its own start). Statistics follow the
Nov 28 rule in [docs/decisions.md](../../docs/decisions.md): seeds pooled per question, paired
bootstrap 95% CI, 10,000 resamples; "close" = CI of a method difference inside ±2 points.

## Results

Full tables: [comparison.md](comparison.md) (also `comparison.csv` and `comparison.json`).

### Accuracy (%), seeds pooled

| Condition | Seeds | Full FT GSM8K | LoRA GSM8K | QLoRA GSM8K | Full FT MMLU | LoRA MMLU | QLoRA MMLU | Answer length (tokens) |
|---|---|---|---|---|---|---|---|---|
| main | 0–2 | 49.3 | 48.3 | 45.1 | 46.7 | 45.7 | 43.5 | ~99 |
| teacher | 0–2 | **65.7** | **65.3** | **61.9** | 47.2 | 46.4 | 44.2 | ~226 |
| control | 0 | 48.1 | 47.1 | 45.8 | 46.9 | 45.5 | 43.3 | ~104 |

Teacher, change vs own untrained start (3 seeds): GSM8K full +9.2 [+6.8, +11.5], LoRA +8.8
[+6.5, +11.1], QLoRA +20.2 [+17.7, +22.6] (vs bf16: +5.4 [+3.1, +7.7]). MMLU full −0.0 [−0.6, +0.5],
LoRA −0.8 [−1.4, −0.2], QLoRA −0.3 [−0.9, +0.2] (vs bf16: −3.0 [−3.7, −2.3]). The main runs *lost*
GSM8K accuracy (full −7.2, LoRA −8.2); with teacher answers every method gains.

### Request 1: teacher runs at 3 seeds, method comparison

| Difference | GSM8K | Verdict | MMLU | Verdict | Main runs, for comparison |
|---|---|---|---|---|---|
| LoRA − full FT | −0.4 [−1.6, +0.8] | close | −0.8 [−1.1, −0.5] | close | GSM8K −1.0 inconclusive; MMLU −1.0 close |
| QLoRA − LoRA | −3.4 [−5.0, −1.8] | inconclusive | −2.2 [−2.8, −1.6] | inconclusive | −3.2 / −2.2, both inconclusive |
| QLoRA − full FT | −3.8 [−5.3, −2.3] | not close | −3.0 [−3.6, −2.4] | not close | −4.2 / −3.2, both not close |

The method ranking is the same as in the main runs (full FT ≈ LoRA > QLoRA). With teacher answers,
LoRA vs full FT becomes "close" on GSM8K too. Seeds agree closely: teacher GSM8K per seed is
65.8 / 65.0 / 66.2 (full), 65.3 / 64.8 / 65.7 (LoRA), 61.6 / 62.4 / 61.7 (QLoRA).

### Request 2: solutions vs questions (seed 0, points)

| Method | Total (teacher − main) | Solutions (teacher − control) | Questions (control − main) |
|---|---|---|---|
| **GSM8K** | | | |
| full FT | +17.3 [+14.5, +20.1] | **+17.7 [+14.8, +20.6]** | −0.4 [−2.7, +2.0] |
| LoRA | +18.0 [+15.1, +20.9] | **+18.2 [+15.3, +21.1]** | −0.2 [−2.6, +2.2] |
| QLoRA | +15.6 [+12.7, +18.5] | **+15.8 [+13.0, +18.6]** | −0.1 [−2.5, +2.2] |
| **MMLU** | | | |
| full FT | +0.3 [−0.3, +0.8] | +0.1 [−0.5, +0.6] | +0.2 [−0.2, +0.6] |
| LoRA | +0.5 [−0.2, +1.2] | +0.8 [+0.2, +1.5] | −0.3 [−0.9, +0.2] |
| QLoRA | +1.4 [+0.7, +2.2] | +1.1 [+0.4, +1.8] | +0.4 [−0.2, +1.0] |

With 3 seeds the total is about the same: GSM8K +16.3 [+14.2, +18.4] (full), +17.0 [+14.8, +19.1]
(LoRA), +16.8 [+14.6, +18.9] (QLoRA); MMLU +0.5, +0.7, +0.8 (all CIs above 0).

**Bottom line:** the teacher's solutions account for essentially the whole GSM8K gain (+16 to +18
points) for all three methods. Changing the questions has no detectable effect: under 0.5 points
for every method, with every CI within about ±2.7. MMLU changes are all under 1.5 points.

## What this means for the report

Suggested wording (adapt freely):

> Training on Qwen3-1.7B's correct answers instead of the GSM8K reference solutions turns the GSM8K
> drop of the main runs into a gain for all three methods (3 seeds: full FT 65.7%, LoRA 65.3%,
> QLoRA 61.9%, vs 49.3%, 48.3% and 45.1%), and MMLU stays within 1 point of each method's untrained
> start (slightly better than the main runs). The method ranking is
> unchanged: LoRA is close to full FT on both benchmarks, and QLoRA is not close to full FT. To separate
> the solutions from the change in training questions, we trained a control on the reference solutions
> for the same 5,825 questions in the same order. The solutions explain essentially the whole gain
> (+16 to +18 points on GSM8K), while the change of questions has no detectable effect (−0.4 to −0.1
> points, CIs within ±2.7).

## Caveats (worth one or two sentences in the report)

- **The control has one seed (0).** So the solutions/questions split uses seed 0 only; the teacher
  and main conditions have 3 seeds each. The per-seed spread of the teacher runs is about 1 point, far
  smaller than the +16 to +18 point effect.
- **"Questions" also includes the number of updates** (364 vs 435), because one epoch over fewer
  questions is fewer steps. It also includes *which* questions: the teacher set keeps only the ones
  Qwen3-1.7B answered correctly within 512 tokens (dropped: 900 wrong, 148 too long, 100 cut off), so it
  is probably easier. None of these mattered measurably (the effect is ~0), unless they cancel out.
- **Solutions differ in more than correctness.** The teacher's answers are about twice as long
  (~226 vs ~100 tokens) and written in the model family's own style. The solutions effect bundles all
  of that; we cannot say which part matters.
- **Learning rates were tuned on the reference solutions** (main runs) and reused unchanged here.
- **QLoRA** is compared with its own 4-bit start; vs bf16 it is still below (GSM8K +5.4, MMLU −3.0).
- Full FT seed 1 (teacher) was trained on a Spot VM that was reclaimed during scoring; scoring
  restarted from the saved checkpoint, so the result is unaffected.

## Compute and cost

One NVIDIA L4 (g2-standard-4, us-central1-a), Dec 17. Dollar figures are time × GCP list price
(on-demand $0.71/h, Spot $0.28/h), the same convention as `results/runs.csv`.

| | Jobs | GPU hours | Cost |
|---|---|---|---|
| Training (9 runs) | 9 | 1.77 | $1.18 |
| GSM8K scoring | 10 | 2.71 | $1.92 |
| MMLU scoring | 10 | 2.30 | $1.64 |
| **Logged jobs** (the 29 Dec 17 rows of `results/runs.csv`) | 29 | **6.78** | **$4.73** |
| **VM time billed** (start/stop times from the GCP audit log) | | **7.30** (6.86 on-demand + 0.44 Spot) | **$5.00** |

- **By condition:** teacher seeds 1–2: 4.25 h, $2.94; control: 2.04 h, $1.45. The extra scoring job of each
  kind is a re-check of the untrained 4-bit model (0.49 h, $0.35; same scores as before, 41.7% / 44.6%).
- **One run** (training + both evaluations) takes 38–45 minutes of GPU time: about $0.50 on-demand, $0.20 on Spot.
- **Scoring is 74% of the GPU time**; training is 26%.
- **Why on-demand:** the Spot VM was reclaimed after 20 minutes and L4s were out of stock in two zones,
  so we switched to on-demand to finish before the deadline. The same 7.3 hours on Spot would have cost
  about $2.05.
- **Overhead:** the VM ran 0.5 h longer than the logged jobs (model loading and saving, setup, the Spot
  attempt cut short). It was stopped 4 minutes after the run ended.
- **Memory and speed per training run** (teacher data): full FT 14.1 GB, 1.93 s/update; LoRA 5.2 GB,
  1.83 s/update; QLoRA 4.6 GB, 2.26 s/update. Control (shorter answers, ~104 vs ~226 tokens): 13.7 / 4.7 /
  4.0 GB and 1.48 / 1.76 / 2.23 s/update. The memory ranking matches the main runs.
- **Not included:** disk storage (the 200 GB boot disk costs about $0.66/day whether or not the VM
  runs), the bucket (20 MB) and Cloud NAT, all cents for one day. Credits are not subtracted; the
  actual bill is in the GCP console under Billing → Reports.
- **For context:** everything in `results/runs.csv` adds up to 33.6 GPU-hours and $14.42 (149 jobs).
  These follow-ups are 6.78 h and $4.73 of that: a fifth of the hours but a third of the dollars,
  because they ran on-demand.

## Where everything is

In git (this branch):
- `results/report_followups/comparison.{md,csv,json}`: all numbers above.
- `results/{gsm8k,mmlu}/distill1.7b-*_s{1,2}-step364/test_summary.json` and
  `results/{gsm8k,mmlu}/subsetrefs1.7b-*_s0-step364/test_summary.json`: per-run summaries.
- `results/runs.csv`: one row per training and evaluation (Dec 17 rows; training rows say which data).
- `results/subset_refs_1.7b/data_summary.json`: the control set (5,825 questions, same order as teacher).
- Scripts: `scripts/make_subset_refs_data.py` (builds the control set),
  `scripts/run_report_followups.sh` (all 9 runs on one VM), `scripts/vm_report_followups.sh`
  (start/status/collect from a laptop), `scripts/fetch_report_inputs.sh` and
  `scripts/compare_report_followups.py` (the statistics), `tests/test_report_followups.py`.

Not in git (too large), in the team bucket `gs://team11-fm-project/backups/report_followups/20261217/`:
- `report_followups_results.tgz` (6 MB): per-question answers of the 9 new runs, the control
  training file, the VM log and its `runs.csv`.
- `nikolaj_followups_dec15.tgz` (12 MB): Nikolaj's seed-0 teacher runs (answers) and the teacher
  training file `data/distill_1.7b/train.jsonl`.

## Reproduce the numbers (no GPU, a few minutes)

```bash
bash scripts/fetch_report_inputs.sh \
  gs://team11-fm-project/backups/report_followups/20261217/nikolaj_followups_dec15.tgz \
  gs://team11-fm-project/backups/report_followups/20261217/report_followups_results.tgz
PYTHONPATH=src python scripts/compare_report_followups.py
```

The first command also downloads the main runs' answers from the bucket (the QLoRA archive is
571 MB; only its answer files are unpacked) and ends with a checklist. The second rewrites the three
`comparison.*` files here.

To re-run the training itself (one L4, about 7 h on-demand):
`bash scripts/run_report_followups.sh` on the VM, or `bash scripts/vm_report_followups.sh start` from
a laptop, then `... status` and `... collect`.
