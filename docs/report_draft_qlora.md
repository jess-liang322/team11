# Draft: QLoRA results for the report and slides (Nov 29)

Draft text for the QLoRA parts of the report (NeurIPS, 6–8 pages) and the Dec 9 slides. Every
number comes from a committed file, named in brackets. Comparisons with LoRA and full FT come
from `results/comparison.csv` (all three methods filled in Dec 6).

## Report: results paragraph (QLoRA)

QLoRA (rank 16, all linear layers, 4-bit NF4 base, LR 2e-4 chosen on validation) was trained for one
epoch with three seeds and evaluated in 4-bit on the GSM8K test set (n = 1,319) and 5-shot MMLU
(n = 14,042). Pooling the three seeds per question, QLoRA reaches **45.1%** on GSM8K, **+3.4 points
[95% CI +0.8, +6.1]** over the untrained 4-bit model, and **43.5%** on MMLU, **−1.1 points [−1.8, −0.4]**
below it (paired bootstrap over questions) [`results/comparison.csv`]. These intervals describe
uncertainty over test questions for *these three trained runs*; they do not capture the variation
from training new seeds, so we report each seed alongside the pooled result. The seeds differ by up to
2.4 points on GSM8K (45.9, 43.6, 45.9) and 1.0 on MMLU; seed 0 alone would overstate both the gain
(+4.2) and the forgetting (−1.6), which is why seeds are pooled by a rule fixed before any test
result. Over training (seed 0), GSM8K first drops below the baseline (−3.4 at step 87), then rises
steadily to +4.2 at step 435 without levelling off, while MMLU falls by up to 2.0 points by step 348
and stays roughly flat after step 261 [`results/main_qlora.csv`, `figures/learning_forgetting.png`].
The curve measures accuracy under a fixed 512-token answer limit, and early checkpoints hit that
limit far more often (answers cut off: untrained 4-bit 23, step 87 **81**, step 174 63, step 261 52,
step 348 47, step 435 30; seeds 1–2 at step 435: 42, 34) [`results/gsm8k/*/test_summary.json`].
We checked what the cut-off answers are (Nov 30). In the fine-tuned models most are runaway
repetition: the final 60 characters occur three or more times in 59 of 81 cut-off answers at step 87,
and in 20/30, 33/42 and 24/34 for seeds 0/1/2 at step 435. The endings we read of the rest (all
22 at step 87, a sample of 4 per other checkpoint) repeat one step with ever-changing numbers
(a price raised 20% for each of 20 months, a count doubled again and again). The untrained 4-bit
model is different: only 4 of its 23 cut-off answers repeat; the other 19 are long reasoning
(LaTeX, variable set-up, "let's try a different approach") that ran out of room. The limit therefore
affects the two sides unequally, so we re-ran the untrained models and QLoRA seed 0 (step 435) with a
2,048-token limit [`results/gsm8k_tokens2048/check_token_limit.txt`]. The limit itself barely
mattered: of the answers cut off at 512, only 2 (untrained 4-bit), 3 (untrained bf16) and 0 (QLoRA,
all 30 still looping at 2,048) became correct, at most 0.23 points per model. QLoRA's gain over
untrained 4-bit is +4.2 [+1.3, +7.2] at 512 and +5.0 [+2.0, +8.1] at 2,048 (seed 0); the gap to
untrained bf16 is −10.5 and −11.8. The re-run also exposed a second, larger effect: it had to use
batch 32 instead of 128 (the KV cache for 128 × 2,048 tokens does not fit in 24 GB), and that alone
changed answers that never reached the limit. Only 35–40% of the untrained models' and 68% of QLoRA's
completed answers came out with identical text, and 5–10% changed grade, in both directions (e.g.
untrained 4-bit: 59 wrong→right, 68 right→wrong). Greedy decoding is not bit-identical across batch
sizes: padding and batch shape change the GPU arithmetic slightly, a near-tie between two tokens can
flip, and the answer then diverges; long answers diverge more often. Every main evaluation used
batch 128 for every model, so comparisons are like-for-like, but a single evaluation carries roughly
±1 point of noise that the bootstrap CI does not include (untrained bf16 moved +1.4 points from batch
size alone). Changing both the limit and the batch size moved the gain by +0.8 and the gap to bf16 by
−1.2; no conclusion changes. The step-87 dip (−3.4 [−6.4, −0.5], seed 0) is mostly answers that
loop rather than answers that are cut short; one reading, not tested, is that the model has picked
up GSM8K's short step-by-step style but not yet when to stop. The fallback rule (last number in the
answer) still graded 5 of the 81 step-87 cut-off answers as correct, and 2/1/0 per seed at
step 435: at most 0.4 points, too small to change any result.
Two comparisons must be kept apart. Against its own starting point, the untrained 4-bit model,
QLoRA improves (+3.4). Against the untrained bf16 model it ends **11.3 points [8.8, 13.8] lower**, but
that gap mixes two effects: 4-bit quantization alone costs 14.8 points before any training, so this
comparison cannot be attributed to fine-tuning. On validation, the bf16 LoRA run also ended below
untrained bf16 (−9.6), and every fine-tuned model writes about half as many tokens per answer
(~190 → ~98) [`docs/decisions.md`, Nov 28]. One possible explanation is that training on GSM8K's short
human solutions changes the answering behaviour of a model that, unlike the *base* Llama-2 models
fine-tuned by Biderman et al. (2024), was already post-trained to reason at length (cf. Week 8, LIMA:
SFT mostly shapes format and behaviour). We observe shorter answers and lower accuracy together, but
have not isolated the cause of the accuracy difference.

QLoRA vs LoRA (pooled, "close" = 95% CI inside ±2 points): GSM8K −3.2 [−4.7, −1.7], MMLU
−2.2 [−2.8, −1.7], both inconclusive: QLoRA is reliably lower, but the intervals straddle −2.
QLoRA vs full FT: GSM8K −4.2 [−5.7, −2.6], MMLU −3.2 [−3.9, −2.6], both not close. (LoRA vs full FT:
GSM8K −1.0 [−2.3, +0.2] inconclusive, MMLU −1.0 [−1.4, −0.6] close.) [`results/comparison.csv`]
Similar validation scores (53.4% vs 53.8%, one seed) do not establish closeness; only the paired
test comparison can.

## Report: cost paragraph and tables

In our setup, QLoRA's saving is memory and its price is speed. At 0.6B the saving is small (matched
20-update runs: 3.62 GB vs 4.28 GB for LoRA; full one-epoch runs: 4.34 vs 5.00 GB) and each update
takes about 26–30% longer (2.34 vs 1.86 s matched; 2.26 vs 1.74 s over the full epoch)
[`results/runs.csv`]. These are observations for our implementation and settings, not general
properties of QLoRA. At 1.7B the saving grows: 4.65 GB vs 6.74 GB for LoRA and
17.23 GB for full FT in bf16, while full FT under our precision rule (fp32 trainable weights,
~16 bytes/parameter ≈ 27 GB) does not fit on the 24 GB L4 [`results/runs.csv`, 20-update memory
runs]. The saving is predicted almost exactly by counting which weights are quantized. Qwen3 ties its
input embedding to its output layer, and in our setup (bitsandbytes defaults) that matrix remains
unquantized in bf16; only the linear
layers become NF4 with double quantization (~0.516 bytes/parameter instead of 2, i.e. ~1.48 bytes
saved per quantized parameter):

| Model | Tied embedding (stays bf16) | Quantized linear params | Predicted saving | Measured (LoRA − QLoRA peak) |
|---|---|---|---|---|
| Qwen3-0.6B | 0.156B (26% of the model) | 0.440B | 0.65 GB | 0.66 GB training, 0.65 GB inference |
| Qwen3-1.7B | 0.311B | 1.409B | 2.09 GB | 2.09 GB training |

[parameter counts from the pinned checkpoints' safetensors headers, Nov 29]. This is the professor's
point 6: at 0.6B a quarter of the weights stay unquantized in our setup, and the rest is small next
to the other memory. An *estimated* breakdown of QLoRA's 0.6B peak (4.34 GB, full epoch) from
parameter counts; only the total is measured, by `torch.cuda.max_memory_allocated()`, which counts
tensors PyTorch allocated, not memory reserved by the allocator or the CUDA context:

| Part | Size |
|---|---|
| Frozen weights: 0.440B linear in NF4 (0.23 GB) + 0.156B tied embedding in bf16 (0.31 GB) | 0.54 GB |
| Adapter: 10.1M fp32 parameters × 16 bytes (weights, gradients, AdamW moments) | 0.16 GB |
| Residual: activations and other temporary tensors (estimated as the remainder) | ~3.6 GB |

LoRA's 5.00 GB leaves the same ~3.6 GB residual on top of 1.19 GB of bf16 weights, which is a
consistency check on the accounting (Week 6: ~16 bytes per trainable parameter, ~2 per frozen bf16
parameter). Of the QLoRA paper's three components we use NF4 and double quantization; we used
standard AdamW instead of a paged optimizer and did not measure whether paging would change peak
memory, so this is an implementation choice, not an exact reproduction of the paper.

**Table A. Training memory and speed (L4, batch 16, micro-batch 4, max length 512).**

| Model | Method | Peak GPU memory | s / update |
|---|---|---|---|
| Qwen3-0.6B | Full FT (fp32 weights) | 13.32 GB | 1.63 |
| Qwen3-0.6B | LoRA | 4.28 GB | 1.86 |
| Qwen3-0.6B | QLoRA | 3.62 GB | 2.34 |
| Qwen3-1.7B | Full FT (fp32 weights) | out of memory (> 22.95 GB) | — |
| Qwen3-1.7B | Full FT (bf16, memory reference only) | 17.23 GB | 2.12 |
| Qwen3-1.7B | LoRA | 6.74 GB | 1.93 |
| Qwen3-1.7B | QLoRA | 4.65 GB | 2.50 |

All rows are matched 20-update runs on the same first 20 batches (0.6B: Nov 26 pilots; 1.7B: memory
runs). Full one-epoch runs peak higher because later batches contain longer examples (LoRA 5.00 GB /
1.74 s, QLoRA 4.34 GB / 2.26 s, full FT 13.91 GB / 1.52 s). The bf16 full-FT row is a memory
reference only and is not part of the fp32-trainable-weights comparison. The direction matches our
HW3 runs (Qwen2.5-0.5B, 2,000 GSM8K examples): QLoRA 3.5 GB vs LoRA 5.4 GB vs full FT 11.4 GB, with
QLoRA slightly less accurate (0.297 vs 0.327), at a different model, data size and precision.

**Table B. Inference proxy, Qwen3-0.6B, every model forced to generate 128 tokens on the same GSM8K
prompts** [`results/inference/*.json`]. Untrained adapters stand in for trained ones (same shapes and
work per token), so this compares serving overhead, not the trained checkpoints' natural answer
latency. Batch-1 latency is the median of 16 prompts; throughput is the median of 5 timed batches of
128 (range in brackets; all within ±0.3%) [Nov 30 rerun; a single-batch run on Nov 29 agreed within
0.5%]. $ / 1M tokens assumes a GPU kept busy at that rate, excluding idle time and other infrastructure.

| Serving setup | Batch 1 latency | Batch 128 throughput | $ / 1M tokens (Spot / on-demand) | Peak GPU |
|---|---|---|---|---|
| bf16, no adapter (= full FT, or LoRA merged) | 38.1 ms/token | 1,032 tok/s [1,028–1,035] | 0.075 / 0.191 | 5.96 GB |
| bf16 base + LoRA adapter (unmerged) | 71.3 ms/token (1.9×) | 978 tok/s [975–979] (−5%) | 0.080 / 0.202 | 6.00 GB |
| 4-bit base + QLoRA adapter | 92.8 ms/token (2.4×) | 925 tok/s [924–926] (−10%) | 0.084 / 0.213 | 5.35 GB |

Reading: at batch 1 a separate adapter nearly doubles latency and 4-bit adds another third. A
plausible explanation, not demonstrated without profiling, is that a model this small is limited by
per-layer overhead (extra kernel launches for the adapter, dequantization for 4-bit) rather than
arithmetic; GPU utilization during the batch-1 phase was ~24%. At batch 128 the differences shrink
to 5–10%, consistent with that fixed cost being shared by 128 sequences. For deployment, LoRA should be merged unless one base serves many adapters
(Week 7). That is where adapters pay off: each task adds a 39 MB adapter file (our checkpoints) instead
of a 1.2 GB bf16 model per task for full FT, and servers such as vLLM or LoRAX switch adapters per
request on one shared base. QLoRA's adapter can't be merged into the 4-bit base without re-quantizing
the merged weights, which changes the model (in HW3, merging then NF4-quantizing dropped GSM8K from
0.333 to 0.240), so it is served and evaluated unmerged in 4-bit, as the professor asked.

Total cost of the QLoRA workstream: 5.6 GPU-hours, $1.57 at Spot prices, of which the test
evaluation was 4.3 h / $1.20 [`results/runs.csv`; excludes idle VM time and runs lost to
preemption, which come from the GCP billing report]. Kira's GCP billing account (all of Kira's runs:
setup, pilots, both LR sweeps, QLoRA main runs and evaluation, benchmarks, memory runs) shows **$12.82
for Nov 1–29, fully covered by course credits** ($0 paid; billing data can lag about a day). The
jobs themselves account for $2.04 in `results/runs.csv`; the other ~$10.8 (84%) is idle VM time
during setup and debugging, disk storage, runs lost to Spot preemption, and on-demand pricing on
Nov 26. That overhead is the practical cost of doing this on a cloud GPU and belongs in the cost
analysis next to the per-run numbers.

## Report: hand check paragraph

We read 20 randomly drawn QLoRA test answers (seed 0, final checkpoint) [`docs/hand_check.md`].
The grader agreed with the human reading on all 20, and every answer used the trained
`Final answer:` format with none truncated. Of the 13 wrong answers, 8 misread the question or
dropped a step or condition with correct arithmetic, 2 made an arithmetic slip, and 3 lost track in a
long answer. In this sample, most errors are missing or misread steps rather than miscalculation, which is
consistent with (but does not show it is caused by) the shorter answers fine-tuning produced. We also read every answer of the untrained 4-bit baseline
that the grader could not parse (26): 9 wrote the label inside LaTeX (`\text{Final answer: } 24`),
which the grader now accepts (baseline 41.5% → 41.7%, QLoRA's gain +3.7 → +3.4). Of the 17 still
unparsed, 7 contain no number at all and only one ends with the right number, so a more lenient
grader would move the baseline by at most 0.08 points [`docs/decisions.md`, Nov 29].

## Limitations to state

- One epoch; QLoRA's GSM8K curve is still rising at the last checkpoint. Training itself is very
  repeatable: mean loss over the last 20 updates is 0.576 / 0.565 / 0.571 for seeds 0 / 1 / 2.
- The validation gain (+8.8 vs 4-bit, n = 500, seed 0) is about twice the test gain (+4.2 for
  seed 0, +3.4 pooled). QLoRA seed 0 drops 7.5 points from validation to test (53.4 → 45.9) while the
  untrained 4-bit model drops 2.9 (44.6 → 41.7). Three explanations, which we cannot separate:
  (1) selection: the LR is the best of three on validation, so its validation score is optimistic;
  (2) the validation split is carved from GSM8K train, the same distribution we train on;
  (3) noise: validation has n = 500 (95% CI about ±4.4 points). Test is what we report.
- Untrained bf16 scores 63.4% on validation (carved from GSM8K train) vs 56.5% on test: Qwen3 may
  have seen GSM8K train in pretraining.
- All GSM8K accuracies use a 512-token answer limit (at most 0.23 points per model, checked at 2,048)
  and batch 128 for every model; greedy answers change with batch size (about ±1 point per
  evaluation, not in the CIs; see the 2,048-token check above).
- Inference numbers use Hugging Face `generate` at one model size; a serving engine (vLLM) would be
  faster, and the gaps may differ.

## Slides: QLoRA part (2–3 slides)

1. **QLoRA learns, and forgets a little.** Figure `learning_forgetting.png`. Headline: +3.4 GSM8K
   [+0.8, +6.1], −1.1 MMLU [−1.8, −0.4] vs untrained 4-bit, 3 seeds pooled. Spoken point: seed 0
   alone overstated both; pooling was fixed in advance.
2. **But it stays below the untrained bf16 model.** Figure `accuracy_by_step.png` with both dashed
   baselines. Headline: 4-bit costs 15 points; QLoRA wins back about 3.5. Spoken point: the gap to bf16
   mixes quantization (−14.8) and training; fine-tuned answers are about half as long and the hand
   check finds mostly dropped steps, one possible explanation we have not isolated.
3. **What QLoRA buys: memory, paid for in speed.** Tables A and B condensed: at 1.7B, 4.65 GB vs
   6.74 GB (LoRA) vs 17.23 GB (full FT, bf16 reference), fp32 full FT out of memory; ~26–30% slower per
   update; serving throughput 10% lower than bf16 (5 repeats, ±0.3%), batch-1 latency 2.4×.
