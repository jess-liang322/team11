# Full fine-tuning: what we did, what we tried, what we found

Workstream lead: Jiasong Liang (jl7650). Runs: Nov 30 – Dec 1, own GCP project, one NVIDIA L4
(on-demand, us-central1-b), environment from `requirements-gpu.txt` (`check_gpu_env.py` all pass,
66 tests pass, data hashes match). All training at commit `3ffe746`.

## 1. What we ran

Same `scripts/train.py` and shared settings as LoRA / QLoRA (batch 16, max length 512, one epoch =
435 updates, 5 checkpoints, gradient checkpointing). Full FT = every weight trainable, kept in fp32
(precision rule, decisions.md Nov 25); compute in bf16 autocast.

**LR sweep** (`scripts/sweep.py`, validation n = 500, seed 0):

| LR | Validation accuracy | 95% CI |
|---|---|---|
| 5e-6 | 53.8% | 49.4–58.2 |
| **1e-5** | **55.0%** | 50.6–59.4 |
| 2e-5 | 53.8% | 49.6–58.2 |

1e-5 is best and in the middle of the grid; the CIs overlap heavily. LoRA / QLoRA's best LR (2e-4)
is **20×** full FT's.

**Main runs:** seeds 1–2 at 1e-5 (seed 0 = the sweep run), then `scripts/eval_all.py`
(GSM8K test, 1,319 questions, greedy, batch 128; MMLU, 14,042 questions, 5-shot log-likelihood).
Training: ~660 s per run (1.52 s/update), peak 13.9 GB, ~$0.13 per run on-demand.

## 2. Results (vs untrained bf16: GSM8K 56.5%, MMLU 47.2%)

| Checkpoint | GSM8K | Change [95% CI] | MMLU | Change [95% CI] |
|---|---|---|---|---|
| seed 0, step 87 (20%) | 42.1% | −14.3 [−17.2, −11.4] | 47.1% | −0.1 [−0.8, +0.5] |
| seed 0, step 174 | 42.7% | −13.8 [−16.7, −10.9] | 46.8% | −0.5 [−1.1, +0.2] |
| seed 0, step 261 | 46.2% | −10.2 [−13.1, −7.3] | 46.7% | −0.5 [−1.1, +0.1] |
| seed 0, step 348 | 46.9% | −9.6 [−12.5, −6.7] | 46.6% | −0.6 [−1.3, +0.0] |
| seed 0, step 435 (final) | 48.5% | −8.0 [−10.8, −5.2] | 46.7% | −0.5 [−1.2, +0.1] |
| seed 1, final | 48.4% | −8.1 [−10.9, −5.3] | 46.9% | −0.3 [−0.9, +0.3] |
| seed 2, final | 51.1% | −5.4 [−8.2, −2.6] | 46.5% | −0.8 [−1.4, −0.1] |

**Pooled over the 3 seeds** (`scripts/compare_methods.py --lr full=1e-5`, paired 95% CI over questions):

| | Pooled accuracy | Seeds | Change vs untrained bf16 |
|---|---|---|---|
| GSM8K | **49.3%** | 48.5 / 48.4 / 51.1 (range 2.7) | **−7.2 [−9.6, −4.7]** |
| MMLU | **46.7%** | 46.7 / 46.9 / 46.5 (range 0.5) | **−0.5 [−1.1, +0.1]** |

For comparison, LoRA pooled: GSM8K −8.2 [−10.7, −5.6], MMLU −1.5 [−2.2, −0.9] (Candis, Nov 30).
Close tests (rule of Nov 28, seed-pooled, Dec 6): LoRA − full FT GSM8K −1.0 [−2.3, +0.2]
(inconclusive), MMLU −1.0 [−1.4, −0.6] (close); QLoRA − full FT GSM8K −4.2 [−5.7, −2.6], MMLU
−3.2 [−3.9, −2.6] (not close). All in `results/comparison.csv`; see the Dec 6 row of `docs/decisions.md`.
Per-checkpoint file: `results/main_full.csv`. Probability mass on A–D ≥ 0.997 throughout.

## 3. What we tried: the evaluation OOM

Full-FT GSM8K evaluation at batch 128 ran out of memory on the L4 (21.7 of 22 GB). LoRA / QLoRA
peak at ~12–13 GB with the same settings. Batch size can't change (greedy answers change with batch
size, decisions.md Nov 30), so we tried:

| Attempt | Result | Decision |
|---|---|---|
| 1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (less fragmentation) | Still OOM: 21.07 GB actually allocated, only 0.43 GB fragmented | Not enough |
| 2. Cast the full-FT weights to bf16 for evaluation | Weight level (CPU check on the final checkpoints): rounding to bf16 **erases 53% (LR 5e-6) / 38% (LR 1e-5) of the per-weight updates**; the rounding error is 42% / 27% of the update's size. Answer level (Candis, `scripts/check_full_ft_dtype.py`, 200 validation questions, LR 5e-6): same accuracy (51.0%), but only 131/200 answers identical and 8 grades flipped (4 each way) | **Not used**: no net accuracy effect was seen on 200 questions, but it changes the evaluated model, while attempt 3 gives fp32's exact answers at lower memory |
| 3. Store only the KV cache's **keys** in bf16 | Root cause: with fp32 weights, Qwen3's `k_norm` returns fp32 keys while values stay bf16, so the cache is 1.5× LoRA's. Attention runs in bf16 under autocast anyway, so storing keys in bf16 changes nothing: **128/128 identical answers** vs the original cache (validation, batch 64), peak **13.9 → 8.0 GB**, 2.3× faster | **Adopted** (`store_cache_keys_like_values()` in `scripts/eval_gsm8k.py`). No-op for LoRA / QLoRA, whose keys are already bf16 |

All full-FT results above are evaluated with **fp32 weights** and this cache fix.

## 4. Findings

1. **Full FT lowers GSM8K** vs the untrained bf16 model (−5.4 to −8.1 per seed), like LoRA (−8.2
   pooled) and QLoRA. Fine-tuning on GSM8K's reference solutions does not beat Qwen3-0.6B's own
   reasoning. Hand check (docs/hand_check.md) to see why.
2. **Drop early, then partial recovery:** −14.3 after 20% of training, −8.0 at the end.
3. **Little forgetting:** pooled MMLU −0.5 [−1.1, +0.1], the CI includes 0. LoRA's pooled change is
   −1.5 [−2.2, −0.9], so here **full FT appears to forget less than LoRA**, the opposite direction to
   Biderman et al. (2024). To be confirmed with the paired full-vs-LoRA test.
4. **Learning without a forgetting trade-off:** during training GSM8K rises by 6 points while MMLU
   stays flat at about −0.5.
5. **LR ratio LoRA / full FT = 20×** ("LoRA Without Regret" reports about 10×).
6. **Most full-FT weight updates are near bf16's resolution:** rounding the trained weights to bf16
   erases 38–53% of the per-weight updates. On 200 validation questions this did not change accuracy
   (Candis's check), so bf16 deployment looks safe for accuracy, but the weights themselves are not
   the trained ones. LoRA keeps its update in a separate fp32 adapter. Supports the team's fp32
   training rule (per-step updates are far smaller still).
7. **Seed variance is real:** final GSM8K ranges 48.4–51.1 (2.7 points) across seeds.

## 5. Practical notes (compute)

- L4 stockouts: Spot was unavailable in us-central1-a/b/c; on-demand worked in us-central1-b.
- **Stopping a VM releases its GPU.** Restarting failed once with a stockout and then worked on retry.
  Don't auto-shut down between steps when capacity is tight.
- `eval_all.py` reuses baseline summaries from git but needs the per-question `test.jsonl` files,
  which are not in git: we re-ran the bf16 GSM8K baseline (identical answers, 56.5%).

## 6. Reproduce (GPU VM, venv active, repo root)

```bash
python scripts/sweep.py --method full --lrs 5e-6 1e-5 2e-5
python scripts/train.py --method full --lr 1e-5 --seed 1
python scripts/train.py --method full --lr 1e-5 --seed 2
python scripts/eval_all.py --method full --lr 1e-5      # writes results/main_full.csv
python scripts/compare_methods.py --lr full=1e-5        # no GPU; needs every method's answer files
```
