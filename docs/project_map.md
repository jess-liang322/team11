# Project map: how this repo relates to HW3

**In one sentence:** the same three methods as HW3 Part 2 (full fine-tuning, LoRA, QLoRA), but
with a fair learning rate for each, three seeds, and a measure of what the model forgets.

## Why scripts instead of notebooks
HW3 trained each method **once**, so a notebook was enough. The professor's feedback turned this
project into about **20 training runs**: 3 methods × 3 LRs for the sweep, then 3 seeds each, plus
memory runs. Every run has 5 checkpoints to evaluate. Clicking through a notebook 20 times, and
starting over every time the VM disconnects, doesn't work. A script runs in `tmux` without anyone
watching, survives a closed browser, resumes after a Spot reclaim, and logs its own results.
Scripts are just notebook cells moved into files.

## HW3 notebook cell → file in this repo
| HW3 Part 2 step | Here | GPU? |
|---|---|---|
| Load GSM8K, format prompts, tokenize, mask the loss | `notebooks/01_data_prep.ipynb` (still a notebook) → `data/gsm8k_prepared/`; the code lives in `src/team11/formatting.py` | No |
| Load the model for full / LoRA / QLoRA | `load_model()` in `src/team11/modeling.py` | Yes |
| `train_model()`: AdamW, warm-up + decay, grad accumulation | `scripts/train.py`; settings in `src/team11/training.py` | Yes |
| Print peak memory and time | `scripts/train.py` prints them; `src/team11/runlog.py` appends a row to `results/runs.csv` | Yes |
| Generate answers, compute accuracy | `scripts/eval_gsm8k.py`; grading rule in `src/team11/grading.py` | Yes |
| Bootstrap confidence interval | `src/team11/stats.py` | No |
| *(new)* Measure forgetting | `scripts/eval_mmlu.py` (MMLU by log-likelihood); format in `src/team11/mmlu.py` | Yes |

## New "loop" scripts (each just repeats the steps above)
| Script | What it repeats | Why it exists |
|---|---|---|
| `scripts/sweep.py` | `train.py` + `eval_gsm8k.py` on **validation**, once per LR | Professor's point 2: tune the LR per method |
| `scripts/eval_all.py` | `eval_gsm8k.py` + `eval_mmlu.py` on **test**, once per checkpoint | Points 3–4: 3 seeds, learning-forgetting curve |
| `scripts/memory_run.py` | 20 updates of `train.py` at Qwen3-1.7B, no saving | Point 6: QLoRA's memory saving shows up at a larger model |

Helper scripts (run once or rarely): `check_gpu_env.py` and `patch_nemo_lora_kernel.py` (VM setup),
`qlora_smoke_test.py` (first QLoRA test), `regrade_gsm8k.py` (re-score saved answers after a grader
change, no GPU).

## Which command produces which result
All GPU commands run on the VM, inside `tmux`, with the venv active and from the repo root.

| Result in the slides/report | Command | Output | GPU? |
|---|---|---|---|
| Untrained baselines (GSM8K) | `python scripts/eval_gsm8k.py --baseline bf16 --split test` (and `--baseline 4bit`) | `results/gsm8k/base-*/` | Yes |
| Untrained baselines (MMLU) | `python scripts/eval_mmlu.py --baseline bf16` (and `--baseline 4bit`) | `results/mmlu/base-*/` | Yes |
| LR sweep table | `python scripts/sweep.py --method <m> --lrs ...` | summary printed at the end; `results/gsm8k/<run>-step435/` | Yes |
| Main runs, seeds 1–2 | `python scripts/train.py --method <m> --lr <best> --seed 1` (then 2) | `checkpoints/<m>_lr<best>_s<seed>/` | Yes |
| Learning vs forgetting per checkpoint | `python scripts/eval_all.py --method <m> --lr <best>` | `results/main_<m>.csv` | Yes |
| Memory at 1.7B | `python scripts/memory_run.py --method <m>` (full FT also with `--precision bf16`) | rows in `results/runs.csv` | Yes |
| Cost table (time, memory, $) | already logged by every run | `results/runs.csv` | No |
| Seed-pooled results, "close" test | `python scripts/compare_methods.py` (VM: needs the answer files; `--lr full=<lr>` once full FT's LR is set) | `results/comparison.csv` | No (CPU) |
| Learning-forgetting plot, accuracy per checkpoint | `python scripts/plot_results.py` (laptop; reads `results/main_*.csv` and `results/comparison.csv`) | `figures/*.png` | No |
| Inference latency/throughput, deployment cost | `python scripts/bench_inference.py --serve <bf16\|lora\|qlora>` (128 forced tokens; batch 1 and batch 128) | `results/inference/<serve>.json`, rows in `results/runs.csv` | Yes |

**Before `eval_all.py`: check for pilot leftovers.** The Nov 26 pilots (20 updates, LR 2e-4 for LoRA/QLoRA, seed 0)
saved `step4`–`step20` into the same folder as the sweep's seed-0 run (e.g. `checkpoints/qlora_lr0.0002_s0/`).
Run `eval_all.py ... --dry-run` first; if it lists steps 4–20, move them aside (don't delete):
`mkdir -p checkpoints/pilot_<m>_lr0.0002_s0 && mv checkpoints/<m>_lr0.0002_s0/step{4,8,12,16,20} checkpoints/pilot_<m>_lr0.0002_s0/`.
Seed 0 should list only steps 87, 174, 261, 348, 435.

## Where things are written down
- `docs/decisions.md`: every decision and **why**. Read this before changing a setting.
- `results/runs.csv`: one row per run, with time, memory and dollars. Rows are added only from the VM.
- `summary.md`: the project summary and current status.
