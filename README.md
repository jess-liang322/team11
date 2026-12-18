# Team 11: Full Fine-Tuning vs. LoRA vs. QLoRA, and What Is Forgotten

COMS 4995 Foundation Model Engineering (Columbia, Prof. Riccardo Miotto), group project idea #9.

We fine-tune **Qwen3-0.6B** (thinking mode off) on **GSM8K** three ways, with the learning rate
tuned per method and 3 seeds each, and compare:

| Axis | Measure |
|---|---|
| **Learning** | GSM8K test accuracy (1,319 questions, greedy decoding) |
| **Forgetting** | Change in MMLU accuracy (14,042 questions, 5-shot, log-likelihood) |
| **Cost** | Peak GPU memory, training time, inference latency/throughput, dollars |

Training uses NVIDIA NeMo AutoModel's model class (`NeMoAutoModelForCausalLM`) with our own training
loop, on one **NVIDIA L4 (24 GB)** on Google Cloud.

Fine-tuning on GSM8K's reference solutions lowered GSM8K accuracy for full FT and LoRA. After the
main results were frozen (Dec 4), follow-up experiments tested why: a larger model (Qwen3-1.7B),
training on the model's own correct answers, and training on Qwen3-1.7B's correct answers with all
three methods. Qwen3-1.7B's answers turned the drop into a gain for every method (three seeds each:
GSM8K 65.7% full FT, 65.3% LoRA, 61.9% QLoRA, vs 56.5% untrained), and a control trained on the
reference solutions for the same questions showed that the solutions, not the questions, make the
difference. See [Follow-up experiments](#follow-up-experiments-after-the-dec-4-results-freeze).

**Team:** Candis Wu, Nikolaj Kim, Kira Jackson, Srinidhi Sathish, Jiasong Liang. Workstreams: data
preparation · full fine-tuning · LoRA/QLoRA implementation · benchmark evaluation · resource
measurement and analysis (leads are named in the report and slides).

## Setup

**Laptop (no GPU):** data preparation, tests, statistics and figures.
```bash
git clone https://github.com/jess-liang322/team11.git && cd team11
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
jupyter nbconvert --to notebook --execute notebooks/01_data_prep.ipynb --output-dir /tmp   # writes data/gsm8k_prepared/
pytest tests/        # all pass; the data tests check SHA-256 hashes, so everyone has the same splits
```

**GPU machine (L4):** training and evaluation. Creating the VM: [docs/gcp_setup.md](docs/gcp_setup.md).
We build the exact environment in `requirements-gpu.txt` (nemo-automodel 0.7.0, transformers 5.18.0,
torch 2.15.0, bitsandbytes 0.50.2) instead of the NeMo container, whose NeMo version differs.
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements-gpu.txt && uv pip install -e . --no-deps
python scripts/patch_nemo_lora_kernel.py   # NeMo 0.7.0 + Triton 3.9 import fix
python scripts/check_gpu_env.py            # expect: ALL CHECKS PASSED
pytest tests/                              # after copying or regenerating data/gsm8k_prepared/
```

## Reproduce the results

Run from the repo root (GPU commands on the VM, venv active). `<m>` is `full`, `lora` or `qlora`;
`<lr>` is the method's chosen LR (LoRA and QLoRA: 2e-4). Every run appends its time, peak memory,
dollars and git commit to `results/runs.csv`.

| Result | Command | Output | GPU? |
|---|---|---|---|
| Untrained baselines, GSM8K | `python scripts/eval_gsm8k.py --baseline bf16 --split test` (and `--baseline 4bit`) | `results/gsm8k/base-*/` | Yes |
| Untrained baselines, MMLU | `python scripts/eval_mmlu.py --baseline bf16` (and `--baseline 4bit`) | `results/mmlu/base-*/` | Yes |
| LR sweep (validation) | `python scripts/sweep.py --method <m> --lrs 1e-4 2e-4 4e-4` (LoRA, QLoRA); `--lrs 5e-6 1e-5 2e-5` (full FT) | `results/gsm8k/<run>-step435/validation_summary.json` | Yes |
| Main runs, seeds 1–2 | `python scripts/train.py --method <m> --lr <lr> --seed 1` (then 2; seed 0 is the sweep run) | `checkpoints/<m>_lr<lr>_s<seed>/` | Yes |
| Learning and forgetting per checkpoint | `python scripts/eval_all.py --method <m> --lr <lr>` | `results/main_<m>.csv` | Yes |
| All of one method, unattended (in `tmux`; VM shuts down at the end) | `bash scripts/run_lora.sh` (seeds 0–2 + `eval_all.py`) | as above | Yes |
| Seed-pooled results, "close" test | `python scripts/compare_methods.py --lr full=1e-5` | `results/comparison.csv` | No (needs the answer files) |
| Figures | `python scripts/plot_results.py` | `figures/learning_forgetting.png`, `figures/accuracy_by_step.png`, `figures/cost.png`, `figures/accuracy_memory.pdf` (accuracy vs peak memory, original vs teacher solutions) | No |
| Memory at Qwen3-1.7B | `python scripts/memory_run.py --method <m>` (full FT also `--precision bf16`) | rows in `results/runs.csv` | Yes |
| Inference latency, throughput, $/1M tokens | `python scripts/bench_inference.py --serve bf16` (and `lora`, `qlora`) | `results/inference/*.json` | Yes |
| Answer-limit check (512 vs 2,048 tokens, both at batch 32) | `eval_gsm8k.py ... --batch-size 32` with `--max-new-tokens 2048 --out-dir results/gsm8k_tokens2048` and with `--max-new-tokens 512 --out-dir results/gsm8k_tokens512_b32`, then `python scripts/check_token_limit.py --short-dir results/gsm8k_tokens512_b32` (see the script) | `results/gsm8k_tokens2048/`, `results/gsm8k_tokens512_b32/` | Yes, then No |
| Questions lost to fine-tuning (report Section 5.2, Appendix E): counts, lengths, 20 sampled answers | `python scripts/analyze_right_to_wrong.py results/gsm8k/base-bf16/test.jsonl results/gsm8k/lora_lr0.0002_s0-step435/test.jsonl`; labels in [docs/right_to_wrong.md](docs/right_to_wrong.md) | printed | No (needs the answer files) |
| Hand check of answers | command in [docs/hand_check.md](docs/hand_check.md) | `docs/hand_check.md` | No (needs the answer files) |
| MMLU scorer vs lm-evaluation-harness | `lm_eval ...` then `python scripts/check_mmlu_harness.py` (see the script) | `results/mmlu_harness_check/summary.json` | No |

Per-question answer files (`results/*/*/test.jsonl`) and checkpoints are not in Git; they stay on the
VM that produced them and are backed up to `gs://team11-fm-project`. After a grader change,
`python scripts/regrade_gsm8k.py <files> --write` re-scores saved answers without a GPU.

## Follow-up experiments (after the Dec 4 results freeze)

One seed (0) each, except the Dec 17 report follow-ups (teacher runs at seeds 0–2), otherwise the main-run settings: one epoch, batch 16, LR 2e-4 for LoRA and QLoRA
and 1e-5 for full FT. Each `run_*.sh` script runs its whole experiment on one L4 VM (in `tmux` or with
`nohup`), skips finished steps when restarted after a Spot reclaim, and shuts the VM down at the end
(`NO_SHUTDOWN=1` keeps it running). Reasons and results: [docs/decisions.md](docs/decisions.md), Dec 6 and Dec 17 rows.

| Result | Command | Output | GPU? |
|---|---|---|---|
| Self-distillation: 0.6B LoRA trained on the untrained 0.6B model's own correct answers (264 updates) | `bash scripts/run_self_distill.sh` | `results/self_distill/`, `results/{gsm8k,mmlu}/selfdistill-lora_lr0.0002_s0-step264/` | Yes (~2.5 h) |
| Scale: LoRA on Qwen3-1.7B with the reference solutions, vs untrained Qwen3-1.7B | `bash scripts/run_followups.sh` (steps C) | `results/scale_1.7b/comparison.json`, `results/{gsm8k,mmlu}/base-bf16-1.7b/`, `results/{gsm8k,mmlu}/1.7b-lora_lr0.0002_s0-step435/` | Yes (~5 h with the next row) |
| Distillation: 0.6B LoRA trained on Qwen3-1.7B's correct answers (364 updates) | same script (steps A) | `results/distill_1.7b/`, `results/{gsm8k,mmlu}/distill1.7b-lora_lr0.0002_s0-step364/` | Yes |
| Full FT and QLoRA on Qwen3-1.7B's answers; per-method comparison with the main runs | `bash scripts/run_distill_methods.sh` (needs `data/distill_1.7b/train.jsonl` from `run_followups.sh`) | `results/distill_methods/comparison.json`, `results/{gsm8k,mmlu}/distill1.7b-full_lr1e-05_s0-step364/`, `results/{gsm8k,mmlu}/distill1.7b-qlora_lr0.0002_s0-step364/` | Yes (~2–3 h) |
| Comparisons only, from saved answer files | `python scripts/compare_self_distill.py --name <run>` (the forms for the 1.7B and distillation runs are in the script's docstring) and `python scripts/compare_distill_methods.py` | the `comparison.json` files above | No (needs the answer files) |
| Report follow-ups (professor's feedback): teacher runs at seeds 1–2, and a control trained on the reference solutions for the teacher's 5,825 questions in the same order (seed 0), splitting the gain into solutions vs questions. Summary for the report: [results/report_followups/README.md](results/report_followups/README.md) | `bash scripts/run_report_followups.sh` on the VM, or `bash scripts/vm_report_followups.sh start` / `status` / `collect` from a laptop (needs `data/distill_1.7b/train.jsonl`) | `results/{gsm8k,mmlu}/distill1.7b-*_s{1,2}-step364/`, `results/{gsm8k,mmlu}/subsetrefs1.7b-*_s0-step364/`, `results/subset_refs_1.7b/` | Yes (~7 h) |
| Report follow-ups, statistics only | `bash scripts/fetch_report_inputs.sh <the two archives in gs://team11-fm-project/backups/report_followups/20261217/>` then `python scripts/compare_report_followups.py` | `results/report_followups/comparison.{md,csv,json}` | No (downloads the answer files) |
| Follow-up analysis: paired differences, answer lengths, recovery plots | run `notebooks/Team11_Post_Experiments_Investigation_Plots.ipynb` (Colab or Jupyter) with the per-question answer files uploaded as archives; the archive names it expects are in its first code cells | `post_experiment_analysis/<timestamp>/outputs/` (not in Git) | No (needs the answer files) |

## Full fine-tuning (summary)
Qwen3-0.6B, LR 1e-5 (sweep 5e-6 / 1e-5 / 2e-5), seeds 0–2, fp32 weights. Pooled over seeds vs untrained bf16:
GSM8K 49.3% (−7.2 [−9.6, −4.7]), MMLU 46.7% (−0.5 [−1.1, +0.1]). Evaluation at batch 128 ran out of memory in fp32;
fixed by storing the KV cache's keys in bf16 (identical answers, weights stay fp32).
What we ran, what we tried and what we found: [docs/full_ft.md](docs/full_ft.md).

## Key settings

Each is explained, with reasons and dates, in [docs/decisions.md](docs/decisions.md).
- **Model and data are pinned:** Qwen3-0.6B revision `c1899de2`; GSM8K from `openai/grade-school-math`
  at `3101c7d5` (6,973 train / 500 validation / 1,319 test); MMLU `cais/mmlu` at `c30699e8`.
- **Methods:** LoRA and QLoRA use rank 16, α 32, on all linear layers; QLoRA's base is 4-bit NF4 with
  double quantization and is evaluated in that form, never merged. Trainable weights fp32, compute bf16.
- **Same for every method:** data, max length 512, batch 16, one epoch (435 updates), 5 checkpoints,
  gradient checkpointing; only the LR differs, chosen on validation, never on test.
- **GSM8K grading:** the first number on the last `Final answer:` line (also `\boxed{}` and LaTeX
  labels), with the parse status logged so format problems aren't counted as math.
- **MMLU:** lm-evaluation-harness's format, scored by log-likelihood; verified against the harness
  itself on 285 questions (identical prompts and predictions).
- **Statistics:** paired bootstrap 95% CIs over questions; 3 seeds pooled per question (rule fixed
  before any test result); "close" = 95% CI of the difference between two methods (QLoRA − LoRA, LoRA − full FT,
  QLoRA − full FT) inside ±2 points.

## Repo layout
```
notebooks/        01 data prep (no GPU), 02 NeMo pilot (GPU), follow-up analysis (no GPU)
src/team11/       shared code: formatting, grading, modeling, training settings, mmlu, stats, runlog
scripts/          training, evaluation, analysis (see the table above) and environment checks
results/          runs.csv (every kept run), per-model summaries, main_<m>.csv, comparison.csv;
                  follow-ups in self_distill/, scale_1.7b/, distill_1.7b/, distill_methods/,
                  subset_refs_1.7b/, report_followups/
figures/          report figures
tests/            pytest: grader, data hashes, chat template, loss mask, stats, MMLU format, eval checks
docs/             decisions.md (decision log), full_ft.md (full FT write-up), project_map.md (HW3 → repo),
                  gcp_setup.md, hand_check.md, right_to_wrong.md (questions lost to fine-tuning)
```
Never commit data, checkpoints, model weights, tokens or keys.

## References
Hu et al. 2021, *LoRA* · Dettmers et al. 2023, *QLoRA* · Biderman et al. 2024, *LoRA Learns Less and
Forgets Less* (TMLR) · Schulman / Thinking Machines 2025, *LoRA Without Regret* · Qwen3 model cards
(Apache 2.0) · GSM8K (MIT) · MMLU (MIT) · NeMo AutoModel docs: https://docs.nvidia.com/nemo/automodel/latest

## AI-use disclosure
We used Claude (Anthropic) to help write and review code and documentation in this repository, and
ChatGPT to research and narrow the project's scope. A full disclosure is included in each deliverable.
