# team11: Full Fine-Tuning vs. LoRA vs. QLoRA, and What Is Forgotten

COMS 4995 Foundation Model Engineering (Columbia, Prof. Riccardo Miotto), group project idea #9.

We fine-tune **Qwen3-0.6B** (thinking mode off) on **GSM8K** three ways (full fine-tuning, LoRA and QLoRA) and compare:

| Axis | Measure |
|---|---|
| **Learning** | GSM8K test accuracy (1,319 questions, greedy decoding) |
| **Forgetting** | Change in MMLU accuracy, scored by log-likelihood (lm-evaluation-harness) |
| **Cost** | Peak GPU memory, training time, inference latency/throughput, dollars spent |

Training runs on one **NVIDIA L4 (24 GB)** on Google Cloud, using NVIDIA NeMo AutoModel's model class (`NeMoAutoModelForCausalLM`) with our own training loop and tokenization.

## Why this project

"LoRA Without Regret" (Schulman / Thinking Machines, 2025) reports that LoRA's best learning rate is about 10× full fine-tuning's, and that LoRA matches full fine-tuning on datasets that don't exceed its capacity. But it did not measure **forgetting**, did not test **QLoRA**, and its smallest explicitly reported model is about 1B. Biderman et al. 2024 (Llama-2-7B) found LoRA learns less and forgets less overall, though on math high-rank LoRA nearly closed the gap. We test all three methods on a **sub-1B model**, tune the learning rate **per method**, and measure both learning and forgetting.

## Team

| Member | UNI |
|---|---|
| Candis Wu | cw3817 |
| Nikolaj Kim | nkk2133 |
| Kira Jackson | kj2719 |
| Srinidhi Sathish | ss6340 |
| Jiasong Liang | jl7650 |

Workstreams: data preparation · full fine-tuning · LoRA/QLoRA implementation · benchmark evaluation · resource measurement and analysis. TA: Prabakaran Chandran.

## What to run

New to the repo? Start with [docs/project_map.md](docs/project_map.md): how each file maps to HW3 Part 2, and which command produces which result.

| Step | What | GPU? | Where |
|---|---|---|---|
| 1 | `notebooks/01_data_prep.ipynb`: download GSM8K, make splits, check grader, lengths, loss mask, chat-template match; writes `data/gsm8k_prepared/` | **No** | Your laptop |
| 2 | `pytest tests/`: grader rules, data hashes, chat-template prefix check, loss mask | **No** | Laptop and VM |
| 3 | `notebooks/02_nemo_pilot.ipynb`: 10 LoRA updates on 32 examples, save/reload, answer 8 questions | **Yes** | Colab or VM |
| 4 | `scripts/train.py --method full\|lora\|qlora`; `scripts/sweep.py` for the LR sweep | **Yes** (L4) | VM |
| 5 | `eval_gsm8k.py`, `eval_mmlu.py`, `eval_all.py`, `memory_run.py` (see the project map); `bench_inference.py`, `compare_methods.py`, `plot_results.py` | Eval: yes · stats/plot: no | VM / laptop |

### Laptop setup (Mac, no GPU)
```bash
git clone https://github.com/jess-liang322/team11.git && cd team11
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pins transformers==5.18.0, same as the pilot
pip install -e .                    # makes `import team11` work
jupyter nbconvert --to notebook --execute notebooks/01_data_prep.ipynb --output-dir /tmp   # or open it in Jupyter/VS Code
pytest tests/                       # expect all tests to pass
```
The data tests check the files' SHA-256 hashes, so a passing run means you have exactly the same splits as everyone else. Data is **never** committed to Git; it lives in `data/` locally and in the shared bucket.

### VM setup (GPU)
We don't use the NeMo Docker container: its NeMo version (0.3.x) differs from the one our pilot passed with, and the GPU image has no Docker. Instead, every GPU machine builds the **exact** environment in `requirements-gpu.txt` (nemo-automodel 0.7.0, transformers 5.18.0, torch 2.15.0, bitsandbytes 0.50.2), recorded from our L4 VM on Nov 25.
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements-gpu.txt && uv pip install -e . --no-deps
python scripts/patch_nemo_lora_kernel.py   # NeMo 0.7.0 + Triton 3.9 import fix
python scripts/check_gpu_env.py            # expect: ALL CHECKS PASSED
pytest tests/                              # expect: all pass (after running notebook 01)
```
The repo is private: give the VM its own SSH key (`ssh-keygen -t ed25519`) and add the public key at github.com/settings/keys. Never type a password or token into the VM.
GCP project setup and VM commands are below.

## Experiment design

**Methods**
- Full fine-tuning
- LoRA on **all linear layers** (attention `q/k/v/o_proj` and MLP `gate/up/down_proj`). Attention-only LoRA underperforms ("LoRA Without Regret").
- QLoRA: 4-bit NF4 base + LoRA adapters on the same layers, **evaluated in its 4-bit form**, not merged to bf16.

**The same for every method:** model and revision, data files, max length 512, batch size, gradient checkpointing, epochs, checkpoint schedule, precision rule (trainable weights fp32, compute bf16). Only the method-specific settings and the learning rate differ.

**Runs**
1. **LR sweep:** 3 methods × 3 learning rates × 1 seed, one full epoch each, chosen on `validation.jsonl` (never on test). LoRA and QLoRA: 1e-4, 2e-4, 4e-4. Full fine-tuning: around 1e-5.
2. **Main runs:** 3 methods × 3 seeds at the best LR, one epoch, 5 checkpoints (after 20/40/60/80/100% of the updates). The best sweep run is reused as seed 0.
3. **Memory-only runs at Qwen3-1.7B** for all three methods (20 updates). At 0.6B, QLoRA saves little memory.

**Evaluation**
- **GSM8K test:** greedy decoding. The grader reads the last `Final answer:` line and takes the **first number**, ignoring units (`Final answer: 18 dollars` → 18); it also reads `\boxed{}` and otherwise falls back to the last number. We log the parse status (labeled / boxed / fallback / unparsed) so format problems aren't mistaken for math problems.
- **MMLU:** all 14,042 test questions, 5-shot, scored by log-likelihood in lm-evaluation-harness's format, so changes in answer format aren't counted as forgetting. Checked against lm-evaluation-harness 0.4.13 by Nikolaj (PR #4, branch `mmlu-harness-check`, not yet merged): `scripts/check_mmlu_harness.py` + `results/mmlu_harness_check/summary.json`, first 5 questions of each of the 57 subjects (285), untrained Qwen3-0.6B in float32 on CPU: identical prompts 285/285, same predicted letter 285/285, largest answer-letter log-prob difference 1.0e-4. This checks the prompt and scoring logic, not bf16/4-bit precision.
- **Which checkpoints:** seed 0 at all 5 checkpoints (learning-forgetting curve); seeds 1–2 at the final checkpoint (seed variance).
- **Baselines:** untrained Qwen3-0.6B in bf16 (for full FT and LoRA), and in 4-bit NF4 (for QLoRA), so quantization damage isn't counted as forgetting.
- **Statistics:** paired bootstrap 95% CIs over test questions, with the 3 seeds pooled as described in `docs/decisions.md` (Nov 28). "Close" means QLoRA within 2 points of LoRA with the CI inside ±2, else "inconclusive".
- **Main figure:** MMLU change vs. GSM8K gain across checkpoints (learning-forgetting curve).
- **Cost:** training time, s/update and peak memory per run (`results/runs.csv`); inference latency (batch 1) and throughput (batched) per method; deployment cost per million tokens.

## Data

GSM8K from [`openai/grade-school-math`](https://github.com/openai/grade-school-math) at revision `3101c7d5072418e28b9008a6636bde82a006892c` (MIT). Calculator notes `<<...>>` removed; every answer ends with `Final answer: <number>`. Fixed SHA-256 ordering (seed 42) and an exact-duplicate check against test.

| File | Rows |
|---|---|
| `train.jsonl` | 6,973 |
| `validation.jsonl` | 500 |
| `pilot/train_32.jsonl` | 32 |
| `pilot/validation_8.jsonl` | 8 |
| `evaluation/test.jsonl` | 1,319 (no solutions) |

The longest example is 483 tokens, so max length is 512. Only the answer and `<|im_end|>` count toward the loss.

## Timeline

| Dates | Work |
|---|---|
| Nov 26 | NeMo gate passed: full FT, LoRA and QLoRA all train on the L4; GSM8K test baselines |
| Nov 27–28 | LR sweeps (LoRA and QLoRA done Nov 27; full FT pending); validation baselines |
| Nov 29–Dec 1 | Main runs: 3 methods × 3 seeds |
| Dec 1–3 | Test evaluation (`eval_all.py`), 1.7B memory runs, inference benchmark, plot, bootstrap CIs |
| **Dec 4** | Results freeze |
| **Dec 8, 11:59 PM ET** | Slides due |
| **Dec 9** | Presentation (10 min + 3 min Q&A, everyone speaks) |
| **Dec 18** | Report (NeurIPS, 6–8 pages) + code due |

No late days. Every kept run goes in `results/runs.csv` (GPU, wall-clock time, peak memory, dollars). Budget: about 60 L4-hours; team cap $300 of $500.

## GCP setup (each member, in their own project)
Credits are per student and can't be pooled.
- Region `us-central1`. Enable the Compute Engine API. Quotas: `GPUS_ALL_REGIONS`=1, `NVIDIA_L4_GPUS`=1, `PREEMPTIBLE_NVIDIA_L4_GPUS`=1.
- Columbia blocks external IPs: create a firewall rule for IAP SSH (tcp:22 from `35.235.240.0/20`), a Cloud Router and Cloud NAT. See https://www.cs.columbia.edu/crf/cloud-cs/.
- Budget alerts at 50/75/90% of $100, with credits **excluded** so alerts track real usage.

Create and connect to an L4 Spot VM (Cloud Shell):
```bash
# filter on the server side: listing every image without --filter can hang
gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
  --filter="family~'^common-cu12.*ubuntu'" --format="value(family)" | sort -uV | tail -5
FAMILY=common-cu129-ubuntu-2204-nvidia-580   # the image our VM uses

gcloud compute instances create team11-l4 --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --no-address --image-project=deeplearning-platform-release --image-family=$FAMILY \
  --boot-disk-size=200GB --metadata=install-nvidia-driver=True --scopes=cloud-platform
# No capacity? Try us-central1-b or us-central1-c.

gcloud compute ssh team11-l4 --zone=us-central1-a --tunnel-through-iap
```
**Always stop the VM when you're done:** `gcloud compute instances stop team11-l4 --zone=us-central1-a`

Use `tmux` on the VM so jobs survive disconnects. Spot VMs can be reclaimed: a training run takes ~13–18 min, so after a reclaim we rerun it (`sweep.py` and `eval_all.py` skip finished work) instead of saving mid-run checkpoints. Copy final checkpoints off the VM disk once the main runs finish.

## Repo layout
```
notebooks/01_data_prep.ipynb    data prep (no GPU)
notebooks/02_nemo_pilot.ipynb   NeMo LoRA pilot (GPU)
src/team11/                     shared code: formatting (prompts, loss mask), grading, modeling
                                (load for training/evaluation), training (settings), mmlu, stats, runlog
scripts/train.py, sweep.py      training and the LR sweep
scripts/eval_gsm8k.py, eval_mmlu.py, eval_all.py   evaluation (one model / all checkpoints of a method)
scripts/memory_run.py           1.7B memory-only runs
scripts/bench_inference.py      inference speed and $/1M tokens per serving setup
scripts/compare_methods.py      seed-pooled results and the "close" test (CPU, needs answer files)
scripts/plot_results.py         report figures from the committed CSVs (laptop)
figures/                        report figures
scripts/regrade_gsm8k.py        re-score saved answers after a grader change (no GPU)
scripts/check_*.py, patch_nemo_lora_kernel.py, qlora_smoke_test.py   environment and one-time checks
results/runs.csv                one row per kept run: GPU, time, peak memory, dollars, git commit
results/gsm8k/, results/mmlu/   per-model summaries (per-question answers are git-ignored .jsonl)
tests/                          pytest: grader, data hashes, chat template, loss mask, stats, MMLU format
docs/decisions.md               decision log with reasons
docs/project_map.md             HW3 → repo map, and which command produces which result
requirements-gpu.txt            exact GPU environment
```
Never commit data, checkpoints, model weights, tokens or keys.

## Known risks
- **Version drift:** every GPU machine must use `requirements-gpu.txt` and pass `scripts/check_gpu_env.py` + `pytest`.
- **Fine-tuning may not beat the untrained model.** Qwen3-0.6B is already post-trained, and SFT mostly teaches format (LIMA, Week 8). We report the result either way; the untrained model is the prompting baseline every method must beat (Week 7).
- QLoRA is slower than LoRA per update (~30% in the pilots), so we report time as well as memory.
- **Loss averaging:** the loss is averaged over tokens within each micro-batch, then over the 4 micro-batches, so tokens in short-answer micro-batches weigh slightly more (Week 8). The same for all methods, so the comparison stays fair.
- Qwen3 may have seen GSM8K during pretraining (possible contamination); noted as a limitation.

## References
- Hu et al. 2021, *LoRA* · Dettmers et al. 2023, *QLoRA* · Biderman et al. 2024, *LoRA Learns Less and Forgets Less* (TMLR) · Schulman / Thinking Machines 2025, *LoRA Without Regret*
- Qwen3 model cards (Apache 2.0) · GSM8K (MIT) · MMLU (MIT)
- NeMo AutoModel docs: https://docs.nvidia.com/nemo/automodel/latest

## AI-use disclosure
We used Claude (Anthropic) to help draft documentation and code in this repository. A full disclosure will be included in each deliverable.
