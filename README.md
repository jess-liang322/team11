# team11: Full Fine-Tuning vs. LoRA vs. QLoRA, and What Is Forgotten

COMS 4995 Foundation Model Engineering (Columbia, Prof. Riccardo Miotto), group project idea #9.

We fine-tune **Qwen3-0.6B** (thinking mode off) on **GSM8K** three ways (full fine-tuning, LoRA and QLoRA) and compare:

| Axis | Measure |
|---|---|
| **Learning** | GSM8K test accuracy (1,319 questions, greedy decoding) |
| **Forgetting** | Change in MMLU accuracy, scored by log-likelihood (lm-evaluation-harness) |
| **Cost** | Peak GPU memory, training time, inference latency/throughput, dollars spent |

Training uses **NVIDIA NeMo AutoModel** on a single **NVIDIA L4 (24 GB)** on Google Cloud.

## Team

| Member | UNI | Workstream lead |
|---|---|---|
| Candis Wu | cw3817 | TBD |
| Nikolaj Kim | nkk2133 | TBD |
| Kira Jackson | kj2719 | TBD |
| Srinidhi Sathish | ss6340 | TBD |
| Jiasong Liang | jl7650 | TBD |

Workstreams: data preparation · full fine-tuning · LoRA/QLoRA implementation · benchmark evaluation · resource measurement and analysis.

TA: Prabakaran Chandran.

## Experiment design

**Methods**
- Full fine-tuning (bf16)
- LoRA (bf16 base + LoRA adapters)
- QLoRA (4-bit NF4 base + bf16 LoRA adapters), **evaluated in its 4-bit training form**, not merged to bf16

**Held identical across methods:** model and revision, data files, max length 512, batch size, gradient checkpointing, sequence packing setting, epochs, checkpoint schedule. Only the method-specific settings and the learning rate differ.

**Runs**
1. **LR sweep:** 3 methods × ~3 learning rates × 1 seed, selected on `validation.jsonl`. Each method gets its own LR; LoRA typically needs ~10× higher than full fine-tuning.
2. **Main runs:** 3 methods × 3 seeds at the best LR, with checkpoints at about ¼, ½, 1 and 2 epochs.
3. **Memory-only runs at Qwen3-1.7B** for all three methods (short runs recording peak memory and step time). At 0.6B, QLoRA saves little memory because activations dominate and the tied embedding isn't quantized.

**Evaluation (every checkpoint)**
- GSM8K test: greedy decoding, max_new_tokens ≈ 512, strict grader on the `Final answer:` line. We log parse status (labeled / fallback / unparsed).
- MMLU: log-likelihood scoring, so changes in answer format aren't counted as forgetting. All models use the same chat-template setting.

**Baselines:** untrained Qwen3-0.6B in bf16 (for full FT and LoRA) and untrained **4-bit** Qwen3-0.6B (for QLoRA, to separate quantization damage from training effects).

**Statistics**
- Paired bootstrap 95% CIs on accuracy differences across test questions; seeds are pooled.
- "Close" means QLoRA is within 2 points of LoRA, with the paired 95% CI on the difference inside ±2. Otherwise we report the result as inconclusive.

**Main figure:** learning-forgetting curve, MMLU change vs. GSM8K gain across checkpoints (following Biderman et al. 2024).

## Data

GSM8K from [`openai/grade-school-math`](https://github.com/openai/grade-school-math), pinned at revision `3101c7d5072418e28b9008a6636bde82a006892c` (MIT license).

Prepared by [Project_Data_Setup.ipynb](Project_Data_Setup.ipynb), which runs in Google Colab with no GPU:
- Removes calculator annotations (`<<...>>`). Each answer ends with `Final answer: <number>`.
- Instruction: *"Solve the math problem. Show your work and put the final answer on its own line as: Final answer: \<number\>."*
- Splits use a fixed SHA-256 ordering (seed 42) and an exact-duplicate check against the test set:

| File | Rows |
|---|---|
| `train.jsonl` | 6,973 |
| `validation.jsonl` | 500 |
| `pilot/train_32.jsonl` | 32 |
| `pilot/validation_8.jsonl` | 8 |
| `evaluation/test.jsonl` | 1,319 (no solutions) |

- `manifest.json` records the row count and SHA-256 hash of every file, so teammates can confirm they're using identical splits.
- Checks: the grader parses all 7,473 gold answers. The longest example is 483 Qwen3 tokens, so the max length is set to 512. The loss mask was verified by decoding: only the answer and `<|im_end|>` are scored.

Data files are **not** committed to Git. They go in the shared Cloud Storage bucket (planned: `gs://team11-fm-project`).

## Setup

### 1. Get the code
```bash
git clone https://github.com/jess-liang322/team11.git
cd team11
```

### 2. Prepare the data (no GPU)
Open `Project_Data_Setup.ipynb` in Google Colab and run all cells. It downloads a ZIP of the prepared splits plus `manifest.json`. Upload it to the shared bucket and check the hashes against the manifest.

### 3. GCP (each member, in their own project)
Credits are per student and can't be pooled, so each member runs their assigned experiments in their own GCP project.
- Region `us-central1`. Enable the Compute Engine API. Request quota for `GPUS_ALL_REGIONS`=1, `NVIDIA_L4_GPUS`=1 and `PREEMPTIBLE_NVIDIA_L4_GPUS`=1.
- Columbia's org policy blocks external IPs on VMs. Set up a firewall rule allowing IAP SSH (tcp:22 from `35.235.240.0/20`), a Cloud Router and Cloud NAT for outbound internet. See the CRF "Cloud NAT Configuration Instructions" and https://www.cs.columbia.edu/crf/cloud-cs/.
- Set budget alerts at 50/75/90% of $100, with credits **excluded** from the budget scope so alerts track real usage.

Create and connect to an L4 Spot VM (run in Cloud Shell):
```bash
FAMILY=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
  --format="value(family)" | grep -E "^common-cu1" | grep -i ubuntu | sort -V | tail -1); echo "Using: $FAMILY"

gcloud compute instances create team11-l4 --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --no-address --image-project=deeplearning-platform-release --image-family=$FAMILY \
  --boot-disk-size=200GB --metadata=install-nvidia-driver=True --scopes=cloud-platform
# If there's no capacity, try us-central1-b or us-central1-c.

gcloud compute ssh team11-l4 --zone=us-central1-a --tunnel-through-iap
nvidia-smi
docker pull nvcr.io/nvidia/nemo-automodel:26.02
docker run --rm --gpus all nvcr.io/nvidia/nemo-automodel:26.02 nvidia-smi
```

**Always stop the VM when you're done:**
```bash
gcloud compute instances stop team11-l4 --zone=us-central1-a
```

Use `tmux` on the VM so jobs survive disconnects. Spot VMs can be reclaimed, so save checkpoints to the bucket at least every 30 minutes.

### 4. Software versions
Everyone trains inside the NeMo container `nvcr.io/nvidia/nemo-automodel:26.02`. Pin all library versions, and set `MODEL_REVISION` to an exact Qwen3 commit before shared runs.

## Reproducing results

> TODO: fill in as scripts are added. Mark which commands need a GPU.

| Output | Command | GPU? |
|---|---|---|
| Prepared GSM8K splits | `Project_Data_Setup.ipynb` (Colab) | No |
| Tokenization match check | TODO | No |
| Training (full / LoRA / QLoRA) | TODO (`configs/full.yaml`, `lora.yaml`, `qlora.yaml`) | Yes (L4) |
| GSM8K evaluation | TODO | Yes |
| MMLU evaluation (log-likelihood) | TODO | Yes |
| Peak memory / 1.7B memory runs | TODO | Yes |
| Bootstrap CIs and learning-forgetting plot | TODO | No |

Every kept run is logged in `results/runs.csv` with GPU type, wall-clock time, peak memory and dollars spent.

## Planned repo layout
```
README.md          this file
Project_Data_Setup.ipynb   GSM8K preparation (Colab)
src/team11/        formatting.py, grading.py (shared by all scripts)
configs/           full.yaml, lora.yaml, qlora.yaml (matched settings)
scripts/           train, GSM8K eval, MMLU eval, memory measurement, bootstrap
results/runs.csv   per-run log
docs/decisions.md  decision log
tests/             test_grading.py
```
Never commit data, checkpoints, model weights, tokens or keys.

## Known risks and checks
- **Tokenization mismatch with NeMo.** NeMo applies the chat template itself (`answer_only_loss_mask: true` with `start_of_turn_token`). Its tokens and labels must match our own formatting for the same examples, including Qwen3's empty `<think>\n\n</think>\n\n` block when thinking is off. A mismatch silently degrades quality.
- **Baseline format failures on GSM8K.** The untrained model may write `\boxed{18}` or `Final answer: 18 eggs`, which the strict grader marks as unparsed. We'll count parse statuses on the baseline, read about 20 unparsed outputs, and may report both strict and lenient scores so that "math gain" doesn't include "format gain".
- QLoRA is often slower than LoRA, so we report time as well as memory.
- Qwen3 may have seen GSM8K during pretraining (possible contamination). We'll note this as a limitation.
- **Framework fallback:** if NeMo isn't working for all three methods by **Tue Nov 24**, we switch to Hugging Face Trainer + PEFT + bitsandbytes.

## Decision log

| Date | Decision |
|---|---|
| Nov 6 | Abstract submitted (original plan: Qwen2.5-0.5B-Instruct, GSM8K, MMLU, one run per method) |
| Nov 16 | Adopted professor feedback: per-method LR tuning, 3 seeds, checkpoints and a learning-forgetting plot, MMLU by log-likelihood, QLoRA evaluated in 4-bit, 1.7B memory runs, a definition of "close". Model switched to Qwen3-0.6B, thinking off |
| Nov 19 | TA checkpoint: suggested newer models, a domain dataset, NeMo, GitHub + Hugging Face orgs, a GCS bucket |
| Nov 20 | Chose Qwen3-0.6B + NeMo AutoModel and kept GSM8K (MedCalc-Bench and MedMCQA rejected because of the timeline and our experience). TA approved; scope is locked |
| Nov 22 | Fallback rule set: switch to HF + PEFT if NeMo isn't working for all three methods by Nov 24 |

## Timeline

| Dates | Work |
|---|---|
| Nov 22–24 | NeMo running on an L4; tokenization match check; 32-example pilot for all 3 methods; confirm checkpoints load for eval (including 4-bit + adapter); baselines |
| Nov 24 (evening) | Framework decision: NeMo or fallback |
| Nov 25–27 | LR sweep in parallel across members' VMs |
| Nov 28–Dec 1 | Main runs: 3 methods × 3 seeds, with checkpoints |
| Dec 1–3 | Evaluate checkpoints, 1.7B memory runs, learning-forgetting plot, bootstrap CIs |
| **Dec 4** | Results freeze |
| **Dec 8, 11:59 PM ET** | Slides due |
| **Dec 9** | In-class presentation (10 min + 3 min Q&A, every member speaks) |
| **Dec 18** | Report (NeurIPS template, 6–8 pages) + code due |

There are no late days on any deliverable.

**Compute budget:** about 60 L4-hours (~$43 on-demand, less on Spot). Team cap: $300 of $500 total credits.

## References
- Hu et al. 2021, *LoRA: Low-Rank Adaptation of Large Language Models*
- Dettmers et al. 2023, *QLoRA: Efficient Finetuning of Quantized LLMs*
- Biderman et al. 2024, *LoRA Learns Less and Forgets Less* (TMLR)
- Qwen3-0.6B / Qwen3-1.7B model cards (Apache 2.0) · GSM8K (MIT) · MMLU (MIT)
- NeMo AutoModel docs: https://docs.nvidia.com/nemo/automodel/latest

## AI-use disclosure
We used Claude (Anthropic) to help draft documentation and code in this repository. A full disclosure will be included in each deliverable.
