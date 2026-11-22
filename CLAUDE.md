# CLAUDE.md: Team 11, COMS 4995 Project 9

Context for Claude Code. Put this file in the repo root (`team11/CLAUDE.md`).

## How to work with me
- This is my team's **first** fine-tuning project. The concepts and tools (GCP, NeMo, LoRA, Git) are new to us.
- Explain what each step does and why, in plain language, before or while doing it. Go one step at a time and wait for my output when a step runs on GCP.
- Prefer simple, reliable approaches over clever ones. We have two weeks.
- Never commit data, checkpoints, model weights, tokens or keys. Large files go to the shared Cloud Storage bucket.

## The project in one paragraph
COMS 4995 Foundation Model Engineering (Columbia, Prof. Riccardo Miotto), group project idea #9: **"Full fine-tuning vs. LoRA vs. QLoRA, and what is forgotten."** We fine-tune **Qwen3-0.6B** (thinking mode off) on **GSM8K** three ways and compare **learning** (GSM8K test accuracy), **forgetting** (MMLU accuracy change, scored by log-likelihood) and **cost** (peak GPU memory, training time, dollars). Training uses **NVIDIA NeMo AutoModel** on one **NVIDIA L4 (24 GB)** on GCP.

## Team (5 members; each has $100 GCP credits)
Candis Wu (cw3817), Nikolaj Kim (nkk2133), Kira Jackson (kj2719), Srinidhi Sathish (ss6340), Jiasong Liang (jl7650).
Workstreams (each person leads one; **names not yet assigned**, which the professor asked for): data preparation, full fine-tuning, LoRA/QLoRA implementation, benchmark evaluation, resource measurement and analysis.
TA: Prabakaran Chandran.

## Deadlines
- Results freeze: **Dec 4** (team target)
- Slides: Dec 5–6 · practice Dec 7–8 · **slides due Dec 8, 11:59 PM ET**
- **Presentation Dec 9** (in class, 10 min + 3 min Q&A, every member speaks)
- **Report (NeurIPS template, 6–8 pages) + code due Dec 18**
- No late days on any project deliverable.

## Course requirements that shape the work
- Report must include: motivation, implementation, **compute and cost analysis** (training time, inference latency/throughput, peak memory, credits spent, deployment cost estimate), and **evaluation methodology** (why these metrics, what they miss, variance).
- "A clean negative result with a sound evaluation earns more credit than an impressive number nobody can trust."
- Repo needs a README with setup steps and the commands that reproduce each main table/figure, noting which need a GPU.
- Log GPU type, wall-clock time, peak memory and dollars for every run kept (`results/runs.csv`).
- AI-use disclosure is required in each deliverable.

## Decisions so far (also in docs/decisions.md)
| Date | Decision |
|---|---|
| Nov 6 | Abstract submitted (original plan: Qwen2.5-0.5B-Instruct, GSM8K, MMLU, one run per method) |
| Nov 16 | Professor feedback adopted (see below). Model switched to **Qwen3-0.6B**, thinking off |
| Nov 19 | TA checkpoint meeting: suggested newer models, a domain dataset (e.g., MedCalc-Bench), NeMo, GitHub + Hugging Face orgs, a GCS bucket |
| Nov 20 | Team emailed the TA: Qwen3-0.6B + **NeMo AutoModel** + **keep GSM8K** (MedCalc-Bench and MedMCQA were considered and rejected for timeline/experience). **TA replied "Good for me!"** Scope is locked. |
| Nov 22 | Fallback rule: if NeMo isn't working for all three methods by **Tue Nov 24**, switch to Hugging Face Trainer + PEFT + bitsandbytes |

## Professor's feedback (must be addressed in the final work)
1. Name who leads each of the five workstreams.
2. **Tune the learning rate per method.** LoRA usually needs ~10× higher; one shared LR compares tuning, not methods. Choose on the validation split.
3. Compute estimate was too high: one GSM8K epoch on ~0.5B takes about **≤1 hour on an L4**. Use the slack for **3 seeds** and the LR sweep.
4. **Save checkpoints** and plot **MMLU change vs. GSM8K gain** (learning-forgetting curve, as in Biderman et al. 2024).
5. **Score MMLU by log-likelihood** (lm-evaluation-harness) so format drift isn't counted as forgetting. **Evaluate QLoRA in its 4-bit training form** (base 4-bit + adapter, not merged to bf16).
6. QLoRA saves little memory at ~0.5B (tied embedding not quantized; activations dominate). Add a **memory-only run at ~1.5B (use Qwen3-1.7B)**, where full fine-tuning barely fits in 24 GB.
7. Define "close": e.g., **QLoRA within 2 points of LoRA, with the paired 95% CI on the difference inside ±2.** (With 1,319 test questions, the CI may be ~±2 wide; pool seeds, and report "inconclusive" if it doesn't fit.)

## Experiment plan
- Methods: full fine-tuning, LoRA, QLoRA (4-bit NF4 base + bf16 LoRA adapters).
- Keep identical across methods: model + revision, data files, max length **512**, batch size, gradient checkpointing, sequence packing on/off, epochs, checkpoint schedule. Only method-specific settings and the LR differ.
- LR sweep: 3 methods × ~3 LRs × 1 seed, selected on `validation.jsonl`.
- Main runs: 3 methods × 3 seeds at the best LR, checkpoints at e.g. ¼, ½, 1, 2 epochs.
- Evaluate every checkpoint: GSM8K test (greedy decoding, max_new_tokens ~512) + MMLU (log-likelihood; use the same chat-template setting for all models).
- Baselines: untrained Qwen3-0.6B (bf16) for full FT/LoRA; untrained **4-bit** Qwen3-0.6B for QLoRA (separates quantization damage from training effects).
- Statistics: paired bootstrap 95% CIs on accuracy differences across test questions.
- Memory-only runs at Qwen3-1.7B for all three methods (short runs, record peak memory + step time).
- Rough budget: ~60 L4-hours (~$43 on-demand, less on Spot). Team cap $300 of $500.

## Known risks / checks
- **Tokenization mismatch with NeMo (most important check this week).** NeMo applies the chat template itself (`answer_only_loss_mask: true` + `start_of_turn_token`). Its tokens/labels must match `src/team11/formatting.py::encode_training_row` for the same examples, including Qwen3's empty `<think>\n\n</think>\n\n` block in the prompt when thinking is off. Mismatch causes silent quality degradation.
- **Baseline format failures on GSM8K.** The untrained model may write `Final answer: 18 eggs` or `\boxed{18}`, which the strict grader marks unparsed. Count labeled/fallback/unparsed on the baseline, read ~20 unparsed outputs, and consider a lenient mode or reporting strict + lenient. Otherwise "math gain" includes "format gain".
- QLoRA is often slower than LoRA; report time as well as memory.
- Possible GSM8K contamination in Qwen3 pretraining: mention as a limitation.
- Set `MODEL_REVISION` to an exact commit before shared runs; pin all library versions; everyone uses NeMo container `nvcr.io/nvidia/nemo-automodel:26.02`.

## Data (done)
`Project_Data_Setup.ipynb` in the repo root (runs in Colab, no GPU):
- GSM8K from `openai/grade-school-math` pinned at revision `3101c7d5072418e28b9008a6636bde82a006892c` (MIT).
- Calculator annotations `<<...>>` removed; final line `Final answer: <number>`. Prompt = instruction + question; test rows have no solution.
- Instruction: "Solve the math problem. Show your work and put the final answer on its own line as: Final answer: <number>."
- Splits (fixed SHA-256 ordering, seed 42, exact-duplicate check vs. test): `train.jsonl` 6,973 · `validation.jsonl` 500 · `pilot/train_32.jsonl` 32 · `pilot/validation_8.jsonl` 8 · `evaluation/test.jsonl` 1,319. `manifest.json` stores row counts + SHA-256 per file.
- Grader passes all 7,473 gold answers. Longest example 483 tokens (Qwen3 tokenizer) → limit **512**. Loss mask verified by decoding (only answer + `<|im_end|>` scored).
- Shared code extracted to `src/team11/formatting.py` and `src/team11/grading.py`; `pytest tests/` passes (4 tests).

## GCP setup (done for my project; teammates repeat in their own)
- Project name `coms4995-fme` (each member uses their own project ID; never commit it), linked to the education billing account with the course credits. Region **us-central1**.
- Compute Engine API enabled. Quotas approved: `GPUS_ALL_REGIONS`=1, `NVIDIA_L4_GPUS`=1, `PREEMPTIBLE_NVIDIA_L4_GPUS`=1.
- Columbia org: VMs use **no external IP**. Cloud NAT gives outbound internet; SSH goes through the IAP tunnel. Created: firewall rule `allow-iap-ssh` (tcp:22 from 35.235.240.0/20), router `nat-router`, NAT `nat-config`. (CRF has a "Cloud NAT Configuration Instructions" doc; follow it if anything differs.)
- **No VM exists yet** (to save credits). Budget alerts: to set at 50/75/90% of $100, with credits **excluded** in the budget scope so alerts track real usage.
- I use **Cloud Shell** (browser terminal in the console) for gcloud commands.

VM recipe (when ready):
```bash
FAMILY=$(gcloud compute images list --project=deeplearning-platform-release --no-standard-images --format="value(family)" | grep -E "^common-cu1" | grep -i ubuntu | sort -V | tail -1); echo "Using: $FAMILY"

gcloud compute instances create team11-l4 --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --no-address --image-project=deeplearning-platform-release --image-family=$FAMILY \
  --boot-disk-size=200GB --metadata=install-nvidia-driver=True --scopes=cloud-platform
# if no capacity: try us-central1-b or -c

gcloud compute ssh team11-l4 --zone=us-central1-a --tunnel-through-iap
nvidia-smi
docker pull nvcr.io/nvidia/nemo-automodel:26.02
docker run --rm --gpus all nvcr.io/nvidia/nemo-automodel:26.02 nvidia-smi

# always when done:
gcloud compute instances stop team11-l4 --zone=us-central1-a
```
Use `tmux` on the VM so jobs survive disconnects. Save checkpoints to the bucket at least every 30 min (Spot VMs can be reclaimed).

## Team sharing model
- **Code + small results:** GitHub repo `github.com/jess-liang322/team11` (teammates added as collaborators).
- **Compute:** each member runs assigned experiments in their own GCP project (credits are per student and can't be pooled). Suggested split: full FT / LoRA / QLoRA / evaluation / NeMo pilot + 1.7B memory runs.
- **Data + checkpoints:** one shared bucket in us-central1 (not created yet; planned name e.g. `gs://team11-fm-project`), access granted via `roles/storage.objectAdmin`.
- Spending tracked in `results/runs.csv` (one row per run).

## Repo layout
```
CLAUDE.md          this file
README.md          overview, setup, (TODO) reproduction commands
.gitignore         excludes data/, checkpoints/, weights, .env, venvs
requirements.txt   local/eval env; training runs in the NeMo container
Project_Data_Setup.ipynb   GSM8K data preparation (Colab)
src/team11/        formatting.py, grading.py (shared by all scripts)
configs/           TODO: full.yaml, lora.yaml, qlora.yaml (matched settings)
scripts/           TODO: train, GSM8K eval, MMLU eval, memory measurement, bootstrap
results/runs.csv   per-run log
docs/decisions.md  decision log (TA reviews decision history)
tests/             test_grading.py
```

## Timeline
- **Nov 22–24:** NeMo running on an L4; tokenization match check; 32-example pilot for all 3 methods (record step time + peak memory); confirm checkpoints load for eval (incl. 4-bit + adapter); baselines (GSM8K with parse-status counts; MMLU log-likelihood).
- **Tue Nov 24 evening:** framework gate (NeMo or fall back to HF + PEFT).
- **Nov 25–27:** LR sweep, parallel across members' VMs (Thanksgiving Nov 26).
- **Nov 28–Dec 1:** main runs, 3 methods × 3 seeds, with checkpoints.
- **Dec 1–3:** evaluate checkpoints, 1.7B memory runs, learning-forgetting plot, bootstrap CIs, "close" test.
- **Dec 4:** freeze results.

## Immediate next tasks
1. Push the starter structure + data notebook to GitHub; invite teammates.
2. Create the shared bucket; upload `gsm8k_prepared/`; verify hashes vs. `manifest.json`.
3. Write the **tokenization match check** (NeMo's tokenized batch vs. `encode_training_row`); runs without a GPU.
4. Draft NeMo configs `configs/full.yaml`, `lora.yaml`, `qlora.yaml` with identical shared settings. Check the NeMo AutoModel docs for the exact config schema rather than guessing.
5. Scripts: GSM8K eval (greedy, uses `grading.py`, logs parse status), MMLU via lm-evaluation-harness, peak-memory logging, paired bootstrap.
6. Fill in workstream leads in README and docs/decisions.md.

## Key references
- Hu et al. 2021, LoRA · Dettmers et al. 2023, QLoRA · Biderman et al. 2024, *LoRA Learns Less and Forgets Less* (TMLR)
- Qwen3-0.6B / Qwen3-1.7B model cards (Apache 2.0) · GSM8K (MIT) · MMLU (MIT)
- NeMo AutoModel docs: https://docs.nvidia.com/nemo/automodel/latest
- Columbia CRF cloud page: https://www.cs.columbia.edu/crf/cloud-cs/
