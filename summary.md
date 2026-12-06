# summary.md: Team 11, COMS 4995 Project 9

Project summary and current status (renamed from CLAUDE.md on Nov 27). Claude Code does not load this file automatically: tell a new session to read `summary.md` first.

## How to work with me
- This is my team's **first** fine-tuning project. The concepts and tools (GCP, NeMo, LoRA, Git) are new to us.
- **Explain why before how.** Say why a step is needed, then what it does, in plain language.
- **One small step at a time.** Wait for my output when a step runs on GCP.
- **Don't write large amounts of code at once.** Small pieces I can read and check.
- Prefer simple, reliable approaches over clever ones. We have **about one week** (results freeze Dec 4), not two.
- Never commit data, checkpoints, model weights, tokens or keys. Large files go to the shared Cloud Storage bucket.

## The project in one paragraph
COMS 4995 Foundation Model Engineering (Columbia, Prof. Riccardo Miotto), group project idea #9: **"Full fine-tuning vs. LoRA vs. QLoRA, and what is forgotten."** We fine-tune **Qwen3-0.6B** (thinking mode off) on **GSM8K** three ways and compare **learning** (GSM8K test accuracy), **forgetting** (MMLU accuracy change, scored by log-likelihood) and **cost** (peak GPU memory, training time, dollars). Training uses NVIDIA NeMo AutoModel's model class (`NeMoAutoModelForCausalLM`) with **our own training loop and tokenization** (not NeMo's YAML recipes) on one **NVIDIA L4 (24 GB)** on GCP.

## Motivation
"LoRA Without Regret" (Schulman / Thinking Machines, Sep 2025) reports that LoRA's optimal learning rate is about 10× full fine-tuning's, and that LoRA matches full fine-tuning on small-to-medium datasets that don't exceed its capacity (GSM8K, ~7K examples, likely qualifies). It did not measure forgetting, did not test QLoRA, and the smallest model it explicitly reports is about 1B. Biderman et al. 2024 (Llama-2-7B) found LoRA learns less and forgets less overall, but on math instruction tuning high-rank LoRA nearly closes the learning gap and forgets nearly as much as full FT. Their forgetting metric was HellaSwag/WinoGrande/ARC, not MMLU. We test all three methods on a sub-1B model, with per-method learning rates, and measure both learning and forgetting.

## Team (5 members; each has $100 GCP credits)
Candis Wu (cw3817), Nikolaj Kim (nkk2133), Kira Jackson (kj2719), Srinidhi Sathish (ss6340), Jiasong Liang (jl7650).
Workstreams (each person leads one; the team has assigned them, not tracked in the repo; name all leads in the slides/report, as the professor asked): data preparation, full fine-tuning, LoRA/QLoRA implementation, benchmark evaluation, resource measurement and analysis.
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
| Nov 22 | Fallback rule: if NeMo isn't working for all three methods by Tue Nov 24, switch to Hugging Face Trainer + PEFT + bitsandbytes. *(Superseded Nov 25.)* |
| Nov 25 | Use `NeMoAutoModelForCausalLM` with **our own training loop and our own `encode_training_row`**, not NeMo's YAML recipes. The pilot already works this way, and it avoids a tokenization mismatch |
| Nov 25 | LoRA and QLoRA target **all linear layers** (`*_proj`), not only q_proj/v_proj. "LoRA Without Regret" found attention-only LoRA underperforms even at matched parameter count (the MLP layers matter most); Biderman et al. also recommend "All" modules |
| Nov 25 | Grader takes the **first number on the last `Final answer:` line**, ignoring units. Also accepts markdown around the label (`**Final answer:** 18`) and the number on the next line if the label line is empty. A strict rule penalizes format, not math |
| Nov 25 | New NeMo gate: full FT, LoRA and QLoRA pilots must run on the L4 by **Fri Nov 27**, or we switch to HF + PEFT. The Colab LoRA pilot (T4, fp16) passed; real runs use bf16 on the L4 |
| Nov 25 | Extension: also score **MMLU by generation**, to separate format drift from real forgetting. Memory runs at Qwen3-1.7B (4B if time allows) |
| Nov 25 | New timeline (one week left): see Timeline below |
| Nov 25 | **Stretch goals only:** MMLU by generation and Qwen3-4B memory runs start only after the main runs finish (Dec 1). The core result doesn't need them |
| Nov 25 | **One training script**, `scripts/train.py --method full\|lora\|qlora`, run in `tmux` on the VM (not notebooks). One script guarantees identical shared settings |
| Nov 25 | **Precision rule (all methods):** trainable weights in fp32, frozen weights in bf16 (QLoRA: 4-bit NF4), compute in bf16 autocast. Pure-bf16 full FT would round away small updates at LR ~1e-5 and look like "learns less" |
| Nov 25 | **Environment:** the `26.02` container reportedly ships nemo-automodel 0.3.x + transformers 5.0.0, not the 0.7.0 + 5.18.0 the pilot passed with. Use the pilot's versions on the VM (a newer container with 0.7.x, or pip-install 0.7.0 + 5.18.0 in `26.02`). Confirm on the VM; `pytest` there proves data/template/mask match the Mac. *(Superseded: VM uses a uv venv from `requirements-gpu.txt`, no container; see docs/decisions.md)* |

## Professor's feedback (must be addressed in the final work)
1. Name who leads each of the five workstreams.
2. **Tune the learning rate per method.** LoRA usually needs ~10× higher; one shared LR compares tuning, not methods. Choose on the validation split.
3. Compute estimate was too high: one GSM8K epoch on ~0.5B takes about **≤1 hour on an L4**. Use the slack for **3 seeds** and the LR sweep.
4. **Save checkpoints** and plot **MMLU change vs. GSM8K gain** (learning-forgetting curve, as in Biderman et al. 2024).
5. **Score MMLU by log-likelihood** (lm-evaluation-harness) so format drift isn't counted as forgetting. **Evaluate QLoRA in its 4-bit training form** (base 4-bit + adapter, not merged to bf16).
6. QLoRA saves little memory at ~0.5B (tied embedding not quantized; activations dominate). Add a **memory-only run at ~1.5B (use Qwen3-1.7B)**, where full fine-tuning barely fits in 24 GB.
7. Define "close": e.g., **QLoRA within 2 points of LoRA, with the paired 95% CI on the difference inside ±2.** (With 1,319 test questions, the CI may be ~±2 wide; pool seeds, and report "inconclusive" if it doesn't fit.)

## Experiment plan
- Methods: full fine-tuning, LoRA, QLoRA (4-bit NF4 base with double quantization + fp32 LoRA adapters, bf16 compute). LoRA/QLoRA target all linear layers (`*_proj`).
- Training: `scripts/train.py --method full|lora|qlora`: `NeMoAutoModelForCausalLM` + our own loop + `encode_training_row` (loss on answer + `<|im_end|>` only). Trainable weights fp32, compute bf16 autocast. Same flags for all methods: `gradient_checkpointing_enable()` called by us, `use_liger_kernel=False`, `use_sdpa_patching=False`. Full FT = no `peft_config`; QLoRA = `peft_config` + `quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, ...)`.
- Keep identical across methods: model + revision, data files, max length **512**, batch size, gradient checkpointing, sequence packing on/off, epochs, checkpoint schedule. Only method-specific settings and the LR differ.
- LR sweep: 3 methods × ~3 LRs × 1 seed, selected on `validation.jsonl`. Centre the LoRA/QLoRA sweep near 10× the full-FT LR, but treat 10× as a starting point, not a rule (Biderman's best ratio was 5–10× and depends on rank and α scaling). State our α convention (pilot: rank 16, α = 32 = 2r). Keep batch size moderate and identical across methods: LoRA is less tolerant of large batches.
- Main runs: 3 methods × 3 seeds at the best LR, 1 epoch, 5 checkpoints (after 20/40/60/80/100% of the run; decisions.md Nov 26).
- Evaluate on test (`eval_all.py`): seed 0 at all 5 checkpoints (learning-forgetting curve), seeds 1–2 at the final checkpoint. GSM8K test (greedy, max_new_tokens 512) + MMLU (all 14,042 questions, 5-shot, log-likelihood, harness format, plain text for every model; verified against lm-evaluation-harness by Nikolaj, Nov 28).
- Baselines: untrained Qwen3-0.6B (bf16) for full FT/LoRA; untrained **4-bit** Qwen3-0.6B for QLoRA (separates quantization damage from training effects). The untrained model is also the prompting baseline every method must beat (Week 7).
- Statistics: paired bootstrap 95% CIs over test questions; 3 seeds pooled per question (rule fixed Nov 28 in decisions.md, before any test results).
- Memory-only runs at Qwen3-1.7B for all three methods (20 updates; full FT also in bf16 as a memory reference).
- Cost: training time/memory from `runs.csv`; a fixed inference benchmark (batch-1 latency, batched throughput) per method; deployment $/1M tokens, incl. multi-adapter serving (Week 7); predicted vs measured memory (Week 6).
- *Cut Nov 28:* MMLU by generation, Qwen3-4B, LoRA rank ablation (future work in the report).
- Rough budget: ~60 L4-hours (~$43 on-demand, less on Spot). Team cap $300 of $500.

## Known risks / checks
- **Tokenization consistency.** We tokenize ourselves (`encode_training_row`), so NeMo's chat-template handling is not used. Still check that `render_prompt(row) + completion + eos_token` is a prefix of `apply_chat_template(prompt + completion, enable_thinking=False)`, including Qwen3's empty `<think>\n\n</think>\n\n` block. A mismatch between training and evaluation format silently degrades quality.
- **Baseline format failures on GSM8K.** The relaxed grader accepts `Final answer: 18 eggs`. An untrained model may still write `\boxed{18}` with no label (graded by the last-number fallback). Count labeled/fallback/unparsed on the baseline and read ~20 non-labeled outputs, so "math gain" doesn't include "format gain".
- **Pilot precision differs from real runs.** The Colab pilot ran in fp16 on a T4; real runs use bf16 on the L4. Re-run the pilots on the L4.
- **Versions (resolved Nov 25).** GPU env = `requirements-gpu.txt` (exact lock from the VM; nemo-automodel 0.7.0, transformers 5.18.0, torch 2.15.0, bitsandbytes 0.50.2, triton 3.9.0). Triton 3.9 breaks NeMo 0.7.0's LoRA import until `scripts/patch_nemo_lora_kernel.py` is run. Verify any new GPU env with `scripts/check_gpu_env.py` + `pytest tests/`.
- QLoRA is often slower than LoRA; report time as well as memory.
- Possible GSM8K contamination in Qwen3 pretraining: mention as a limitation. ("LoRA Without Regret" avoided Qwen for some math RL experiments for this reason.)
- Set `MODEL_REVISION` to an exact commit before shared runs; pin all library versions; every GPU env is built from `requirements-gpu.txt`.

## Data (done)
`notebooks/01_data_prep.ipynb` (no GPU; runs on a Mac) writes `data/gsm8k_prepared/` (git-ignored). `notebooks/02_nemo_pilot.ipynb` (GPU) loads those files, checks their hashes against `manifest.json`, and runs the NeMo LoRA pilot. Both replaced `Project_Data_Setup.ipynb` on Nov 25. Note: one `train.jsonl` question contains a U+2028 character, so read JSONL line by line, not with `splitlines()`.
- GSM8K from `openai/grade-school-math` pinned at revision `3101c7d5072418e28b9008a6636bde82a006892c` (MIT).
- Calculator annotations `<<...>>` removed; final line `Final answer: <number>`. Prompt = instruction + question; test rows have no solution.
- Instruction: "Solve the math problem. Show your work and put the final answer on its own line as: Final answer: <number>."
- Splits (fixed SHA-256 ordering, seed 42, exact-duplicate check vs. test): `train.jsonl` 6,973 · `validation.jsonl` 500 · `pilot/train_32.jsonl` 32 · `pilot/validation_8.jsonl` 8 · `evaluation/test.jsonl` 1,319. `manifest.json` stores row counts + SHA-256 per file.
- Grader passes all 7,473 gold answers. Longest example 483 tokens (Qwen3 tokenizer) → limit **512**. Loss mask verified by decoding (only answer + `<|im_end|>` scored).
- Shared code in `src/team11/formatting.py` and `src/team11/grading.py`; both notebooks import it. `pytest tests/` passes (22 tests, incl. data hashes, grader rules, chat-template prefix check, loss mask). Mac setup: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .`. GPU env (VM): `requirements-gpu.txt` + `uv pip install -e . --no-deps` + the patch script (see VM recipe).

## GCP setup (done for my project; teammates repeat in their own)
- Project name `coms4995-fme` (each member uses their own project ID; never commit it), linked to the education billing account with the course credits. Region **us-central1**.
- Compute Engine API enabled. Quotas approved: `GPUS_ALL_REGIONS`=1, `NVIDIA_L4_GPUS`=1, `PREEMPTIBLE_NVIDIA_L4_GPUS`=1.
- Columbia org: VMs use **no external IP**. Cloud NAT gives outbound internet; SSH goes through the IAP tunnel. Created: firewall rule `allow-iap-ssh` (tcp:22 from 35.235.240.0/20), router `nat-router`, NAT `nat-config`. (CRF has a "Cloud NAT Configuration Instructions" doc; follow it if anything differs.)
- **Current VM (Nov 27): `team11-l4-2`**, Spot, us-central1-a, cloned from snapshot `team11-l4-snap` after an L4 stockout everywhere on-demand (see docs/decisions.md). Use `team11-l4-2` in every start/ssh/stop command. Old `team11-l4` is stopped; delete it (keep the snapshot) once the clone is confirmed. Previous VM notes:
- **VM `team11-l4` exists** (Nov 25): us-central1-a, g2-standard-4 + L4 (**switched from Spot to on-demand Nov 26**, $0.71/h, after 4 Spot reclaims; us-central1-a then had an L4 stockout; if it persists, move the disk to -b/-c via snapshot), image family `common-cu129-ubuntu-2204-nvidia-580`, 200 GB disk. **Stop it when not in use.** Budget alerts set (50/75/90% of $100, credits excluded, alerts only, no cap enforcement).
- VM has its own SSH key (`~/.ssh/id_ed25519`, added to Kira's GitHub as `team11-l4-vm`; delete it at project end). Repo cloned at `~/team11` on branch `kira-qlora` (renamed from `cleanup` Nov 25); venv at `~/venv`; run work inside `tmux attach -t main`.
- I use **Cloud Shell** (browser terminal in the console) for gcloud commands.

VM recipe (as used Nov 25; listing all images without `--filter` hangs, so filter server-side):
```bash
gcloud compute images list --project=deeplearning-platform-release --no-standard-images --filter="family~'^common-cu12.*ubuntu'" --format="value(family)" | sort -uV | tail -5
FAMILY=common-cu129-ubuntu-2204-nvidia-580

gcloud compute instances create team11-l4 --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --no-address --image-project=deeplearning-platform-release --image-family=$FAMILY \
  --boot-disk-size=200GB --metadata=install-nvidia-driver=True --scopes=cloud-platform
# if no capacity: try us-central1-b or -c

gcloud compute ssh team11-l4 --zone=us-central1-a --tunnel-through-iap
nvidia-smi
# no Docker on this image; Python env instead (repo is private: use an SSH key, never a password/token in chat)
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
git clone -b kira-qlora git@github.com:jess-liang322/team11.git && cd team11
uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements-gpu.txt && uv pip install -e . --no-deps
python scripts/patch_nemo_lora_kernel.py && python scripts/check_gpu_env.py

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
See the README's "Repo layout" and `docs/project_map.md` (which command produces which result). Analysis scripts written Nov 29: `compare_methods.py` (seed pooling + "close" test), `plot_results.py` (figures), `bench_inference.py`.

## Timeline (revised Nov 25)
- **Fri Nov 27:** VM up; full FT, LoRA and QLoRA pilots on the L4 (record step time + peak memory; confirm checkpoints reload, incl. 4-bit + adapter); baselines (GSM8K with parse-status counts; MMLU log-likelihood). **NeMo gate:** all three pilots run, or switch to HF + PEFT.
- **Sat Nov 28:** LR sweep, parallel across members' VMs.
- **Nov 29–Dec 1:** main runs, 3 methods × 3 seeds, with checkpoints.
- **Dec 1–3:** evaluate checkpoints (GSM8K, MMLU log-likelihood), 1.7B memory runs, stretch goals if time (MMLU by generation, 4B), learning-forgetting plot, bootstrap CIs, "close" test.
- **Dec 4:** freeze results.

## Immediate next tasks
1. ~~Split the notebook; relax the grader; add the chat-template prefix check; LoRA on all linear layers.~~ Done Nov 25.
2. ~~Move shared code into `src/team11/`; tests; `requirements.txt`.~~ Done Nov 25.
3. ~~README; commit + push; open PR.~~ PR #1 (`kira-qlora` → `main`) **merged by Nikolaj Nov 27**. PR #3 (`kira-lr-sweep`: sweeps, QLoRA results, analysis scripts, README) **merged Nov 30** as a merge commit, so the commits in runs.csv stay in `main`'s history. New work: branch from `main` (current: `kira-qlora-final`). PR #2 = Nikolaj's `add-grading`; its `\boxed` idea is merged into the shared grader; confirm it's closed. README reproduction commands still TODO.
4. Workstream leads: the team has assigned them; don't track roles in docs/decisions.md.
5. ~~VM: create, environment, checks, pytest.~~ Done Nov 25. Still to do: the shared bucket; upload `gsm8k_prepared/`.
6. ~~`scripts/train.py`; pilots for all three on the L4.~~ Done Nov 26: NeMo gate passed.
7. ~~Scripts: GSM8K eval, MMLU (log-likelihood, harness format, own scorer), paired bootstrap, run logging.~~ Done Nov 26: `eval_gsm8k.py`, `eval_mmlu.py`, `regrade_gsm8k.py`, `sweep.py`, `team11.stats`, `team11.runlog` (every finished run appends to `results/runs.csv`; add rows only from the VM). GSM8K test baselines done: bf16 56.5%, 4-bit 41.5% (paired +15.0 [12.3, 17.7]).
8. ~~LoRA + QLoRA LR sweeps~~ Done Nov 27 on `team11-l4-2` (validation, n=500, seed 0): LoRA 1e-4 50.8% · **2e-4 53.8%** · 4e-4 52.0%; QLoRA 1e-4 48.4% · **2e-4 53.4%** · 4e-4 51.0%. Best = 2e-4 for both (20× full FT's 1e-5, or 10× if full FT's sweep picks 2e-5; CIs overlap heavily, say so). Committed Nov 28 (`a7eb10c`); chosen LR recorded in docs/decisions.md.
9. **Nov 28 (Kira), in order:** ~~commit sweep results~~ (done); GSM8K **validation** baselines bf16 + 4-bit (running; the existing 4-bit validation file was a 50-question `--limit` check and gets overwritten) to see whether fine-tuning helps at all; **confirm who owns full FT and get its LR sweep started today** (e.g. 5e-6, 1e-5, 2e-5, same commit and `requirements-gpu.txt`); 1.7B memory runs (4 commands in docs/project_map.md); MMLU baselines; then seeds 1–2 at 2e-4. Auto-shutdown watcher: use `pgrep -f "python scripts/sweep[.]py"` (the Nov 27 version matched its own command line and never fired). ~~After the clone is confirmed: delete old `team11-l4` VM + disk, keep the snapshot.~~ Done Nov 29 (snapshots `team11-l4-snap` + `team11-l4-final` kept).
10. **Nov 29 (Kira), done:** QLoRA test eval (seed 0 at 5 checkpoints, seeds 1–2 final; pooled GSM8K 45.1%, +3.4 [+0.8, +6.1] vs 4-bit (after the Nov 29 grader fix), −11.3 vs bf16; MMLU −1.1 [−1.8, −0.4]); inference benchmark (bf16/LoRA/QLoRA); 1.7B memory runs (QLoRA 4.65 GB, LoRA 6.74 GB, full bf16 17.23 GB, full fp32 OOM); plotting + comparison scripts; QLoRA hand check (docs/hand_check.md). Billing (Nov 29, Kira's account): $12.82 for Nov 1–29, all covered by credits; jobs in runs.csv = $2.04. Backup (Nov 29): `gs://team11-fm-project/backups/qlora_backup_nov29.tgz` (545 MB; `results/` incl. all per-question answer files + the 15 QLoRA checkpoints; sha256 `4b90ab78…be966a`). Restore: `gcloud storage cp` it, then `tar xzf` in the repo root. Lesson: the 1.7B model must be fully downloaded first (`snapshot_download`), NeMo loads it with `local_files_only=True`.
11. **Before Dec 4 freeze (status Nov 30):** **LoRA: done Nov 30 (Candis).** Seeds 0–2 at 2e-4 retrained on Candis's VM (Kira's sweep checkpoints stayed on `team11-l4-2`), `eval_all.py --method lora --lr 2e-4` complete: `results/main_lora.csv`; pooled GSM8K 48.3%, −8.2 [−10.7, −5.6] vs bf16; MMLU −1.5 [−2.2, −0.9] (decisions.md, Nov 30). LoRA per-question answer files uploaded to `gs://team11-fm-project/backups/lora_nov30/`. **QLoRA-vs-LoRA close test done Nov 30 (Candis): inconclusive on both** (GSM8K −3.2 [−4.7, −1.7], MMLU −2.2 [−2.8, −1.7]; `results/comparison.csv`, decisions.md Nov 30). **Full FT: done Dec 1 (Jiasong).** Sweep 5e-6/1e-5/2e-5 → **1e-5** (validation 53.8 / 55.0 / 53.8%), seeds 1–2, `eval_all.py --method full --lr 1e-5`: `results/main_full.csv`; pooled GSM8K 49.3%, −7.2 [−9.6, −4.7] vs bf16; MMLU −0.5 [−1.1, +0.1]. Evaluated with fp32 weights: the eval OOM is fixed by storing KV-cache keys in bf16 (identical answers), replacing the bf16 weight cast (decisions.md, Dec 1). Write-up: `docs/full_ft.md`. Per-question answer files not yet in the bucket. Kira, Nov 30 VM session, done: `bench_inference.py` ×3 with 5 repeats (agrees with Nov 29 within 0.5%, spread ±0.3%); cut-off answers classified (fine-tuned: mostly loops; untrained 4-bit: 19/23 real reasoning cut short); `compare_methods.py` rerun under the final-step checks, comparison.csv unchanged. 2,048-token check done (`results/gsm8k_tokens2048/`, backup `gs://team11-fm-project/backups/gsm8k_tokens2048_nov30/`): limit effect ≤ 0.23 points, gain +4.2 → +5.0; found batch-size noise in greedy decoding (decisions.md, Nov 30). **QLoRA workstream complete** (close test done, see above); after full FT: `compare_methods.py --lr full=<lr>` + `plot_results.py`; hand-check LoRA and full FT (docs/hand_check.md); every member exports their GCP billing total (total credits spent); copy final checkpoints off the VM disk.
12. **Status Dec 6 (Kira):** answer-limit check redone at the same batch size (batch 32 for both limits): limit effect ±0.08 points, answers that ended before 512 tokens identical; QLoRA gain vs 4-bit +5.2 → +5.0 (branch `kira-token-limit-b32`, decisions.md Dec 6). Hand checks done for all three methods, grader 20/20 each (`docs/hand_check.md`; branches `kira-lora-hand-check`, `kira-full-ft-results`). **Three-way close test done** with every method's answer files on the laptop: LoRA − full FT GSM8K −1.0 [−2.3, +0.2] inconclusive, MMLU −1.0 [−1.4, −0.6] close; QLoRA − full FT not close on both (−4.2, −3.2); figures regenerated, cost figure labels full FT as on-demand ($0.71/h). Numbers re-derived with independent bootstrap code: same estimates and verdicts. Slides (Claude artifact deck) updated to match. **Still open:** merge the three branches; team billing total on the cost slide; leads, speakers and AI-use disclosure on the team slide; full FT answer files to the bucket; report sections (due Dec 18); cleanup of VMs, disks, snapshots and the VM's GitHub key.
12. **Report/slides must include:** workstream leads by name (professor point 1); a "changes from the abstract" paragraph (Qwen2.5-0.5B-Instruct → Qwen3-0.6B, 1 run → 3 seeds + LR sweep, NeMo, no rank ablation; all TA-approved); contribution statement; AI-use disclosure; contamination note (Qwen3 pretraining may include GSM8K; our splits have an exact-duplicate check only).

## Key references
- Hu et al. 2021, LoRA · Dettmers et al. 2023, QLoRA · Biderman et al. 2024, *LoRA Learns Less and Forgets Less* (TMLR) · Thinking Machines 2025, *LoRA Without Regret*
- Qwen3-0.6B / Qwen3-1.7B model cards (Apache 2.0) · GSM8K (MIT) · MMLU (MIT)
- NeMo AutoModel docs: https://docs.nvidia.com/nemo/automodel/latest
- Columbia CRF cloud page: https://www.cs.columbia.edu/crf/cloud-cs/
