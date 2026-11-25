# Decision log

Team 11, COMS 4995 Project 9: Full fine-tuning vs. LoRA vs. QLoRA, and what is forgotten.

Newest decisions are at the bottom. When a decision replaces an earlier one, the earlier row is marked *superseded*.

| Date | Decision | Reason |
|---|---|---|
| Nov 6 | Abstract submitted: Qwen2.5-0.5B-Instruct, GSM8K, MMLU, one run per method | Original plan |
| Nov 16 | Adopted professor feedback: per-method LR tuning, 3 seeds, checkpoints + learning-forgetting plot, MMLU by log-likelihood, QLoRA evaluated in 4-bit, 1.7B memory runs, a definition of "close". Switched to Qwen3-0.6B, thinking off | Professor's feedback on the abstract |
| Nov 19 | TA checkpoint: suggested newer models, a domain dataset (e.g., MedCalc-Bench), NeMo, GitHub + Hugging Face orgs, a GCS bucket | TA meeting |
| Nov 20 | Qwen3-0.6B + NeMo AutoModel, keep GSM8K (MedCalc-Bench and MedMCQA rejected). TA approved; scope locked | Timeline and team experience |
| Nov 22 | Fallback: switch to HF Trainer + PEFT + bitsandbytes if NeMo isn't working for all three methods by Tue Nov 24. *Superseded Nov 25* | Limit time lost to framework problems |
| Nov 25 | Use NeMo's model class (`NeMoAutoModelForCausalLM`) with our own training loop and our own `encode_training_row`, not NeMo's YAML recipes | The pilot already works this way, and it avoids a tokenization mismatch between NeMo's chat-template handling and ours |
| Nov 25 | LoRA and QLoRA target all linear layers (`*_proj`), not only `q_proj`/`v_proj` | "LoRA Without Regret" (Thinking Machines, 2025) found attention-only LoRA underperforms MLP-only LoRA even at matched parameter count; Biderman et al. 2024 also recommend targeting all modules |
| Nov 25 | The grader takes the first number on the last `Final answer:` line, ignoring units (e.g., `Final answer: 18 dollars` → 18). It also accepts markdown around the label (`**Final answer:** 18`) and a number on the next line when the label line is empty | A strict rule penalizes format, not math. Tested Nov 25: all 7,473 gold answers still pass; small models often use bold labels |
| Nov 25 | New NeMo gate: full FT, LoRA and QLoRA pilots must run on the L4 by Fri Nov 27, or we switch to HF + PEFT | The Colab LoRA pilot (T4, fp16) passed, but real runs use bf16 on the L4 and the other two methods are untested |
| Nov 25 | Extension: also score MMLU by generation. Memory runs at Qwen3-1.7B (Qwen3-4B if time allows). *MMLU by generation and the 4B runs were made stretch goals later the same day (see below); the 1.7B runs stay core* | Comparing log-likelihood and generation scores separates format drift from real forgetting |
| Nov 25 | Motivation: "LoRA Without Regret" reports LoRA's optimal LR is about 10× full FT's and that LoRA matches full FT on datasets within its capacity, but it did not measure forgetting, did not test QLoRA, and its smallest explicitly reported model is about 1B. Biderman et al. 2024 (Llama-2-7B) found LoRA learns less and forgets less overall, though on math instruction tuning high-rank LoRA nearly closes the gap | Defines the gap our project fills. Wording checked against both primary sources on Nov 25 |
| Nov 25 | New timeline: Nov 27 VM + 3-method pilots + baselines; Nov 28 LR sweep; Nov 29–Dec 1 main runs; Dec 1–3 evaluation; Dec 4 freeze | About one week left before the results freeze |
| Nov 25 | Notebook split: `notebooks/01_data_prep.ipynb` (no GPU) and `notebooks/02_nemo_pilot.ipynb` (GPU); shared code moved to `src/team11/`, with tests | Data prep shouldn't need a GPU; training and evaluation must use the same formatting and grading code |
| Nov 25 | MMLU by generation and Qwen3-4B memory runs are stretch goals, started only after the main runs finish (Dec 1) | The core result (learning, forgetting by log-likelihood, cost) doesn't need them; protects the timeline |
| Nov 25 | One training script, `scripts/train.py --method full\|lora\|qlora`, run in `tmux` on the VM | One script guarantees identical shared settings across methods; notebooks over IAP SSH are fragile |
| Nov 25 | Precision rule for all methods: trainable weights fp32, frozen weights bf16 (QLoRA: 4-bit NF4), compute in bf16 autocast. Same model flags for all (our own `gradient_checkpointing_enable()`, Liger and SDPA patching off) | Pure-bf16 full FT rounds away small updates at LR ~1e-5, which would look like "full FT learns less". Identical flags keep the comparison about the method |
| Nov 25 | VM environment: use the versions the pilot passed with (`nemo-automodel==0.7.0`, `transformers==5.18.0`), via a newer container that ships them or pip-installed in `26.02`. Final versions recorded here after the VM check | NVIDIA's release notes map container `26.02` to AutoModel 0.3.x + transformers 5.0.0, which the pilot never ran on |

## Workstream leads

To fill in today (Nov 25).

| Workstream | Lead |
|---|---|
| Data preparation | TBD |
| Full fine-tuning | TBD |
| LoRA/QLoRA implementation | TBD |
| Benchmark evaluation | TBD |
| Resource measurement and analysis | TBD |
