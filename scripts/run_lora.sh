#!/usr/bin/env bash
# LoRA main runs at the chosen LR (2e-4), unattended (VM, venv active, repo root, inside tmux):
#   bash scripts/run_lora.sh 2>&1 | tee -a lora.log
# 1. Seeds 0, 1, 2 (one epoch each, ~13 min).  2. Test evaluation via eval_all.py (~4 h).
# 3. The VM shuts itself down (also on failure). Resumable: rerun the same command after a
# Spot preemption; finished training and evaluations are skipped. NO_SHUTDOWN=1 keeps the VM on.
set -euo pipefail

if [ -z "${NO_SHUTDOWN:-}" ]; then
  trap 'code=$?; echo "=== $(date) finished (exit $code); shutting down in 2 min (sudo shutdown -c to cancel) ==="; sudo shutdown -h +2' EXIT
fi

for SEED in 0 1 2; do
  if [ -f "checkpoints/lora_lr0.0002_s$SEED/step435/config.json" ]; then
    echo "seed $SEED already trained, skipping"
  else
    echo "=== $(date) training LoRA seed $SEED ==="
    python scripts/train.py --method lora --lr 2e-4 --seed "$SEED"
  fi
done

# The bf16 baseline's per-question GSM8K answers (test.jsonl) are not in git, only its summary.
# eval_all.py needs them for the paired comparison, so rescore the baseline if they're missing.
# (The committed summary can be restored with: git checkout results/gsm8k/base-bf16/test_summary.json)
[ -f results/gsm8k/base-bf16/test.jsonl ] || rm -f results/gsm8k/base-bf16/test_summary.json

echo "=== $(date) test scoring ==="
python scripts/eval_all.py --method lora --lr 2e-4
echo "=== $(date) all done: results/main_lora.csv ==="
