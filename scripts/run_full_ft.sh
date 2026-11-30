#!/usr/bin/env bash
# Full fine-tuning from start to finish, unattended (VM, venv active, repo root, inside tmux):
#   bash scripts/run_full_ft.sh 2>&1 | tee -a full_ft.log
#
# 1. LR sweep: one epoch each at 5e-6, 1e-5, 2e-5, scored on validation (n=500).  ~1 h
# 2. Seeds 1 and 2 at the best LR (seed 0 = the sweep run at that LR).            ~30 min
# 3. Test evaluation (eval_all.py): seed 0 at all 5 checkpoints, seeds 1-2 final,
#    GSM8K test + MMLU, vs the untrained bf16 baseline.                           ~4 h
# 4. The VM shuts itself down (also on failure), so idle time isn't billed.
#
# Resumable: every step skips finished work, so after an interruption run the same command again.
# Set NO_SHUTDOWN=1 to keep the VM running at the end.
set -euo pipefail

if [ -z "${NO_SHUTDOWN:-}" ]; then
  trap 'code=$?; echo "=== $(date) finished (exit $code); shutting down in 2 min (sudo shutdown -c to cancel) ==="; sudo shutdown -h +2' EXIT
fi

LRS=(5e-6 1e-5 2e-5)
echo "=== $(date) step 1: LR sweep ${LRS[*]} ==="
python scripts/sweep.py --method full --lrs "${LRS[@]}"

# Best LR = highest validation accuracy (validation only; test is never used to choose).
BEST=$(python - "${LRS[@]}" <<'EOF'
import json, sys
from team11 import formatting
from team11.training import TrainConfig, run_name, total_steps
root = formatting.find_repo_root()
acc = {}
for lr in map(float, sys.argv[1:]):
    last = total_steps(6973, TrainConfig(method="full", lr=lr, seed=0))
    path = root / "results" / "gsm8k" / f"{run_name('full', lr, 0)}-step{last}" / "validation_summary.json"
    acc[lr] = json.loads(path.read_text())["accuracy"]
print(max(acc, key=acc.get))
EOF
)
echo "=== $(date) best LR on validation: $BEST ==="

echo "=== $(date) step 2: seeds 1 and 2 at lr $BEST ==="
for SEED in 1 2; do
  DONE=$(python -c "
from team11 import formatting
from team11.training import TrainConfig, run_name, total_steps
lr, seed = float('$BEST'), $SEED
last = total_steps(6973, TrainConfig(method='full', lr=lr, seed=seed))
print((formatting.find_repo_root() / 'checkpoints' / run_name('full', lr, seed) / f'step{last}' / 'config.json').exists())")
  if [ "$DONE" = "True" ]; then
    echo "seed $SEED already trained, skipping"
  else
    python scripts/train.py --method full --lr "$BEST" --seed "$SEED"
  fi
done

# The bf16 baseline's per-question GSM8K answers (test.jsonl) are not in git, only its summary.
# eval_all.py needs them for the paired comparison, so rescore the baseline here if they're missing.
# (The committed summary can be restored with: git checkout results/gsm8k/base-bf16/test_summary.json)
if [ ! -f results/gsm8k/base-bf16/test.jsonl ]; then
  rm -f results/gsm8k/base-bf16/test_summary.json
fi

echo "=== $(date) step 3: test evaluation ==="
python scripts/eval_all.py --method full --lr "$BEST"
echo "=== $(date) all done: results/main_full.csv ==="
