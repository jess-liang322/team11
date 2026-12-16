#!/usr/bin/env bash
# Self-distillation follow-up, start to finish (VM, venv active, repo root, ~2.5 h on an L4):
#   1. answer every training question with the untrained model, keep the correct answers
#   2. train LoRA on them (same settings as the main LoRA runs: lr 2e-4, seed 0, 1 epoch)
#   3-4. GSM8K test + MMLU for the new checkpoint
#   5. untrained bf16 GSM8K test + MMLU on this VM (per-question files for the paired comparison;
#      should reproduce the committed 56.5% / 47.2%)
#   6. comparison -> results/self_distill/comparison.json
# Resumable: after a Spot reclaim, start the VM and run the same command; finished steps are skipped.
# Stops the VM when it ends (success or error) unless NO_SHUTDOWN=1.
#   nohup bash scripts/run_self_distill.sh > selfdistill.log 2>&1 &
set -euo pipefail
[ "${NO_SHUTDOWN:-0}" = 1 ] || trap 'echo "== stopping VM ($(date))"; sudo shutdown -h now' EXIT

SEED=0
TRAINED=checkpoints_selfdistill/lora_lr0.0002_s$SEED        # the folder train.py writes
RUN=checkpoints_selfdistill/selfdistill-lora_lr0.0002_s$SEED  # renamed: results can't mix with the main LoRA runs

summary_has() {  # summary_has <json file> <python condition on s>
    [ -f "$1" ] && python -c "import json,sys; s=json.load(open('$1')); sys.exit(0 if ($2) else 1)"
}
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

echo "== 1/6 answer all training questions, keep the correct ones ($(date))"
summary_has results/self_distill/data_summary.json "s['settings']['limit'] is None" \
    || python scripts/make_self_distill_data.py

echo "== 2/6 train LoRA on the kept answers ($(date))"
if [ ! -d "$RUN" ]; then
    rm -rf "$TRAINED"   # an interrupted training run restarts from scratch (~7 min)
    python scripts/train.py --method lora --lr 2e-4 --seed $SEED \
        --train-file data/self_distill/train.jsonl --out-dir checkpoints_selfdistill
    mv "$TRAINED" "$RUN"
fi
CKPT=$(ls -d "$RUN"/step* | sort -V | tail -1)
NAME="$(basename "$RUN")-$(basename "$CKPT")"
echo "final checkpoint: $CKPT (results name: $NAME)"

echo "== 3/6 GSM8K test, self-distilled ($(date))"
summary_has "results/gsm8k/$NAME/test_summary.json" "s['n'] == 1319" \
    || python scripts/eval_gsm8k.py --checkpoint "$CKPT" --split test

echo "== 4/6 MMLU, self-distilled ($(date))"
summary_has "results/mmlu/$NAME/test_summary.json" "s['n'] == 14042" \
    || python scripts/eval_mmlu.py --checkpoint "$CKPT"

echo "== 5/6 untrained bf16 baseline on this VM ($(date))"
[ "$(lines results/gsm8k/base-bf16/test.jsonl)" = 1319 ] || python scripts/eval_gsm8k.py --baseline bf16 --split test
[ "$(lines results/mmlu/base-bf16/test.jsonl)" = 14042 ] || python scripts/eval_mmlu.py --baseline bf16

echo "== 6/6 comparison ($(date))"
python scripts/compare_self_distill.py --name "$NAME"
echo "== done ($(date))"
