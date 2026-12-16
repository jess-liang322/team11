#!/usr/bin/env bash
# Dec 6 follow-ups, start to finish (VM, venv active, repo root; ~5 h on an L4). C runs first.
#   C. Scale: does the GSM8K drop also happen at Qwen3-1.7B?  Untrained 1.7B vs LoRA on 1.7B
#      (main-run settings: GSM8K reference solutions, lr 2e-4, seed 0, 1 epoch).
#   A. Distillation: train the 0.6B model (LoRA, same settings) on Qwen3-1.7B's correct answers.
# Resumable: after a Spot reclaim, run it again (the startup script does this at boot); finished
# steps are skipped, answer generation continues from its last save, an interrupted training restarts.
# Stops the VM when it ends (success or error) unless NO_SHUTDOWN=1.
#   nohup bash scripts/run_followups.sh > followups.log 2>&1 &
set -euo pipefail
shopt -s inherit_errexit   # a failure inside $(...) stops the script too
[ "${NO_SHUTDOWN:-0}" = 1 ] || trap 'echo "== stopping VM ($(date))"; sudo shutdown -h now' EXIT

lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
summary_has() { [ -f "$1" ] && python -c "import json,sys; s=json.load(open('$1')); sys.exit(0 if ($2) else 1)"; }
gsm8k_done() { [ "$(lines "results/gsm8k/$1/test.jsonl")" = 1319 ] && summary_has "results/gsm8k/$1/test_summary.json" "s['n'] == 1319"; }
mmlu_done()  { [ "$(lines "results/mmlu/$1/test.jsonl")" = 14042 ] && summary_has "results/mmlu/$1/test_summary.json" "s['n'] == 14042"; }
train_once() {  # train_once <final folder> <train.py arguments...>: train into a scratch folder, then move
    local final=$1; shift
    if [ ! -d "$final" ]; then
        rm -rf checkpoints_scratch   # an interrupted run restarts from scratch
        python scripts/train.py "$@" --out-dir checkpoints_scratch >&2 || return 1   # log to stderr, keep stdout for the path
        mkdir -p "$(dirname "$final")"
        mv checkpoints_scratch/lora_lr0.0002_s0 "$final"   # only after training finished
    fi
    ls -d "$final"/step* | sort -V | tail -1   # prints the final checkpoint
}

echo "== C0 download Qwen3-1.7B once ($(date))"
python -c "from huggingface_hub import snapshot_download; from team11.modeling import MODELS; \
m, r = MODELS['1.7b']; print(snapshot_download(m, revision=r))"

echo "== C1 untrained 1.7B: GSM8K test ($(date))"
gsm8k_done base-bf16-1.7b || python scripts/eval_gsm8k.py --baseline bf16 --model 1.7b --split test
echo "== C2 untrained 1.7B: MMLU ($(date))"
mmlu_done base-bf16-1.7b || python scripts/eval_mmlu.py --baseline bf16 --model 1.7b

echo "== C3 LoRA on 1.7B, GSM8K reference solutions ($(date))"
CKPT_C=$(train_once checkpoints_1.7b/lora_lr0.0002_s0 --method lora --lr 2e-4 --seed 0 --model 1.7b | tail -1)
NAME_C="1.7b-lora_lr0.0002_s0-$(basename "$CKPT_C")"
echo "final checkpoint: $CKPT_C (results name: $NAME_C)"
echo "== C4 GSM8K test ($(date))"
gsm8k_done "$NAME_C" || python scripts/eval_gsm8k.py --checkpoint "$CKPT_C" --split test
echo "== C5 MMLU ($(date))"
mmlu_done "$NAME_C" || python scripts/eval_mmlu.py --checkpoint "$CKPT_C"
echo "== C6 comparison ($(date))"
python scripts/compare_self_distill.py --name "$NAME_C" --baseline base-bf16-1.7b --out results/scale_1.7b/comparison.json

echo "== A1 Qwen3-1.7B answers the training questions, keep the correct ones ($(date))"
summary_has results/distill_1.7b/data_summary.json "s['settings']['limit'] is None" \
    || python scripts/make_self_distill_data.py --teacher 1.7b
echo "== A2 LoRA on 0.6B, trained on 1.7B's answers ($(date))"
CKPT_A=$(train_once checkpoints_distill/distill1.7b-lora_lr0.0002_s0 --method lora --lr 2e-4 --seed 0 \
         --train-file data/distill_1.7b/train.jsonl | tail -1)
NAME_A="distill1.7b-lora_lr0.0002_s0-$(basename "$CKPT_A")"
echo "final checkpoint: $CKPT_A (results name: $NAME_A)"
echo "== A3 GSM8K test ($(date))"
gsm8k_done "$NAME_A" || python scripts/eval_gsm8k.py --checkpoint "$CKPT_A" --split test
echo "== A4 MMLU ($(date))"
mmlu_done "$NAME_A" || python scripts/eval_mmlu.py --checkpoint "$CKPT_A"
echo "== A5 untrained 0.6B per-question files (kept from Dec 5; re-run only if missing) ($(date))"
gsm8k_done base-bf16 || python scripts/eval_gsm8k.py --baseline bf16 --split test
mmlu_done base-bf16 || python scripts/eval_mmlu.py --baseline bf16
echo "== A6 comparison ($(date))"
python scripts/compare_self_distill.py --name "$NAME_A" --baseline base-bf16 --out results/distill_1.7b/comparison.json
echo "== done ($(date))"
