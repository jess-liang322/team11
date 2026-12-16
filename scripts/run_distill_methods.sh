#!/usr/bin/env bash
# Dec 6 follow-up: train the 0.6B model on Qwen3-1.7B's correct answers with full FT and QLoRA too
# (the LoRA run already exists: distill1.7b-lora_lr0.0002_s0-step364), so all three methods are
# compared on GSM8K reference answers vs 1.7B's answers. Same settings as the main runs: lr 1e-5
# (full FT) and 2e-4 (QLoRA), seed 0, 1 epoch, batch 16. ~2-3 h on an L4.
# Needs data/distill_1.7b/train.jsonl from run_followups.sh (step A1).
# Resumable: after a Spot reclaim, run it again; finished steps are skipped, an interrupted training restarts.
# Stops the VM when it ends (success or error) unless NO_SHUTDOWN=1.
#   nohup bash scripts/run_distill_methods.sh >> distill_methods.log 2>&1 &
set -euo pipefail
shopt -s inherit_errexit   # a failure inside $(...) stops the script too
[ "${NO_SHUTDOWN:-0}" = 1 ] || trap 'echo "== stopping VM ($(date))"; sudo shutdown -h now' EXIT

DATA=data/distill_1.7b/train.jsonl
lines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
summary_has() { [ -f "$1" ] && python -c "import json,sys; s=json.load(open('$1')); sys.exit(0 if ($2) else 1)"; }
gsm8k_done() { [ "$(lines "results/gsm8k/$1/test.jsonl")" = 1319 ] && summary_has "results/gsm8k/$1/test_summary.json" "s['n'] == 1319"; }
mmlu_done()  { [ "$(lines "results/mmlu/$1/test.jsonl")" = 14042 ] && summary_has "results/mmlu/$1/test_summary.json" "s['n'] == 14042"; }
train_once() {  # train_once <final folder> <train.py arguments...>: train into a scratch folder, then move
    local final=$1; shift
    if [ ! -d "$final" ]; then
        rm -rf checkpoints_scratch   # an interrupted run restarts from scratch
        python scripts/train.py "$@" --out-dir checkpoints_scratch >&2 || return 1   # log to stderr, keep stdout for the path
        local runs=(checkpoints_scratch/*/)
        [ "${#runs[@]}" = 1 ] || { echo "expected one run folder in checkpoints_scratch, found ${#runs[@]}" >&2; return 1; }
        mkdir -p "$(dirname "$final")"
        mv "${runs[0]%/}" "$final"   # only after training finished
    fi
    ls -d "$final"/step* | sort -V | tail -1   # prints the final checkpoint
}
run_method() {  # run_method <method> <lr>: train on 1.7B's answers, then GSM8K test and MMLU
    local method=$1 lr=$2 ckpt name
    echo "== $method on 1.7B's answers: train ($(date))"
    ckpt=$(train_once "checkpoints/distill/distill1.7b-${method}_lr$(python -c "print(f'{$lr:g}')")_s0" \
           --method "$method" --lr "$lr" --seed 0 --train-file "$DATA" | tail -1)
    name="$(basename "$(dirname "$ckpt")")-$(basename "$ckpt")"
    echo "final checkpoint: $ckpt (results name: $name)"
    echo "== $method: GSM8K test ($(date))"
    gsm8k_done "$name" || python scripts/eval_gsm8k.py --checkpoint "$ckpt" --split test
    echo "== $method: MMLU ($(date))"
    mmlu_done "$name" || python scripts/eval_mmlu.py --checkpoint "$ckpt"
}

[ "$(lines "$DATA")" -gt 0 ] || { echo "missing $DATA: run scripts/run_followups.sh (step A1) first"; exit 1; }

run_method full 1e-5
run_method qlora 2e-4

echo "== untrained starts: per-question files (re-run only if missing) ($(date))"
gsm8k_done base-bf16 || python scripts/eval_gsm8k.py --baseline bf16 --split test
mmlu_done base-bf16  || python scripts/eval_mmlu.py --baseline bf16
gsm8k_done base-4bit || python scripts/eval_gsm8k.py --baseline 4bit --split test
mmlu_done base-4bit  || python scripts/eval_mmlu.py --baseline 4bit

echo "== comparison ($(date))"
python scripts/compare_distill_methods.py
echo "== done ($(date))"
