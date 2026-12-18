#!/usr/bin/env bash
# Report follow-ups (professor's presentation feedback, Dec 9), start to finish, unattended.
# 0.6B student, main-run settings: full FT lr 1e-5, LoRA/QLoRA lr 2e-4, 1 epoch, batch 16.
#
#   T. Teacher data: Qwen3-1.7B's correct answers to the training questions
#      (data/distill_1.7b/train.jsonl). Skipped if the file is already there (e.g. Nikolaj's copy
#      from the bucket); otherwise regenerated (~1.5 h) and checked against the Dec 6 counts.
#   C. Control data: GSM8K reference solutions for the same 5,825 questions
#      (data/subset_refs_1.7b/train.jsonl, scripts/make_subset_refs_data.py, seconds).
#   A. Teacher runs for more seeds (seed 0 exists from Dec 6), so the result pools 3 seeds.
#   B. Control runs: same questions, reference solutions. Teacher minus control = effect of the
#      solutions; control minus main run = effect of the change in training questions.
#
# Run on an L4 VM (venv active, repo root, data/gsm8k_prepared/ present):
#   nohup bash scripts/run_report_followups.sh >> report_followups.log 2>&1 &
# Defaults do everything on one VM (~9 h). To split across VMs, choose parts, methods and seeds:
#   PARTS="A" METHODS="lora" SEEDS_A="1 2" nohup bash scripts/run_report_followups.sh >> rf.log 2>&1 &
#   PARTS="B" SEEDS_B="0"                  nohup bash scripts/run_report_followups.sh >> rf.log 2>&1 &
# Every VM needs the SAME teacher file: make it once (PARTS="T"), upload it, and copy it to the others.
# Resumable: after a Spot reclaim, run the same command again; finished steps are skipped and an
# interrupted training restarts. Stops the VM when it ends (success or error) unless NO_SHUTDOWN=1.
set -euo pipefail
shopt -s inherit_errexit
[ "${NO_SHUTDOWN:-0}" = 1 ] || trap 'echo "== stopping VM ($(date))"; sudo shutdown -h now' EXIT

PARTS=${PARTS:-"T C A B"}
METHODS=${METHODS:-"full lora qlora"}
SEEDS_A=${SEEDS_A:-"1 2"}
SEEDS_B=${SEEDS_B:-"0"}
TEACHER=data/distill_1.7b/train.jsonl
CONTROL=data/subset_refs_1.7b/train.jsonl
lr_of() { case $1 in full) echo 1e-5 ;; lora|qlora) echo 2e-4 ;; *) echo "unknown method $1" >&2; return 1 ;; esac; }   # chosen on validation (docs/decisions.md)
has_part() { [[ " $PARTS " == *" $1 "* ]]; }

lines() { [ -f "$1" ] && wc -l < "$1" | tr -d " " || echo 0; }
summary_has() { [ -f "$1" ] && python -c "import json,sys; s=json.load(open('$1')); sys.exit(0 if ($2) else 1)"; }
gsm8k_done() { [ "$(lines "results/gsm8k/$1/test.jsonl")" = 1319 ] && summary_has "results/gsm8k/$1/test_summary.json" "s['n'] == 1319"; }
mmlu_done()  { [ "$(lines "results/mmlu/$1/test.jsonl")" = 14042 ] && summary_has "results/mmlu/$1/test_summary.json" "s['n'] == 14042"; }
train_once() {  # train_once <final folder> <train.py arguments...>: train into a scratch folder, then move
    local final=$1; shift
    if [ ! -d "$final" ]; then
        rm -rf checkpoints_scratch   # an interrupted run restarts from scratch
        python scripts/train.py "$@" --out-dir checkpoints_scratch >&2 || return 1
        local runs=(checkpoints_scratch/*/)
        [ "${#runs[@]}" = 1 ] || { echo "expected one run folder in checkpoints_scratch, found ${#runs[@]}" >&2; return 1; }
        mkdir -p "$(dirname "$final")"
        mv "${runs[0]%/}" "$final"   # only after training finished
    fi
    ls -d "$final"/step* | sort -V | tail -1   # prints the final checkpoint
}
run_one() {  # run_one <data file> <results prefix> <method> <seed>: train, then GSM8K test and MMLU
    local data=$1 prefix=$2 method=$3 seed=$4 lr ckpt name
    lr=$(lr_of "$method")
    echo "== $prefix: $method seed $seed: train ($(date))"
    ckpt=$(train_once "checkpoints/$prefix/$prefix-${method}_lr$(python -c "print(f'{$lr:g}')")_s$seed" \
           --method "$method" --lr "$lr" --seed "$seed" --train-file "$data" | tail -1)
    name="$(basename "$(dirname "$ckpt")")-$(basename "$ckpt")"
    echo "final checkpoint: $ckpt (results name: $name)"
    gsm8k_done "$name" || python scripts/eval_gsm8k.py --checkpoint "$ckpt" --split test
    mmlu_done "$name"  || python scripts/eval_mmlu.py --checkpoint "$ckpt"
}

[ "$(lines data/gsm8k_prepared/train.jsonl)" = 6973 ] \
    || { echo "missing data/gsm8k_prepared/train.jsonl: run notebooks/01_data_prep.ipynb or copy it"; exit 1; }

if has_part T; then
    if [ "$(lines "$TEACHER")" = 5825 ]; then
        echo "== T teacher data already present: $TEACHER (5,825 rows), not regenerated"
    else
        echo "== T download Qwen3-1.7B ($(date))"
        python -c "from huggingface_hub import snapshot_download; from team11.modeling import MODELS; \
m, r = MODELS['1.7b']; print(snapshot_download(m, revision=r))"
        echo "== T Qwen3-1.7B answers the training questions (~1.5 h) ($(date))"
        python scripts/make_self_distill_data.py --teacher 1.7b
        # Same counts as the Dec 6 file, or the new seeds would train on different questions than seed 0.
        summary_has results/distill_1.7b/data_summary.json \
            "s['n_kept'] == 5825 and s['reasons'].get('wrong answer') == 900 and s['reasons'].get('longer than 512 tokens') == 148 and s['reasons'].get('cut off at token limit') == 100" \
            || { echo "teacher data differs from the Dec 6 file (see results/distill_1.7b/data_summary.json vs git);"
                 echo "use Nikolaj's file, or rerun seed 0 on this one (SEEDS_A=\"0 1 2\")"; exit 1; }
    fi
fi
[ "$(lines "$TEACHER")" = 5825 ] || { echo "missing $TEACHER (5,825 rows): run with PARTS including T, or copy it"; exit 1; }

if has_part C; then
    echo "== C control data ($(date))"
    [ "$(lines "$CONTROL")" = 5825 ] || python scripts/make_subset_refs_data.py
fi

if has_part A; then
    for seed in $SEEDS_A; do for method in $METHODS; do
        run_one "$TEACHER" distill1.7b "$method" "$seed"
    done; done
fi

if has_part B; then
    [ "$(lines "$CONTROL")" = 5825 ] || { echo "missing $CONTROL: run with PARTS including C"; exit 1; }
    for seed in $SEEDS_B; do for method in $METHODS; do
        run_one "$CONTROL" subsetrefs1.7b "$method" "$seed"
    done; done
fi

if has_part A || has_part B; then
    echo "== untrained starts: per-question files, only if missing ($(date))"
    gsm8k_done base-bf16 || python scripts/eval_gsm8k.py --baseline bf16 --split test
    mmlu_done base-bf16  || python scripts/eval_mmlu.py --baseline bf16
    gsm8k_done base-4bit || python scripts/eval_gsm8k.py --baseline 4bit --split test
    mmlu_done base-4bit  || python scripts/eval_mmlu.py --baseline 4bit
fi

echo "== done ($(date)). Upload results/gsm8k/{distill,subsetrefs}1.7b-* and results/mmlu/{distill,subsetrefs}1.7b-*"
echo "   (per-question files are not in git) so the 3-seed comparison can run where all files are."
