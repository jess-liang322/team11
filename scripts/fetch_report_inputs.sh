#!/usr/bin/env bash
# Gather, on this laptop, every per-question answer file scripts/compare_report_followups.py needs
# (they are not in git). No GPU.
#   bash scripts/fetch_report_inputs.sh <Nikolaj's upload> [<our run's upload>]
# Each upload is a gs:// path or a local path: a .tgz/.tar.gz archive or a folder. Whatever folder
# layout it has, this picks out results/<gsm8k|mmlu>/distill1.7b-* and subsetrefs1.7b-* answer
# folders and the teacher file data/distill_1.7b/train.jsonl (+ all_answers.jsonl).
# The main runs come from the team bucket (fetched once, skipped when already here):
#   LoRA   $BUCKET/lora_nov30/results/                    (also untrained bf16)
#   full   $BUCKET/full_ft_dec6/full_ft_answers_dec6.tgz
#   QLoRA  $BUCKET/qlora_backup_nov29.tgz (571 MB)        (also untrained 4-bit)
set -euo pipefail
BUCKET=${BUCKET:-gs://team11-fm-project/backups}
ROOT=$(git rev-parse --show-toplevel); cd "$ROOT"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
lines() { [ -f "$1" ] && wc -l < "$1" | tr -d " " || echo 0; }
have() { [ "$(lines "results/gsm8k/$1/test.jsonl")" = 1319 ] && [ "$(lines "results/mmlu/$1/test.jsonl")" = 14042 ]; }

get() {  # get <gs:// or local path> <folder>: copy it there, unpacking archives
    local src=$1 dest=$2; mkdir -p "$dest"
    if [[ $src == gs://* ]]; then
        if [[ $src == *.tgz || $src == *.tar.gz ]]; then gcloud storage cp "$src" "$dest/a.tgz" > "$TMP/gcloud.log" 2>&1
        else gcloud storage cp -r "${src%/}" "$dest/" > "$TMP/gcloud.log" 2>&1; fi \
            || { tail -3 "$TMP/gcloud.log"; echo "could not download $src (permission? run: gcloud auth login)"; exit 1; }
    else
        if [ -d "$src" ]; then cp -R "$src" "$dest/"; else cp "$src" "$dest/a.tgz"; fi
    fi
    if [ -f "$dest/a.tgz" ]; then tar xzf "$dest/a.tgz" -C "$dest" && rm "$dest/a.tgz"; fi
}
take_answers() {  # take_answers <folder> <name pattern>: copy matching gsm8k/ and mmlu/ answer folders into results/
    local n=0 d ev
    while IFS= read -r d; do
        ev=$(basename "$(dirname "$d")")
        mkdir -p "results/$ev" && rsync -a "$d" "results/$ev/" && n=$((n + 1))
    done < <(find "$1" -type d \( -path "*/gsm8k/$2" -o -path "*/mmlu/$2" \) | sort)
    echo "  $n answer folders matching $2"
}

echo "== main runs (team bucket)"
if have lora_lr0.0002_s2-step435 && have base-bf16; then echo "  LoRA: already here"
else get "$BUCKET/lora_nov30/results" "$TMP/lora" && take_answers "$TMP/lora" "*"; fi
if have full_lr1e-05_s2-step435; then echo "  full FT: already here"
else get "$BUCKET/full_ft_dec6/full_ft_answers_dec6.tgz" "$TMP/full/x" && take_answers "$TMP/full" "*"; fi
if have qlora_lr0.0002_s2-step435 && have base-4bit; then echo "  QLoRA: already here"
else
    echo "  QLoRA archive (571 MB; only the answer files are unpacked, not the checkpoints)..."
    mkdir -p "$TMP/qlora"
    gcloud storage cp "$BUCKET/qlora_backup_nov29.tgz" "$TMP/qlora.tgz" > "$TMP/gcloud.log" 2>&1 \
        || { tail -3 "$TMP/gcloud.log"; echo "could not download the QLoRA archive (permission? run: gcloud auth login)"; exit 1; }
    tar tzf "$TMP/qlora.tgz" | grep -E '(gsm8k|mmlu)/(qlora_lr0\.0002_s[0-9]-step435|base-4bit)/test\.jsonl$' > "$TMP/qlora.list"
    tar xzf "$TMP/qlora.tgz" -C "$TMP/qlora" -T "$TMP/qlora.list" && rm "$TMP/qlora.tgz"
    take_answers "$TMP/qlora" "qlora_lr0.0002_s*-step435"; take_answers "$TMP/qlora" "base-4bit"
fi

for upload in "$@"; do
    echo "== $upload"
    rm -rf "$TMP/up"; get "$upload" "$TMP/up"
    take_answers "$TMP/up" "distill1.7b-*-step364"
    take_answers "$TMP/up" "subsetrefs1.7b-*-step364"
    for f in train.jsonl all_answers.jsonl; do
        src=$(find "$TMP/up" -path "*distill_1.7b/$f" | head -1)
        [ -n "$src" ] && mkdir -p data/distill_1.7b && cp "$src" "data/distill_1.7b/$f" && echo "  data/distill_1.7b/$f ($(lines "data/distill_1.7b/$f") rows)"
    done
    src=$(find "$TMP/up" -path "*subset_refs_1.7b/train.jsonl" | head -1)
    [ -n "$src" ] && mkdir -p data/subset_refs_1.7b && cp "$src" data/subset_refs_1.7b/train.jsonl
done

echo "== checklist"
ok=1
check() { if have "$1"; then echo "  ok       $1"; else echo "  MISSING  $1"; ok=0; fi; }
for m in full_lr1e-05 lora_lr0.0002 qlora_lr0.0002; do
    for s in 0 1 2; do check "${m}_s$s-step435"; done
    for s in 0 1 2; do check "distill1.7b-${m}_s$s-step364"; done
    check "subsetrefs1.7b-${m}_s0-step364"
done
check base-bf16; check base-4bit
t=$(lines data/distill_1.7b/train.jsonl)
if [ "$t" = 5825 ]; then echo "  ok       teacher file (5,825 rows)"; else echo "  MISSING  teacher file data/distill_1.7b/train.jsonl ($t rows)"; ok=0; fi
[ $ok = 1 ] && echo "everything is here: python scripts/compare_report_followups.py" \
            || echo "(teacher seeds 1-2 and control runs appear after vm_report_followups.sh collect)"
