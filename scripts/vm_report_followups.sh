#!/usr/bin/env bash
# Laptop side of the report follow-ups: start the run on your GPU VM, check on it, and collect the
# results (copy them off the VM, upload them to the team bucket, stop the VM). The VM itself runs
# scripts/run_report_followups.sh. Order: fetch_report_inputs.sh <Nikolaj's upload> (teacher file +
# seed-0 answers) -> start -> (status) -> collect -> fetch_report_inputs.sh -> compare_report_followups.py.
#
#   VM=<name> ZONE=<zone> VM_USER=<user> bash scripts/vm_report_followups.sh start
#   VM=<name> ZONE=<zone> VM_USER=<user> bash scripts/vm_report_followups.sh status
#   VM=<name> ZONE=<zone> VM_USER=<user> bash scripts/vm_report_followups.sh collect
#
# start    Needs data/distill_1.7b/train.jsonl on this laptop (the teacher file, from
#          scripts/fetch_report_inputs.sh), so the VM trains on the same questions as seed 0.
#          Starts the VM (retrying through GPU stockouts), copies this branch and the teacher file
#          to it and launches the run. The VM stays up STAY seconds (default 2 h) after the run ends,
#          so collect can copy the results, then shuts itself down. Safe to repeat: if the VM was
#          reclaimed (Spot), start resumes; if the run is already going, it does nothing.
# status   VM state, the end of the run log and which result folders are finished.
# collect  Copies the results into this repo (results/, data/subset_refs_1.7b/, new rows of
#          results/runs.csv), uploads the same archive to $BUCKET/<date>/ and, if the run has
#          finished, stops the VM. Can also be run part-way through for a partial copy.
# Optional: PARTS, METHODS, SEEDS_A, SEEDS_B (passed to the run), STAY, BUCKET, REMOTE_DIR, KEEP_VM=1.
# The VM needs the repo at REMOTE_DIR (default ~/team11), its venv at ~/venv and data/gsm8k_prepared/.
set -euo pipefail

CMD=${1:?usage: VM=.. ZONE=.. VM_USER=.. bash scripts/vm_report_followups.sh start|status|collect}
VM=${VM:?set VM, the VM name (gcloud compute instances list)}
ZONE=${ZONE:?set ZONE, e.g. us-central1-a}
VM_USER=${VM_USER:?set VM_USER, the user that owns the repo on the VM}
REMOTE_DIR=${REMOTE_DIR:-'~/team11'}
STAY=${STAY:-7200}
BUCKET=${BUCKET:-gs://team11-fm-project/backups/report_followups}
BRANCH=$(git rev-parse --abbrev-ref HEAD)
ROOT=$(git rev-parse --show-toplevel)
TEACHER=data/distill_1.7b/train.jsonl
cd "$ROOT"

quiet() { grep -vE "NumPy|increase the performance|iap/docs|^WARNING:|^$|External IP|private SSH|Recommendation|troubleshoot" || true; }
on_vm() { gcloud compute ssh "$VM_USER@$VM" --zone "$ZONE" --command "$1" 2>&1 | quiet; }
to_vm() { gcloud compute scp "$1" "$VM_USER@$VM:$2" --zone "$ZONE" 2>&1 | quiet; }
vm_status() { gcloud compute instances describe "$VM" --zone "$ZONE" --format="value(status)"; }
lines() { [ -f "$1" ] && wc -l < "$1" | tr -d " " || echo 0; }

ensure_running() {  # start the VM, retrying every 2 min for up to 1 h (Spot GPUs run out), then wait for SSH
    local i
    for i in $(seq 1 30); do
        [ "$(vm_status)" = RUNNING ] && break
        gcloud compute instances start "$VM" --zone "$ZONE" 2>&1 | tail -1 || true
        [ "$(vm_status)" = RUNNING ] && break
        echo "no GPU free yet (try $i of 30), waiting 2 min"; sleep 120
    done
    [ "$(vm_status)" = RUNNING ] || { echo "VM did not start; try again later or in another zone"; exit 1; }
    for i in $(seq 1 12); do
        gcloud compute ssh "$VM_USER@$VM" --zone "$ZONE" --command true >/dev/null 2>&1 && return 0
        sleep 10
    done
    echo "VM is running but SSH does not answer yet; run the same command again in a minute"; exit 1
}

case "$CMD" in
start)
    [ "$(lines "$TEACHER")" = 5825 ] || [ "${ALLOW_REGENERATE:-0}" = 1 ] || {
        echo "$TEACHER missing or not 5,825 rows: run scripts/fetch_report_inputs.sh with Nikolaj's upload first"
        echo "(or ALLOW_REGENERATE=1 to let the VM regenerate it, ~1.5 h, checked against the Dec 6 counts)"; exit 1; }
    [ -z "$(git status --porcelain -- scripts src)" ] || { echo "commit your changes to scripts/ and src/ first (the VM gets the committed branch)"; exit 1; }
    ensure_running
    if on_vm "pgrep -f '[s]cripts/run_report_followups.sh' >/dev/null && echo RUNNING_ALREADY" | grep -q RUNNING_ALREADY; then
        echo "the run is already going on $VM; use status"; exit 0
    fi
    tmp=$(mktemp -d)
    git bundle create "$tmp/branch.bundle" "$BRANCH" >/dev/null 2>&1
    echo "== copying branch $BRANCH to the VM"
    to_vm "$tmp/branch.bundle" "~/branch.bundle"
    on_vm "cd $REMOTE_DIR && git fetch -q ~/branch.bundle $BRANCH && \
           { [ \"\$(git rev-parse --abbrev-ref HEAD)\" = $BRANCH ] && git merge -q --ff-only FETCH_HEAD || git checkout -q -B $BRANCH FETCH_HEAD; } && \
           git log -1 --format='VM is at %h %s' && rm -f ~/branch.bundle ~/cc.bundle ~/backup_dec15/full_ft_dtype.json"
    if [ "$(lines "$TEACHER")" = 5825 ]; then
        echo "== copying the teacher file (5,825 rows)"
        on_vm "mkdir -p $REMOTE_DIR/data/distill_1.7b"
        to_vm "$TEACHER" "$REMOTE_DIR/$TEACHER"
    fi
    echo "== launching the run (the VM shuts down $STAY s after it ends)"
    # The && chain ends with ';' so the '&' below backgrounds only the run: otherwise this SSH session
    # stays open for the whole run. setsid + nohup keep the run alive after SSH disconnects.
    on_vm "cd $REMOTE_DIR && rm -f RUN_FINISHED && source ~/venv/bin/activate || exit 1; \
           PARTS='${PARTS:-T C A B}' METHODS='${METHODS:-full lora qlora}' SEEDS_A='${SEEDS_A:-1 2}' SEEDS_B='${SEEDS_B:-0}' \
           setsid nohup bash -c 'NO_SHUTDOWN=1 bash scripts/run_report_followups.sh >> report_followups.log 2>&1; \
             echo \"exit \$? \$(date)\" > RUN_FINISHED; sleep $STAY; sudo shutdown -h now' > /dev/null 2>&1 < /dev/null & \
           sleep 30; tail -3 $REMOTE_DIR/report_followups.log"
    rm -rf "$tmp"
    ;;
status)
    s=$(vm_status); echo "VM $VM: $s"
    [ "$s" = RUNNING ] || { echo "(stopped: either finished and shut down, or reclaimed by Spot; collect or start resumes)"; exit 0; }
    on_vm "cd $REMOTE_DIR && echo '--- log:' && grep -E '^==|final checkpoint|teacher data|Error|error' report_followups.log | tail -8; \
           echo '--- finished results:'; ls -d results/mmlu/distill1.7b-* results/mmlu/subsetrefs1.7b-* 2>/dev/null; \
           [ -f RUN_FINISHED ] && echo \"--- RUN FINISHED: \$(cat RUN_FINISHED)\" || echo '--- still running'"
    ;;
collect)
    ensure_running
    echo "== packing results on the VM"
    on_vm "cd $REMOTE_DIR && shopt -s nullglob && \
           tar czf ~/report_followups_results.tgz results/gsm8k/distill1.7b-* results/gsm8k/subsetrefs1.7b-* \
               results/mmlu/distill1.7b-* results/mmlu/subsetrefs1.7b-* results/distill_1.7b results/subset_refs_1.7b \
               data/subset_refs_1.7b results/runs.csv report_followups.log \$(ls RUN_FINISHED 2>/dev/null) && echo packed"
    tmp=$(mktemp -d)
    gcloud compute scp "$VM_USER@$VM:~/report_followups_results.tgz" "$tmp/" --zone "$ZONE" 2>&1 | quiet
    mkdir "$tmp/x" && tar xzf "$tmp/report_followups_results.tgz" -C "$tmp/x"
    echo "== into this repo"
    mkdir -p results/gsm8k results/mmlu results/report_followups data
    for d in "$tmp"/x/results/gsm8k/* "$tmp"/x/results/mmlu/*; do
        [ -d "$d" ] && rsync -a "$d" "results/$(basename "$(dirname "$d")")/"
    done
    for d in results/distill_1.7b results/subset_refs_1.7b data/subset_refs_1.7b; do
        [ -d "$tmp/x/$d" ] && mkdir -p "$d" && rsync -a "$tmp/x/$d/" "$d/"
    done
    # runs.csv: append only the VM's new rows, keep everything already here
    awk 'NR==FNR {seen[$0]=1; next} !seen[$0]' results/runs.csv "$tmp/x/results/runs.csv" > "$tmp/new_rows.csv"
    echo "$(lines "$tmp/new_rows.csv") new rows for results/runs.csv"
    cat "$tmp/new_rows.csv" >> results/runs.csv
    cp "$tmp/x/report_followups.log" results/report_followups/vm_run.log
    finished=$([ -f "$tmp/x/RUN_FINISHED" ] && cat "$tmp/x/RUN_FINISHED" || echo "")
    dest="$BUCKET/$(date +%Y%m%d)/report_followups_results.tgz"
    echo "== uploading to $dest"
    gcloud storage cp "$tmp/report_followups_results.tgz" "$dest" 2>&1 | tail -1
    rm -rf "$tmp"
    if [ -n "$finished" ]; then
        echo "run finished ($finished)"
        [ "${KEEP_VM:-0}" = 1 ] || { gcloud compute instances stop "$VM" --zone "$ZONE" 2>&1 | tail -1; echo "VM stopped"; }
    else
        echo "run not finished yet: partial copy; VM left running"
    fi
    echo "next: python scripts/compare_report_followups.py (after the seed-0 files are fetched)"
    ;;
*) echo "unknown command $CMD (start, status or collect)"; exit 1 ;;
esac
