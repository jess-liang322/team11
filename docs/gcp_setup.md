# GCP setup: project, L4 VM, everyday commands

Moved from the README on Nov 29. Each member works in their own GCP project (credits are per
student and can't be pooled). After the VM exists, build the environment with the README's
"GPU machine" steps.

## Project (once)
- Region `us-central1`. Enable the Compute Engine API. Quotas: `GPUS_ALL_REGIONS`=1,
  `NVIDIA_L4_GPUS`=1, `PREEMPTIBLE_NVIDIA_L4_GPUS`=1.
- Columbia blocks external IPs: create a firewall rule for IAP SSH (tcp:22 from `35.235.240.0/20`),
  a Cloud Router and Cloud NAT. See https://www.cs.columbia.edu/crf/cloud-cs/.
- Budget alerts at 50/75/90% of $100, with credits **excluded** so alerts track real usage.

## Create an L4 Spot VM (Cloud Shell)
```bash
# filter on the server side: listing every image without --filter can hang
gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
  --filter="family~'^common-cu12.*ubuntu'" --format="value(family)" | sort -uV | tail -5
FAMILY=common-cu129-ubuntu-2204-nvidia-580   # the image our VM uses

gcloud compute instances create team11-l4 --zone=us-central1-a --machine-type=g2-standard-4 \
  --provisioning-model=SPOT --instance-termination-action=STOP --maintenance-policy=TERMINATE \
  --no-address --image-project=deeplearning-platform-release --image-family=$FAMILY \
  --boot-disk-size=200GB --metadata=install-nvidia-driver=True --scopes=cloud-platform
# No capacity? Try us-central1-b or us-central1-c.
```
The repo is private: give the VM its own SSH key (`ssh-keygen -t ed25519`) and add the public key at
github.com/settings/keys. Never type a password or token into the VM.

## Everyday commands
```bash
gcloud compute instances start team11-l4 --zone=us-central1-a
gcloud compute ssh team11-l4 --zone=us-central1-a --tunnel-through-iap   # error 4003 = still booting, retry
gcloud compute instances stop team11-l4 --zone=us-central1-a             # always stop when done
```
- **Stopping keeps the disk** (checkpoints, answer files, venv); only deleting the VM removes it.
- Start long jobs with `nohup` (or in `tmux`) so a dropped SSH connection doesn't stop them, and
  end the chain with `sudo shutdown -h now` so the VM stops itself.
- **Spot reclaims:** a training run takes ~13–18 min, so after a reclaim we rerun it (`sweep.py` and
  `eval_all.py` skip finished work) instead of saving mid-run checkpoints. Check with
  `gcloud compute operations list --zones us-central1-a --filter="targetLink~<vm>" --sort-by=~insertTime --limit=3`
  (`preempted` = reclaimed, `guestTerminate` = shut down from inside the VM).
- If Spot keeps getting reclaimed, switch the stopped VM to on-demand for a short job:
  `gcloud compute instances set-scheduling <vm> --zone us-central1-a --provisioning-model=STANDARD --no-preemptible --clear-instance-termination-action`.
- **Larger models:** download the full snapshot once before the first run
  (`python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B', revision='<pinned>')"`);
  NeMo loads with `local_files_only=True` and fails on a partial cache.
- **Back up** answer files and final checkpoints to `gs://team11-fm-project` (see summary.md).
