"""Append one row per finished run to results/runs.csv (the cost log the report needs).

Dollars = seconds x list price of the GPU VM (L4 in us-central1: Spot $0.28/h, on-demand
$0.71/h, project instructions). Spot vs on-demand is read from the VM's metadata server,
so the price stays right if the VM is switched. Total credits spent (idle time, lost runs)
come from the GCP billing report, not from this file.
"""
import csv
import getpass
import urllib.request
from datetime import date

from team11 import formatting
from team11.modeling import git_commit

COLUMNS = ["date", "member", "run_id", "kind", "method", "model", "lr", "seed", "updates", "n_eval",
           "gpu", "provisioning", "usd_per_hour", "seconds", "s_per_update", "peak_gpu_gb", "usd",
           "git_commit", "result", "notes"]
USD_PER_HOUR = {"spot": 0.28, "on-demand": 0.71}


def provisioning():
    """'spot' or 'on-demand' on a GCP VM; 'unknown' elsewhere (e.g. a laptop)."""
    url = "http://metadata.google.internal/computeMetadata/v1/instance/scheduling/preemptible"
    try:
        req = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"})
        with urllib.request.urlopen(req, timeout=1) as r:
            return "spot" if r.read().decode().strip().upper() == "TRUE" else "on-demand"
    except OSError:
        return "unknown"


def log_run(run_id, kind, seconds, path=None, **fields):
    """Append a row. `fields` may set any other column; unknown keys are an error.
    `path` defaults to results/runs.csv (tests pass a temporary file)."""
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown columns: {sorted(unknown)}")
    prov = provisioning()
    price = USD_PER_HOUR.get(prov)
    row = {c: "" for c in COLUMNS}
    row.update(date=date.today().isoformat(), member=getpass.getuser(), run_id=run_id, kind=kind,
               provisioning=prov, usd_per_hour=price if price else "", seconds=round(seconds),
               usd=round(seconds / 3600 * price, 3) if price else "", git_commit=git_commit()[:7])
    row.update(fields)
    path = path or formatting.find_repo_root() / "results" / "runs.csv"
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    print(f"logged to {path}: {run_id}, "
          f"{row['seconds']}s, ${row['usd']}", flush=True)


def source_fields(info):
    """Columns describing the evaluated model, from load_for_eval's `info`."""
    model = info.get("model_id", formatting.MODEL_ID).split("/")[-1]  # checkpoints and baselines record it
    if "config" in info:  # a checkpoint
        c = info["config"]
        precision = " (4-bit NF4 + adapter)" if c["method"] == "qlora" else ""
        return dict(method=c["method"], model=model + precision, lr=f"{c['lr']:g}", seed=c["seed"],
                    updates=info["step"])
    precision = " (4-bit NF4)" if info.get("baseline") == "4bit" else " (bf16)"
    return dict(method="base", model=model + precision, updates=0)
