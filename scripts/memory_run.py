"""Memory-only run at Qwen3-1.7B (professor's point 6): peak GPU memory and s/update per method.

Same loop and settings as scripts/train.py (batch 16, micro 4, max length 512, gradient
checkpointing, precision rule); only the model is bigger. No checkpoints, no evaluation.
One method per call, so each run starts with an empty GPU:
    python scripts/memory_run.py --method qlora
    python scripts/memory_run.py --method lora
    python scripts/memory_run.py --method full     # may run out of memory: that is a result
    python scripts/memory_run.py --method full --precision bf16
An out-of-memory error is logged to results/runs.csv as result "OOM", not a crash.

Full FT under our precision rule (fp32 trainable weights) needs ~16 bytes/param, ~27 GB at 1.7B,
so it is expected not to fit in 24 GB. --precision bf16 (full FT only) is a memory-only reference:
weights, gradients and AdamW states in bf16 (~8 bytes/param), i.e. what it takes to fit on an L4.
It is not used for any accuracy result (pure bf16 rounds away small updates; docs/decisions.md).
"""
import argparse
import time

import torch

from team11 import formatting
from team11.modeling import load_model
from team11.runlog import log_run
from team11.training import METHODS, TrainConfig
from train import GB, describe, train  # scripts/ is on sys.path when this file is run

MODEL_ID = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # pinned Nov 27
DEFAULT_LR = {"full": 1e-5, "lora": 2e-4, "qlora": 2e-4}  # memory doesn't depend on the LR


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--steps", type=int, default=20, help="optimizer updates (same as the 0.6B pilots)")
    p.add_argument("--precision", default="fp32", choices=["fp32", "bf16"],
                   help="fp32 = our precision rule; bf16 = full FT memory-only reference")
    args = p.parse_args()
    if args.precision == "bf16" and args.method != "full":
        p.error("--precision bf16 is only for full FT")

    cfg = TrainConfig(method=args.method, lr=DEFAULT_LR[args.method],
                      extra={"train_file": "data/gsm8k_prepared/train.jsonl", "max_steps": args.steps,
                             "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                             "precision": args.precision})
    print(cfg.to_dict())
    torch.manual_seed(cfg.seed)
    start = time.time()
    try:
        model = load_model(cfg, model_id=MODEL_ID, revision=MODEL_REVISION)
        if args.precision == "bf16":
            model.to(torch.bfloat16)  # AdamW states take the parameters' dtype, so they become bf16 too
        describe(model)
        tokenizer = formatting.load_tokenizer(MODEL_ID, MODEL_REVISION)
        stats = train(model, cfg, tokenizer, run_dir=None)  # None = no checkpoints
        result, seconds = "fits", stats["seconds"]
        fields = dict(updates=stats["n_steps"], s_per_update=round(stats["seconds"] / stats["n_steps"], 2),
                      peak_gpu_gb=round(stats["peak_gb"], 2))
    except torch.cuda.OutOfMemoryError as e:
        peak = torch.cuda.max_memory_allocated() / GB
        print(f"OUT OF MEMORY (peak allocated before failing {peak:.2f} GB): {str(e)[:200]}")
        result, seconds = "OOM", time.time() - start
        fields = dict(peak_gpu_gb=f">{peak:.2f}")

    suffix = "-bf16" if args.precision == "bf16" else ""
    log_run(f"memory-{args.method}{suffix}-1.7b", "memory", seconds, method=args.method,
            model=MODEL_ID.split("/")[-1] + (" (4-bit NF4 + adapter)" if args.method == "qlora" else ""),
            lr=f"{cfg.lr:g}", seed=cfg.seed, gpu=torch.cuda.get_device_name(), result=result,
            notes=f"memory-only run, precision {args.precision}, {args.steps} updates, no checkpoints; revision {MODEL_REVISION[:8]}"
                  + ("; seconds = until OOM, incl. load" if result == "OOM" else "; training time only"),
            **fields)


if __name__ == "__main__":
    main()
