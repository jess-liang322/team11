"""Inference latency and throughput per method, with every model generating the SAME number of tokens.

Why not reuse the speeds logged by eval_gsm8k.py: there, each model stops when its answer ends,
and a batch runs until its longest answer is done, so speed depends on answer length (fine-tuned
models write ~90 tokens, untrained ~190). Here min_new_tokens = max_new_tokens, so every model
writes exactly --new-tokens tokens for the same prompts, and only the method's speed differs.

This is a proxy for serving cost, not the trained checkpoints' natural answer latency: every model
writes the same fixed length, and untrained adapters stand in for trained ones (same shapes, same work).
$ per 1M tokens assumes a GPU kept busy at the measured rate (no idle time or other infrastructure).

Three ways to serve the model (trained values don't change speed, only the shapes do, so the
untrained model with the same layers stands in for each trained one):
  bf16   plain bf16 model, no adapters = a full-FT model, or LoRA merged into the base (Week 7)
  lora   bf16 base + separate LoRA adapter (unmerged, as when one base serves many adapters)
  qlora  4-bit NF4 base + adapter, as QLoRA is evaluated (never merged)

Usage (VM, tmux, venv active, repo root; ~5 min per model):
    python scripts/bench_inference.py --serve bf16
    python scripts/bench_inference.py --serve lora
    python scripts/bench_inference.py --serve qlora
Writes results/inference/<serve>.json and a row in results/runs.csv.
"""
import argparse
import json
import time

import torch

from team11 import formatting
from team11.modeling import load_for_eval, load_model
from team11.runlog import USD_PER_HOUR, log_run
from team11.training import TrainConfig

GB = 1e9


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--serve", required=True, choices=["bf16", "lora", "qlora"])
    p.add_argument("--new-tokens", type=int, default=128, help="tokens generated per prompt, the same for all")
    p.add_argument("--latency-prompts", type=int, default=16, help="prompts answered one at a time (batch 1)")
    p.add_argument("--batch-size", type=int, default=128, help="batch for throughput (same as evaluation)")
    p.add_argument("--repeats", type=int, default=5, help="timed throughput batches (median reported)")
    return p.parse_args()


def load(serve):
    if serve == "bf16":  # same layers as a full-FT checkpoint, stored in bf16 as it would be served
        model = load_model(TrainConfig(method="full", lr=0.0)).to(torch.bfloat16)
    else:  # untrained adapter (B = 0): same shapes and same work per token as a trained one
        model, _, _ = load_for_eval(baseline="bf16" if serve == "lora" else "4bit")
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):  # same guard as eval_gsm8k.py
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model


@torch.inference_mode()
def timed_generate(model, tokenizer, prompts, new_tokens):
    """Generate exactly new_tokens for each prompt (one batch); returns seconds."""
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model.generate(**batch, do_sample=False, min_new_tokens=new_tokens, max_new_tokens=new_tokens,
                       temperature=None, top_p=None, top_k=None, pad_token_id=formatting.pad_token_id(tokenizer))
    torch.cuda.synchronize()
    return time.perf_counter() - start


def usd_per_million_tokens(tokens_per_s, usd_per_hour):
    """Cost of generating 1M tokens if the GPU is kept busy at this rate."""
    return usd_per_hour / (tokens_per_s * 3600) * 1e6


def main():
    args = parse_args()
    tokenizer = formatting.load_tokenizer()
    tokenizer.padding_side = "left"
    rows = formatting.load_jsonl(formatting.find_repo_root() / "data/gsm8k_prepared/evaluation/test.jsonl")
    prompts = [formatting.render_prompt(tokenizer, r) for r in rows[:args.batch_size]]
    model = load(args.serve)

    timed_generate(model, tokenizer, prompts[:2], 8)  # warm-up: first CUDA calls are slow
    torch.cuda.reset_peak_memory_stats()

    # Latency: one request at a time, as a single user would see it.
    lat = [timed_generate(model, tokenizer, [p], args.new_tokens) for p in prompts[:args.latency_prompts]]
    lat_s = sorted(lat)[len(lat) // 2]  # median
    # Throughput: full batches, as a busy server would run; repeated, median reported.
    batch_runs = [timed_generate(model, tokenizer, prompts, args.new_tokens) for _ in range(args.repeats)]
    batch_s = sorted(batch_runs)[len(batch_runs) // 2]
    tokens_per_s = len(prompts) * args.new_tokens / batch_s
    tps_runs = sorted(len(prompts) * args.new_tokens / t for t in batch_runs)

    result = {
        "serve": args.serve, "new_tokens": args.new_tokens,
        "latency_s_median": lat_s, "latency_ms_per_token": 1000 * lat_s / args.new_tokens,
        "latency_s_all": lat, "batch_size": len(prompts), "throughput_tokens_per_s": tokens_per_s,
        "throughput_runs_tokens_per_s": tps_runs, "repeats": args.repeats,
        "usd_per_million_tokens": {k: usd_per_million_tokens(tokens_per_s, v) for k, v in USD_PER_HOUR.items()},
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / GB, "gpu": torch.cuda.get_device_name(),
    }
    out = formatting.find_repo_root() / "results" / "inference"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.serve}.json").write_text(json.dumps(result, indent=2))

    print(f"\n{args.serve}: batch 1 = {lat_s:.2f} s per {args.new_tokens}-token answer "
          f"({result['latency_ms_per_token']:.1f} ms/token); batch {len(prompts)} = {tokens_per_s:.0f} tokens/s "
          f"(range {tps_runs[0]:.0f}-{tps_runs[-1]:.0f} over {args.repeats} runs); "
          f"${result['usd_per_million_tokens']['spot']:.3f} per 1M tokens on Spot; "
          f"peak GPU {result['peak_gpu_gb']:.2f} GB")
    log_run(f"bench-inference-{args.serve}", "bench_inference", sum(lat) + sum(batch_runs), method=args.serve,
            gpu=result["gpu"], peak_gpu_gb=round(result["peak_gpu_gb"], 2),
            result=f"{lat_s:.2f} s/answer at batch 1; {tokens_per_s:.0f} tokens/s at batch {len(prompts)}",
            notes=f"{args.new_tokens} new tokens per prompt, forced; GSM8K test prompts; "
                  f"throughput median of {args.repeats} batches, range {tps_runs[0]:.0f}-{tps_runs[-1]:.0f}")


if __name__ == "__main__":
    main()
