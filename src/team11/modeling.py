"""Load, save and reload models for every method. Used by training AND evaluation,
so a checkpoint is always rebuilt exactly the way it was trained.

Checkpoint = the trainable weights only (+ config.json):
  full FT      -> every weight (fp32)
  LoRA / QLoRA -> the adapter weights only; the frozen base is re-created from the
                  pinned Hugging Face revision (QLoRA: re-quantized to the same 4-bit NF4),
                  so QLoRA is evaluated as 4-bit base + adapter, never merged.
NeMo and bitsandbytes are imported inside functions, so the Mac tests can import this file.
"""
import json
import subprocess
from pathlib import Path

from team11 import formatting
from team11.training import TrainConfig

# Same model flags for every method (docs/decisions.md, Nov 25).
SHARED = dict(
    revision=formatting.MODEL_REVISION, force_hf=True, attn_implementation="sdpa",
    use_liger_kernel=False, use_sdpa_patching=False,
)


def load_model(cfg, model_id=formatting.MODEL_ID, revision=formatting.MODEL_REVISION):
    """Fresh model for one method (default Qwen3-0.6B; memory runs pass Qwen3-1.7B).
    Precision rule: trainable weights fp32, frozen weights bf16 (QLoRA: 4-bit NF4),
    compute in bf16 autocast."""
    import torch
    from transformers import BitsAndBytesConfig
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components._peft.lora import PeftConfig

    kwargs = dict(SHARED, revision=revision)
    if cfg.method == "full":
        kwargs["dtype"] = torch.float32  # every weight is trainable, so every weight is fp32
    else:
        kwargs["dtype"] = torch.bfloat16  # frozen base
        kwargs["peft_config"] = PeftConfig(
            target_modules=[f"*.{name}" for name in cfg.lora_targets],
            dim=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=0.0,
            lora_dtype=torch.float32, use_memory_efficient_lora=False, use_triton=False,
        )
    if cfg.method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_storage=torch.bfloat16,
        )

    model = NeMoAutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if next(model.parameters()).device.type != "cuda":
        model = model.to("cuda")  # bitsandbytes quantizes when weights move to the GPU
    model.config.use_cache = False  # the KV cache is only useful for generation
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for p in model.parameters():  # precision rule, enforced whatever the loader did
        if p.requires_grad:
            p.data = p.data.float()
    return model


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_checkpoint(model, cfg, step, folder):
    """Save trainable weights + the config that produced them."""
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(weights, folder / "trainable.pt")
    info = {"config": cfg.to_dict(), "step": step, "git_commit": git_commit(),
            "model_id": formatting.MODEL_ID, "model_revision": formatting.MODEL_REVISION}
    (folder / "config.json").write_text(json.dumps(info, indent=2))


def load_checkpoint(folder):
    """Rebuild the model a checkpoint came from. Fails loudly if any saved weight doesn't fit."""
    import torch

    folder = Path(folder)
    info = json.loads((folder / "config.json").read_text())
    c = info["config"]
    c["lora_targets"] = tuple(c["lora_targets"])
    c["checkpoints"] = tuple(c["checkpoints"])
    cfg = TrainConfig(**c)
    model = load_model(cfg)
    weights = torch.load(folder / "trainable.pt", map_location="cuda")
    result = model.load_state_dict(weights, strict=False)
    assert not result.unexpected_keys, f"saved weights the model doesn't have: {result.unexpected_keys[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = trainable - set(weights)
    assert not missing, f"trainable weights with no saved value: {sorted(missing)[:5]}"
    return model, cfg, info


def load_for_eval(checkpoint=None, baseline=None):
    """Model to evaluate: a checkpoint folder, or an untrained baseline ("bf16" or "4bit").

    Baselines are the LoRA / QLoRA model with untrained adapters (B = 0), so the output is
    exactly the base model's, through the same code path as every checkpoint.
    Returns (model, name, info); name is used for the results folder.
    """
    if checkpoint:
        model, cfg, info = load_checkpoint(checkpoint)
        if cfg.method == "full":
            # Full FT trains fp32 master weights; evaluate in bf16 like the bf16 baseline and the
            # LoRA base. In fp32 the KV cache doubles and GSM8K at batch 128 runs out of memory
            # on the L4 (Nov 30: OOM at 21.7 of 22 GB).
            import torch
            model = model.to(torch.bfloat16)
            info = {**info, "eval_dtype": "bf16"}
        folder = Path(checkpoint)
        return model, f"{folder.parent.name}-{folder.name}", info
    if baseline not in ("bf16", "4bit"):
        raise ValueError(f"baseline must be 'bf16' or '4bit', got {baseline!r}")
    method = "qlora" if baseline == "4bit" else "lora"
    model = load_model(TrainConfig(method=method, lr=0.0))
    return model, f"base-{baseline}", {"baseline": baseline}
