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

# Models a run can use. A run's model is stored in its TrainConfig.extra ("model_id", "model_revision"),
# so every checkpoint is rebuilt on the model it was trained on. Runs without it are Qwen3-0.6B.
MODELS = {
    "0.6b": (formatting.MODEL_ID, formatting.MODEL_REVISION),
    "1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),  # same pin as scripts/memory_run.py
}


def model_of(cfg):
    """(model_id, revision) a TrainConfig was trained on; Qwen3-0.6B for every run made before Dec 6."""
    return (cfg.extra.get("model_id", formatting.MODEL_ID),
            cfg.extra.get("model_revision", formatting.MODEL_REVISION))


def model_extra(size):
    """The TrainConfig.extra entries that select a model, e.g. model_extra("1.7b")."""
    model_id, revision = MODELS[size]
    return {"model_id": model_id, "model_revision": revision}


def size_tag(model_id):
    """Short name used in results folders for any model other than the default, e.g. "1.7b"."""
    return next((k for k, (m, _) in MODELS.items() if m == model_id), model_id.split("/")[-1])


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
    model_id, revision = model_of(cfg)
    info = {"config": cfg.to_dict(), "step": step, "git_commit": git_commit(),
            "model_id": model_id, "model_revision": revision}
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
    model = load_model(cfg, *model_of(cfg))
    weights = torch.load(folder / "trainable.pt", map_location="cuda")
    result = model.load_state_dict(weights, strict=False)
    assert not result.unexpected_keys, f"saved weights the model doesn't have: {result.unexpected_keys[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = trainable - set(weights)
    assert not missing, f"trainable weights with no saved value: {sorted(missing)[:5]}"
    return model, cfg, info


def load_for_eval(checkpoint=None, baseline=None, model="0.6b"):
    """Model to evaluate: a checkpoint folder, or an untrained baseline ("bf16" or "4bit").

    `model` picks the baseline's size ("0.6b" or "1.7b"); a checkpoint always uses the model it was
    trained on. Results of models other than 0.6B get a size tag ("base-bf16-1.7b",
    "1.7b-lora_lr0.0002_s0-step435") so they can never mix with the 0.6B results.

    Baselines are the LoRA / QLoRA model with untrained adapters (B = 0), so the output is
    exactly the base model's, through the same code path as every checkpoint.
    Returns (model, name, info); name is used for the results folder.
    """
    if checkpoint:
        net, cfg, info = load_checkpoint(checkpoint)  # full FT: fp32 weights (decisions.md, Dec 1)
        folder = Path(checkpoint)
        name = f"{folder.parent.name}-{folder.name}"
        model_id = model_of(cfg)[0]
        if model_id != formatting.MODEL_ID and not name.startswith(size_tag(model_id)):
            name = f"{size_tag(model_id)}-{name}"
        return net, name, info
    if baseline not in ("bf16", "4bit"):
        raise ValueError(f"baseline must be 'bf16' or '4bit', got {baseline!r}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, got {model!r}")
    method = "qlora" if baseline == "4bit" else "lora"
    cfg = TrainConfig(method=method, lr=0.0, extra=model_extra(model))
    net = load_model(cfg, *model_of(cfg))
    name = f"base-{baseline}" + ("" if model == "0.6b" else f"-{model}")
    model_id, revision = MODELS[model]
    return net, name, {"baseline": baseline, "model_id": model_id, "model_revision": revision}
