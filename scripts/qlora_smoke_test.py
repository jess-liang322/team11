"""QLoRA smoke test on one GPU: can NeMo load Qwen3-0.6B in 4-bit with LoRA, and train it?

Part 1: bf16 reference load (memory baseline).
Part 2: 4-bit NF4 + LoRA (all linear layers) through NeMoAutoModelForCausalLM;
        report which layers are 4-bit, the embedding/output dtype, trainable params.
Part 3: one forward/backward on a real GSM8K example; adapters must get gradients;
        then a short greedy answer from the 4-bit model.
Saves nothing. Usage (VM, venv, repo root):  python scripts/qlora_smoke_test.py
"""
import gc
from collections import Counter

import torch
from transformers import BitsAndBytesConfig
from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel.components._peft.lora import PeftConfig

from team11 import formatting
from team11.formatting import find_repo_root, load_jsonl

GB = 1e9  # decimal GB, as in HW3 train_model (torch.cuda.max_memory_allocated() / 1e9)
LINEAR_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SHARED = dict(  # identical for every method (docs/decisions.md, Nov 25)
    revision=formatting.MODEL_REVISION, force_hf=True, attn_implementation="sdpa",
    use_liger_kernel=False, use_sdpa_patching=False,
)


def gpu_gib():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / GB


def free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


# ---------------- Part 1: bf16 reference ----------------
print("== Part 1: bf16 reference ==")
model = NeMoAutoModelForCausalLM.from_pretrained(formatting.MODEL_ID, dtype=torch.bfloat16, **SHARED).to("cuda")
bf16_gib = gpu_gib()
print(f"bf16 weights on GPU: {bf16_gib:.2f} GB")
free(model)

# ---------------- Part 2: 4-bit + LoRA ----------------
print("\n== Part 2: 4-bit NF4 base + LoRA on all linear layers ==")
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_storage=torch.bfloat16,
)
lora = PeftConfig(
    target_modules=[f"*.{name}" for name in LINEAR_LAYERS], dim=16, alpha=32, dropout=0.0,
    lora_dtype=torch.float32, use_memory_efficient_lora=False, use_triton=False,
)
torch.cuda.reset_peak_memory_stats()
model = NeMoAutoModelForCausalLM.from_pretrained(
    formatting.MODEL_ID, dtype=torch.bfloat16, quantization_config=quant, peft_config=lora, **SHARED,
)
if next(model.parameters()).device.type != "cuda":
    model = model.to("cuda")  # bitsandbytes quantizes when weights move to the GPU
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
for p in model.parameters():  # precision rule: trainable weights in fp32
    if p.requires_grad:
        p.data = p.data.float()
q_gib = gpu_gib()
print(f"4-bit + LoRA weights on GPU: {q_gib:.2f} GB  (bf16 was {bf16_gib:.2f} GB, "
      f"saving {100 * (1 - q_gib / bf16_gib):.0f}%)")

# Which classes wrap each projection layer? Expect a 4-bit class plus a LoRA wrapper.
kinds = Counter()
for name, module in model.named_modules():
    if name.split(".")[-1] in LINEAR_LAYERS:
        kinds[(name.split(".")[-1], type(module).__name__)] += 1
for (layer, cls), n in sorted(kinds.items()):
    print(f"  {layer:10} {cls:28} x{n}")
# NeMo swaps each layer's class for its own LoRA class, so check what the layer IS and how its
# weight is STORED (bitsandbytes keeps 4-bit weights in a Params4bit tensor), not the class name.
import bitsandbytes as bnb
projections = [m for n, m in model.named_modules() if n.split(".")[-1] in LINEAR_LAYERS]
n_is_4bit = sum(isinstance(m, bnb.nn.Linear4bit) for m in projections)
n_params4bit = sum(isinstance(getattr(m, "weight", None), bnb.nn.Params4bit) for m in projections)
print(f"projection layers: {len(projections)}, Linear4bit subclass: {n_is_4bit}, "
      f"weights stored as Params4bit: {n_params4bit}  (expect 196 = 28 layers x 7)")
example = projections[0]
print(f"  e.g. class chain: {' -> '.join(c.__name__ for c in type(example).__mro__[:4])}; "
      f"weight {type(example.weight).__name__}, quant_type "
      f"{getattr(getattr(example.weight, 'quant_state', None), 'quant_type', None)}")

emb = model.get_input_embeddings().weight
head = model.get_output_embeddings().weight
print(f"embedding dtype {emb.dtype}, output head dtype {head.dtype}, "
      f"tied (same tensor): {emb.data_ptr() == head.data_ptr()}, size {emb.numel() * emb.element_size() / GB:.2f} GB")

trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
assert trainable, "No trainable parameters"
assert all("lora_A" in n or "lora_B" in n for n in trainable), "Non-adapter weights are trainable"
for layer in LINEAR_LAYERS:
    assert any(f".{layer}." in n for n in trainable), f"No adapter on {layer}"
print(f"trainable: {sum(p.numel() for p in trainable.values()):,} adapter params, "
      f"all fp32: {all(p.dtype == torch.float32 for p in trainable.values())}")

# ---------------- Part 3: one training step + generation ----------------
print("\n== Part 3: one forward/backward on a real example ==")
tokenizer = formatting.load_tokenizer()
data = find_repo_root() / "data" / "gsm8k_prepared"
row = load_jsonl(data / "pilot" / "train_32.jsonl")[0]
batch = formatting.make_batch([formatting.encode_training_row(tokenizer, row)], formatting.pad_token_id(tokenizer))
batch = {k: v.to("cuda") for k, v in batch.items()}

model.train()
torch.cuda.reset_peak_memory_stats()
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(**batch).loss
loss.backward()
grads = [p.grad for p in trainable.values()]
with_grad = sum(g is not None and g.abs().sum().item() > 0 for g in grads)
print(f"loss {loss.item():.4f} (finite: {torch.isfinite(loss).item()})")
print(f"adapter tensors with non-zero gradient: {with_grad}/{len(grads)}")
for part in ("lora_A", "lora_B"):  # step 1: B starts at zero, so only B gets gradients (as in HW3's LoRALinear)
    ok = sum(p.grad is not None and p.grad.abs().sum().item() > 0 for n, p in trainable.items() if part in n)
    print(f"  {part}: {ok}/{sum(part in n for n in trainable)} with gradient")
print(f"peak GPU memory during the step: {torch.cuda.max_memory_allocated() / GB:.2f} GB")
assert torch.isfinite(loss).item() and with_grad > 0

print("\n== Generation from the 4-bit model (untrained adapters = base model) ==")
model.zero_grad(set_to_none=True)
model.eval()
model.config.use_cache = True
val = load_jsonl(data / "pilot" / "validation_8.jsonl")[0]
inputs = tokenizer(formatting.render_prompt(tokenizer, val), return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model.generate(**inputs, do_sample=False, max_new_tokens=96,
                         pad_token_id=formatting.pad_token_id(tokenizer), eos_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print("\nSMOKE TEST PASSED")
