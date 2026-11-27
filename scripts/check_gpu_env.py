"""Check that a GPU machine is ready for training. Changes nothing; only tests and reports.

Usage (on the VM, inside the venv):  python scripts/check_gpu_env.py
Each check prints PASS or FAIL; a FAIL prints the error so it can be fixed.
"""
import sys
import traceback
from importlib.metadata import version

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((name, True))
        print(f"PASS  {name}" + (f": {detail}" if detail else ""))
    except Exception as error:
        results.append((name, False))
        print(f"FAIL  {name}: {type(error).__name__}: {error}")
        traceback.print_exc(limit=2)


print("Python", sys.version.split()[0])
for package in ["torch", "transformers", "tokenizers", "nemo-automodel", "bitsandbytes", "triton"]:
    try:
        print(f"  {package:15} {version(package)}")
    except Exception:
        print(f"  {package:15} NOT INSTALLED")

import torch


def gpu_math():
    # Real bf16 math on the GPU proves the driver and PyTorch's CUDA libraries work together.
    assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    b = (a @ a).float().sum().item()
    assert b == b, "matmul produced NaN"
    return f"{torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}, bf16 matmul OK"


def bnb_4bit():
    # QLoRA's core: a 4-bit NF4 layer must run forward and backward on the GPU.
    import bitsandbytes as bnb
    layer = bnb.nn.Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(x).float().sum().backward()
    assert x.grad is not None
    return f"weight stored as {layer.weight.dtype} ({type(layer.weight).__name__})"


def nemo_lora_import():
    # Colab needed a one-line patch to lora_kernel.py for this import with newer Triton.
    from nemo_automodel import NeMoAutoModelForCausalLM  # noqa: F401
    from nemo_automodel.components._peft.lora import PeftConfig  # noqa: F401
    return "NeMoAutoModelForCausalLM and PeftConfig import"


def team11_code():
    from team11.grading import grade_answer
    assert grade_answer("Final answer: 18 dollars", "18") == (True, "labeled")
    return "team11 package importable"


check("GPU + bf16 math", gpu_math)
check("bitsandbytes 4-bit (QLoRA)", bnb_4bit)
check("NeMo LoRA import", nemo_lora_import)
check("team11 code", team11_code)

failed = [name for name, ok in results if not ok]
print("\nALL CHECKS PASSED" if not failed else f"\nFAILED: {', '.join(failed)}")
sys.exit(1 if failed else 0)
