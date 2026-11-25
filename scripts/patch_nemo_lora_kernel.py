"""Fix NeMo AutoModel 0.7.0's LoRA kernel so it imports with Triton >= 3.9.

Bug: lora_kernel.py autotunes with key=["S", "M", "K"], but the kernel has no
argument named S. Older Triton ignored it; Triton 3.9 raises
"key contains names that are not kernel arguments: S" at import.
Fix: key=["N", "M", "K"] (same patch as the Colab pilot; NVIDIA fixed it
upstream in a later release). Only the autotune cache key changes, not the math.

Safe to run more than once. Keeps lora_kernel.py.bak. Stops if the file
looks different from what we expect.

Usage (inside the venv):  python scripts/patch_nemo_lora_kernel.py
"""
from importlib.metadata import distribution, version
from pathlib import Path

OLD = 'key=["S", "M", "K"]'
NEW = 'key=["N", "M", "K"]'

assert version("nemo-automodel") == "0.7.0", "Patch written for nemo-automodel 0.7.0 only."

path = Path(distribution("nemo-automodel").locate_file("nemo_automodel/components/_peft/lora_kernel.py"))
source = path.read_text()

if NEW in source and OLD not in source:
    print("Already patched:", path)
elif source.count(OLD) == 1:
    backup = path.with_suffix(".py.bak")
    if not backup.exists():
        backup.write_text(source)
    path.write_text(source.replace(OLD, NEW, 1))
    for cached in path.parent.glob("__pycache__/lora_kernel.*.pyc"):
        cached.unlink()
    print("Patched:", path, "\nBackup: ", backup)
else:
    raise SystemExit(f"Unexpected contents in {path}; not patching. Check it by hand.")
