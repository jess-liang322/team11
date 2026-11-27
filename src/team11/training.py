"""Training settings and schedule shared by full fine-tuning, LoRA and QLoRA.

Only `method` and `lr` may differ between methods (docs/decisions.md). Everything
else here is identical for all three, so the comparison is about the method,
not the setup. Defaults follow HW3 Part 2's train_model.
"""
import random
from dataclasses import asdict, dataclass, field

METHODS = ("full", "lora", "qlora")
LINEAR_LAYERS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class TrainConfig:
    method: str                      # "full", "lora" or "qlora"
    lr: float                        # tuned per method on validation.jsonl
    seed: int = 0
    epochs: float = 1.0              # fractions allowed; the LR sweep uses full epochs (decisions.md, Nov 26)
    batch_size: int = 16             # examples per optimizer update (HW3)
    micro_batch: int = 4             # examples per forward/backward; 16 / 4 = 4 accumulation steps
    max_length: int = 512            # longest GSM8K example is 483 tokens
    warmup_steps: int = 10           # HW3: 10 warm-up steps, then linear decay to 0
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    lora_rank: int = 16              # LoRA/QLoRA only; alpha = 2 * rank (HW3)
    lora_targets: tuple = LINEAR_LAYERS
    checkpoints: tuple = (0.2, 0.4, 0.6, 0.8, 1.0)   # fractions of the run (tracker: 5 per run)
    extra: dict = field(default_factory=dict)          # free-form notes, saved with the run

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.batch_size % self.micro_batch:
            raise ValueError("batch_size must be a multiple of micro_batch")
        if not 0 < self.epochs:
            raise ValueError("epochs must be positive")

    @property
    def lora_alpha(self):
        return 2 * self.lora_rank

    def to_dict(self):
        return asdict(self)


def run_name(method, lr, seed):
    """Folder name of one training run, e.g. qlora_lr0.0002_s0 (used by train, sweep and eval)."""
    return f"{method}_lr{lr:g}_s{seed}"


def lr_multiplier(step, total_steps, warmup_steps):
    """Fraction of the peak LR at optimizer step `step` (0-based): linear warm-up, then linear decay.

    Same shape as HW3: min(1, (s + 1) / warmup) * (1 - s / total).
    """
    warm = min(1.0, (step + 1) / warmup_steps) if warmup_steps > 0 else 1.0
    return warm * max(0.0, 1.0 - step / total_steps)


def example_order(n_examples, epochs, seed):
    """Indices of training examples in the order they are used.

    A fixed shuffle per (seed, epoch), as in HW3, so every seed is reproducible.
    A fractional last epoch uses the first part of that epoch's shuffle.
    """
    order = []
    full_epochs = int(epochs)
    for epoch in range(full_epochs):
        order += random.Random(seed + epoch).sample(range(n_examples), n_examples)
    remainder = epochs - full_epochs
    if remainder > 0:
        shuffled = random.Random(seed + full_epochs).sample(range(n_examples), n_examples)
        order += shuffled[: round(remainder * n_examples)]
    return order


def total_steps(n_examples, config):
    """Number of optimizer updates (a partial final batch is dropped, as in HW3)."""
    return len(example_order(n_examples, config.epochs, config.seed)) // config.batch_size


def checkpoint_steps(n_steps, fractions):
    """Optimizer steps after which to save a checkpoint (always includes the last step)."""
    steps = sorted({max(1, round(f * n_steps)) for f in fractions})
    if n_steps not in steps:
        steps.append(n_steps)
    return steps
