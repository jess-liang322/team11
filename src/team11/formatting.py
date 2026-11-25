"""How GSM8K examples become model text and tokens. Shared by training and evaluation.

Training and evaluation must format prompts identically; notebook 01 and
tests/test_formatting.py check that our training text is a prefix of Qwen's own
chat template.
"""
import json
import re
from decimal import Decimal
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
CHAT_OPTIONS = {"enable_thinking": False}  # Qwen3 thinking mode off

INSTRUCTION = (
    "Solve the math problem. Show your work and put the final answer "
    "on its own line as: Final answer: <number>."
)


def find_repo_root(start=None):
    """Walk up from the current folder until we find the repo's .git folder."""
    here = Path(start or Path.cwd()).resolve()
    for folder in [here, *here.parents]:
        if (folder / ".git").exists():
            return folder
    raise FileNotFoundError("Run this from inside the team11 repo.")


def load_jsonl(path):
    # Read line by line: str.splitlines() would also split on the U+2028
    # character that appears inside one GSM8K training question.
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_example(raw, split, index):
    """Turn one raw GSM8K row into our prompt/completion format."""
    work, separator, raw_number = raw["answer"].rpartition("####")
    if not separator:
        raise ValueError(f"Missing final answer in {split} example {index}")

    number = format(Decimal(raw_number.strip().replace(",", "")).normalize(), "f")
    question = raw["question"].strip()
    row = {
        "id": f"gsm8k-{split}-{index:05d}",
        "question": question,
        "prompt": [{"role": "user", "content": f"{INSTRUCTION}\n\n{question}"}],
        "final_answer": number,
    }

    # Keep the reference number for grading, but omit worked solutions from test.
    if split != "test":
        solution = re.sub(r"<<[^<>]*>>", "", work).strip()
        row["completion"] = [
            {"role": "assistant", "content": f"{solution}\nFinal answer: {number}"}
        ]
    return row


def load_tokenizer(model_id=MODEL_ID, revision=MODEL_REVISION):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def render_prompt(tokenizer, row):
    """The exact text the model sees before it starts answering."""
    return tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True, **CHAT_OPTIONS
    )


def encode_training_row(tokenizer, row):
    """Token IDs plus labels; -100 means "don't score this token" (the question)."""
    question_tokens = tokenizer(render_prompt(tokenizer, row), add_special_tokens=False)["input_ids"]
    answer_tokens = tokenizer(row["completion"][0]["content"], add_special_tokens=False)["input_ids"]
    answer_tokens.append(tokenizer.eos_token_id)

    return {
        "input_ids": question_tokens + answer_tokens,
        "labels": [-100] * len(question_tokens) + answer_tokens,
    }


def pad_token_id(tokenizer):
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def make_batch(examples, pad_id):
    """Pad encoded examples to the same length (right padding, labels -100)."""
    import torch

    width = max(len(example["input_ids"]) for example in examples)
    ids, labels, masks = [], [], []
    for example in examples:
        n = len(example["input_ids"])
        padding = width - n
        ids.append(example["input_ids"] + [pad_id] * padding)
        labels.append(example["labels"] + [-100] * padding)
        masks.append([1] * n + [0] * padding)

    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
    }
