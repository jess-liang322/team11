"""MMLU scored by log-likelihood, in lm-evaluation-harness's MMLU format (5-shot, plain text).

Why log-likelihood: the model never has to write an answer, so a fine-tuned model that
changed its writing style is not counted as having forgotten facts (professor's point 5).
Why no chat template: it measures stored knowledge the same way for every model.
Prompt (as in the harness):
    The following are multiple choice questions (with answers) about <subject>.

    <dev question 1>\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer: B

    ... (5 dev examples of the same subject) ...

    <test question>\nA. ..\nB. ..\nC. ..\nD. ..\nAnswer:
Prediction = the letter among " A"/" B"/" C"/" D" with the highest log-probability next.
"""
from collections import defaultdict

MMLU_REPO = "cais/mmlu"
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"  # pinned Nov 26 (MIT licence)
LETTERS = "ABCD"


def load_split(split):
    """'test' (14,042 questions) or 'dev' (5 per subject, the few-shot examples)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MMLU_REPO, f"all/{split}-00000-of-00001.parquet",
                           repo_type="dataset", revision=MMLU_REVISION)
    return pq.read_table(path).to_pylist()  # dicts: question, subject, choices, answer (0-3)


def format_question(row, with_answer):
    text = row["question"].strip()
    text += "".join(f"\n{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"]))
    text += "\nAnswer:"
    if with_answer:
        text += " " + LETTERS[row["answer"]]
    return text


def build_prompts(test_rows, dev_rows, shots=5):
    """One prompt per test row: subject header + `shots` dev examples of that subject + the question."""
    dev_by_subject = defaultdict(list)
    for row in dev_rows:
        dev_by_subject[row["subject"]].append(row)
    prompts = []
    for row in test_rows:
        examples = dev_by_subject[row["subject"]][:shots]
        assert len(examples) == shots, f"not enough dev examples for {row['subject']}"
        header = f"The following are multiple choice questions (with answers) about {row['subject'].replace('_', ' ')}.\n\n"
        prompts.append(header + "".join(format_question(e, True) + "\n\n" for e in examples)
                       + format_question(row, False))
    return prompts


def letter_token_ids(tokenizer):
    """Token ids of " A", " B", " C", " D"; each must be exactly one token."""
    ids = [tokenizer.encode(" " + letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(i) == 1 for i in ids), f"letters are not single tokens: {ids}"
    return [i[0] for i in ids]


def score_prompts(model, tokenizer, prompts, batch_size=16, device="cuda"):
    """Log-probabilities of the four letters after each prompt: [[lp_A, lp_B, lp_C, lp_D], ...].

    Left padding + explicit position ids, and only the last position's logits are computed
    (logits_to_keep=1): a full vocabulary of logits for every token would not fit in memory.
    """
    import torch

    letter_ids = letter_token_ids(tokenizer)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # similar lengths together
    results = [None] * len(prompts)
    old_side, tokenizer.padding_side = tokenizer.padding_side, "left"
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            enc = tokenizer([prompts[i] for i in ids], return_tensors="pt", padding=True,
                            add_special_tokens=False).to(device)
            positions = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                               position_ids=positions, logits_to_keep=1, use_cache=False).logits
            logp = logits[:, -1].float().log_softmax(-1)[:, letter_ids].cpu()
            for i, row in zip(ids, logp):
                results[i] = row.tolist()
            if (start // batch_size) % 50 == 0:
                print(f"  {min(start + batch_size, len(prompts))}/{len(prompts)} scored", flush=True)
    tokenizer.padding_side = old_side
    return results
