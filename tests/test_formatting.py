"""Training text must match Qwen's chat template, and only the answer is scored."""
from team11.formatting import (
    encode_training_row, format_example, make_batch, pad_token_id, render_prompt,
)


def test_format_example_strips_calculator_notes():
    raw = {"question": " Tom has 2 apples and buys 3. ",
           "answer": "2 + 3 = <<2+3=5>>5 apples\n#### 5"}
    row = format_example(raw, "train", 7)
    assert row["id"] == "gsm8k-train-00007"
    assert row["final_answer"] == "5"
    assert row["completion"][0]["content"] == "2 + 3 = 5 apples\nFinal answer: 5"
    assert "completion" not in format_example(raw, "test", 7)


def test_training_text_is_prefix_of_chat_template(tokenizer, train_rows):
    for row in train_rows[:50]:
        ours = render_prompt(tokenizer, row) + row["completion"][0]["content"] + tokenizer.eos_token
        reference = tokenizer.apply_chat_template(
            row["prompt"] + row["completion"], tokenize=False, enable_thinking=False
        )
        assert reference.startswith(ours), row["id"]

        ids = encode_training_row(tokenizer, row)["input_ids"]
        assert tokenizer(reference, add_special_tokens=False)["input_ids"][:len(ids)] == ids, row["id"]


def test_only_answer_is_scored(tokenizer, train_rows):
    rows = train_rows[:4]
    batch = make_batch([encode_training_row(tokenizer, r) for r in rows], pad_token_id(tokenizer))
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    for i, row in enumerate(rows):
        scored = batch["labels"][i][batch["labels"][i] != -100].tolist()
        assert scored[-1] == tokenizer.eos_token_id
        assert tokenizer.decode(scored[:-1]) == row["completion"][0]["content"]
