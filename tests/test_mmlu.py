"""MMLU prompt format (lm-evaluation-harness style). No downloads except the cached tokenizer."""
import pytest

from team11 import formatting, mmlu

ROW = {"question": " What is 2 + 2? ", "subject": "elementary_mathematics",
       "choices": ["3", "4", "5", "22"], "answer": 1}


def test_format_question():
    assert mmlu.format_question(ROW, False) == "What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 22\nAnswer:"
    assert mmlu.format_question(ROW, True).endswith("\nAnswer: B")


def test_build_prompts_header_shots_and_question():
    dev = [dict(ROW, question=f"Dev {i}?") for i in range(5)]
    [prompt] = mmlu.build_prompts([ROW], dev, shots=5)
    assert prompt.startswith("The following are multiple choice questions (with answers) about elementary mathematics.\n\n")
    assert prompt.count("Answer: B\n\n") == 5          # five solved examples
    assert prompt.endswith("What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 22\nAnswer:")


def test_build_prompts_needs_enough_shots():
    with pytest.raises(AssertionError):
        mmlu.build_prompts([ROW], [ROW] * 4, shots=5)


def test_letters_are_single_tokens():
    assert len(set(mmlu.letter_token_ids(formatting.load_tokenizer()))) == 4
