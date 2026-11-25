import pytest

from team11.formatting import find_repo_root, load_jsonl

DATA = find_repo_root(__file__) / "data" / "gsm8k_prepared"


@pytest.fixture(scope="session")
def data_dir():
    if not (DATA / "manifest.json").exists():
        pytest.skip("No prepared data yet: run notebooks/01_data_prep.ipynb first.")
    return DATA


@pytest.fixture(scope="session")
def train_rows(data_dir):
    return load_jsonl(data_dir / "train.jsonl")


@pytest.fixture(scope="session")
def tokenizer():
    pytest.importorskip("transformers")
    from team11.formatting import load_tokenizer
    return load_tokenizer()  # downloads once from Hugging Face, then cached
