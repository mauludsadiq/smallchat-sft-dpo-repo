import json
from pathlib import Path


def test_example_sft_schema_exists():
    p = Path("data/examples/sft_train.example.jsonl")
    assert p.exists()
    row = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert "messages" in row
    assert row["messages"][0]["role"] in ("system","user","assistant")


def test_example_dpo_schema_exists():
    p = Path("data/examples/dpo_train.example.jsonl")
    assert p.exists()
    row = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
    assert set(row.keys()) >= {"prompt","chosen","rejected"}
