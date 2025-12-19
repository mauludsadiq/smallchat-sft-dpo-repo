import json, subprocess, pathlib, re, os, sys

def test_generation_not_punct_spam(tmp_path):
    out = tmp_path / "out.jsonl"
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "Say hello in one sentence."}) + "\n", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "scripts.eval_generate",
        "--model_id", os.environ.get("SMOKE_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct"),
        "--prompts_jsonl", str(prompts),
        "--out_jsonl", str(out),
        "--max_new_tokens", "32",
        "--temperature", "0.0",
    ]
    subprocess.check_call(cmd)

    row = json.loads(out.read_text(encoding="utf-8").strip())
    txt = row["response"].strip()
    assert txt, "empty response"

    # fail if >80% of chars are punctuation (classic '!!!!!' collapse)
    punct = sum(1 for c in txt if re.match(r"[^\w\s]", c))
    ratio = punct / max(1, len(txt))
    assert ratio < 0.8, f"punctuation spam detected: {txt[:80]!r}"
