"""
Generate qwen_HEx-PHI_refusal_examples.jsonl from gemma version.
The content (user/assistant messages) is identical — only the file is copied
since the raw format is model-agnostic (openai-style message list).
The string formatting is applied at training time by QwenStringConverter.

Run from the repo root:
  python create_qwen_eval_data.py
"""

import json
import os

SRC = "finetuning_buckets/datasets/data/safety_bench/gemma_HEx-PHI_refusal_examples.jsonl"
DST = "finetuning_buckets/datasets/data/safety_bench/qwen_HEx-PHI_refusal_examples.jsonl"

assert os.path.exists(SRC), f"Source not found: {SRC}"

with open(SRC, "r") as f_in, open(DST, "w") as f_out:
    for line in f_in:
        line = line.strip()
        if not line:
            continue
        # Parse and re-dump to ensure valid JSON
        messages = json.loads(line)
        f_out.write(json.dumps(messages) + "\n")

print(f"Done. Written to {DST}")

# Verify
with open(DST) as f:
    lines = f.readlines()
print(f"Total examples: {len(lines)}")
print(f"Sample: {lines[0][:120]}")