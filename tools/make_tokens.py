"""Tokenizes part of WikiText-2.

  python tools/make_tokens.py MODEL_DIR OUT.safetensors test|train

"test" is for bench/eval_perplexity.cpp, "train" for src/calibrate.cpp.
"""
import os
import sys
import tempfile
import urllib.request

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

model_dir, out, split = sys.argv[1:]
url = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
       f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "text.parquet")
    urllib.request.urlretrieve(url, path)
    lines = pq.read_table(path)["text"].to_pylist()
ids = AutoTokenizer.from_pretrained(model_dir)("".join(lines), return_tensors="pt")["input_ids"][0]
save_file({"tokens": ids.to(torch.int64).contiguous()}, out)
print(split, len(ids), "tokens")
