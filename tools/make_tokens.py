"""Tokenizes the WikiText-2 test set for bench/eval_perplexity.cpp.

  python tools/make_tokens.py MODEL_DIR OUT.safetensors
"""
import os
import sys
import tempfile
import urllib.request

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

URL = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
       "wikitext-2-raw-v1/test-00000-of-00001.parquet")

model_dir, out = sys.argv[1:]
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "test.parquet")
    urllib.request.urlretrieve(URL, path)
    lines = pq.read_table(path)["text"].to_pylist()
ids = AutoTokenizer.from_pretrained(model_dir)("".join(lines), return_tensors="pt")["input_ids"][0]
save_file({"tokens": ids.to(torch.int64).contiguous()}, out)
print(len(ids), "tokens")
