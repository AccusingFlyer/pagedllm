"""Compares src/tokenizer.cpp with Hugging Face's tokenizer on random Unicode text.

  python tools/check_tokenizer.py TEST_TOKENIZER_BINARY MODEL_DIR
"""
import random
import struct
import subprocess
import sys
import unicodedata

from transformers import AutoTokenizer

binary, model = sys.argv[1:]
random.seed(1)
texts = ["", "'S 't it's DON'T we'll '\u017f x'RE  \n\n  a\r\n b\t\tc   ", "a" * 5000, " " * 300 + "x",
         "<|im_start|>user\nhi<|im_end|>\n<|endoftext|>x"]
assigned = [c for c in map(chr, range(0x110000)) if unicodedata.category(c) not in ("Cn", "Cs", "Co")]
spaces = [c for c in assigned if c.isspace()] + list(" \n\r\t'") * 4
common = ["'s", "'LL", " the", "12", "\u4f60\u597d", "\u00e9", "\n\n"]
for _ in range(20000):
    text = ""
    for _ in range(random.choice([1, 3, 10, 40])):
        r = random.random()
        text += (random.choice(spaces) if r < 0.3 else random.choice(assigned) if r < 0.5
                 else chr(random.randrange(32, 127)) if r < 0.8 else random.choice(common))
    texts.append(unicodedata.normalize("NFC", text))

data = b"".join(struct.pack("<I", len(b)) + b for b in (t.encode() for t in texts))
lines = subprocess.run([binary, model + "/tokenizer.json", "--stdin"], input=data, capture_output=True, check=True).stdout
got = [[int(i) for i in line.split()] for line in lines.decode().split("\n")[:-1]]
want = AutoTokenizer.from_pretrained(model)(texts)["input_ids"]
bad = [ascii(t)[:200] for t, g, w in zip(texts, got, want) if g != w]
print(f"{len(texts)} texts, {sum(map(len, want))} tokens, {len(bad)} mismatches")
for t in bad[:5]:
    print(" ", t)
sys.exit(bool(bad) or len(got) != len(texts))
