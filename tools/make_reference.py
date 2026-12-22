"""Writes Hugging Face reference outputs for tests/test_reference.cpp.

  python tools/make_reference.py MODEL_DIR OUT.safetensors   real model, fixed prompts
  python tools/make_reference.py --tiny OUT_DIR              tiny random model for CI

Runs in FP32 on the CPU. Needs torch, transformers and safetensors.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Once upon a time, in a village by the sea,",
    "机器学习是",
    "Q: What is 17 * 23?\nA:",
    "The three laws of thermodynamics state that " + "energy is conserved, entropy increases, and " * 12,
]
CHATS = [
    "Explain what a KV cache does in one paragraph.",
    "Write a haiku about graphics cards.",
]
MAX_NEW = 32


@torch.no_grad()
def reference(model, prompts, eos):
    out = {}
    for i, prompt in enumerate(prompts):
        # A plain argmax loop: model.generate() would apply the repetition
        # penalty from generation_config.json even with sampling off.
        ids, greedy, cache = torch.tensor([prompt]), [], None
        while len(greedy) < MAX_NEW:
            step = model(ids, past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            greedy.append(int(step.logits[0, -1].argmax()))
            if greedy[-1] == eos:
                break
            ids = torch.tensor([[greedy[-1]]])
        logits = model(torch.tensor([prompt + greedy[:-1]])).logits[0]
        out[f"{i}.prompt"] = torch.tensor(prompt)
        out[f"{i}.greedy"] = torch.tensor(greedy)
        out[f"{i}.logits"] = logits.float().contiguous()
    return out


def tiny_tokenizer(path):
    """Printable ASCII, space, newline, two merges and the special tokens."""
    symbols = {32: "\u0120", 10: "\u010a"}
    vocab = {symbols.get(b, chr(b)): i for i, b in enumerate([10, *range(32, 127)])}
    vocab |= {"th": len(vocab), "the": len(vocab) + 1}
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    added = [{"id": len(vocab) + i, "content": s, "special": True} for i, s in enumerate(special)]
    with open(path, "w") as f:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["t h", "th e"]}, "added_tokens": added}, f)


def tiny(out_dir):
    torch.manual_seed(4)  # chosen so no top-2 gap is close to rounding error
    for name, tied in [("tied", True), ("untied", False)]:
        config = Qwen2Config(
            vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
            num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=128,
            tie_word_embeddings=tied, initializer_range=0.2,
        )
        d = os.path.join(out_dir, name)
        model = Qwen2ForCausalLM(config)
        for key, param in model.named_parameters():
            if key.endswith("bias"):  # zero by default, which would hide bias bugs
                torch.nn.init.normal_(param, std=0.5)
        model.to(torch.bfloat16).save_pretrained(d)
        os.remove(os.path.join(d, "generation_config.json"))
        model = Qwen2ForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        if tied:
            tiny_tokenizer(os.path.join(d, "tokenizer.json"))
        prompts = [torch.randint(0, 128, (n,)).tolist() for n in (1, 7, 20)]
        save_file(reference(model, prompts, -1), os.path.join(d, "reference.safetensors"))


def main():
    if sys.argv[1] == "--tiny":
        return tiny(sys.argv[2])
    model_dir, out = sys.argv[1:]
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
    with open(os.path.join(model_dir, "config.json")) as f:
        eos = json.load(f)["eos_token_id"]
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    for c in CHATS:
        text = tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)
        prompts.append(tok(text)["input_ids"])
    ref = reference(model, prompts, eos)
    save_file(ref, out)
    for i in range(len(prompts)):
        print(i, repr(tok.decode(ref[f"{i}.greedy"].tolist())))


main()
