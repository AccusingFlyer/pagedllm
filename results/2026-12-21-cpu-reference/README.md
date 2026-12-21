CPU engine against Hugging Face, both FP32 on the same 4-core cloud CPU (no GPU).

- Reference: `tools/make_reference.py` with torch 2.16.0 and transformers 5.27.1.
- Weights: Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct from Hugging Face, `main` branch, 2026-12-21.
- 8 fixed prompts, up to 32 greedy tokens each. Every position is compared twice: in one pass, and through the KV cache in pieces.
- These are correctness results. Nothing here measures speed.
