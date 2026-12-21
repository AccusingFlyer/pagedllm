#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "pagedllm/config.h"

namespace pagedllm {

// Keys and values of every position processed so far, one growing array per
// layer, each [positions, kv_heads, head_dim].
struct CpuKvCache {
  std::vector<std::vector<float>> k, v;
  std::size_t length = 0;
};

// FP32 Qwen2 model on the CPU: the correctness baseline for the CUDA engine.
class CpuModel {
 public:
  // Reads config.json and model.safetensors from dir.
  static CpuModel load(const std::string& dir);

  // Appends tokens to the sequence held in cache. Returns logits
  // [tokens, vocab], or only the last row when last_only is set.
  std::vector<float> forward(const std::vector<std::int64_t>& tokens, CpuKvCache& cache,
                             bool last_only) const;

  // Greedy decoding. Stops after max_new tokens or after producing eos
  // (negative = never stop early).
  std::vector<std::int64_t> generate(const std::vector<std::int64_t>& prompt, std::size_t max_new,
                                     std::int64_t eos) const;

  const ModelConfig& config() const { return config_; }

 private:
  struct Layer {
    std::vector<float> input_norm, post_norm;
    std::vector<float> q, q_bias, k, k_bias, v, v_bias, o;
    std::vector<float> gate, up, down;
  };
  ModelConfig config_{};
  std::vector<float> embed_, final_norm_, lm_head_;  // lm_head_ is empty when tied to embed_
  std::vector<Layer> layers_;
};

}  // namespace pagedllm
