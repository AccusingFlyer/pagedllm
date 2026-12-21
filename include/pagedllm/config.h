#pragma once
#include <cstddef>
#include <string>

namespace pagedllm {

// Model dimensions, read from the model's config.json.
struct ModelConfig {
  std::size_t vocab_size;
  std::size_t hidden_size;
  std::size_t intermediate_size;
  std::size_t num_layers;
  std::size_t num_heads;     // query heads
  std::size_t num_kv_heads;  // key/value heads; each serves num_heads / num_kv_heads queries
  std::size_t head_dim;
  std::size_t max_positions;
  float rms_norm_eps;
  double rope_theta;
  bool tie_word_embeddings;  // output layer reuses the embedding matrix

  // Throws if the file is invalid or describes a model this engine would get wrong.
  static ModelConfig load(const std::string& path);
  static ModelConfig parse(const std::string& json_text);
};

}  // namespace pagedllm
