#include "pagedllm/config.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "pagedllm/json.h"

namespace pagedllm {

ModelConfig ModelConfig::load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return parse(text.str());
}

ModelConfig ModelConfig::parse(const std::string& json_text) {
  const Json j = Json::parse(json_text);
  const auto require = [](bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("unsupported config.json: " + why);
  };
  const auto size = [&](const char* key) {
    const std::int64_t v = j.at(key).integer();
    require(v > 0, std::string(key) + " must be positive");
    return static_cast<std::size_t>(v);
  };
  const auto set = [](const Json* v) { return v && !v->is_null(); };

  require(j.at("model_type").string() == "qwen2", "model_type must be qwen2");
  require(j.at("hidden_act").string() == "silu", "hidden_act must be silu");
  if (const Json* v = j.find("use_sliding_window"); set(v))
    require(!v->boolean(), "sliding window attention");
  require(!set(j.find("rope_scaling")), "rope_scaling");

  ModelConfig c{};
  c.vocab_size = size("vocab_size");
  c.hidden_size = size("hidden_size");
  c.intermediate_size = size("intermediate_size");
  c.num_layers = size("num_hidden_layers");
  c.num_heads = size("num_attention_heads");
  c.num_kv_heads = size("num_key_value_heads");
  c.max_positions = size("max_position_embeddings");
  c.rms_norm_eps = static_cast<float>(j.at("rms_norm_eps").number());
  c.tie_word_embeddings = j.at("tie_word_embeddings").boolean();
  // Newer Transformers versions nest rope_theta inside rope_parameters.
  if (const Json* rope = j.find("rope_parameters"); set(rope)) {
    if (const Json* type = rope->find("rope_type"); set(type))
      require(type->string() == "default", "rope_type " + type->string());
    c.rope_theta = rope->at("rope_theta").number();
  } else {
    c.rope_theta = j.at("rope_theta").number();
  }

  require(c.hidden_size % c.num_heads == 0, "hidden_size must be a multiple of the head count");
  require(c.num_heads % c.num_kv_heads == 0, "query heads must be a multiple of KV heads");
  c.head_dim = c.hidden_size / c.num_heads;
  require(c.head_dim % 2 == 0, "rotary embeddings need an even head size");
  require(c.rope_theta > 0, "rope_theta must be positive");
  return c;
}

}  // namespace pagedllm
