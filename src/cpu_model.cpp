#include "pagedllm/cpu_model.h"

#include <algorithm>
#include <stdexcept>

#include "pagedllm/cpu_ops.h"
#include "pagedllm/safetensors.h"

namespace pagedllm {

CpuModel CpuModel::load(const std::string& dir) {
  CpuModel m;
  m.config_ = ModelConfig::load(dir + "/config.json");
  const ModelConfig& c = m.config_;
  const SafeTensors file(dir + "/model.safetensors");

  const auto read = [&](const std::string& name, std::vector<std::size_t> shape) {
    const TensorView& t = file.at(name);
    if (t.shape != shape) throw std::runtime_error(name + ": shape does not match config.json");
    return t.to_f32();
  };

  const std::size_t d = c.hidden_size, kv = c.num_kv_heads * c.head_dim;
  m.embed_ = read("model.embed_tokens.weight", {c.vocab_size, d});
  m.final_norm_ = read("model.norm.weight", {d});
  if (!c.tie_word_embeddings) m.lm_head_ = read("lm_head.weight", {c.vocab_size, d});
  for (std::size_t i = 0; i < c.num_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    Layer l;
    l.input_norm = read(p + "input_layernorm.weight", {d});
    l.post_norm = read(p + "post_attention_layernorm.weight", {d});
    l.q = read(p + "self_attn.q_proj.weight", {d, d});
    l.q_bias = read(p + "self_attn.q_proj.bias", {d});
    l.k = read(p + "self_attn.k_proj.weight", {kv, d});
    l.k_bias = read(p + "self_attn.k_proj.bias", {kv});
    l.v = read(p + "self_attn.v_proj.weight", {kv, d});
    l.v_bias = read(p + "self_attn.v_proj.bias", {kv});
    l.o = read(p + "self_attn.o_proj.weight", {d, d});
    l.gate = read(p + "mlp.gate_proj.weight", {c.intermediate_size, d});
    l.up = read(p + "mlp.up_proj.weight", {c.intermediate_size, d});
    l.down = read(p + "mlp.down_proj.weight", {d, c.intermediate_size});
    m.layers_.push_back(std::move(l));
  }
  return m;
}

std::vector<float> CpuModel::forward(const std::vector<std::int64_t>& tokens, CpuKvCache& cache,
                                     bool last_only) const {
  const ModelConfig& c = config_;
  const std::size_t n = tokens.size(), d = c.hidden_size, ff = c.intermediate_size;
  const std::size_t kv = c.num_kv_heads * c.head_dim;
  const std::size_t start = cache.length, total = start + n;
  if (n == 0) throw std::invalid_argument("forward needs at least one token");
  if (total > c.max_positions) throw std::invalid_argument("sequence exceeds max_position_embeddings");
  for (const std::int64_t t : tokens)
    if (t < 0 || static_cast<std::size_t>(t) >= c.vocab_size)
      throw std::invalid_argument("token id out of range: " + std::to_string(t));
  cache.k.resize(c.num_layers);
  cache.v.resize(c.num_layers);

  std::vector<float> x(n * d);
  for (std::size_t t = 0; t < n; ++t)
    std::copy_n(&embed_[static_cast<std::size_t>(tokens[t]) * d], d, &x[t * d]);

  std::vector<float> h(n * d), q(n * d), att(n * d), out(n * d), gate(n * ff), up(n * ff);
  for (std::size_t i = 0; i < c.num_layers; ++i) {
    const Layer& l = layers_[i];

    // Attention block: x += o_proj(attention(norm(x)))
    cpu::rms_norm(x.data(), n, d, l.input_norm.data(), c.rms_norm_eps, h.data());
    cache.k[i].resize(total * kv);
    cache.v[i].resize(total * kv);
    float* new_k = cache.k[i].data() + start * kv;
    float* new_v = cache.v[i].data() + start * kv;
    cpu::linear(h.data(), n, d, l.q.data(), l.q_bias.data(), d, q.data());
    cpu::linear(h.data(), n, d, l.k.data(), l.k_bias.data(), kv, new_k);
    cpu::linear(h.data(), n, d, l.v.data(), l.v_bias.data(), kv, new_v);
    cpu::rope(q.data(), n, c.num_heads, c.head_dim, start, c.rope_theta);
    cpu::rope(new_k, n, c.num_kv_heads, c.head_dim, start, c.rope_theta);
    cpu::attention(q.data(), cache.k[i].data(), cache.v[i].data(), n, total, c.num_heads,
                   c.num_kv_heads, c.head_dim, att.data());
    cpu::linear(att.data(), n, d, l.o.data(), nullptr, d, out.data());
    cpu::axpy(1.0f, out.data(), x.data(), n * d);

    // Feed-forward block: x += down(silu(gate(norm(x))) * up(norm(x)))
    cpu::rms_norm(x.data(), n, d, l.post_norm.data(), c.rms_norm_eps, h.data());
    cpu::linear(h.data(), n, d, l.gate.data(), nullptr, ff, gate.data());
    cpu::linear(h.data(), n, d, l.up.data(), nullptr, ff, up.data());
    cpu::swiglu(gate.data(), up.data(), n * ff, gate.data());
    cpu::linear(gate.data(), n, ff, l.down.data(), nullptr, d, out.data());
    cpu::axpy(1.0f, out.data(), x.data(), n * d);
  }
  cache.length = total;

  const std::size_t first = last_only ? n - 1 : 0, rows = n - first;
  cpu::rms_norm(&x[first * d], rows, d, final_norm_.data(), c.rms_norm_eps, h.data());
  std::vector<float> logits(rows * c.vocab_size);
  const std::vector<float>& head = lm_head_.empty() ? embed_ : lm_head_;
  cpu::linear(h.data(), rows, d, head.data(), nullptr, c.vocab_size, logits.data());
  return logits;
}

std::vector<std::int64_t> CpuModel::generate(const std::vector<std::int64_t>& prompt,
                                             std::size_t max_new, std::int64_t eos) const {
  CpuKvCache cache;
  std::vector<std::int64_t> out, next = prompt;
  while (out.size() < max_new) {
    const std::vector<float> logits = forward(next, cache, true);
    const auto token = static_cast<std::int64_t>(cpu::argmax(logits.data(), logits.size()));
    out.push_back(token);
    if (token == eos) break;
    next = {token};
  }
  return out;
}

}  // namespace pagedllm
