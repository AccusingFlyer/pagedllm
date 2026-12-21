#include "pagedllm/cuda_model.h"

#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"
#include "pagedllm/safetensors.h"

namespace pagedllm {

using cuda::DeviceBuffer;

int cuda_device_count() { return cuda::device_count(); }

namespace {

static_assert(sizeof(half) == sizeof(std::uint16_t), "half must be 16 bits");

DeviceBuffer<half> upload_f16(const TensorView& t) {
  const std::vector<std::uint16_t> host = t.to_f16();
  DeviceBuffer<half> buffer(host.size());
  buffer.upload(reinterpret_cast<const half*>(host.data()));
  return buffer;
}

DeviceBuffer<float> upload_f32(const std::vector<float>& host) {
  DeviceBuffer<float> buffer(host.size());
  buffer.upload(host.data());
  return buffer;
}

// Host and device copies of a small per-step array.
template <typename T>
class StagedArray {
 public:
  explicit StagedArray(std::size_t capacity) : device_(capacity) {
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&host_), capacity * sizeof(T)));
  }
  ~StagedArray() { cudaFreeHost(host_); }
  StagedArray(const StagedArray&) = delete;
  StagedArray& operator=(const StagedArray&) = delete;

  // Queues the copy. The host side must not change until the GPU catches up,
  // which every step waits for before returning.
  const T* send(const std::vector<T>& v) {
    if (v.size() > device_.size()) throw std::invalid_argument("step is larger than the model's limits");
    std::copy(v.begin(), v.end(), host_);
    CUDA_CHECK(cudaMemcpyAsync(device_.get(), host_, v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device_.get();
  }

 private:
  T* host_ = nullptr;
  DeviceBuffer<T> device_;
};

struct Matrix {
  DeviceBuffer<half> w;
  int out, in;
};

struct Layer {
  DeviceBuffer<float> input_norm, post_norm, q_bias, k_bias, v_bias;
  Matrix q, k, v, o, gate, up, down;
};

struct Timer {
  std::string name;
  cudaEvent_t begin, end;
};

void require(bool ok, const char* why) {
  if (!ok) throw std::invalid_argument(why);
}

const CudaModelOptions& checked(const CudaModelOptions& o, const ModelConfig& c) {
  require(o.max_sequences > 0 && o.max_rows > 0 && o.max_length > 0 && o.block_size > 0 && o.num_blocks > 0,
          "CudaModelOptions: every limit must be positive");
  require(static_cast<std::size_t>(o.max_length) <= c.max_positions,
          "CudaModelOptions: max_length exceeds max_position_embeddings");
  return o;
}

}  // namespace

struct CudaModel::Impl {
  ModelConfig config;
  CudaModelOptions opt;
  int d, ff, heads, kv_heads, head_dim, vocab, max_blocks;

  std::size_t weight_bytes = 0;
  std::vector<Layer> layers;
  std::vector<Matrix> embedding;  // one entry: embedding table, also the output layer when tied
  std::vector<Matrix> lm_head;    // one entry if not tied
  std::vector<DeviceBuffer<float>> final_norm;
  DeviceBuffer<float> rope_table;

  std::vector<DeviceBuffer<half>> k_pool, v_pool;  // per layer [num_blocks * block_size, kv_heads, head_dim]

  // Scratch space, [max_rows, ...] unless noted.
  DeviceBuffer<float> x, h, q, k, v, att, out, gate, up;
  DeviceBuffer<float> logits;  // [max_sequences, vocab]
  DeviceBuffer<int> sampled;   // [max_sequences]
  StagedArray<int> tokens, sequence, position, kv_slot, block_table, output_rows;
  StagedArray<float> temperature;
  StagedArray<std::uint64_t> seed;

  bool profiling = false;
  std::vector<Timer> timers;
  std::map<std::string, double> profile;

  Impl(const std::string& dir, const CudaModelOptions& o)
      : config(ModelConfig::load(dir + "/config.json")),
        opt(checked(o, config)),
        d(static_cast<int>(config.hidden_size)),
        ff(static_cast<int>(config.intermediate_size)),
        heads(static_cast<int>(config.num_heads)),
        kv_heads(static_cast<int>(config.num_kv_heads)),
        head_dim(static_cast<int>(config.head_dim)),
        vocab(static_cast<int>(config.vocab_size)),
        max_blocks((opt.max_length + opt.block_size - 1) / opt.block_size),
        rope_table(make_rope_table()),
        x(rows() * d), h(rows() * d), q(rows() * d),
        k(rows() * kv_heads * head_dim), v(rows() * kv_heads * head_dim),
        att(rows() * d), out(rows() * d), gate(rows() * ff), up(rows() * ff),
        logits(static_cast<std::size_t>(opt.max_sequences) * vocab),
        sampled(opt.max_sequences),
        tokens(rows()), sequence(rows()), position(rows()), kv_slot(rows()),
        block_table(static_cast<std::size_t>(opt.max_sequences) * max_blocks),
        output_rows(rows()),
        temperature(opt.max_sequences),
        seed(opt.max_sequences) {
    load_weights(dir);
    const std::size_t pool = static_cast<std::size_t>(opt.num_blocks) * opt.block_size * kv_heads * head_dim;
    for (std::size_t i = 0; i < config.num_layers; ++i) {
      k_pool.emplace_back(pool);
      v_pool.emplace_back(pool);
    }
  }
  ~Impl() { drop_timers(); }

  std::size_t rows() const { return static_cast<std::size_t>(opt.max_rows); }

  DeviceBuffer<float> make_rope_table() const {
    std::vector<float> t(static_cast<std::size_t>(opt.max_length) * head_dim);
    for (int p = 0; p < opt.max_length; ++p) {
      for (int i = 0; i < head_dim / 2; ++i) {
        const double angle = p * std::pow(config.rope_theta, -2.0 * i / head_dim);
        t[static_cast<std::size_t>(p) * head_dim + 2 * i] = static_cast<float>(std::cos(angle));
        t[static_cast<std::size_t>(p) * head_dim + 2 * i + 1] = static_cast<float>(std::sin(angle));
      }
    }
    return upload_f32(t);
  }

  void load_weights(const std::string& dir) {
    const SafeTensors file(dir + "/model.safetensors");
    const auto tensor = [&](const std::string& name, std::vector<std::size_t> shape) -> const TensorView& {
      const TensorView& t = file.at(name);
      if (t.shape != shape) throw std::runtime_error(name + ": shape does not match config.json");
      return t;
    };
    const auto matrix = [&](const std::string& name, std::size_t rows, std::size_t cols) {
      Matrix m{upload_f16(tensor(name + ".weight", {rows, cols})), static_cast<int>(rows), static_cast<int>(cols)};
      weight_bytes += m.w.size() * sizeof(half);
      return m;
    };
    const auto vec = [&](const std::string& name, std::size_t n) {
      DeviceBuffer<float> b = upload_f32(tensor(name, {n}).to_f32());
      weight_bytes += b.size() * sizeof(float);
      return b;
    };
    const std::size_t dim = config.hidden_size, kv = config.num_kv_heads * config.head_dim;
    embedding.push_back(matrix("model.embed_tokens", config.vocab_size, dim));
    if (!config.tie_word_embeddings) lm_head.push_back(matrix("lm_head", config.vocab_size, dim));
    final_norm.push_back(vec("model.norm.weight", dim));
    for (std::size_t i = 0; i < config.num_layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i) + ".";
      layers.push_back(Layer{vec(p + "input_layernorm.weight", dim),
                             vec(p + "post_attention_layernorm.weight", dim),
                             vec(p + "self_attn.q_proj.bias", dim),
                             vec(p + "self_attn.k_proj.bias", kv),
                             vec(p + "self_attn.v_proj.bias", kv),
                             matrix(p + "self_attn.q_proj", dim, dim),
                             matrix(p + "self_attn.k_proj", kv, dim),
                             matrix(p + "self_attn.v_proj", kv, dim),
                             matrix(p + "self_attn.o_proj", dim, dim),
                             matrix(p + "mlp.gate_proj", config.intermediate_size, dim),
                             matrix(p + "mlp.up_proj", config.intermediate_size, dim),
                             matrix(p + "mlp.down_proj", dim, config.intermediate_size)});
    }
  }

  // Runs one kernel call, timed by GPU events when profiling.
  template <typename F>
  void op(const char* name, F&& call) {
    if (!profiling) return call();
    Timer t{name, {}, {}};
    CUDA_CHECK(cudaEventCreate(&t.begin));
    CUDA_CHECK(cudaEventCreate(&t.end));
    timers.push_back(t);
    CUDA_CHECK(cudaEventRecord(t.begin));
    call();
    CUDA_CHECK(cudaEventRecord(t.end));
  }
  void finish() {
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const Timer& t : timers) {
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, t.begin, t.end));
      profile[t.name] += ms;
    }
    drop_timers();
  }
  void drop_timers() {
    for (const Timer& t : timers) {
      cudaEventDestroy(t.begin);
      cudaEventDestroy(t.end);
    }
    timers.clear();
  }

  void matmul(const char* name, const Matrix& m, const float* in, int n, const float* bias, float* y) {
    op(name, [&] { cuda::linear(in, n, m.in, m.w.get(), bias, m.out, y); });
  }

  std::vector<int> kv_slots(const StepInput& in) const {
    const std::size_t n = in.token.size();
    require(n > 0 && n <= rows(), "step: row count out of range");
    require(in.sequence.size() == n && in.position.size() == n, "step: row arrays differ in length");
    require(in.block_table.size() == static_cast<std::size_t>(opt.max_sequences) * max_blocks,
            "step: block_table has the wrong size");
    std::vector<int> slots(n);
    for (std::size_t r = 0; r < n; ++r) {
      require(in.token[r] >= 0 && in.token[r] < vocab, "step: token id out of range");
      require(in.sequence[r] >= 0 && in.sequence[r] < opt.max_sequences, "step: sequence out of range");
      require(in.position[r] >= 0 && in.position[r] < opt.max_length, "step: position out of range");
      const int* table = &in.block_table[static_cast<std::size_t>(in.sequence[r]) * max_blocks];
      const int last = in.position[r] / opt.block_size;
      require(table[last] >= 0 && table[last] < opt.num_blocks, "step: row has no KV block");
      slots[r] = table[last] * opt.block_size + in.position[r] % opt.block_size;
    }
    for (const int r : in.output_rows) require(r >= 0 && static_cast<std::size_t>(r) < n, "step: bad output row");
    return slots;
  }

  // Leaves the final hidden states of every row in x.
  void forward(const StepInput& in) {
    const std::vector<int> slots = kv_slots(in);
    const int n = static_cast<int>(slots.size());
    const std::size_t size = static_cast<std::size_t>(n) * d;
    const float eps = config.rms_norm_eps;
    const int* slot = kv_slot.send(slots);
    const int* seq = sequence.send(in.sequence);
    const int* pos = position.send(in.position);
    const int* table = block_table.send(in.block_table);
    const int* token = tokens.send(in.token);

    op("embed", [&] { cuda::embed(token, n, embedding[0].w.get(), d, x.get()); });
    for (std::size_t i = 0; i < layers.size(); ++i) {
      const Layer& l = layers[i];
      const cuda::PagedKv kv{k_pool[i].get(), v_pool[i].get(), table, max_blocks, opt.block_size};

      op("norm", [&] { cuda::rms_norm(x.get(), n, d, l.input_norm.get(), eps, h.get()); });
      matmul("linear_attn", l.q, h.get(), n, l.q_bias.get(), q.get());
      matmul("linear_attn", l.k, h.get(), n, l.k_bias.get(), k.get());
      matmul("linear_attn", l.v, h.get(), n, l.v_bias.get(), v.get());
      op("rope", [&] {
        cuda::rope(q.get(), n, heads, head_dim, pos, rope_table.get());
        cuda::rope(k.get(), n, kv_heads, head_dim, pos, rope_table.get());
      });
      op("kv_store", [&] {
        cuda::kv_store(k.get(), n, kv_heads * head_dim, slot, k_pool[i].get());
        cuda::kv_store(v.get(), n, kv_heads * head_dim, slot, v_pool[i].get());
      });
      op("attention", [&] { cuda::attention(q.get(), n, heads, kv_heads, head_dim, kv, seq, pos, att.get()); });
      matmul("linear_attn", l.o, att.get(), n, nullptr, out.get());
      op("add", [&] { cuda::axpy(1.0f, out.get(), x.get(), size); });

      op("norm", [&] { cuda::rms_norm(x.get(), n, d, l.post_norm.get(), eps, h.get()); });
      matmul("linear_mlp", l.gate, h.get(), n, nullptr, gate.get());
      matmul("linear_mlp", l.up, h.get(), n, nullptr, up.get());
      op("swiglu", [&] { cuda::swiglu(gate.get(), up.get(), static_cast<std::size_t>(n) * ff, gate.get()); });
      matmul("linear_mlp", l.down, gate.get(), n, nullptr, out.get());
      op("add", [&] { cuda::axpy(1.0f, out.get(), x.get(), size); });
    }
  }

  // Logits of output rows [first, first + count) into the logits buffer.
  void output_layer(const int* rows, int first, int count) {
    op("norm", [&] {
      cuda::gather_rows(x.get(), rows + first, count, d, out.get());
      cuda::rms_norm(out.get(), count, d, final_norm[0].get(), config.rms_norm_eps, h.get());
    });
    matmul("linear_output", lm_head.empty() ? embedding[0] : lm_head[0], h.get(), count, nullptr, logits.get());
  }
};

CudaModel::CudaModel(const std::string& dir, const CudaModelOptions& options)
    : impl_(std::make_unique<Impl>(dir, options)) {}
CudaModel::~CudaModel() = default;

std::vector<int> CudaModel::step(const StepInput& in) {
  Impl& m = *impl_;
  const int count = static_cast<int>(in.output_rows.size());
  require(count <= m.opt.max_sequences, "step: more output rows than sequences");
  require(in.temperature.size() == in.output_rows.size() && in.seed.size() == in.output_rows.size(),
          "step: output arrays differ in length");
  m.forward(in);
  std::vector<int> result(count);
  if (count) {
    m.output_layer(m.output_rows.send(in.output_rows), 0, count);
    const float* temperature = m.temperature.send(in.temperature);
    const std::uint64_t* seed = m.seed.send(in.seed);
    m.op("sample", [&] { cuda::sample(m.logits.get(), count, m.vocab, temperature, seed, m.sampled.get()); });
    CUDA_CHECK(cudaMemcpy(result.data(), m.sampled.get(), count * sizeof(int), cudaMemcpyDeviceToHost));
  }
  m.finish();
  for (const int t : result)
    if (t < 0) throw std::runtime_error("model produced NaN or infinite logits");
  return result;
}

std::vector<float> CudaModel::logits(const StepInput& in) {
  Impl& m = *impl_;
  m.forward(in);
  const int* rows = m.output_rows.send(in.output_rows);
  const int total = static_cast<int>(in.output_rows.size());
  std::vector<float> result(static_cast<std::size_t>(total) * m.vocab);
  for (int first = 0; first < total; first += m.opt.max_sequences) {
    const int count = std::min(m.opt.max_sequences, total - first);
    m.output_layer(rows, first, count);
    CUDA_CHECK(cudaMemcpy(&result[static_cast<std::size_t>(first) * m.vocab], m.logits.get(),
                          static_cast<std::size_t>(count) * m.vocab * sizeof(float), cudaMemcpyDeviceToHost));
  }
  m.finish();
  return result;
}

const ModelConfig& CudaModel::config() const { return impl_->config; }
const CudaModelOptions& CudaModel::options() const { return impl_->opt; }
int CudaModel::max_blocks() const { return impl_->max_blocks; }
std::size_t CudaModel::weight_bytes() const { return impl_->weight_bytes; }
std::size_t CudaModel::kv_bytes() const {
  std::size_t n = 0;
  for (const auto& pool : impl_->k_pool) n += 2 * pool.size() * sizeof(half);
  return n;
}
void CudaModel::set_profiling(bool on) {
  impl_->profiling = on;
  impl_->profile.clear();
}
std::map<std::string, double> CudaModel::profile_ms() const { return impl_->profile; }

}  // namespace pagedllm
