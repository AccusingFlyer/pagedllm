#include "pagedllm/cuda_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"
#include "pagedllm/quantize.h"
#include "pagedllm/safetensors.h"

namespace pagedllm {

using cuda::DeviceBuffer;

int cuda_device_count() { return cuda::device_count(); }

Precision parse_precision(const std::string& name) {
  for (const Precision p : {Precision::FP16, Precision::INT4, Precision::INT4_ALL})
    if (name == precision_name(p)) return p;
  throw std::invalid_argument("precision must be fp16, int4 or int4-all");
}
const char* precision_name(Precision p) {
  return p == Precision::FP16 ? "fp16" : p == Precision::INT4 ? "int4" : "int4-all";
}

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

// Matmul kernel choices besides a tensor core shape number.
constexpr int kDefaultShape = -1;
constexpr int kRegularCores = -2;

// A weight matrix [out, in] in either format. Unused buffers are empty.
struct Matrix {
  std::string name;
  int out, in;
  DeviceBuffer<half> fp16;
  DeviceBuffer<std::uint32_t> codes;
  DeviceBuffer<half2> params;

  DeviceBuffer<float> squares;  // while calibrating: sum of squares of each input

  Matrix(std::string name_, const TensorView& t, bool int4, const std::vector<float>* importance)
      : name(std::move(name_)), out(static_cast<int>(t.shape[0])), in(static_cast<int>(t.shape[1])), fp16(0), codes(0), params(0), squares(0) {
    if (!int4) {
      fp16 = upload_f16(t);
      return;
    }
    const Int4Matrix m = quantize_int4(t.to_f32(), t.shape[0], t.shape[1], importance);
    codes = DeviceBuffer<std::uint32_t>(m.codes.size());
    codes.upload(m.codes.data());
    params = DeviceBuffer<half2>(m.params.size() / 2);
    params.upload(reinterpret_cast<const half2*>(m.params.data()));
  }
  std::size_t bytes() const { return fp16.size() * 2 + codes.size() * 4 + params.size() * 4; }

  void multiply(const float* x, int n, const float* bias, float* y, const cuda::TensorCoreScratch& scratch,
                int kernel) const {
    if (kernel != kRegularCores && cuda::tensor_core_shape_ok(in, out)) {
      if (codes.size()) {
        cuda::linear_int4_tensor_core(x, n, in, codes.get(), params.get(), bias, out, scratch, y, kernel);
      } else {
        cuda::linear_tensor_core(x, n, in, fp16.get(), bias, out, scratch, y, kernel);
      }
    } else if (codes.size()) {
      cuda::linear_int4(x, n, in, codes.get(), params.get(), bias, out, y);
    } else {
      cuda::linear(x, n, in, fp16.get(), bias, out, y);
    }
  }
  void pick_rows(const int* tokens, int n, float* y) const {
    if (codes.size()) {
      cuda::embed_int4(tokens, n, codes.get(), params.get(), in, y);
    } else {
      cuda::embed(tokens, n, fp16.get(), in, y);
    }
  }
};

using MatrixKind = std::tuple<int, int, bool>;  // out, in, INT4
MatrixKind kind(const Matrix& m) { return {m.out, m.in, m.codes.size() > 0}; }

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
  DeviceBuffer<half> scaled;  // tensor core input, rows rounded up to 64
  DeviceBuffer<float> peak;
  DeviceBuffer<float> logits;  // [max_sequences, vocab]
  DeviceBuffer<int> sampled;   // [max_sequences]
  StagedArray<int> tokens, sequence, position, kv_slot, block_table, output_rows;
  StagedArray<float> temperature;
  StagedArray<std::uint64_t> seed;

  std::map<MatrixKind, std::map<int, int>> tuned;  // fastest kernel by row count
  bool calibrated = false;
  bool calibrating = false;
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
        scaled(opt.tensor_core_rows != 0 ? (rows() + 63) / 64 * 64 * std::max(d, ff) : 0), peak(rows()),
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
    if (opt.tensor_core_rows < 0) tune();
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
    std::unique_ptr<SafeTensors> measured;
    const std::string importance_path = dir + "/" + kImportanceFile;
    if (opt.precision != Precision::FP16 && std::ifstream(importance_path).good()) {
      measured = std::make_unique<SafeTensors>(importance_path);
      calibrated = true;
    }
    bool int4 = opt.precision == Precision::INT4_ALL;
    const auto matrix = [&](const std::string& name, std::size_t rows, std::size_t cols) {
      std::vector<float> importance;
      if (int4 && measured) importance = measured->at(name).to_f32();
      Matrix m(name, tensor(name + ".weight", {rows, cols}), int4, importance.empty() ? nullptr : &importance);
      weight_bytes += m.bytes();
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
    int4 = opt.precision != Precision::FP16;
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
    if (calibrating) cuda::add_squares(in, n, m.in, m.squares.get());
    const cuda::TensorCoreScratch scratch{scaled.get(), peak.get()};
    op(name, [&] { m.multiply(in, n, bias, y, scratch, kernel_for(m, n)); });
  }

  int kernel_for(const Matrix& m, int n) const {
    if (opt.tensor_core_rows == 0) return kRegularCores;
    if (opt.tensor_core_rows > 0) return n >= opt.tensor_core_rows ? kDefaultShape : kRegularCores;
    const auto choices = tuned.find(kind(m));
    if (choices == tuned.end()) return kRegularCores;
    const auto c = choices->second.lower_bound(n);  // tuned at powers of two; round n up
    return c == choices->second.end() ? kDefaultShape : c->second;
  }

  // Times every kernel on each kind of matrix. What is fastest depends on the
  // matrix size, the row count and the GPU in ways that are hard to predict.
  // Speed does not depend on the values, so scratch memory serves as input.
  void tune() {
    const cuda::TensorCoreScratch scratch{scaled.get(), peak.get()};
    const auto time_ms = [&](const Matrix& m, int n, float* y, int kernel, int calls) {
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < calls; ++i) m.multiply(gate.get(), n, nullptr, y, scratch, kernel);
      CUDA_CHECK(cudaDeviceSynchronize());
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / calls;
    };
    each_matrix([&](Matrix& m) {
      if (tuned.count(kind(m)) || !cuda::tensor_core_shape_ok(m.in, m.out)) return;
      const bool output_layer = m.out == vocab;
      float* y = output_layer ? logits.get() : up.get();
      const std::size_t y_size = output_layer ? logits.size() : up.size();
      for (int n = 1;; n *= 2) {
        const int rows_now = static_cast<int>(std::min({static_cast<std::size_t>(n), rows(), y_size / m.out, gate.size() / m.in}));
        double best = 0;
        for (int kernel = kRegularCores; kernel < cuda::kTensorCoreShapes; ++kernel) {
          if (kernel == kDefaultShape) continue;
          double ms = time_ms(m, rows_now, y, kernel, 1);  // also warms up
          if (best > 0 && ms > 3 * best) continue;
          ms = INFINITY;
          for (int trial = 0; trial < 3; ++trial) ms = std::min(ms, time_ms(m, rows_now, y, kernel, 2));
          if (best == 0 || ms < best) {
            best = ms;
            tuned[kind(m)][n] = kernel;
          }
        }
        if (rows_now < n || n >= opt.max_rows) break;
      }
    });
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

    op("embed", [&] { embedding[0].pick_rows(token, n, x.get()); });
    for (std::size_t i = 0; i < layers.size(); ++i) {
      const Layer& l = layers[i];
      const cuda::PagedKv kv{k_pool[i].get(), v_pool[i].get(), table, max_blocks, opt.block_size};

      op("norm", [&] { cuda::add_rms_norm(x.get(), i ? out.get() : nullptr, n, d, l.input_norm.get(), eps, h.get()); });
      matmul("linear_attn", l.q, h.get(), n, l.q_bias.get(), q.get());
      matmul("linear_attn", l.k, h.get(), n, l.k_bias.get(), k.get());
      matmul("linear_attn", l.v, h.get(), n, l.v_bias.get(), v.get());
      op("rope", [&] { cuda::rope(q.get(), n, heads, head_dim, pos, rope_table.get()); });
      op("kv_store", [&] {
        cuda::kv_store(k.get(), v.get(), n, kv_heads, head_dim, pos, rope_table.get(), slot, k_pool[i].get(),
                       v_pool[i].get());
      });
      op("attention", [&] { cuda::attention(q.get(), n, heads, kv_heads, head_dim, kv, seq, pos, att.get()); });
      matmul("linear_attn", l.o, att.get(), n, nullptr, out.get());

      op("norm", [&] { cuda::add_rms_norm(x.get(), out.get(), n, d, l.post_norm.get(), eps, h.get()); });
      matmul("linear_mlp", l.gate, h.get(), n, nullptr, gate.get());
      matmul("linear_mlp", l.up, h.get(), n, nullptr, up.get());
      op("swiglu", [&] { cuda::swiglu(gate.get(), up.get(), static_cast<std::size_t>(n) * ff, gate.get()); });
      matmul("linear_mlp", l.down, gate.get(), n, nullptr, out.get());
      // The next layer's first norm adds this output to x.
    }
    op("add", [&] { cuda::axpy(1.0f, out.get(), x.get(), size); });
  }

  // Runs a step and computes its logits a buffer at a time.
  template <typename F>
  void each_output_chunk(const StepInput& in, F&& use) {
    forward(in);
    const int* rows = output_rows.send(in.output_rows);
    const int total = static_cast<int>(in.output_rows.size());
    for (int first = 0; first < total; first += opt.max_sequences) {
      const int count = std::min(opt.max_sequences, total - first);
      output_layer(rows, first, count);
      use(static_cast<std::size_t>(first), count);
    }
    finish();
  }

  template <typename F>
  void each_matrix(F&& f) {
    for (Matrix& m : embedding) f(m);
    for (Matrix& m : lm_head) f(m);
    for (Layer& l : layers)
      for (Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down}) f(*m);
  }

  // Logits of output rows [first, first + count) into the logits buffer.
  void output_layer(const int* rows, int first, int count) {
    op("norm", [&] {
      cuda::gather_rows(x.get(), rows + first, count, d, out.get());
      cuda::add_rms_norm(out.get(), nullptr, count, d, final_norm[0].get(), config.rms_norm_eps, h.get());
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
  std::vector<float> result(in.output_rows.size() * m.vocab);
  m.each_output_chunk(in, [&](std::size_t first, int count) {
    CUDA_CHECK(cudaMemcpy(&result[first * m.vocab], m.logits.get(),
                          static_cast<std::size_t>(count) * m.vocab * sizeof(float), cudaMemcpyDeviceToHost));
  });
  return result;
}

std::vector<float> CudaModel::nll(const StepInput& in, const std::vector<int>& target) {
  Impl& m = *impl_;
  require(target.size() == in.output_rows.size(), "nll: one target per output row");
  for (const int t : target) require(t >= 0 && t < m.vocab, "nll: target out of range");
  std::vector<float> result(target.size());
  DeviceBuffer<int> targets(m.opt.max_sequences);
  DeviceBuffer<float> values(m.opt.max_sequences);
  m.each_output_chunk(in, [&](std::size_t first, int count) {
    CUDA_CHECK(cudaMemcpy(targets.get(), &target[first], count * sizeof(int), cudaMemcpyHostToDevice));
    cuda::negative_log_likelihood(m.logits.get(), count, m.vocab, targets.get(), values.get());
    CUDA_CHECK(cudaMemcpy(&result[first], values.get(), count * sizeof(float), cudaMemcpyDeviceToHost));
  });
  return result;
}

std::map<std::string, std::vector<float>> CudaModel::calibrate(const std::vector<StepInput>& steps) {
  Impl& m = *impl_;
  m.each_matrix([](Matrix& w) {
    w.squares = DeviceBuffer<float>(w.in);
    w.squares.upload(std::vector<float>(w.in, 0.0f).data());
  });
  m.calibrating = true;
  std::size_t rows = 0;
  for (const StepInput& in : steps) {
    m.each_output_chunk(in, [](std::size_t, int) {});
    rows += in.token.size();
  }
  m.calibrating = false;
  std::map<std::string, std::vector<float>> result;
  m.each_matrix([&](Matrix& w) {
    std::vector<float> mean(w.in);
    w.squares.download(mean.data());
    for (float& v : mean) v /= static_cast<float>(rows);
    result[w.name] = std::move(mean);
    w.squares = DeviceBuffer<float>(0);
  });
  return result;
}

std::string CudaModel::tuning() const {
  std::string text;
  for (const auto& [kind, choices] : impl_->tuned) {
    const auto& [out, in, int4] = kind;
    text += std::to_string(out) + "x" + std::to_string(in) + (int4 ? " int4:" : " fp16:");
    for (const auto& [n, kernel] : choices)
      text += " " + std::to_string(n) + "=" + (kernel == kRegularCores ? "regular" : std::to_string(kernel));
    text += "; ";
  }
  return text;
}

bool CudaModel::calibrated() const { return impl_->calibrated; }
const ModelConfig& CudaModel::config() const { return impl_->config; }
const CudaModelOptions& CudaModel::options() const { return impl_->opt; }
int CudaModel::max_blocks() const { return impl_->max_blocks; }
std::size_t CudaModel::weight_bytes() const { return impl_->weight_bytes; }
std::size_t CudaModel::kv_bytes() const {
  std::size_t n = 0;
  for (const auto& pool : impl_->k_pool) n += 2 * pool.size() * sizeof(half);
  return n;
}
std::size_t CudaModel::decode_bytes() const {
  // An untied embedding table is only used to look up one row.
  return impl_->weight_bytes - (impl_->lm_head.empty() ? 0 : impl_->embedding[0].bytes());
}
std::size_t CudaModel::device_bytes_in_use() const {
  std::size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return total - free;
}
std::string CudaModel::device_name() const {
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  return prop.name;
}
void CudaModel::set_profiling(bool on) {
  impl_->profiling = on;
  impl_->profile.clear();
}
std::map<std::string, double> CudaModel::profile_ms() const { return impl_->profile; }

}  // namespace pagedllm
