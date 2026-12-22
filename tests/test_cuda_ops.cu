// Every CUDA kernel against its CPU reference on random inputs.
#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>
#include <random>
#include <vector>

#include "pagedllm/cpu_ops.h"
#include "pagedllm/cuda_ops.h"
#include "pagedllm/cuda_util.h"
#include "pagedllm/quantize.h"
#include "pagedllm/safetensors.h"
#include "test_util.h"

using namespace pagedllm;
using cuda::DeviceBuffer;
using Vec = std::vector<float>;

static std::mt19937 rng(1234);

static Vec random_vec(std::size_t n, float scale = 1) {
  std::normal_distribution<float> dist(0, scale);
  Vec v(n);
  for (float& f : v) f = dist(rng);
  return v;
}

template <typename T>
static DeviceBuffer<T> to_gpu(const std::vector<T>& v) {
  DeviceBuffer<T> b(v.size());
  b.upload(v.data());
  return b;
}
template <typename T>
static std::vector<T> to_cpu(const DeviceBuffer<T>& b) {
  std::vector<T> v(b.size());
  b.download(v.data());
  return v;
}
// Rounds v to FP16 so both sides compute from the same numbers, and uploads it.
static DeviceBuffer<half> to_gpu_f16(Vec& v) {
  std::vector<std::uint16_t> bits(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = f16_to_f32(bits[i] = f32_to_f16(v[i]));
  DeviceBuffer<half> b(v.size());
  b.upload(reinterpret_cast<const half*>(bits.data()));
  return b;
}

// Largest error relative to the largest expected value must stay below tol.
static void near(const char* what, const Vec& got, const Vec& want, float tol) {
  CHECK(got.size() == want.size(), "%s: size %zu vs %zu", what, got.size(), want.size());
  if (got.size() != want.size()) return;
  float scale = 0, worst = 0;
  std::size_t bad = 0;
  for (const float w : want) scale = std::max(scale, std::fabs(w));
  for (std::size_t i = 0; i < want.size(); ++i) {
    const float e = std::fabs(got[i] - want[i]);
    if (!(e <= tol * scale)) ++bad;  // written so NaN counts as bad
    worst = std::max(worst, e);
  }
  CHECK(bad == 0, "%s: %zu of %zu values off, worst %g, scale %g", what, bad, want.size(), worst, scale);
  std::printf("%-34s max relative error %.2g\n", what, scale > 0 ? worst / scale : worst);
}

static void test_elementwise() {
  for (const std::size_t n : {1, 255, 256, 257, 100003}) {
    const Vec x = random_vec(n), y = random_vec(n);
    const auto dx = to_gpu(x);
    auto dy = to_gpu(y);
    cuda::axpy(1.7f, dx.get(), dy.get(), n);
    Vec want = y;
    cpu::axpy(1.7f, x.data(), want.data(), n);
    near("axpy", to_cpu(dy), want, 1e-6f);

    const Vec gate = random_vec(n, 20);
    const auto dg = to_gpu(gate), du = to_gpu(y);
    cuda::swiglu(dg.get(), du.get(), n, dg.get());  // in place, as the model uses it
    cpu::swiglu(gate.data(), y.data(), n, want.data());
    near("swiglu", to_cpu(dg), want, 1e-6f);
  }
}

static void test_rows() {
  const int vocab = 50, d = 300;
  Vec table = random_vec(vocab * d);
  const auto dt = to_gpu_f16(table);
  const std::vector<int> pick{49, 0, 7, 7};
  const auto dp = to_gpu(pick);
  Vec want;
  for (const int p : pick) want.insert(want.end(), &table[p * d], &table[p * d] + d);
  DeviceBuffer<float> out(want.size());
  cuda::embed(dp.get(), 4, dt.get(), d, out.get());
  near("embed", to_cpu(out), want, 0);

  const auto dtable = to_gpu(table);
  cuda::gather_rows(dtable.get(), dp.get(), 4, d, out.get());
  near("gather_rows", to_cpu(out), want, 0);

  // Large activations must not overflow: their squares exceed FP16's range.
  for (const float scale : {1.0f, 30000.0f}) {
    const Vec x = random_vec(5 * d, scale), weight = random_vec(d);
    const Vec add = random_vec(5 * d, scale);
    const auto dx = to_gpu(x), dw = to_gpu(weight), da = to_gpu(add);
    DeviceBuffer<float> y(x.size());
    cuda::add_rms_norm(dx.get(), nullptr, 5, d, dw.get(), 1e-6f, y.get());
    Vec ref(x.size());
    cpu::rms_norm(x.data(), 5, d, weight.data(), 1e-6f, ref.data());
    near("rms_norm", to_cpu(y), ref, 2e-6f);
    cuda::add_rms_norm(dx.get(), da.get(), 5, d, dw.get(), 1e-6f, y.get());
    Vec sum = x;
    cpu::axpy(1, add.data(), sum.data(), sum.size());
    cpu::rms_norm(sum.data(), 5, d, weight.data(), 1e-6f, ref.data());
    near("add_rms_norm", to_cpu(y), ref, 2e-6f);
    near("  sum", to_cpu(dx), sum, 1e-6f);
  }
}

static void test_add_squares() {
  const int n = 5, in = 300;
  const Vec x = random_vec(n * in), start = random_vec(in);
  const auto dx = to_gpu(x);
  auto sum = to_gpu(start);
  cuda::add_squares(dx.get(), n, in, sum.get());
  Vec want = start;
  for (int r = 0; r < n; ++r)
    for (int i = 0; i < in; ++i) want[i] += x[r * in + i] * x[r * in + i];
  near("add_squares", to_cpu(sum), want, 1e-6f);
}

static void test_linear() {
  struct Case { int n, in, out; bool bias; };
  const std::vector<Case> cases{{1, 48, 5, true}, {1, 896, 4864, false}, {2, 128, 33, true}, {7, 132, 64, false},
                       {8, 896, 128, true}, {9, 256, 31, false}, {37, 1536, 70, true}};
  for (const Case& c : cases) {
    const Vec x = random_vec(std::size_t(c.n) * c.in), bias = random_vec(c.out, 10);
    Vec w = random_vec(std::size_t(c.in) * c.out, 0.05f);
    const auto dx = to_gpu(x), db = to_gpu(bias);
    const auto dw = to_gpu_f16(w);
    DeviceBuffer<float> y(std::size_t(c.n) * c.out);
    cuda::linear(dx.get(), c.n, c.in, dw.get(), c.bias ? db.get() : nullptr, c.out, y.get());
    Vec want(y.size());
    cpu::linear(x.data(), c.n, c.in, w.data(), c.bias ? bias.data() : nullptr, c.out, want.data());
    char name[64];
    std::snprintf(name, sizeof name, "linear n=%d %dx%d", c.n, c.out, c.in);
    near(name, to_cpu(y), want, 2e-6f);
  }
}

static void test_linear_int4() {
  struct Case { int n, in, out; bool bias; };
  const std::vector<Case> cases{{1, 32, 5, true}, {1, 896, 4864, false}, {3, 256, 33, true}, {8, 288, 64, false}, {21, 1536, 70, true}};
  for (const Case& c : cases) {
    const Vec x = random_vec(std::size_t(c.n) * c.in), bias = random_vec(c.out, 10);
    Vec w = random_vec(std::size_t(c.in) * c.out, 0.05f);
    std::fill(w.begin(), w.begin() + 32, 0.0f);     // an all-zero group
    std::fill(w.end() - 32, w.end(), 0.25f);        // and a constant one
    const Int4Matrix m = quantize_int4(w, c.out, c.in);
    const auto dx = to_gpu(x), db = to_gpu(bias);
    const auto codes = to_gpu(m.codes);
    DeviceBuffer<half2> params(m.params.size() / 2);
    params.upload(reinterpret_cast<const half2*>(m.params.data()));
    DeviceBuffer<float> y(std::size_t(c.n) * c.out);
    DeviceBuffer<float> factored(y.size());
    cuda::linear_int4(dx.get(), c.n, c.in, codes.get(), params.get(), c.bias ? db.get() : nullptr, c.out, y.get());
    cuda::linear_int4(dx.get(), c.n, c.in, codes.get(), params.get(), c.bias ? db.get() : nullptr, c.out, factored.get(), true);
    Vec want(y.size());
    cpu::linear_int4(x.data(), c.n, c.in, m.codes.data(), m.params.data(), c.bias ? bias.data() : nullptr, c.out, want.data());
    char name[64];
    std::snprintf(name, sizeof name, "linear_int4 n=%d %dx%d", c.n, c.out, c.in);
    near(name, to_cpu(y), want, 2e-6f);
    near("  factored", to_cpu(factored), want, 4e-6f);

    const std::vector<int> pick{c.out - 1, 0, 2};
    const auto dp = to_gpu(pick);
    DeviceBuffer<float> rows(3 * std::size_t(c.in));
    cuda::embed_int4(dp.get(), 3, codes.get(), params.get(), c.in, rows.get());
    Vec row_ref(rows.size());
    for (int r = 0; r < 3; ++r) dequantize_row(m.codes.data(), m.params.data(), pick[r], c.in, &row_ref[r * std::size_t(c.in)]);
    near("embed_int4", to_cpu(rows), row_ref, 1e-6f);
  }
}

// Tensor cores round x to 11 significant bits, so the tolerance is wider.
static void test_tensor_core() {
  struct Case { int n, in, out; bool bias; float scale; };
  const std::vector<Case> cases{{1, 32, 32, true, 1}, {5, 896, 256, false, 1}, {16, 64, 96, true, 1}, {17, 896, 128, true, 1},
                                {64, 1536, 64, false, 1}, {65, 96, 64, true, 1}, {200, 256, 128, false, 1},
                                {40, 256, 64, false, 1e6f}};  // far beyond FP16's range
  for (const Case& c : cases) {
    const Vec x = random_vec(std::size_t(c.n) * c.in, c.scale), bias = random_vec(c.out, 10);
    Vec w = random_vec(std::size_t(c.in) * c.out, 0.05f);
    const Int4Matrix m = quantize_int4(w, c.out, c.in);
    const auto dx = to_gpu(x), db = to_gpu(bias);
    const auto dw = to_gpu_f16(w);
    const auto codes = to_gpu(m.codes);
    DeviceBuffer<half2> params(m.params.size() / 2);
    params.upload(reinterpret_cast<const half2*>(m.params.data()));
    DeviceBuffer<half> sx(std::size_t(c.n + 63) / 64 * 64 * c.in);
    DeviceBuffer<float> peak(c.n), y(std::size_t(c.n) * c.out);
    const float* b = c.bias ? bias.data() : nullptr;
    const float* gb = c.bias ? db.get() : nullptr;
    Vec want(y.size());
    char name[64];

    Vec want4(y.size());
    cpu::linear(x.data(), c.n, c.in, w.data(), b, c.out, want.data());
    cpu::linear_int4(x.data(), c.n, c.in, m.codes.data(), m.params.data(), b, c.out, want4.data());
    for (int shape = 0; shape < 6; ++shape) {
      cuda::linear_tensor_core(dx.get(), c.n, c.in, dw.get(), gb, c.out, {sx.get(), peak.get()}, y.get(), shape);
      std::snprintf(name, sizeof name, "tensor core %d n=%d %dx%d", shape, c.n, c.out, c.in);
      near(name, to_cpu(y), want, 5e-4f);
      cuda::linear_int4_tensor_core(dx.get(), c.n, c.in, codes.get(), params.get(), gb, c.out, {sx.get(), peak.get()}, y.get(), shape);
      std::snprintf(name, sizeof name, "tensor core %d int4 n=%d %dx%d", shape, c.n, c.out, c.in);
      near(name, to_cpu(y), want4, 5e-4f);
    }
  }
}

static void test_nll() {
  const int n = 3, vocab = 5000;
  const Vec logits = random_vec(n * vocab, 40);  // a naive exp() would overflow
  const std::vector<int> target{0, 4999, 77};
  const auto dl = to_gpu(logits);
  const auto dt = to_gpu(target);
  DeviceBuffer<float> out(n);
  cuda::negative_log_likelihood(dl.get(), n, vocab, dt.get(), out.get());
  Vec want;
  for (int r = 0; r < n; ++r) want.push_back(cpu::negative_log_likelihood(&logits[r * vocab], vocab, target[r]));
  near("negative_log_likelihood", to_cpu(out), want, 1e-6f);
}

static Vec rope_table(int len, int head_dim, double theta) {
  Vec t;
  for (int p = 0; p < len; ++p)
    for (int i = 0; i < head_dim / 2; ++i) {
      const double angle = p * std::pow(theta, -2.0 * i / head_dim);
      t.push_back(float(std::cos(angle)));
      t.push_back(float(std::sin(angle)));
    }
  return t;
}

static void test_rope() {
  const int heads = 14, head_dim = 64;
  const auto table = to_gpu(rope_table(3000, head_dim, 1e6));
  const std::vector<int> position{0, 1, 2999, 17};  // rows from different sequences
  const Vec x = random_vec(4 * heads * head_dim);
  const auto dx = to_gpu(x);
  const auto dp = to_gpu(position);
  cuda::rope(dx.get(), 4, heads, head_dim, dp.get(), table.get());
  Vec want = x;
  for (int r = 0; r < 4; ++r) cpu::rope(&want[r * heads * head_dim], 1, heads, head_dim, position[r], 1e6);
  near("rope", to_cpu(dx), want, 1e-6f);
}

// Several sequences of different lengths, with their KV blocks scattered over the pool.
static void test_attention(int heads, int kv_heads, int head_dim, int block_size, float score_scale) {
  const std::vector<int> length{1, 5, 127, 128, 129, 300};
  const int sequences = int(length.size()), max_blocks = (300 + block_size - 1) / block_size;
  const int width = kv_heads * head_dim, num_blocks = sequences * max_blocks;
  std::vector<int> shuffled(num_blocks), table(sequences * max_blocks, -1);
  std::iota(shuffled.begin(), shuffled.end(), 0);
  std::shuffle(shuffled.begin(), shuffled.end(), rng);

  const auto angles = to_gpu(rope_table(300, head_dim, 1e4));
  DeviceBuffer<half> k_pool(std::size_t(num_blocks) * block_size * width), v_pool(k_pool.size());
  std::vector<int> row_seq, row_pos;
  Vec q, want;
  int next_block = 0;
  for (int s = 0; s < sequences; ++s) {
    const int len = length[s];
    for (int b = 0; b * block_size < len; ++b) table[s * max_blocks + b] = shuffled[next_block++];
    std::vector<int> slot(len);
    for (int p = 0; p < len; ++p) slot[p] = table[s * max_blocks + p / block_size] * block_size + p % block_size;
    Vec k = random_vec(std::size_t(len) * width, score_scale), v = random_vec(k.size());
    const auto dk = to_gpu(k), dv = to_gpu(v);
    std::vector<int> positions(len);
    std::iota(positions.begin(), positions.end(), 0);
    const auto ds = to_gpu(slot), dpositions = to_gpu(positions);
    cuda::kv_store(dk.get(), dv.get(), len, kv_heads, head_dim, dpositions.get(), angles.get(), ds.get(), k_pool.get(),
                   v_pool.get());
    cpu::rope(k.data(), len, kv_heads, head_dim, 0, 1e4);
    for (Vec* m : {&k, &v})
      for (float& f : *m) f = f16_to_f32(f32_to_f16(f));

    const int rows = std::min(len, 3);  // the last few positions, like the end of a prompt
    const Vec sq = random_vec(std::size_t(rows) * heads * head_dim);
    Vec ref(sq.size());
    cpu::attention(sq.data(), k.data(), v.data(), rows, len, heads, kv_heads, head_dim, ref.data());
    q.insert(q.end(), sq.begin(), sq.end());
    want.insert(want.end(), ref.begin(), ref.end());
    for (int r = 0; r < rows; ++r) {
      row_seq.push_back(s);
      row_pos.push_back(len - rows + r);
    }
  }
  const auto dq = to_gpu(q);
  const auto dt = to_gpu(table), dseq = to_gpu(row_seq), dpos = to_gpu(row_pos);
  DeviceBuffer<float> out(q.size());
  cuda::attention_per_head(dq.get(), int(row_seq.size()), heads, kv_heads, head_dim,
                  {k_pool.get(), v_pool.get(), dt.get(), max_blocks, block_size}, dseq.get(), dpos.get(), out.get());
  char name[64];
  std::snprintf(name, sizeof name, "attention %d/%d heads, dim %d, bs %d", heads, kv_heads, head_dim, block_size);
  near(name, to_cpu(out), want, 5e-6f * std::max(1.0f, score_scale));
  DeviceBuffer<float> grouped(q.size());
  cuda::attention_grouped(dq.get(), int(row_seq.size()), heads, kv_heads, head_dim,
                          {k_pool.get(), v_pool.get(), dt.get(), max_blocks, block_size}, dseq.get(), dpos.get(), grouped.get());
  near("  grouped", to_cpu(grouped), want, 5e-6f * std::max(1.0f, score_scale));
}

static void test_sample() {
  const int n = 6, vocab = 5000;
  Vec logits = random_vec(n * vocab, 3);
  logits[2 * vocab + 100] = logits[2 * vocab + 4000] = 50;  // tie: the lower index wins
  logits[4 * vocab + 1234] = NAN;
  logits[5 * vocab + 4999] = INFINITY;
  const Vec temperature{0, 0.8f, 0, 1.5f, 0, 1};
  const std::vector<std::uint64_t> seed{1, 2, 3, 1ull << 40, 5, 6};
  const auto dl = to_gpu(logits), dt = to_gpu(temperature);
  const auto ds = to_gpu(seed);
  DeviceBuffer<int> token(n);
  cuda::sample(dl.get(), n, vocab, dt.get(), ds.get(), token.get());
  const auto got = to_cpu(token);
  for (int r = 0; r < 4; ++r) {
    const int want = int(cpu::sample(&logits[r * vocab], vocab, temperature[r], seed[r]));
    CHECK(got[r] == want, "sample row %d: got %d want %d", r, got[r], want);
  }
  CHECK(got[2] == 100, "tie broke to %d", got[2]);
  CHECK(got[4] == -1 && got[5] == -1, "NaN/infinity not flagged: %d %d", got[4], got[5]);
}

int main() {
  if (cuda::device_count() == 0) return test::no_gpu();
  try {
    test_elementwise();
    test_rows();
    test_add_squares();
    test_linear();
    test_linear_int4();
    test_tensor_core();
    test_nll();
    test_rope();
    test_attention(14, 2, 64, 16, 1);
    test_attention(12, 2, 128, 16, 1);
    test_attention(6, 2, 8, 5, 1);
    test_attention(8, 2, 8, 3, 1);
    test_attention(4, 4, 64, 32, 30);  // scores in the hundreds: a naive exp() overflows
    test_sample();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  return test::finish("cuda_ops");
}
