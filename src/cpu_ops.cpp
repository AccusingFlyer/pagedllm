#include "pagedllm/cpu_ops.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "pagedllm/quantize.h"
#include "pagedllm/sampling.h"

namespace pagedllm::cpu {

void axpy(float a, const float* x, float* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

float dot(const float* a, const float* b, std::size_t n) {
  // Sixteen running sums instead of one: the compiler can use SIMD, and
  // rounding error grows more slowly.
  constexpr std::size_t kLanes = 16;
  float sums[kLanes] = {};
  std::size_t i = 0;
  for (; i + kLanes <= n; i += kLanes)
    for (std::size_t l = 0; l < kLanes; ++l) sums[l] += a[i + l] * b[i + l];
  float total = 0;
  for (; i < n; ++i) total += a[i] * b[i];
  for (float s : sums) total += s;
  return total;
}

void linear(const float* x, std::size_t n, std::size_t in, const float* w, const float* bias,
            std::size_t out, float* y) {
#pragma omp parallel for schedule(static)
  for (std::size_t o = 0; o < out; ++o)
    for (std::size_t t = 0; t < n; ++t)
      y[t * out + o] = dot(x + t * in, w + o * in, in) + (bias ? bias[o] : 0.0f);
}

void linear_int4(const float* x, std::size_t n, std::size_t in, const std::uint32_t* w,
                 const std::uint16_t* params, const float* bias, std::size_t out, float* y) {
#pragma omp parallel for schedule(static)
  for (std::size_t o = 0; o < out; ++o) {
    std::vector<float> row(in);
    dequantize_row(w, params, o, in, row.data());
    for (std::size_t t = 0; t < n; ++t)
      y[t * out + o] = dot(x + t * in, row.data(), in) + (bias ? bias[o] : 0.0f);
  }
}

void rms_norm(const float* x, std::size_t n, std::size_t d, const float* weight, float eps,
              float* y) {
  for (std::size_t t = 0; t < n; ++t) {
    const float* row = x + t * d;
    const float scale = 1.0f / std::sqrt(dot(row, row, d) / static_cast<float>(d) + eps);
    for (std::size_t i = 0; i < d; ++i) y[t * d + i] = weight[i] * (row[i] * scale);
  }
}

void rope(float* x, std::size_t n, std::size_t heads, std::size_t head_dim, std::size_t start,
          double theta) {
  const std::size_t half = head_dim / 2;
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t i = 0; i < half; ++i) {
      const double freq = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
      const double angle = static_cast<double>(start + t) * freq;
      const float c = static_cast<float>(std::cos(angle)), s = static_cast<float>(std::sin(angle));
      for (std::size_t h = 0; h < heads; ++h) {
        float* v = x + (t * heads + h) * head_dim;
        const float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
      }
    }
  }
}

void softmax(float* x, std::size_t n) {
  const float top = *std::max_element(x, x + n);  // subtracting it avoids overflow in exp
  float sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += x[i] = std::exp(x[i] - top);
  for (std::size_t i = 0; i < n; ++i) x[i] /= sum;
}

void attention(const float* q, const float* k, const float* v, std::size_t n, std::size_t total,
               std::size_t heads, std::size_t kv_heads, std::size_t head_dim, float* out) {
  const std::size_t queries_per_kv = heads / kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
#pragma omp parallel for collapse(2) schedule(static)
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t kv = h / queries_per_kv;
      const std::size_t visible = total - n + t + 1;
      const float* query = q + (t * heads + h) * head_dim;
      std::vector<float> scores(visible);
      for (std::size_t p = 0; p < visible; ++p)
        scores[p] = dot(query, k + (p * kv_heads + kv) * head_dim, head_dim) * scale;
      softmax(scores.data(), visible);
      float* o = out + (t * heads + h) * head_dim;
      std::fill(o, o + head_dim, 0.0f);
      for (std::size_t p = 0; p < visible; ++p)
        axpy(scores[p], v + (p * kv_heads + kv) * head_dim, o, head_dim);
    }
  }
}

void swiglu(const float* gate, const float* up, std::size_t n, float* h) {
  for (std::size_t i = 0; i < n; ++i) h[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

float negative_log_likelihood(const float* x, std::size_t n, std::size_t target) {
  const float top = *std::max_element(x, x + n);
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += std::exp(static_cast<double>(x[i] - top));
  return static_cast<float>(std::log(sum) - (x[target] - top));
}

std::size_t argmax(const float* x, std::size_t n) {
  return static_cast<std::size_t>(std::max_element(x, x + n) - x);
}

std::size_t sample(const float* x, std::size_t n, float temperature, std::uint64_t seed) {
  if (temperature == 0) return argmax(x, n);
  // Gumbel-max trick, see kernels/sample.cu.
  std::vector<float> noisy(n);
  for (std::size_t i = 0; i < n; ++i)
    noisy[i] = x[i] / temperature - std::log(-std::log(uniform_at(seed, static_cast<std::uint32_t>(i))));
  return argmax(noisy.data(), n);
}

}  // namespace pagedllm::cpu
