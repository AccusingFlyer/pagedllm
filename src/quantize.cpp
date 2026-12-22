#include "pagedllm/quantize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pagedllm/safetensors.h"

namespace pagedllm {
namespace {

constexpr int kGroup = static_cast<int>(kQuantGroup);

// Nearest code for each weight of a group. A plain loop over floats and ints,
// which compilers turn into SIMD.
void nearest_codes(const float* w, float step, float base, float* codes) {
  const float inverse = 1.0f / step;
  for (int i = 0; i < kGroup; ++i) {
    const float c = (w[i] - base) * inverse + 0.5f;
    const float low = c > 0.0f ? c : 0.0f;
    const float clamped = low < 15.0f ? low : 15.0f;
    codes[i] = static_cast<float>(static_cast<int>(clamped));
  }
}

// Sum over a group, eight lanes at a time.
template <typename F>
float group_sum(F&& f) {
  float lanes[8] = {};
  for (int i = 0; i < kGroup; i += 8)
    for (int l = 0; l < 8; ++l) lanes[l] += f(i + l);
  float total = 0;
  for (const float v : lanes) total += v;
  return total;
}

void quantize_group(const float* w, const float* importance, std::uint32_t* codes, std::uint16_t* params) {
  const auto [low, high] = std::minmax_element(w, w + kGroup);
  const float middle = (*low + *high) / 2, range = *high - *low;
  float c[kGroup];
  float best_error = INFINITY, best_step = 0, best_base = 0;

  const auto consider = [&](float step, float base) {
    // Judge the values that will really be used, after rounding to FP16.
    const std::uint16_t scale_bits = f32_to_f16(16 * step), base_bits = f32_to_f16(base);
    step = f16_to_f32(scale_bits) / 16;
    base = f16_to_f32(base_bits);
    if (step == 0 || !std::isfinite(step) || !std::isfinite(base)) return;
    nearest_codes(w, step, base, c);
    const float error = group_sum([&](int i) {
      const float e = w[i] - (base + step * c[i]);
      return importance[i] * e * e;
    });
    if (error < best_error) {
      best_error = error;
      best_step = step;
      best_base = base;
      params[0] = scale_bits;
      params[1] = base_bits;
    }
  };

  // Clipping the extremes a little often helps, since every other weight gets
  // finer steps. For each amount of clipping, round to codes, then find the
  // step and base that fit those codes best: a weighted straight-line fit.
  for (int trial = 0; trial < 12 && range > 0; ++trial) {
    const float width = range * (1.0f - 0.04f * static_cast<float>(trial));
    const float step = width / 15, base = middle - width / 2;
    nearest_codes(w, step, base, c);
    const float a = group_sum([&](int i) { return importance[i]; });
    const float ac = group_sum([&](int i) { return importance[i] * c[i]; });
    const float aw = group_sum([&](int i) { return importance[i] * w[i]; });
    const float acc = group_sum([&](int i) { return importance[i] * c[i] * c[i]; });
    const float acw = group_sum([&](int i) { return importance[i] * c[i] * w[i]; });
    const float determinant = a * acc - ac * ac;
    if (determinant > 1e-6f * a * acc) {
      const float fitted = (a * acw - ac * aw) / determinant;
      consider(fitted, (aw - fitted * ac) / a);
    }
    if (trial == 0) consider(step, base);
  }
  if (best_error == INFINITY) {  // all weights equal, or too small for FP16
    params[0] = 0;
    params[1] = f32_to_f16(middle);
    std::fill(codes, codes + kGroup / 8, 0u);
    return;
  }
  nearest_codes(w, best_step, best_base, c);
  for (int i = 0; i < kGroup; i += 8) {
    std::uint32_t word = 0;
    for (int j = 0; j < 8; ++j) word |= static_cast<std::uint32_t>(c[i + j]) << (4 * j);
    codes[i / 8] = word;
  }
}

}  // namespace

Int4Matrix quantize_int4(const std::vector<float>& w, std::size_t out, std::size_t in,
                         const std::vector<float>* importance) {
  if (in % kQuantGroup) throw std::invalid_argument("quantize_int4: row length must be a multiple of 32");
  if (w.size() != out * in || (importance && importance->size() != in))
    throw std::invalid_argument("quantize_int4: wrong size");
  // Scaled to an average of 1, with a floor so that no column is ignored entirely.
  std::vector<float> weight(in, 1.0f);
  if (importance) {
    double sum = 0;
    for (const float v : *importance) {
      if (!(v >= 0) || !std::isfinite(v)) throw std::invalid_argument("quantize_int4: bad importance");
      sum += v;
    }
    if (sum > 0)
      for (std::size_t i = 0; i < in; ++i)
        weight[i] = std::max(1e-4f, static_cast<float>((*importance)[i] * static_cast<double>(in) / sum));
  }
  Int4Matrix m;
  m.codes.resize(out * in / 8);
  m.params.resize(out * in / kQuantGroup * 2);
#pragma omp parallel for schedule(static)
  for (std::size_t g = 0; g < out * in / kQuantGroup; ++g)
    quantize_group(&w[g * kQuantGroup], &weight[g * kQuantGroup % in], &m.codes[g * kQuantGroup / 8], &m.params[g * 2]);
  return m;
}

void dequantize_row(const std::uint32_t* codes, const std::uint16_t* params, std::size_t o,
                    std::size_t in, float* row) {
  codes += o * in / 8;
  params += o * in / kQuantGroup * 2;
  for (std::size_t i = 0; i < in; ++i) {
    const int code = (codes[i / 8] >> (4 * (i % 8))) & 15;
    const std::uint16_t* p = params + i / kQuantGroup * 2;
    row[i] = f16_to_f32(p[1]) + f16_to_f32(p[0]) * static_cast<float>(code) / 16;
  }
}

}  // namespace pagedllm
