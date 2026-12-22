#include "pagedllm/quantize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pagedllm/safetensors.h"

namespace pagedllm {
namespace {

constexpr int kGroup = static_cast<int>(kQuantGroup);

// Nearest code for each weight of a group, as the signed value code - 8. A
// plain loop over floats and ints, which compilers turn into SIMD.
void signed_codes(const float* w, float inverse_step, float* out) {
  for (int i = 0; i < kGroup; ++i) {
    const float c = w[i] * inverse_step + 8.5f;
    const float low = c > 0.0f ? c : 0.0f;
    const float clamped = low < 15.0f ? low : 15.0f;
    out[i] = static_cast<float>(static_cast<int>(clamped) - 8);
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

// step is the distance between neighbouring codes, so the stored scale is 16 * step.
std::uint16_t quantize_group(const float* w, std::uint32_t* codes) {
  // The value with the largest magnitude, sign included, goes to code 0 (-8
  // steps), the end of the range that reaches further from zero.
  float peak = 0;
  for (int i = 0; i < kGroup; ++i)
    if (std::fabs(w[i]) > std::fabs(peak)) peak = w[i];
  std::fill(codes, codes + kGroup / 8, 0x88888888u);  // all zero
  if (peak == 0) return 0;

  float c[kGroup];
  float best_error = INFINITY;
  std::uint16_t best_scale = 0;
  for (int trial = 0; trial < 12; ++trial) {
    // Clipping the peak a little often helps, since every other weight gets finer steps.
    float step = peak / -8.0f * (1.0f - 0.04f * static_cast<float>(trial));
    signed_codes(w, 1.0f / step, c);
    // Given the codes, this is the step with the least squared error.
    const float wc = group_sum([&](int i) { return w[i] * c[i]; });
    const float cc = group_sum([&](int i) { return c[i] * c[i]; });
    if (cc > 0 && wc / cc != 0) step = wc / cc;
    const std::uint16_t scale = f32_to_f16(16 * step);
    const float rounded = f16_to_f32(scale) / 16;
    if (rounded == 0 || !std::isfinite(rounded)) continue;
    signed_codes(w, 1.0f / rounded, c);
    const float error = group_sum([&](int i) { return (w[i] - c[i] * rounded) * (w[i] - c[i] * rounded); });
    if (error < best_error) {
      best_error = error;
      best_scale = scale;
    }
  }
  if (best_scale == 0) return 0;  // too small for FP16: treat the group as zeros
  signed_codes(w, 16.0f / f16_to_f32(best_scale), c);
  for (int i = 0; i < kGroup; i += 8) {
    std::uint32_t word = 0;
    for (int j = 0; j < 8; ++j) word |= static_cast<std::uint32_t>(static_cast<int>(c[i + j]) + 8) << (4 * j);
    codes[i / 8] = word;
  }
  return best_scale;
}

}  // namespace

Int4Matrix quantize_int4(const std::vector<float>& w, std::size_t out, std::size_t in) {
  if (in % kQuantGroup) throw std::invalid_argument("quantize_int4: row length must be a multiple of 32");
  if (w.size() != out * in) throw std::invalid_argument("quantize_int4: wrong size");
  Int4Matrix m;
  m.codes.resize(out * in / 8);
  m.scales.resize(out * in / kQuantGroup);
#pragma omp parallel for schedule(static)
  for (std::size_t g = 0; g < m.scales.size(); ++g)
    m.scales[g] = quantize_group(&w[g * kQuantGroup], &m.codes[g * kQuantGroup / 8]);
  return m;
}

void dequantize_row(const std::uint32_t* codes, const std::uint16_t* scales, std::size_t o,
                    std::size_t in, float* row) {
  codes += o * in / 8;
  scales += o * in / kQuantGroup;
  for (std::size_t i = 0; i < in; ++i) {
    const int code = (codes[i / 8] >> (4 * (i % 8))) & 15;
    row[i] = f16_to_f32(scales[i / kQuantGroup]) * static_cast<float>(code - 8) / 16;
  }
}

}  // namespace pagedllm
