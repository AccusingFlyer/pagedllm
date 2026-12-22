#include "pagedllm/quantize.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pagedllm/safetensors.h"

namespace pagedllm {
namespace {

constexpr int kGroup = static_cast<int>(kQuantGroup);

int code_for(float w, float inverse_step) {
  const float c = std::nearbyint(w * inverse_step) + 8;
  return static_cast<int>(std::min(15.0f, std::max(0.0f, c)));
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

  float best_error = INFINITY;
  std::uint16_t best_scale = 0;
  for (int trial = 0; trial < 12; ++trial) {
    // Clipping the peak a little often helps, since every other weight gets finer steps.
    float step = peak / -8.0f * (1.0f - 0.04f * static_cast<float>(trial));
    float inverse = 1.0f / step;
    // Given the codes, this is the step with the least squared error.
    float wc = 0, cc = 0;
    for (int i = 0; i < kGroup; ++i) {
      const float c = static_cast<float>(code_for(w[i], inverse) - 8);
      wc += w[i] * c;
      cc += c * c;
    }
    if (cc > 0 && wc / cc != 0) step = wc / cc;
    const std::uint16_t scale = f32_to_f16(16 * step);
    const float rounded = f16_to_f32(scale) / 16;
    if (rounded == 0 || !std::isfinite(rounded)) continue;
    inverse = 1.0f / rounded;
    float error = 0;
    for (int i = 0; i < kGroup; ++i) {
      const float e = w[i] - static_cast<float>(code_for(w[i], inverse) - 8) * rounded;
      error += e * e;
    }
    if (error < best_error) {
      best_error = error;
      best_scale = scale;
    }
  }
  if (best_scale == 0) return 0;  // too small for FP16: treat the group as zeros
  const float inverse = 16.0f / f16_to_f32(best_scale);
  for (int i = 0; i < kGroup; i += 8) {
    std::uint32_t word = 0;
    for (int j = 0; j < 8; ++j) word |= static_cast<std::uint32_t>(code_for(w[i + j], inverse)) << (4 * j);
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
