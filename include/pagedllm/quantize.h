#pragma once
// INT4 group quantization.
//
// Each run of 32 weights in a row shares one FP16 scale. A weight is stored as
// a 4-bit code c from 0 to 15 and stands for scale * (c - 8) / 16. That is 4.5
// bits per weight including the scale. Codes are packed eight to a 32-bit word,
// lowest bits first. The /16 is part of the scale because the CUDA kernel turns
// a code into (c - 8) / 16 with bit operations (see kernels/linear_int4.cu).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pagedllm {

constexpr std::size_t kQuantGroup = 32;

struct Int4Matrix {
  std::vector<std::uint32_t> codes;   // [out, in / 8]
  std::vector<std::uint16_t> scales;  // [out, in / 32], FP16 bits
  std::size_t bytes() const { return codes.size() * 4 + scales.size() * 2; }
};

// Quantizes w[out, in]. in must be a multiple of 32. For each group it tries
// several clipping points and keeps the one with the least squared error.
Int4Matrix quantize_int4(const std::vector<float>& w, std::size_t out, std::size_t in);

// Expands row `o` into in floats.
void dequantize_row(const std::uint32_t* codes, const std::uint16_t* scales, std::size_t o,
                    std::size_t in, float* row);

}  // namespace pagedllm
