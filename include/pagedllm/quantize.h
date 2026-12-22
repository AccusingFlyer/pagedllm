#pragma once
// INT4 group quantization.
//
// Each run of 32 weights in a row shares two FP16 numbers, scale and base. A
// weight is stored as a 4-bit code c from 0 to 15 and stands for
//
//     base + scale * c / 16
//
// That is 5 bits per weight including scale and base. Codes are packed eight to
// a 32-bit word, lowest bits first. The /16 is part of the scale because the
// CUDA kernel turns a code into 1 + c / 16 with bit operations (see
// kernels/linear_int4.cu).
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pagedllm {

constexpr std::size_t kQuantGroup = 32;

struct Int4Matrix {
  std::vector<std::uint32_t> codes;   // [out, in / 8]
  std::vector<std::uint16_t> params;  // [out, in / 32, 2]: scale and base as FP16 bits
  std::size_t bytes() const { return codes.size() * 4 + params.size() * 2; }
};

// Quantizes w[out, in]. in must be a multiple of 32.
//
// importance[in], if given, says how much an error in each column matters: the
// mean square of that input, measured on sample text. An error in a weight that
// multiplies large inputs changes the output more than one that multiplies
// inputs near zero. Without it every column counts the same.
Int4Matrix quantize_int4(const std::vector<float>& w, std::size_t out, std::size_t in,
                         const std::vector<float>* importance = nullptr);

// Expands row `o` into in floats.
void dequantize_row(const std::uint32_t* codes, const std::uint16_t* params, std::size_t o,
                    std::size_t in, float* row);

}  // namespace pagedllm
