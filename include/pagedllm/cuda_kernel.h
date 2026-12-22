#pragma once
// Helpers shared by the kernel files.
#include <cuda_fp16.h>

#include "pagedllm/cuda_util.h"

// LAUNCH(grid, threads, kernel, args...) is kernel<<<grid, threads>>>(args...)
// plus an error check. The CPU emulator cannot parse the <<<>>> syntax.
#if defined(PAGEDLLM_EMULATED)
#define LAUNCH(grid, threads, kernel, ...) \
  emu::launch(grid, threads, [=] { kernel(__VA_ARGS__); })
#else
#define LAUNCH(grid, threads, kernel, ...)       \
  do {                                           \
    kernel<<<grid, threads>>>(__VA_ARGS__);      \
    CUDA_CHECK(cudaGetLastError());              \
  } while (0)
#endif

namespace pagedllm::cuda {

inline unsigned div_up(std::size_t a, std::size_t b) { return static_cast<unsigned>((a + b - 1) / b); }

// Every lane gets the total over the 32 lanes of its warp.
__device__ __forceinline__ float warp_sum(float v) {
  for (int mask = 16; mask; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int mask = 16; mask; mask >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  return v;
}

// a * b + c with a single rounding. Spelled out so that every kernel rounds in
// the same way, whatever the compiler would choose. The emulator rounds twice,
// because calling a software fmaf would be slow.
__device__ __forceinline__ float madd(float a, float b, float c) {
#if defined(PAGEDLLM_EMULATED)
  return a * b + c;
#else
  return fmaf(a, b, c);
#endif
}
// sum + dot(a, b)
__device__ __forceinline__ float add_dot(float sum, float4 a, float4 b) {
  return madd(a.w, b.w, madd(a.z, b.z, madd(a.y, b.y, madd(a.x, b.x, sum))));
}

// Four FP16 values in one 8-byte load, widened to FP32. p must be 8-byte aligned.
__device__ __forceinline__ float4 load_half4(const half* p) {
  uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 a = __half22float2(*reinterpret_cast<half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

// Turns the 4-bit codes of one group back into weights (format in quantize.h).
//
// Integer-to-float conversion runs at a fraction of full speed on this GPU, so
// the float is built from bits. The code goes into the top fraction bits of
// 1.0f, which gives exactly v = 1 + code / 16. Then
//   weight = base + scale * code / 16 = scale * v + (base - scale).
struct GroupLine {
  float scale, offset;
  __device__ __forceinline__ explicit GroupLine(half2 params) {
    const float2 p = __half22float2(params);
    scale = p.x;
    offset = p.y - p.x;
  }
  __device__ __forceinline__ static float one_plus_code(unsigned word, int j) {
    const int shift = 19 - 4 * j;
    const unsigned bits = shift >= 0 ? word << shift : word >> -shift;
    return __uint_as_float((bits & 0x00780000u) | 0x3F800000u);
  }
  __device__ __forceinline__ float weight(unsigned word, int j) const {
    return madd(scale, one_plus_code(word, j), offset);
  }
};

}  // namespace pagedllm::cuda
