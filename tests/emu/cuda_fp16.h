#pragma once
// FP16 for the CPU emulator, using the compiler's own _Float16.
#include "cuda_runtime.h"

struct half { _Float16 v; };
struct alignas(4) half2 { half x, y; };
struct float2 { float x, y; };
inline float __half2float(half h) { return static_cast<float>(h.v); }
inline half __float2half(float f) { return {static_cast<_Float16>(f)}; }
inline half2 __hadd2(half2 a, half2 b) {
  return {__float2half(__half2float(a.x) + __half2float(b.x)), __float2half(__half2float(a.y) + __half2float(b.y))};
}
inline half2 __hfma2(half2 a, half2 b, half2 c) {
  return {__float2half(__half2float(a.x) * __half2float(b.x) + __half2float(c.x)),
          __float2half(__half2float(a.y) * __half2float(b.y) + __half2float(c.y))};
}
inline float2 __half22float2(half2 h) { return {__half2float(h.x), __half2float(h.y)}; }
