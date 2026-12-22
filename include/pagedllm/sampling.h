#pragma once
// Random numbers for sampling, shared by the CPU and CUDA code so both draw
// the same token from the same seed.
#include <cstdint>

#if defined(__CUDACC__)
#define PAGEDLLM_HD __host__ __device__
#else
#define PAGEDLLM_HD
#endif

namespace pagedllm {

// Scrambles (seed, index) into a uniform number in (0, 1). There is no state,
// so every GPU thread can compute the number for its own token directly.
PAGEDLLM_HD inline float uniform_at(std::uint64_t seed, std::uint32_t index) {
  std::uint64_t z = seed + 0x9E3779B97F4A7C15ull * (std::uint64_t(index) + 1);  // SplitMix64
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (static_cast<float>(z >> 41) + 0.5f) * (1.0f / 8388608.0f);  // 23 random bits
}

}  // namespace pagedllm
