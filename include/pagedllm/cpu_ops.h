#pragma once
#include <cstddef>

namespace pagedllm::cpu {

// y[i] = a * x[i] + y[i]
void axpy(float a, const float* x, float* y, std::size_t n);

}  // namespace pagedllm::cpu
