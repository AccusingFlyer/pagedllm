#pragma once
#include <cstddef>

namespace pagedllm::cuda {

// y[i] = a * x[i] + y[i]. x and y are device pointers. Returns once the kernel
// is queued; synchronize before reading y or a timer.
void axpy(float a, const float* x, float* y, std::size_t n);

}  // namespace pagedllm::cuda
