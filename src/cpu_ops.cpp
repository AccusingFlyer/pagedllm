#include "pagedllm/cpu_ops.h"

namespace pagedllm::cpu {

void axpy(float a, const float* x, float* y, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) y[i] = a * x[i] + y[i];
}

}  // namespace pagedllm::cpu
