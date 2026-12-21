#include <vector>

#include "pagedllm/cpu_ops.h"
#include "test_util.h"

int main() {
  // Small integers are exact in float, so equality is the right comparison.
  std::vector<float> x{1, 2, 3, 4}, y{10, 20, 30, 40};
  const std::vector<float> want{12, 24, 36, 48};
  pagedllm::cpu::axpy(2.0f, x.data(), y.data(), y.size());
  for (std::size_t i = 0; i < y.size(); ++i)
    CHECK(y[i] == want[i], "i=%zu got %g want %g", i, y[i], want[i]);

  pagedllm::cpu::axpy(2.0f, x.data(), y.data(), 0);
  CHECK(y[0] == 12, "n=0 must not write, got %g", y[0]);
  return test::finish("cpu_ops");
}
