// Hand-checkable cases. Whole-model accuracy is covered by test_reference.
#include <cmath>
#include <vector>

#include "pagedllm/cpu_ops.h"
#include "test_util.h"

using namespace pagedllm;
using Vec = std::vector<float>;

static void near(const Vec& got, const Vec& want, const char* what, float tol = 1e-6f) {
  CHECK(got.size() == want.size(), "%s: size", what);
  for (std::size_t i = 0; i < want.size() && i < got.size(); ++i)
    CHECK(std::fabs(got[i] - want[i]) <= tol, "%s[%zu]: got %g want %g", what, i, got[i], want[i]);
}

int main() {
  {
    Vec y{10, 20, 30, 40};
    const Vec x{1, 2, 3, 4};
    cpu::axpy(2, x.data(), y.data(), 4);
    near(y, {12, 24, 36, 48}, "axpy", 0);
    cpu::axpy(2, x.data(), y.data(), 0);
    CHECK(y[0] == 12, "axpy with n=0 must not write");
  }
  for (std::size_t n : {0, 1, 15, 16, 17, 40}) {  // around the SIMD width
    Vec a(n), b(n, 2);
    for (std::size_t i = 0; i < n; ++i) a[i] = static_cast<float>(i);
    CHECK(cpu::dot(a.data(), b.data(), n) == static_cast<float>(n ? n * (n - 1) : 0), "dot n=%zu", n);
  }
  {
    const Vec x{1, 2, 3, 4}, w{1, 0, 0, 1, 1, 1}, bias{10, 20, 30};  // two rows, 2 -> 3
    Vec y(6);
    cpu::linear(x.data(), 2, 2, w.data(), bias.data(), 3, y.data());
    near(y, {11, 22, 33, 13, 24, 37}, "linear");
    cpu::linear(x.data(), 2, 2, w.data(), nullptr, 3, y.data());
    near(y, {1, 2, 3, 3, 4, 7}, "linear without bias");
  }
  {
    const Vec x{3, 4}, weight{1, 2};  // rms = sqrt(12.5)
    Vec y(2);
    cpu::rms_norm(x.data(), 1, 2, weight.data(), 0, y.data());
    near(y, {3 / std::sqrt(12.5f), 8 / std::sqrt(12.5f)}, "rms_norm");
  }
  {
    // Position 0 is unchanged; position 1 rotates pair (0, 2) by 1 and (1, 3) by 1/sqrt(theta).
    Vec x{1, 1, 0, 0, 1, 1, 0, 0};
    cpu::rope(x.data(), 2, 1, 4, 0, 100);
    near(x, {1, 1, 0, 0, std::cos(1.0f), std::cos(0.1f), std::sin(1.0f), std::sin(0.1f)}, "rope");
    Vec late{1, 1, 0, 0};
    cpu::rope(late.data(), 1, 1, 4, 1, 100);
    near(late, {x.begin() + 4, x.end()}, "rope start offset", 0);
  }
  {
    Vec x{1000, 1000, -1000};
    cpu::softmax(x.data(), 3);
    near(x, {0.5, 0.5, 0}, "softmax with large inputs");
  }
  {
    // Two queries, one KV head. Zero queries weigh all visible values equally,
    // so the first position must see only itself.
    const Vec q(4, 0), k{5, 7}, v{1, 3};
    Vec out(4);
    cpu::attention(q.data(), k.data(), v.data(), 2, 2, 2, 1, 1, out.data());
    near(out, {1, 1, 2, 2}, "attention mask");
    // Four queries, two KV heads: queries 0-1 use head 0, queries 2-3 use head 1.
    Vec grouped(4);
    cpu::attention(q.data(), k.data(), v.data(), 1, 1, 4, 2, 1, grouped.data());
    near(grouped, {1, 1, 3, 3}, "attention grouping");
  }
  {
    const Vec gate{0, 1, -200}, up{5, 2, 1};
    Vec h(3);
    cpu::swiglu(gate.data(), up.data(), 3, h.data());
    near(h, {0, 2 / (1 + std::exp(-1.0f)), 0}, "swiglu");
  }
  const Vec tie{1, 3, 3};
  CHECK(cpu::argmax(tie.data(), 3) == 1, "argmax tie");
  return test::finish("cpu_ops");
}
