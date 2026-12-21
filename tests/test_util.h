#pragma once
// Minimal test helper: CHECK records failures, finish() turns them into an exit code.
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace test {
inline int checks = 0;
inline int failures = 0;

inline int finish(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, checks, failures);
  return failures || checks == 0 ? 1 : 0;
}
// Exit code for a GPU test on a machine without one: 77 (skipped), or 1 when
// PAGEDLLM_REQUIRE_GPU=1.
inline int no_gpu() {
  const char* required = std::getenv("PAGEDLLM_REQUIRE_GPU");
  const bool fail = required && std::strcmp(required, "1") == 0;
  std::fprintf(stderr, "%s: no CUDA GPU found\n", fail ? "FAIL" : "SKIP");
  return fail ? 1 : 77;
}
}  // namespace test

#define CHECK(cond, ...)                                            \
  do {                                                              \
    ++test::checks;                                                 \
    if (!(cond)) {                                                  \
      ++test::failures;                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                            \
      std::fprintf(stderr, "\n");                                   \
    }                                                               \
  } while (0)
