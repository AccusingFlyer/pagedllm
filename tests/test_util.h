#pragma once
// Minimal test helper: CHECK records failures, finish() turns them into an exit code.
#include <cstdio>

namespace test {
inline int checks = 0;
inline int failures = 0;

inline int finish(const char* name) {
  std::printf("%s: %d checks, %d failures\n", name, checks, failures);
  return failures || checks == 0 ? 1 : 0;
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
