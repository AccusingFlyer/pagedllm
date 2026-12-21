// test_reference MODEL_DIR REFERENCE.safetensors TOLERANCE [RESULT.json]
//
// Compares the CPU engine with Hugging Face outputs from tools/make_reference.py.
// For each prompt N the reference holds:
//   N.prompt [P], N.greedy [G]   token IDs
//   N.logits [P + G - 1, vocab]  logits at every position of prompt + greedy
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "pagedllm/cpu_model.h"
#include "pagedllm/cpu_ops.h"
#include "pagedllm/safetensors.h"
#include "test_util.h"

using namespace pagedllm;

struct Diff {
  float max = 0;
  double sum = 0;
  std::size_t count = 0, bad = 0;
};

static void compare(const float* got, const float* want, std::size_t n, float tol, Diff& d) {
  for (std::size_t i = 0; i < n; ++i) {
    const float e = std::fabs(got[i] - want[i]);
    if (!(e <= tol)) ++d.bad;  // written so NaN counts as bad
    d.max = std::max(d.max, e);
    d.sum += e;
  }
  d.count += n;
}

static int run(int argc, char** argv) {
  const auto model = CpuModel::load(argv[1]);
  const SafeTensors ref(argv[2]);
  const float tol = std::strtof(argv[3], nullptr);
  const std::size_t vocab = model.config().vocab_size;

  Diff total;
  std::size_t prompts = 0, greedy_matches = 0, greedy_tokens = 0;
  float smallest_gap = INFINITY;
  for (; ref.contains(std::to_string(prompts) + ".prompt"); ++prompts) {
    const std::string p = std::to_string(prompts);
    const auto prompt = ref.at(p + ".prompt").to_i64();
    const auto greedy = ref.at(p + ".greedy").to_i64();
    const auto want = ref.at(p + ".logits").to_f32();
    auto sequence = prompt;
    sequence.insert(sequence.end(), greedy.begin(), greedy.end() - 1);
    CHECK(want.size() == sequence.size() * vocab, "prompt %s: bad reference size", p.c_str());
    if (want.size() != sequence.size() * vocab) continue;

    // Every position at once, then the same through the KV cache in uneven pieces.
    Diff whole, pieces;
    {
      CpuKvCache cache;
      const auto got = model.forward(sequence, cache, false);
      compare(got.data(), want.data(), want.size(), tol, whole);
    }
    {
      CpuKvCache cache;
      for (std::size_t at = 0, len = 1; at < sequence.size(); at += len, len = len % 7 + 1) {
        len = std::min(len, sequence.size() - at);
        const auto got = model.forward({sequence.begin() + at, sequence.begin() + at + len}, cache, false);
        compare(got.data(), &want[at * vocab], got.size(), tol, pieces);
      }
    }
    CHECK(whole.bad == 0, "prompt %s: %zu logits off by more than %g", p.c_str(), whole.bad, tol);
    CHECK(pieces.bad == 0, "prompt %s, cached: %zu logits off by more than %g", p.c_str(), pieces.bad, tol);

    const auto got = model.generate(prompt, greedy.size(), -1);
    CHECK(got == greedy, "prompt %s: greedy tokens differ", p.c_str());
    greedy_matches += got == greedy;
    greedy_tokens += greedy.size();

    // How close the reference came to choosing a different token.
    for (std::size_t t = prompt.size() - 1; t < sequence.size(); ++t) {
      std::vector<float> row(&want[t * vocab], &want[t * vocab] + vocab);
      std::nth_element(row.begin(), row.begin() + 1, row.end(), std::greater<float>());
      smallest_gap = std::min(smallest_gap, row[0] - row[1]);
    }
    std::printf("prompt %s: %zu+%zu tokens, max error %.3g (cached %.3g), greedy %s\n", p.c_str(),
                prompt.size(), greedy.size(), whole.max, pieces.max, got == greedy ? "match" : "DIFFER");
    for (const Diff& d : {whole, pieces}) {
      total.max = std::max(total.max, d.max);
      total.sum += d.sum;
      total.count += d.count;
      total.bad += d.bad;
    }
  }
  CHECK(prompts > 0, "reference file has no prompts");
  if (!total.count) return test::finish("reference");
  std::printf("max error %.3g, mean error %.3g, smallest top-2 gap %.3g\n", total.max,
              total.sum / total.count, smallest_gap);

  if (argc > 4) {
    const char* commit = std::getenv("PAGEDLLM_COMMIT");
    std::FILE* f = std::fopen(argv[4], "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + argv[4]);
    std::fprintf(f,
                 "{\n  \"commit\": \"%s\",\n  \"backend\": \"cpu\",\n  \"precision\": \"fp32\",\n"
                 "  \"tolerance\": %g,\n  \"prompts\": %zu,\n  \"logits_compared\": %zu,\n"
                 "  \"logits_over_tolerance\": %zu,\n  \"max_abs_error\": %.6g,\n"
                 "  \"mean_abs_error\": %.6g,\n  \"greedy_tokens\": %zu,\n"
                 "  \"greedy_prompts_matching\": %zu,\n  \"smallest_top2_gap\": %.6g\n}\n",
                 commit ? commit : "unknown", tol, prompts, total.count, total.bad, total.max,
                 total.sum / total.count, greedy_tokens, greedy_matches, smallest_gap);
    std::fclose(f);
  }
  return test::finish("reference");
}

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    std::fprintf(stderr, "usage: %s MODEL_DIR REFERENCE.safetensors TOLERANCE [RESULT.json]\n", argv[0]);
    return 2;
  }
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
}
