// test_reference cpu|cuda|cuda-tensor-core|cuda-tuned MODEL_DIR REFERENCE.safetensors TOLERANCE [RESULT.json]
//
// Compares an engine with Hugging Face outputs from tools/make_reference.py.
// For each prompt N the reference holds:
//   N.prompt [P], N.greedy [G]   token IDs
//   N.logits [P + G - 1, vocab]  logits at every position of prompt + greedy
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pagedllm/cpu_model.h"
#include "pagedllm/cpu_ops.h"
#include "pagedllm/safetensors.h"
#if defined(PAGEDLLM_HAS_CUDA)
#include "pagedllm/cuda_model.h"
#endif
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

// One sequence on either backend. Tokens go in; logits for each of them come out.
class Engine {
 public:
  virtual ~Engine() = default;
  virtual const ModelConfig& config() const = 0;
  virtual void reset() = 0;
  virtual std::vector<float> forward(const std::vector<std::int64_t>& tokens) = 0;
};

class CpuEngine : public Engine {
 public:
  explicit CpuEngine(const std::string& dir) : model_(CpuModel::load(dir)) {}
  const ModelConfig& config() const override { return model_.config(); }
  void reset() override { cache_ = {}; }
  std::vector<float> forward(const std::vector<std::int64_t>& tokens) override {
    return model_.forward(tokens, cache_, false);
  }

 private:
  CpuModel model_;
  CpuKvCache cache_;
};

#if defined(PAGEDLLM_HAS_CUDA)
class CudaEngine : public Engine {
 public:
  CudaEngine(const std::string& dir, int tensor_core_rows) : model_(dir, options(dir, tensor_core_rows)), table_(model_.max_blocks()) {
    // Reversed, so that using block numbers without the table would fail.
    for (std::size_t i = 0; i < table_.size(); ++i) table_[i] = static_cast<int>(table_.size() - 1 - i);
  }
  const ModelConfig& config() const override { return model_.config(); }
  void reset() override { length_ = 0; }
  std::vector<float> forward(const std::vector<std::int64_t>& tokens) override {
    StepInput in;
    in.block_table = table_;
    for (const std::int64_t t : tokens) {
      in.output_rows.push_back(static_cast<int>(in.token.size()));
      in.token.push_back(static_cast<int>(t));
      in.sequence.push_back(0);
      in.position.push_back(length_++);
    }
    return model_.logits(in);
  }

 private:
  static CudaModelOptions options(const std::string& dir, int tensor_core_rows) {
    CudaModelOptions o;
    const auto limit = ModelConfig::load(dir + "/config.json").max_positions;
    o.max_length = static_cast<int>(std::min<std::size_t>(192, limit));
    o.max_rows = o.max_length;
    o.tensor_core_rows = tensor_core_rows;
    o.block_size = 16;
    o.num_blocks = o.max_length / o.block_size;
    return o;
  }
  CudaModel model_;
  std::vector<int> table_;
  int length_ = 0;
};
#endif

static std::unique_ptr<Engine> make_engine(const std::string& backend, const std::string& dir) {
  if (backend == "cpu") return std::make_unique<CpuEngine>(dir);
#if defined(PAGEDLLM_HAS_CUDA)
  if (backend == "cuda") return std::make_unique<CudaEngine>(dir, 0);
  if (backend == "cuda-tensor-core") return std::make_unique<CudaEngine>(dir, 1);
  if (backend == "cuda-tuned") return std::make_unique<CudaEngine>(dir, -1);
#endif
  throw std::invalid_argument("unknown backend " + backend);
}

static int run(int argc, char** argv) {
  const std::string backend = argv[1];
  const auto engine = make_engine(backend, argv[2]);
  const SafeTensors ref(argv[3]);
  const float tol = std::strtof(argv[4], nullptr);
  const std::size_t vocab = engine->config().vocab_size;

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
      engine->reset();
      const auto got = engine->forward(sequence);
      compare(got.data(), want.data(), want.size(), tol, whole);
    }
    {
      engine->reset();
      for (std::size_t at = 0, len = 1; at < sequence.size(); at += len, len = len % 7 + 1) {
        len = std::min(len, sequence.size() - at);
        const auto got = engine->forward({sequence.begin() + at, sequence.begin() + at + len});
        compare(got.data(), &want[at * vocab], got.size(), tol, pieces);
      }
    }
    CHECK(whole.bad == 0, "prompt %s: %zu logits off by more than %g", p.c_str(), whole.bad, tol);
    CHECK(pieces.bad == 0, "prompt %s, cached: %zu logits off by more than %g", p.c_str(), pieces.bad, tol);

    std::vector<std::int64_t> got, next = prompt;
    engine->reset();
    while (got.size() < greedy.size()) {
      const auto logits = engine->forward(next);
      got.push_back(static_cast<std::int64_t>(cpu::argmax(&logits[logits.size() - vocab], vocab)));
      next = {got.back()};
    }
    // Errors within the tolerance may swap two tokens the reference scores
    // almost equally. Anything else is a real difference.
    const auto [g, w] = std::mismatch(got.begin(), got.end(), greedy.begin());
    if (g != got.end()) {
      const std::size_t at = g - got.begin();
      const float* row = &want[(prompt.size() - 1 + at) * vocab];
      const float gap = row[*w] - row[*g];
      std::printf("prompt %s: token %zu differs; the reference prefers its choice by only %.3g\n", p.c_str(), at, gap);
      CHECK(gap <= 2 * tol, "prompt %s: greedy tokens differ", p.c_str());
    }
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

  if (argc > 5) {
    const char* commit = std::getenv("PAGEDLLM_COMMIT");
    std::FILE* f = std::fopen(argv[5], "w");
    if (!f) throw std::runtime_error(std::string("cannot write ") + argv[5]);
    std::fprintf(f,
                 "{\n  \"commit\": \"%s\",\n  \"backend\": \"%s\",\n  \"precision\": \"%s\",\n"
                 "  \"tolerance\": %g,\n  \"prompts\": %zu,\n  \"logits_compared\": %zu,\n"
                 "  \"logits_over_tolerance\": %zu,\n  \"max_abs_error\": %.6g,\n"
                 "  \"mean_abs_error\": %.6g,\n  \"greedy_tokens\": %zu,\n"
                 "  \"greedy_prompts_matching\": %zu,\n  \"smallest_top2_gap\": %.6g\n}\n",
                 commit ? commit : "unknown", backend.c_str(),
                 backend == "cpu" ? "fp32" : "fp16 weights and KV cache, fp32 activations", tol, prompts, total.count, total.bad, total.max,
                 total.sum / total.count, greedy_tokens, greedy_matches, smallest_gap);
    std::fclose(f);
  }
  return test::finish("reference");
}

int main(int argc, char** argv) {
  if (argc < 5 || argc > 6) {
    std::fprintf(stderr, "usage: %s cpu|cuda|cuda-tensor-core|cuda-tuned MODEL_DIR REFERENCE.safetensors TOLERANCE [RESULT.json]\n", argv[0]);
    return 2;
  }
#if defined(PAGEDLLM_HAS_CUDA)
  if (std::string(argv[1]) != "cpu" && cuda_device_count() == 0) return test::no_gpu();
#endif
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
}
