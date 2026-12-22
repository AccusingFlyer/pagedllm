// test_engine MODEL_DIR PRECISION
// Batched output must equal the output of running each request alone, with
// batching, chunked prompts, prefix sharing and preemption all active.
#include <exception>
#include <map>
#include <random>
#include <vector>

#include "pagedllm/engine.h"
#include "test_util.h"

using namespace pagedllm;

static std::map<std::uint64_t, std::vector<int>> run(Engine& e) {
  std::map<std::uint64_t, std::vector<int>> out;
  while (e.busy())
    for (const TokenEvent& t : e.step()) out[t.request].push_back(t.token);
  return out;
}

static int compare(const std::string& dir, Precision precision) {
  std::mt19937 rng(7);
  const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };

  SchedulerOptions alone;
  alone.max_sequences = 1;
  alone.max_rows = 128;
  alone.max_length = 128;
  alone.block_size = 16;
  alone.num_blocks = 8;
  alone.prefix_sharing = false;
  Engine single(dir, alone, precision);

  SchedulerOptions together = alone;
  together.max_sequences = 8;
  together.max_rows = 40;
  together.block_size = 4;
  together.num_blocks = 60;  // too few for eight long sequences, which forces preemption
  together.prefix_sharing = true;
  Engine batched(dir, together, precision);

  const int vocab = static_cast<int>(single.model().config().vocab_size);
  std::vector<int> system(20);
  for (int& t : system) t = pick(0, vocab - 1);
  std::vector<std::vector<int>> want;
  std::vector<std::uint64_t> ids;
  for (int i = 0; i < 16; ++i) {
    Request r;
    if (i % 2) r.prompt = system;
    for (int n = pick(1, 40); n > 0; --n) r.prompt.push_back(pick(0, vocab - 1));
    r.max_new_tokens = pick(1, 50);
    r.temperature = i % 3 ? 0.0f : 0.9f;
    r.seed = static_cast<std::uint64_t>(i);
    const auto id = single.add(r);
    want.push_back(run(single)[id]);
    ids.push_back(batched.add(r));
  }
  auto got = run(batched);
  int same = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    CHECK(got[ids[i]] == want[i], "request %zu differs when batched", i);
    same += got[ids[i]] == want[i];
  }
  const SchedulerStats& s = batched.scheduler().stats();
  std::printf("%d of %zu requests identical; %d steps, %d preemptions, %d shared tokens\n", same, ids.size(),
              int(s.steps), int(s.preemptions), int(s.prefix_hit_tokens));
  CHECK(s.preemptions > 0 && s.prefix_hit_tokens > 0, "test no longer covers preemption and sharing");
  CHECK(batched.scheduler().blocks().available() == together.num_blocks, "leaked blocks");
  return test::finish("engine");
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (cuda_device_count() == 0) return test::no_gpu();
  try {
    return compare(argv[1], parse_precision(argv[2]));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
}
