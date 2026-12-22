// Randomized scheduler tests against a fake model with a real block-by-block
// "KV cache". Like real keys and values, each cached entry depends on the token
// and on everything before it. The next token depends on every entry a row can
// see through the block table.
// Any mistake in paging, sharing, preemption or ordering changes the output.
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

#include "pagedllm/block_manager.h"
#include "pagedllm/scheduler.h"
#include "test_util.h"

using namespace pagedllm;

static bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// Cache entry of a token that follows the entry `before` (0 at the start).
static std::uint64_t entry(std::uint64_t before, int token) {
  return (before ^ static_cast<std::uint64_t>(token + 1)) * 0x100000001B3ull + 7;
}

static int next_token(const std::vector<std::uint64_t>& entries, float temperature, std::uint64_t seed) {
  std::uint64_t h = temperature > 0 ? seed : 0;
  for (const std::uint64_t e : entries) h = (h ^ e) * 0x100000001B3ull + 7;
  return static_cast<int>((h >> 17) % 50);
}

class FakeModel {
 public:
  explicit FakeModel(const SchedulerOptions& o)
      : opt_(o), max_blocks_((o.max_length + o.block_size - 1) / o.block_size), cache_(o.num_blocks * o.block_size, 0) {}

  std::vector<int> step(const StepInput& in) {
    CHECK(static_cast<int>(in.token.size()) <= opt_.max_rows, "too many rows");
    std::map<int, int> written;
    for (std::size_t r = 0; r < in.token.size(); ++r) {
      const int s = slot(in, in.sequence[r], in.position[r]);
      CHECK(++written[s] == 1, "two rows write cache slot %d", s);
      const int p = in.position[r];
      cache_[s] = entry(p ? cache_[slot(in, in.sequence[r], p - 1)] : 0, in.token[r]);
    }
    std::vector<int> out;
    for (std::size_t i = 0; i < in.output_rows.size(); ++i) {
      const int r = in.output_rows[i];
      std::vector<std::uint64_t> history;
      for (int p = 0; p <= in.position[r]; ++p) history.push_back(cache_[slot(in, in.sequence[r], p)]);
      out.push_back(next_token(history, in.temperature[i], in.seed[i]));
    }
    return out;
  }

 private:
  int slot(const StepInput& in, int sequence, int position) const {
    const int b = in.block_table.at(sequence * max_blocks_ + position / opt_.block_size);
    if (b < 0) throw std::runtime_error("position has no block");
    return b * opt_.block_size + position % opt_.block_size;
  }
  SchedulerOptions opt_;
  int max_blocks_;
  std::vector<std::uint64_t> cache_;
};

// What each request must produce, no matter how it is batched.
static std::vector<int> expected(const Request& r) {
  std::vector<std::uint64_t> history;
  std::vector<int> out;
  const auto append = [&](int token) { history.push_back(entry(history.empty() ? 0 : history.back(), token)); };
  for (const int t : r.prompt) append(t);
  while (static_cast<int>(out.size()) < r.max_new_tokens) {
    const std::uint64_t seed = r.seed * 0x9E3779B97F4A7C15ull + out.size();
    out.push_back(next_token(history, r.temperature, seed));
    append(out.back());
    bool stop = false;
    for (const int t : r.stop_tokens) stop = stop || t == out.back();
    if (stop) break;
  }
  return out;
}

struct Totals {
  std::uint64_t preemptions = 0, hits = 0, cancelled = 0, requests = 0;
};

static void random_run(unsigned seed, Totals& totals) {
  std::mt19937 rng(seed);
  const auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  SchedulerOptions o;
  o.max_sequences = pick(1, 8);
  o.max_rows = pick(o.max_sequences, 40);
  o.block_size = pick(1, 8);
  o.num_blocks = pick(3, 40);
  o.max_length = pick(o.block_size, 100);
  o.prefix_sharing = pick(0, 3) != 0;
  const int limit = std::min(o.max_length, o.num_blocks * o.block_size);
  if (limit < 2) return;

  Scheduler scheduler(o);
  FakeModel model(o);
  std::vector<int> shared(100);
  for (int& t : shared) t = pick(0, 49);

  std::map<std::uint64_t, Request> live;
  std::map<std::uint64_t, std::vector<int>> output;
  int to_add = pick(1, 30), steps = 0;
  while (to_add > 0 || scheduler.busy()) {
    while (to_add > 0 && (pick(0, 2) == 0 || !scheduler.busy())) {
      Request r;
      const int prompt = pick(1, limit - 1);
      const int common = pick(0, 1) ? pick(0, prompt) : 0;  // many prompts start alike
      r.prompt.assign(shared.begin(), shared.begin() + common);
      while (static_cast<int>(r.prompt.size()) < prompt) r.prompt.push_back(pick(0, 49));
      r.max_new_tokens = pick(1, limit - prompt);
      r.temperature = pick(0, 1) ? 1.0f : 0.0f;
      r.seed = static_cast<std::uint64_t>(pick(0, 1000));
      if (pick(0, 1)) r.stop_tokens = {pick(0, 49)};
      live[scheduler.add(r)] = r;
      ++totals.requests;
      --to_add;
    }
    if (!live.empty() && pick(0, 40) == 0) {
      const auto victim = std::next(live.begin(), pick(0, static_cast<int>(live.size()) - 1))->first;
      scheduler.cancel(victim);
      live.erase(victim);
      ++totals.cancelled;
      if (!scheduler.busy()) continue;
    }
    for (const TokenEvent& e : scheduler.finish_step(model.step(scheduler.plan_step()))) {
      CHECK(live.count(e.request) == 1, "token for a request that is not live");
      output[e.request].push_back(e.token);
      if (e.finished) {
        CHECK(output[e.request] == expected(live[e.request]), "seed %u: request %d has wrong output", seed, int(e.request));
        live.erase(e.request);
      }
    }
    if (++steps > 100000) throw std::runtime_error("scheduler does not finish");
  }
  CHECK(live.empty(), "seed %u: %zu requests never finished", seed, live.size());
  CHECK(scheduler.blocks().available() == o.num_blocks, "seed %u: leaked %d blocks", seed,
        o.num_blocks - scheduler.blocks().available());
  totals.preemptions += scheduler.stats().preemptions;
  totals.hits += scheduler.stats().prefix_hit_tokens;
}

static void test_block_manager() {
  BlockManager m(2, 2);
  const int a = m.allocate(), b = m.allocate();
  CHECK(a >= 0 && b >= 0 && a != b && m.allocate() == -1, "allocation");
  const auto id = m.publish(a, 0, {1, 2});
  CHECK(m.publish(b, 0, {1, 2}) == id, "duplicate content should map to one identity");
  m.release(a);
  m.release(b);
  CHECK(m.available() == 2, "all released");
  CHECK(m.find(0, {1, 2}).first == a && m.references(a) == 1, "unused block should be found again");
  CHECK(m.find(0, {1, 2}).first == a && m.references(a) == 2, "sharing");
  CHECK(m.find(id, {1, 2}).first == -1 && m.find(0, {2, 1}).first == -1, "wrong prefix or tokens");
  CHECK(m.allocate() == b && m.allocate() == -1, "a shared block must not be evicted");
  m.release(a);
  m.release(a);
  CHECK(throws([&] { m.release(a); }), "double release");
  CHECK(m.allocate() == a && m.find(0, {1, 2}).first == -1, "eviction forgets the contents");
}

static void test_policy() {
  SchedulerOptions o;
  o.max_sequences = 2;
  o.max_rows = 8;
  o.max_length = 64;
  o.block_size = 4;
  o.num_blocks = 32;
  Scheduler s(o);
  Request r;
  r.prompt = {1, 2};
  r.max_new_tokens = 10;
  s.add(r);
  s.plan_step();
  s.finish_step({5});
  // A long prompt arrives. The first request must still get a token every step.
  r.prompt.assign(30, 3);
  s.add(r);
  for (int step = 0; step < 4; ++step) {
    const StepInput& in = s.plan_step();
    CHECK(in.token.size() == 8 && in.output_rows.front() == 0, "step %d stalls the running request", step);
    s.finish_step(std::vector<int>(in.output_rows.size(), 5));
  }
  CHECK(throws([&] { s.add(Request{}); }), "accepted an empty prompt");
  r.max_new_tokens = 35;
  CHECK(throws([&] { s.add(r); }), "accepted a request longer than max_length");
}

int main() {
  try {
    test_block_manager();
    test_policy();
    Totals t;
    for (unsigned seed = 0; seed < 3000; ++seed) random_run(seed, t);
    std::printf("%d requests, %d preemptions, %d shared tokens, %d cancelled\n", int(t.requests), int(t.preemptions),
                int(t.hits), int(t.cancelled));
    CHECK(t.preemptions > 1000 && t.hits > 1000 && t.cancelled > 100, "random runs no longer cover every path");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  return test::finish("scheduler");
}
