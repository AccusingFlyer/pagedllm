#pragma once
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "pagedllm/block_manager.h"
#include "pagedllm/step.h"

namespace pagedllm {

struct Request {
  std::vector<int> prompt;
  int max_new_tokens = 16;
  float temperature = 0;       // 0 = greedy
  std::uint64_t seed = 0;
  std::vector<int> stop_tokens;  // finish after producing any of these
};

struct TokenEvent {
  std::uint64_t request;
  int token;
  bool finished;
  bool stopped;  // finished because of a stop token, not the length limit
};

struct SchedulerOptions {
  int max_sequences = 64;   // sequences running at once
  int max_rows = 128;       // tokens per step; more is faster overall but pauses running requests longer
  int max_length = 4096;    // prompt plus output
  int block_size = 16;
  int num_blocks = 1024;
  bool prefix_sharing = true;
};

struct SchedulerStats {
  std::uint64_t steps = 0;
  std::uint64_t rows = 0;                // tokens run through the model
  std::uint64_t preemptions = 0;
  std::uint64_t prefix_hit_tokens = 0;   // prompt tokens skipped thanks to sharing
};

// Continuous batching. Requests join and leave between steps instead of
// waiting for a whole batch to finish.
//
// Each step, in order:
//   1. Every sequence that is generating gets one row, oldest first.
//   2. Leftover budget goes to prompts, oldest first, in chunks. A long prompt
//      is spread over several steps so it cannot stall the others.
//   3. Waiting requests are admitted if a slot and enough blocks are free.
// If blocks run out, the newest running sequence is preempted: its blocks are
// released and it is computed again later. Its output does not change.
//
// Usage: while (busy()) { plan = plan_step(); tokens = model(plan); finish_step(tokens); }
class Scheduler {
 public:
  explicit Scheduler(const SchedulerOptions& options);
  ~Scheduler();

  // Throws std::invalid_argument if the request could never run. Reads only
  // fixed settings, so any thread may call it.
  void validate(const Request& request) const;
  // Validates, queues the request and returns its ID.
  std::uint64_t add(const Request& request);
  // Drops a request. Only between steps. Unknown or finished IDs are ignored.
  void cancel(std::uint64_t id);

  bool busy() const { return !waiting_.empty() || !running_.empty(); }
  int running() const { return static_cast<int>(running_.size()); }
  int waiting() const { return static_cast<int>(waiting_.size()); }

  const StepInput& plan_step();
  // Takes one token per output row of the last plan.
  std::vector<TokenEvent> finish_step(const std::vector<int>& tokens);

  const SchedulerStats& stats() const { return stats_; }
  const BlockManager& blocks() const { return blocks_; }
  int max_blocks() const { return max_blocks_; }

 private:
  struct Sequence;
  using SequencePtr = std::unique_ptr<Sequence>;

  bool reserve(Sequence& s, int rows);
  void preempt_newest();
  void admit(int& budget);
  void publish_full_blocks(Sequence& s);
  void release(Sequence& s);

  SchedulerOptions opt_;
  int max_blocks_;
  BlockManager blocks_;
  std::deque<SequencePtr> waiting_;   // oldest first
  std::vector<SequencePtr> running_;  // oldest first
  std::vector<int> free_slots_;
  StepInput step_;
  bool planned_ = false;
  std::uint64_t next_id_ = 1;
  SchedulerStats stats_;
};

}  // namespace pagedllm
