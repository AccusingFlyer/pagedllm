#pragma once
// Scheduler plus GPU model: the whole inference engine behind two calls.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "pagedllm/cuda_model.h"
#include "pagedllm/scheduler.h"

namespace pagedllm {

class Engine {
 public:
  Engine(const std::string& model_dir, const SchedulerOptions& o, Precision precision = Precision::FP16,
         int tensor_core_rows = 0, bool grouped_attention = false)
      : model_(model_dir, {o.max_sequences, o.max_rows, o.max_length, o.block_size, o.num_blocks, precision,
                           tensor_core_rows, grouped_attention}),
        scheduler_(o) {}

  // Throws std::invalid_argument if the request could never run. Thread safe.
  void validate(const Request& r) const {
    for (const int t : r.prompt)
      if (t < 0 || static_cast<std::size_t>(t) >= model_.config().vocab_size)
        throw std::invalid_argument("token id out of range: " + std::to_string(t));
    scheduler_.validate(r);
  }
  std::uint64_t add(const Request& r) {
    validate(r);
    return scheduler_.add(r);
  }
  void cancel(std::uint64_t id) { scheduler_.cancel(id); }
  bool busy() const { return scheduler_.busy(); }
  // One model step. Returns the tokens it produced, at most one per request.
  std::vector<TokenEvent> step() { return scheduler_.finish_step(model_.step(scheduler_.plan_step())); }

  CudaModel& model() { return model_; }
  const Scheduler& scheduler() const { return scheduler_; }

 private:
  CudaModel model_;
  Scheduler scheduler_;
};

}  // namespace pagedllm
