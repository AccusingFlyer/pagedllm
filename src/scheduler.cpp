#include "pagedllm/scheduler.h"

#include <algorithm>
#include <stdexcept>

namespace pagedllm {

struct Scheduler::Sequence {
  std::uint64_t id;
  Request request;
  std::vector<int> tokens;  // prompt, then output
  int computed = 0;         // positions whose keys and values are in the cache
  int rows = 0;             // rows in the current step
  int slot = -1;            // row of the block table while running
  std::vector<int> blocks;
  int published = 0;        // leading blocks already offered for sharing
  BlockManager::PrefixId prefix = 0;

  int pending() const { return static_cast<int>(tokens.size()) - computed; }
  int produced() const { return static_cast<int>(tokens.size() - request.prompt.size()); }
};

Scheduler::Scheduler(const SchedulerOptions& o)
    : opt_(o),
      max_blocks_((o.max_length + o.block_size - 1) / std::max(o.block_size, 1)),
      blocks_(o.num_blocks, o.block_size) {
  if (o.max_sequences <= 0 || o.max_length <= 0 || o.max_rows < o.max_sequences)
    throw std::invalid_argument("Scheduler: max_rows must be at least max_sequences, and both positive");
  for (int s = o.max_sequences - 1; s >= 0; --s) free_slots_.push_back(s);
}
Scheduler::~Scheduler() = default;

void Scheduler::validate(const Request& r) const {
  if (r.prompt.empty()) throw std::invalid_argument("prompt is empty");
  if (r.max_new_tokens <= 0) throw std::invalid_argument("max_new_tokens must be positive");
  if (!(r.temperature >= 0)) throw std::invalid_argument("temperature must not be negative");
  // The pool must hold the longest sequence by itself, or it could never finish.
  const std::size_t limit = std::min<std::size_t>(opt_.max_length, std::size_t(opt_.num_blocks) * opt_.block_size);
  if (r.prompt.size() + static_cast<std::size_t>(r.max_new_tokens) > limit)
    throw std::invalid_argument("prompt plus output exceeds the limit of " + std::to_string(limit) + " tokens");
}

std::uint64_t Scheduler::add(const Request& r) {
  validate(r);
  auto s = std::make_unique<Sequence>();
  s->id = next_id_++;
  s->request = r;
  s->tokens = r.prompt;
  waiting_.push_back(std::move(s));
  return waiting_.back()->id;
}

void Scheduler::cancel(std::uint64_t id) {
  if (planned_) throw std::logic_error("cancel during a step");
  const auto match = [&](const SequencePtr& s) { return s->id == id; };
  waiting_.erase(std::remove_if(waiting_.begin(), waiting_.end(), match), waiting_.end());
  const auto it = std::find_if(running_.begin(), running_.end(), match);
  if (it != running_.end()) {
    release(**it);
    running_.erase(it);
  }
}

// Gives back everything a running sequence holds.
void Scheduler::release(Sequence& s) {
  // Last block first, so that when space runs out the end of a prefix is
  // evicted before its beginning, which more requests can share.
  for (auto b = s.blocks.rbegin(); b != s.blocks.rend(); ++b) blocks_.release(*b);
  s.blocks.clear();
  s.computed = s.rows = s.published = 0;
  s.prefix = 0;
  free_slots_.push_back(s.slot);
  s.slot = -1;
}

// Makes sure s has blocks for `rows` more positions.
bool Scheduler::reserve(Sequence& s, int rows) {
  const std::size_t needed = (s.computed + rows + opt_.block_size - 1) / opt_.block_size;
  while (s.blocks.size() < needed) {
    const int b = blocks_.allocate();
    if (b < 0) return false;  // blocks taken so far stay with s and are used later
    s.blocks.push_back(b);
  }
  return true;
}

void Scheduler::preempt_newest() {
  SequencePtr s = std::move(running_.back());
  running_.pop_back();
  release(*s);
  waiting_.push_front(std::move(s));
  ++stats_.preemptions;
}

void Scheduler::admit(int& budget) {
  while (!waiting_.empty() && !free_slots_.empty() && budget > 0) {
    Sequence& s = *waiting_.front();
    if (opt_.prefix_sharing) {
      // Always leave at least one token to compute: its logits are needed.
      while (s.computed + opt_.block_size < static_cast<int>(s.tokens.size())) {
        const auto at = s.tokens.begin() + s.computed;
        const auto [block, id] = blocks_.find(s.prefix, {at, at + opt_.block_size});
        if (block < 0) break;
        s.blocks.push_back(block);
        s.prefix = id;
        s.computed += opt_.block_size;
        ++s.published;
      }
    }
    // Admit only if everything it has to compute fits now, plus room for the
    // running sequences to grow a little. Otherwise it would soon be preempted.
    const int length = static_cast<int>(s.tokens.size());
    const int needed = (length + opt_.block_size) / opt_.block_size - static_cast<int>(s.blocks.size());
    const int spare = running_.empty() ? 0 : static_cast<int>(running_.size());
    const bool alone = running_.empty();
    if (!alone && blocks_.available() < needed + spare) {
      for (auto b = s.blocks.rbegin(); b != s.blocks.rend(); ++b) blocks_.release(*b);
      s.blocks.clear();
      s.computed = s.published = 0;
      s.prefix = 0;
      return;
    }
    stats_.prefix_hit_tokens += s.computed;
    s.slot = free_slots_.back();
    free_slots_.pop_back();
    const int rows = std::min(s.pending(), budget);
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
    if (!reserve(*running_.back(), rows)) throw std::logic_error("admitted a sequence without enough blocks");
    running_.back()->rows = rows;
    budget -= rows;
  }
}

const StepInput& Scheduler::plan_step() {
  if (planned_) throw std::logic_error("plan_step called twice");
  if (!busy()) throw std::logic_error("plan_step with nothing to do");
  planned_ = true;
  int budget = opt_.max_rows;
  bool preempted = false;
  for (const auto& s : running_) s->rows = 0;

  for (const bool generating : {true, false}) {
    for (std::size_t i = 0; i < running_.size() && budget > 0; ++i) {
      Sequence& s = *running_[i];
      if ((s.pending() == 1) != generating) continue;
      const int rows = std::min(s.pending(), budget);
      bool still_running = true;
      while (still_running && !reserve(s, rows)) {
        still_running = running_.back().get() != &s;
        // The newest may already have rows in this step; hand them back.
        budget += running_.back()->rows;
        preempt_newest();
        preempted = true;
      }
      if (!still_running) break;  // s was the newest
      s.rows = rows;
      budget -= rows;
    }
  }
  if (!preempted) admit(budget);

  step_ = {};
  step_.block_table.assign(static_cast<std::size_t>(opt_.max_sequences) * max_blocks_, -1);
  for (const auto& p : running_) {
    const Sequence& s = *p;
    if (s.rows == 0) continue;
    std::copy(s.blocks.begin(), s.blocks.end(), step_.block_table.begin() + std::ptrdiff_t(s.slot) * max_blocks_);
    for (int i = s.computed; i < s.computed + s.rows; ++i) {
      step_.token.push_back(s.tokens[i]);
      step_.sequence.push_back(s.slot);
      step_.position.push_back(i);
    }
    if (s.rows == s.pending()) {
      step_.output_rows.push_back(static_cast<int>(step_.token.size()) - 1);
      step_.temperature.push_back(s.request.temperature);
      // Depends only on the request and how many tokens it has produced, so
      // batching and preemption cannot change what is sampled.
      step_.seed.push_back(s.request.seed * 0x9E3779B97F4A7C15ull + static_cast<std::uint64_t>(s.produced()));
    }
  }
  if (step_.token.empty()) throw std::logic_error("scheduler made no progress");
  ++stats_.steps;
  stats_.rows += step_.token.size();
  return step_;
}

void Scheduler::publish_full_blocks(Sequence& s) {
  while ((s.published + 1) * opt_.block_size <= s.computed) {
    const auto at = s.tokens.begin() + std::ptrdiff_t(s.published) * opt_.block_size;
    s.prefix = blocks_.publish(s.blocks[s.published], s.prefix, {at, at + opt_.block_size});
    ++s.published;
  }
}

std::vector<TokenEvent> Scheduler::finish_step(const std::vector<int>& tokens) {
  if (!planned_) throw std::logic_error("finish_step without plan_step");
  if (tokens.size() != step_.output_rows.size()) throw std::invalid_argument("finish_step: wrong token count");
  planned_ = false;
  std::vector<TokenEvent> events;
  std::size_t next = 0;
  for (auto& p : running_) {
    Sequence& s = *p;
    if (s.rows == 0) continue;
    const bool has_output = s.rows == s.pending();
    s.computed += s.rows;
    if (opt_.prefix_sharing) publish_full_blocks(s);
    if (!has_output) continue;
    const int token = tokens[next++];
    s.tokens.push_back(token);
    const auto& stop = s.request.stop_tokens;
    const bool stopped = std::find(stop.begin(), stop.end(), token) != stop.end();
    const bool finished = stopped || s.produced() >= s.request.max_new_tokens;
    events.push_back({s.id, token, finished, stopped});
    if (finished) {
      release(s);
      p.reset();
    }
  }
  running_.erase(std::remove(running_.begin(), running_.end(), nullptr), running_.end());
  return events;
}

}  // namespace pagedllm
