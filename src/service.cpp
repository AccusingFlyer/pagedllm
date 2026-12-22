#include "pagedllm/service.h"

#include <stdexcept>
#include <utility>

namespace pagedllm {

std::optional<TokenEvent> Service::Stream::next() {
  std::unique_lock<std::mutex> lock(mutex_);
  ready_.wait(lock, [&] { return done_ || !events_.empty(); });
  if (events_.empty()) return std::nullopt;
  const TokenEvent e = events_.front();
  events_.pop_front();
  return e;
}
std::string Service::Stream::error() {
  std::lock_guard<std::mutex> lock(mutex_);
  return error_;
}
bool Service::Stream::stopped() {
  std::lock_guard<std::mutex> lock(mutex_);
  return stopped_;
}
void Service::Stream::cancel() { cancelled_ = true; }

void Service::finish(Stream& s, const std::string& error) {
  {
    std::lock_guard<std::mutex> lock(s.mutex_);
    s.done_ = true;
    s.error_ = error;
  }
  s.ready_.notify_all();
}

Service::Service(Engine& engine, std::size_t max_queued)
    : engine_(engine), max_queued_(max_queued), thread_([this] { loop(); }) {}

Service::~Service() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  thread_.join();
}

std::shared_ptr<Service::Stream> Service::submit(const Request& request) {
  engine_.validate(request);
  auto stream = std::make_shared<Stream>();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || arrivals_.size() >= max_queued_) throw std::runtime_error("server is overloaded");
    arrivals_.emplace_back(request, stream);
  }
  wake_.notify_all();
  return stream;
}

void Service::loop() {
  for (;;) {
    std::deque<std::pair<Request, std::shared_ptr<Stream>>> arrivals;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [&] { return stopping_ || !arrivals_.empty() || engine_.busy(); });
      if (stopping_) {
        for (auto& [request, stream] : arrivals_) finish(*stream, "server is shutting down");
        for (auto& [id, stream] : live_) finish(*stream, "server is shutting down");
        return;
      }
      // Requests beyond the limit wait in arrivals_, where submit() counts them.
      while (!arrivals_.empty() && live_.size() + arrivals.size() < max_queued_) {
        arrivals.push_back(std::move(arrivals_.front()));
        arrivals_.pop_front();
      }
    }
    try {
      for (auto& [request, stream] : arrivals) live_[engine_.add(request)] = stream;
      for (auto it = live_.begin(); it != live_.end();) {
        if (it->second->cancelled_) {
          engine_.cancel(it->first);
          finish(*it->second, "cancelled");
          it = live_.erase(it);
        } else {
          ++it;
        }
      }
      if (!engine_.busy()) continue;
      for (const TokenEvent& e : engine_.step()) {
        const auto it = live_.find(e.request);
        Stream& s = *it->second;
        {
          std::lock_guard<std::mutex> lock(s.mutex_);
          s.events_.push_back(e);
          s.done_ = e.finished;
          s.stopped_ = e.stopped;
        }
        s.ready_.notify_all();
        if (e.finished) live_.erase(it);
      }
    } catch (const std::exception& e) {
      // A failed step leaves the engine in an unknown state: fail everything
      // and refuse new work rather than return wrong output.
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
      for (auto& [id, stream] : live_) finish(*stream, e.what());
      for (auto& [request, stream] : arrivals) finish(*stream, e.what());
      for (auto& [request, stream] : arrivals_) finish(*stream, e.what());
      return;
    }
  }
}

}  // namespace pagedllm
