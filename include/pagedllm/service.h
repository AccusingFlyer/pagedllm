#pragma once
// Runs an Engine on its own thread so that many clients can use it at once.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "pagedllm/engine.h"

namespace pagedllm {

class Service {
 public:
  // One client's view of a request. next() blocks until a token arrives.
  class Stream {
   public:
    // The next token, or nothing once the request has finished or failed.
    std::optional<TokenEvent> next();
    // Why the request failed, or empty. Valid after next() returned nothing.
    std::string error();
    bool stopped();  // ended on a stop token
    void cancel();

   private:
    friend class Service;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<TokenEvent> events_;
    std::string error_;
    bool done_ = false, stopped_ = false;
    std::atomic<bool> cancelled_{false};
  };

  explicit Service(Engine& engine, std::size_t max_queued = 1024);
  ~Service();  // fails whatever is still running

  // Throws std::invalid_argument for a bad request, std::runtime_error when full.
  std::shared_ptr<Stream> submit(const Request& request);

 private:
  void loop();
  static void finish(Stream& s, const std::string& error);

  Engine& engine_;
  std::size_t max_queued_;
  std::mutex mutex_;  // guards arrivals_ and stopping_
  std::condition_variable wake_;
  std::deque<std::pair<Request, std::shared_ptr<Stream>>> arrivals_;
  bool stopping_ = false;
  std::map<std::uint64_t, std::shared_ptr<Stream>> live_;  // engine thread only
  std::thread thread_;
};

}  // namespace pagedllm
