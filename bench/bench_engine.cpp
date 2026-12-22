// End-to-end benchmark: continuous batching at several concurrency levels.
//
// For each level C it keeps C requests in flight until 2 * C have finished
// (at least 4). Prompts are random token IDs and every request produces exactly
// --output tokens. Reported per level:
//   throughput        output tokens / wall time, median of the runs
//   ttft              request submitted to first token
//   itl               time between consecutive tokens of a request
//
// bench_engine --model DIR [--precision fp16] [--tensor-core-rows N]
//   [--concurrency 1,4,16] [--prompt 128] [--output 128] [--runs 5]
//   [--bandwidth GB/S] [--profile] [--grouped-attention] [--out FILE]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bench_util.h"
#include "pagedllm/engine.h"

using namespace pagedllm;
using Clock = std::chrono::steady_clock;

struct Args {
  std::string model, precision = "fp16", out, model_name;
  std::vector<int> concurrency{1, 4, 16};
  int prompt = 128, output = 128, runs = 5, tensor_core_rows = 0, max_rows = 512;
  double bandwidth = 0;
  bool profile = false, grouped_attention = false;
};

static Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--profile") {
      a.profile = true;
      continue;
    }
    if (k == "--grouped-attention") {
      a.grouped_attention = true;
      continue;
    }
    if (++i >= argc) throw std::invalid_argument("missing value for " + k);
    const std::string v = argv[i];
    if (k == "--model") a.model = v;
    else if (k == "--precision") a.precision = v;
    else if (k == "--out") a.out = v;
    else if (k == "--prompt") a.prompt = std::stoi(v);
    else if (k == "--output") a.output = std::stoi(v);
    else if (k == "--runs") a.runs = std::stoi(v);
    else if (k == "--tensor-core-rows") a.tensor_core_rows = std::stoi(v);
    else if (k == "--max-rows") a.max_rows = std::stoi(v);
    else if (k == "--bandwidth") a.bandwidth = std::stod(v);
    else if (k == "--concurrency") {
      a.concurrency.clear();
      std::stringstream s(v);
      for (std::string c; std::getline(s, c, ',');) a.concurrency.push_back(std::stoi(c));
    } else throw std::invalid_argument("unknown option " + k);
  }
  if (a.model.empty() || a.concurrency.empty() || a.runs < 1 || a.output < 2 || a.prompt < 1)
    throw std::invalid_argument("--model is required, --output must be at least 2");
  a.model_name = a.model.substr(a.model.find_last_of('/', a.model.size() - 2) + 1);
  return a;
}

struct Run {
  double seconds = 0;
  std::size_t tokens = 0;
  std::vector<double> ttft_ms, itl_ms;
};

static Run run_once(Engine& engine, const Args& a, int concurrency, std::mt19937& rng) {
  std::uniform_int_distribution<int> token(0, static_cast<int>(engine.model().config().vocab_size) - 1);
  const int total = std::max(4, 2 * concurrency);
  Run r;
  std::map<std::uint64_t, std::pair<Clock::time_point, bool>> live;  // time of the last event, and whether it was a token
  int submitted = 0;
  const auto start = Clock::now();
  while (submitted < total || engine.busy()) {
    while (submitted < total && static_cast<int>(live.size()) < concurrency) {
      Request q;
      q.prompt.resize(a.prompt);
      for (int& t : q.prompt) t = token(rng);
      q.max_new_tokens = a.output;
      live[engine.add(q)] = {Clock::now(), false};
      ++submitted;
    }
    const auto events = engine.step();
    const auto now = Clock::now();
    for (const TokenEvent& e : events) {
      auto& [last, has_token] = live.at(e.request);
      (has_token ? r.itl_ms : r.ttft_ms).push_back(std::chrono::duration<double, std::milli>(now - last).count());
      last = now;
      has_token = true;
      ++r.tokens;
      if (e.finished) live.erase(e.request);
    }
  }
  r.seconds = std::chrono::duration<double>(Clock::now() - start).count();
  return r;
}

static int benchmark(const Args& a) {
  const int most = *std::max_element(a.concurrency.begin(), a.concurrency.end());
  SchedulerOptions o;
  o.max_sequences = most;
  o.max_rows = std::max(a.max_rows, most);
  o.max_length = a.prompt + a.output;
  o.block_size = 16;
  o.num_blocks = most * ((o.max_length + o.block_size - 1) / o.block_size + 1);
  const auto t0 = Clock::now();
  Engine engine(a.model, o, parse_precision(a.precision), a.tensor_core_rows, a.grouped_attention);
  const double load_s = std::chrono::duration<double>(Clock::now() - t0).count();
  CudaModel& model = engine.model();
  const double weight_gb = double(model.weight_bytes()) / 1e9;
  std::printf("%s %s: weights %.3f GB, KV pool %.3f GB, loaded in %.1f s\n", a.model_name.c_str(), a.precision.c_str(),
              weight_gb, double(model.kv_bytes()) / 1e9, load_s);

  std::mt19937 rng(0);
  std::string rows;
  bool plausible = true;
  for (const int c : a.concurrency) {
    run_once(engine, a, c, rng);  // warm-up
    std::vector<double> throughput, itl, ttft;
    for (int i = 0; i < a.runs; ++i) {
      const Run r = run_once(engine, a, c, rng);
      throughput.push_back(double(r.tokens) / r.seconds);
      itl.insert(itl.end(), r.itl_ms.begin(), r.itl_ms.end());
      ttft.insert(ttft.end(), r.ttft_ms.begin(), r.ttft_ms.end());
    }
    const bench::Stats t = bench::summarize(throughput);
    const double p50 = bench::percentile(itl, 50), p99 = bench::percentile(itl, 99);
    std::printf("concurrency %-3d %8.1f tok/s [%.1f, %.1f]  ttft p50 %.1f ms  itl p50 %.2f p99 %.2f ms\n", c, t.median, t.min,
                t.max, bench::percentile(ttft, 50), p50, p99);
    // One request decoding alone reads every weight once per token, so memory
    // bandwidth caps its speed. Beating the cap means the benchmark is wrong.
    if (c == 1 && a.bandwidth > 0) {
      const double limit = a.bandwidth / (double(model.decode_bytes()) / 1e9), rate = 1000 / p50;
      std::printf("  decode %.1f tok/s is %.0f%% of the %.1f tok/s memory bandwidth limit\n", rate, 100 * rate / limit, limit);
      if (rate > limit) {
        std::fprintf(stderr, "FAIL: faster than memory bandwidth allows, the benchmark is broken\n");
        plausible = false;
      }
    }
    std::string profile;
    if (a.profile) {
      model.set_profiling(true);
      run_once(engine, a, c, rng);
      double total = 0;
      for (const auto& [name, ms] : model.profile_ms()) total += ms;
      for (const auto& [name, ms] : model.profile_ms()) {
        std::printf("    %-14s %6.1f%%  %.1f ms\n", name.c_str(), 100 * ms / total, ms);
        char item[96];
        std::snprintf(item, sizeof item, "%s\"%s\": %.3f", profile.empty() ? "" : ", ", name.c_str(), ms);
        profile += item;
      }
      model.set_profiling(false);
    }
    char head[256];
    std::snprintf(head, sizeof head, "%s    {\"concurrency\": %d, \"requests_per_run\": %d, \"output_tokens_per_s\": ", rows.empty() ? "" : ",\n",
                  c, std::max(4, 2 * c));
    char tail[256];
    std::snprintf(tail, sizeof tail, ", \"ttft_ms\": {\"p50\": %.3f, \"p99\": %.3f}, \"itl_ms\": {\"p50\": %.4f, \"p99\": %.4f}, \"kernel_ms\": {",
                  bench::percentile(ttft, 50), bench::percentile(ttft, 99), p50, p99);
    rows += head + bench::json_stats(t) + tail + profile + "}}";
  }

  const double peak_gb = double(model.device_bytes_in_use()) / 1e9;
  std::printf("GPU memory in use %.3f GB\n", peak_gb);
  if (!a.out.empty()) {
    std::FILE* f = bench::open_output(a.out);
    std::fprintf(f,
                 "{\n  \"benchmark\": \"engine\",\n  \"commit\": \"%s\",\n  \"gpu\": \"%s\",\n  \"driver\": \"%s\",\n"
                 "  \"model\": \"%s\",\n  \"precision\": \"%s\",\n  \"calibrated\": %s,\n  \"tensor_core_rows\": %d,\n  \"grouped_attention\": %s,\n  \"prompt_tokens\": %d,\n"
                 "  \"output_tokens\": %d,\n  \"max_rows_per_step\": %d,\n  \"runs\": %d,\n  \"weight_gb\": %.4f,\n"
                 "  \"kv_pool_gb\": %.4f,\n  \"gpu_memory_gb\": %.4f,\n  \"bandwidth_gb_per_s\": %.3f,\n  \"results\": [\n%s\n  ]\n}\n",
                 bench::env("PAGEDLLM_COMMIT").c_str(), model.device_name().c_str(), bench::env("PAGEDLLM_DRIVER").c_str(),
                 a.model_name.c_str(), a.precision.c_str(), model.calibrated() ? "true" : "false", a.tensor_core_rows, a.grouped_attention ? "true" : "false", a.prompt, a.output, o.max_rows, a.runs, weight_gb,
                 double(model.kv_bytes()) / 1e9, peak_gb, a.bandwidth, rows.c_str());
    std::fclose(f);
  }
  return plausible ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    if (cuda_device_count() == 0) throw std::runtime_error("no CUDA GPU found");
    return benchmark(a);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
