#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace bench {

struct Stats {
  double median = 0, min = 0, max = 0;
};

// p from 0 to 100, interpolating between samples.
inline double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  const double at = p / 100 * static_cast<double>(v.size() - 1);
  const auto low = static_cast<std::size_t>(at);
  const std::size_t high = std::min(low + 1, v.size() - 1);
  return v[low] + (at - static_cast<double>(low)) * (v[high] - v[low]);
}

inline Stats summarize(const std::vector<double>& v) {
  return {percentile(v, 50), percentile(v, 0), percentile(v, 100)};
}

inline std::string json_stats(const Stats& s) {
  char text[128];
  std::snprintf(text, sizeof text, "{\"median\": %.4f, \"min\": %.4f, \"max\": %.4f}", s.median, s.min, s.max);
  return text;
}

// An environment variable, made safe to paste into JSON.
inline std::string env(const char* name) {
  const char* v = std::getenv(name);
  std::string out;
  for (const char* c = v ? v : "unknown"; *c; ++c)
    if (*c != '"' && *c != '\\' && static_cast<unsigned char>(*c) >= 0x20) out += *c;
  return out;
}

inline std::FILE* open_output(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "w");
  if (!f) throw std::runtime_error("cannot write " + path);
  return f;
}

}  // namespace bench
