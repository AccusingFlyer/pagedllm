#include "pagedllm/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "pagedllm/json.h"

namespace pagedllm {
namespace {

std::size_t dtype_size(DType t) {
  switch (t) {
    case DType::F32: return 4;
    case DType::F16:
    case DType::BF16: return 2;
    case DType::I64: return 8;
  }
  throw std::logic_error("unknown dtype");
}

DType parse_dtype(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "I64") return DType::I64;
  throw std::runtime_error("unsupported safetensors dtype " + s);
}

float from_bits(std::uint32_t b) {
  float f;
  std::memcpy(&f, &b, sizeof f);
  return f;
}

// Tensor data may be unaligned, so read through memcpy.
template <typename T>
T load(const std::byte* p, std::size_t i) {
  T v;
  std::memcpy(&v, p + i * sizeof(T), sizeof(T));
  return v;
}

}  // namespace

// BF16 is the top half of an FP32.
float bf16_to_f32(std::uint16_t v) { return from_bits(std::uint32_t(v) << 16); }

float f16_to_f32(std::uint16_t v) {
  const std::uint32_t sign = std::uint32_t(v & 0x8000) << 16;
  const std::uint32_t exp = (v >> 10) & 0x1F;
  const std::uint32_t frac = v & 0x3FF;
  if (exp == 0) {  // zero or subnormal: frac * 2^-24
    const float mag = static_cast<float>(frac) * 5.9604644775390625e-8f;
    return sign ? -mag : mag;
  }
  if (exp == 31) return from_bits(sign | 0x7F800000 | (frac << 13));  // inf, NaN
  return from_bits(sign | ((exp + 112) << 23) | (frac << 13));        // 112 = 127 - 15
}

std::uint16_t f32_to_f16(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  const std::uint32_t sign = (bits >> 16) & 0x8000;
  bits &= 0x7FFFFFFF;
  if (bits > 0x7F800000) return static_cast<std::uint16_t>(sign | 0x7E00);   // NaN
  if (bits >= 0x477FF000) return static_cast<std::uint16_t>(sign | 0x7C00);  // rounds to infinity
  if (bits < 0x33000000) return static_cast<std::uint16_t>(sign);            // rounds to zero
  // Shift the significand down to FP16 precision, then round on what fell off.
  const std::uint32_t exp = bits >> 23;
  const std::uint32_t frac = (bits & 0x7FFFFF) | 0x800000;
  const std::uint32_t shift = exp < 113 ? 126 - exp : 13;  // subnormal results lose more bits
  std::uint32_t out = frac >> shift;
  const std::uint32_t rest = frac & ((1u << shift) - 1), halfway = 1u << (shift - 1);
  if (rest > halfway || (rest == halfway && (out & 1))) ++out;
  // Normal results still contain the implicit leading 1, which adds one to the exponent.
  if (exp >= 113) out += (exp - 113) << 10;
  return static_cast<std::uint16_t>(sign | out);
}

std::size_t TensorView::numel() const {
  std::size_t n = 1;
  for (std::size_t d : shape) n *= d;
  return n;
}

std::vector<float> TensorView::to_f32() const {
  std::vector<float> out(numel());
  switch (dtype) {
    case DType::F32:
      if (bytes) std::memcpy(out.data(), data, bytes);
      break;
    case DType::BF16:
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_to_f32(load<std::uint16_t>(data, i));
      break;
    case DType::F16:
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = f16_to_f32(load<std::uint16_t>(data, i));
      break;
    default:
      throw std::runtime_error("expected a float tensor");
  }
  return out;
}

std::vector<std::uint16_t> TensorView::to_f16() const {
  std::vector<std::uint16_t> out(numel());
  if (dtype == DType::F16) {
    if (bytes) std::memcpy(out.data(), data, bytes);
    return out;
  }
  if (dtype != DType::BF16 && dtype != DType::F32) throw std::runtime_error("expected a float tensor");
  bool overflow = false;
#pragma omp parallel for schedule(static) reduction(|| : overflow)
  for (std::size_t i = 0; i < out.size(); ++i) {
    const float v = dtype == DType::BF16 ? bf16_to_f32(load<std::uint16_t>(data, i)) : load<float>(data, i);
    out[i] = f32_to_f16(v);
    overflow = overflow || (out[i] & 0x7C00) == 0x7C00;
  }
  if (overflow) throw std::runtime_error("weight is NaN or too large for FP16");
  return out;
}

std::vector<std::int64_t> TensorView::to_i64() const {
  if (dtype != DType::I64) throw std::runtime_error("expected an I64 tensor");
  std::vector<std::int64_t> out(numel());
  if (bytes) std::memcpy(out.data(), data, bytes);
  return out;
}

SafeTensors::SafeTensors(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd, &st) == 0 && st.st_size > 0) {
    size_ = static_cast<std::size_t>(st.st_size);
    map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map_ == MAP_FAILED) map_ = nullptr;
  }
  ::close(fd);  // the mapping stays valid
  if (!map_) throw std::runtime_error("cannot map " + path + " (empty or unreadable)");
  try {
    parse(path);
  } catch (...) {
    ::munmap(map_, size_);
    throw;
  }
}

SafeTensors::~SafeTensors() { ::munmap(map_, size_); }

// The file is untrusted input, so every size and offset is checked.
void SafeTensors::parse(const std::string& path) {
  const auto fail = [&](const std::string& why) {
    throw std::runtime_error(path + " is not a valid safetensors file: " + why);
  };
  const auto* base = static_cast<const std::byte*>(map_);
  if (size_ < 8) fail("too short");
  std::uint64_t header_len = 0;
  for (int i = 0; i < 8; ++i) header_len |= std::to_integer<std::uint64_t>(base[i]) << (8 * i);
  if (header_len > size_ - 8) fail("header is longer than the file");

  const Json header =
      Json::parse(std::string_view(reinterpret_cast<const char*>(base) + 8, header_len));
  const std::byte* data = base + 8 + header_len;
  const std::size_t data_size = size_ - 8 - header_len;

  for (const auto& [name, info] : header.object()) {
    if (name == "__metadata__") continue;
    TensorView t{};
    t.dtype = parse_dtype(info.at("dtype").string());
    std::size_t bytes = dtype_size(t.dtype);
    for (const Json& d : info.at("shape").array()) {
      const std::int64_t dim = d.integer();
      if (dim < 0) fail(name + " has a negative dimension");
      const auto u = static_cast<std::size_t>(dim);
      if (u && bytes > std::numeric_limits<std::size_t>::max() / u) fail(name + " is too large");
      bytes *= u;
      t.shape.push_back(u);
    }
    const auto& range = info.at("data_offsets").array();
    if (range.size() != 2) fail(name + " has bad data_offsets");
    const std::int64_t begin = range[0].integer(), end = range[1].integer();
    if (begin < 0 || end < begin || static_cast<std::size_t>(end) > data_size)
      fail(name + " is outside the file");
    if (static_cast<std::size_t>(end - begin) != bytes) fail(name + " size does not match its shape");
    t.data = data + begin;
    t.bytes = bytes;
    tensors_.emplace(name, std::move(t));
  }
}

void write_safetensors(const std::string& path, const std::map<std::string, std::vector<float>>& tensors) {
  std::string header = "{";
  std::size_t offset = 0;
  for (const auto& [name, values] : tensors) {
    const std::size_t end = offset + values.size() * sizeof(float);
    header += (offset ? ",\"" : "\"") + name + "\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(values.size()) +
              "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
    offset = end;
  }
  header += "}";
  header.resize((header.size() + 7) / 8 * 8, ' ');  // keeps the data aligned
  std::ofstream f(path, std::ios::binary);
  for (int i = 0; i < 8; ++i) f.put(static_cast<char>(static_cast<std::uint64_t>(header.size()) >> (8 * i)));
  f << header;
  for (const auto& [name, values] : tensors)
    f.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!f.flush()) throw std::runtime_error("cannot write " + path);
}

const TensorView& SafeTensors::at(const std::string& name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("tensor missing: " + name);
  return it->second;
}

}  // namespace pagedllm
