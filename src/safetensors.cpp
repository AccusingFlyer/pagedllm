#include "pagedllm/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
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

const TensorView& SafeTensors::at(const std::string& name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("tensor missing: " + name);
  return it->second;
}

}  // namespace pagedllm
