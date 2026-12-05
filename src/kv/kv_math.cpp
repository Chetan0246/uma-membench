// Storage-format maths for the KV module: IEEE binary16 <-> float32, int8 symmetric
// quantization, deterministic synthetic content and element access.
//
// FP16 here is a *storage* format. Values are stored as IEEE binary16 (2 bytes per
// element) and converted to float for arithmetic, because the module characterizes
// memory traffic — claiming FP16 arithmetic would be a different, unvalidated claim
// (docs/kv_workload_model.md §3).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#define UMB_HAVE_F16C_AVX2 1
#else
#define UMB_HAVE_F16C_AVX2 0
#endif

#include "umembench/kv.h"

namespace umb::kv {
namespace {

inline std::uint64_t mix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

}  // namespace

// ---------------------------------------------------------------------------
// IEEE binary16 (round-to-nearest-even), in software so it is explicit and testable
// ---------------------------------------------------------------------------
std::uint16_t float_to_half(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 31) & 0x1u;
  const std::uint32_t exponent = (bits >> 23) & 0xffu;
  std::uint32_t mantissa = bits & 0x7fffffu;
  const std::uint32_t half_sign = sign << 15;

  if (exponent == 0xffu) {  // Infinity or NaN
    return static_cast<std::uint16_t>(half_sign | 0x7c00u | (mantissa ? 0x0200u : 0u));
  }

  std::int32_t half_exp = static_cast<std::int32_t>(exponent) - 127 + 15;
  if (half_exp >= 0x1f) {  // overflow -> infinity
    return static_cast<std::uint16_t>(half_sign | 0x7c00u);
  }
  if (half_exp <= 0) {  // subnormal or underflow
    if (half_exp < -10) return static_cast<std::uint16_t>(half_sign);
    mantissa |= 0x800000u;  // restore the implicit leading bit
    const int shift = 14 - half_exp;
    std::uint32_t half_mant = mantissa >> shift;
    const std::uint32_t round_bit = 1u << (shift - 1);
    if ((mantissa & round_bit) != 0 &&
        ((mantissa & (round_bit - 1)) != 0 || (half_mant & 1u) != 0)) {
      ++half_mant;
    }
    return static_cast<std::uint16_t>(half_sign | half_mant);
  }

  std::uint32_t half_mant = mantissa >> 13;
  const std::uint32_t round_bit = 1u << 12;
  if ((mantissa & round_bit) != 0 && ((mantissa & (round_bit - 1)) != 0 || (half_mant & 1u) != 0)) {
    ++half_mant;
    if (half_mant == 0x400u) {  // mantissa overflow bumps the exponent
      half_mant = 0;
      ++half_exp;
      if (half_exp >= 0x1f) return static_cast<std::uint16_t>(half_sign | 0x7c00u);
    }
  }
  return static_cast<std::uint16_t>(half_sign | (static_cast<std::uint32_t>(half_exp) << 10) |
                                    half_mant);
}

float half_to_float(std::uint16_t half) {
#if defined(__F16C__)
  // The hardware conversion is exact for every binary16 value (including subnormals)
  // and independent of the current rounding mode, so it cannot change results — it
  // only removes ~10 ALU ops per element. Without F16C the software path below runs
  // and produces bit-identical values (exercised by tests/test_kv_model.cpp).
  return _cvtsh_ss(half);
#else
  const std::uint32_t sign = (half >> 15) & 0x1u;
  const std::uint32_t exponent = (half >> 10) & 0x1fu;
  const std::uint32_t mantissa = half & 0x3ffu;
  std::uint32_t bits = 0;

  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign << 31;  // +/- 0
    } else {
      // Subnormal half -> normal float: shift until the implicit bit appears.
      std::int32_t e = -1;
      std::uint32_t m = mantissa;
      do {
        ++e;
        m <<= 1;
      } while ((m & 0x400u) == 0);
      m &= 0x3ffu;
      bits = (sign << 31) | (static_cast<std::uint32_t>(127 - 15 - e) << 23) | (m << 13);
    }
  } else if (exponent == 0x1fu) {
    bits = (sign << 31) | 0x7f800000u | (mantissa << 13);  // inf / nan
  } else {
    bits = (sign << 31) | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

std::string_view to_string(Fp16Conv conv) {
  switch (conv) {
    case Fp16Conv::Auto: return "auto";
    case Fp16Conv::F16c: return "f16c";
    case Fp16Conv::Scalar: return "scalar";
  }
  return "unknown";
}

bool parse_fp16_conv(std::string_view text, Fp16Conv& out) {
  std::string v;
  v.reserve(text.size());
  for (char ch : text) {
    const auto c = static_cast<unsigned char>(ch);
    if (!std::isspace(c)) v.push_back(static_cast<char>(std::tolower(c)));
  }
  if (v == "auto") { out = Fp16Conv::Auto; return true; }
  if (v == "f16c" || v == "vector" || v == "avx") { out = Fp16Conv::F16c; return true; }
  if (v == "scalar" || v == "reference") { out = Fp16Conv::Scalar; return true; }
  return false;
}

bool fp16_f16c_available() {
#if UMB_HAVE_F16C_AVX2
  return true;
#else
  return false;
#endif
}

Fp16Conv resolve_fp16_conv(Fp16Conv conv) {
  if (conv != Fp16Conv::Auto) return conv;
  return fp16_f16c_available() ? Fp16Conv::F16c : Fp16Conv::Scalar;
}

void half_to_float_batch(const std::uint16_t* src, float* dst, std::size_t n, Fp16Conv conv) {
  const Fp16Conv mode = resolve_fp16_conv(conv);
#if UMB_HAVE_F16C_AVX2
  if (mode == Fp16Conv::F16c) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
      _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(halves));
    }
    for (; i < n; ++i) dst[i] = half_to_float(src[i]);
    return;
  }
#else
  (void)mode;
#endif
  for (std::size_t i = 0; i < n; ++i) dst[i] = half_to_float(src[i]);
}

// ---------------------------------------------------------------------------
// element access
// ---------------------------------------------------------------------------
float load_element(const std::byte* region, std::uint64_t index, DType dtype) {
  if (dtype == DType::Fp32) {
    float v = 0.0f;
    std::memcpy(&v, region + index * sizeof(float), sizeof(v));
    return v;
  }
  std::uint16_t h = 0;
  std::memcpy(&h, region + index * sizeof(std::uint16_t), sizeof(h));
  return half_to_float(h);
}

void store_element(std::byte* region, std::uint64_t index, DType dtype, float value) {
  if (dtype == DType::Fp32) {
    std::memcpy(region + index * sizeof(float), &value, sizeof(value));
    return;
  }
  const std::uint16_t h = float_to_half(value);
  std::memcpy(region + index * sizeof(std::uint16_t), &h, sizeof(h));
}

// ---------------------------------------------------------------------------
// deterministic content
// ---------------------------------------------------------------------------
float synthetic_value(std::uint64_t seed, std::uint64_t index) {
  const std::uint64_t h = mix64(seed + index * 0x9E3779B97F4A7C15ull);
  // Map to [-1, 1) via the signed 32-bit range: no platform-dependent float mode.
  const auto signed32 = static_cast<std::int32_t>(h >> 32);
  return static_cast<float>(static_cast<double>(signed32) / 2147483648.0);
}

void fill_pool(std::byte* pool, std::uint64_t elements, DType dtype, std::uint64_t seed) {
  if (dtype == DType::Fp32) {
    auto* out = reinterpret_cast<float*>(pool);
    for (std::uint64_t i = 0; i < elements; ++i) out[i] = synthetic_value(seed, i);
    return;
  }
  auto* out = reinterpret_cast<std::uint16_t*>(pool);
  for (std::uint64_t i = 0; i < elements; ++i) out[i] = float_to_half(synthetic_value(seed, i));
}

// ---------------------------------------------------------------------------
// int8 symmetric quantization
// ---------------------------------------------------------------------------
QuantResult quantize_dequantize_block(const std::byte* src, std::uint64_t src_element_offset,
                                      DType src_dtype, std::uint64_t count, std::int8_t* scratch_q,
                                      float* out, Fp16Conv conv) {
  QuantResult result;
  result.elements = count;
  if (count == 0) return result;

  // Decode a chunk of source elements into a stack buffer. Only the *decoding* differs
  // between modes (and both decoders are exact), so the quantization arithmetic below
  // — and therefore the int8 output — is identical in scalar and F16C mode.
  constexpr std::uint64_t kChunk = 256;
  float decoded[kChunk];
  const auto decode_chunk = [&](std::uint64_t start, std::uint64_t n) {
    if (src_dtype == DType::Fp32) {
      std::memcpy(decoded, src + (src_element_offset + start) * sizeof(float),
                  static_cast<std::size_t>(n) * sizeof(float));
    } else {
      half_to_float_batch(reinterpret_cast<const std::uint16_t*>(
                              src + (src_element_offset + start) * sizeof(std::uint16_t)),
                          decoded, static_cast<std::size_t>(n), conv);
    }
  };

  float absmax = 0.0f;
  for (std::uint64_t start = 0; start < count; start += kChunk) {
    const std::uint64_t n = std::min(kChunk, count - start);
    decode_chunk(start, n);
    for (std::uint64_t i = 0; i < n; ++i) absmax = std::max(absmax, std::fabs(decoded[i]));
  }
  // Symmetric scale: absmax maps to +127. An all-zero block gets scale 0 and
  // dequantizes back to exactly 0 (documented edge case).
  const float scale = (absmax == 0.0f) ? 0.0f : absmax / 127.0f;
  result.scale = scale;

  double abs_error_sum = 0.0;
  for (std::uint64_t start = 0; start < count; start += kChunk) {
    const std::uint64_t n = std::min(kChunk, count - start);
    decode_chunk(start, n);
    for (std::uint64_t j = 0; j < n; ++j) {
      const std::uint64_t i = start + j;
      const float v = decoded[j];
      std::int32_t q = 0;
      if (scale != 0.0f) {
        q = static_cast<std::int32_t>(std::lround(v / scale));
        q = std::clamp(q, -127, 127);
      }
      scratch_q[i] = static_cast<std::int8_t>(q);
      const float restored = static_cast<float>(scratch_q[i]) * scale;
      out[i] = restored;
      const float err = std::fabs(restored - v);
      abs_error_sum += static_cast<double>(err);
      result.max_abs_error = std::max(result.max_abs_error, err);
    }
  }
  result.mean_abs_error = abs_error_sum / static_cast<double>(count);
  return result;
}

}  // namespace umb::kv
