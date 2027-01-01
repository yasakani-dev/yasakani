// SPDX-License-Identifier: Apache-2.0
// Fail-closed Mindfall MongrelKV staging, security verification, RoPE rebasing, and native YASAKANI layout packers.
#include "core/mongrelkv.hpp"

#include "kv/rotg4_codec.cuh"
#include "prim/bf16_math.cuh"
#include "prim/quant_fp4_fp8.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(__CUDACC__)
#define YSKN_MK_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define YSKN_MK_X86_64 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__)
#define YSKN_MK_ARM64_GNU 1
#include <arm_acle.h>
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#else
#define YSKN_MK_ARM64_GNU 0
#endif

namespace yskn::core {
namespace {

void secure_zero(void* ptr, size_t len) noexcept {
  volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
  for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

struct JoinAll {
  std::vector<std::thread> threads;
  JoinAll() = default;
  JoinAll(const JoinAll&) = delete;
  JoinAll& operator=(const JoinAll&) = delete;
  ~JoinAll() {
    for (std::thread& t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

template <typename Fn>
bool parallel_for_tasks(size_t n_tasks, Fn&& fn, std::string& err) {
  if (n_tasks == 0u) return true;
  if (n_tasks == 1u) return fn(0u, err);
  const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
  const size_t n_workers = std::min<size_t>(hw, n_tasks);
  if (n_workers <= 1u) {
    for (size_t i = 0; i < n_tasks; ++i) {
      if (!fn(i, err)) return false;
    }
    return true;
  }

  std::atomic<size_t> next_idx{0u};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string first_err;
  std::exception_ptr first_exc;

  auto worker = [&]() {
    std::string local_err;
    try {
      for (;;) {
        if (failed.load(std::memory_order_relaxed)) break;
        const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= n_tasks) break;
        local_err.clear();
        if (!fn(idx, local_err)) {
          if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(err_mu);
            first_err = local_err;
          }
          break;
        }
      }
    } catch (...) {
      if (!failed.exchange(true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(err_mu);
        first_exc = std::current_exception();
      }
    }
  };

  {
    JoinAll pool;
    pool.threads.reserve(n_workers - 1u);
    for (size_t w = 1u; w < n_workers; ++w) {
      pool.threads.emplace_back(worker);
    }
    worker();
  }

  if (first_exc) std::rethrow_exception(first_exc);
  if (failed.load(std::memory_order_acquire)) {
    err = first_err;
    return false;
  }
  return true;
}

// ============================================================================
// Fast IEEE 802.3 CRC32 (reflected polynomial 0xEDB88320)
//   - x86_64 PCLMULQDQ folding + slicing-by-8 tail (NEVER Castagnoli _mm_crc32_u64)
//   - ARM64 HW IEEE CRC32 (__crc32d/__crc32w/__crc32h/__crc32b)
//   - Portable slicing-by-8 software fallback
// ============================================================================

struct Crc32IeeeTables {
  uint32_t t[8][256];
  Crc32IeeeTables() noexcept {
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c >> 1u) ^ (0xEDB88320u & (0u - (c & 1u)));
      }
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256u; ++i) {
      for (int s = 1; s < 8; ++s) {
        t[s][i] = (t[s - 1][i] >> 8u) ^ t[0][t[s - 1][i] & 0xFFu];
      }
    }
  }
};

const Crc32IeeeTables& crc32_ieee_tables() noexcept {
  static const Crc32IeeeTables tb;
  return tb;
}

uint32_t crc32_ieee_sw(uint32_t crc, const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  const auto& T = crc32_ieee_tables().t;
  uint32_t c = ~crc;
  const uint8_t* p = data;
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  while (len > 0u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
    c = (c >> 8u) ^ T[0][(c ^ *p++) & 0xFFu];
    --len;
  }
  while (len >= 8u) {
    uint32_t lo = 0u, hi = 0u;
    std::memcpy(&lo, p, 4u);
    std::memcpy(&hi, p + 4u, 4u);
    lo ^= c;
    c = T[7][lo & 0xFFu] ^ T[6][(lo >> 8u) & 0xFFu] ^ T[5][(lo >> 16u) & 0xFFu] ^ T[4][lo >> 24u] ^
        T[3][hi & 0xFFu] ^ T[2][(hi >> 8u) & 0xFFu] ^ T[1][(hi >> 16u) & 0xFFu] ^ T[0][hi >> 24u];
    p += 8u;
    len -= 8u;
  }
#endif
  while (len-- > 0u) {
    c = (c >> 8u) ^ T[0][(c ^ *p++) & 0xFFu];
  }
  return ~c;
}

#if YSKN_MK_X86_64
bool cpu_has_pclmul_sse41() noexcept {
  static const bool ok = []() noexcept -> bool {
#if defined(_MSC_VER)
    int r0[4] = {}, r1[4] = {};
    __cpuid(r0, 0);
    if (r0[0] < 1) return false;
    __cpuid(r1, 1);
    return ((r1[2] & (1 << 1)) != 0) && ((r1[2] & (1 << 19)) != 0);
#else
    if (__get_cpuid_max(0u, nullptr) < 1u) return false;
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    __cpuid(1u, eax, ebx, ecx, edx);
    return ((ecx & (1u << 1)) != 0u) && ((ecx & (1u << 19)) != 0u);
#endif
  }();
  return ok;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline, target("pclmul,sse4.1")))
#endif
uint32_t crc32_ieee_pclmul(uint32_t crc, const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  if (len < 64u) return crc32_ieee_sw(crc, data, len);

  // Reflected IEEE 802.3 folding constants (Gopal et al. 2009):
  //   K1 = bitrev32(x^544 mod P) << 1 = 0x154442bd4
  //   K2 = bitrev32(x^480 mod P) << 1 = 0x1c6e41596
  //   K3 = bitrev32(x^160 mod P) << 1 = 0x1751997d0
  //   K4 = bitrev32(x^96  mod P) << 1 = 0x0ccaa009e
  //   K5 = bitrev32(x^64  mod P) << 1 = 0x163cd6124
  //   MU = bitrev33(floor(x^64 / P))  = 0x1f7011641
  //   P  = bitrev33(P_norm)           = 0x1db710641
  const __m128i rk1_rk2 = _mm_set_epi64x(static_cast<long long>(0x1c6e41596ULL),
                                         static_cast<long long>(0x154442bd4ULL));
  const __m128i rk3_rk4 = _mm_set_epi64x(static_cast<long long>(0x0ccaa009eULL),
                                         static_cast<long long>(0x1751997d0ULL));
  const __m128i rk5 = _mm_set_epi64x(0LL, static_cast<long long>(0x163cd6124ULL));
  const __m128i rk_barrett = _mm_set_epi64x(static_cast<long long>(0x1db710641ULL),
                                            static_cast<long long>(0x1f7011641ULL));
  const __m128i mask32 = _mm_set_epi32(0, 0, 0, -1);

  const uint8_t* p = data;
  __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16u));
  __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32u));
  __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48u));
  x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128(static_cast<int>(~crc)));
  p += 64u;
  len -= 64u;

  while (len >= 64u) {
    const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16u));
    const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32u));
    const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48u));
    x0 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, rk1_rk2, 0x00),
                                     _mm_clmulepi64_si128(x0, rk1_rk2, 0x11)), y0);
    x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, rk1_rk2, 0x00),
                                     _mm_clmulepi64_si128(x1, rk1_rk2, 0x11)), y1);
    x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, rk1_rk2, 0x00),
                                     _mm_clmulepi64_si128(x2, rk1_rk2, 0x11)), y2);
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, rk1_rk2, 0x00),
                                     _mm_clmulepi64_si128(x3, rk1_rk2, 0x11)), y3);
    p += 64u;
    len -= 64u;
  }

  // Fold 4x128 -> 1x128
  x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, rk3_rk4, 0x00),
                                   _mm_clmulepi64_si128(x0, rk3_rk4, 0x11)), x1);
  x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, rk3_rk4, 0x00),
                                   _mm_clmulepi64_si128(x1, rk3_rk4, 0x11)), x2);
  x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, rk3_rk4, 0x00),
                                   _mm_clmulepi64_si128(x2, rk3_rk4, 0x11)), x3);

  while (len >= 16u) {
    const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, rk3_rk4, 0x00),
                                     _mm_clmulepi64_si128(x3, rk3_rk4, 0x11)), y);
    p += 16u;
    len -= 16u;
  }

  // Fold 128 -> 64 -> Barrett 32
  __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x3, rk3_rk4, 0x10), _mm_srli_si128(x3, 8));
  t = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), rk5, 0x00), _mm_srli_si128(t, 4));
  const __m128i t1 = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), rk_barrett, 0x00), mask32);
  const __m128i t2 = _mm_clmulepi64_si128(t1, rk_barrett, 0x10);
  const uint32_t out_crc = ~static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(t, t2), 1));
  return (len > 0u) ? crc32_ieee_sw(out_crc, p, len) : out_crc;
}
#endif  // YSKN_MK_X86_64

#if YSKN_MK_ARM64_GNU
#if defined(__ARM_FEATURE_CRC32) || defined(__linux__)
bool cpu_has_arm64_crc32() noexcept {
#if defined(__ARM_FEATURE_CRC32)
  return true;
#else
  static const bool ok = (::getauxval(AT_HWCAP) & (1UL << 7)) != 0UL;
  return ok;
#endif
}

#if !defined(__ARM_FEATURE_CRC32)
__attribute__((noinline, target("+crc")))
#endif
uint32_t crc32_ieee_arm64(uint32_t crc, const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  uint32_t c = ~crc;
  const uint8_t* p = data;
  while (len > 0u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
    c = __crc32b(c, *p++);
    --len;
  }
  while (len >= 8u) {
    uint64_t v = 0u;
    std::memcpy(&v, p, 8u);
    c = __crc32d(c, v);
    p += 8u;
    len -= 8u;
  }
  if (len >= 4u) {
    uint32_t v = 0u;
    std::memcpy(&v, p, 4u);
    c = __crc32w(c, v);
    p += 4u;
    len -= 4u;
  }
  if (len >= 2u) {
    uint16_t v = 0u;
    std::memcpy(&v, p, 2u);
    c = __crc32h(c, v);
    p += 2u;
    len -= 2u;
  }
  if (len > 0u) c = __crc32b(c, *p);
  return ~c;
}
#endif
#endif  // YSKN_MK_ARM64_GNU

// ============================================================================
// Fast FIPS 180-4 SHA-256
//   - x86_64 SHA-NI (CPUID leaf 7 EBX bit 29 + leaf 1 ECX bits 9 & 19)
//   - ARM64 SHA2 (__ARM_FEATURE_SHA2 or Linux getauxval(AT_HWCAP) + target("+crypto"))
//   - Portable scalar fallback
// ============================================================================

alignas(16) constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (32u - n));
}

void sha256_transform_scalar(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
  uint32_t w[64];
  for (size_t blk = 0u; blk < n_blocks; ++blk) {
    const uint8_t* p = data + blk * 64u;
    for (unsigned int i = 0u; i < 16u; ++i) {
      w[i] = (static_cast<uint32_t>(p[i * 4u]) << 24u) |
             (static_cast<uint32_t>(p[i * 4u + 1u]) << 16u) |
             (static_cast<uint32_t>(p[i * 4u + 2u]) << 8u) |
             static_cast<uint32_t>(p[i * 4u + 3u]);
    }
    for (unsigned int i = 16u; i < 64u; ++i) {
      const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (unsigned int i = 0u; i < 64u; ++i) {
      const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
      const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
  }
}

#if YSKN_MK_X86_64
bool cpu_has_shani() noexcept {
  static const bool ok = []() noexcept -> bool {
#if defined(_MSC_VER)
    int r0[4] = {}, r1[4] = {}, r7[4] = {};
    __cpuid(r0, 0);
    if (r0[0] < 7) return false;
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    return ((r1[2] & (1 << 9)) != 0) && ((r1[2] & (1 << 19)) != 0) && ((r7[1] & (1 << 29)) != 0);
#else
    if (__get_cpuid_max(0u, nullptr) < 7u) return false;
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    __cpuid(1u, eax, ebx, ecx, edx);
    if (((ecx & (1u << 9)) == 0u) || ((ecx & (1u << 19)) == 0u)) return false;
    __cpuid_count(7u, 0u, eax, ebx, ecx, edx);
    return (ebx & (1u << 29)) != 0u;
#endif
  }();
  return ok;
}

#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline, target("sha,ssse3,sse4.1")))
#endif
void sha256_transform_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
  const __m128i shuf_mask = _mm_set_epi64x(static_cast<long long>(0x0c0d0e0f08090a0bULL),
                                           static_cast<long long>(0x0405060700010203ULL));

  // Load state [a, b, c, d] and [e, f, g, h] -> STATE0 = [f, e, b, a], STATE1 = [h, g, d, c]
  __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state)), 0xB1);
  __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4)), 0x1B);
  __m128i s0 = _mm_alignr_epi8(tmp, s1, 8);
  s1 = _mm_blend_epi16(s1, tmp, 0xF0);

  for (size_t blk = 0u; blk < n_blocks; ++blk) {
    const uint8_t* p = data + blk * 64u;
    const __m128i abef_save = s0;
    const __m128i cdgh_save = s1;

    __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), shuf_mask);
    __m128i msg = _mm_add_epi32(m0, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 0)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);

    __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), shuf_mask);
    msg = _mm_add_epi32(m1, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 4)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
    m0 = _mm_sha256msg1_epu32(m0, m1);

    __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), shuf_mask);
    msg = _mm_add_epi32(m2, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 8)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
    m1 = _mm_sha256msg1_epu32(m1, m2);

    __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), shuf_mask);
    msg = _mm_add_epi32(m3, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 12)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    m0 = _mm_sha256msg2_epu32(_mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4)), m3);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);
    m2 = _mm_sha256msg1_epu32(m2, m3);

#define YSKN_SHANI_QUAD_STEP(ma, mb, md, k_off)                                                    \
  do {                                                                                             \
    msg = _mm_add_epi32((ma), _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + (k_off)))); \
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);                                                       \
    (mb) = _mm_sha256msg2_epu32(_mm_add_epi32((mb), _mm_alignr_epi8((ma), (md), 4)), (ma));        \
    msg = _mm_shuffle_epi32(msg, 0x0E);                                                            \
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);                                                       \
    (md) = _mm_sha256msg1_epu32((md), (ma));                                                       \
  } while (0)

    YSKN_SHANI_QUAD_STEP(m0, m1, m3, 16);
    YSKN_SHANI_QUAD_STEP(m1, m2, m0, 20);
    YSKN_SHANI_QUAD_STEP(m2, m3, m1, 24);
    YSKN_SHANI_QUAD_STEP(m3, m0, m2, 28);
    YSKN_SHANI_QUAD_STEP(m0, m1, m3, 32);
    YSKN_SHANI_QUAD_STEP(m1, m2, m0, 36);
    YSKN_SHANI_QUAD_STEP(m2, m3, m1, 40);
    YSKN_SHANI_QUAD_STEP(m3, m0, m2, 44);
    YSKN_SHANI_QUAD_STEP(m0, m1, m3, 48);
#undef YSKN_SHANI_QUAD_STEP

    // Rounds 52..55 (finish m2 = w[56..59])
    msg = _mm_add_epi32(m1, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 52)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    m2 = _mm_sha256msg2_epu32(_mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4)), m1);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);

    // Rounds 56..59 (finish m3 = w[60..63])
    msg = _mm_add_epi32(m2, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 56)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    m3 = _mm_sha256msg2_epu32(_mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4)), m2);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);

    // Rounds 60..63
    msg = _mm_add_epi32(m3, _mm_load_si128(reinterpret_cast<const __m128i*>(kSha256K + 60)));
    s1 = _mm_sha256rnds2_epu32(s1, s0, msg);
    msg = _mm_shuffle_epi32(msg, 0x0E);
    s0 = _mm_sha256rnds2_epu32(s0, s1, msg);

    s0 = _mm_add_epi32(s0, abef_save);
    s1 = _mm_add_epi32(s1, cdgh_save);
  }

  // Unpack STATE0 = [f, e, b, a], STATE1 = [h, g, d, c] -> [a, b, c, d] and [e, f, g, h]
  tmp = _mm_shuffle_epi32(s0, 0x1B);
  s1 = _mm_shuffle_epi32(s1, 0xB1);
  s0 = _mm_blend_epi16(tmp, s1, 0xF0);
  s1 = _mm_alignr_epi8(s1, tmp, 8);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state), s0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), s1);
}
#endif  // YSKN_MK_X86_64

#if YSKN_MK_ARM64_GNU
#if defined(__ARM_FEATURE_SHA2) || defined(__linux__)
bool cpu_has_arm64_sha2() noexcept {
#if defined(__ARM_FEATURE_SHA2)
  return true;
#else
  static const bool ok = (::getauxval(AT_HWCAP) & (1UL << 6)) != 0UL;
  return ok;
#endif
}

#if !defined(__ARM_FEATURE_SHA2)
__attribute__((noinline, target("+crypto")))
#endif
void sha256_transform_arm64(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
  uint32x4_t st0 = vld1q_u32(state);
  uint32x4_t st1 = vld1q_u32(state + 4);
  for (size_t blk = 0u; blk < n_blocks; ++blk) {
    const uint8_t* p = data + blk * 64u;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));
    uint32x4_t a = st0;
    uint32x4_t b = st1;
#define YSKN_ARM64_SHA2_STEP(w0, w1, w2, w3, k_off, upd)                \
  do {                                                                  \
    const uint32x4_t t = vaddq_u32((w0), vld1q_u32(kSha256K + (k_off))); \
    const uint32x4_t old_a = a;                                         \
    a = vsha256hq_u32(a, b, t);                                         \
    b = vsha256h2q_u32(b, old_a, t);                                    \
    if (upd) (w0) = vsha256su1q_u32(vsha256su0q_u32((w0), (w1)), (w2), (w3)); \
  } while (0)
    YSKN_ARM64_SHA2_STEP(m0, m1, m2, m3, 0, true);
    YSKN_ARM64_SHA2_STEP(m1, m2, m3, m0, 4, true);
    YSKN_ARM64_SHA2_STEP(m2, m3, m0, m1, 8, true);
    YSKN_ARM64_SHA2_STEP(m3, m0, m1, m2, 12, true);
    YSKN_ARM64_SHA2_STEP(m0, m1, m2, m3, 16, true);
    YSKN_ARM64_SHA2_STEP(m1, m2, m3, m0, 20, true);
    YSKN_ARM64_SHA2_STEP(m2, m3, m0, m1, 24, true);
    YSKN_ARM64_SHA2_STEP(m3, m0, m1, m2, 28, true);
    YSKN_ARM64_SHA2_STEP(m0, m1, m2, m3, 32, true);
    YSKN_ARM64_SHA2_STEP(m1, m2, m3, m0, 36, true);
    YSKN_ARM64_SHA2_STEP(m2, m3, m0, m1, 40, true);
    YSKN_ARM64_SHA2_STEP(m3, m0, m1, m2, 44, true);
    YSKN_ARM64_SHA2_STEP(m0, m1, m2, m3, 48, false);
    YSKN_ARM64_SHA2_STEP(m1, m2, m3, m0, 52, false);
    YSKN_ARM64_SHA2_STEP(m2, m3, m0, m1, 56, false);
    YSKN_ARM64_SHA2_STEP(m3, m0, m1, m2, 60, false);
#undef YSKN_ARM64_SHA2_STEP
    st0 = vaddq_u32(st0, a);
    st1 = vaddq_u32(st1, b);
  }
  vst1q_u32(state, st0);
  vst1q_u32(state + 4, st1);
}
#endif
#endif  // YSKN_MK_ARM64_GNU

void sha256_transform_blocks(uint32_t state[8], const uint8_t* data, size_t n_blocks) noexcept {
  if (n_blocks == 0u) return;
#if YSKN_MK_X86_64
  if (cpu_has_shani()) {
    sha256_transform_shani(state, data, n_blocks);
    return;
  }
#elif YSKN_MK_ARM64_GNU && (defined(__ARM_FEATURE_SHA2) || defined(__linux__))
  if (cpu_has_arm64_sha2()) {
    sha256_transform_arm64(state, data, n_blocks);
    return;
  }
#endif
  sha256_transform_scalar(state, data, n_blocks);
}

mk_status_t fast_hmac_sha256(const uint8_t* key, size_t key_len, const uint8_t* msg, size_t msg_len,
                             uint8_t out_mac[MK_SHA256_BYTES]) noexcept {
  if (!key || key_len == 0u || !out_mac || (!msg && msg_len > 0u)) return MK_ERR_INVALID_ARG;
  uint8_t k_block[64] = {};
  uint8_t ipad[64];
  uint8_t opad[64];
  uint8_t inner_digest[MK_SHA256_BYTES];
  if (key_len > 64u) {
    mongrelkv_sha256(key, key_len, k_block);
  } else {
    std::memcpy(k_block, key, key_len);
  }
  for (size_t i = 0u; i < 64u; ++i) {
    ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
    opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5Cu);
  }
  MongrelKvSha256Ctx ctx;
  mongrelkv_sha256_init(ctx);
  mongrelkv_sha256_update(ctx, ipad, sizeof(ipad));
  if (msg_len > 0u) mongrelkv_sha256_update(ctx, msg, msg_len);
  mongrelkv_sha256_final(ctx, inner_digest);

  mongrelkv_sha256_init(ctx);
  mongrelkv_sha256_update(ctx, opad, sizeof(opad));
  mongrelkv_sha256_update(ctx, inner_digest, sizeof(inner_digest));
  mongrelkv_sha256_final(ctx, out_mac);

  secure_zero(k_block, sizeof(k_block));
  secure_zero(ipad, sizeof(ipad));
  secure_zero(opad, sizeof(opad));
  secure_zero(inner_digest, sizeof(inner_digest));
  return MK_OK;
}

// ============================================================================
// Inline bit-exact IEEE-754 F16 / BF16 helpers (0-ULP parity with <mongrelkv.h>)
// ============================================================================

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline int8_t u8_to_i8(uint8_t b) noexcept {
  return (b < 128u) ? static_cast<int8_t>(b) : static_cast<int8_t>(static_cast<int>(b) - 256);
}

inline bool f16_bits_to_f32_finite(uint16_t h, float& out) noexcept {
  if ((h & 0x7C00u) == 0x7C00u) return false;
  const uint32_t sign = (static_cast<uint32_t>(h >> 15u)) << 31u;
  const uint32_t exp = (static_cast<uint32_t>(h >> 10u)) & 0x1Fu;
  const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      uint32_t e = 0u;
      uint32_t fl = frac;
      while ((fl & 0x0400u) == 0u) {
        fl <<= 1u;
        e += 1u;
      }
      fl &= 0x03FFu;
      bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
    }
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
  }
  out = yskn::prim::bits_to_f32(bits);
  return true;
}

inline bool is_f32_nonfinite(float v) noexcept {
  return (yskn::prim::f32_to_bits(v) & 0x7F800000u) == 0x7F800000u;
}

bool dequant_mkkv_slice_f32(const uint8_t* data, size_t data_len, const uint8_t* scales_f16, size_t scales_len,
                            mk_mkkv_quant_t quant, size_t n_elements, float* out_f32, std::string& err) {
  if (quant == MK_MKKV_QUANT_BF16) {
    if (data_len != n_elements * 2u || scales_len != 0u) {
      err = "mongrelkv: MKKV BF16 slice length mismatch";
      return false;
    }
    uint32_t bad = 0u;
    for (size_t i = 0u; i < n_elements; ++i) {
      const uint16_t bits = read_u16_le(data + i * 2u);
      bad |= ((bits & 0x7F80u) == 0x7F80u) ? 1u : 0u;
      out_f32[i] = yskn::prim::bf16_to_f32(bits);
    }
    if (bad) {
      err = "mongrelkv: non-finite BF16 value in MKKV layer";
      return false;
    }
    return true;
  }
  if ((n_elements % 32u) != 0u) {
    err = "mongrelkv: MKKV quantized element count not divisible by 32";
    return false;
  }
  const size_t n_groups = n_elements / 32u;
  if (quant == MK_MKKV_QUANT_INT8_G32) {
    if (data_len != n_elements || scales_len != n_groups * 2u) {
      err = "mongrelkv: MKKV INT8_G32 slice length mismatch";
      return false;
    }
    for (size_t g = 0u; g < n_groups; ++g) {
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) {
        err = "mongrelkv: non-finite FP16 scale in MKKV INT8_G32";
        return false;
      }
      if ((s_bits & 0x8000u) != 0u) {
        err = "mongrelkv: negative FP16 scale in MKKV INT8_G32";
        return false;
      }
      float scale = 0.0f;
      if (!f16_bits_to_f32_finite(s_bits, scale)) {
        err = "mongrelkv: non-finite FP16 scale in MKKV INT8_G32";
        return false;
      }
      const uint8_t* gp = data + g * 32u;
      float* op = out_f32 + g * 32u;
      if (s_bits == 0u) {
        uint8_t nonzero = 0u;
        for (size_t j = 0u; j < 32u; ++j) {
          nonzero |= gp[j];
          op[j] = 0.0f;
        }
        if (nonzero != 0u) {
          err = "mongrelkv: zero scale with non-zero element in MKKV INT8_G32";
          return false;
        }
      } else {
        uint32_t bad_q = 0u;
        for (size_t j = 0u; j < 32u; ++j) {
          const int8_t q = u8_to_i8(gp[j]);
          bad_q |= (q == INT8_MIN) ? 1u : 0u;
          op[j] = static_cast<float>(q) * scale;
        }
        if (bad_q) {
          err = "mongrelkv: non-canonical -128 in MKKV INT8_G32";
          return false;
        }
      }
    }
    return true;
  }
  if (quant == MK_MKKV_QUANT_INT4_G32) {
    if (data_len != n_elements / 2u || scales_len != n_groups * 2u) {
      err = "mongrelkv: MKKV INT4_G32 slice length mismatch";
      return false;
    }
    for (size_t g = 0u; g < n_groups; ++g) {
      float scale = 0.0f;
      if (!f16_bits_to_f32_finite(read_u16_le(scales_f16 + g * 2u), scale)) {
        err = "mongrelkv: non-finite FP16 scale in MKKV INT4_G32";
        return false;
      }
      const uint8_t* gp = data + g * 16u;
      float* op = out_f32 + g * 32u;
      for (size_t b = 0u; b < 16u; ++b) {
        const uint8_t packed = gp[b];
        const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
        const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
        op[b * 2u] = static_cast<float>(lo) * scale;
        op[b * 2u + 1u] = static_cast<float>(hi) * scale;
      }
    }
    return true;
  }
  err = "mongrelkv: unsupported MKKV quantization kind";
  return false;
}

bool validate_mkkv_slice_raw(const uint8_t* data, size_t data_len, const uint8_t* scales_f16, size_t scales_len,
                             mk_mkkv_quant_t quant, size_t n_elements, std::string& err) {
  if (quant == MK_MKKV_QUANT_BF16) {
    if (data_len != n_elements * 2u || scales_len != 0u) {
      err = "mongrelkv: MKKV BF16 length mismatch";
      return false;
    }
    uint32_t bad = 0u;
    for (size_t i = 0u; i < n_elements; ++i) {
      const uint16_t bits = read_u16_le(data + i * 2u);
      bad |= ((bits & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    }
    if (bad) {
      err = "mongrelkv: non-finite BF16 value in MKKV layer";
      return false;
    }
    return true;
  }
  if ((n_elements % 32u) != 0u) {
    err = "mongrelkv: MKKV quantized element count not divisible by 32";
    return false;
  }
  const size_t n_groups = n_elements / 32u;
  if (quant == MK_MKKV_QUANT_INT8_G32) {
    if (data_len != n_elements || scales_len != n_groups * 2u) {
      err = "mongrelkv: MKKV INT8_G32 length mismatch";
      return false;
    }
    for (size_t g = 0u; g < n_groups; ++g) {
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) {
        err = "mongrelkv: non-finite FP16 scale in MKKV INT8_G32";
        return false;
      }
      if ((s_bits & 0x8000u) != 0u) {
        err = "mongrelkv: negative FP16 scale in MKKV INT8_G32";
        return false;
      }
      const uint8_t* gp = data + g * 32u;
      if (s_bits == 0u) {
        uint8_t nonzero = 0u;
        for (size_t j = 0u; j < 32u; ++j) nonzero |= gp[j];
        if (nonzero != 0u) {
          err = "mongrelkv: zero scale with non-zero element in MKKV INT8_G32";
          return false;
        }
      } else {
        uint32_t bad_q = 0u;
        for (size_t j = 0u; j < 32u; ++j) bad_q |= (gp[j] == 0x80u) ? 1u : 0u;
        if (bad_q) {
          err = "mongrelkv: non-canonical -128 in MKKV INT8_G32";
          return false;
        }
      }
    }
    return true;
  }
  if (quant == MK_MKKV_QUANT_INT4_G32) {
    if (data_len != n_elements / 2u || scales_len != n_groups * 2u) {
      err = "mongrelkv: MKKV INT4_G32 length mismatch";
      return false;
    }
    uint32_t bad = 0u;
    for (size_t g = 0u; g < n_groups; ++g) {
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      bad |= ((s_bits & 0x7C00u) == 0x7C00u) ? 1u : 0u;
    }
    if (bad) {
      err = "mongrelkv: non-finite FP16 scale in MKKV INT4_G32";
      return false;
    }
    return true;
  }
  err = "mongrelkv: unsupported MKKV quantization kind";
  return false;
}

bool normalize_hex64(const std::string& raw, std::string& out) {
  if (raw.size() != 64u) return false;
  out.resize(64u);
  for (size_t i = 0; i < 64u; ++i) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    if (!std::isxdigit(c)) return false;
    out[i] = static_cast<char>(std::tolower(c));
  }
  return true;
}

bool mk_str_decode_hex32_trimmed(const mk_str_t& s, uint8_t out_digest[MK_SHA256_BYTES]) {
  if (!s.ptr) return false;
  size_t start = 0u, end = s.len;
  auto is_ws = [](uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  while (start < end && is_ws(static_cast<uint8_t>(s.ptr[start]))) ++start;
  while (end > start && is_ws(static_cast<uint8_t>(s.ptr[end - 1u]))) --end;
  if (end - start != MK_SHA256_HEX_LEN) return false;
  char tmp[MK_SHA256_HEX_LEN + 1u];
  std::memcpy(tmp, s.ptr + start, MK_SHA256_HEX_LEN);
  tmp[MK_SHA256_HEX_LEN] = '\0';
  return mk_hex_decode_32(tmp, out_digest) == MK_OK;
}

bool mk_str_ct_eq_lit(const mk_str_t& s, const char* expected) {
  if (!s.ptr || !expected) return false;
  const size_t elen = std::strlen(expected);
  if (s.len != elen) return false;
  return mk_ct_eq(s.ptr, expected, elen) != 0;
}

void split_parent_and_name(const std::string& path, std::string& dir, std::string& name) {
  const size_t pos = path.find_last_of("/\\");
  if (pos == std::string::npos) {
    dir.clear();
    name = path;
  } else if (pos == 0) {
    dir = path.substr(0, 1);
    name = path.substr(1u);
  } else {
    dir = path.substr(0, pos);
    name = path.substr(pos + 1u);
  }
}

bool read_file_from_dir(const std::string& dir, const std::string& rel_path, size_t max_bytes,
                        std::vector<uint8_t>& out, mk_status_t& st_out) {
  uint8_t* ptr = nullptr;
  size_t len = 0;
  st_out = mk_read_file_confined(dir.c_str(), rel_path.c_str(), max_bytes, &ptr, &len);
  if (st_out != MK_OK) {
    if (ptr) std::free(ptr);
    return false;
  }
  out.assign(ptr, ptr + len);
  std::free(ptr);
  return true;
}

bool read_hmac_key_file_strict(const std::string& path, std::string& out_key, std::string& err) {
  out_key.clear();
  if (path.empty() || path.find('\0') != std::string::npos) {
    err = "mongrelkv: invalid empty or NUL-containing HMAC key file path";
    return false;
  }
#if defined(_WIN32)
  std::string kdir, kname;
  split_parent_and_name(path, kdir, kname);
  std::vector<uint8_t> key_bytes;
  mk_status_t st = MK_OK;
  if (!read_file_from_dir(kdir.empty() ? "." : kdir, kname, 65536u, key_bytes, st)) {
    err = std::string("mongrelkv: cannot read HMAC key file (") + mk_status_str(st) + ")";
    return false;
  }
  out_key.assign(key_bytes.begin(), key_bytes.end());
#else
  int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    err = std::string("mongrelkv: cannot open HMAC key file: ") + std::strerror(errno);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    err = std::string("mongrelkv: fstat failed on HMAC key file: ") + std::strerror(e);
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    err = "mongrelkv: HMAC key file must be a regular non-symlink file";
    return false;
  }
  if ((st.st_mode & 0077) != 0) {
    ::close(fd);
    err = "mongrelkv: HMAC key file must not be accessible to group or other (chmod 0600)";
    return false;
  }
  if (st.st_size <= 0 || st.st_size > 65536) {
    ::close(fd);
    err = "mongrelkv: HMAC key file size must be in [1, 65536] bytes";
    return false;
  }
  out_key.reserve(static_cast<size_t>(st.st_size));
  char buf[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      const int e = errno;
      ::close(fd);
      out_key.clear();
      err = std::string("mongrelkv: read failed on HMAC key file: ") + std::strerror(e);
      return false;
    }
    if (n == 0) break;
    if (out_key.size() + static_cast<size_t>(n) > 65536u) {
      ::close(fd);
      out_key.clear();
      err = "mongrelkv: HMAC key file exceeds 64 KiB limit";
      return false;
    }
    out_key.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
#endif
  while (!out_key.empty() && (out_key.back() == '\n' || out_key.back() == '\r')) out_key.pop_back();
  if (out_key.empty()) {
    err = "mongrelkv: configured HMAC key file is empty";
    return false;
  }
  return true;
}

std::string mk_str_to_string(const mk_str_t& s) {
  return (s.ptr && s.len > 0u) ? std::string(s.ptr, s.len) : std::string();
}

bool has_nul(const std::string& s) {
  return s.find('\0') != std::string::npos;
}

bool check_finite_f32(const float* p, size_t n, const char* label, std::string& err) {
  uint32_t bad = 0u;
  for (size_t i = 0; i < n; ++i) {
    bad |= is_f32_nonfinite(p[i]) ? 1u : 0u;
  }
  if (bad) {
    err = std::string("mongrelkv: non-finite float in ") + label;
    return false;
  }
  return true;
}

bool convert_mk_manifest(const mk_manifest_t& m, MongrelKvManifest& out, std::string& err) {
  out = {};
  if (m.has_enable_thinking && m.enable_thinking != 0u) {
    err = "mongrelkv: manifest enable_thinking must be strict boolean false";
    return false;
  }
  auto opt_hex64 = [&](const mk_str_t& s, const char* label, std::string& dst) -> bool {
    const std::string v = mk_str_to_string(s);
    if (!v.empty() && !normalize_hex64(v, dst)) {
      err = std::string("mongrelkv: manifest.") + label + " must be 64 hex chars";
      return false;
    }
    return true;
  };
  if (!opt_hex64(m.content_hash, "content_hash", out.content_hash) ||
      !opt_hex64(m.checksum, "checksum", out.checksum)) {
    return false;
  }
  if (m.has_system_prompt_sha256 &&
      !opt_hex64(m.system_prompt_sha256, "system_prompt_sha256", out.system_prompt_sha256)) {
    return false;
  }
  if (m.has_manifest_hmac_hex && !opt_hex64(m.manifest_hmac_hex, "manifest_hmac_hex", out.hmac_sha256)) {
    return false;
  }
  if (m.has_captured_token_origin) out.captured_token_origin = static_cast<int64_t>(m.captured_token_origin);
  out.valid_from_ts = m.valid_from_ts;
  out.valid_to_ts = m.valid_to_ts;
  if (m.has_base_fingerprint) {
    if (!m.base_fingerprint.has_vo_basis_sha256 || !m.base_fingerprint.has_is_oscar_rv_folded ||
        !normalize_hex64(mk_str_to_string(m.base_fingerprint.vo_basis_sha256), out.vo_basis_sha256)) {
      err = "mongrelkv: invalid manifest.base_fingerprint provenance";
      return false;
    }
    out.is_oscar_rv_folded = m.base_fingerprint.is_oscar_rv_folded != 0u;
    out.has_base_fingerprint = true;
  }
  return true;
}

// Fast manifest-bundle verification keeping 100% parity with upstream mk_verify_manifest_bundle
// (HMAC, envelope cross-checks, .raw content_hash + combined checksum binding, TTL, thinking/origin),
// eliminating duplicate page CRC32/SHA-256 passes and using hardware SHA-256 on sidecar/combined digests.
mk_status_t verify_manifest_bundle_fast(const uint8_t* page_bytes, size_t page_len,
                                        const uint8_t* manifest_json, size_t manifest_len,
                                        const uint8_t* raw_bytes, size_t raw_len, bool has_raw_sidecar,
                                        const uint8_t* hmac_key, size_t hmac_key_len,
                                        bool is_hybrid_page, int64_t current_unix_ts,
                                        mk_manifest_t& out_manifest) {
  std::memset(&out_manifest, 0, sizeof(out_manifest));
  if (!page_bytes || !manifest_json || manifest_len == 0u) return MK_ERR_INVALID_ARG;
  if (has_raw_sidecar && !raw_bytes && raw_len > 0u) return MK_ERR_INVALID_ARG;

  mk_manifest_t m{};
  mk_status_t st = mk_manifest_parse(manifest_json, manifest_len, &m);
  if (st != MK_OK) return st;

  // Fast-path: when no HMAC key and no .raw/combined checksum digests are present, delegate directly to
  // canonical mk_verify_manifest_bundle with page CRC32 & SHA-256 already verified once by caller.
  if ((!hmac_key || hmac_key_len == 0u) && m.content_hash.len == 0u && m.checksum.len == 0u) {
    mk_manifest_free(&m);
    mk_bundle_policy_t bpol{};
    bpol.check_crc32 = 0;
    bpol.expected_crc32 = 0u;
    bpol.expected_page_sha256 = nullptr;
    bpol.is_hybrid_page = is_hybrid_page ? 1 : 0;
    bpol.check_valid_ts = 1;
    bpol.current_unix_ts = current_unix_ts;
    return mk_verify_manifest_bundle(page_bytes, page_len, manifest_json, manifest_len,
                                     has_raw_sidecar ? raw_bytes : nullptr, has_raw_sidecar ? raw_len : 0u,
                                     has_raw_sidecar ? 1 : 0, &bpol, &out_manifest);
  }

  struct Guard {
    mk_manifest_t* p;
    bool commit = false;
    ~Guard() {
      if (!commit) mk_manifest_free(p);
    }
  } guard{&m, false};

  mk_hybrid_envelope_t hyb_env{};
  if (is_hybrid_page) {
    st = mk_hybrid_envelope_decode(page_bytes, page_len, &hyb_env);
    if (st != MK_OK) return st;
  }

  if (m.has_enable_thinking && m.enable_thinking != 0u) return MK_ERR_SECURITY;
  if (is_hybrid_page && m.has_captured_token_origin && m.captured_token_origin != 0u) return MK_ERR_SECURITY;

  if (hmac_key && hmac_key_len > 0u) {
    uint8_t tag_d[MK_SHA256_BYTES] = {};
    uint8_t act_mac[MK_SHA256_BYTES] = {};
    if (!m.has_manifest_hmac_hex || !mk_str_decode_hex32_trimmed(m.manifest_hmac_hex, tag_d)) {
      secure_zero(tag_d, sizeof(tag_d));
      return MK_ERR_HMAC_MISMATCH;
    }
    uint8_t* canon = nullptr;
    size_t canon_len = 0u;
    st = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
    if (st != MK_OK) {
      secure_zero(tag_d, sizeof(tag_d));
      return st;
    }
    st = fast_hmac_sha256(hmac_key, hmac_key_len, canon, canon_len, act_mac);
    mk_free(canon);
    const bool mac_ok = (st == MK_OK) && (mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES) != 0);
    secure_zero(tag_d, sizeof(tag_d));
    secure_zero(act_mac, sizeof(act_mac));
    if (!mac_ok) return (st != MK_OK) ? st : MK_ERR_HMAC_MISMATCH;
  }

  const bool require_binding = (hmac_key != nullptr && hmac_key_len > 0u);
  if (require_binding) {
    uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
    uint8_t act_raw[MK_SHA256_BYTES], act_comb[MK_SHA256_BYTES];
    if (!mk_str_decode_hex32_trimmed(m.content_hash, exp_ch) ||
        !mk_str_decode_hex32_trimmed(m.checksum, exp_cs)) {
      return MK_ERR_SECURITY;
    }
    if (!has_raw_sidecar) return MK_ERR_SECURITY;
    // Hash .raw ONCE and fork SHA-256 state for combined_page_checksum(raw || 0x01 || page).
    MongrelKvSha256Ctx rctx;
    mongrelkv_sha256_init(rctx);
    if (raw_bytes && raw_len > 0u) mongrelkv_sha256_update(rctx, raw_bytes, raw_len);
    MongrelKvSha256Ctx cctx = rctx;
    mongrelkv_sha256_final(rctx, act_raw);
    if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
      secure_zero(&cctx, sizeof(cctx));
      return MK_ERR_DIGEST_MISMATCH;
    }
    const uint8_t sep = 0x01u;
    mongrelkv_sha256_update(cctx, &sep, 1u);
    if (page_len > 0u) mongrelkv_sha256_update(cctx, page_bytes, page_len);
    mongrelkv_sha256_final(cctx, act_comb);
    if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;
  } else if (m.content_hash.len > 0u || m.checksum.len > 0u) {
    uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
    const bool check_ch = (m.content_hash.len > 0u);
    const bool check_cs = (m.checksum.len > 0u);
    if (!has_raw_sidecar) return MK_ERR_SECURITY;
    if (check_ch && !mk_str_decode_hex32_trimmed(m.content_hash, exp_ch)) return MK_ERR_DIGEST_MISMATCH;
    if (check_cs && !mk_str_decode_hex32_trimmed(m.checksum, exp_cs)) return MK_ERR_DIGEST_MISMATCH;
    MongrelKvSha256Ctx rctx;
    mongrelkv_sha256_init(rctx);
    if (raw_bytes && raw_len > 0u) mongrelkv_sha256_update(rctx, raw_bytes, raw_len);
    if (check_ch) {
      MongrelKvSha256Ctx tmp_ctx = rctx;
      mongrelkv_sha256_final(tmp_ctx, act_d);
      if (!mk_ct_eq(act_d, exp_ch, MK_SHA256_BYTES)) {
        secure_zero(&rctx, sizeof(rctx));
        return MK_ERR_DIGEST_MISMATCH;
      }
    }
    if (check_cs) {
      const uint8_t sep = 0x01u;
      mongrelkv_sha256_update(rctx, &sep, 1u);
      if (page_len > 0u) mongrelkv_sha256_update(rctx, page_bytes, page_len);
      mongrelkv_sha256_final(rctx, act_d);
      if (!mk_ct_eq(act_d, exp_cs, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;
    } else {
      secure_zero(&rctx, sizeof(rctx));
    }
  }

  if (is_hybrid_page) {
    uint8_t m_d[MK_FINGERPRINT_BYTES];
    if (m.has_n_pos && m.n_pos != hyb_env.n_pos) return MK_ERR_SECURITY;
    if (m.has_tmax && m.tmax != hyb_env.tmax) return MK_ERR_SECURITY;
    if (m.has_family) {
      const char* exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
      if (!mk_str_ct_eq_lit(m.family, exp_fam)) return MK_ERR_SECURITY;
    }
    if (m.model_fingerprint.len > 0u) {
      if (!mk_str_decode_hex32_trimmed(m.model_fingerprint, m_d) ||
          !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_SECURITY;
      }
    }
    if (m.tokenizer_fingerprint.len > 0u) {
      if (!mk_str_decode_hex32_trimmed(m.tokenizer_fingerprint, m_d) ||
          !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_SECURITY;
      }
    }
    if (m.has_adapter_fingerprint && m.adapter_fingerprint.len > 0u) {
      if (!mk_str_decode_hex32_trimmed(m.adapter_fingerprint, m_d) ||
          !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_SECURITY;
      }
    }
    if (m.has_prefix_token_sha256) {
      if (!mk_str_decode_hex32_trimmed(m.prefix_token_sha256, m_d) ||
          !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_SECURITY;
      }
    }
  }

  if (current_unix_ts < m.valid_from_ts || (m.valid_to_ts > 0 && current_unix_ts > m.valid_to_ts)) {
    return MK_ERR_SECURITY;
  }

  guard.commit = true;
  out_manifest = m;
  return MK_OK;
}

bool stage_decoded_wire(const uint8_t* raw, size_t raw_len, int64_t pos_offset, int64_t captured_token_origin,
                        const MongrelKvRequest* req_opt, bool expand_mkkv_f32, bool borrow_wire,
                        StagedMongrelKv& out, std::string& err) {
  out.format = mk_detect_format(raw, raw_len);
  if (out.format == MK_FORMAT_MKKV) {
    mk_mkkv_page_t page{};
    mk_status_t pst = MK_OK;
    if (raw_len >= MK_MKKV_HEADER_BYTES && std::memcmp(raw, "MKKV", 4u) == 0 && raw[6u] == 8u) {
      // Canonical scope_id = 8 ("generic_global"): 1..=64 strictly ascending global layers,
      // v1 requires is_global==1, has_local=false; legacy scopes 0..=7 stay untouched via mk_mkkv_parse.
      size_t max_blob_bytes = static_cast<size_t>(1024ull * 1024ull * 1024ull);
      uint64_t max_decoded_bytes = 4ull * 1024ull * 1024ull * 1024ull;
#ifdef MK_MAX_DECODED_BYTES
      {
        size_t mb = 0u, md = 0u;
        mk_status_t lst = mk_resolve_max_page_bytes(&mb);
        if (lst == MK_OK) lst = mk_resolve_max_decoded_bytes(&md);
        if (lst != MK_OK) {
          pst = lst;
        } else {
          max_blob_bytes = mb;
          max_decoded_bytes = static_cast<uint64_t>(md);
        }
      }
#endif
      if (pst != MK_OK) {
      } else if (raw_len > max_blob_bytes) {
        pst = MK_ERR_SIZE_LIMIT;
      } else {
        const auto rd32 = [](const uint8_t* p) noexcept -> uint32_t {
          return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
                 (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
        };
        const uint16_t version = read_u16_le(raw + 4u);
        const uint8_t quant_byte = raw[7u];
        const uint16_t group_size = read_u16_le(raw + 8u);
        const uint16_t n_kv_heads = read_u16_le(raw + 10u);
        const uint32_t n_tokens = rd32(raw + 12u);
        const uint16_t n_layers = read_u16_le(raw + 16u);
        const uint16_t flags = read_u16_le(raw + 18u);
        mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
        uint8_t is_mixed_v2 = 0u;
        size_t desc_bytes = 0u;
        if (flags != 0u) {
          pst = MK_ERR_BAD_FLAGS;
        } else if (n_tokens == 0u || n_kv_heads == 0u || n_layers == 0u || n_layers > 64u) {
          pst = MK_ERR_BAD_HEADER;
        } else if (version == MK_MKKV_VERSION_V1) {
          if (quant_byte == 0u) page_quant = MK_MKKV_QUANT_BF16;
          else if (quant_byte == 1u) page_quant = MK_MKKV_QUANT_INT8_G32;
          else if (quant_byte == 2u) page_quant = MK_MKKV_QUANT_INT4_G32;
          else pst = MK_ERR_BAD_QUANT;
          const uint16_t exp_gs = (page_quant == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
          if (pst == MK_OK && group_size != exp_gs) pst = MK_ERR_BAD_HEADER;
          desc_bytes = MK_MKKV_V1_LAYER_DESC_BYTES;
        } else if (version == MK_MKKV_VERSION_V2) {
          if (quant_byte != MK_MKKV_QUANT_MIXED_V2) pst = MK_ERR_BAD_QUANT;
          else if (group_size != 0u) pst = MK_ERR_BAD_HEADER;
          is_mixed_v2 = 1u;
          desc_bytes = MK_MKKV_V2_LAYER_DESC_BYTES;
        } else {
          pst = MK_ERR_UNSUPPORTED_VERSION;
        }
        if (pst == MK_OK) {
          auto* layers = static_cast<mk_mkkv_layer_view_t*>(std::calloc(n_layers, sizeof(mk_mkkv_layer_view_t)));
          if (layers == nullptr) {
            pst = MK_ERR_ALLOC;
          } else {
            size_t pos = MK_MKKV_HEADER_BYTES;
            uint64_t expanded_fp32 = 0u;
            uint16_t prev_lid = 0u;
            for (uint16_t i = 0u; i < n_layers && pst == MK_OK; ++i) {
              if (desc_bytes > raw_len - pos) { pst = MK_ERR_TRUNCATED; break; }
              const uint8_t* d = raw + pos;
              pos += desc_bytes;
              const uint16_t lid = read_u16_le(d);
              const uint16_t head_dim = read_u16_le(d + 2u);
              if ((i > 0u && lid <= prev_lid) || head_dim == 0u) { pst = MK_ERR_BAD_HEADER; break; }
              prev_lid = lid;
              mk_mkkv_quant_t lq = page_quant;
              uint32_t k_len = 0u, v_len = 0u, ks_len = 0u, vs_len = 0u;
              if (version == MK_MKKV_VERSION_V1) {
                if (d[4u] != 1u) { pst = MK_ERR_BAD_HEADER; break; }
                if (d[5u] != 0u) { pst = MK_ERR_BAD_FLAGS; break; }
                k_len = rd32(d + 6u);
                v_len = rd32(d + 10u);
                ks_len = rd32(d + 14u);
                vs_len = rd32(d + 18u);
              } else {
                if (d[4u] == 1u) lq = MK_MKKV_QUANT_BF16;
                else if (d[4u] == 2u) lq = MK_MKKV_QUANT_INT8_G32;
                else if (d[4u] == 3u) lq = MK_MKKV_QUANT_INT4_G32;
                else { pst = MK_ERR_BAD_QUANT; break; }
                const uint8_t exp_gs = (lq == MK_MKKV_QUANT_BF16) ? 0u : static_cast<uint8_t>(MK_MKKV_GROUP_SIZE);
                if (d[5u] != exp_gs) { pst = MK_ERR_BAD_HEADER; break; }
                if (d[6u] != 0u || d[7u] != 0u) { pst = MK_ERR_BAD_FLAGS; break; }
                k_len = rd32(d + 8u);
                v_len = rd32(d + 12u);
                ks_len = rd32(d + 16u);
                vs_len = rd32(d + 20u);
              }
              const uint64_t n_el64 = static_cast<uint64_t>(n_tokens) * n_kv_heads * head_dim;
              if (n_el64 == 0u || n_el64 > max_decoded_bytes / 8u) { pst = MK_ERR_SIZE_LIMIT; break; }
              const uint64_t layer_fp32 = n_el64 * 8u;
              if (layer_fp32 > max_decoded_bytes - expanded_fp32) { pst = MK_ERR_SIZE_LIMIT; break; }
              expanded_fp32 += layer_fp32;
              const size_t n_el = static_cast<size_t>(n_el64);
              size_t exp_dlen = 0u, exp_slen = 0u;
              if (lq == MK_MKKV_QUANT_BF16) {
                exp_dlen = n_el * 2u;
              } else {
                if ((head_dim % 32u) != 0u) { pst = MK_ERR_BAD_HEADER; break; }
                exp_slen = (n_el / 32u) * 2u;
                if (lq == MK_MKKV_QUANT_INT8_G32) {
                  exp_dlen = n_el;
                } else {
                  if ((n_el % 2u) != 0u) { pst = MK_ERR_BAD_HEADER; break; }
                  exp_dlen = n_el / 2u;
                }
              }
              if (k_len != exp_dlen || v_len != exp_dlen || ks_len != exp_slen || vs_len != exp_slen) {
                pst = MK_ERR_BAD_HEADER;
                break;
              }
              const size_t need = exp_dlen * 2u + exp_slen * 2u;
              if (need > raw_len - pos) { pst = MK_ERR_TRUNCATED; break; }
              layers[i].layer_id = lid;
              layers[i].head_dim = head_dim;
              layers[i].is_global = 1u;
              layers[i].quant = lq;
              layers[i].k_data = raw + pos; layers[i].k_data_len = exp_dlen; pos += exp_dlen;
              layers[i].v_data = raw + pos; layers[i].v_data_len = exp_dlen; pos += exp_dlen;
              layers[i].k_scales_f16 = exp_slen ? (raw + pos) : nullptr; layers[i].k_scales_len = exp_slen; pos += exp_slen;
              layers[i].v_scales_f16 = exp_slen ? (raw + pos) : nullptr; layers[i].v_scales_len = exp_slen; pos += exp_slen;
            }
            if (pst == MK_OK && pos != raw_len) pst = MK_ERR_TRAILING_BYTES;
            if (pst == MK_OK) {
              page.version = version;
              page.scope = static_cast<mk_mkkv_scope_t>(8);
              page.page_quant = page_quant;
              page.group_size = group_size;
              page.n_kv_heads = n_kv_heads;
              page.n_tokens = n_tokens;
              page.n_layers = n_layers;
              page.is_mixed_v2 = is_mixed_v2;
              page.layers = layers;
            } else {
              std::free(layers);
            }
          }
        }
      }
    } else {
      pst = mk_mkkv_parse(raw, raw_len, /*strict_bolt_geometry=*/0, &page);
    }
    if (pst != MK_OK) {
      err = std::string("mongrelkv: invalid MKKV page (") + mk_status_str(pst) + ")";
      return false;
    }
    struct Guard {
      mk_mkkv_page_t* p;
      ~Guard() { mk_mkkv_page_free(p); }
    } guard{&page};

    out.mkkv.version = page.version;
    out.mkkv.scope = page.scope;
    out.mkkv.n_kv_heads = page.n_kv_heads;
    out.mkkv.n_tokens = page.n_tokens;
    out.mkkv.captured_token_origin = captured_token_origin;
    out.mkkv.layers.resize(page.n_layers);

    bool any_local = false;
    size_t total_f32_bytes = 0u;
    std::vector<size_t> layer_elems(page.n_layers, 0u);
    for (size_t i = 0u; i < page.n_layers; ++i) {
      const mk_mkkv_layer_view_t& lv = page.layers[i];
      if (!lv.is_global) any_local = true;
      const uint64_t elems64 = static_cast<uint64_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
      if (elems64 == 0u || elems64 > kMongrelKvMaxPageBytes / (2u * sizeof(float))) {
        err = "mongrelkv: MKKV layer expanded FP32 size exceeds 256 MiB ceiling";
        return false;
      }
      const size_t elems = static_cast<size_t>(elems64);
      const size_t layer_f32_bytes = elems * 2u * sizeof(float);
      if (layer_f32_bytes > kMongrelKvMaxPageBytes - total_f32_bytes) {
        err = "mongrelkv: MKKV total expanded FP32 size exceeds 256 MiB ceiling";
        return false;
      }
      total_f32_bytes += layer_f32_bytes;
      layer_elems[i] = elems;

      StagedMkkvLayer& sl = out.mkkv.layers[i];
      sl.layer_id = lv.layer_id;
      sl.head_dim = lv.head_dim;
      sl.is_global = lv.is_global != 0;
      sl.quant = lv.quant;
      sl.k_raw_off = lv.k_data ? static_cast<size_t>(lv.k_data - raw) : 0u;
      sl.k_raw_len = lv.k_data_len;
      sl.v_raw_off = lv.v_data ? static_cast<size_t>(lv.v_data - raw) : 0u;
      sl.v_raw_len = lv.v_data_len;
      sl.k_scales_off = lv.k_scales_f16 ? static_cast<size_t>(lv.k_scales_f16 - raw) : 0u;
      sl.k_scales_len = lv.k_scales_len;
      sl.v_scales_off = lv.v_scales_f16 ? static_cast<size_t>(lv.v_scales_f16 - raw) : 0u;
      sl.v_scales_len = lv.v_scales_len;
    }
    out.mkkv.has_local_swa_layers = any_local;
    out.mkkv.is_sparse_global_only = !any_local && page.n_layers > 0u;
    if (any_local && (pos_offset > 0 || captured_token_origin != 0)) {
      err = "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0";
      return false;
    }

    if (expand_mkkv_f32) {
      // Pre-allocate layer FP32 buffers then dequantize in parallel across layers.
      for (size_t i = 0u; i < page.n_layers; ++i) {
        out.mkkv.layers[i].k_f32.resize(layer_elems[i]);
        out.mkkv.layers[i].v_f32.resize(layer_elems[i]);
      }
      const bool ok = parallel_for_tasks(
          page.n_layers,
          [&](size_t i, std::string& lerr) -> bool {
            const mk_mkkv_layer_view_t& lv = page.layers[i];
            StagedMkkvLayer& sl = out.mkkv.layers[i];
            if (!dequant_mkkv_slice_f32(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant,
                                        layer_elems[i], sl.k_f32.data(), lerr)) {
              return false;
            }
            if (!dequant_mkkv_slice_f32(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant,
                                        layer_elems[i], sl.v_f32.data(), lerr)) {
              return false;
            }
            return true;
          },
          err);
      if (!ok) return false;
      out.mkkv.f32_validated_finite = true;
      out.mkkv.has_raw_wire = false;
      out.mkkv.wire_validated_finite = false;
    } else if (borrow_wire) {
      // Zero-copy view into caller-pinned wire buffer.
      // For scope_id == 8 (parsed without mk_mkkv_parse), validate raw wire finiteness/canonicality eagerly
      // so scope_id == 8 matches mk_mkkv_parse's fail-closed guarantees identically.
      if (page.scope == static_cast<mk_mkkv_scope_t>(8)) {
        const bool ok = parallel_for_tasks(
            page.n_layers,
            [&](size_t i, std::string& lerr) -> bool {
              const mk_mkkv_layer_view_t& lv = page.layers[i];
              if (!validate_mkkv_slice_raw(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant,
                                           layer_elems[i], lerr)) {
                return false;
              }
              if (!validate_mkkv_slice_raw(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant,
                                           layer_elems[i], lerr)) {
                return false;
              }
              return true;
            },
            err);
        if (!ok) return false;
        out.mkkv.wire_validated_finite = true;
      } else {
        out.mkkv.wire_validated_finite = false;
      }
      out.mkkv.borrowed_wire_ptr = raw;
      out.mkkv.borrowed_wire_len = raw_len;
      out.mkkv.has_raw_wire = true;
      out.mkkv.f32_validated_finite = false;
    } else {
      // Standalone wire staging: validate finiteness/canonicality directly on raw bytes without 256 MiB FP32 expansion.
      const bool ok = parallel_for_tasks(
          page.n_layers,
          [&](size_t i, std::string& lerr) -> bool {
            const mk_mkkv_layer_view_t& lv = page.layers[i];
            if (!validate_mkkv_slice_raw(lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, lv.quant,
                                         layer_elems[i], lerr)) {
              return false;
            }
            if (!validate_mkkv_slice_raw(lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, lv.quant,
                                         layer_elems[i], lerr)) {
              return false;
            }
            return true;
          },
          err);
      if (!ok) return false;
      out.mkkv.wire_owner.assign(raw, raw + raw_len);
      out.mkkv.has_raw_wire = true;
      out.mkkv.wire_validated_finite = true;
      out.mkkv.f32_validated_finite = false;
    }
    return true;
  }

  if (out.format == MK_FORMAT_MHSP) {
    if (pos_offset != 0 || captured_token_origin != 0) {
      err = "mongrelkv: MHSP pages require pos_offset == 0 and captured_token_origin == 0";
      return false;
    }
    mk_mhsp_page_t page{};
    const mk_status_t mst = mk_mhsp_decode(raw, raw_len, &page);
    if (mst != MK_OK) {
      err = std::string("mongrelkv: invalid MHSP page (") + mk_status_str(mst) + ")";
      return false;
    }
    struct Guard {
      mk_mhsp_page_t* p;
      ~Guard() { mk_mhsp_page_free(p); }
    } guard{&page};

    if (page.header.enable_thinking != 0u) {
      err = "mongrelkv: MHSP header enable_thinking must be 0 (thinking mode forbidden)";
      return false;
    }

    auto verify_prefix_sha = [&](const int32_t* toks, size_t n_toks, const char* label) -> bool {
      if (!toks || n_toks < page.envelope.n_pos) {
        err = label;
        return false;
      }
      MongrelKvSha256Ctx pctx;
      mongrelkv_sha256_init(pctx);
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
      mongrelkv_sha256_update(pctx, reinterpret_cast<const uint8_t*>(toks),
                              static_cast<size_t>(page.envelope.n_pos) * sizeof(uint32_t));
#else
      for (uint32_t i = 0; i < page.envelope.n_pos; ++i) {
        const uint32_t u = static_cast<uint32_t>(toks[i]);
        const uint8_t le[4] = {
            static_cast<uint8_t>(u & 0xFFu),
            static_cast<uint8_t>((u >> 8) & 0xFFu),
            static_cast<uint8_t>((u >> 16) & 0xFFu),
            static_cast<uint8_t>((u >> 24) & 0xFFu),
        };
        mongrelkv_sha256_update(pctx, le, 4u);
      }
#endif
      uint8_t pdig[MK_SHA256_BYTES];
      mongrelkv_sha256_final(pctx, pdig);
      if (!mk_ct_eq(pdig, page.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
        err = label;
        return false;
      }
      return true;
    };
    if (!verify_prefix_sha(page.tok_hist, page.tok_hist_len, "mongrelkv: MHSP tok_hist prefix_token_sha256 mismatch")) {
      return false;
    }

    if (req_opt != nullptr) {
      if (req_opt->expected_model_fp.has_value() && req_opt->expected_tokenizer_fp.has_value()) {
        const uint8_t* exp_a = req_opt->expected_adapter_fp ? req_opt->expected_adapter_fp->data() : nullptr;
        const mk_status_t fst = mk_hybrid_envelope_verify_fingerprints(
            &page.envelope, req_opt->expected_model_fp->data(), req_opt->expected_tokenizer_fp->data(), exp_a);
        if (fst != MK_OK) {
          err = std::string("mongrelkv: MHSP envelope fingerprint mismatch (") + mk_status_str(fst) + ")";
          return false;
        }
      } else {
        if (req_opt->expected_model_fp.has_value() &&
            !mk_ct_eq(page.envelope.model_fingerprint, req_opt->expected_model_fp->data(), MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope model_fingerprint mismatch";
          return false;
        }
        if (req_opt->expected_tokenizer_fp.has_value() &&
            !mk_ct_eq(page.envelope.tokenizer_fingerprint, req_opt->expected_tokenizer_fp->data(),
                      MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope tokenizer_fingerprint mismatch";
          return false;
        }
        if (req_opt->expected_adapter_fp.has_value() &&
            !mk_ct_eq(page.envelope.adapter_fingerprint, req_opt->expected_adapter_fp->data(), MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope adapter_fingerprint mismatch";
          return false;
        }
      }
      if (!req_opt->prefix_tokens.empty() &&
          !verify_prefix_sha(req_opt->prefix_tokens.data(), req_opt->prefix_tokens.size(),
                             "mongrelkv: MHSP prefix_token_sha256 mismatch")) {
        return false;
      }
    }

    out.mhsp.envelope = page.envelope;
    out.mhsp.header = page.header;
    out.mhsp.layers.reserve(page.n_layer_rows);
    for (size_t i = 0; i < page.n_layer_rows; ++i) {
      const mk_mhsp_layer_t& src = page.layers[i];
      StagedMhspLayer dst;
      dst.row = src.row;
      if (src.k_bytes && src.kv_bytes_len) dst.k_bytes.assign(src.k_bytes, src.k_bytes + src.kv_bytes_len);
      if (src.v_bytes && src.kv_bytes_len) dst.v_bytes.assign(src.v_bytes, src.v_bytes + src.kv_bytes_len);
      if (src.indexer_ring && src.indexer_ring_len)
        dst.indexer_ring.assign(src.indexer_ring, src.indexer_ring + src.indexer_ring_len);
      if (src.indexer_pooled_keys && src.indexer_pooled_len)
        dst.indexer_pooled_keys.assign(src.indexer_pooled_keys, src.indexer_pooled_keys + src.indexer_pooled_len);
      if (src.gdn_conv_state && src.gdn_conv_len)
        dst.gdn_conv_state.assign(src.gdn_conv_state, src.gdn_conv_state + src.gdn_conv_len);
      if (src.gdn_state && src.gdn_state_len)
        dst.gdn_state.assign(src.gdn_state, src.gdn_state + src.gdn_state_len);
      out.mhsp.layers.push_back(std::move(dst));
    }
    if (page.ple_conv && page.ple_conv_len) out.mhsp.ple_conv.assign(page.ple_conv, page.ple_conv + page.ple_conv_len);
    if (page.tok_hist && page.tok_hist_len) out.mhsp.tok_hist.assign(page.tok_hist, page.tok_hist + page.tok_hist_len);
    if (page.last_h_nextn && page.last_h_nextn_len)
      out.mhsp.last_h_nextn.assign(page.last_h_nextn, page.last_h_nextn + page.last_h_nextn_len);
    return true;
  }

  if (out.format == MK_FORMAT_CHSP) {
    mk_chsp_page_t page{};
    const mk_status_t cst = mk_chsp_decode(raw, raw_len, &page);
    if (cst != MK_OK) {
      err = std::string("mongrelkv: invalid CHSP page (") + mk_status_str(cst) + ")";
      return false;
    }
    mk_chsp_page_free(&page);
    err = "mongrelkv: unsupported architecture: CHSP (Cascade 3 Mamba-2) is not supported by YASAKANI";
    return false;
  }

  err = "mongrelkv: unknown or unsupported binary page magic";
  return false;
}

}  // namespace

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
#if YSKN_MK_X86_64
  if (len >= 64u && cpu_has_pclmul_sse41()) {
    return crc32_ieee_pclmul(crc, data, len);
  }
#elif YSKN_MK_ARM64_GNU && (defined(__ARM_FEATURE_CRC32) || defined(__linux__))
  if (cpu_has_arm64_crc32()) {
    return crc32_ieee_arm64(crc, data, len);
  }
#endif
  return crc32_ieee_sw(crc, data, len);
}

uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) noexcept {
  return mongrelkv_crc32_update(0u, data, len);
}

const char* mongrelkv_crc32_backend_name() noexcept {
#if YSKN_MK_X86_64
  if (cpu_has_pclmul_sse41()) return "x86_64-pclmulqdq";
#elif YSKN_MK_ARM64_GNU && (defined(__ARM_FEATURE_CRC32) || defined(__linux__))
  if (cpu_has_arm64_crc32()) return "arm64-crc32";
#endif
  return "slicing-by-8";
}

void mongrelkv_sha256_init(MongrelKvSha256Ctx& ctx) noexcept {
  ctx.state[0] = 0x6a09e667u;
  ctx.state[1] = 0xbb67ae85u;
  ctx.state[2] = 0x3c6ef372u;
  ctx.state[3] = 0xa54ff53au;
  ctx.state[4] = 0x510e527fu;
  ctx.state[5] = 0x9b05688cu;
  ctx.state[6] = 0x1f83d9abu;
  ctx.state[7] = 0x5be0cd19u;
  ctx.total_bits = 0u;
  ctx.buf_len = 0u;
}

void mongrelkv_sha256_update(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0u) return;
  ctx.total_bits += static_cast<uint64_t>(len) * 8u;
  size_t offset = 0u;
  if (ctx.buf_len > 0u) {
    const size_t need = 64u - ctx.buf_len;
    const size_t take = (len < need) ? len : need;
    std::memcpy(ctx.buf + ctx.buf_len, data, take);
    ctx.buf_len += take;
    offset += take;
    if (ctx.buf_len == 64u) {
      sha256_transform_blocks(ctx.state, ctx.buf, 1u);
      ctx.buf_len = 0u;
    }
  }
  const size_t full_blocks = (len - offset) / 64u;
  if (full_blocks > 0u) {
    sha256_transform_blocks(ctx.state, data + offset, full_blocks);
    offset += full_blocks * 64u;
  }
  if (offset < len) {
    ctx.buf_len = len - offset;
    std::memcpy(ctx.buf, data + offset, ctx.buf_len);
  }
}

void mongrelkv_sha256_final(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
  if (!out_digest) return;
  ctx.buf[ctx.buf_len++] = 0x80u;
  if (ctx.buf_len > 56u) {
    std::memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
    sha256_transform_blocks(ctx.state, ctx.buf, 1u);
    ctx.buf_len = 0u;
  }
  std::memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
  for (unsigned int i = 0u; i < 8u; ++i) {
    ctx.buf[56u + i] = static_cast<uint8_t>((ctx.total_bits >> ((7u - i) * 8u)) & 0xFFu);
  }
  sha256_transform_blocks(ctx.state, ctx.buf, 1u);
  for (unsigned int i = 0u; i < 8u; ++i) {
    out_digest[i * 4u] = static_cast<uint8_t>((ctx.state[i] >> 24u) & 0xFFu);
    out_digest[i * 4u + 1u] = static_cast<uint8_t>((ctx.state[i] >> 16u) & 0xFFu);
    out_digest[i * 4u + 2u] = static_cast<uint8_t>((ctx.state[i] >> 8u) & 0xFFu);
    out_digest[i * 4u + 3u] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
  }
  secure_zero(&ctx, sizeof(ctx));
}

void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept {
  MongrelKvSha256Ctx ctx;
  mongrelkv_sha256_init(ctx);
  mongrelkv_sha256_update(ctx, data, len);
  mongrelkv_sha256_final(ctx, out_digest);
}

const char* mongrelkv_sha256_backend_name() noexcept {
#if YSKN_MK_X86_64
  if (cpu_has_shani()) return "x86_64-sha-ni";
#elif YSKN_MK_ARM64_GNU && (defined(__ARM_FEATURE_SHA2) || defined(__linux__))
  if (cpu_has_arm64_sha2()) return "arm64-sha2";
#endif
  return "scalar";
}

std::string mongrelkv_compute_cache_salt(const std::string& tenant_id, uint32_t pos_offset,
                                         const std::string& system_prompt_sha256, const std::string& base_fingerprint,
                                         const std::vector<std::string>& page_sha256s) {
  std::vector<const char*> ptrs;
  ptrs.reserve(page_sha256s.size());
  for (const std::string& d : page_sha256s) ptrs.push_back(d.c_str());
  char salt[MK_CACHE_SALT_BUF_LEN] = {};
  const mk_status_t st = mk_derive_cache_salt(tenant_id.c_str(), pos_offset, system_prompt_sha256.c_str(),
                                              base_fingerprint.c_str(), ptrs.empty() ? nullptr : ptrs.data(),
                                              ptrs.size(), salt);
  return st == MK_OK ? std::string(salt) : std::string();
}

std::string mongrelkv_escape_standard_cache_salt(const std::string& caller_salt) {
  if (has_nul(caller_salt)) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
      return "standard:" + caller_salt;
    }
    return caller_salt;
  }
  std::string out(caller_salt.size() + 16u, '\0');
  size_t written = 0u;
  if (mk_escape_standard_cache_salt(caller_salt.c_str(), out.data(), out.size(), &written) != MK_OK) {
    return "standard:" + caller_salt;
  }
  out.resize(written);
  return out;
}

bool mongrelkv_decode_base64(const std::string& b64, size_t max_bytes, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  if (b64.empty() || (b64.size() & 3u) != 0u) {
    err = "mongrelkv: invalid base64 payload length";
    return false;
  }
  const size_t approx = (b64.size() / 4u) * 3u;
  if (approx > max_bytes + 2u) {
    err = "mongrelkv: inline base64 payload exceeds max_inline_bytes ceiling";
    return false;
  }
  auto val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  out.reserve(approx);
  for (size_t i = 0; i < b64.size(); i += 4u) {
    const unsigned char c0 = static_cast<unsigned char>(b64[i]);
    const unsigned char c1 = static_cast<unsigned char>(b64[i + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(b64[i + 2u]);
    const unsigned char c3 = static_cast<unsigned char>(b64[i + 3u]);
    const int v0 = val(c0), v1 = val(c1);
    if (v0 < 0 || v1 < 0) {
      err = "mongrelkv: invalid base64 character";
      return false;
    }
    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if (pad2 && (!pad3 || i + 4u != b64.size())) {
      err = "mongrelkv: malformed base64 padding";
      return false;
    }
    if (pad3 && i + 4u != b64.size()) {
      err = "mongrelkv: malformed base64 padding";
      return false;
    }
    const int v2 = pad2 ? 0 : val(c2);
    const int v3 = pad3 ? 0 : val(c3);
    if (v2 < 0 || v3 < 0) {
      err = "mongrelkv: invalid base64 character";
      return false;
    }
    if (pad2 && (v1 & 0x0F) != 0) {
      err = "mongrelkv: non-canonical base64 padding bits";
      return false;
    }
    if (!pad2 && pad3 && (v2 & 0x03) != 0) {
      err = "mongrelkv: non-canonical base64 padding bits";
      return false;
    }
    out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
    if (!pad2) out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
    if (!pad3) out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
    if (out.size() > max_bytes) {
      err = "mongrelkv: decoded inline payload exceeds max_inline_bytes ceiling";
      return false;
    }
  }
  return !out.empty();
}

bool mongrelkv_parse_base_fingerprint_json(const std::string& text, MongrelKvBaseFingerprint& out, std::string& err) {
  out = {};
  mk_base_fingerprint_t bf{};
  const mk_status_t st = mk_base_fingerprint_parse(reinterpret_cast<const uint8_t*>(text.data()), text.size(),
                                                   /*require_schema=*/1, &bf);
  if (st != MK_OK) {
    err = std::string("mongrelkv: invalid base_fingerprint JSON (") + mk_status_str(st) + ")";
    return false;
  }
  struct Guard {
    mk_base_fingerprint_t* p;
    ~Guard() { mk_base_fingerprint_free(p); }
  } guard{&bf};
  if (!bf.has_schema || !bf.has_vo_basis_sha256 || !bf.has_is_oscar_rv_folded ||
      !normalize_hex64(mk_str_to_string(bf.vo_basis_sha256), out.vo_basis_sha256)) {
    err = "mongrelkv: base_fingerprint missing valid schema, vo_basis_sha256, or is_oscar_rv_folded";
    return false;
  }
  out.is_oscar_rv_folded = bf.is_oscar_rv_folded != 0u;
  return true;
}

bool mongrelkv_parse_manifest_json(const std::string& text, MongrelKvManifest& out, std::string& err) {
  out = {};
  mk_manifest_t m{};
  const mk_status_t st = mk_manifest_parse(reinterpret_cast<const uint8_t*>(text.data()), text.size(), &m);
  if (st != MK_OK) {
    err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(st) + ")";
    return false;
  }
  struct Guard {
    mk_manifest_t* p;
    ~Guard() { mk_manifest_free(p); }
  } guard{&m};
  return convert_mk_manifest(m, out, err);
}

bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs, const std::string& rel_path,
                                   size_t max_bytes, std::vector<uint8_t>& out, std::string& err,
                                   std::string* matched_dir) {
  out.clear();
  if (matched_dir) matched_dir->clear();
  if (allowed_dirs.empty()) {
    err = "mongrelkv: disk page loading is disabled (--enable-mongrel-kv-dir required)";
    return false;
  }
  if (rel_path.empty() || rel_path.find('\0') != std::string::npos) {
    err = "mongrelkv: invalid empty or NUL-containing path";
    return false;
  }
  mk_status_t last_st = MK_ERR_IO;
  for (const std::string& dir : allowed_dirs) {
    if (dir.empty()) continue;
    mk_status_t st = MK_OK;
    if (read_file_from_dir(dir, rel_path, max_bytes, out, st)) {
      if (matched_dir) *matched_dir = dir;
      return true;
    }
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_INVALID_ARG) {
      err = std::string("mongrelkv: confined path rejected (") + mk_status_str(st) + ")";
      return false;
    }
    last_st = st;
  }
  err = std::string("mongrelkv: page not found in allowlisted directories (") + mk_status_str(last_st) + ")";
  return false;
}

bool mongrelkv_stage_wire_bytes(const uint8_t* raw, size_t raw_len, int64_t pos_offset, int64_t captured_token_origin,
                                StagedMongrelKv& out, std::string& err, bool compute_digests) {
  out = {};
  if (!raw || raw_len == 0 || raw_len > kMongrelKvMaxPageBytes) {
    err = "mongrelkv: wire buffer empty or exceeds 256 MiB ceiling";
    return false;
  }
  if (pos_offset < 0 || pos_offset > static_cast<int64_t>(UINT32_MAX) || captured_token_origin < 0 ||
      captured_token_origin > static_cast<int64_t>(UINT32_MAX)) {
    err = "mongrelkv: pos_offset or captured_token_origin out of range";
    return false;
  }
  out.pos_offset = pos_offset;
  if (!stage_decoded_wire(raw, raw_len, pos_offset, captured_token_origin, nullptr, /*expand_mkkv_f32=*/false,
                          /*borrow_wire=*/false, out, err)) {
    return false;
  }
  if (compute_digests) {
    out.crc32 = mongrelkv_crc32(raw, raw_len);
    uint8_t sha_dig[MK_SHA256_BYTES];
    mongrelkv_sha256(raw, raw_len, sha_dig);
    char sha_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(sha_dig, MK_SHA256_BYTES, sha_hex);
    out.page_sha256_hex = sha_hex;
    std::string salt_bf;
    if (out.format == MK_FORMAT_MHSP) {
      char mfp_hex[MK_SHA256_HEX_LEN + 1];
      mk_hex_encode(out.mhsp.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
      salt_bf = mfp_hex;
    }
    out.cache_salt = mongrelkv_compute_cache_salt("", static_cast<uint32_t>(pos_offset), "", salt_bf,
                                                  {out.page_sha256_hex});
  }
  return true;
}

bool mongrelkv_stage_wire_for_inject(const uint8_t* raw, size_t raw_len, int64_t pos_offset,
                                     int64_t captured_token_origin, StagedMongrelKv& out, std::string& err) {
  out = {};
  if (!raw || raw_len == 0 || raw_len > kMongrelKvMaxPageBytes) {
    err = "mongrelkv: wire buffer empty or exceeds 256 MiB ceiling";
    return false;
  }
  if (pos_offset < 0 || pos_offset > static_cast<int64_t>(UINT32_MAX) || captured_token_origin < 0 ||
      captured_token_origin > static_cast<int64_t>(UINT32_MAX)) {
    err = "mongrelkv: pos_offset or captured_token_origin out of range";
    return false;
  }
  out.pos_offset = pos_offset;
  return stage_decoded_wire(raw, raw_len, pos_offset, captured_token_origin, nullptr, /*expand_mkkv_f32=*/false,
                            /*borrow_wire=*/true, out, err);
}

struct MongrelKvHostCache {
  struct DigestEntry {
    std::string key;
    std::optional<MongrelKvManifest> manifest;
    size_t bytes = 0u;
  };
  struct ImmutableEntry {
    std::string key;
    std::vector<uint8_t> raw;
    uint32_t crc32 = 0u;
    std::string page_sha256_hex;
    std::optional<MongrelKvManifest> manifest;
    size_t bytes = 0u;
  };

  std::mutex mu;
  uint64_t generation = 0u;

  bool has_cached_hmac = false;
  std::string cached_hmac_path;
  std::string cached_hmac_key;

  bool has_cached_bf = false;
  std::string cached_bf_path;
  MongrelKvBaseFingerprint cached_bf{};

  std::list<DigestEntry> digest_lru;
  std::unordered_map<std::string, std::list<DigestEntry>::iterator> digest_map;
  size_t digest_bytes = 0u;

  std::list<ImmutableEntry> immutable_lru;
  std::unordered_map<std::string, std::list<ImmutableEntry>::iterator> immutable_map;
  size_t immutable_bytes = 0u;

  MongrelKvCacheStats stats{};

  ~MongrelKvHostCache() {
    if (!cached_hmac_key.empty()) {
      secure_zero(&cached_hmac_key[0], cached_hmac_key.size());
      cached_hmac_key.clear();
    }
  }

  void invalidate() {
    std::lock_guard<std::mutex> lk(mu);
    ++generation;
    if (!cached_hmac_key.empty()) {
      secure_zero(&cached_hmac_key[0], cached_hmac_key.size());
      cached_hmac_key.clear();
    }
    has_cached_hmac = false;
    cached_hmac_path.clear();
    has_cached_bf = false;
    cached_bf_path.clear();
    cached_bf = {};
    digest_map.clear();
    digest_lru.clear();
    digest_bytes = 0u;
    immutable_map.clear();
    immutable_lru.clear();
    immutable_bytes = 0u;
  }

  void put_digest_locked(const std::string& key, const std::optional<MongrelKvManifest>& mf,
                         size_t max_entries, size_t max_bytes) {
    const auto it = digest_map.find(key);
    if (it != digest_map.end()) {
      digest_bytes -= it->second->bytes;
      digest_lru.erase(it->second);
      digest_map.erase(it);
    }
    const size_t entry_bytes = key.size() + 512u;
    if (max_entries == 0u || max_bytes == 0u || entry_bytes > max_bytes) return;
    while (!digest_lru.empty() && (digest_lru.size() >= max_entries || digest_bytes + entry_bytes > max_bytes)) {
      const auto& back = digest_lru.back();
      digest_bytes -= back.bytes;
      digest_map.erase(back.key);
      digest_lru.pop_back();
    }
    digest_lru.push_front(DigestEntry{key, mf, entry_bytes});
    digest_map[key] = digest_lru.begin();
    digest_bytes += entry_bytes;
  }

  void put_immutable_locked(const std::string& key, const std::vector<uint8_t>& raw, uint32_t crc32,
                            const std::string& page_sha, const std::optional<MongrelKvManifest>& mf,
                            size_t max_entries, size_t max_bytes) {
    const auto it = immutable_map.find(key);
    if (it != immutable_map.end()) {
      immutable_bytes -= it->second->bytes;
      immutable_lru.erase(it->second);
      immutable_map.erase(it);
    }
    const size_t entry_bytes = key.size() + raw.size() + 512u;
    if (max_entries == 0u || max_bytes == 0u || entry_bytes > max_bytes) return;
    while (!immutable_lru.empty() &&
           (immutable_lru.size() >= max_entries || immutable_bytes + entry_bytes > max_bytes)) {
      const auto& back = immutable_lru.back();
      immutable_bytes -= back.bytes;
      immutable_map.erase(back.key);
      immutable_lru.pop_back();
    }
    immutable_lru.push_front(ImmutableEntry{key, raw, crc32, page_sha, mf, entry_bytes});
    immutable_map[key] = immutable_lru.begin();
    immutable_bytes += entry_bytes;
  }
};

void MongrelKvConfig::invalidate_caches() const {
  if (host_cache) host_cache->invalidate();
}

bool mongrelkv_host_cache_stats(const MongrelKvConfig& cfg, MongrelKvCacheStats& out) noexcept {
  out = {};
  if (!cfg.host_cache) return true;
  std::lock_guard<std::mutex> lk(cfg.host_cache->mu);
  out = cfg.host_cache->stats;
  out.digest_entries = cfg.host_cache->digest_lru.size();
  out.digest_bytes = cfg.host_cache->digest_bytes;
  out.immutable_entries = cfg.host_cache->immutable_lru.size();
  out.immutable_bytes = cfg.host_cache->immutable_bytes;
  return true;
}

namespace {

std::string sha256_hex_bytes(const uint8_t* data, size_t len) {
  uint8_t dig[MK_SHA256_BYTES];
  mongrelkv_sha256(data, len, dig);
  char hex[MK_SHA256_HEX_LEN + 1];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex);
}

std::string compute_policy_digest(const MongrelKvConfig& cfg, const std::string& hmac_key,
                                  const std::string& eff_vo, const std::optional<bool>& eff_folded) {
  MongrelKvSha256Ctx ctx;
  mongrelkv_sha256_init(ctx);
  auto feed = [&](const std::string& s) {
    const uint64_t n = static_cast<uint64_t>(s.size());
    mongrelkv_sha256_update(ctx, reinterpret_cast<const uint8_t*>(&n), sizeof(n));
    if (!s.empty()) mongrelkv_sha256_update(ctx, reinterpret_cast<const uint8_t*>(s.data()), s.size());
  };
  feed("mongrelkv:policy_v1");
  feed(hmac_key);
  feed(eff_vo);
  feed(eff_folded.has_value() ? (*eff_folded ? "1" : "0") : "none");
  feed(cfg.expected_system_prompt_sha256);
  feed(cfg.require_system_prompt_sha256 ? "1" : "0");
  feed(cfg.require_base_fingerprint ? "1" : "0");
  feed(cfg.allow_inline ? "1" : "0");
  for (const std::string& d : cfg.allowed_dirs) feed(d);
  uint8_t dig[MK_SHA256_BYTES];
  mongrelkv_sha256_final(ctx, dig);
  char hex[MK_SHA256_HEX_LEN + 1];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex);
}

}  // namespace

bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg, const MongrelKvRequest& req, StagedMongrelKv& out,
                              std::string& err) {
  out = {};
  if (!req.active()) {
    err = "mongrelkv: request carries neither page_path nor inline_b64";
    return false;
  }
  if (!req.page_path.empty() && !req.inline_b64.empty()) {
    err = "mongrelkv: specify either page_path or inline_b64, not both";
    return false;
  }
  if (req.pos_offset < 0 || req.pos_offset > static_cast<int64_t>(UINT32_MAX)) {
    err = "mongrelkv: pos_offset out of range";
    return false;
  }
  if (has_nul(req.tenant_id) || has_nul(req.expected_system_prompt_sha256) ||
      has_nul(req.expected_base_fingerprint_hex)) {
    err = "mongrelkv: embedded NUL byte forbidden in request metadata";
    return false;
  }

  if (!cfg.host_cache) {
    cfg.host_cache = std::make_shared<MongrelKvHostCache>();
  }
  MongrelKvHostCache& cache = *cfg.host_cache;

  std::string effective_expected_vo = cfg.expected_vo_basis_sha256;
  std::optional<bool> effective_expected_folded = cfg.expected_is_oscar_rv_folded;
  if (!cfg.base_fingerprint_file.empty()) {
    bool hit_bf = false;
    {
      std::lock_guard<std::mutex> lk(cache.mu);
      if (cache.has_cached_bf && cache.cached_bf_path == cfg.base_fingerprint_file) {
        effective_expected_vo = cache.cached_bf.vo_basis_sha256;
        effective_expected_folded = cache.cached_bf.is_oscar_rv_folded;
        hit_bf = true;
      }
    }
    if (!hit_bf) {
      std::vector<uint8_t> bf_bytes;
      std::string bf_dir, bf_name;
      split_parent_and_name(cfg.base_fingerprint_file, bf_dir, bf_name);
      const std::vector<std::string> bf_roots = bf_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{bf_dir};
      if (!mongrelkv_read_confined_multi(bf_roots, bf_name, kMongrelKvMaxManifestBytes, bf_bytes, err)) return false;
      MongrelKvBaseFingerprint bf;
      if (!mongrelkv_parse_base_fingerprint_json(std::string(bf_bytes.begin(), bf_bytes.end()), bf, err)) return false;
      effective_expected_vo = bf.vo_basis_sha256;
      effective_expected_folded = bf.is_oscar_rv_folded;
      std::lock_guard<std::mutex> lk(cache.mu);
      cache.cached_bf_path = cfg.base_fingerprint_file;
      cache.cached_bf = bf;
      cache.has_cached_bf = true;
      ++cache.stats.base_fp_loads;
    }
  }

  std::string hmac_key = cfg.hmac_key_raw;
  if (!cfg.hmac_key_file.empty()) {
    bool hit_hmac = false;
    {
      std::lock_guard<std::mutex> lk(cache.mu);
      if (cache.has_cached_hmac && cache.cached_hmac_path == cfg.hmac_key_file) {
        hmac_key = cache.cached_hmac_key;
        hit_hmac = true;
      }
    }
    if (!hit_hmac) {
      if (!read_hmac_key_file_strict(cfg.hmac_key_file, hmac_key, err)) return false;
      std::lock_guard<std::mutex> lk(cache.mu);
      if (!cache.cached_hmac_key.empty()) {
        secure_zero(&cache.cached_hmac_key[0], cache.cached_hmac_key.size());
      }
      cache.cached_hmac_path = cfg.hmac_key_file;
      cache.cached_hmac_key = hmac_key;
      cache.has_cached_hmac = true;
      ++cache.stats.hmac_loads;
    }
  }

  struct ScopedHmacWipe {
    std::string& key;
    ~ScopedHmacWipe() {
      if (!key.empty()) {
        secure_zero(&key[0], key.size());
        key.clear();
      }
    }
  } hmac_wipe{hmac_key};

  const std::string policy_digest = compute_policy_digest(cfg, hmac_key, effective_expected_vo, effective_expected_folded);
  const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));

  std::vector<uint8_t> raw;
  std::vector<uint8_t> manifest_bytes;
  std::vector<uint8_t> sidecar_raw;
  bool has_sidecar_raw = false;
  bool served_from_immutable_cache = false;
  std::string imm_key;
  uint64_t imm_gen = 0u;
  std::string pending_digest_key;

  if (!req.page_path.empty()) {
    if (cfg.allowed_dirs.empty()) {
      err = "mongrelkv: disk page loading is disabled (--enable-mongrel-kv-dir required)";
      return false;
    }
    if (has_nul(req.page_path) || has_nul(req.manifest_path)) {
      err = "mongrelkv: invalid empty or NUL-containing path";
      return false;
    }

    if (cfg.immutable_page_cache && cfg.immutable_cache_max_entries > 0u && cfg.immutable_cache_max_bytes > 0u) {
      std::lock_guard<std::mutex> lk(cache.mu);
      imm_gen = cache.generation;
      imm_key = req.tenant_id + "\x1f" + req.page_path + "\x1f" + req.manifest_path + "\x1f" + policy_digest + "\x1f" +
                std::to_string(imm_gen);
      const auto it = cache.immutable_map.find(imm_key);
      if (it != cache.immutable_map.end()) {
        cache.immutable_lru.splice(cache.immutable_lru.begin(), cache.immutable_lru, it->second);
        raw = it->second->raw;
        out.crc32 = it->second->crc32;
        out.page_sha256_hex = it->second->page_sha256_hex;
        out.manifest = it->second->manifest;
        out.pos_offset = req.pos_offset;
        ++cache.stats.immutable_hits;
        served_from_immutable_cache = true;
      } else {
        ++cache.stats.immutable_misses;
      }
    }

    if (!served_from_immutable_cache) {
      bool found = false;
      mk_status_t last_st = MK_ERR_IO;
      for (const std::string& dir : cfg.allowed_dirs) {
        if (dir.empty()) continue;
        mk_confined_bundle_t bundle{};
        const mk_status_t bst = mk_read_confined_bundle(dir.c_str(), req.page_path.c_str(), kMongrelKvMaxPageBytes, &bundle);
        if (bst == MK_OK) {
          struct BundleGuard {
            mk_confined_bundle_t* b;
            ~BundleGuard() { mk_confined_bundle_free(b); }
          } bguard{&bundle};
          raw.assign(bundle.page_bytes, bundle.page_bytes + bundle.page_len);
          if (bundle.has_manifest && bundle.manifest_json) {
            manifest_bytes.assign(bundle.manifest_json, bundle.manifest_json + bundle.manifest_len);
          }
          if (bundle.has_raw && bundle.raw_bytes) {
            sidecar_raw.assign(bundle.raw_bytes, bundle.raw_bytes + bundle.raw_len);
            has_sidecar_raw = true;
          }
          found = true;
          break;
        }
        if (bst == MK_ERR_SECURITY || bst == MK_ERR_SIZE_LIMIT || bst == MK_ERR_INVALID_ARG) {
          err = std::string("mongrelkv: confined bundle rejected (") + mk_status_str(bst) + ")";
          return false;
        }
        last_st = bst;
      }
      if (!found) {
        err = std::string("mongrelkv: page not found in allowlisted directories (") + mk_status_str(last_st) + ")";
        return false;
      }
    }
  } else {
    if (!cfg.allow_inline) {
      err = "mongrelkv: inline page payloads are disabled (--mongrel-kv-allow-inline required)";
      return false;
    }
    if (!mongrelkv_decode_base64(req.inline_b64, cfg.max_inline_bytes, raw, err)) return false;
  }

  if (!served_from_immutable_cache) {
    // Compute fast hardware-accelerated CRC32 & SHA-256 ONCE on raw page bytes.
    out.crc32 = mongrelkv_crc32(raw.data(), raw.size());
    out.page_sha256_hex = sha256_hex_bytes(raw.data(), raw.size());
    out.pos_offset = req.pos_offset;
  }

  if (req.expected_crc32.has_value() && out.crc32 != *req.expected_crc32) {
    err = "mongrelkv: CRC32 mismatch";
    return false;
  }
  if (!req.expected_sha256_hex.empty()) {
    std::string norm_sha;
    if (!normalize_hex64(req.expected_sha256_hex, norm_sha) ||
        !mk_ct_eq_hex32(out.page_sha256_hex.c_str(), norm_sha.c_str())) {
      err = "mongrelkv: page SHA-256 mismatch";
      return false;
    }
  }

  if (!served_from_immutable_cache) {
    if (!req.manifest_path.empty()) {
      manifest_bytes.clear();
      if (!mongrelkv_read_confined_multi(cfg.allowed_dirs, req.manifest_path, kMongrelKvMaxManifestBytes,
                                         manifest_bytes, err)) {
        return false;
      }
    }

    const bool use_digest_cache = (cfg.digest_cache_max_entries > 0u && cfg.digest_cache_max_bytes > 0u);
    std::string digest_key;
    bool digest_hit = false;
    if (use_digest_cache) {
      const std::string mf_sha = manifest_bytes.empty()
                                     ? std::string()
                                     : sha256_hex_bytes(manifest_bytes.data(), manifest_bytes.size());
      const std::string raw_sha = has_sidecar_raw
                                      ? sha256_hex_bytes(sidecar_raw.data(), sidecar_raw.size())
                                      : std::string();
      digest_key = out.page_sha256_hex + ":" + std::to_string(out.crc32) + ":" + mf_sha + ":" +
                   (has_sidecar_raw ? "1:" : "0:") + raw_sha + ":" + policy_digest;
      std::lock_guard<std::mutex> lk(cache.mu);
      const auto it = cache.digest_map.find(digest_key);
      if (it != cache.digest_map.end()) {
        cache.digest_lru.splice(cache.digest_lru.begin(), cache.digest_lru, it->second);
        out.manifest = it->second->manifest;
        ++cache.stats.digest_hits;
        digest_hit = true;
      } else {
        ++cache.stats.digest_misses;
      }
    }

    if (!digest_hit) {
      if (!manifest_bytes.empty()) {
        const mk_format_t det_fmt = mk_detect_format(raw.data(), raw.size());
        const bool is_hybrid = (det_fmt == MK_FORMAT_MHSP || det_fmt == MK_FORMAT_CHSP);
        mk_manifest_t parsed_mf{};
        const mk_status_t bst = verify_manifest_bundle_fast(
            raw.data(), raw.size(), manifest_bytes.data(), manifest_bytes.size(),
            has_sidecar_raw ? sidecar_raw.data() : nullptr, has_sidecar_raw ? sidecar_raw.size() : 0u,
            has_sidecar_raw,
            hmac_key.empty() ? nullptr : reinterpret_cast<const uint8_t*>(hmac_key.data()),
            hmac_key.size(), is_hybrid, now_ts, parsed_mf);
        if (bst != MK_OK) {
          err = std::string("mongrelkv: manifest bundle verification failed (") + mk_status_str(bst) + ")";
          return false;
        }
        struct MfGuard {
          mk_manifest_t* p;
          ~MfGuard() { mk_manifest_free(p); }
        } mf_guard{&parsed_mf};
        MongrelKvManifest mf;
        if (!convert_mk_manifest(parsed_mf, mf, err)) return false;
        out.manifest = std::move(mf);
      } else if (!hmac_key.empty()) {
        err = "mongrelkv: HMAC verification configured but sidecar manifest is missing";
        return false;
      }

      if (use_digest_cache) {
        pending_digest_key = digest_key;
      }
    }
  }

  // Re-enforce manifest temporal validity and HMAC requirement on EVERY request (including cache hits).
  if (out.manifest.has_value()) {
    const int64_t vf = out.manifest->valid_from_ts.value_or(0);
    const int64_t vt = out.manifest->valid_to_ts.value_or(0);
    if (now_ts < vf || (vt > 0 && now_ts > vt)) {
      err = "mongrelkv: manifest validity window expired or not yet valid";
      return false;
    }
  } else if (!hmac_key.empty()) {
    err = "mongrelkv: HMAC verification configured but sidecar manifest is missing";
    return false;
  }

  // Mandatory provenance checks (BOTH server policy and request expectations enforced; neither shadows a mismatch).
  const bool need_sys = cfg.require_system_prompt_sha256 || !cfg.expected_system_prompt_sha256.empty() ||
                        !req.expected_system_prompt_sha256.empty();
  if (need_sys) {
    if (!out.manifest.has_value() || out.manifest->system_prompt_sha256.empty()) {
      err = "mongrelkv: missing verified manifest system_prompt_sha256 provenance";
      return false;
    }
    auto check_sys = [&](const std::string& exp_s) -> bool {
      if (exp_s.empty()) return true;
      std::string norm;
      if (!normalize_hex64(exp_s, norm) || !mk_ct_eq_hex32(out.manifest->system_prompt_sha256.c_str(), norm.c_str())) {
        err = "mongrelkv: system_prompt_sha256 mismatch";
        return false;
      }
      return true;
    };
    if (!check_sys(cfg.expected_system_prompt_sha256) || !check_sys(req.expected_system_prompt_sha256)) return false;
  }

  const bool need_bf = cfg.require_base_fingerprint || !effective_expected_vo.empty() ||
                       !req.expected_base_fingerprint_hex.empty() || effective_expected_folded.has_value() ||
                       req.expected_is_oscar_rv_folded.has_value();
  if (need_bf) {
    if (!out.manifest.has_value() || !out.manifest->has_base_fingerprint) {
      err = "mongrelkv: missing verified manifest base_fingerprint provenance";
      return false;
    }
    auto check_vo = [&](const std::string& exp_v) -> bool {
      if (exp_v.empty()) return true;
      std::string norm;
      if (!normalize_hex64(exp_v, norm) || !mk_ct_eq_hex32(out.manifest->vo_basis_sha256.c_str(), norm.c_str())) {
        err = "mongrelkv: base_fingerprint vo_basis_sha256 mismatch";
        return false;
      }
      return true;
    };
    if (!check_vo(effective_expected_vo) || !check_vo(req.expected_base_fingerprint_hex)) return false;
    if ((effective_expected_folded.has_value() && out.manifest->is_oscar_rv_folded != effective_expected_folded) ||
        (req.expected_is_oscar_rv_folded.has_value() &&
         out.manifest->is_oscar_rv_folded != req.expected_is_oscar_rv_folded)) {
      err = "mongrelkv: base_fingerprint is_oscar_rv_folded mismatch";
      return false;
    }
  }

  const int64_t origin = out.manifest ? out.manifest->captured_token_origin : 0;
  if (!stage_decoded_wire(raw.data(), raw.size(), req.pos_offset, origin, &req, /*expand_mkkv_f32=*/true,
                          /*borrow_wire=*/false, out, err)) {
    return false;
  }

  // Only cache entries after full wire + provenance verification succeeds (never cache rejected/corrupt/CHSP pages).
  if (!pending_digest_key.empty() || (!served_from_immutable_cache && !imm_key.empty())) {
    std::lock_guard<std::mutex> lk(cache.mu);
    if (!pending_digest_key.empty()) {
      cache.put_digest_locked(pending_digest_key, out.manifest, cfg.digest_cache_max_entries,
                              cfg.digest_cache_max_bytes);
    }
    if (!served_from_immutable_cache && !imm_key.empty() && cache.generation == imm_gen) {
      cache.put_immutable_locked(imm_key, raw, out.crc32, out.page_sha256_hex, out.manifest,
                                 cfg.immutable_cache_max_entries, cfg.immutable_cache_max_bytes);
    }
  }

  const std::string salt_sys = !req.expected_system_prompt_sha256.empty()
                                   ? req.expected_system_prompt_sha256
                                   : (out.manifest ? out.manifest->system_prompt_sha256 : std::string());
  std::string salt_bf = !effective_expected_vo.empty()
                            ? effective_expected_vo
                            : (!req.expected_base_fingerprint_hex.empty()
                                   ? req.expected_base_fingerprint_hex
                                   : (out.manifest ? out.manifest->vo_basis_sha256 : std::string()));
  if (salt_bf.empty() && out.format == MK_FORMAT_MHSP) {
    char mfp_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(out.mhsp.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
    salt_bf = mfp_hex;
  }
  out.cache_salt = mongrelkv_compute_cache_salt(req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys,
                                                salt_bf, {out.page_sha256_hex});
  return true;
}

bool mongrelkv_rebase_mkkv_rope(StagedMkkvPage& page, int64_t pos_offset, mk_rope_style_t style, size_t rope_dim,
                                double rope_base, double freq_scale, bool has_k_norm_after_rope, double yarn_ext_factor,
                                std::string& err) {
  const int64_t delta_pos = pos_offset - page.captured_token_origin;
  if (delta_pos == 0) return true;
  if (page.has_local_swa_layers) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden for pages containing local SWA layers";
    return false;
  }
  if (has_k_norm_after_rope) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden when K-norm is applied after RoPE";
    return false;
  }
  if (yarn_ext_factor != 0.0) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden under YaRN (ext_factor != 0)";
    return false;
  }
  for (const StagedMkkvLayer& layer : page.layers) {
    if (!layer.is_global) {
      err = "mongrelkv: non-zero RoPE delta_pos is forbidden on local SWA layers";
      return false;
    }
  }
  return parallel_for_tasks(
      page.layers.size(),
      [&](size_t idx, std::string& lerr) -> bool {
        StagedMkkvLayer& layer = page.layers[idx];
        mk_rope_params_t params{};
        params.style = style;
        params.head_dim = layer.head_dim;
        params.rope_dim = rope_dim;
        params.rope_base = rope_base;
        params.freq_scale = freq_scale;
        params.has_k_norm_after_rope = has_k_norm_after_rope ? 1 : 0;
        const size_t n_vecs = static_cast<size_t>(page.n_tokens) * page.n_kv_heads;
        const mk_status_t st =
            mk_rope_rebase_keys_f32_checked(layer.k_f32.data(), layer.k_f32.size(), n_vecs, delta_pos, &params);
        if (st != MK_OK) {
          lerr = std::string("mongrelkv: RoPE rebase failed (") + mk_status_str(st) + ")";
          return false;
        }
        return true;
      },
      err);
}

bool mongrelkv_build_gemma4_rope_table(int64_t delta_pos, double rope_base, double cos_tbl[64], double sin_tbl[64],
                                       std::string& err) {
  if (!cos_tbl || !sin_tbl) {
    err = "mongrelkv: null RoPE table pointer";
    return false;
  }
  if (delta_pos < -MK_ROPE_MAX_DELTA_POS || delta_pos > MK_ROPE_MAX_DELTA_POS) {
    err = "mongrelkv: RoPE delta_pos out of safe FP64 range";
    return false;
  }
  if (!std::isfinite(rope_base) || rope_base <= 1.0) {
    err = "mongrelkv: invalid RoPE rope_base";
    return false;
  }
  const double dp = static_cast<double>(delta_pos);
  for (size_t j = 0u; j < 64u; ++j) {
    const double exponent = -(2.0 * static_cast<double>(j)) / 512.0;
    const double theta = dp * std::pow(rope_base, exponent);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
      err = "mongrelkv: non-finite RoPE angle";
      return false;
    }
    cos_tbl[j] = c;
    sin_tbl[j] = s;
  }
  return true;
}

bool mongrelkv_apply_gemma4_rope_512(float k512[512], const double cos_tbl[64], const double sin_tbl[64],
                                     std::string& err) {
  if (!k512 || !cos_tbl || !sin_tbl) {
    err = "mongrelkv: null pointer in mongrelkv_apply_gemma4_rope_512";
    return false;
  }
  for (size_t j = 0u; j < 64u; ++j) {
    const double x0 = static_cast<double>(k512[j]);
    const double x1 = static_cast<double>(k512[j + 256u]);
    const double y0 = x0 * cos_tbl[j] - x1 * sin_tbl[j];
    const double y1 = x0 * sin_tbl[j] + x1 * cos_tbl[j];
    if (!std::isfinite(y0) || std::fabs(y0) > static_cast<double>(FLT_MAX) ||
        !std::isfinite(y1) || std::fabs(y1) > static_cast<double>(FLT_MAX)) {
      err = "mongrelkv: RoPE rebase overflowed FP32";
      return false;
    }
    k512[j] = static_cast<float>(y0);
    k512[j + 256u] = static_cast<float>(y1);
  }
  return true;
}

bool mongrelkv_dequant_mkkv_row_f32(const uint8_t* wire_base, const StagedMkkvLayer& lv, bool is_v, size_t row_idx,
                                    float* out_f32, std::string& err) {
  if (!wire_base || !out_f32 || lv.head_dim == 0u) {
    err = "mongrelkv: invalid argument in mongrelkv_dequant_mkkv_row_f32";
    return false;
  }
  const size_t hd = static_cast<size_t>(lv.head_dim);
  const uint8_t* raw = wire_base + (is_v ? lv.v_raw_off : lv.k_raw_off);
  const uint8_t* sc = wire_base + (is_v ? lv.v_scales_off : lv.k_scales_off);
  if (lv.quant == MK_MKKV_QUANT_BF16) {
    const size_t byte_off = row_idx * hd * 2u;
    return dequant_mkkv_slice_f32(raw + byte_off, hd * 2u, nullptr, 0u, lv.quant, hd, out_f32, err);
  }
  const size_t g_per_row = hd / 32u;
  const size_t sc_off = row_idx * g_per_row * 2u;
  if (lv.quant == MK_MKKV_QUANT_INT8_G32) {
    const size_t byte_off = row_idx * hd;
    return dequant_mkkv_slice_f32(raw + byte_off, hd, sc + sc_off, g_per_row * 2u, lv.quant, hd, out_f32, err);
  }
  if (lv.quant == MK_MKKV_QUANT_INT4_G32) {
    const size_t byte_off = row_idx * (hd / 2u);
    return dequant_mkkv_slice_f32(raw + byte_off, hd / 2u, sc + sc_off, g_per_row * 2u, lv.quant, hd, out_f32, err);
  }
  err = "mongrelkv: unsupported MKKV quantization kind";
  return false;
}

bool mongrelkv_copy_mkkv_bf16_row(const uint8_t* wire_base, const StagedMkkvLayer& lv, bool is_v, size_t row_idx,
                                  uint16_t* out_bf16, std::string& err) {
  if (!wire_base || !out_bf16 || lv.quant != MK_MKKV_QUANT_BF16) {
    err = "mongrelkv: invalid argument in mongrelkv_copy_mkkv_bf16_row";
    return false;
  }
  const size_t hd = static_cast<size_t>(lv.head_dim);
  const uint8_t* src = wire_base + (is_v ? lv.v_raw_off : lv.k_raw_off) + row_idx * hd * 2u;
  uint32_t bad = 0u;
  for (size_t d = 0u; d < hd; ++d) {
    const uint16_t bits = read_u16_le(src + d * 2u);
    bad |= ((bits & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    out_bf16[d] = bits;
  }
  if (bad) {
    err = "mongrelkv: non-finite BF16 value in MKKV layer";
    return false;
  }
  return true;
}

bool mongrelkv_validate_mkkv_row_wire(const uint8_t* wire_base, const StagedMkkvLayer& lv, bool is_v, size_t row_idx,
                                      std::string& err) {
  if (!wire_base || lv.head_dim == 0u) {
    err = "mongrelkv: invalid argument in mongrelkv_validate_mkkv_row_wire";
    return false;
  }
  const size_t hd = static_cast<size_t>(lv.head_dim);
  const uint8_t* raw = wire_base + (is_v ? lv.v_raw_off : lv.k_raw_off);
  const uint8_t* sc = wire_base + (is_v ? lv.v_scales_off : lv.k_scales_off);
  if (lv.quant == MK_MKKV_QUANT_BF16) {
    return validate_mkkv_slice_raw(raw + row_idx * hd * 2u, hd * 2u, nullptr, 0u, lv.quant, hd, err);
  }
  const size_t g_per_row = hd / 32u;
  const size_t sc_off = row_idx * g_per_row * 2u;
  if (lv.quant == MK_MKKV_QUANT_INT8_G32) {
    return validate_mkkv_slice_raw(raw + row_idx * hd, hd, sc + sc_off, g_per_row * 2u, lv.quant, hd, err);
  }
  if (lv.quant == MK_MKKV_QUANT_INT4_G32) {
    return validate_mkkv_slice_raw(raw + row_idx * (hd / 2u), hd / 2u, sc + sc_off, g_per_row * 2u, lv.quant, hd, err);
  }
  err = "mongrelkv: unsupported MKKV quantization kind";
  return false;
}

bool mongrelkv_dequant_hybrid_kv_row_f32(const uint8_t* raw, uint8_t kv_type, size_t row_idx, size_t head_dim,
                                         float* out_f32, std::string& err) {
  if (!raw || !out_f32 || head_dim == 0u) {
    err = "mongrelkv: invalid argument in mongrelkv_dequant_hybrid_kv_row_f32";
    return false;
  }
  if (kv_type == MK_HYBRID_KV_F16) {
    const uint8_t* src = raw + row_idx * head_dim * 2u;
    for (size_t d = 0u; d < head_dim; ++d) {
      if (!f16_bits_to_f32_finite(read_u16_le(src + d * 2u), out_f32[d])) {
        err = "mongrelkv: non-finite FP16 value in MHSP KV tensor";
        return false;
      }
    }
    return true;
  }
  if (kv_type == MK_HYBRID_KV_Q8_0) {
    if ((head_dim % 32u) != 0u) {
      err = "mongrelkv: Q8_0 head_dim not divisible by 32";
      return false;
    }
    const size_t n_blocks = head_dim / 32u;
    const uint8_t* src = raw + row_idx * n_blocks * 34u;
    for (size_t b = 0u; b < n_blocks; ++b) {
      float scale = 0.0f;
      if (!f16_bits_to_f32_finite(read_u16_le(src + b * 34u), scale)) {
        err = "mongrelkv: non-finite FP16 scale in MHSP Q8_0 KV tensor";
        return false;
      }
      const uint8_t* qp = src + b * 34u + 2u;
      float* op = out_f32 + b * 32u;
      for (size_t j = 0u; j < 32u; ++j) {
        op[j] = static_cast<float>(u8_to_i8(qp[j])) * scale;
      }
    }
    return true;
  }
  err = "mongrelkv: unsupported MHSP KV quantization type";
  return false;
}

bool mongrelkv_hybrid_kv_row_to_bf16(const uint8_t* raw, uint8_t kv_type, size_t row_idx, size_t head_dim,
                                     uint16_t* out_bf16, std::string& err) {
  if (!raw || !out_bf16 || head_dim == 0u) {
    err = "mongrelkv: invalid argument in mongrelkv_hybrid_kv_row_to_bf16";
    return false;
  }
  if (kv_type == MK_HYBRID_KV_F16) {
    const uint8_t* src = raw + row_idx * head_dim * 2u;
    for (size_t d = 0u; d < head_dim; ++d) {
      float v = 0.0f;
      if (!f16_bits_to_f32_finite(read_u16_le(src + d * 2u), v)) {
        err = "mongrelkv: non-finite FP16 value in MHSP KV tensor";
        return false;
      }
      out_bf16[d] = yskn::prim::f32_to_bf16_rne(v);
    }
    return true;
  }
  if (kv_type == MK_HYBRID_KV_Q8_0) {
    if ((head_dim % 32u) != 0u) {
      err = "mongrelkv: Q8_0 head_dim not divisible by 32";
      return false;
    }
    const size_t n_blocks = head_dim / 32u;
    const uint8_t* src = raw + row_idx * n_blocks * 34u;
    for (size_t b = 0u; b < n_blocks; ++b) {
      float scale = 0.0f;
      if (!f16_bits_to_f32_finite(read_u16_le(src + b * 34u), scale)) {
        err = "mongrelkv: non-finite FP16 scale in MHSP Q8_0 KV tensor";
        return false;
      }
      const uint8_t* qp = src + b * 34u + 2u;
      uint16_t* op = out_bf16 + b * 32u;
      for (size_t j = 0u; j < 32u; ++j) {
        op[j] = yskn::prim::f32_to_bf16_rne(static_cast<float>(u8_to_i8(qp[j])) * scale);
      }
    }
    return true;
  }
  err = "mongrelkv: unsupported MHSP KV quantization type";
  return false;
}

bool mongrelkv_pack_gemma4_rotg4_512_inplace(float x512[512], uint8_t out_pay256[256], uint16_t out_scl8[8],
                                             uint16_t* out_bf16_512, bool already_finite, std::string& err) {
  if (!x512 || !out_pay256 || !out_scl8) {
    err = "mongrelkv: null pointer in mongrelkv_pack_gemma4_rotg4_512_inplace";
    return false;
  }
  if (out_bf16_512 != nullptr) {
    uint32_t bad_bf = 0u;
    for (size_t d = 0u; d < 512u; ++d) {
      const uint16_t bf = yskn::prim::f32_to_bf16_rne(x512[d]);
      bad_bf |= ((bf & 0x7F80u) == 0x7F80u) ? 1u : 0u;
      out_bf16_512[d] = bf;
    }
    if (bad_bf) {
      if (!check_finite_f32(x512, 512u, "Gemma 4 global KV head", err)) return false;
      err = "mongrelkv: BF16 overflow packing Gemma 4 global KV head";
      return false;
    }
  } else if (!already_finite) {
    if (!check_finite_f32(x512, 512u, "Gemma 4 global KV head", err)) return false;
  }
  for (int half = 0; half < 2; ++half) {
    float* x = x512 + half * 256;
    yskn::kv::RotG4Gemma4::rotate_host(x);
    uint64_t pk = 0u;
    yskn::kv::RotG4Gemma4::encode_row_host(x, /*kmode=*/0, out_pay256 + half * 128, pk);
    std::memcpy(out_scl8 + half * 4, &pk, sizeof(pk));
  }
  return true;
}

bool mongrelkv_pack_gemma4_rotg4_512(const float* src512, uint8_t out_pay256[256], uint16_t out_scl8[8],
                                     uint16_t* out_bf16_512, std::string& err) {
  if (!src512 || !out_pay256 || !out_scl8) {
    err = "mongrelkv: null pointer in mongrelkv_pack_gemma4_rotg4_512";
    return false;
  }
  float x[512];
  if (out_bf16_512 != nullptr) {
    uint32_t bad_bf = 0u;
    for (size_t d = 0u; d < 512u; ++d) {
      const float v = src512[d];
      x[d] = v;
      const uint16_t bf = yskn::prim::f32_to_bf16_rne(v);
      bad_bf |= ((bf & 0x7F80u) == 0x7F80u) ? 1u : 0u;
      out_bf16_512[d] = bf;
    }
    if (bad_bf) {
      if (!check_finite_f32(src512, 512u, "Gemma 4 global KV head", err)) return false;
      err = "mongrelkv: BF16 overflow packing Gemma 4 global KV head";
      return false;
    }
  } else {
    uint32_t nonfin = 0u;
    for (size_t d = 0u; d < 512u; ++d) {
      const float v = src512[d];
      x[d] = v;
      nonfin |= is_f32_nonfinite(v) ? 1u : 0u;
    }
    if (nonfin) {
      err = "mongrelkv: non-finite float in Gemma 4 global KV head";
      return false;
    }
  }
  for (int half = 0; half < 2; ++half) {
    yskn::kv::RotG4Gemma4::rotate_host(x + half * 256);
    uint64_t pk = 0u;
    yskn::kv::RotG4Gemma4::encode_row_host(x + half * 256, /*kmode=*/0, out_pay256 + half * 128, pk);
    std::memcpy(out_scl8 + half * 4, &pk, sizeof(pk));
  }
  return true;
}

bool mongrelkv_pack_qwen4_rotg4_256_inplace(float x256[256], uint8_t out_pay128[128], uint64_t& out_scl,
                                            uint16_t* out_rot_bf16_256, bool already_finite, std::string& err) {
  if (!x256 || !out_pay128) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_rotg4_256_inplace";
    return false;
  }
  if (!already_finite && !check_finite_f32(x256, 256u, "Qwen4 QSA KV head", err)) return false;
  yskn::kv::RotG4Qwen4::rotate_host(x256);
  if (out_rot_bf16_256 != nullptr) {
    uint32_t bad_bf = 0u;
    for (int d = 0; d < 256; ++d) {
      const uint16_t bf = yskn::prim::f32_to_bf16_rne(x256[d]);
      bad_bf |= ((bf & 0x7F80u) == 0x7F80u) ? 1u : 0u;
      out_rot_bf16_256[d] = bf;
    }
    if (bad_bf) {
      err = "mongrelkv: BF16 overflow packing Qwen4 rotated QSA KV head";
      return false;
    }
  }
  yskn::kv::RotG4Qwen4::encode_row_host(x256, /*kmode=*/0, out_pay128, out_scl);
  return true;
}

bool mongrelkv_pack_qwen4_rotg4_256(const float* src256, uint8_t out_pay128[128], uint64_t& out_scl,
                                    uint16_t* out_rot_bf16_256, std::string& err) {
  if (!src256 || !out_pay128) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_rotg4_256";
    return false;
  }
  float x[256];
  uint32_t nonfin = 0u;
  for (int d = 0; d < 256; ++d) {
    const float v = src256[d];
    x[d] = v;
    nonfin |= is_f32_nonfinite(v) ? 1u : 0u;
  }
  if (nonfin) {
    err = "mongrelkv: non-finite float in Qwen4 QSA KV head";
    return false;
  }
  return mongrelkv_pack_qwen4_rotg4_256_inplace(x, out_pay128, out_scl, out_rot_bf16_256, /*already_finite=*/true, err);
}

bool mongrelkv_pack_qwen4_bf16_256(const float* src256, uint16_t out_bf16_256[256], std::string& err) {
  if (!src256 || !out_bf16_256) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_bf16_256";
    return false;
  }
  uint32_t bad_bf = 0u;
  for (int d = 0; d < 256; ++d) {
    const uint16_t bf = yskn::prim::f32_to_bf16_rne(src256[d]);
    bad_bf |= ((bf & 0x7F80u) == 0x7F80u) ? 1u : 0u;
    out_bf16_256[d] = bf;
  }
  if (bad_bf) {
    if (!check_finite_f32(src256, 256u, "Qwen4 BF16 QSA KV head", err)) return false;
    err = "mongrelkv: BF16 overflow packing Qwen4 QSA KV head";
    return false;
  }
  return true;
}

bool mongrelkv_pack_qwen4_idx_fp8_128(const float* src128, uint8_t out_fp8_128[128], float& out_scale,
                                      std::string& err) {
  if (!src128 || !out_fp8_128) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_idx_fp8_128";
    return false;
  }
  float vmax = 0.0f;
  uint32_t nonfin = 0u;
  for (int d = 0; d < 128; ++d) {
    const float v = src128[d];
    nonfin |= is_f32_nonfinite(v) ? 1u : 0u;
    const float a = std::fabs(v);
    if (a > vmax) vmax = a;
  }
  if (nonfin) {
    err = "mongrelkv: non-finite float in Qwen4 pooled indexer key";
    return false;
  }
  const float sc = std::max(vmax * (1.0f / 448.0f), 1e-12f);
  const float inv = 1.0f / sc;
  for (int d = 0; d < 128; ++d) {
    out_fp8_128[d] = yskn::prim::f32_to_e4m3_rn(src128[d] * inv);
  }
  out_scale = sc;
  return true;
}

bool mongrelkv_extract_qwen4_idx_tail(const std::vector<float>& ring, uint32_t n_pos, uint32_t pool_stride,
                                      uint32_t idx_hd, std::vector<float>& out_tail_k, int32_t& out_tail_pos0,
                                      int32_t& out_tail_len, std::string& err) {
  if (pool_stride == 0u || idx_hd == 0u) {
    err = "mongrelkv: invalid indexer pool_stride or idx_hd";
    return false;
  }
  const size_t expected_ring = static_cast<size_t>(MK_MHSP_INDEXER_RING_ENTRIES) * idx_hd;
  if (ring.size() != expected_ring) {
    err = "mongrelkv: MHSP indexer_ring length mismatch";
    return false;
  }
  if (!check_finite_f32(ring.data(), ring.size(), "MHSP indexer_ring", err)) return false;

  const uint32_t rem = n_pos % pool_stride;
  out_tail_k.assign(idx_hd, 0.0f);
  out_tail_pos0 = static_cast<int32_t>(n_pos - rem);
  out_tail_len = static_cast<int32_t>(rem);
  for (uint32_t m = 0; m < rem; ++m) {
    const size_t slot = static_cast<size_t>((n_pos - rem + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u));
    const float* row = ring.data() + slot * idx_hd;
    for (uint32_t d = 0; d < idx_hd; ++d) {
      out_tail_k[d] += row[d];
    }
  }
  return true;
}

bool mongrelkv_mhsp_gdn_state_to_qwen4(const float* src_nv_dv_dk, size_t nv, size_t dv, size_t dk, float* dst_nv_dk_dv,
                                       std::string& err) {
  if (!src_nv_dv_dk || !dst_nv_dk_dv || nv == 0u || dv == 0u || dk == 0u) {
    err = "mongrelkv: invalid GDN state dimensions";
    return false;
  }
  constexpr size_t kTile = 16u;
  uint32_t nonfin = 0u;
  for (size_t h = 0u; h < nv; ++h) {
    const float* sh = src_nv_dv_dk + h * dv * dk;
    float* dh = dst_nv_dk_dv + h * dk * dv;
    for (size_t v0 = 0u; v0 < dv; v0 += kTile) {
      const size_t v1 = std::min(dv, v0 + kTile);
      for (size_t k0 = 0u; k0 < dk; k0 += kTile) {
        const size_t k1 = std::min(dk, k0 + kTile);
        for (size_t v = v0; v < v1; ++v) {
          const float* srow = sh + v * dk;
          for (size_t k = k0; k < k1; ++k) {
            const float val = srow[k];
            nonfin |= is_f32_nonfinite(val) ? 1u : 0u;
            dh[k * dv + v] = val;
          }
        }
      }
    }
  }
  if (nonfin) {
    err = "mongrelkv: non-finite float in MHSP GDN state";
    return false;
  }
  return true;
}

bool mongrelkv_mhsp_gdn_conv_to_qwen4(const float* src_k_c, size_t k_rows, size_t channels, float* dst_c_k,
                                      std::string& err) {
  if (!src_k_c || !dst_c_k || k_rows == 0u || channels == 0u) {
    err = "mongrelkv: invalid GDN conv_state dimensions";
    return false;
  }
  uint32_t nonfin = 0u;
  for (size_t c = 0u; c < channels; ++c) {
    float* drow = dst_c_k + c * k_rows;
    for (size_t k = 0u; k < k_rows; ++k) {
      const float val = src_k_c[k * channels + c];
      nonfin |= is_f32_nonfinite(val) ? 1u : 0u;
      drow[k] = val;
    }
  }
  if (nonfin) {
    err = "mongrelkv: non-finite float in MHSP GDN conv_state";
    return false;
  }
  return true;
}

bool mongrelkv_mhsp_ple_conv_to_qwen4(const float* src_rows_c, size_t rows, size_t channels, float* dst_c_rows,
                                      std::string& err) {
  if (!src_rows_c || !dst_c_rows || rows == 0u || channels == 0u) {
    err = "mongrelkv: invalid PLE conv_state dimensions";
    return false;
  }
  uint32_t nonfin = 0u;
  for (size_t c = 0u; c < channels; ++c) {
    float* drow = dst_c_rows + c * rows;
    for (size_t r = 0u; r < rows; ++r) {
      const float val = src_rows_c[r * channels + c];
      nonfin |= is_f32_nonfinite(val) ? 1u : 0u;
      drow[r] = val;
    }
  }
  if (nonfin) {
    err = "mongrelkv: non-finite float in MHSP PLE conv_state";
    return false;
  }
  return true;
}

bool mongrelkv_validate_gemma4_coverage(const StagedMkkvPage& work,
                                        const std::vector<bool>& model_layer_is_global,
                                        uint16_t gl_kvh,
                                        uint16_t gl_hd,
                                        uint16_t sl_kvh,
                                        uint16_t sl_hd,
                                        bool& out_any_swa_in_page,
                                        bool& out_any_uncovered_swa,
                                        std::string& err) {
  out_any_swa_in_page = false;
  out_any_uncovered_swa = false;
  const size_t n_layers = model_layer_is_global.size();
  if (n_layers == 0u) {
    err = "mongrelkv: model has zero layers";
    return false;
  }
  size_t total_global = 0u;
  size_t total_swa = 0u;
  for (bool is_gl : model_layer_is_global) {
    if (is_gl) {
      ++total_global;
    } else {
      ++total_swa;
    }
  }
  std::vector<bool> covered(n_layers, false);
  size_t covered_global = 0u;
  size_t covered_swa = 0u;
  for (const StagedMkkvLayer& lv : work.layers) {
    if (static_cast<size_t>(lv.layer_id) >= n_layers) {
      err = "mongrelkv: MKKV layer_id exceeds Gemma 4 layer count";
      return false;
    }
    const size_t lid = static_cast<size_t>(lv.layer_id);
    if (covered[lid]) {
      err = "mongrelkv: duplicate layer_id in MKKV page";
      return false;
    }
    const bool model_global = model_layer_is_global[lid];
    if (lv.is_global != model_global) {
      err = "mongrelkv: MKKV layer is_global flag disagrees with Gemma 4 layer schedule";
      return false;
    }
    if (model_global) {
      if (work.n_kv_heads != gl_kvh || lv.head_dim != gl_hd) {
        err = "mongrelkv: MKKV global layer geometry mismatch with Gemma 4";
        return false;
      }
      ++covered_global;
    } else {
      if (work.n_kv_heads != sl_kvh || lv.head_dim != sl_hd) {
        err = "mongrelkv: MKKV sliding layer geometry mismatch with Gemma 4";
        return false;
      }
      ++covered_swa;
    }
    covered[lid] = true;
  }
  if (covered_global != total_global) {
    err = "mongrelkv: MKKV page must cover all Gemma 4 global layers (incomplete global coverage is forbidden)";
    return false;
  }
  if (covered_swa != 0u && covered_swa != total_swa) {
    err = "mongrelkv: MKKV page must cover either zero SWA layers (sparse global-only) or all SWA layers";
    return false;
  }
  out_any_swa_in_page = (covered_swa > 0u);
  out_any_uncovered_swa = (covered_swa == 0u && total_swa > 0u);
  return true;
}

bool mongrelkv_index_qwen4_mhsp_layers(const StagedMhspPage& page,
                                       const std::vector<int>& layer_gdn_idx,
                                       const std::vector<int>& layer_qsa_idx,
                                       int n_gdn_base,
                                       int n_qsa_base,
                                       int vocab_size,
                                       std::vector<const StagedMhspLayer*>& out_gdn_by_slot,
                                       std::vector<const StagedMhspLayer*>& out_qsa_by_slot,
                                       std::string& err) {
  out_gdn_by_slot.clear();
  out_qsa_by_slot.clear();
  if (layer_gdn_idx.size() != layer_qsa_idx.size() || n_gdn_base < 0 || n_qsa_base < 0 || vocab_size <= 0) {
    err = "mongrelkv: invalid Qwen4 layer index table or vocab size";
    return false;
  }
  for (int32_t tok : page.tok_hist) {
    if (tok < 0 || tok >= vocab_size) {
      err = "mongrelkv: MHSP tok_hist contains out-of-range token id";
      return false;
    }
  }
  const size_t n_layers = layer_gdn_idx.size();
  out_gdn_by_slot.assign(static_cast<size_t>(n_gdn_base), nullptr);
  out_qsa_by_slot.assign(static_cast<size_t>(n_qsa_base), nullptr);
  int gdn_seen = 0;
  int qsa_seen = 0;
  for (const StagedMhspLayer& lr : page.layers) {
    if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if (static_cast<size_t>(lr.row.layer_id) >= n_layers) {
        err = "mongrelkv: MHSP GDN row targets an out-of-range layer";
        return false;
      }
      const int slot = layer_gdn_idx[static_cast<size_t>(lr.row.layer_id)];
      if (slot < 0 || slot >= n_gdn_base || layer_qsa_idx[static_cast<size_t>(lr.row.layer_id)] >= 0) {
        err = "mongrelkv: MHSP GDN row targets a QSA or unmapped layer";
        return false;
      }
      if (out_gdn_by_slot[static_cast<size_t>(slot)] != nullptr) {
        err = "mongrelkv: duplicate MHSP GDN layer_id slot";
        return false;
      }
      out_gdn_by_slot[static_cast<size_t>(slot)] = &lr;
      ++gdn_seen;
    } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
      if (static_cast<size_t>(lr.row.layer_id) >= n_layers) {
        err = "mongrelkv: MHSP QSA row targets an out-of-range layer";
        return false;
      }
      const int slot = layer_qsa_idx[static_cast<size_t>(lr.row.layer_id)];
      if (slot < 0 || slot >= n_qsa_base || layer_gdn_idx[static_cast<size_t>(lr.row.layer_id)] >= 0) {
        err = "mongrelkv: MHSP QSA row targets a GDN or unmapped layer";
        return false;
      }
      if (out_qsa_by_slot[static_cast<size_t>(slot)] != nullptr) {
        err = "mongrelkv: duplicate MHSP QSA layer_id slot";
        return false;
      }
      out_qsa_by_slot[static_cast<size_t>(slot)] = &lr;
      ++qsa_seen;
    }
  }
  if (gdn_seen != n_gdn_base || qsa_seen != n_qsa_base) {
    err = "mongrelkv: MHSP layer counts do not match Qwen4 GDN/QSA counts";
    return false;
  }
  for (const StagedMhspLayer* p : out_gdn_by_slot) {
    if (!p) {
      err = "mongrelkv: MHSP GDN layer slot coverage incomplete";
      return false;
    }
  }
  for (const StagedMhspLayer* p : out_qsa_by_slot) {
    if (!p) {
      err = "mongrelkv: MHSP QSA layer slot coverage incomplete";
      return false;
    }
  }
  return true;
}

}  // namespace yskn::core
