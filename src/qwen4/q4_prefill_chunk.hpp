// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace yskn_q4 {
// CUDA prefill uses a fixed cap throughout the call. Move one complete
// GDN block to a short tail so the final call still uses chunked GDN.
constexpr int prefill_chunk_rows(int remaining, int cap) {
  if (remaining <= cap) return remaining;
#if !defined(YSKN_HIP)
  if (cap >= 128 && cap % 64 == 0 && remaining - cap < 64) return cap - 64;
#endif
  return cap;
}
}  // namespace yskn_q4
