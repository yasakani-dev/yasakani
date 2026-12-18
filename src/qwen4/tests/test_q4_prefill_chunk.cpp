// SPDX-License-Identifier: Apache-2.0
#include "q4_prefill_chunk.hpp"

using yskn_q4::prefill_chunk_rows;
static_assert(prefill_chunk_rows(513, 512) == 448);
static_assert(prefill_chunk_rows(575, 512) == 448);
static_assert(prefill_chunk_rows(576, 512) == 512);
static_assert(prefill_chunk_rows(1025, 512) == 512);

int main() {
  for (int cap = 1; cap <= 512; ++cap) {
    for (int n = 1; n <= 4096; ++n) {
      const int rows = prefill_chunk_rows(n, cap);
      if (rows <= 0 || rows > n || rows > cap) return 1;
      if (n <= cap && rows != n) return 2;
      if (n <= cap) continue;
      if (cap < 128 || cap % 64) {
        if (rows != cap) return 3;
      } else {
        if (rows % 64 || n - rows < 64) return 4;
        if (rows != cap && n - rows > cap) return 5;
      }
    }
  }
}
