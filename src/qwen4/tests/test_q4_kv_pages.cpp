// SPDX-License-Identifier: Apache-2.0
// Verify physical coverage independently, including the head sharing an unaligned page.
#include "../q4_kv_pages.hpp"
#include <cstdio>
#include <map>

namespace {
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
struct Memory {
  uintptr_t next = 1 << 24;
  std::map<uintptr_t, size_t> reserved, resident;
  int fail_after = -1;
  bool contains(uintptr_t addr) const {
    auto it = resident.upper_bound(addr);
    if (it == resident.begin()) return false;
    --it;
    return addr - it->first < it->second;
  }
};
struct Device {
  Memory& mem;
  size_t granularity() const { return 2 << 20; }
  uintptr_t reserve(size_t n) {
    const auto p = mem.next;
    mem.next += n;
    mem.reserved.emplace(p, n);
    return p;
  }
  void release(uintptr_t p, size_t n) {
    require(mem.reserved.at(p) == n, "wrong VA size");
    mem.reserved.erase(p);
  }
  void map(uintptr_t p, size_t n) {
    if (mem.fail_after == 0) throw std::bad_alloc();
    if (mem.fail_after > 0) --mem.fail_after;
    require(p % granularity() == 0 && n % granularity() == 0, "unaligned mapping");
    require(mem.resident.emplace(p, n).second, "overlapping mapping");
  }
  bool unmap(uintptr_t p, size_t n) {
    return mem.resident.at(p) == n && mem.resident.erase(p) == 1;
  }
};
using Pool = yskn_q4::Q4KvPages<Device>;

void both_heads_and_index_survive_trim(int capacity) {
  Memory mem;
  {
    Pool pool(capacity, {mem});
    const auto kv = uintptr_t(pool.reserve(2, 128));
    const auto scale = uintptr_t(pool.reserve(2, 8));
    const auto index = uintptr_t(pool.reserve(1, 128, 4));
    pool.seal();
    for (int end : {1, 16384, 16385, 65537, capacity, 131072, 128, 0, capacity}) {
      pool.ensure(end);
      pool.trim(end, capacity);
      for (int i = 0; i < end; i += 509) {
        for (int h : {0, 1}) {
          require(mem.contains(kv + (h * capacity + i) * 128 + 127), "missing KV head");
          require(mem.contains(scale + (h * capacity + i) * 8 + 7), "missing scale head");
        }
        require(mem.contains(index + (i / 4) * 128 + 127), "missing FP8 group");
      }
      require(pool.covered() >= end, "short mapping");
      if (!end) require(mem.resident.empty(), "idle VRAM not returned");
    }
  }
  require(mem.reserved.empty() && mem.resident.empty(), "leaked VA or physical pages");
}

void failed_growth_preserves_prefix() {
  Memory mem;
  Pool pool(1048576, {mem});
  pool.reserve(2, 128);
  pool.seal();
  pool.ensure(16384);
  const auto before = mem.resident;
  mem.fail_after = 3;
  bool refused = false;
  try { pool.ensure(90000); } catch (const std::bad_alloc&) { refused = true; }
  require(refused && mem.resident == before && pool.bytes() == 4194304, "partial growth after OOM");
  mem.fail_after = -1;
  pool.ensure(90000);
  pool.trim(1000, 131072);
  require(mem.resident == before, "trim retained unused pages");
  refused = false;
  try { pool.ensure(131073); } catch (const std::runtime_error&) { refused = true; }
  require(refused && mem.resident == before, "grew beyond budget");
  pool.trim(1000, 1048576);
  require(mem.resident == before, "relaxing a limit eagerly allocated");
  pool.ensure(131073);
  refused = false;
  try { pool.trim(131073, 131072); } catch (const std::invalid_argument&) { refused = true; }
  require(refused && pool.limit() == 1048576 && pool.covered() >= 131073, "truncated live data");
}
}  // namespace

int main() {
  both_heads_and_index_survive_trim(1048576);
  both_heads_and_index_survive_trim(524291);
  failed_growth_preserves_prefix();
  std::puts("PASS: KV coverage, OOM rollback, trim and lazy restore");
}
