// SPDX-License-Identifier: Apache-2.0
// Host bookkeeping for CUDA VMM. No address or head stride changes as the live prefix grows.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace yskn_q4 {

template<class Device>
class Q4KvPages {
  struct Range { uintptr_t base; size_t bytes; };
  struct Page { uintptr_t base; size_t bytes; int first; };
  Device device_;
  const int capacity_;
  int limit_;
  std::vector<Range> ranges_;
  std::vector<Page> pages_;
  size_t mapped_ = 0, bytes_ = 0;
  bool sealed_ = false, failed_ = false;

  void check() const {
    if (failed_) throw std::runtime_error("CUDA KV unmap failed; reopen engine");
    if (!sealed_) throw std::logic_error("KV layout not sealed");
  }

  void pop() {
    const auto& p = pages_[mapped_ - 1];
    if (!device_.unmap(p.base, p.bytes)) {
      failed_ = true;
      throw std::runtime_error("CUDA KV unmap failed; reopen engine");
    }
    --mapped_;
    bytes_ -= p.bytes;
  }

 public:
  explicit Q4KvPages(int capacity, Device device)
      : device_(device), capacity_(capacity), limit_(capacity) {
    if (capacity < 1 || capacity > 1048576 || !device_.granularity())
      throw std::invalid_argument("Invalid dynamic KV capacity or granularity");
  }
  Q4KvPages(const Q4KvPages&) = delete;
  Q4KvPages& operator=(const Q4KvPages&) = delete;
  ~Q4KvPages() {
    while (mapped_) {
      const auto& p = pages_[--mapped_];
      device_.unmap(p.base, p.bytes);
    }
    for (const auto& r : ranges_) device_.release(r.base, r.bytes);
  }

  // A page may straddle the head boundary (including on tiny/non-aligned contexts).
  // Keep it if EITHER head needs it. The index stores one row per four positions.
  void* reserve(int heads, size_t row_bytes, int group = 1) {
    if (sealed_ || (heads != 1 && heads != 2) || !row_bytes || (group != 1 && group != 4))
      throw std::logic_error("Invalid KV layout");
    const size_t stride = ((size_t(capacity_) + group - 1) / group) * row_bytes;
    const size_t g = device_.granularity();
    const size_t size = (stride * heads + g - 1) / g * g;
    const size_t chunk = ((row_bytes * 16384 / group + g - 1) / g) * g;
    ranges_.reserve(ranges_.size() + 1);
    const uintptr_t base = device_.reserve(size);
    ranges_.push_back({base, size});
    for (size_t off = 0; off < size; off += chunk) {
      const size_t n = std::min(chunk, size - off);
      const size_t start = off < stride && heads == 2 && off + n > stride ? 0 : off % stride;
      pages_.push_back({base + off, n, int(start / row_bytes) * group});
    }
    return reinterpret_cast<void*>(base);
  }

  void seal() {
    std::sort(pages_.begin(), pages_.end(),
              [](const Page& a, const Page& b) { return a.first < b.first; });
    sealed_ = true;
  }
  int limit() const { return limit_; }
  int capacity() const { return capacity_; }
  size_t bytes() const { return bytes_; }
  int covered() const {
    check();
    return mapped_ == pages_.size() ? capacity_ : pages_[mapped_].first;
  }

  // The caller has drained both streams before changing mappings. Never unmap
  // pages of the old prefix on a failed extension (including mid-head OOM).
  void ensure(int end) {
    check();
    if (end < 0 || end > limit_) throw std::runtime_error("KV growth exceeds max_ctx");
    const size_t previous = mapped_;
    try {
      while (mapped_ < pages_.size() && pages_[mapped_].first < end) {
        const auto& p = pages_[mapped_];
        device_.map(p.base, p.bytes);
        ++mapped_;
        bytes_ += p.bytes;
      }
    } catch (...) {
      while (mapped_ > previous) pop();
      throw;
    }
  }

  void trim(int live, int limit) {
    check();
    if (limit < 1 || limit > capacity_ || live < 0 || live > limit)
      throw std::invalid_argument("Invalid KV limit for live prefix");
    while (mapped_ && pages_[mapped_ - 1].first >= live) pop();
    limit_ = limit;
  }
};

}  // namespace yskn_q4
