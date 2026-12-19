// SPDX-License-Identifier: Apache-2.0
// Reuse a captured graph across unmap/remap, without a model or a running server.
#include "../q4_kv_vmm.hpp"
#include <chrono>
#include <stdexcept>
#include <utility>

using namespace yskn_q4;
void check(cudaError_t rc) {
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
size_t free_bytes() {
  size_t avail, total;
  check(cudaMemGetInfo(&avail, &total));
  return avail;
}
int main() {
  check(cudaSetDevice(0));
  constexpr int n = 1048576, small = 131072;
  cudaStream_t stream;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Q4CudaKv pool(n, Q4KvDevice(0));
  auto* k = static_cast<uint8_t*>(pool.reserve(2, 128));
  auto* v = static_cast<uint8_t*>(pool.reserve(2, 128));
  auto* idx = static_cast<uint8_t*>(pool.reserve(1, 128, 4));
  pool.reserve(2, 8);
  pool.reserve(2, 8);
  pool.reserve(1, 4, 4);
  pool.seal();
  pool.ensure(n);
  check(cudaMemset(k + n * 128, 42, 128));
  check(cudaDeviceSynchronize());
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  check(cudaMemsetAsync(k + n * 128 - 128, 71, 128, stream));
  check(cudaMemsetAsync(v + 2 * n * 128 - 128, 72, 128, stream));
  check(cudaMemsetAsync(idx + n * 32 - 128, 73, 128, stream));
  check(cudaStreamEndCapture(stream, &graph));
  check(cudaGraphInstantiate(&exec, graph, 0));
  auto replay = [&] {
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    for (const auto& entry : {std::make_pair(k + n * 128, 42), std::make_pair(k + n * 128 - 1, 71),
                              std::make_pair(v + 2 * n * 128 - 1, 72), std::make_pair(idx + n * 32 - 1, 73)}) {
      uint8_t x = 0;
      check(cudaMemcpy(&x, entry.first, 1, cudaMemcpyDeviceToHost));
      if (x != entry.second) throw std::runtime_error("graph replay or preserved prefix mismatch");
    }
  };
  replay();
  for (int i = 0; i < 3; ++i) {
    const auto full = pool.bytes(), before = free_bytes();
    const auto t0 = std::chrono::steady_clock::now();
    pool.trim(small, small);
    const auto t1 = std::chrono::steady_clock::now();
    const auto reduced = pool.bytes(), after = free_bytes();
    pool.trim(small, n);
    if (reduced >= full || pool.bytes() != reduced) throw std::runtime_error("bad trim or eager expansion");
    pool.ensure(n);
    replay();
    std::printf("one layer: %zu -> %zu bytes, device free delta %.2f MiB, trim %.3f ms\n",
                full, reduced, (double(after) - double(before)) / 1048576,
                std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
  check(cudaStreamDestroy(stream));
  std::puts("PASS: CUDA graph replay across VMM remapping");
}
