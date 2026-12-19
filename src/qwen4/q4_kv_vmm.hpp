// SPDX-License-Identifier: Apache-2.0
// Optional CUDA-only page backing. Resolve driver entry points only on opt-in.
#pragma once

#include "q4_kv_pages.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <string>

namespace yskn_q4 {

struct Q4KvOom : std::runtime_error { using std::runtime_error::runtime_error; };

class Q4KvDevice {
  template<class Fn>
  static Fn lookup(const char* name) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult status{};
#if CUDART_VERSION >= 12050
    const auto rc = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &status);
#else
    const auto rc = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &status);
#endif
    if (rc != cudaSuccess || status != cudaDriverEntryPointSuccess || !p)
      throw std::runtime_error(std::string("CUDA dynamic KV needs ") + name);
    return reinterpret_cast<Fn>(p);
  }

  struct Driver {
    decltype(&cuMemAddressReserve) reserve = lookup<decltype(reserve)>("cuMemAddressReserve");
    decltype(&cuMemAddressFree) free = lookup<decltype(free)>("cuMemAddressFree");
    decltype(&cuMemCreate) create = lookup<decltype(create)>("cuMemCreate");
    decltype(&cuMemRelease) release = lookup<decltype(release)>("cuMemRelease");
    decltype(&cuMemMap) map = lookup<decltype(map)>("cuMemMap");
    decltype(&cuMemUnmap) unmap = lookup<decltype(unmap)>("cuMemUnmap");
    decltype(&cuMemSetAccess) access = lookup<decltype(access)>("cuMemSetAccess");
  } driver_;
  CUmemAllocationProp prop_{};
  CUmemAccessDesc access_{};
  size_t granularity_ = 0;

  static void check(CUresult rc, const char* op) {
    if (rc == CUDA_ERROR_OUT_OF_MEMORY)
      throw Q4KvOom(std::string("CUDA KV ") + op + " out of memory");
    if (rc != CUDA_SUCCESS)
      throw std::runtime_error(std::string("CUDA KV ") + op + " failed: " + std::to_string(int(rc)));
  }

 public:
  explicit Q4KvDevice(int ordinal) {
    int supported = 0;
    CUdevice dev{};
    check(lookup<decltype(&cuDeviceGet)>("cuDeviceGet")(&dev, ordinal), "device");
    check(lookup<decltype(&cuDeviceGetAttribute)>("cuDeviceGetAttribute")(
        &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev), "VMM attribute");
    if (!supported) throw std::runtime_error("CUDA device does not support dynamic KV (VMM)");
    prop_.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop_.location = {CU_MEM_LOCATION_TYPE_DEVICE, ordinal};
    access_.location = prop_.location;
    access_.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(lookup<decltype(&cuMemGetAllocationGranularity)>("cuMemGetAllocationGranularity")(
        &granularity_, &prop_, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
  }
  size_t granularity() const { return granularity_; }
  uintptr_t reserve(size_t n) const {
    CUdeviceptr p{};
    check(driver_.reserve(&p, n, 0, 0, 0), "reserve");
    return uintptr_t(p);
  }
  void release(uintptr_t p, size_t n) const noexcept {
    const auto rc = driver_.free(p, n);
    if (rc != CUDA_SUCCESS) std::fprintf(stderr, "CUDA KV free address failed: %d\n", int(rc));
  }
  bool unmap(uintptr_t p, size_t n) const noexcept {
    const auto rc = driver_.unmap(p, n);
    if (rc != CUDA_SUCCESS) std::fprintf(stderr, "CUDA KV unmap failed: %d\n", int(rc));
    return rc == CUDA_SUCCESS;
  }
  void map(uintptr_t p, size_t n) const {
    CUmemGenericAllocationHandle handle{};
    check(driver_.create(&handle, n, &prop_, 0), "create");
    const auto mapped = driver_.map(p, n, 0, handle, 0);
    // The mapping itself holds the only remaining physical reference.
    const auto released = driver_.release(handle);
    if (mapped != CUDA_SUCCESS) {
      check(released, "release after failed map");
      check(mapped, "map");
    }
    const auto accessible = driver_.access(p, n, &access_, 1);
    if (accessible != CUDA_SUCCESS || released != CUDA_SUCCESS) {
      if (!unmap(p, n)) throw std::runtime_error("CUDA KV map cleanup failed; reopen engine");
      check(released, "release");
      check(accessible, "access");
    }
  }
};

using Q4CudaKv = Q4KvPages<Q4KvDevice>;
}  // namespace yskn_q4
