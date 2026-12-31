// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The PLE table stays in use and is read at random rows: its mapping must keep neither the sequential advice of `open` nor the random
// one, because Linux ignores the use of the pages with both.
#include <cstdio>
#include <fstream>
#include <string>

#include "../../core/mapped_file.hpp"

#if defined(__linux__)
#include <unistd.h>

namespace {

// The VmFlags line of the mapping that starts at `base` ("sr" sequential, "rr" random).
std::string vm_flags(const void* base) {
  char start[32];
  std::snprintf(start, sizeof(start), "%lx-", static_cast<unsigned long>(reinterpret_cast<uintptr_t>(base)));
  std::ifstream maps("/proc/self/smaps");
  bool here = false;
  for (std::string line; std::getline(maps, line);) {
    if (line.rfind(start, 0) == 0) here = true;
    if (here && line.rfind("VmFlags:", 0) == 0) return line + " ";
  }
  return "";
}

bool has(const std::string& flags, const char* flag) { return flags.find(std::string(" ") + flag + " ") != std::string::npos; }

}  // namespace

int main() {
  const std::string path = "test_q4_ple_mmap_advice." + std::to_string(getpid()) + ".bin";
  std::string bytes(100000, 'x');
  bytes[70001] = 'y';
  std::ofstream(path, std::ios::binary) << bytes;
  int failed = 0;
  {
    yskn::core::MappedFile file;
    file.advise_normal();  // nothing mapped yet: must do nothing
    file.open(path);
    const std::string before = vm_flags(file.data());
    if (before.empty()) {
      std::remove(path.c_str());
      std::printf("SKIPPED: /proc/self/smaps has no VmFlags here\n");
      return 0;
    }
    file.advise_normal();
    const std::string after = vm_flags(file.data());
    if (!has(before, "sr") || has(before, "rr")) { std::printf("open: %s\n", before.c_str()); ++failed; }
    if (after.empty() || has(after, "sr") || has(after, "rr")) { std::printf("advise_normal: %s\n", after.c_str()); ++failed; }
    if (file.size() != bytes.size() || file.data()[70001] != 'y' || file.data()[99999] != 'x') { std::printf("contents\n"); ++failed; }
  }
  std::remove(path.c_str());
  std::printf(failed ? "FAILED\n" : "OK\n");
  return failed != 0;
}
#else
int main() { return 0; }
#endif
