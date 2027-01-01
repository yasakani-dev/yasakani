// SPDX-License-Identifier: Apache-2.0
// Real Blackwell SM120 CUDA tests for YASAKANI Gemma 4 MongrelKV:
//   1. launch_g4_attn_sl empty-SWA prefix [0, 12) and interior [6, 18) skip with adversarial BF16 NaN + canary poison
//      planted inside skipped SWA slots (zero prior-tenant leakage, zero softmax dilution, exact FP64 reference match).
//   2. launch_g4_attn_gl 4-bit RotG4 + exact BF16 sink/ring global MKKV hydration + FP64 proportional RoPE rebasing.
#include "core/mongrelkv.hpp"
#include "gemma4_kernels.hpp"
#include "prim/bf16_math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace yskn;
using namespace yskn::core;

namespace yskn {
bool pdl_enabled() { return false; }
}  // namespace yskn

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  }
}

bool cuda_ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    ++g_failures;
    std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
    return false;
  }
  return true;
}

// Merge FlashDecoding partial accumulators (pm, pl, pacc) on host in FP64 -> [G4_NH, hd].
void combine_splits_host(const std::vector<float>& pm, const std::vector<float>& pl, const std::vector<float>& pacc,
                         int nsp, int hd, int m, std::vector<float>& out) {
  out.assign(static_cast<size_t>(G4_NH) * hd, 0.0f);
  for (int hq = 0; hq < G4_NH; ++hq) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int sp = 0; sp < nsp; ++sp) {
      const size_t idx = (static_cast<size_t>(m) * nsp + sp) * G4_NH + hq;
      mx = std::max(mx, static_cast<double>(pm[idx]));
    }
    if (!std::isfinite(mx)) continue;
    double L = 0.0;
    std::vector<double> acc(hd, 0.0);
    for (int sp = 0; sp < nsp; ++sp) {
      const size_t idx = (static_cast<size_t>(m) * nsp + sp) * G4_NH + hq;
      if (pm[idx] == -std::numeric_limits<float>::infinity()) continue;
      const double c = std::exp(static_cast<double>(pm[idx]) - mx);
      L += c * static_cast<double>(pl[idx]);
      const float* pa = pacc.data() + idx * hd;
      for (int d = 0; d < hd; ++d) acc[d] += c * static_cast<double>(pa[d]);
    }
    const double invL = (L > 0.0) ? (1.0 / L) : 0.0;
    for (int d = 0; d < hd; ++d) out[static_cast<size_t>(hq) * hd + d] = static_cast<float>(acc[d] * invL);
  }
}

// Exact FP64 CPU reference attention for head hq over keys [lo, hi], skipping [skip_lo, skip_hi).
void cpu_attn_ref(const float* q_head, const std::vector<float>& k_all, const std::vector<float>& v_all,
                  int kvh, int hd, int hk, int lo, int hi, int skip_lo, int skip_hi, float* out_head) {
  double mx = -std::numeric_limits<double>::infinity();
  std::vector<double> scores;
  std::vector<int> keys;
  for (int t = lo; t <= hi; ++t) {
    if (skip_hi > skip_lo && t >= skip_lo && t < skip_hi) continue;
    const float* kt = k_all.data() + (static_cast<size_t>(t) * kvh + hk) * hd;
    double sc = 0.0;
    for (int d = 0; d < hd; ++d) sc += static_cast<double>(q_head[d]) * static_cast<double>(kt[d]);
    scores.push_back(sc);
    keys.push_back(t);
    mx = std::max(mx, sc);
  }
  std::fill(out_head, out_head + hd, 0.0f);
  if (keys.empty()) return;
  double L = 0.0;
  std::vector<double> acc(hd, 0.0);
  for (size_t i = 0; i < keys.size(); ++i) {
    const double w = std::exp(scores[i] - mx);
    L += w;
    const float* vt = v_all.data() + (static_cast<size_t>(keys[i]) * kvh + hk) * hd;
    for (int d = 0; d < hd; ++d) acc[d] += w * static_cast<double>(vt[d]);
  }
  for (int d = 0; d < hd; ++d) out_head[d] = static_cast<float>(acc[d] / L);
}

void test_swa_skip(int skip_lo, int skip_hi) {
  const int pos0 = skip_hi + 3;  // 3 historical live tokens after the skipped span
  const int M = 2;               // 2 current query/key tokens at pos0, pos0+1
  const int total = pos0 + M;

  std::vector<float> k_ref(static_cast<size_t>(total) * G4_SL_KVH * G4_SL_HD, 0.0f);
  std::vector<float> v_ref(static_cast<size_t>(total) * G4_SL_KVH * G4_SL_HD, 0.0f);
  std::vector<uint16_t> kc_h(static_cast<size_t>(G4_SL_KVH) * G4_SW_RING * G4_SL_HD, 0u);
  std::vector<uint16_t> vc_h(static_cast<size_t>(G4_SL_KVH) * G4_SW_RING * G4_SL_HD, 0u);

  for (int t = 0; t < total; ++t) {
    const int slot = t & (G4_SW_RING - 1);
    for (int hk = 0; hk < G4_SL_KVH; ++hk) {
      const size_t r_off = (static_cast<size_t>(t) * G4_SL_KVH + hk) * G4_SL_HD;
      const size_t c_off = (static_cast<size_t>(hk) * G4_SW_RING + slot) * G4_SL_HD;
      if (t >= skip_lo && t < skip_hi) {
        // Plant adversarial BF16 quiet NaN (0x7FC0) and huge canary (0x7800) inside skipped slots!
        for (int d = 0; d < G4_SL_HD; ++d) {
          const uint16_t poison = ((t + d) & 1) ? 0x7FC0u : 0x7800u;
          kc_h[c_off + d] = poison;
          vc_h[c_off + d] = poison;
        }
      } else {
        for (int d = 0; d < G4_SL_HD; ++d) {
          const float kv = std::sin(0.07f * static_cast<float>(t + 1) + 0.03f * static_cast<float>(d + hk * 11)) * 0.25f;
          const float vv = std::cos(0.05f * static_cast<float>(t + 1) + 0.04f * static_cast<float>(d + hk * 7)) * 0.45f;
          const uint16_t kb = yskn::prim::f32_to_bf16_rne(kv);
          const uint16_t vb = yskn::prim::f32_to_bf16_rne(vv);
          kc_h[c_off + d] = kb;
          vc_h[c_off + d] = vb;
          k_ref[r_off + d] = yskn::prim::bf16_to_f32(kb);
          v_ref[r_off + d] = yskn::prim::bf16_to_f32(vb);
        }
      }
    }
  }

  std::vector<uint16_t> q16_h(static_cast<size_t>(M) * G4_NH * G4_SL_HD);
  std::vector<float> q_ref(q16_h.size());
  for (size_t i = 0; i < q16_h.size(); ++i) {
    const uint16_t qb = yskn::prim::f32_to_bf16_rne(std::sin(0.11f * static_cast<float>(i + 1)) * 0.22f);
    q16_h[i] = qb;
    q_ref[i] = yskn::prim::bf16_to_f32(qb);
  }
  std::vector<int8_t> sg_h(static_cast<size_t>(G4_NH) * G4_SL_HD, 1);

  uint16_t *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr;
  int *d_pos = nullptr, *d_swa_skip = nullptr;
  float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr, *d_alpha = nullptr;
  int8_t *d_sg = nullptr, *d_qx = nullptr;
  const size_t pm_n = static_cast<size_t>(M) * G4_SPLITS_SL * G4_NH;
  const int G = (G4_NH * G4_SL_HD) / 512;
  check(cuda_ok(cudaMalloc(&d_q, q16_h.size() * 2), "malloc q"), "malloc q");
  check(cuda_ok(cudaMalloc(&d_kc, kc_h.size() * 2), "malloc kc"), "malloc kc");
  check(cuda_ok(cudaMalloc(&d_vc, vc_h.size() * 2), "malloc vc"), "malloc vc");
  check(cuda_ok(cudaMalloc(&d_pos, sizeof(int)), "malloc pos"), "malloc pos");
  check(cuda_ok(cudaMalloc(&d_swa_skip, 2u * sizeof(int)), "malloc swa_skip"), "malloc swa_skip");
  check(cuda_ok(cudaMalloc(&d_pm, pm_n * sizeof(float)), "malloc pm"), "malloc pm");
  check(cuda_ok(cudaMalloc(&d_pl, pm_n * sizeof(float)), "malloc pl"), "malloc pl");
  check(cuda_ok(cudaMalloc(&d_pacc, pm_n * G4_SL_HD * sizeof(float)), "malloc pacc"), "malloc pacc");
  check(cuda_ok(cudaMalloc(&d_sg, sg_h.size()), "malloc sg"), "malloc sg");
  check(cuda_ok(cudaMalloc(&d_qx, static_cast<size_t>(M) * G4_NH * G4_SL_HD), "malloc qx"), "malloc qx");
  check(cuda_ok(cudaMalloc(&d_alpha, static_cast<size_t>(M) * G * sizeof(float)), "malloc alpha"), "malloc alpha");

  const int skip_pair[2] = {skip_lo, skip_hi};
  cudaMemcpy(d_q, q16_h.data(), q16_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kc, kc_h.data(), kc_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vc, vc_h.data(), vc_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_swa_skip, skip_pair, sizeof(skip_pair), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sg, sg_h.data(), sg_h.size(), cudaMemcpyHostToDevice);

  launch_g4_attn_sl(d_q, d_kc, d_vc, d_pos, nullptr, M, d_pm, d_pl, d_pacc, d_sg, d_qx, d_alpha, 0, nullptr,
                    d_swa_skip);
  check(cuda_ok(cudaDeviceSynchronize(), "sync g4_attn_sl"), "sync g4_attn_sl");

  std::vector<float> pm_h(pm_n), pl_h(pm_n), pacc_h(pm_n * G4_SL_HD), alpha_h(static_cast<size_t>(M) * G);
  cudaMemcpy(pm_h.data(), d_pm, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pl_h.data(), d_pl, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pacc_h.data(), d_pacc, pm_n * G4_SL_HD * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(alpha_h.data(), d_alpha, alpha_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
  for (float a : alpha_h) check(std::isfinite(a), "g4_attn_sl alpha leaked NaN/Inf from skipped SWA slots");

  double max_err = 0.0;
  for (int m = 0; m < M; ++m) {
    std::vector<float> gpu_out;
    combine_splits_host(pm_h, pl_h, pacc_h, G4_SPLITS_SL, G4_SL_HD, m, gpu_out);
    const int qpos = pos0 + m;
    const int lo = std::max(0, qpos - G4_SW + 1);
    for (int hq = 0; hq < G4_NH; ++hq) {
      std::vector<float> ref(G4_SL_HD);
      cpu_attn_ref(q_ref.data() + (static_cast<size_t>(m) * G4_NH + hq) * G4_SL_HD, k_ref, v_ref, G4_SL_KVH, G4_SL_HD,
                   hq >> 1, lo, qpos, skip_lo, skip_hi, ref.data());
      for (int d = 0; d < G4_SL_HD; ++d) {
        const float g = gpu_out[static_cast<size_t>(hq) * G4_SL_HD + d];
        check(std::isfinite(g), "g4_attn_sl output leaked NaN/Inf");
        max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(ref[d])));
      }
    }
  }
  check(max_err < 2e-3, "g4_attn_sl skip [" + std::to_string(skip_lo) + "," + std::to_string(skip_hi) +
                            ") max_err=" + std::to_string(max_err));

  cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pos); cudaFree(d_swa_skip);
  cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc); cudaFree(d_sg); cudaFree(d_qx); cudaFree(d_alpha);
}

// Verify ONE captured CUDA graph replays accurately across {0,0} -> {0,12} -> {6,18} -> {0,0}
// by updating persistent device buffer d_swa_skip asynchronously via cudaMemcpyAsync (ZERO graph recaptures!).
void test_swa_skip_cuda_graph_preservation() {
  const int pos0 = 21;
  const int M = 2;
  const int total = pos0 + M;

  std::vector<float> k_clean(static_cast<size_t>(total) * G4_SL_KVH * G4_SL_HD, 0.0f);
  std::vector<float> v_clean(static_cast<size_t>(total) * G4_SL_KVH * G4_SL_HD, 0.0f);
  std::vector<uint16_t> kc_clean(static_cast<size_t>(G4_SL_KVH) * G4_SW_RING * G4_SL_HD, 0u);
  std::vector<uint16_t> vc_clean(static_cast<size_t>(G4_SL_KVH) * G4_SW_RING * G4_SL_HD, 0u);
  for (int t = 0; t < total; ++t) {
    const int slot = t & (G4_SW_RING - 1);
    for (int hk = 0; hk < G4_SL_KVH; ++hk) {
      const size_t r_off = (static_cast<size_t>(t) * G4_SL_KVH + hk) * G4_SL_HD;
      const size_t c_off = (static_cast<size_t>(hk) * G4_SW_RING + slot) * G4_SL_HD;
      for (int d = 0; d < G4_SL_HD; ++d) {
        const float kv = std::sin(0.08f * static_cast<float>(t + 1) + 0.03f * static_cast<float>(d + hk * 13)) * 0.25f;
        const float vv = std::cos(0.06f * static_cast<float>(t + 1) + 0.04f * static_cast<float>(d + hk * 9)) * 0.45f;
        const uint16_t kb = yskn::prim::f32_to_bf16_rne(kv);
        const uint16_t vb = yskn::prim::f32_to_bf16_rne(vv);
        kc_clean[c_off + d] = kb;
        vc_clean[c_off + d] = vb;
        k_clean[r_off + d] = yskn::prim::bf16_to_f32(kb);
        v_clean[r_off + d] = yskn::prim::bf16_to_f32(vb);
      }
    }
  }

  std::vector<uint16_t> q16_h(static_cast<size_t>(M) * G4_NH * G4_SL_HD);
  std::vector<float> q_ref(q16_h.size());
  for (size_t i = 0; i < q16_h.size(); ++i) {
    const uint16_t qb = yskn::prim::f32_to_bf16_rne(std::sin(0.11f * static_cast<float>(i + 1)) * 0.22f);
    q16_h[i] = qb;
    q_ref[i] = yskn::prim::bf16_to_f32(qb);
  }
  std::vector<int8_t> sg_h(static_cast<size_t>(G4_NH) * G4_SL_HD, 1);

  cudaStream_t st = nullptr;
  check(cuda_ok(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream create"), "stream create");

  uint16_t *d_q = nullptr, *d_kc = nullptr, *d_vc = nullptr;
  int *d_pos = nullptr, *d_swa_skip = nullptr;
  float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr, *d_alpha = nullptr;
  int8_t *d_sg = nullptr, *d_qx = nullptr;
  int* h_pin_skip = nullptr;
  const size_t pm_n = static_cast<size_t>(M) * G4_SPLITS_SL * G4_NH;
  const int G = (G4_NH * G4_SL_HD) / 512;

  cudaMalloc(&d_q, q16_h.size() * 2);
  cudaMalloc(&d_kc, kc_clean.size() * 2);
  cudaMalloc(&d_vc, vc_clean.size() * 2);
  cudaMalloc(&d_pos, sizeof(int));
  cudaMalloc(&d_swa_skip, 2u * sizeof(int));
  cudaMalloc(&d_pm, pm_n * sizeof(float));
  cudaMalloc(&d_pl, pm_n * sizeof(float));
  cudaMalloc(&d_pacc, pm_n * G4_SL_HD * sizeof(float));
  cudaMalloc(&d_sg, sg_h.size());
  cudaMalloc(&d_qx, static_cast<size_t>(M) * G4_NH * G4_SL_HD);
  cudaMalloc(&d_alpha, static_cast<size_t>(M) * G * sizeof(float));
  cudaMallocHost(&h_pin_skip, 2u * sizeof(int));

  cudaMemcpyAsync(d_q, q16_h.data(), q16_h.size() * 2, cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice, st);
  cudaMemcpyAsync(d_sg, sg_h.data(), sg_h.size(), cudaMemcpyHostToDevice, st);
  h_pin_skip[0] = 0;
  h_pin_skip[1] = 0;
  cudaMemcpyAsync(d_swa_skip, h_pin_skip, 2u * sizeof(int), cudaMemcpyHostToDevice, st);
  check(cuda_ok(cudaStreamSynchronize(st), "prep sync"), "prep sync");

  // Capture ONE graph reading persistent d_swa_skip.
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  check(cuda_ok(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), "begin capture"), "begin capture");
  launch_g4_attn_sl(d_q, d_kc, d_vc, d_pos, nullptr, M, d_pm, d_pl, d_pacc, d_sg, d_qx, d_alpha, 0, st, d_swa_skip);
  check(cuda_ok(cudaStreamEndCapture(st, &graph), "end capture"), "end capture");
  check(cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate graph"), "instantiate graph");
  cudaGraphDestroy(graph);

  const int cases[4][2] = {{0, 0}, {0, 12}, {6, 18}, {0, 0}};
  for (int ci = 0; ci < 4; ++ci) {
    const int skip_lo = cases[ci][0];
    const int skip_hi = cases[ci][1];
    std::vector<uint16_t> kc_case = kc_clean;
    std::vector<uint16_t> vc_case = vc_clean;
    // Plant adversarial NaN + huge canary poison inside skipped span for active skip cases!
    for (int t = skip_lo; t < skip_hi; ++t) {
      const int slot = t & (G4_SW_RING - 1);
      for (int hk = 0; hk < G4_SL_KVH; ++hk) {
        const size_t c_off = (static_cast<size_t>(hk) * G4_SW_RING + slot) * G4_SL_HD;
        for (int d = 0; d < G4_SL_HD; ++d) {
          const uint16_t poison = ((t + d) & 1) ? 0x7FC0u : 0x7800u;
          kc_case[c_off + d] = poison;
          vc_case[c_off + d] = poison;
        }
      }
    }
    cudaMemcpyAsync(d_kc, kc_case.data(), kc_case.size() * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_vc, vc_case.data(), vc_case.size() * 2, cudaMemcpyHostToDevice, st);
    h_pin_skip[0] = skip_lo;
    h_pin_skip[1] = skip_hi;
    cudaMemcpyAsync(d_swa_skip, h_pin_skip, 2u * sizeof(int), cudaMemcpyHostToDevice, st);
    check(cuda_ok(cudaGraphLaunch(exec, st), "replay single captured graph"), "replay single captured graph");
    check(cuda_ok(cudaStreamSynchronize(st), "sync replayed graph"), "sync replayed graph");

    std::vector<float> pm_h(pm_n), pl_h(pm_n), pacc_h(pm_n * G4_SL_HD), alpha_h(static_cast<size_t>(M) * G);
    cudaMemcpy(pm_h.data(), d_pm, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(pl_h.data(), d_pl, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(pacc_h.data(), d_pacc, pm_n * G4_SL_HD * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(alpha_h.data(), d_alpha, alpha_h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (float a : alpha_h) check(std::isfinite(a), "replayed graph alpha leaked NaN/Inf");

    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
      std::vector<float> gpu_out;
      combine_splits_host(pm_h, pl_h, pacc_h, G4_SPLITS_SL, G4_SL_HD, m, gpu_out);
      const int qpos = pos0 + m;
      const int lo = std::max(0, qpos - G4_SW + 1);
      for (int hq = 0; hq < G4_NH; ++hq) {
        std::vector<float> ref(G4_SL_HD);
        cpu_attn_ref(q_ref.data() + (static_cast<size_t>(m) * G4_NH + hq) * G4_SL_HD, k_clean, v_clean, G4_SL_KVH,
                     G4_SL_HD, hq >> 1, lo, qpos, skip_lo, skip_hi, ref.data());
        for (int d = 0; d < G4_SL_HD; ++d) {
          const float g = gpu_out[static_cast<size_t>(hq) * G4_SL_HD + d];
          check(std::isfinite(g), "replayed graph output leaked NaN/Inf");
          max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(ref[d])));
        }
      }
    }
    check(max_err < 2e-3, "CUDA graph replay case " + std::to_string(ci) + " [" + std::to_string(skip_lo) + "," +
                              std::to_string(skip_hi) + ") max_err=" + std::to_string(max_err));
  }

  cudaGraphExecDestroy(exec);
  cudaStreamDestroy(st);
  cudaFreeHost(h_pin_skip);
  cudaFree(d_q); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_pos); cudaFree(d_swa_skip);
  cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc); cudaFree(d_sg); cudaFree(d_qx); cudaFree(d_alpha);
}

void test_global_rotg4_mkkv_rope() {
  const int max_ctx = 64;
  const int pos_offset = 6;
  const int n_page = 12;
  const int pos0 = pos_offset + n_page;  // 18 historical positions (both sink < 16 and non-sink >= 16!)
  const int M = 1;
  const int total = pos0 + M;

  std::vector<float> k_ref(static_cast<size_t>(total) * G4_GL_KVH * G4_GL_HD);
  std::vector<float> v_ref(static_cast<size_t>(total) * G4_GL_KVH * G4_GL_HD);
  for (int t = 0; t < total; ++t) {
    for (int hk = 0; hk < G4_GL_KVH; ++hk) {
      for (int d = 0; d < G4_GL_HD; ++d) {
        const size_t idx = (static_cast<size_t>(t) * G4_GL_KVH + hk) * G4_GL_HD + d;
        k_ref[idx] = std::sin(0.05f * static_cast<float>(t + 1) + 0.02f * static_cast<float>(d + hk * 19)) * 0.2f;
        v_ref[idx] = std::cos(0.06f * static_cast<float>(t + 1) + 0.03f * static_cast<float>(d + hk * 13)) * 0.35f;
      }
    }
  }

  // Rebase [pos_offset, pos_offset+n_page) with FP64 Gemma 4 proportional RoPE (rope_dim=128, base=1e6)
  StagedMkkvPage sp;
  sp.n_tokens = static_cast<uint32_t>(n_page);
  sp.n_kv_heads = G4_GL_KVH;
  StagedMkkvLayer sl;
  sl.layer_id = 5;
  sl.head_dim = G4_GL_HD;
  sl.is_global = true;
  const size_t off0 = static_cast<size_t>(pos_offset) * G4_GL_KVH * G4_GL_HD;
  const size_t span = static_cast<size_t>(n_page) * G4_GL_KVH * G4_GL_HD;
  sl.k_f32.assign(k_ref.begin() + static_cast<std::ptrdiff_t>(off0),
                  k_ref.begin() + static_cast<std::ptrdiff_t>(off0 + span));
  sl.v_f32.assign(v_ref.begin() + static_cast<std::ptrdiff_t>(off0),
                  v_ref.begin() + static_cast<std::ptrdiff_t>(off0 + span));
  sp.layers.push_back(std::move(sl));
  std::string err;
  check(mongrelkv_rebase_mkkv_rope(sp, pos_offset, MK_ROPE_PROPORTIONAL, 128u, 1000000.0, 1.0, false, 0.0, err),
        "global proportional RoPE rebase: " + err);
  std::copy(sp.layers[0].k_f32.begin(), sp.layers[0].k_f32.end(), k_ref.begin() + static_cast<std::ptrdiff_t>(off0));

  std::vector<uint8_t> kp_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 256, 0u);
  std::vector<uint8_t> vp_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 256, 0u);
  std::vector<uint16_t> kps_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 8, 0u);
  std::vector<uint16_t> vps_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 8, 0u);
  std::vector<uint16_t> ksink_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_SINK_CAP * 512, 0u);
  std::vector<uint16_t> vsink_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_SINK_CAP * 512, 0u);
  std::vector<uint16_t> kring_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_RING_CAP * 512, 0u);
  std::vector<uint16_t> vring_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_RING_CAP * 512, 0u);

  for (int t = 0; t < total; ++t) {
    for (int hk = 0; hk < G4_GL_KVH; ++hk) {
      const size_t src_off = (static_cast<size_t>(t) * G4_GL_KVH + hk) * 512;
      const size_t base = static_cast<size_t>(hk) * max_ctx + t;
      uint16_t kbf[512], vbf[512];
      check(mongrelkv_pack_gemma4_rotg4_512(k_ref.data() + src_off, kp_h.data() + base * 256,
                                            kps_h.data() + base * 8, kbf, err),
            "pack gl K: " + err);
      check(mongrelkv_pack_gemma4_rotg4_512(v_ref.data() + src_off, vp_h.data() + base * 256,
                                            vps_h.data() + base * 8, vbf, err),
            "pack gl V: " + err);
      if (t < G4_ROTG4_SINK) {
        std::memcpy(ksink_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_SINK_CAP + t) * 512, kbf, 512 * 2);
        std::memcpy(vsink_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_SINK_CAP + t) * 512, vbf, 512 * 2);
      }
      const int rslot = t % G4_ROTG4_RING_CAP;
      std::memcpy(kring_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_RING_CAP + rslot) * 512, kbf, 512 * 2);
      std::memcpy(vring_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_RING_CAP + rslot) * 512, vbf, 512 * 2);
    }
  }

  std::vector<uint16_t> q16_h(static_cast<size_t>(M) * G4_NH * G4_GL_HD);
  std::vector<float> q_ref(q16_h.size());
  for (size_t i = 0; i < q16_h.size(); ++i) {
    const uint16_t qb = yskn::prim::f32_to_bf16_rne(std::sin(0.13f * static_cast<float>(i + 1)) * 0.2f);
    q16_h[i] = qb;
    q_ref[i] = yskn::prim::bf16_to_f32(qb);
  }
  std::vector<int8_t> sg_h(static_cast<size_t>(G4_NH) * G4_GL_HD, 1);

  uint16_t *d_q = nullptr, *d_kps = nullptr, *d_vps = nullptr;
  uint16_t *d_ksink = nullptr, *d_vsink = nullptr, *d_kring = nullptr, *d_vring = nullptr;
  uint8_t *d_kp = nullptr, *d_vp = nullptr;
  int* d_pos = nullptr;
  float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr, *d_alpha = nullptr;
  int8_t *d_sg = nullptr, *d_qx = nullptr;
  const size_t pm_n = static_cast<size_t>(M) * G4_SPLITS_GL * G4_NH;
  const int G = (G4_NH * G4_GL_HD) / 512;

  cudaMalloc(&d_q, q16_h.size() * 2);
  cudaMalloc(&d_kp, kp_h.size()); cudaMalloc(&d_vp, vp_h.size());
  cudaMalloc(&d_kps, kps_h.size() * 2); cudaMalloc(&d_vps, vps_h.size() * 2);
  cudaMalloc(&d_ksink, ksink_h.size() * 2); cudaMalloc(&d_vsink, vsink_h.size() * 2);
  cudaMalloc(&d_kring, kring_h.size() * 2); cudaMalloc(&d_vring, vring_h.size() * 2);
  cudaMalloc(&d_pos, sizeof(int));
  cudaMalloc(&d_pm, pm_n * sizeof(float)); cudaMalloc(&d_pl, pm_n * sizeof(float));
  cudaMalloc(&d_pacc, pm_n * G4_GL_HD * sizeof(float));
  cudaMalloc(&d_sg, sg_h.size()); cudaMalloc(&d_qx, static_cast<size_t>(M) * G4_NH * G4_GL_HD);
  cudaMalloc(&d_alpha, static_cast<size_t>(M) * G * sizeof(float));

  cudaMemcpy(d_q, q16_h.data(), q16_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kp, kp_h.data(), kp_h.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_vp, vp_h.data(), vp_h.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_kps, kps_h.data(), kps_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vps, vps_h.data(), vps_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ksink, ksink_h.data(), ksink_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vsink, vsink_h.data(), vsink_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kring, kring_h.data(), kring_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vring, vring_h.data(), vring_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sg, sg_h.data(), sg_h.size(), cudaMemcpyHostToDevice);

  launch_g4_attn_gl(d_q, d_kp, d_kps, d_vp, d_vps, d_ksink, d_vsink, d_kring, d_vring, d_pos, nullptr, M, max_ctx,
                    d_pm, d_pl, d_pacc, d_sg, d_qx, d_alpha, 0, nullptr);
  check(cuda_ok(cudaDeviceSynchronize(), "sync g4_attn_gl"), "sync g4_attn_gl");

  std::vector<float> pm_h(pm_n), pl_h(pm_n), pacc_h(pm_n * G4_GL_HD);
  cudaMemcpy(pm_h.data(), d_pm, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pl_h.data(), d_pl, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pacc_h.data(), d_pacc, pm_n * G4_GL_HD * sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> gpu_out;
  combine_splits_host(pm_h, pl_h, pacc_h, G4_SPLITS_GL, G4_GL_HD, 0, gpu_out);

  double max_err = 0.0;
  for (int hq = 0; hq < G4_NH; ++hq) {
    std::vector<float> ref(G4_GL_HD);
    cpu_attn_ref(q_ref.data() + static_cast<size_t>(hq) * G4_GL_HD, k_ref, v_ref, G4_GL_KVH, G4_GL_HD, hq >> 3,
                 0, pos0, 0, 0, ref.data());
    for (int d = 0; d < G4_GL_HD; ++d) {
      const float g = gpu_out[static_cast<size_t>(hq) * G4_GL_HD + d];
      check(std::isfinite(g), "g4_attn_gl output must be finite");
      max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(ref[d])));
    }
  }
  check(max_err < 3e-3, "g4_attn_gl RotG4 + sink/ring MKKV hydration max_err=" + std::to_string(max_err));

  cudaFree(d_q); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_kps); cudaFree(d_vps);
  cudaFree(d_ksink); cudaFree(d_vsink); cudaFree(d_kring); cudaFree(d_vring);
  cudaFree(d_pos); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc);
  cudaFree(d_sg); cudaFree(d_qx); cudaFree(d_alpha);
}

// End-to-end scope_id=8 ("generic_global") v2 mixed-quant (INT8_G32) wire decode -> FP64 proportional RoPE rebase
// -> RotG4 + exact BF16 sink/ring pack -> real GPU launch_g4_attn_gl vs exact FP64 CPU reference.
void test_scope8_generic_global_rotg4_gpu() {
  const int max_ctx = 64;
  const int pos_offset = 6;
  const int n_page = 12;
  const int pos0 = pos_offset + n_page;
  const int M = 1;
  const int total = pos0 + M;

  // Build scope_id=8 v2 page with 2 global layers (5=INT4_G32, 29=INT8_G32) and verify layer 29 on GPU.
  auto w16 = [](std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
  };
  auto w32 = [](std::vector<uint8_t>& b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
  };
  const uint32_t n_el = static_cast<uint32_t>(n_page) * G4_GL_KVH * G4_GL_HD;
  std::vector<uint8_t> wire;
  wire.insert(wire.end(), {'M', 'K', 'K', 'V'});
  w16(wire, 2u);
  wire.push_back(8u);     // scope_id = 8 (generic_global)
  wire.push_back(0xFFu);  // mixed_v2
  w16(wire, 0u);
  w16(wire, G4_GL_KVH);
  w32(wire, static_cast<uint32_t>(n_page));
  w16(wire, 2u);  // 2 global layers (5 and 29, as on 30L/60L models)
  w16(wire, 0u);

  const uint16_t lids[2] = {5u, 29u};
  const uint8_t qids[2] = {3u, 2u};  // INT4_G32, INT8_G32
  for (int li = 0; li < 2; ++li) {
    const uint8_t qid = qids[li];
    const uint32_t dlen = (qid == 2u) ? n_el : (n_el / 2u);
    const uint32_t slen = (n_el / 32u) * 2u;
    w16(wire, lids[li]);
    w16(wire, G4_GL_HD);
    wire.push_back(qid);
    wire.push_back(32u);
    wire.push_back(0u);
    wire.push_back(0u);
    w32(wire, dlen);
    w32(wire, dlen);
    w32(wire, slen);
    w32(wire, slen);
    for (uint32_t i = 0; i < dlen * 2u; ++i) {
      if (qid == 2u) {
        const int8_t qv = static_cast<int8_t>(((static_cast<int>(i * 7u + li * 13u) % 21) - 10));
        wire.push_back(static_cast<uint8_t>(qv));
      } else {
        const uint8_t lo = static_cast<uint8_t>((i * 5u + 3u) & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>((i * 3u + 7u) & 0x0Fu);
        wire.push_back(static_cast<uint8_t>((hi << 4u) | lo));
      }
    }
    for (uint32_t i = 0; i < slen * 2u; i += 2u) {
      // FP16 scale = 0.03125 (0x2800)
      wire.push_back(0x00u);
      wire.push_back(0x28u);
    }
  }

  StagedMongrelKv staged;
  std::string err;
  check(mongrelkv_stage_wire_for_inject(wire.data(), wire.size(), pos_offset, 0, staged, err),
        "scope_id=8 wire stage: " + err);
  check(staged.mkkv.scope == 8u && staged.mkkv.layers.size() == 2u && staged.mkkv.is_sparse_global_only,
        "scope_id=8 staged metadata mismatch");

  // Decode layer 29 (INT8_G32) per row + apply FP64 proportional RoPE table (delta=pos_offset).
  double ctbl[64], stbl[64];
  check(mongrelkv_build_gemma4_rope_table(pos_offset, 1000000.0, ctbl, stbl, err), "scope_id=8 rope table: " + err);

  std::vector<float> k_ref(static_cast<size_t>(total) * G4_GL_KVH * G4_GL_HD, 0.0f);
  std::vector<float> v_ref(static_cast<size_t>(total) * G4_GL_KVH * G4_GL_HD, 0.0f);
  for (int t = 0; t < total; ++t) {
    for (int hk = 0; hk < G4_GL_KVH; ++hk) {
      const size_t dst_off = (static_cast<size_t>(t) * G4_GL_KVH + hk) * G4_GL_HD;
      if (t >= pos_offset && t < pos_offset + n_page) {
        const size_t row_idx = static_cast<size_t>(t - pos_offset) * G4_GL_KVH + hk;
        check(mongrelkv_dequant_mkkv_row_f32(staged.mkkv.raw_wire_base(), staged.mkkv.layers[1], false, row_idx,
                                             k_ref.data() + dst_off, err),
              "scope_id=8 dequant K: " + err);
        check(mongrelkv_dequant_mkkv_row_f32(staged.mkkv.raw_wire_base(), staged.mkkv.layers[1], true, row_idx,
                                             v_ref.data() + dst_off, err),
              "scope_id=8 dequant V: " + err);
        check(mongrelkv_apply_gemma4_rope_512(k_ref.data() + dst_off, ctbl, stbl, err), "scope_id=8 rope: " + err);
      } else {
        for (int d = 0; d < G4_GL_HD; ++d) {
          k_ref[dst_off + d] = std::sin(0.04f * static_cast<float>(t + 1) + 0.02f * static_cast<float>(d + hk * 11)) * 0.2f;
          v_ref[dst_off + d] = std::cos(0.05f * static_cast<float>(t + 1) + 0.03f * static_cast<float>(d + hk * 7)) * 0.3f;
        }
      }
    }
  }

  std::vector<uint8_t> kp_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 256, 0u);
  std::vector<uint8_t> vp_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 256, 0u);
  std::vector<uint16_t> kps_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 8, 0u);
  std::vector<uint16_t> vps_h(static_cast<size_t>(G4_GL_KVH) * max_ctx * 8, 0u);
  std::vector<uint16_t> ksink_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_SINK_CAP * 512, 0u);
  std::vector<uint16_t> vsink_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_SINK_CAP * 512, 0u);
  std::vector<uint16_t> kring_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_RING_CAP * 512, 0u);
  std::vector<uint16_t> vring_h(static_cast<size_t>(G4_GL_KVH) * G4_ROTG4_RING_CAP * 512, 0u);

  for (int t = 0; t < total; ++t) {
    for (int hk = 0; hk < G4_GL_KVH; ++hk) {
      const size_t src_off = (static_cast<size_t>(t) * G4_GL_KVH + hk) * 512;
      const size_t base = static_cast<size_t>(hk) * max_ctx + t;
      uint16_t kbf[512], vbf[512];
      check(mongrelkv_pack_gemma4_rotg4_512(k_ref.data() + src_off, kp_h.data() + base * 256,
                                            kps_h.data() + base * 8, kbf, err),
            "scope_id=8 pack K: " + err);
      check(mongrelkv_pack_gemma4_rotg4_512(v_ref.data() + src_off, vp_h.data() + base * 256,
                                            vps_h.data() + base * 8, vbf, err),
            "scope_id=8 pack V: " + err);
      if (t < G4_ROTG4_SINK) {
        std::memcpy(ksink_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_SINK_CAP + t) * 512, kbf, 512 * 2);
        std::memcpy(vsink_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_SINK_CAP + t) * 512, vbf, 512 * 2);
      }
      const int rslot = t % G4_ROTG4_RING_CAP;
      std::memcpy(kring_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_RING_CAP + rslot) * 512, kbf, 512 * 2);
      std::memcpy(vring_h.data() + (static_cast<size_t>(hk) * G4_ROTG4_RING_CAP + rslot) * 512, vbf, 512 * 2);
    }
  }

  std::vector<uint16_t> q16_h(static_cast<size_t>(M) * G4_NH * G4_GL_HD);
  std::vector<float> q_ref(q16_h.size());
  for (size_t i = 0; i < q16_h.size(); ++i) {
    const uint16_t qb = yskn::prim::f32_to_bf16_rne(std::sin(0.09f * static_cast<float>(i + 1)) * 0.2f);
    q16_h[i] = qb;
    q_ref[i] = yskn::prim::bf16_to_f32(qb);
  }
  std::vector<int8_t> sg_h(static_cast<size_t>(G4_NH) * G4_GL_HD, 1);

  uint16_t *d_q = nullptr, *d_kps = nullptr, *d_vps = nullptr;
  uint16_t *d_ksink = nullptr, *d_vsink = nullptr, *d_kring = nullptr, *d_vring = nullptr;
  uint8_t *d_kp = nullptr, *d_vp = nullptr;
  int* d_pos = nullptr;
  float *d_pm = nullptr, *d_pl = nullptr, *d_pacc = nullptr, *d_alpha = nullptr;
  int8_t *d_sg = nullptr, *d_qx = nullptr;
  const size_t pm_n = static_cast<size_t>(M) * G4_SPLITS_GL * G4_NH;
  const int G = (G4_NH * G4_GL_HD) / 512;

  cudaMalloc(&d_q, q16_h.size() * 2);
  cudaMalloc(&d_kp, kp_h.size()); cudaMalloc(&d_vp, vp_h.size());
  cudaMalloc(&d_kps, kps_h.size() * 2); cudaMalloc(&d_vps, vps_h.size() * 2);
  cudaMalloc(&d_ksink, ksink_h.size() * 2); cudaMalloc(&d_vsink, vsink_h.size() * 2);
  cudaMalloc(&d_kring, kring_h.size() * 2); cudaMalloc(&d_vring, vring_h.size() * 2);
  cudaMalloc(&d_pos, sizeof(int));
  cudaMalloc(&d_pm, pm_n * sizeof(float)); cudaMalloc(&d_pl, pm_n * sizeof(float));
  cudaMalloc(&d_pacc, pm_n * G4_GL_HD * sizeof(float));
  cudaMalloc(&d_sg, sg_h.size()); cudaMalloc(&d_qx, static_cast<size_t>(M) * G4_NH * G4_GL_HD);
  cudaMalloc(&d_alpha, static_cast<size_t>(M) * G * sizeof(float));

  cudaMemcpy(d_q, q16_h.data(), q16_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kp, kp_h.data(), kp_h.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_vp, vp_h.data(), vp_h.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_kps, kps_h.data(), kps_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vps, vps_h.data(), vps_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ksink, ksink_h.data(), ksink_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vsink, vsink_h.data(), vsink_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kring, kring_h.data(), kring_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vring, vring_h.data(), vring_h.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sg, sg_h.data(), sg_h.size(), cudaMemcpyHostToDevice);

  launch_g4_attn_gl(d_q, d_kp, d_kps, d_vp, d_vps, d_ksink, d_vsink, d_kring, d_vring, d_pos, nullptr, M, max_ctx,
                    d_pm, d_pl, d_pacc, d_sg, d_qx, d_alpha, 0, nullptr);
  check(cuda_ok(cudaDeviceSynchronize(), "sync scope8 g4_attn_gl"), "sync scope8 g4_attn_gl");

  std::vector<float> pm_h(pm_n), pl_h(pm_n), pacc_h(pm_n * G4_GL_HD);
  cudaMemcpy(pm_h.data(), d_pm, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pl_h.data(), d_pl, pm_n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(pacc_h.data(), d_pacc, pm_n * G4_GL_HD * sizeof(float), cudaMemcpyDeviceToHost);

  std::vector<float> gpu_out;
  combine_splits_host(pm_h, pl_h, pacc_h, G4_SPLITS_GL, G4_GL_HD, 0, gpu_out);
  double max_err = 0.0;
  for (int hq = 0; hq < G4_NH; ++hq) {
    std::vector<float> ref(G4_GL_HD);
    cpu_attn_ref(q_ref.data() + static_cast<size_t>(hq) * G4_GL_HD, k_ref, v_ref, G4_GL_KVH, G4_GL_HD, hq >> 3,
                 0, pos0, 0, 0, ref.data());
    for (int d = 0; d < G4_GL_HD; ++d) {
      const float g = gpu_out[static_cast<size_t>(hq) * G4_GL_HD + d];
      check(std::isfinite(g), "scope8 g4_attn_gl output must be finite");
      max_err = std::max(max_err, std::fabs(static_cast<double>(g) - static_cast<double>(ref[d])));
    }
  }
  check(max_err < 3e-3, "scope_id=8 g4_attn_gl max_err=" + std::to_string(max_err));

  cudaFree(d_q); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_kps); cudaFree(d_vps);
  cudaFree(d_ksink); cudaFree(d_vsink); cudaFree(d_kring); cudaFree(d_vring);
  cudaFree(d_pos); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc);
  cudaFree(d_sg); cudaFree(d_qx); cudaFree(d_alpha);
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    std::fprintf(stderr, "test_mongrelkv_gpu: no CUDA device found\n");
    return 1;
  }
  test_swa_skip(0, 12);
  test_swa_skip(6, 18);
  test_swa_skip_cuda_graph_preservation();
  test_global_rotg4_mkkv_rope();
  test_scope8_generic_global_rotg4_gpu();
  if (g_failures > 0) {
    std::fprintf(stderr, "test_mongrelkv_gpu: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mongrelkv_gpu: ALL PASSED on Blackwell SM120 CUDA\n");
  return 0;
}
