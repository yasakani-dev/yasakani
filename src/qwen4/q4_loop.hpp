// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "q4_kernels.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yskn_q4 {

struct Q4LoopPassState {
  float* gdn_conv_st = nullptr;
  float* gdn_S = nullptr;
  uint16_t* k_bf16 = nullptr;
  uint16_t* v_bf16 = nullptr;
  Q4RotG4Layer rotg4{};
  uint8_t* idx_kp_fp8 = nullptr;
  float* idx_kp_sc = nullptr;
  float* idx_tail_k = nullptr;
  int32_t* idx_tail_pos0 = nullptr;
  int32_t* idx_tail_len = nullptr;
};

struct Q4LoopEntryWeights {
  Q4Weight entry_a{};
  Q4Weight entry_b{};
  bool entry_f32 = false;
  float* norm_s_w = nullptr;
  float* norm_a_w = nullptr;
};

struct Q4LoopPassEntryGates {
  float* gs_tanh = nullptr;
  float* gm_eff = nullptr;
};

struct Q4LoopMixerWeights {
  int layer_id = -1;
  Q4Weight mix_a{};
  Q4Weight mix_b{};
  bool w_f32 = false;
  float* norm_w = nullptr;
};

struct Q4LoopPassMixerGates {
  float* gamma_eff = nullptr;
  float* one_plus_dk_eff = nullptr;
};

struct Q4LoopState {
  int passes = 1;
  int core_start = 0;
  int core_end = 0;
  float omega = 0.0f;
  int think_only = 0;         // 0 = all tokens (vllm_looped_qwen38 default); 1 = <think>...</think> only
  int think_start_id = 248068;
  int think_end_id = 248069;
  bool ref_first = false;
  int cd_rms_match = 1;
  bool adapter_on = false;
  bool delta_rms_match = true;
  bool zero_mode = false;
  int rank = 0;
  int max_T = 0;
  int hc = 0;
  int H = 0;
  std::string adapter_path;

  Q4LoopEntryWeights entry{};
  std::vector<Q4LoopPassEntryGates> pass_entry;
  std::vector<Q4LoopMixerWeights> mixers;
  std::vector<int> core_mixer_idx;
  std::vector<std::vector<Q4LoopPassMixerGates>> pass_mixers;

  int n_core_gdn = 0;
  int n_core_qsa = 0;
  std::vector<int> core_gdn_idx;  // [n_core]: 0..n_core_gdn-1 or -1
  std::vector<int> core_qsa_idx;  // [n_core]: 0..n_core_qsa-1 or -1
  std::vector<float*> gdn_S_pools;
  std::vector<float*> gdn_conv_pools;
  std::vector<std::vector<Q4LoopPassState>> states;  // [passes - 1][n_core]

  // Per-pass speculative verify buffers for looped GDN layers (lazily allocated)
  std::vector<float*> ver_gdn_qkvz8;
  std::vector<float*> ver_gdn_q8;
  std::vector<float*> ver_gdn_k8;
  std::vector<float*> ver_gdn_v8;
  std::vector<float*> ver_gdn_b8;
  std::vector<float*> ver_gdn_g8;

  // Scratch buffers (up to max_T rows)
  float* d_prev = nullptr;
  float* d_anchor = nullptr;
  float* d_mprev = nullptr;
  float* d_entry_cat = nullptr;
  float* d_rank = nullptr;
  float* d_delta = nullptr;
  int32_t* d_think_state = nullptr;
  int32_t* d_row_think_mask = nullptr;

  std::vector<void*> allocs;
  size_t vram_bytes = 0;

  Q4LoopState() = default;
  ~Q4LoopState() { release(); }
  Q4LoopState(const Q4LoopState&) = delete;
  Q4LoopState& operator=(const Q4LoopState&) = delete;

  bool active() const noexcept { return passes > 1; }
  void release() noexcept;
};

// Configure and load Looped-Qwen4 state from YSKN_Q4_LOOP_* environment variables.
// `layer_is_qsa[l]` indicates QSA (true) vs GDN (false).
void q4_loop_init_from_env(Q4LoopState& st, const std::vector<bool>& layer_is_qsa,
                           int ple_layer_idx, int max_T, int max_ctx, int hc, int H,
                           bool use_rotg4);

// Lazily allocate per-pass speculative verify GDN pools (called from EngineQwen4::ensure_verify_buffers).
void q4_loop_ensure_verify_buffers(Q4LoopState& st);

// Lazily allocate LoopCD scratch buffers when omega != 0.0f.
void q4_loop_ensure_cd_buffers(Q4LoopState& st);

// Reset recurrent loop caches, <think> state, and QSA cursor states to pos=0.
void q4_loop_reset(Q4LoopState& st, const std::vector<bool>& layer_is_qsa, cudaStream_t stream);

// Apply one HCWorkspaceEntry transition (d_mprev, d_anchor -> h_out).
void q4_launch_loop_workspace_entry(const Q4LoopState& st, int pass_e,
                                    const float* anchor, const float* m_prev, float* h_out,
                                    int T, int hc, int H, float eps, cudaStream_t stream);

// Apply one HCCrossPassMixer transition (h_inout, d_mprev -> h_inout).
void q4_launch_loop_cross_mixer(const Q4LoopState& st, int pass_e, int mixer_idx,
                                 const float* m_prev, float* h_inout,
                                 int T, int hc, int H, float eps, cudaStream_t stream);

// Compute per-row <think> active mask (optionally committing d_think_state when update_state=true).
void q4_launch_loop_think_mask(const int32_t* d_tokens, int T, int start_id, int end_id,
                               int32_t* d_think_state, int32_t* d_row_mask,
                               bool update_state, cudaStream_t stream);

// Commit d_think_state from d_row_mask[min(n_commit, 8) - 1] inside speculative commit graph.
void q4_launch_loop_think_commit(const int32_t* d_row_mask, const int32_t* d_n_commit,
                                 int32_t* d_think_state, cudaStream_t stream);

// Apply per-stream LoopCD-Hidden extrapolation (h_state <- rms_match(h_state + omega * (h_state - h_prev))).
void q4_launch_loop_cd(float* h_state, const float* h_prev, float omega,
                       const int32_t* row_mask, int T, int hc, int H, float eps,
                       bool rms_match, cudaStream_t stream);

}  // namespace yskn_q4
