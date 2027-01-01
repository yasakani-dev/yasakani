// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Host ASan/LSan lifecycle, fault-injection, and ABI v2 test for EngineQwen4 (NO libcudart).
#include "mock_cuda_runtime.hpp"
#include "core/mongrelkv.hpp"
#include "engine_qwen4.hpp"
#include "q4_logit_readout.hpp"
#include "yskn_v2_abi.h"
#include <mongrelkv.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// The lifecycle binary links no CUDA runtime. Its mock device has no VMM driver.
#if CUDART_VERSION >= 12050
extern "C" cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char*, void** entry, unsigned int, unsigned long long, cudaDriverEntryPointQueryResult*) {
#else
extern "C" cudaError_t CUDARTAPI cudaGetDriverEntryPoint(
    const char*, void** entry, unsigned long long, cudaDriverEntryPointQueryResult*) {
#endif
  if (entry) *entry = nullptr;
  return cudaErrorNotSupported;
}

namespace {
using yskn_mock_cuda::Fault;
using yskn_mock_cuda::Kind;
using yskn_mock_cuda::live_count;
using yskn_mock_cuda::require;
using yskn_mock_cuda::reset;
using yskn_mock_cuda::watch_teardown;
using nlohmann::json;

struct Q4Writer {
  json meta;
  json tensors = json::array();
  std::vector<uint8_t> data;

  void add_tensor(const std::string& name, int dtype, const std::vector<int>& shape, size_t nbytes) {
    const uint64_t off = data.size();
    data.resize(data.size() + ((nbytes + 15u) & ~size_t(15u)), 0);
    tensors.push_back({{"name", name}, {"dtype", dtype}, {"shape", shape}, {"offset", off}, {"bytes", nbytes}});
  }

  void write(const std::string& path) {
    const std::string js = json{{"model", meta}, {"tensors", tensors}}.dump();
    const uint32_t ver = 1;
    const uint64_t jlen = js.size();
    const uint64_t data_off = 32 + jlen;
    const uint64_t data_sz = data.size();
    // Adjust tensor offsets to include header size
    json adj = json::array();
    for (auto t : tensors) {
      t["offset"] = t["offset"].get<uint64_t>() + data_off;
      adj.push_back(std::move(t));
    }
    std::string final_js = json{{"model", meta}, {"tensors", adj}}.dump();
    // Pad header json length stably in a second pass if string grew
    while (final_js.size() != jlen) {
      const uint64_t new_off = 32 + final_js.size();
      adj = json::array();
      for (auto t : tensors) {
        t["offset"] = t["offset"].get<uint64_t>() + new_off;
        adj.push_back(std::move(t));
      }
      final_js = json{{"model", meta}, {"tensors", adj}}.dump();
      if (final_js.size() + 32 == new_off) break;
    }
    const uint64_t final_jlen = final_js.size();
    const uint64_t final_off = 32 + final_jlen;
    std::ofstream out(path, std::ios::binary);
    out.write("YQK4", 4);
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&final_jlen), 8);
    out.write(reinterpret_cast<const char*>(&final_off), 8);
    out.write(reinterpret_cast<const char*>(&data_sz), 8);
    out.write(final_js.data(), static_cast<std::streamsize>(final_js.size()));
    if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    require(out.good(), "could not write YQK4 fixture");
  }
};

void write_ple8(const std::string& path) {
  std::array<uint8_t, 512 + 128> buf{};
  std::memcpy(buf.data(), "PLE8", 4);
  uint32_t ver = 1, dim = 128;
  uint64_t total_rows = 1;
  int32_t eos = 0;
  float ws = 1.0f;
  std::memcpy(buf.data() + 4, &ver, 4);
  std::memcpy(buf.data() + 8, &total_rows, 8);
  std::memcpy(buf.data() + 16, &dim, 4);
  std::memcpy(buf.data() + 20, &eos, 4);
  std::memcpy(buf.data() + 24, &ws, 4);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  require(out.good(), "could not write PLE8 fixture");
}

void write_model_dir(const std::filesystem::path& dir, bool use_lnord_head) {
  std::filesystem::create_directories(dir);
  Q4Writer w;
  w.meta = {
      {"hidden_size", 2048},
      {"num_layers", 0},
      {"vocab_size", 128},
      {"hc_count", 4},
      {"hc_lowrank", 256},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000000.0},
      {"ple_layer", -1},
      {"layer_types", json::array()},
  };
  w.add_tensor("embed", yskn_q4::DT_BF16, {128, 2048}, 128u * 2048u * 2u);
  if (use_lnord_head) {
    // Exercises upload_f16_as_tau() RAII cleanup on injected alloc failure.
    w.add_tensor("lnord.lut8_k8", yskn_q4::DT_U8, {4096}, 8192u);
    w.add_tensor("lm_head.lno", yskn_q4::DT_LNORD_K8, {128, 2048}, 128u * 2048u);
    w.add_tensor("lm_head.sc", yskn_q4::DT_F16, {128}, 128u * 2u);
  } else {
    w.add_tensor("lm_head", yskn_q4::DT_BF16, {128, 2048}, 128u * 2048u * 2u);
  }
  w.add_tensor("final_hc.norm", yskn_q4::DT_F32, {4 * 2048}, 4u * 2048u * 4u);
  w.add_tensor("final_hc.down", yskn_q4::DT_BF16, {256, 4 * 2048}, 256u * 4u * 2048u * 2u);
  w.add_tensor("final_hc.up", yskn_q4::DT_BF16, {4, 256}, 4u * 256u * 2u);
  w.write((dir / "model.yq4").string());
  write_ple8((dir / "model.ple8").string());
}

void write_2layer_qwen4_dir(const std::filesystem::path& dir) {
  std::filesystem::create_directories(dir);
  Q4Writer w;
  w.meta = {
      {"hidden_size", 2048},
      {"num_layers", 2},
      {"vocab_size", 128},
      {"hc_count", 4},
      {"hc_lowrank", 256},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 10000000.0},
      {"ple_layer", -1},
      {"layer_types", json::array({0, 1})},  // L0 = GDN, L1 = QSA
  };
  auto add_bf16 = [&](const std::string& name, int r, int c) {
    w.add_tensor(name, yskn_q4::DT_BF16, {r, c}, static_cast<size_t>(r) * static_cast<size_t>(c) * 2u);
  };
  auto add_f32 = [&](const std::string& name, int n) {
    w.add_tensor(name, yskn_q4::DT_F32, {n}, static_cast<size_t>(n) * 4u);
  };
  auto add_u8 = [&](const std::string& name, int n) {
    w.add_tensor(name, yskn_q4::DT_U8, {n}, static_cast<size_t>(n));
  };

  add_bf16("embed", 128, 2048);
  add_bf16("lm_head", 128, 2048);
  add_f32("final_hc.norm", 4 * 2048);
  add_bf16("final_hc.down", 256, 4 * 2048);
  add_bf16("final_hc.up", 4, 256);

  for (int i = 0; i < 2; ++i) {
    const std::string p = "L" + std::to_string(i) + ".";
    add_f32(p + "attn_hc.norm", 16);
    add_bf16(p + "attn_hc.down", 16, 16);
    add_bf16(p + "attn_hc.inj", 16, 16);
    add_bf16(p + "attn_hc.up", 16, 16);
    add_f32(p + "mlp_hc.norm", 16);
    add_bf16(p + "mlp_hc.down", 16, 16);
    add_bf16(p + "mlp_hc.inj", 16, 16);
    add_bf16(p + "mlp_hc.up", 16, 16);
    if (i == 0) {
      add_bf16(p + "gdn.qkvz", 16, 16);
      add_bf16(p + "gdn.ab", 16, 16);
      add_bf16(p + "gdn.out", 16, 16);
      add_f32(p + "gdn.conv1d", 16);
      add_f32(p + "gdn.A_log", 16);
      add_f32(p + "gdn.dt_bias", 16);
      add_f32(p + "gdn.norm", 16);
    } else {
      add_bf16(p + "qsa.qkv_idx", 16, 16);
      add_bf16(p + "qsa.o", 16, 16);
      add_f32(p + "qsa.q_norm", 16);
      add_f32(p + "qsa.k_norm", 16);
      add_f32(p + "qsa.iq_norm", 16);
      add_f32(p + "qsa.ik_norm", 16);
    }
    add_bf16(p + "moe.router", 16, 16);
    add_bf16(p + "sh.gu", 16, 16);
    add_bf16(p + "sh.down", 16, 16);
    add_f32(p + "sh.gate", 16);
    add_u8(p + "moe.w13", 32);
    add_u8(p + "moe.w13_sc", 16);
    add_f32(p + "moe.w13_outer", 4);
    add_u8(p + "moe.w2", 32);
    add_u8(p + "moe.w2_sc", 16);
    add_f32(p + "moe.w2_outer", 4);
  }
  w.write((dir / "model.yq4").string());
  write_ple8((dir / "model.ple8").string());
}

std::vector<uint8_t> build_q4_mhsp_wire(uint32_t n_pos, int32_t tok_seed) {
  std::vector<int32_t> tok_hist(n_pos);
  for (uint32_t i = 0; i < n_pos; ++i) tok_hist[i] = static_cast<int32_t>((tok_seed + i) % 120u);
  uint8_t psha[32] = {};
  mk_sha256(reinterpret_cast<const uint8_t*>(tok_hist.data()), tok_hist.size() * sizeof(int32_t), psha);

  mk_hybrid_envelope_t env{};
  std::memcpy(env.magic, "MHSP", 4u);
  env.version = MK_HYBRID_VERSION_V1;
  env.flags = 0u;
  env.n_pos = n_pos;
  env.tmax = 64u;
  env.recurrent_quant = MK_RECURRENT_FP32;
  std::memset(env.model_fingerprint, 0x11, 32u);
  std::memset(env.tokenizer_fingerprint, 0x22, 32u);
  std::memset(env.adapter_fingerprint, 0x33, 32u);
  std::memcpy(env.prefix_token_sha256, psha, 32u);

  mk_mhsp_header_t hdr{};
  hdr.hidden = 2048u;
  hdr.n_layers = 2u;
  hdr.n_qsa = 1u;
  hdr.n_gdn = 1u;
  hdr.n_kv_heads = 2u;
  hdr.head_dim = 256u;
  hdr.idx_hd = 128u;
  hdr.idx_kpool = 4u;
  hdr.hc = 4u;
  hdr.ple_index = 0u;
  hdr.gdn_nk = 16u;
  hdr.gdn_nv = 32u;
  hdr.gdn_dk = 128u;
  hdr.gdn_dv = 128u;
  hdr.gdn_dconv = 4u;
  hdr.ple_conv_k = 4u;
  hdr.ple_ngram = 3u;  // (4 - 1) * 3 = 9
  hdr.vocab = 128u;
  hdr.kv_type = MK_HYBRID_KV_F16;
  hdr.has_mtp = 0u;
  hdr.enable_thinking = 0u;
  hdr.reserved = 0u;

  std::vector<float> gdn_conv(3u * 8192u, 0.125f);
  std::vector<float> gdn_state(32u * 128u * 128u, 0.0625f);
  const size_t kv_bytes = static_cast<size_t>(n_pos) * 2u * 256u * 2u;
  std::vector<uint8_t> kv_f16(kv_bytes, 0u);  // finite +0.0 FP16
  std::vector<float> idx_ring(64u * 128u, 0.25f);
  const uint32_t n_pool = n_pos / 4u;
  std::vector<float> idx_pooled(static_cast<size_t>(n_pool) * 128u, 0.5f);
  std::vector<float> ple_conv(9u * 8192u, 0.0f);
  std::vector<float> last_h(4u * 2048u, 0.0f);

  mk_mhsp_layer_t layers[2]{};
  layers[0].row.layer_id = 0u;
  layers[0].row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
  layers[0].row.presence = MK_MHSP_PRESENCE_CONV | MK_MHSP_PRESENCE_GDN;
  layers[0].row.pool_stride = 4u;
  layers[0].row.n_pool = n_pool;
  layers[0].gdn_conv_state = gdn_conv.data();
  layers[0].gdn_conv_len = gdn_conv.size();
  layers[0].gdn_state = gdn_state.data();
  layers[0].gdn_state_len = gdn_state.size();

  layers[1].row.layer_id = 1u;
  layers[1].row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
  layers[1].row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
  layers[1].row.pool_stride = 4u;
  layers[1].row.n_pool = n_pool;
  layers[1].k_bytes = kv_f16.data();
  layers[1].v_bytes = kv_f16.data();
  layers[1].kv_bytes_len = kv_f16.size();
  layers[1].indexer_ring = idx_ring.data();
  layers[1].indexer_ring_len = idx_ring.size();
  layers[1].indexer_pooled_keys = idx_pooled.data();
  layers[1].indexer_pooled_len = idx_pooled.size();

  mk_mhsp_page_t page{};
  page.envelope = env;
  page.header = hdr;
  page.layers = layers;
  page.n_layer_rows = 2u;
  page.ple_conv = ple_conv.data();
  page.ple_conv_len = ple_conv.size();
  page.tok_hist = tok_hist.data();
  page.tok_hist_len = tok_hist.size();
  page.last_h_nextn = last_h.data();
  page.last_h_nextn_len = last_h.size();

  uint8_t* raw = nullptr;
  size_t raw_len = 0u;
  const mk_status_t st = mk_mhsp_encode(&page, MK_RECURRENT_FP32, &raw, &raw_len);
  require(st == MK_OK && raw != nullptr && raw_len > 0u, "mk_mhsp_encode failed for Qwen4 test fixture");
  std::vector<uint8_t> out(raw, raw + raw_len);
  mk_free(raw);
  return out;
}

bool try_open(const std::string& yq4, const std::string& ple, int ple_mode,
              std::unique_ptr<yskn_q4::EngineQwen4>& out) {
  try {
    out = std::make_unique<yskn_q4::EngineQwen4>(yq4, ple, 64, true, "", ple_mode);
    return true;
  } catch (const std::exception&) {
    out.reset();
    return false;
  }
}

void test_open_and_faults(const std::filesystem::path& dir) {
  const std::string yq4 = (dir / "model.yq4").string();
  const std::string ple = (dir / "model.ple8").string();

  for (int ple_mode : {1, 3}) {
    reset(0, true);
    std::unique_ptr<yskn_q4::EngineQwen4> eng;
    require(try_open(yq4, ple, ple_mode, eng), "valid mock Qwen4 failed to open");
    const int total_acq = yskn_mock_cuda::acquisition;
    watch_teardown();
    eng.reset();
    reset();

    for (int i = 1; i <= total_acq; ++i) {
      reset(i, true);
      (void)try_open(yq4, ple, ple_mode, eng);
      eng.reset();
      require(yskn_mock_cuda::total_live() == 0, "partial Qwen4 constructor leaked CUDA resources");
    }
    reset();
    std::printf("Qwen4 (ple_mode=%d): %d fault-injected open teardowns passed\n", ple_mode, total_acq);
  }
}

void test_graphs_and_v2_abi(const std::filesystem::path& dir) {
  const std::string yq4 = (dir / "model.yq4").string();
  const std::string ple = (dir / "model.ple8").string();

  reset();
  auto eng = std::make_unique<yskn_q4::EngineQwen4>(yq4, ple, 64, true, "", 3);
  for (auto failure : {Fault::begin, Fault::end, Fault::instantiate}) {
    yskn_mock_cuda::fault = failure;
    bool threw = false;
    try {
      (void)eng->decode_one(1, /*use_graph=*/true, /*update_draft=*/false);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw, "injected graph fault did not throw in Qwen4 decode_one");
    require(live_count(Kind::graph) == 0 && live_count(Kind::exec) == 0, "failed Qwen4 graph retained");
  }
  (void)eng->decode_one(1, /*use_graph=*/true, /*update_draft=*/false);
  require(live_count(Kind::exec) == 1 && yskn_mock_cuda::graph_launches == 1, "Qwen4 decode graph retry failed");
  watch_teardown();
  eng.reset();
  reset();

  // Exercise unified v2 C ABI via auto-registered qwen4_v2_adapter.cpp
  require(yskn_v2_abi_version() == YSKN_V2_ABI_VERSION, "v2 abi version mismatch");
  require(std::strstr(yskn_v2_build_info(), "abi=20000") != nullptr, "v2 build info missing abi=20000");

  // Non-Qwen4 path returns nullptr cleanly
  require(yskn_v2_open("nonexistent_qwen4.yskn", nullptr) == nullptr, "nonexistent model should fail v2 open");

  // Open directory path
  yskn_v2_open_params params{};
  params.struct_size = sizeof(params);
  params.max_ctx = 64;
  params.device = 0;
  yskn_v2_engine* h = yskn_v2_open(dir.string().c_str(), &params);
  require(h != nullptr, "yskn_v2_open(qwen4 dir) failed");
  yskn_v2_info info{};
  info.struct_size = sizeof(info);
  require(yskn_v2_get_info(h, &info) == YSKN_V2_OK, "yskn_v2_get_info failed");
  require(std::strcmp(info.arch, "qwen4") == 0, "arch != qwen4");
  require(info.vocab_size == 128 && info.hidden_size == 2048, "unexpected Qwen4 v2 geometry");
  require((yskn_v2_caps(h) & YSKN_CAP_VERIFY_COMMIT) != 0, "missing YSKN_CAP_VERIFY_COMMIT");
  require(yskn_v2_position(h) == 0, "initial position != 0");
  int32_t ids[2] = {1, 2};
  int32_t am[2] = {};
  require(yskn_v2_cancel(h) == YSKN_V2_OK, "yskn_v2_cancel failed");
  require(yskn_v2_verify(h, ids, nullptr, 2, 1, am, nullptr, nullptr, nullptr) == YSKN_V2_ERR_CANCELLED,
          "cancelled verify should return YSKN_V2_ERR_CANCELLED");
  require(yskn_v2_reset(h) == YSKN_V2_OK, "v2 reset after cancel failed");
  require(yskn_v2_verify(h, ids, nullptr, 2, 1, am, nullptr, nullptr, nullptr) == YSKN_V2_OK, "v2 verify failed");
  require(yskn_v2_position(h) == 0, "verify should not advance position before commit");
  require(yskn_v2_commit(h, 1) == YSKN_V2_OK, "v2 commit failed");
  require(yskn_v2_position(h) == 2, "commit(1) should advance position by 2");

  int32_t sc = 0;
  uint64_t sb = 0;
  require(yskn_v2_steer_info(h, &sc, &sb) == YSKN_V2_OK && sc == 0 && sb == 0, "steer_info mismatch");
  require(yskn_v2_reset(h) == YSKN_V2_OK && yskn_v2_position(h) == 0, "v2 reset failed");
  watch_teardown();
  yskn_v2_close(h);
  reset();

  // Direct YQK4 file path
  h = yskn_v2_open(yq4.c_str(), &params);
  require(h != nullptr, "yskn_v2_open(direct YQK4) failed");
  watch_teardown();
  yskn_v2_close(h);
  reset();
  std::puts("Qwen4: graph capture faults, 2-phase verify/commit, and v2 C ABI passed");
}

void test_mongrelkv_cache_and_f2_rollback(const std::filesystem::path& dir2) {
  const std::string yq4 = (dir2 / "model.yq4").string();
  const std::string ple = (dir2 / "model.ple8").string();

  reset();
  auto eng = std::make_unique<yskn_q4::EngineQwen4>(yq4, ple, 64, true, "", 3);
  const auto mhsp_a = build_q4_mhsp_wire(/*n_pos=*/8u, /*tok_seed=*/1);
  const auto mhsp_b = build_q4_mhsp_wire(/*n_pos=*/8u, /*tok_seed=*/9);

  // 1. First MHSP wire injection (miss -> pinned staging H2D + GPU cache store, ZERO cudaDeviceSynchronize).
  yskn_mock_cuda::clear_transfer_stats();
  yskn_mock_cuda::record_ops = true;
  int32_t n1 = 0;
  eng->inject_mongrel_kv_wire(mhsp_a.data(), mhsp_a.size(), 0, 0, &n1);
  require(n1 == 8 && eng->position() == 8, "Qwen4 MHSP injection #1 failed");
  require(yskn_mock_cuda::device_sync_count == 0, "Qwen4 MHSP injection must NOT call cudaDeviceSynchronize");
  const int phase2_copies = yskn_mock_cuda::memcpy_async_count;
  require(phase2_copies >= 4, "expected multiple Phase-2 cudaMemcpyAsync calls in Qwen4 MHSP");

  // 2. Second identical MHSP wire injection hits GPU hydrated cache: ZERO H2D, pure D2D, ZERO device sync!
  eng->reset();
  yskn_mock_cuda::clear_transfer_stats();
  int32_t n2 = 0;
  eng->inject_mongrel_kv_wire(mhsp_a.data(), mhsp_a.size(), 0, 0, &n2);
  require(n2 == 8 && eng->position() == 8, "Qwen4 MHSP cached injection #2 failed");
  require(yskn_mock_cuda::device_sync_count == 0, "Qwen4 cached MHSP injection must NOT call cudaDeviceSynchronize");
  require(yskn_mock_cuda::h2d_memcpy_count == 0 && yskn_mock_cuda::d2d_memcpy_count > 0,
          "Qwen4 GPU hydrated cache hit must use pure D2D copies with zero H2D");

  // 3. F2 Mid-injection rollback sweep across Phase-2 cudaMemcpyAsync failures on uncached mhsp_b.
  for (int fail_step = 1; fail_step <= phase2_copies; ++fail_step) {
    eng->reset();
    yskn_mock_cuda::clear_transfer_stats();
    yskn_mock_cuda::fail_memcpy_async_at = fail_step;
    bool threw = false;
    try {
      int32_t n_fail = 0;
      eng->inject_mongrel_kv_wire(mhsp_b.data(), mhsp_b.size(), 0, 0, &n_fail);
    } catch (const std::exception&) {
      threw = true;
    }
    yskn_mock_cuda::fail_memcpy_async_at = 0;
    require(threw, "Qwen4 F2 fault injection step did not throw");
    require(eng->position() == 0, "Qwen4 F2 rollback must reset position to 0");
    if (fail_step > 1) {
      require(yskn_mock_cuda::memset_async_count > 0 && yskn_mock_cuda::memset_async_bytes > 0,
              "Qwen4 F2 rollback must scrub previously written GPU spans with cudaMemsetAsync");
    }
  }

  // Subsequent healthy injection succeeds cleanly and teardown leaks zero GPU/pinned resources.
  yskn_mock_cuda::clear_transfer_stats();
  int32_t n_ok = 0;
  eng->inject_mongrel_kv_wire(mhsp_b.data(), mhsp_b.size(), 0, 0, &n_ok);
  require(n_ok == 8 && eng->position() == 8, "Qwen4 healthy injection after F2 rollback failed");

  yskn_mock_cuda::record_ops = false;
  watch_teardown();
  eng.reset();
  reset();
  std::puts("Qwen4: MHSP GPU hydrated cache hit, zero device sync, and F2 mid-injection rollback/scrub passed");
}

}  // namespace

// No-op stubs for Qwen4 CUDA kernel / subsystem TUs (ZERO .cu files / ZERO libcudart).
namespace yskn_q4 {
void q4_set_pdl_mask(int) {}
int q4_get_pdl_mask() { return 0; }
void launch_q4_f16_to_tau(const uint16_t*, float, float*, size_t, cudaStream_t) {}
void launch_q4_embed_broadcast(const Q4Weight&, const int32_t*, float*, int, cudaStream_t) {}
void launch_q4_embed_inject_vision(float*, const uint16_t*, const int32_t*, int, int, cudaStream_t) {}
void launch_q4_hc_norm(float const*, float const*, float*, __half*, int*, float*, int, int, int, float, cudaStream_t, uint16_t const*, float*, bool, float*) {}
void launch_q4_hc_up_mix_mean(yskn_q4::Q4Weight const&, float const*, float const*, __half const*, float*, __half*, int, cudaStream_t, int*, float*) {}
void launch_q4_hc_up_mix_mean_mxfp8(uint8_t const*, uint8_t const*, float const*, float const*, float*, __half*, int, cudaStream_t) {}
void launch_q4_hc_combine_norm(float*, float const*, float const*, float const*, float*, __half*, int*, float*, int, int, int, float, cudaStream_t, float const*, uint16_t const*, float*, bool, float*, float const*, float const*) {}
void launch_q4_hc_down_inj_act(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const*, float const*, __half const*, int const*, float const*, float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_down_inj_mxfp8(uint8_t const*, uint8_t const*, uint16_t const*, float const*, float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_post_down_inj(float*, __half*, float*, int, cudaStream_t) {}
void launch_q4_hc_post_up_mix(float const*, float const*, float*, __half*, int, cudaStream_t) {}
void launch_q4_hc_pre_prefill(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const*, yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, __half*, float*, float*, __half*, float*, int, cudaStream_t, int*, float*, float const*, bool, bool) {}
void launch_q4_argmax(const float*, int, float*, int32_t*, int32_t*, cudaStream_t) {}
void launch_q4_argmax_batch(const float*, int, int, float*, int32_t*, int32_t*, cudaStream_t) {}
cudaError_t launch_q4_gather_logits(const float*, const int32_t*, int, float*, cudaStream_t) { return cudaSuccess; }
cudaError_t launch_q4_topk_logits(const float*, int, int, LogitTile*, int32_t*, float*, cudaStream_t) { return cudaSuccess; }
void launch_q4_ple_hash_gather(yskn_q4::PleGpuMeta const&, int const*, int*, float*, __half*, int, cudaStream_t, bool) {}
void launch_q4_ple_gate_conv(float*, float const*, float const*, float const*, float const*, float const*, float const*, float*, float*, float*, int, float, cudaStream_t, bool) {}
void launch_q4_ple_commit_all(float*, const float*, const int32_t*, int32_t*, const int32_t*, cudaStream_t) {}
void launch_q4_gdn_conv_l2_ab(float const*, float const*, float const*, float*, float const*, float const*, float*, float*, float*, float*, float*, int, cudaStream_t, bool, float*) {}
void launch_q4_gdn_qkvz_ab(yskn_q4::Q4Weight const&, yskn_q4::Q4Weight const&, float const*, __half const*, float*, float*, int, cudaStream_t) {}
void launch_q4_gdn_state(float const*, float const*, float const*, float const*, float const*, float*, float*, int, cudaStream_t, bool) {}
void launch_q4_gdn_norm_gate(float const*, float const*, float const*, float*, __half*, int, float, cudaStream_t) {}
void launch_q4_gdn_norm_gate_lnord_rot(float const*, float const*, float const*, int8_t const*, int8_t*, float*, int, float, cudaStream_t) {}
void launch_q4_gdn_norm_gate_q8(float const*, float const*, float const*, int*, float*, int, float, cudaStream_t) {}
void launch_q4_gdn_prefill_chunk64(float const*, float const*, float const*, float*, float const*, float const*, float*, float*, float*, float*, float*, float*, float*, float*, int, yskn_q4::Q4GdnChunkHandle const&) {}
void launch_q4_gdn_commit_all(const float*, const float*, const float*, const float*, const float*, float*, const int32_t*, int, cudaStream_t, int) {}
void launch_q4_gdn_conv_commit_all(const float*, float*, const int32_t*, int, cudaStream_t) {}
void launch_q4_qsa_prep(float const*, float const*, float const*, float const*, float const*, int const*, int, int, float, float, float*, float*, float*, uint16_t*, uint16_t*, yskn_q4::Q4RotG4Layer, uint8_t*, float*, float*, int*, int*, cudaStream_t, float*, int*, int const*, int, float const*, yskn_q4::Q4QsaPrefillView) {}
void launch_q4_qsa_concat_qkv_idx(float const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_qsa_index_select(float const*, uint8_t const*, float const*, int const*, int, int, int*, float*, cudaStream_t, int) {}
void launch_q4_qsa_pointer(float const*, uint16_t const*, yskn_q4::Q4RotG4Layer, int, int, int, int, int, float*, cudaStream_t) {}
void launch_q4_qsa_attn(float const*, float const*, uint16_t const*, uint16_t const*, yskn_q4::Q4RotG4Layer, int const*, int const*, int, int, float*, float*, float*, float*, __half*, cudaStream_t, uint16_t*, uint16_t*, int, uint32_t*, bool, yskn_q4::Q4QsaRingSnapshot, yskn_q4::Q4QsaPrefillView) {}
void launch_q4_qsa_rotg4_snap_all(yskn_q4::Q4QsaVerifyMeta const*, int const*, int, cudaStream_t, int) {}
void launch_q4_qsa_restore_all(const Q4QsaVerifyMeta*, const int32_t*, const int32_t*, int, cudaStream_t, int) {}
void launch_q4_moe_router_route(yskn_q4::Q4Weight const&, float const*, float const*, float*, uint32_t*, float*, float*, int, int, int, int, cudaStream_t, int8_t const*, int8_t*, float*, int*, int*, int*, int*, uint32_t*) {}
void launch_q4_moe_lnord_fused9(float const*, uint32_t const*, float const*, yskn_q4::Q4MoeLnordWeights const&, yskn_q4::Q4MoeLnordShared const*, yskn_q4::Q4MoeLnordHcDesc const*, float*, int, int, bool, yskn_q4::Q4MoeLnordWorkspace&, cudaStream_t, bool) {}
void launch_q4_moe_nvfp4_fused9(__half const*, uint32_t const*, float const*, float const*, uint8_t const*, uint8_t const*, float const*, uint8_t const*, uint8_t const*, float const*, yskn_q4::Q4Weight const*, yskn_q4::Q4Weight const*, __half*, float*, int, int, int, int, cudaStream_t) {}
void launch_q4_moe_nvfp4_turbo(float const*, uint32_t const*, float const*, uint8_t const*, uint8_t const*, float const*, uint8_t const*, uint8_t const*, float const*, float*, int, int, int, int, yskn_q4::Q4MoeTurboWorkspace&, cudaStream_t, int, yskn_q4::Q4MoeForcePath) {}
void launch_q4_xcache_resolve_fill(yskn_q4::Q4XCache const&, int, uint32_t const*, cudaStream_t) {}
void launch_q4_linear(yskn_q4::Q4Weight const&, float const*, __half const*, float*, int, cudaStream_t, bool) {}
void launch_q4_quant_q8_prefill(float const*, int*, float*, int, int, cudaStream_t) {}
void launch_q4_linear_q8_prepped(yskn_q4::Q4Weight const&, int const*, float const*, float*, int, cudaStream_t, bool) {}
void launch_q4_linear_tc_m8(yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, int, cudaStream_t, bool) {}
void launch_q4_linear_tc_m8_q8_sk2(yskn_q4::Q4Weight const&, int const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lm_head_tc_m8_argmax(yskn_q4::Q4Weight const&, float const*, __half const*, int const*, float const*, float*, float*, int*, int*, int, cudaStream_t) {}
void launch_q4_lnord_dense_linear(uint4 const*, uint16_t const*, float const*, int8_t const*, int8_t const*, int, float const*, float*, int, int, int, int8_t*, float*, bool, cudaStream_t) {}
void launch_q4_lnord_dense_linear_prepped(uint4 const*, uint16_t const*, float const*, int8_t const*, int, int8_t const*, float const*, float*, int, int, int, bool, cudaStream_t) {}
void launch_q4_lnord_rot_out_gdn_ab(float*, int8_t const*, uint16_t const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lnord_rot_out_hc_combine_norm(float const*, int8_t const*, float*, float const*, float const*, float*, __half*, int*, float*, int, float, cudaStream_t) {}
void launch_q4_lnord_rot_out_inplace(float*, int8_t const*, int, int, cudaStream_t) {}
void launch_q4_lnord_sh_down_rotout_gate_add(float const*, int8_t const*, float const*, float*, int, cudaStream_t) {}
void launch_q4_lnord_sh_gu_swiglu_rotin(float const*, int8_t const*, int8_t const*, int8_t*, float*, int, cudaStream_t) {}
void launch_q4_shared_swiglu(float const*, float*, __half*, int, int, bool, cudaStream_t) {}
void launch_q4_shared_swiglu_q8(float const*, int*, float*, int, int, bool, cudaStream_t) {}
void launch_q4_shared_gate_add(float const*, float const*, float const*, float const*, float*, int, int, cudaStream_t) {}
void launch_q4_loop_think_mask(int const*, int, bool, int, int, int*, int*, cudaStream_t) {}
void launch_q4_loop_think_commit(int const*, int const*, int*, cudaStream_t) {}
void launch_q4_loop_workspace_entry(const float*, const float*, const Q4LoopWorkspaceEntry&, int, bool, bool, float, float*, float*, float*, float*, float*, const Q4LoopHcNextNormDesc*, int, cudaStream_t) {}
void launch_q4_loop_cross_mixer(float*, const float*, const Q4LoopCrossMixer&, int, bool, float, float*, float*, const Q4LoopHcNextNormDesc*, int, cudaStream_t) {}
void launch_q4_loop_cd_hidden(float*, const float*, float, bool, bool, float, float, const int32_t*, int, cudaStream_t) {}
void q4_loop_load(Q4LoopState&, const Q4LoopLoadOptions&, int, bool) {}
void q4_loop_ensure_cd_buffers(Q4LoopState&) {}
void q4_loop_reset_state(Q4LoopState&, cudaStream_t) {}
void Q4LoopState::free_all() noexcept {}

cudaError_t q4_h2d_staged(void* dst, const void* src, size_t bytes, cudaStream_t st) {
  return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
}

cudaError_t Q4DenseTurboWorkspace::allocate(int) { return cudaSuccess; }
void Q4DenseTurboWorkspace::free_all() {}
cudaError_t Q4MoeTurboWorkspace::allocate(int, int, int, int) { return cudaSuccess; }
void Q4MoeTurboWorkspace::free_all() {}
cudaError_t Q4MoeLnordWorkspace::allocate(int, int, int) { return cudaSuccess; }
void Q4MoeLnordWorkspace::free_all() {}

Q4GdnChunkHandle* q4_gdn_chunk_create(int, cudaStream_t) { return nullptr; }
Q4GdnChunkHandle* q4_gdn_chunk_try_create_fallback(cudaStream_t) { return nullptr; }
void q4_gdn_chunk_destroy(Q4GdnChunkHandle*) {}

cudaError_t q4_dense_quant_q8(float const*, int*, float*, int, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_lnord(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_lnord_ext(yskn_q4::Q4LnordDenseWeightView const&, int8_t const*, float const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_nvfp4(yskn_q4::Q4Nvfp4WeightView const&, __half const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_gemv_q8(yskn_q4::Q4Q8WeightView const&, int const*, float const*, float*, int, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_dense_out_hc_lnord(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, yskn_q4::Q4HcCombineNormDesc const&, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_mxfp8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Mxfp8WeightView const&, uint16_t const*, yskn_q4::Q4Mxfp8WeightView const&, float const*, __half const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_nvfp4(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Nvfp4WeightView const&, uint16_t const*, yskn_q4::Q4Nvfp4WeightView const&, float const*, __half const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_hc_pre_q8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Q8WeightView const&, uint16_t const*, yskn_q4::Q4Q8WeightView const&, float const*, int const*, float const*, float*, __half*, float*, int, bool, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_nvfp4(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Nvfp4WeightView const&, __half const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_q8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4Q8WeightView const&, float const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_lnord_k8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, int*, float*, float*, bool, cudaStream_t) { return cudaSuccess; }
cudaError_t q4_lm_head_argmax_lnord_k8_m8(yskn_q4::Q4DenseTurboWorkspace&, yskn_q4::Q4LnordDenseWeightView const&, float const*, float*, float*, int*, int*, int, cudaStream_t) { return cudaSuccess; }

Q4DFlash2::~Q4DFlash2() { release_all(); }
void Q4DFlash2::init(const std::string&, const DFlashWeight&, cudaStream_t, int) {}
void Q4DFlash2::reset() {}
int Q4DFlash2::tap_slot(int) const { return -1; }
void Q4DFlash2::capture_tap(int, const float*, int, int) {}
void Q4DFlash2::capture_tap_1stream(int, const float*, int, int) {}
void Q4DFlash2::commit_kv(int, int, bool) {}
void Q4DFlash2::record_commit_kv_dyn(const int32_t*, const int32_t*, cudaStream_t) {}
void Q4DFlash2::set_int_async(int32_t*, int32_t, cudaStream_t) {}
void Q4DFlash2::set_two_ints_async(int32_t*, int32_t, int32_t*, int32_t, cudaStream_t) {}
void Q4DFlash2::set_verify_ids8_pos_async(int32_t*, const int32_t[8], int32_t*, int32_t, cudaStream_t) {}
void Q4DFlash2::draft_block(int32_t, int, int32_t[7], const DFlashWeight&, bool) {}
void Q4DFlash2::draft_block_async(const int32_t*, const int32_t*, int32_t*, const DFlashWeight&, bool) {}
void Q4DFlash2::draft_backbone_async(int32_t, int, bool) {}
void Q4DFlash2::destroy_graphs() {}
void Q4DFlash2::release_all() {}

void Q4SteerEngine::clear() noexcept { entries_.clear(); any_active_ = false; total_vram_bytes_ = 0; }
void Q4SteerEngine::add_spec(const std::string&, int, int, cudaStream_t) {}
void Q4SteerEngine::apply_attn(int, float*, int, cudaStream_t) const {}
void Q4SteerEngine::apply_ffn(int, float*, int, cudaStream_t) const {}
void Q4SteerEngine::stats(uint64_t* f, uint64_t* t, cudaStream_t) const { if (f) *f = 0; if (t) *t = 0; }
void Q4SteerEngine::reset_stats(cudaStream_t) {}

struct Qwen4VisionEngine::Impl {};
Qwen4VisionEngine::Qwen4VisionEngine() = default;
Qwen4VisionEngine::~Qwen4VisionEngine() { unload(); }
bool Qwen4VisionEngine::load(const std::string&, int, cudaStream_t, std::string*) { return false; }
void Qwen4VisionEngine::unload() {}
bool Qwen4VisionEngine::is_loaded() const { return false; }
std::string Qwen4VisionEngine::mode() const { return ""; }
size_t Qwen4VisionEngine::weight_bytes() const { return 0; }
size_t Qwen4VisionEngine::scratch_bytes() const { return 0; }
bool Qwen4VisionEngine::encode_image(const float*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
bool Qwen4VisionEngine::encode_image_bf16(const uint16_t*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
bool Qwen4VisionEngine::encode_rgb_u8(const uint8_t*, int, int, int, uint16_t*, bool, cudaStream_t, std::string*) { return false; }
}  // namespace yskn_q4

int main() {
  yskn_mock_cuda::error_cb = yskn_v2_last_error;
  // EngineQwen4 intentionally catches pinned PLE cudaHostAlloc OOM and falls back to NVMe mmap.
  yskn_mock_cuda::fail_drains = false;
  const auto build_dir = std::filesystem::current_path();
  const auto fixture_dir = yskn_mock_cuda::make_temp_dir("qwen4-fixtures");
  const auto dir_bf16 = fixture_dir / "q4_bf16";
  const auto dir_lno = fixture_dir / "q4_lnord";
  const auto dir_2l = fixture_dir / "q4_2layer";
  write_model_dir(dir_bf16, /*use_lnord_head=*/false);
  write_model_dir(dir_lno, /*use_lnord_head=*/true);
  write_2layer_qwen4_dir(dir_2l);

  test_open_and_faults(dir_bf16);
  test_open_and_faults(dir_lno);
  test_graphs_and_v2_abi(dir_bf16);
  test_mongrelkv_cache_and_f2_rollback(dir_2l);

  std::filesystem::current_path(build_dir);
  std::filesystem::remove_all(fixture_dir);
  std::puts("EngineQwen4 failed open, upload_f16_as_tau RAII, graph capture, and v2 ABI passed");
}
