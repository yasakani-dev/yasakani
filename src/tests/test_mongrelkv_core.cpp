// SPDX-License-Identifier: Apache-2.0
// CPU unit, conformance, RoPE, security, and native YASAKANI RotG4/GDN/PLE/FP8-indexer parity tests.
#include "core/mongrelkv.hpp"
#include "kv/rotg4_codec.cuh"
#include "prim/bf16_math.cuh"
#include "prim/fwht.cuh"

#include <mongrelkv.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace yskn::core;

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
  ++g_failures;
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + (msg));     \
  } while (0)

std::string to_hex_lower(const uint8_t* p, size_t n) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(n * 2, '\0');
  for (size_t i = 0; i < n; ++i) {
    out[i * 2] = kHex[p[i] >> 4];
    out[i * 2 + 1] = kHex[p[i] & 0xF];
  }
  return out;
}

std::string sha256_hex(const void* data, size_t len) {
  uint8_t dig[32] = {};
  mk_sha256(static_cast<const uint8_t*>(data), len, dig);
  return to_hex_lower(dig, 32);
}

bool read_all_bytes(const fs::path& p, std::vector<uint8_t>& out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const auto sz = f.tellg();
  if (sz < 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(sz));
  if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
  return f.good() || f.eof();
}

void write_all_bytes(const fs::path& p, const void* data, size_t len) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
  CHECK(f.good(), "write_all_bytes failed: " + p.string());
}

void write_text(const fs::path& p, const std::string& text) {
  write_all_bytes(p, text.data(), text.size());
}

std::string b64_encode(const std::vector<uint8_t>& in) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((in.size() + 2) / 3) * 4);
  for (size_t i = 0; i < in.size(); i += 3) {
    uint32_t v = static_cast<uint32_t>(in[i]) << 16;
    if (i + 1 < in.size()) v |= static_cast<uint32_t>(in[i + 1]) << 8;
    if (i + 2 < in.size()) v |= static_cast<uint32_t>(in[i + 2]);
    out.push_back(kTab[(v >> 18) & 0x3F]);
    out.push_back(kTab[(v >> 12) & 0x3F]);
    out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
    out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
  }
  return out;
}

fs::path find_conformance_dir() {
  if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR")) {
    if (env[0] != '\0' && fs::is_directory(env)) return fs::path(env);
  }
  if (const char* env = std::getenv("MONGRELKV_DIR")) {
    fs::path p = fs::path(env) / "conformance";
    if (fs::is_directory(p)) return p;
  }
  const fs::path candidates[] = {
      fs::current_path().parent_path() / "mongrelkv" / "conformance",
      fs::current_path().parent_path().parent_path() / "mongrelkv" / "conformance",
  };
  for (const fs::path& c : candidates) {
    if (fs::is_directory(c)) return c;
  }
  return {};
}

// Reference inverse 256-dim FWHT + sign un-flip matching yskn::kv::RotG4Gemma4 / RotG4Qwen4.
template <typename SignPolicy>
void inv_rotate_256(float x[256]) {
  yskn::prim::fwht_host<256>(x);
  for (int d = 0; d < 256; ++d) x[d] *= SignPolicy::sign(d);
}

void test_native_packers_and_transposes() {
  std::string err;

  // 1. Gemma 4 512-dim RotG4 + exact un-rotated BF16 sidecar parity
  {
    float src[512];
    for (int d = 0; d < 512; ++d) src[d] = std::sin(0.09f * static_cast<float>(d + 1)) * 1.4f;
    uint8_t pay[256] = {};
    uint16_t scl[8] = {};
    uint16_t bf[512] = {};
    CHECK(mongrelkv_pack_gemma4_rotg4_512(src, pay, scl, bf, err), "gemma4 rotg4 pack: " + err);

    for (int d = 0; d < 512; ++d) {
      const float back = yskn::prim::bf16_to_f32(bf[d]);
      CHECK(std::fabs(back - src[d]) <= 1.2e-2f, "gemma4 exact un-rotated BF16 sink/ring mismatch");
    }
    double mse = 0.0, ref_e = 0.0;
    for (int half = 0; half < 2; ++half) {
      uint64_t hdr = 0;
      std::memcpy(&hdr, scl + half * 4, sizeof(hdr));
      float dec[256] = {};
      yskn::kv::RotG4Gemma4::decode_row_host(pay + half * 128, hdr, dec);
      inv_rotate_256<yskn::kv::LegacySignHash>(dec);
      for (int d = 0; d < 256; ++d) {
        const double diff = static_cast<double>(dec[d]) - static_cast<double>(src[half * 256 + d]);
        mse += diff * diff;
        ref_e += static_cast<double>(src[half * 256 + d]) * static_cast<double>(src[half * 256 + d]);
      }
    }
    const double rel_l2 = std::sqrt(mse / ref_e);
    CHECK(rel_l2 < 0.14, "gemma4 rotg4 roundtrip rel L2 too high: " + std::to_string(rel_l2));

    // Non-finite input must fail closed
    src[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!mongrelkv_pack_gemma4_rotg4_512(src, pay, scl, bf, err), "gemma4 rotg4 must reject NaN");
  }

  // 2. Qwen4 256-dim RotG4 + exact FWHT-rotated BF16 sidecar parity + BF16 mode
  {
    float src[256];
    for (int d = 0; d < 256; ++d) src[d] = std::cos(0.13f * static_cast<float>(d + 1)) * 1.2f;
    uint8_t pay[128] = {};
    uint64_t scl = 0;
    uint16_t rot_bf[256] = {};
    CHECK(mongrelkv_pack_qwen4_rotg4_256(src, pay, scl, rot_bf, err), "qwen4 rotg4 pack: " + err);

    // Un-rotate rot_bf and verify near-exact BF16 recovery of src!
    float rot_back[256];
    for (int d = 0; d < 256; ++d) rot_back[d] = yskn::prim::bf16_to_f32(rot_bf[d]);
    inv_rotate_256<yskn::kv::Qwen4SignHash>(rot_back);
    double max_bf_err = 0.0;
    for (int d = 0; d < 256; ++d) {
      max_bf_err = std::max(max_bf_err, std::fabs(static_cast<double>(rot_back[d]) - static_cast<double>(src[d])));
    }
    CHECK(max_bf_err < 2.5e-2, "qwen4 rotated BF16 sidecar inv-FWHT error too high: " + std::to_string(max_bf_err));

    // Decode 4-bit RotG4 payload via RotG4Qwen4::decode_row_host and inv-rotate
    float dec[256] = {};
    yskn::kv::RotG4Qwen4::decode_row_host(pay, scl, dec);
    inv_rotate_256<yskn::kv::Qwen4SignHash>(dec);
    double mse = 0.0, ref_e = 0.0;
    for (int d = 0; d < 256; ++d) {
      const double diff = static_cast<double>(dec[d]) - static_cast<double>(src[d]);
      mse += diff * diff;
      ref_e += static_cast<double>(src[d]) * static_cast<double>(src[d]);
    }
    CHECK(std::sqrt(mse / ref_e) < 0.16, "qwen4 rotg4 roundtrip rel L2 too high");

    uint16_t plain_bf[256] = {};
    CHECK(mongrelkv_pack_qwen4_bf16_256(src, plain_bf, err), "qwen4 bf16 pack: " + err);
    for (int d = 0; d < 256; ++d) {
      CHECK(std::fabs(yskn::prim::bf16_to_f32(plain_bf[d]) - src[d]) < 1.5e-2f, "qwen4 bf16 value mismatch");
    }
  }

  // 3. Qwen4 FP8-E4M3 indexer row packer + circular 64-entry ring tail sum extraction
  {
    float idx_row[128];
    for (int d = 0; d < 128; ++d) idx_row[d] = std::sin(0.17f * static_cast<float>(d + 1)) * 3.0f;
    uint8_t fp8[128] = {};
    float sc = 0.0f;
    CHECK(mongrelkv_pack_qwen4_idx_fp8_128(idx_row, fp8, sc, err), "qwen4 idx fp8 pack: " + err);
    CHECK(sc > 0.0f && std::isfinite(sc), "qwen4 idx fp8 scale finite positive");
    for (int d = 0; d < 128; ++d) CHECK((fp8[d] & 0x7Fu) != 0x7Fu, "qwen4 idx fp8 must not emit NaN");

    // Circular 64-entry wrap test: n_pos = 67, pool_stride = 4 -> rem = 3, positions 64, 65, 66 -> ring slots 0, 1, 2!
    constexpr uint32_t kHd = 8;
    std::vector<float> ring(64u * kHd, 0.0f);
    for (uint32_t s = 0; s < 64u; ++s) {
      for (uint32_t d = 0; d < kHd; ++d) ring[s * kHd + d] = static_cast<float>(s + 1u) * 10.0f + static_cast<float>(d);
    }
    std::vector<float> tail_k;
    int32_t tail_pos0 = -1, tail_len = -1;
    CHECK(mongrelkv_extract_qwen4_idx_tail(ring, 67u, 4u, kHd, tail_k, tail_pos0, tail_len, err),
          "qwen4 idx tail wrap: " + err);
    CHECK(tail_pos0 == 64 && tail_len == 3, "qwen4 idx tail pos0/len wrap");
    for (uint32_t d = 0; d < kHd; ++d) {
      const float expect = (10.0f + d) + (20.0f + d) + (30.0f + d);  // ring slots 0, 1, 2
      CHECK(std::fabs(tail_k[d] - expect) < 1e-6f, "qwen4 idx tail running sum wrap mismatch");
    }
    // Exact multiple n_pos = 64 -> rem = 0, tail_k all zeros
    CHECK(mongrelkv_extract_qwen4_idx_tail(ring, 64u, 4u, kHd, tail_k, tail_pos0, tail_len, err),
          "qwen4 idx tail exact multiple: " + err);
    CHECK(tail_pos0 == 64 && tail_len == 0, "qwen4 idx tail exact multiple pos0/len");
    for (float v : tail_k) CHECK(v == 0.0f, "qwen4 idx tail exact multiple must be zero");
  }

  // 4. Qwen4 GDN [NV,DV,DK]->[NV,DK,DV], GDN conv [3,C]->[C,3], PLE conv [9,C]->[C,9]
  {
    const size_t nv = 3, dv = 4, dk = 5;
    std::vector<float> src(nv * dv * dk), dst(nv * dk * dv);
    for (size_t h = 0; h < nv; ++h)
      for (size_t j = 0; j < dv; ++j)
        for (size_t i = 0; i < dk; ++i)
          src[(h * dv + j) * dk + i] = static_cast<float>(h * 1000 + j * 100 + i);
    CHECK(mongrelkv_mhsp_gdn_state_to_qwen4(src.data(), nv, dv, dk, dst.data(), err), "gdn state transpose: " + err);
    for (size_t h = 0; h < nv; ++h)
      for (size_t i = 0; i < dk; ++i)
        for (size_t j = 0; j < dv; ++j)
          CHECK(dst[(h * dk + i) * dv + j] == static_cast<float>(h * 1000 + j * 100 + i), "gdn state element mismatch");

    const size_t k_rows = 3, ch = 16;
    std::vector<float> csrc(k_rows * ch), cdst(ch * k_rows);
    for (size_t r = 0; r < k_rows; ++r)
      for (size_t c = 0; c < ch; ++c) csrc[r * ch + c] = static_cast<float>(r * 100 + c);
    CHECK(mongrelkv_mhsp_gdn_conv_to_qwen4(csrc.data(), k_rows, ch, cdst.data(), err), "gdn conv transpose: " + err);
    for (size_t c = 0; c < ch; ++c)
      for (size_t r = 0; r < k_rows; ++r)
        CHECK(cdst[c * k_rows + r] == static_cast<float>(r * 100 + c), "gdn conv element mismatch");

    const size_t prows = 9, pch = 12;
    std::vector<float> psrc(prows * pch), pdst(pch * prows);
    for (size_t r = 0; r < prows; ++r)
      for (size_t c = 0; c < pch; ++c) psrc[r * pch + c] = static_cast<float>(r * 100 + c);
    CHECK(mongrelkv_mhsp_ple_conv_to_qwen4(psrc.data(), prows, pch, pdst.data(), err), "ple conv transpose: " + err);
    for (size_t c = 0; c < pch; ++c)
      for (size_t r = 0; r < prows; ++r)
        CHECK(pdst[c * prows + r] == static_cast<float>(r * 100 + c), "ple conv element mismatch");
  }
}

void test_official_conformance(const fs::path& conf_dir) {
  std::vector<uint8_t> vec_bytes;
  CHECK(read_all_bytes(conf_dir / "vectors.json", vec_bytes), "read conformance/vectors.json");
  const json vjson = json::parse(vec_bytes.begin(), vec_bytes.end());

  // 1. Positive MKKV / MHSP / CHSP vectors
  MongrelKvConfig cfg;
  cfg.allowed_dirs.push_back(conf_dir.string());

  for (const json& vec : vjson.at("positive")) {
    const std::string id = vec.at("id").get<std::string>();
    const std::string fmt = vec.at("format").get<std::string>();
    const std::string rel = vec.at("path").get<std::string>();
    const std::string exp_sha = vec.at("sha256").get<std::string>();
    const uint32_t exp_crc = vec.at("crc32").get<uint32_t>();

    MongrelKvRequest req;
    req.page_path = rel;
    req.expected_sha256_hex = exp_sha;
    req.expected_crc32 = exp_crc;
    StagedMongrelKv staged;
    std::string err;

    if (fmt == "CHSP") {
      CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "CHSP must fail closed on YASAKANI: " + id);
      CHECK(err.find("unsupported architecture") != std::string::npos, "CHSP error should state unsupported architecture");
      continue;
    }

    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "positive load failed (" + id + "): " + err);
    CHECK(staged.page_sha256_hex == exp_sha, "SHA-256 mismatch: " + id);
    CHECK(staged.crc32 == exp_crc, "CRC32 mismatch: " + id);

    if (fmt == "MKKV") {
      CHECK(staged.format == MK_FORMAT_MKKV, "format MKKV: " + id);
      if (vec.contains("layers")) {
        const auto& exp_layers = vec.at("layers");
        CHECK(staged.mkkv.layers.size() == exp_layers.size(), "MKKV layer count: " + id);
        for (size_t i = 0; i < staged.mkkv.layers.size(); ++i) {
          const auto& lv = staged.mkkv.layers[i];
          const std::string k_sha = sha256_hex(lv.k_f32.data(), lv.k_f32.size() * sizeof(float));
          const std::string v_sha = sha256_hex(lv.v_f32.data(), lv.v_f32.size() * sizeof(float));
          CHECK(k_sha == exp_layers[i].at("k_f32_le_sha256").get<std::string>(), "MKKV K FP32 SHA mismatch: " + id);
          CHECK(v_sha == exp_layers[i].at("v_f32_le_sha256").get<std::string>(), "MKKV V FP32 SHA mismatch: " + id);
        }
      }
    } else if (fmt == "MHSP") {
      CHECK(staged.format == MK_FORMAT_MHSP, "format MHSP: " + id);
      CHECK(staged.mhsp.envelope.n_pos == vec.at("n_pos").get<uint32_t>(), "MHSP n_pos: " + id);
      if (vec.contains("ple_conv_f32_le_sha256")) {
        const std::string ple_sha = sha256_hex(staged.mhsp.ple_conv.data(), staged.mhsp.ple_conv.size() * sizeof(float));
        CHECK(ple_sha == vec.at("ple_conv_f32_le_sha256").get<std::string>(), "MHSP ple_conv SHA mismatch: " + id);
      }
      if (vec.contains("gdn_layer0_state_f32_le_sha256")) {
        for (const auto& lr : staged.mhsp.layers) {
          if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN && !lr.gdn_state.empty()) {
            const std::string gsha = sha256_hex(lr.gdn_state.data(), lr.gdn_state.size() * sizeof(float));
            CHECK(gsha == vec.at("gdn_layer0_state_f32_le_sha256").get<std::string>(), "MHSP gdn0 SHA mismatch: " + id);
            break;
          }
        }
      }
    }
  }

  // 2. Negative vectors: EVERY negative fixture MUST fail closed
  for (const json& vec : vjson.at("negative")) {
    const std::string id = vec.at("id").get<std::string>();
    MongrelKvRequest req;
    req.page_path = vec.at("path").get<std::string>();
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "negative fixture MUST fail closed: " + id);
  }
  if (vjson.contains("negative_security")) {
    for (const json& vec : vjson.at("negative_security")) {
      if (vec.at("id").get<std::string>() == "corrupt_crc32") {
        MongrelKvRequest req;
        req.page_path = vec.at("page_path").get<std::string>();
        req.expected_crc32 = vec.at("expected_crc32").get<uint32_t>();
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "corrupt_crc32 must fail closed");
      }
    }
  }

  // 3. Official FP64 RoPE vectors + unrotated exact preservation + §6 fail-closed guards
  for (const json& vec : vjson.at("rope")) {
    const std::string id = vec.at("id").get<std::string>();
    const std::string style_s = vec.at("style").get<std::string>();
    const mk_rope_style_t style = style_s == "gemma4_proportional" ? MK_ROPE_PROPORTIONAL
                                : style_s == "neox"                ? MK_ROPE_NEOX
                                                                   : MK_ROPE_NORM;
    std::vector<uint8_t> in_b, exp_b;
    CHECK(read_all_bytes(conf_dir / vec.at("input_f32_path").get<std::string>(), in_b), "read rope in: " + id);
    CHECK(read_all_bytes(conf_dir / vec.at("expected_f32_path").get<std::string>(), exp_b), "read rope exp: " + id);
    const size_t n_floats = in_b.size() / sizeof(float);
    std::vector<float> orig(n_floats), exp_f(n_floats);
    std::memcpy(orig.data(), in_b.data(), in_b.size());
    std::memcpy(exp_f.data(), exp_b.data(), exp_b.size());

    StagedMkkvPage sp;
    sp.n_tokens = vec.at("n_vectors").get<uint32_t>();
    sp.n_kv_heads = 1;
    sp.captured_token_origin = 0;
    StagedMkkvLayer sl;
    sl.layer_id = 5;
    sl.head_dim = vec.at("head_dim").get<uint16_t>();
    sl.is_global = true;
    sl.k_f32 = orig;
    sl.v_f32 = orig;
    sp.layers.push_back(std::move(sl));

    std::string err;
    const int64_t delta = vec.at("delta_pos").get<int64_t>();
    CHECK(mongrelkv_rebase_mkkv_rope(sp, delta, style, vec.at("rope_dim").get<size_t>(),
                                     vec.at("rope_base").get<double>(), vec.at("freq_scale").get<double>(),
                                     false, 0.0, err),
          "RoPE rebase failed (" + id + "): " + err);
    double max_err = 0.0;
    for (size_t i = 0; i < n_floats; ++i) {
      max_err = std::max(max_err, std::fabs(static_cast<double>(sp.layers[0].k_f32[i]) - static_cast<double>(exp_f[i])));
    }
    CHECK(max_err < vec.at("max_abs_tol").get<double>(), "RoPE max_err too large (" + id + "): " + std::to_string(max_err));

    const size_t hd = vec.at("head_dim").get<size_t>();
    for (const json& rng : vec.at("unrotated_exact_ranges")) {
      const size_t lo = rng[0].get<size_t>(), hi = rng[1].get<size_t>();
      for (uint32_t v = 0; v < sp.n_tokens; ++v) {
        for (size_t d = lo; d < hi; ++d) {
          uint32_t b0 = 0, b1 = 0;
          std::memcpy(&b0, &orig[v * hd + d], 4);
          std::memcpy(&b1, &sp.layers[0].k_f32[v * hd + d], 4);
          CHECK(b0 == b1, "unrotated RoPE dim mutated: " + id);
        }
      }
    }

    // §6 guards: local SWA, post-RoPE K-norm, YaRN ext_factor != 0 must fail closed on delta_pos != 0
    StagedMkkvPage local_p = sp;
    local_p.has_local_swa_layers = true;
    CHECK(!mongrelkv_rebase_mkkv_rope(local_p, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, false, 0.0, err),
          "local SWA delta != 0 must fail closed");
    CHECK(!mongrelkv_rebase_mkkv_rope(sp, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, true, 0.0, err),
          "k_norm_after_rope delta != 0 must fail closed");
    CHECK(!mongrelkv_rebase_mkkv_rope(sp, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, false, 1.0, err),
          "YaRN ext_factor != 0 delta != 0 must fail closed");
  }

  // 4. Security: golden HMAC, cache_salt_golden, bound bundle
  const json& sec = vjson.at("security");
  if (sec.contains("cache_salt_golden")) {
    const json& cs = sec.at("cache_salt_golden");
    std::vector<std::string> shas;
    for (const json& d : cs.at("page_sha256s")) shas.push_back(d.get<std::string>());
    const std::string got = mongrelkv_compute_cache_salt(
        cs.at("tenant_id").get<std::string>(), cs.at("pos_offset").get<uint32_t>(),
        cs.at("system_prompt_sha256").get<std::string>(), cs.at("base_fingerprint").get<std::string>(), shas);
    CHECK(got == cs.at("expected_salt").get<std::string>(), "cache_salt_golden mismatch: got=" + got);
  }
  {
    const json& hg = sec.at("hmac_golden");
    std::vector<uint8_t> mf_bytes;
    CHECK(read_all_bytes(conf_dir / hg.at("manifest_path").get<std::string>(), mf_bytes), "read golden_manifest.json");
    const std::string key = hg.at("hmac_key_utf8").get<std::string>();
    CHECK(mk_verify_manifest_json_hmac(mf_bytes.data(), mf_bytes.size(),
                                       reinterpret_cast<const uint8_t*>(key.data()), key.size()) == MK_OK,
          "golden HMAC verify failed");
  }
  {
    const json& bb = sec.at("bound_bundle");
    const fs::path tmp_key = fs::temp_directory_path() / "yskn_mk_bundle_hmac_key.txt";
    write_text(tmp_key, bb.at("hmac_key_utf8").get<std::string>() + "\n");

    MongrelKvConfig bcfg;
    bcfg.allowed_dirs.push_back(conf_dir.string());
    bcfg.hmac_key_file = tmp_key.string();
    bcfg.base_fingerprint_file = (conf_dir / bb.at("base_fingerprint_path").get<std::string>()).string();

    MongrelKvRequest req;
    req.page_path = bb.at("page_path").get<std::string>();
    req.manifest_path = bb.at("manifest_path").get<std::string>();
    req.expected_sha256_hex = bb.at("expected_page_sha256").get<std::string>();
    req.expected_crc32 = bb.at("expected_crc32").get<uint32_t>();
    req.expected_system_prompt_sha256 = bb.at("expected_system_prompt_sha256").get<std::string>();
    req.expected_is_oscar_rv_folded = bb.at("expected_is_oscar_rv_folded").get<bool>();
    StagedMongrelKv staged;
    std::string err;
    fs::permissions(tmp_key, fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace);
    CHECK(!mongrelkv_load_and_stage(bcfg, req, staged, err), "group/world-readable HMAC key file must fail closed");
    fs::permissions(tmp_key, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    CHECK(mongrelkv_load_and_stage(bcfg, req, staged, err), "bound bundle load failed: " + err);

    MongrelKvRequest bad_sys = req;
    bad_sys.expected_system_prompt_sha256 = std::string(64, '0');
    CHECK(!mongrelkv_load_and_stage(bcfg, bad_sys, staged, err), "wrong system_prompt_sha256 must fail closed");

    MongrelKvRequest bad_fold = req;
    bad_fold.expected_is_oscar_rv_folded = !bb.at("expected_is_oscar_rv_folded").get<bool>();
    CHECK(!mongrelkv_load_and_stage(bcfg, bad_fold, staged, err), "mismatched is_oscar_rv_folded must fail closed");

    std::error_code ec;
    fs::remove(tmp_key, ec);
  }
}

void test_security_adversarial(const fs::path& conf_dir) {
  const fs::path tmp = fs::temp_directory_path() / "yskn_mongrelkv_sec_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  const fs::path allowed = tmp / "allowed";
  const fs::path outside = tmp / "outside";
  fs::create_directories(allowed / "sub");
  fs::create_directories(outside);

  std::vector<uint8_t> valid_mkkv;
  CHECK(read_all_bytes(conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", valid_mkkv),
        "read mkkv_v2_mixed_l23q8_restq4.mkkv");
  write_all_bytes(allowed / "good.mkkv", valid_mkkv.data(), valid_mkkv.size());
  write_all_bytes(outside / "secret.mkkv", valid_mkkv.data(), valid_mkkv.size());

  // 1. Disabled by default & opt-in inline
  {
    MongrelKvConfig cfg;
    MongrelKvRequest req;
    req.page_path = "good.mkkv";
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "empty allowlist must fail closed");

    req.page_path.clear();
    req.inline_b64 = b64_encode(valid_mkkv);
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "inline disabled by default must fail closed");
    cfg.allow_inline = true;
    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "opt-in inline failed: " + err);
  }

  // 2. Traversal, absolute, NUL, directory, leaf symlink, intermediate dir symlink
  {
    fs::create_symlink(outside / "secret.mkkv", allowed / "leaf_sym.mkkv");
    fs::create_symlink(outside, allowed / "dir_sym");
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(allowed.string());
    StagedMongrelKv staged;
    std::string err;
    for (const std::string& bad : {std::string("../outside/secret.mkkv"), (outside / "secret.mkkv").string(),
                                   std::string("good.mkkv\0extra", 15), std::string("sub"),
                                   std::string("leaf_sym.mkkv"), std::string("dir_sym/secret.mkkv")}) {
      MongrelKvRequest req;
      req.page_path = bad;
      CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "adversarial path must fail closed");
    }
  }

  // 3. Optional POSIX FIFO non-blocking test (via MONGRELKV_TEST_FIFO)
  if (const char* fifo_env = std::getenv("MONGRELKV_TEST_FIFO"); fifo_env != nullptr && fifo_env[0] != '\0') {
    fs::path fp(fifo_env);
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(fp.parent_path().string());
    MongrelKvRequest req;
    req.page_path = fp.filename().string();
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "POSIX FIFO must fail closed non-blocking");
  }

  // 4. Strict booleans, manifest-less bypass, TOCTOU, salt escaping, > 4 MiB .raw sidecar
  {
    MongrelKvBaseFingerprint bfp;
    std::string err;
    CHECK(!mongrelkv_parse_base_fingerprint_json(
              "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" + std::string(64, 'a') +
                  "\",\"is_oscar_rv_folded\":\"false\"}",
              bfp, err),
          "non-boolean is_oscar_rv_folded must fail closed");

    auto make_canon_mf = [](const std::string& extra, const std::string& chash = "", const std::string& csum = "") {
      std::string s =
          "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
          "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
          "\"valid_to_ts\":1900000000,\"content_hash\":\"" + chash + "\",\"source_byte_ranges\":[[0,1]],"
          "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
          "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
          "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
          "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
          "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
          "\"checksum\":\"" + csum + "\"";
      if (!extra.empty()) s += "," + extra;
      s += "}";
      return s;
    };

    MongrelKvManifest mf;
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":true"), mf, err),
          "enable_thinking=true must fail");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":1"), mf, err),
          "enable_thinking=1 must fail");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false,\"enable_thinking\":false"), mf, err),
          "duplicate JSON keys must fail closed");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"vo_basis_sha256\":\"" + std::string(64, 'c') + "\""), mf, err),
          "unsigned top-level vo_basis_sha256 alias must fail closed");
    CHECK(mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false"), mf, err),
          "canonical manifest should parse: " + err);

    CHECK(mongrelkv_escape_standard_cache_salt("tenant-a") == "tenant-a", "plain salt preserved");
    CHECK(mongrelkv_escape_standard_cache_salt("mongrelkv:forged") == "standard:mongrelkv:forged",
          "caller mongrelkv: prefix must be escaped");
    {
      const std::string nul_forged("mongrelkv:forged\0tail", 21);
      const std::string esc = mongrelkv_escape_standard_cache_salt(nul_forged);
      CHECK(esc.rfind("standard:mongrelkv:", 0) == 0 && esc.size() == nul_forged.size() + 9u,
            "embedded-NUL mongrelkv: salt must be escaped without truncation");
    }

    // Hybrid MHSP: enable_thinking != 0 AND manifest<->envelope n_pos/family mismatch MUST fail closed!
    std::vector<uint8_t> valid_mhsp;
    CHECK(read_all_bytes(conf_dir / "positive" / "mhsp_v1.mhsp", valid_mhsp), "read mhsp_v1.mhsp");
    {
      std::vector<uint8_t> bad_th = valid_mhsp;
      if (bad_th.size() > 226u) bad_th[226u] = 1u;
      StagedMongrelKv st_th;
      CHECK(!mongrelkv_stage_wire_bytes(bad_th.data(), bad_th.size(), 0, 0, st_th, err),
            "MHSP enable_thinking != 0 must fail closed");
    }
    {
      write_all_bytes(allowed / "hyb_bad.mhsp", valid_mhsp.data(), valid_mhsp.size());
      write_text(allowed / "hyb_bad.manifest.json",
                 "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                 "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1,\"valid_to_ts\":0,"
                 "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[],"
                 "\"byte_token_map\":[],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"hybrid_state_page\","
                 "\"model_fingerprint\":\"\",\"adapter_fingerprint\":null,\"layer_set\":[0],\"shape\":[1],"
                 "\"dtype\":\"f16\",\"quantization\":\"f16\",\"position_contract\":\"full_prefix\","
                 "\"payload_reference\":\"hyb_bad.mhsp\",\"checksum\":\"\",\"n_pos\":999999}");
      MongrelKvConfig hcfg;
      hcfg.allowed_dirs.push_back(allowed.string());
      MongrelKvRequest hreq;
      hreq.page_path = "hyb_bad.mhsp";
      StagedMongrelKv hst;
      CHECK(!mongrelkv_load_and_stage(hcfg, hreq, hst, err), "hybrid manifest n_pos mismatch must fail closed");
    }

    // > 4 MiB .raw sidecar must succeed under 256 MiB ceiling
    write_all_bytes(allowed / "bigraw.mkkv", valid_mkkv.data(), valid_mkkv.size());
    std::vector<uint8_t> raw5m(5u * 1024u * 1024u, 0x3Cu);
    write_all_bytes(allowed / "bigraw.raw", raw5m.data(), raw5m.size());
    uint8_t cdig[32] = {};
    CHECK(mk_combined_page_checksum(raw5m.data(), raw5m.size(), valid_mkkv.data(), valid_mkkv.size(), cdig) == MK_OK,
          "combined checksum 5 MiB");
    write_text(allowed / "bigraw.manifest.json",
               make_canon_mf("\"enable_thinking\":false", sha256_hex(raw5m.data(), raw5m.size()),
                             to_hex_lower(cdig, 32)));
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(allowed.string());
    MongrelKvRequest req;
    req.page_path = "bigraw.mkkv";
    req.manifest_path = "bigraw.manifest.json";
    StagedMongrelKv staged;
    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "5 MiB .raw sidecar must load: " + err);

    // Manifest valid_from_ts / valid_to_ts enforcement on C++ load path (0 = unbounded)
    auto make_ts_mf = [](int64_t vfrom, int64_t vto) {
      return "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
             "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":" +
             std::to_string(vfrom) + ",\"valid_to_ts\":" + std::to_string(vto) +
             ",\"content_hash\":\"\",\"source_byte_ranges\":[[0,1]],"
             "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
             "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
             "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
             "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
             "\"position_contract\":\"rope_delta\",\"payload_reference\":\"ts_page.mkkv\",\"checksum\":\"\"}";
    };
    write_all_bytes(allowed / "ts_page.mkkv", valid_mkkv.data(), valid_mkkv.size());
    MongrelKvRequest ts_req;
    ts_req.page_path = "ts_page.mkkv";
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(1, 1000));
    CHECK(!mongrelkv_load_and_stage(cfg, ts_req, staged, err), "expired valid_to_ts must fail closed");
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(4102444800LL, 0));
    CHECK(!mongrelkv_load_and_stage(cfg, ts_req, staged, err), "future valid_from_ts must fail closed");
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(1, 0));
    CHECK(mongrelkv_load_and_stage(cfg, ts_req, staged, err),
          "unbounded valid_to_ts == 0 must succeed: " + err);
  }

  fs::remove_all(tmp, ec);
}

void test_gemma4_coverage_and_qwen4_slot_indexing() {
  std::string err;

  // [P0-1] Gemma 4 coverage & is_global symmetry
  {
    const std::vector<bool> sched = {false, true, false, true};  // 2 SWA (0, 2), 2 global (1, 3)
    auto make_layer = [](uint16_t lid, bool is_gl, uint16_t hd) {
      StagedMkkvLayer l;
      l.layer_id = lid;
      l.is_global = is_gl;
      l.head_dim = hd;
      return l;
    };
    bool any_swa = false, any_uncov_swa = false;

    // Valid sparse global-only (all global covered, zero SWA)
    StagedMkkvPage ok_sparse;
    ok_sparse.n_kv_heads = 4;
    ok_sparse.layers = {make_layer(1, true, 512), make_layer(3, true, 512)};
    CHECK(mongrelkv_validate_gemma4_coverage(ok_sparse, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "full global sparse should pass: " + err);
    CHECK(!any_swa && any_uncov_swa, "sparse flags mismatch");

    // Incomplete global coverage (only layer 1, missing layer 3) -> MUST FAIL
    StagedMkkvPage inc_global;
    inc_global.n_kv_heads = 4;
    inc_global.layers = {make_layer(1, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(inc_global, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "incomplete global coverage must fail closed");

    // is_global mismatch (layer 1 marked is_global=false) -> MUST FAIL
    StagedMkkvPage bad_flag;
    bad_flag.n_kv_heads = 4;
    bad_flag.layers = {make_layer(1, false, 512), make_layer(3, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(bad_flag, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "mismatched is_global flag must fail closed");

    // Partial SWA coverage (all global + only 1 of 2 SWA layers) -> MUST FAIL
    StagedMkkvPage partial_swa;
    partial_swa.n_kv_heads = 4;
    partial_swa.layers = {make_layer(0, false, 256), make_layer(1, true, 512), make_layer(3, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(partial_swa, sched, 4, 512, 4, 256, any_swa, any_uncov_swa, err),
          "partial SWA coverage must fail closed");

    // Full coverage (all global + all SWA) -> PASS with any_swa=true, any_uncov_swa=false
    StagedMkkvPage full_cov;
    full_cov.n_kv_heads = 4;
    full_cov.layers = {make_layer(0, false, 256), make_layer(1, true, 512), make_layer(2, false, 256),
                       make_layer(3, true, 512)};
    CHECK(mongrelkv_validate_gemma4_coverage(full_cov, sched, 4, 512, 4, 256, any_swa, any_uncov_swa, err),
          "full global+SWA coverage should pass: " + err);
    CHECK(any_swa && !any_uncov_swa, "full coverage flags mismatch");
  }

  // [P0-2] Qwen4 MHSP reversed-order layer slot indexing & tok_hist bounds
  {
    const std::vector<int> gdn_idx = {0, -1, 1, -1};  // layers 0, 2 -> GDN slots 0, 1
    const std::vector<int> qsa_idx = {-1, 0, -1, 1};  // layers 1, 3 -> QSA slots 0, 1
    auto make_row = [](uint16_t lid, uint8_t ltype) {
      StagedMhspLayer lr;
      lr.row.layer_id = lid;
      lr.row.layer_type = ltype;
      return lr;
    };

    // Reversed wire order: layers [3(QSA), 2(GDN), 1(QSA), 0(GDN)]
    StagedMhspPage rev;
    rev.tok_hist = {0, 17, 99};
    rev.layers = {
        make_row(3, MK_MHSP_LAYER_TYPE_QSA),
        make_row(2, MK_MHSP_LAYER_TYPE_GDN),
        make_row(1, MK_MHSP_LAYER_TYPE_QSA),
        make_row(0, MK_MHSP_LAYER_TYPE_GDN),
    };
    std::vector<const StagedMhspLayer*> gdn_by_slot, qsa_by_slot;
    CHECK(mongrelkv_index_qwen4_mhsp_layers(rev, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "reversed wire order must map to exact gdn_idx/qsa_idx slots: " + err);
    CHECK(gdn_by_slot.size() == 2u && gdn_by_slot[0]->row.layer_id == 0u && gdn_by_slot[1]->row.layer_id == 2u,
          "GDN slots scrambled");
    CHECK(qsa_by_slot.size() == 2u && qsa_by_slot[0]->row.layer_id == 1u && qsa_by_slot[1]->row.layer_id == 3u,
          "QSA slots scrambled");

    // Out-of-range tok_hist -> MUST FAIL
    StagedMhspPage bad_tok = rev;
    bad_tok.tok_hist.push_back(100);
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(bad_tok, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "tok_hist >= vocab_size must fail closed");
    bad_tok.tok_hist.back() = -1;
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(bad_tok, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "negative tok_hist must fail closed");

    // Duplicate GDN slot -> MUST FAIL
    StagedMhspPage dup = rev;
    dup.layers[3] = make_row(2, MK_MHSP_LAYER_TYPE_GDN);
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(dup, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "duplicate GDN slot must fail closed");
  }
}

void test_fast_crc32_and_sha256_parity() {
  // Verify backend names are reported cleanly
  CHECK(mongrelkv_crc32_backend_name() != nullptr && mongrelkv_crc32_backend_name()[0] != '\0',
        "crc32 backend name must be non-empty");
  CHECK(mongrelkv_sha256_backend_name() != nullptr && mongrelkv_sha256_backend_name()[0] != '\0',
        "sha256 backend name must be non-empty");

  // Deterministic pseudo-random test buffer (1 MiB + 32 bytes for unaligned slices)
  const size_t kMaxLen = 1024u * 1024u;
  std::vector<uint8_t> buf(kMaxLen + 32u);
  uint32_t rng = 0x12345678u;
  for (size_t i = 0; i < buf.size(); ++i) {
    rng = rng * 1664525u + 1013904223u;
    buf[i] = static_cast<uint8_t>(rng >> 24u);
  }

  // 1. CRC32 IEEE 802.3 exhaustive lengths 0..512 + boundary/large sizes + unaligned offsets 0..15
  CHECK(mongrelkv_crc32(nullptr, 0u) == mk_crc32(nullptr, 0u), "crc32(null, 0) parity");
  for (size_t len = 0u; len <= 512u; ++len) {
    const size_t off = len & 15u;
    const uint32_t ref = mk_crc32(buf.data() + off, len);
    const uint32_t got = mongrelkv_crc32(buf.data() + off, len);
    if (got != ref) {
      CHECK(false, "crc32 mismatch at len=" + std::to_string(len) + " off=" + std::to_string(off));
      break;
    }
  }
  for (size_t len : {size_t(513), size_t(575), size_t(576), size_t(1023), size_t(1024), size_t(1025),
                     size_t(4096), size_t(65536), kMaxLen}) {
    for (size_t off : {size_t(0), size_t(1), size_t(3), size_t(7), size_t(15)}) {
      const uint32_t ref = mk_crc32(buf.data() + off, len);
      const uint32_t got = mongrelkv_crc32(buf.data() + off, len);
      CHECK(got == ref, "crc32 large/unaligned mismatch len=" + std::to_string(len) + " off=" + std::to_string(off));
    }
  }
  // Multi-chunk streaming CRC32 update parity
  {
    const size_t total = 8197u;
    const uint32_t ref = mk_crc32(buf.data() + 3u, total);
    uint32_t cur = 0u;
    const size_t chunks[] = {0u, 1u, 7u, 63u, 64u, 65u, 128u, 511u, 1024u, 2048u, 4286u};
    size_t pos = 0u;
    for (size_t c : chunks) {
      cur = mongrelkv_crc32_update(cur, buf.data() + 3u + pos, c);
      pos += c;
    }
    CHECK(pos == total && cur == ref, "streaming mongrelkv_crc32_update mismatch");
  }

  // 2. SHA-256 NIST vectors + boundary lengths + unaligned offsets + incremental streaming
  struct NistVec {
    const char* msg;
    const char* hex;
  };
  const NistVec nist_vecs[] = {
      {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
  };
  for (const NistVec& v : nist_vecs) {
    uint8_t dig[32] = {};
    mongrelkv_sha256(reinterpret_cast<const uint8_t*>(v.msg), std::strlen(v.msg), dig);
    CHECK(to_hex_lower(dig, 32u) == v.hex, std::string("SHA-256 NIST mismatch for: ") + v.msg);
  }
  for (size_t len : {size_t(0), size_t(1), size_t(3), size_t(55), size_t(56), size_t(57), size_t(63), size_t(64),
                     size_t(65), size_t(119), size_t(120), size_t(127), size_t(128), size_t(129), size_t(1000),
                     size_t(65536), kMaxLen}) {
    for (size_t off : {size_t(0), size_t(1), size_t(5), size_t(15)}) {
      uint8_t ref[32] = {}, got[32] = {};
      mk_sha256(buf.data() + off, len, ref);
      mongrelkv_sha256(buf.data() + off, len, got);
      CHECK(std::memcmp(ref, got, 32u) == 0,
            "SHA-256 mismatch at len=" + std::to_string(len) + " off=" + std::to_string(off));
    }
  }
  // Incremental multi-chunk SHA-256 parity (including 1-byte and cross-block boundaries)
  {
    const size_t total = 10007u;
    uint8_t ref[32] = {}, got[32] = {};
    mk_sha256(buf.data() + 7u, total, ref);
    MongrelKvSha256Ctx ctx;
    mongrelkv_sha256_init(ctx);
    size_t pos = 0u;
    const size_t steps[] = {1u, 2u, 3u, 17u, 41u, 63u, 64u, 65u, 127u, 256u, 513u, 1024u};
    size_t si = 0u;
    while (pos < total) {
      const size_t take = std::min(steps[si % (sizeof(steps) / sizeof(steps[0]))], total - pos);
      mongrelkv_sha256_update(ctx, buf.data() + 7u + pos, take);
      pos += take;
      ++si;
    }
    mongrelkv_sha256_final(ctx, got);
    CHECK(std::memcmp(ref, got, 32u) == 0, "streaming mongrelkv_sha256_update mismatch");
  }
}

void test_raw_wire_staging_and_fast_packers_parity() {
  std::string err;

  // 1. Exhaustive 65,536/65,536 binary16 parity for mongrelkv_dequant_hybrid_kv_row_f32 vs mk_hybrid_kv_dequantize
  {
    std::vector<uint8_t> finite_bytes;
    std::vector<uint16_t> finite_bits;
    finite_bytes.reserve(65536u * 2u);
    finite_bits.reserve(65536u);
    for (uint32_t b = 0u; b <= 0xFFFFu; ++b) {
      const uint16_t u16 = static_cast<uint16_t>(b);
      uint8_t le[2] = {static_cast<uint8_t>(u16 & 0xFFu), static_cast<uint8_t>(u16 >> 8u)};
      if ((u16 & 0x7C00u) == 0x7C00u) {
        float out_bad = 0.0f;
        CHECK(!mongrelkv_dequant_hybrid_kv_row_f32(le, MK_HYBRID_KV_F16, 0u, 1u, &out_bad, err),
              "F16 NaN/Inf bit pattern must fail closed: " + std::to_string(b));
      } else {
        finite_bits.push_back(u16);
        finite_bytes.push_back(le[0]);
        finite_bytes.push_back(le[1]);
      }
    }
    const size_t n_fin = finite_bits.size();
    CHECK(n_fin == 63488u, "expected 63488 finite binary16 bit patterns");
    std::vector<float> ref_f32(n_fin), got_f32(n_fin);
    CHECK(mk_hybrid_kv_dequantize(finite_bytes.data(), finite_bytes.size(), MK_HYBRID_KV_F16, 1u, 1u,
                                  static_cast<uint32_t>(n_fin), ref_f32.data(), n_fin) == MK_OK,
          "mk_hybrid_kv_dequantize finite sweep");
    CHECK(mongrelkv_dequant_hybrid_kv_row_f32(finite_bytes.data(), MK_HYBRID_KV_F16, 0u, n_fin, got_f32.data(), err),
          "mongrelkv_dequant_hybrid_kv_row_f32 finite sweep: " + err);
    for (size_t i = 0u; i < n_fin; ++i) {
      uint32_t rb = 0u, gb = 0u;
      std::memcpy(&rb, &ref_f32[i], 4u);
      std::memcpy(&gb, &got_f32[i], 4u);
      if (rb != gb) {
        CHECK(false, "F16->F32 bit mismatch at pattern " + std::to_string(finite_bits[i]));
        break;
      }
    }
  }

  // 2. Per-head Gemma4 FP64 RoPE table 0-ULP bit-exact parity vs mk_rope_rebase_keys_f32_checked
  {
    constexpr size_t n_tok = 5u, n_h = 4u, hd = 512u;
    std::vector<float> src(n_tok * n_h * hd);
    for (size_t i = 0; i < src.size(); ++i) src[i] = std::sin(0.031f * static_cast<float>(i)) * 1.25f;
    for (int64_t delta : {int64_t(17), int64_t(-32), int64_t(1024)}) {
      std::vector<float> ref = src;
      mk_rope_params_t params{};
      params.style = MK_ROPE_PROPORTIONAL;
      params.head_dim = hd;
      params.rope_dim = 128u;
      params.rope_base = 1000000.0;
      params.freq_scale = 1.0;
      params.has_k_norm_after_rope = 0;
      CHECK(mk_rope_rebase_keys_f32_checked(ref.data(), ref.size(), n_tok * n_h, delta, &params) == MK_OK,
            "mk_rope_rebase_keys_f32_checked");
      double ctbl[64], stbl[64];
      CHECK(mongrelkv_build_gemma4_rope_table(delta, 1000000.0, ctbl, stbl, err), "build rope table: " + err);
      std::vector<float> got = src;
      for (size_t v = 0; v < n_tok * n_h; ++v) {
        CHECK(mongrelkv_apply_gemma4_rope_512(got.data() + v * hd, ctbl, stbl, err), "apply rope: " + err);
      }
      CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0,
            "per-head Gemma4 RoPE table must be 0-ULP bit-exact vs mk_rope_rebase_keys_f32_checked");
    }
  }

  // 3. Optional-BF16 & in-place RotG4 packers parity (Gemma4-512 & Qwen4-256) + NaN/Inf fail-closed
  {
    float k512[512];
    for (int d = 0; d < 512; ++d) k512[d] = std::sin(0.05f * static_cast<float>(d)) * 0.7f;
    uint8_t p_ref[256], p_null[256], p_inp[256];
    uint16_t s_ref[8], s_null[8], s_inp[8], bf_ref[512], bf_inp[512];
    CHECK(mongrelkv_pack_gemma4_rotg4_512(k512, p_ref, s_ref, bf_ref, err), "pack_g4 ref: " + err);
    CHECK(mongrelkv_pack_gemma4_rotg4_512(k512, p_null, s_null, nullptr, err), "pack_g4 null bf16: " + err);
    float k512_copy[512];
    std::memcpy(k512_copy, k512, sizeof(k512));
    CHECK(mongrelkv_pack_gemma4_rotg4_512_inplace(k512_copy, p_inp, s_inp, bf_inp, false, err), "pack_g4 inp: " + err);
    CHECK(std::memcmp(p_ref, p_null, 256) == 0 && std::memcmp(s_ref, s_null, 16) == 0, "pack_g4 null-bf16 parity");
    CHECK(std::memcmp(p_ref, p_inp, 256) == 0 && std::memcmp(s_ref, s_inp, 16) == 0 &&
              std::memcmp(bf_ref, bf_inp, 512 * 2) == 0,
          "pack_g4 inplace parity");
    k512_copy[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!mongrelkv_pack_gemma4_rotg4_512_inplace(k512_copy, p_inp, s_inp, nullptr, false, err),
          "pack_g4 inplace NaN must fail closed");
    k512_copy[17] = std::numeric_limits<float>::infinity();
    CHECK(!mongrelkv_pack_gemma4_rotg4_512(k512_copy, p_null, s_null, nullptr, err),
          "pack_g4 Inf must fail closed");

    float q256[256];
    for (int d = 0; d < 256; ++d) q256[d] = std::cos(0.07f * static_cast<float>(d)) * 0.6f;
    uint8_t qp_ref[128], qp_null[128], qp_inp[128];
    uint64_t qs_ref = 0, qs_null = 0, qs_inp = 0;
    uint16_t qbf_ref[256], qbf_inp[256];
    CHECK(mongrelkv_pack_qwen4_rotg4_256(q256, qp_ref, qs_ref, qbf_ref, err), "pack_q4 ref: " + err);
    CHECK(mongrelkv_pack_qwen4_rotg4_256(q256, qp_null, qs_null, nullptr, err), "pack_q4 null bf16: " + err);
    float q256_copy[256];
    std::memcpy(q256_copy, q256, sizeof(q256));
    CHECK(mongrelkv_pack_qwen4_rotg4_256_inplace(q256_copy, qp_inp, qs_inp, qbf_inp, false, err), "pack_q4 inp: " + err);
    CHECK(std::memcmp(qp_ref, qp_null, 128) == 0 && qs_ref == qs_null, "pack_q4 null-bf16 parity");
    CHECK(std::memcmp(qp_ref, qp_inp, 128) == 0 && qs_ref == qs_inp && std::memcmp(qbf_ref, qbf_inp, 256 * 2) == 0,
          "pack_q4 inplace parity");
    q256_copy[9] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!mongrelkv_pack_qwen4_rotg4_256_inplace(q256_copy, qp_inp, qs_inp, nullptr, false, err),
          "pack_q4 inplace NaN must fail closed");

    // Direct hybrid KV (F16 + Q8_0) -> BF16 parity against FP32 dequant + pack_qwen4_bf16_256
    for (uint8_t kvt : {static_cast<uint8_t>(MK_HYBRID_KV_F16), static_cast<uint8_t>(MK_HYBRID_KV_Q8_0)}) {
      uint8_t* raw_ptr = nullptr;
      size_t raw_len = 0;
      if (kvt == MK_HYBRID_KV_F16) {
        raw_len = 256u * 2u;
        raw_ptr = static_cast<uint8_t*>(std::malloc(raw_len));
        for (size_t d = 0; d < 256u; ++d) {
          uint16_t h16 = 0;
          CHECK(mk_f32_to_f16_finite(q256[d], &h16) == MK_OK, "f32->f16");
          raw_ptr[d * 2u] = static_cast<uint8_t>(h16 & 0xFFu);
          raw_ptr[d * 2u + 1u] = static_cast<uint8_t>(h16 >> 8u);
        }
      } else {
        CHECK(mk_hybrid_kv_quantize_q8_0(q256, 256u, &raw_ptr, &raw_len) == MK_OK, "quantize q8_0");
      }
      float dec_f32[256];
      uint16_t bf_via_f32[256], bf_direct[256];
      CHECK(mongrelkv_dequant_hybrid_kv_row_f32(raw_ptr, kvt, 0u, 256u, dec_f32, err), "row f32: " + err);
      CHECK(mongrelkv_pack_qwen4_bf16_256(dec_f32, bf_via_f32, err), "bf16 via f32: " + err);
      CHECK(mongrelkv_hybrid_kv_row_to_bf16(raw_ptr, kvt, 0u, 256u, bf_direct, err), "row to bf16: " + err);
      CHECK(std::memcmp(bf_via_f32, bf_direct, sizeof(bf_direct)) == 0, "hybrid kv direct->bf16 bit parity");
      // Inject NaN into element 0 / scale 0 and verify fail-closed
      raw_ptr[0] = 0x00u;
      raw_ptr[1] = 0x7Eu;
      CHECK(!mongrelkv_hybrid_kv_row_to_bf16(raw_ptr, kvt, 0u, 256u, bf_direct, err),
            "hybrid kv direct->bf16 NaN must fail closed");
      if (kvt == MK_HYBRID_KV_F16) std::free(raw_ptr);
      else mk_free(raw_ptr);
    }
  }

  // 4. Raw-wire MKKV v1 (BF16, INT8_G32, INT4_G32) & v2 mixed staging + row decode parity + negative corruption
  {
    const uint16_t lids[4] = {5u, 11u, 17u, 23u};
    const uint32_t n_tok = 4u, n_kvh = 4u, hd = 512u;
    const size_t n_el = static_cast<size_t>(n_tok) * n_kvh * hd;
    std::vector<std::vector<float>> ks(4), vs(4);
    std::vector<mk_mkkv_layer_input_t> in_layers(4);
    for (int i = 0; i < 4; ++i) {
      ks[i].resize(n_el);
      vs[i].resize(n_el);
      for (size_t j = 0; j < n_el; ++j) {
        ks[i][j] = std::sin(0.019f * static_cast<float>(j + i * 97u)) * 0.4f;
        vs[i][j] = std::cos(0.029f * static_cast<float>(j + i * 53u)) * 0.4f;
      }
      in_layers[i].layer_id = lids[i];
      in_layers[i].head_dim = hd;
      in_layers[i].is_global = 1u;
      in_layers[i].quant = (i == 3) ? MK_MKKV_QUANT_INT8_G32
                                    : (i == 0 ? MK_MKKV_QUANT_BF16 : MK_MKKV_QUANT_INT4_G32);
      in_layers[i].k_f32 = ks[i].data();
      in_layers[i].v_f32 = vs[i].data();
    }
    uint8_t* blob = nullptr;
    size_t blob_len = 0;
    const mk_status_t enc_st =
        mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tok, n_kvh, in_layers.data(), 4u, 0, &blob, &blob_len);
    CHECK(enc_st == MK_OK && blob != nullptr, std::string("encode mixed v2 test blob: ") + mk_status_str(enc_st));
    if (enc_st != MK_OK || !blob) return;

    // Stage with default compute_digests=false, compute_digests=true, and zero-copy for_inject
    StagedMongrelKv st_fast, st_dig, st_borrow;
    CHECK(mongrelkv_stage_wire_bytes(blob, blob_len, 0, 0, st_fast, err), "stage_wire_bytes default: " + err);
    CHECK(st_fast.crc32 == 0u && st_fast.page_sha256_hex.empty() && st_fast.mkkv.has_raw_wire &&
              st_fast.mkkv.wire_validated_finite && st_fast.mkkv.layers[0].k_f32.empty(),
          "stage_wire_bytes default should skip hashing & FP32 expansion");
    CHECK(mongrelkv_stage_wire_bytes(blob, blob_len, 0, 0, st_dig, err, /*compute_digests=*/true),
          "stage_wire_bytes with digests: " + err);
    CHECK(st_dig.crc32 == mk_crc32(blob, blob_len) && st_dig.page_sha256_hex == sha256_hex(blob, blob_len) &&
              !st_dig.cache_salt.empty(),
          "stage_wire_bytes(compute_digests=true) digest parity");
    CHECK(mongrelkv_stage_wire_for_inject(blob, blob_len, 0, 0, st_borrow, err), "stage_wire_for_inject: " + err);
    CHECK(st_borrow.mkkv.borrowed_wire_ptr == blob && st_borrow.mkkv.wire_owner.empty(),
          "stage_wire_for_inject must borrow wire without copying");

    // Verify per-row decoder matches canonical mk_mkkv_dequantize_layer 0-ULP across BF16, INT8_G32, INT4_G32!
    mk_mkkv_page_t ref_page{};
    CHECK(mk_mkkv_parse(blob, blob_len, 0, &ref_page) == MK_OK, "ref parse");
    for (size_t li = 0; li < 4u; ++li) {
      std::vector<float> ref_k(n_el), ref_v(n_el);
      CHECK(mk_mkkv_dequantize_layer(&ref_page, li, ref_k.data(), ref_v.data(), n_el) == MK_OK, "ref dequant");
      const StagedMkkvLayer& sl = st_borrow.mkkv.layers[li];
      for (size_t r = 0; r < static_cast<size_t>(n_tok) * n_kvh; ++r) {
        float rk[512], rv[512];
        CHECK(mongrelkv_dequant_mkkv_row_f32(st_borrow.mkkv.raw_wire_base(), sl, false, r, rk, err), "row k: " + err);
        CHECK(mongrelkv_dequant_mkkv_row_f32(st_borrow.mkkv.raw_wire_base(), sl, true, r, rv, err), "row v: " + err);
        if (std::memcmp(rk, ref_k.data() + r * hd, hd * sizeof(float)) != 0 ||
            std::memcmp(rv, ref_v.data() + r * hd, hd * sizeof(float)) != 0) {
          CHECK(false, "raw-wire row dequant mismatch layer=" + std::to_string(li) + " row=" + std::to_string(r));
          break;
        }
        if (sl.quant == MK_MKKV_QUANT_BF16) {
          uint16_t direct_bf[512], exp_bf[512];
          CHECK(mongrelkv_copy_mkkv_bf16_row(st_borrow.mkkv.raw_wire_base(), sl, false, r, direct_bf, err),
                "copy bf16 row: " + err);
          for (size_t d = 0; d < hd; ++d) exp_bf[d] = yskn::prim::f32_to_bf16_rne(rk[d]);
          CHECK(std::memcmp(direct_bf, exp_bf, sizeof(exp_bf)) == 0, "copy bf16 row parity");
        }
      }
    }
    mk_mkkv_page_free(&ref_page);

    // Negative raw-wire tests: corrupt BF16 NaN (layer 0), INT4 NaN scale (layer 1), INT8 -128 & neg scale (layer 3)
    {
      std::vector<uint8_t> bad(blob, blob + blob_len);
      bad[st_borrow.mkkv.layers[0].k_raw_off + 0] = 0xC0u;
      bad[st_borrow.mkkv.layers[0].k_raw_off + 1] = 0x7Fu;
      StagedMongrelKv dummy;
      CHECK(!mongrelkv_stage_wire_for_inject(bad.data(), bad.size(), 0, 0, dummy, err),
            "BF16 NaN in raw-wire staging must fail closed");
    }
    {
      std::vector<uint8_t> bad(blob, blob + blob_len);
      bad[st_borrow.mkkv.layers[1].k_scales_off + 0] = 0x00u;
      bad[st_borrow.mkkv.layers[1].k_scales_off + 1] = 0x7Cu;  // +Inf FP16 scale
      StagedMongrelKv dummy;
      CHECK(!mongrelkv_stage_wire_for_inject(bad.data(), bad.size(), 0, 0, dummy, err),
            "INT4_G32 Inf scale in raw-wire staging must fail closed");
    }
    {
      std::vector<uint8_t> bad(blob, blob + blob_len);
      bad[st_borrow.mkkv.layers[3].k_raw_off + 0] = 0x80u;  // -128 non-canonical
      StagedMongrelKv dummy;
      CHECK(!mongrelkv_stage_wire_for_inject(bad.data(), bad.size(), 0, 0, dummy, err),
            "INT8_G32 -128 in raw-wire staging must fail closed");
    }
    {
      std::vector<uint8_t> bad(blob, blob + blob_len);
      bad[st_borrow.mkkv.layers[3].k_scales_off + 1] |= 0x80u;  // negative FP16 scale
      StagedMongrelKv dummy;
      CHECK(!mongrelkv_stage_wire_for_inject(bad.data(), bad.size(), 0, 0, dummy, err),
            "INT8_G32 negative scale in raw-wire staging must fail closed");
    }

    // 5. Negative fast manifest-bundle verification tests (HMAC, .raw content_hash, combined checksum, missing .raw)
    const fs::path tmp = fs::temp_directory_path() / "yskn_mk_fast_verify_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);
    const std::string key = "test-hmac-secret-key-0123456789ab";
    const std::vector<uint8_t> raw_sidecar = {'r', 'a', 'w', '-', 'd', 'a', 't', 'a', '-', '1', '2', '3'};
    write_all_bytes(tmp / "p.mkkv", blob, blob_len);
    write_all_bytes(tmp / "p.raw", raw_sidecar.data(), raw_sidecar.size());

    uint8_t csum_dig[32] = {};
    CHECK(mk_combined_page_checksum(raw_sidecar.data(), raw_sidecar.size(), blob, blob_len, csum_dig) == MK_OK,
          "combined checksum");
    auto make_signed_mf = [&](const std::string& chash, const std::string& csum, bool corrupt_hmac) {
      std::string base =
          "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
          "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1,\"valid_to_ts\":0,"
          "\"content_hash\":\"" + chash + "\",\"source_byte_ranges\":[[0,12]],"
          "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
          "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
          "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5,11,17,23],"
          "\"shape\":[4,4,4],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
          "\"position_contract\":\"rope_delta\",\"payload_reference\":\"p.mkkv\","
          "\"checksum\":\"" + csum + "\",\"enable_thinking\":false}";
      mk_manifest_t parsed{};
      CHECK(mk_manifest_parse(reinterpret_cast<const uint8_t*>(base.data()), base.size(), &parsed) == MK_OK,
            "parse mf for signing");
      uint8_t* canon = nullptr;
      size_t canon_len = 0;
      CHECK(mk_manifest_canonical_signing_json(&parsed, &canon, &canon_len) == MK_OK, "canon json");
      uint8_t mac[32] = {};
      CHECK(mk_hmac_sha256(reinterpret_cast<const uint8_t*>(key.data()), key.size(), canon, canon_len, mac) == MK_OK,
            "sign hmac");
      mk_free(canon);
      mk_manifest_free(&parsed);
      if (corrupt_hmac) mac[0] ^= 0xFFu;
      std::string signed_mf = base.substr(0, base.size() - 1) +
                              ",\"manifest_hmac_hex\":\"" + to_hex_lower(mac, 32u) + "\"}";
      return signed_mf;
    };

    const std::string good_ch = sha256_hex(raw_sidecar.data(), raw_sidecar.size());
    const std::string good_cs = to_hex_lower(csum_dig, 32u);
    MongrelKvConfig mcfg;
    mcfg.allowed_dirs.push_back(tmp.string());
    mcfg.hmac_key_raw = key;
    MongrelKvRequest mreq;
    mreq.page_path = "p.mkkv";
    mreq.expected_crc32 = mongrelkv_crc32(blob, blob_len);
    mreq.expected_sha256_hex = sha256_hex(blob, blob_len);

    // Valid signed bundle -> PASS
    write_text(tmp / "p.manifest.json", make_signed_mf(good_ch, good_cs, false));
    StagedMongrelKv out_ok;
    CHECK(mongrelkv_load_and_stage(mcfg, mreq, out_ok, err), "fast signed bundle must pass: " + err);

    // Bad HMAC -> FAIL
    write_text(tmp / "p.manifest.json", make_signed_mf(good_ch, good_cs, true));
    CHECK(!mongrelkv_load_and_stage(mcfg, mreq, out_ok, err), "corrupted HMAC must fail closed");

    // Bad content_hash (valid HMAC over tampered content_hash) -> FAIL
    std::string bad_ch = good_ch;
    bad_ch[0] = (bad_ch[0] == 'a') ? 'b' : 'a';
    write_text(tmp / "p.manifest.json", make_signed_mf(bad_ch, good_cs, false));
    CHECK(!mongrelkv_load_and_stage(mcfg, mreq, out_ok, err), "tampered .raw content_hash must fail closed");

    // Bad combined checksum -> FAIL
    std::string bad_cs = good_cs;
    bad_cs[0] = (bad_cs[0] == 'a') ? 'b' : 'a';
    write_text(tmp / "p.manifest.json", make_signed_mf(good_ch, bad_cs, false));
    CHECK(!mongrelkv_load_and_stage(mcfg, mreq, out_ok, err), "tampered combined checksum must fail closed");

    // Bad expected_crc32 / expected_sha256_hex -> FAIL
    write_text(tmp / "p.manifest.json", make_signed_mf(good_ch, good_cs, false));
    {
      MongrelKvRequest bad_crc = mreq;
      bad_crc.expected_crc32 = *mreq.expected_crc32 ^ 1u;
      CHECK(!mongrelkv_load_and_stage(mcfg, bad_crc, out_ok, err), "mismatched expected_crc32 must fail closed");
      MongrelKvRequest bad_sha = mreq;
      bad_sha.expected_sha256_hex[0] = (bad_sha.expected_sha256_hex[0] == '0') ? '1' : '0';
      CHECK(!mongrelkv_load_and_stage(mcfg, bad_sha, out_ok, err), "mismatched expected_sha256 must fail closed");
    }

    // Missing .raw sidecar -> FAIL
    fs::remove(tmp / "p.raw", ec);
    CHECK(!mongrelkv_load_and_stage(mcfg, mreq, out_ok, err), "missing .raw sidecar must fail closed");

    fs::remove_all(tmp, ec);
    mk_free(blob);
  }
}

void test_scope_8_generic_global_30l_60l_e2b() {
  auto build_scope8 = [](uint16_t ver, uint16_t n_kv, uint32_t n_tok, const std::vector<uint16_t>& lids,
                         uint16_t hd, uint8_t v1_is_glob = 1u) {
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
    std::vector<uint8_t> out;
    out.insert(out.end(), {'M', 'K', 'K', 'V'});
    w16(out, ver);
    out.push_back(8u);
    out.push_back(ver == 1u ? 0u : 0xFFu);
    w16(out, 0u);
    w16(out, n_kv);
    w32(out, n_tok);
    w16(out, static_cast<uint16_t>(lids.size()));
    w16(out, 0u);
    const uint32_t dlen = n_tok * static_cast<uint32_t>(n_kv) * static_cast<uint32_t>(hd) * 2u;
    for (uint16_t lid : lids) {
      w16(out, lid);
      w16(out, hd);
      if (ver == 1u) {
        out.push_back(v1_is_glob);
        out.push_back(0u);
      } else {
        out.push_back(1u);
        out.push_back(0u);
        out.push_back(0u);
        out.push_back(0u);
      }
      w32(out, dlen);
      w32(out, dlen);
      w32(out, 0u);
      w32(out, 0u);
      for (uint32_t i = 0; i < dlen * 2u; i += 2u) {
        out.push_back(0x80u);
        out.push_back(0x3Fu);
      }
    }
    return out;
  };

  // Gemma 4 30L (2 global KV heads / 8 SWA), 60L (4 global / 16 SWA), E2B (1 global)
  auto run_case = [&](const char* label, uint16_t ver, uint16_t gl_kvh, uint16_t sl_kvh,
                      size_t total_layers, const std::vector<uint16_t>& gl_lids) {
    const auto wire = build_scope8(ver, gl_kvh, 2u, gl_lids, 512u);
    StagedMongrelKv staged;
    std::string err;
    CHECK(mongrelkv_stage_wire_bytes(wire.data(), wire.size(), /*pos_offset=*/16, /*captured_origin=*/0, staged, err),
          std::string(label) + ": stage scope_id=8 failed: " + err);
    CHECK(staged.format == MK_FORMAT_MKKV && !staged.mkkv.has_local_swa_layers &&
              staged.mkkv.is_sparse_global_only && staged.mkkv.layers.size() == gl_lids.size(),
          std::string(label) + ": scope_id=8 metadata mismatch");
    std::vector<bool> sched(total_layers, false);
    for (uint16_t lid : gl_lids) sched[lid] = true;
    bool any_swa = false, any_uncov_swa = false;
    CHECK(mongrelkv_validate_gemma4_coverage(staged.mkkv, sched, gl_kvh, 512u, sl_kvh, 256u, any_swa, any_uncov_swa,
                                             err),
          std::string(label) + ": coverage check failed: " + err);
    CHECK(!any_swa && any_uncov_swa, std::string(label) + ": expected sparse global-only");
    // Truncated global layer set (24L subset) MUST fail closed on 30L/60L!
    if (gl_lids.size() > 4u) {
      std::vector<uint16_t> sub(gl_lids.begin(), gl_lids.begin() + 4);
      const auto wire_sub = build_scope8(ver, gl_kvh, 2u, sub, 512u);
      StagedMongrelKv sub_staged;
      CHECK(mongrelkv_stage_wire_bytes(wire_sub.data(), wire_sub.size(), 0, 0, sub_staged, err),
            std::string(label) + ": stage sub failed");
      CHECK(!mongrelkv_validate_gemma4_coverage(sub_staged.mkkv, sched, gl_kvh, 512u, sl_kvh, 256u, any_swa,
                                                any_uncov_swa, err),
            std::string(label) + ": incomplete global layers must fail closed");
    }
  };
  run_case("gemma4-30L-v2", 2u, 2u, 8u, 30u, {5, 11, 17, 23, 29});
  run_case("gemma4-60L-v1", 1u, 4u, 16u, 60u, {5, 11, 17, 23, 29, 35, 41, 47, 53, 59});
  run_case("gemma4-E2B-v2", 2u, 1u, 1u, 15u, {4, 9, 14});

  // Negative cases: non-ascending, v1 is_global=0, n_layers=0, n_layers=65
  std::string err;
  StagedMongrelKv bad_out;
  for (const auto& bad : {
           build_scope8(2u, 2u, 1u, {11, 5}, 64u),
           build_scope8(1u, 2u, 1u, {5, 11}, 64u, 0u),
           build_scope8(2u, 2u, 1u, {}, 64u),
       }) {
    CHECK(!mongrelkv_stage_wire_bytes(bad.data(), bad.size(), 0, 0, bad_out, err),
          "invalid scope_id=8 page must fail closed");
  }

  // Mixed-quant v2 scope_id=8 (BF16 + INT8_G32 + INT4_G32 in a single generic_global page) + zero-copy staging & negative check
  {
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
    const uint16_t lids[3] = {5u, 17u, 29u};
    const uint8_t qids[3] = {1u, 2u, 3u};  // BF16, INT8_G32, INT4_G32
    const uint32_t n_tok = 2u, n_kv = 2u, hd = 64u;
    const uint32_t n_el = n_tok * n_kv * hd;
    std::vector<uint8_t> mixed;
    mixed.insert(mixed.end(), {'M', 'K', 'K', 'V'});
    w16(mixed, 2u);
    mixed.push_back(8u);
    mixed.push_back(0xFFu);
    w16(mixed, 0u);
    w16(mixed, n_kv);
    w32(mixed, n_tok);
    w16(mixed, 3u);
    w16(mixed, 0u);
    size_t i8_k_off = 0u;
    for (int i = 0; i < 3; ++i) {
      const uint8_t q = qids[i];
      const uint32_t dlen = (q == 1u) ? (n_el * 2u) : (q == 2u ? n_el : (n_el / 2u));
      const uint32_t slen = (q == 1u) ? 0u : ((n_el / 32u) * 2u);
      w16(mixed, lids[i]);
      w16(mixed, hd);
      mixed.push_back(q);
      mixed.push_back(q == 1u ? 0u : 32u);
      mixed.push_back(0u);
      mixed.push_back(0u);
      w32(mixed, dlen);
      w32(mixed, dlen);
      w32(mixed, slen);
      w32(mixed, slen);
      if (q == 2u) i8_k_off = mixed.size();
      if (q == 1u) {
        for (uint32_t j = 0; j < dlen * 2u; j += 2u) {
          mixed.push_back(0x80u);
          mixed.push_back(0x3Eu);
        }
      } else {
        mixed.insert(mixed.end(), dlen * 2u, 0x11u);
        for (uint32_t j = 0; j < slen * 2u; j += 2u) {
          mixed.push_back(0x00u);
          mixed.push_back(0x38u);
        }
      }
    }
    StagedMongrelKv st;
    CHECK(mongrelkv_stage_wire_for_inject(mixed.data(), mixed.size(), 8, 0, st, err),
          "mixed-quant scope_id=8 zero-copy staging failed: " + err);
    CHECK(st.mkkv.layers.size() == 3u && st.mkkv.layers[0].quant == MK_MKKV_QUANT_BF16 &&
              st.mkkv.layers[1].quant == MK_MKKV_QUANT_INT8_G32 && st.mkkv.layers[2].quant == MK_MKKV_QUANT_INT4_G32 &&
              st.mkkv.is_sparse_global_only && !st.mkkv.has_local_swa_layers,
          "mixed-quant scope_id=8 layer quants/flags mismatch");
    for (size_t li = 0; li < 3u; ++li) {
      float row[64] = {};
      CHECK(mongrelkv_dequant_mkkv_row_f32(st.mkkv.raw_wire_base(), st.mkkv.layers[li], false, 0u, row, err),
            "mixed-quant scope_id=8 row decode failed: " + err);
      for (float v : row) CHECK(std::isfinite(v), "mixed-quant scope_id=8 decoded non-finite");
    }
    // Poison INT8_G32 layer with non-canonical -128 -> must fail closed!
    mixed[i8_k_off] = 0x80u;
    StagedMongrelKv st_bad;
    CHECK(!mongrelkv_stage_wire_for_inject(mixed.data(), mixed.size(), 8, 0, st_bad, err),
          "mixed-quant scope_id=8 non-canonical -128 must fail closed");
  }
}

void test_host_cache_safety_and_toctou(const fs::path& conf_dir) {
  const fs::path tmp = fs::temp_directory_path() / "yskn_mongrelkv_cache_safety_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  std::vector<uint8_t> valid_mkkv;
  CHECK(read_all_bytes(conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", valid_mkkv),
        "read mkkv_v2_mixed_l23q8_restq4.mkkv for cache test");
  const std::string key = "cache-test-hmac-secret-key-0123456789";
  const fs::path key_file = tmp / "hmac.key";
  write_text(key_file, key + "\n");
  fs::permissions(key_file, fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read,
                  fs::perm_options::replace);

  const std::string vo_sha(64, 'a');
  const fs::path bfp_file = tmp / "bfp.json";
  write_text(bfp_file,
             "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" + vo_sha +
                 "\",\"is_oscar_rv_folded\":true}");

  const std::vector<uint8_t> raw_side = {'c', 'a', 'c', 'h', 'e', '-', 'r', 'a', 'w'};
  auto sign_mf = [&](const std::string& page_name, const std::vector<uint8_t>& blob, int64_t vto) {
    uint8_t cdig[32] = {};
    CHECK(mk_combined_page_checksum(raw_side.data(), raw_side.size(), blob.data(), blob.size(), cdig) == MK_OK,
          "combined checksum");
    std::string base =
        "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
        "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1,\"valid_to_ts\":" +
        std::to_string(vto) + ",\"content_hash\":\"" + sha256_hex(raw_side.data(), raw_side.size()) +
        "\",\"source_byte_ranges\":[[0,9]],\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],"
        "\"byte_token_map\":[[0,0]],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
        "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5,11,17,23],"
        "\"shape\":[4,4,2],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
        "\"position_contract\":\"rope_delta\",\"payload_reference\":\"" + page_name + "\",\"checksum\":\"" +
        to_hex_lower(cdig, 32u) + "\",\"enable_thinking\":false,"
        "\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" +
        vo_sha + "\",\"is_oscar_rv_folded\":true}}";
    mk_manifest_t parsed{};
    CHECK(mk_manifest_parse(reinterpret_cast<const uint8_t*>(base.data()), base.size(), &parsed) == MK_OK,
          "parse cache mf");
    uint8_t* canon = nullptr;
    size_t canon_len = 0;
    CHECK(mk_manifest_canonical_signing_json(&parsed, &canon, &canon_len) == MK_OK, "canon cache mf");
    uint8_t mac[32] = {};
    CHECK(mk_hmac_sha256(reinterpret_cast<const uint8_t*>(key.data()), key.size(), canon, canon_len, mac) == MK_OK,
          "sign cache mf");
    mk_free(canon);
    mk_manifest_free(&parsed);
    return base.substr(0, base.size() - 1) + ",\"manifest_hmac_hex\":\"" + to_hex_lower(mac, 32u) + "\"}";
  };

  const fs::path page_path = tmp / "p1.mkkv";
  const fs::path raw_path = tmp / "p1.raw";
  const fs::path mf_path = tmp / "p1.manifest.json";
  write_all_bytes(page_path, valid_mkkv.data(), valid_mkkv.size());
  write_all_bytes(raw_path, raw_side.data(), raw_side.size());
  write_text(mf_path, sign_mf("p1.mkkv", valid_mkkv, 0));

  MongrelKvConfig cfg;
  cfg.allowed_dirs.push_back(tmp.string());
  cfg.hmac_key_file = key_file.string();
  cfg.base_fingerprint_file = bfp_file.string();
  cfg.digest_cache_max_entries = 2u;

  MongrelKvRequest req;
  req.page_path = "p1.mkkv";
  req.expected_crc32 = mongrelkv_crc32(valid_mkkv.data(), valid_mkkv.size());
  req.expected_sha256_hex = sha256_hex(valid_mkkv.data(), valid_mkkv.size());
  req.expected_is_oscar_rv_folded = true;

  StagedMongrelKv out;
  std::string err;

  // 1. Failed 0644 HMAC key load MUST NOT be cached; retry after chmod 0600 succeeds!
  CHECK(!mongrelkv_load_and_stage(cfg, req, out, err), "0644 HMAC key must fail");
  fs::permissions(key_file, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
  CHECK(mongrelkv_load_and_stage(cfg, req, out, err), "0600 HMAC retry must succeed: " + err);

  MongrelKvCacheStats st{};
  CHECK(mongrelkv_host_cache_stats(cfg, st), "stats available after load");
  CHECK(st.hmac_loads == 1u && st.base_fp_loads == 1u && st.digest_misses == 1u && st.digest_hits == 0u &&
            st.immutable_hits == 0u && st.immutable_misses == 0u,
        "unexpected stats after first load");

  // 2. Second load hits TOCTOU-safe digest cache without re-reading HMAC or base_fingerprint files!
  CHECK(mongrelkv_load_and_stage(cfg, req, out, err), "second load failed: " + err);
  CHECK(mongrelkv_host_cache_stats(cfg, st), "stats available");
  CHECK(st.hmac_loads == 1u && st.base_fp_loads == 1u && st.digest_hits == 1u && st.digest_misses == 1u,
        "second load must hit digest cache and keep hmac_loads/base_fp_loads == 1");

  // 3. Same-mtime, same-size in-place overwrite of .mkkv MUST MISS digest cache and FAIL CLOSED!
  {
    const auto orig_mtime = fs::last_write_time(page_path);
    std::vector<uint8_t> tampered = valid_mkkv;
    tampered.back() ^= 0xFFu;
    CHECK(tampered.size() == valid_mkkv.size(), "same-size tamper");
    write_all_bytes(page_path, tampered.data(), tampered.size());
    fs::last_write_time(page_path, orig_mtime);

    MongrelKvRequest no_dig_req;
    no_dig_req.page_path = "p1.mkkv";
    no_dig_req.expected_is_oscar_rv_folded = true;
    CHECK(!mongrelkv_load_and_stage(cfg, no_dig_req, out, err),
          "same-mtime/same-size in-place .mkkv tamper MUST miss digest cache and fail closed");
    // Restore original page
    write_all_bytes(page_path, valid_mkkv.data(), valid_mkkv.size());
    fs::last_write_time(page_path, orig_mtime);
  }

  // 4. Same-mtime overwrite of manifest to expired valid_to_ts MUST MISS and FAIL CLOSED!
  {
    const auto orig_mf_mtime = fs::last_write_time(mf_path);
    write_text(mf_path, sign_mf("p1.mkkv", valid_mkkv, 1000));
    fs::last_write_time(mf_path, orig_mf_mtime);
    CHECK(!mongrelkv_load_and_stage(cfg, req, out, err),
          "same-mtime expired manifest tamper MUST miss digest cache and fail closed");
    write_text(mf_path, sign_mf("p1.mkkv", valid_mkkv, 0));
    fs::last_write_time(mf_path, orig_mf_mtime);
  }

  // 5. Opt-in immutable_page_cache: hit skips disk, enforces tenant isolation & per-request checks, respects invalidate_caches()!
  MongrelKvConfig icfg;
  icfg.allowed_dirs.push_back(tmp.string());
  icfg.hmac_key_file = key_file.string();
  icfg.base_fingerprint_file = bfp_file.string();
  icfg.immutable_page_cache = true;
  icfg.immutable_cache_max_entries = 2u;

  MongrelKvRequest ireq = req;
  ireq.tenant_id = "tenant-alpha";
  CHECK(mongrelkv_load_and_stage(icfg, ireq, out, err), "immutable load #1 failed: " + err);
  CHECK(mongrelkv_host_cache_stats(icfg, st) && st.immutable_misses == 1u && st.immutable_hits == 0u,
        "expected immutable miss on load #1");

  // Remove page file from disk to prove load #2 serves strictly from opt-in immutable cache!
  fs::remove(page_path, ec);
  CHECK(mongrelkv_load_and_stage(icfg, ireq, out, err), "immutable load #2 hit failed: " + err);
  CHECK(mongrelkv_host_cache_stats(icfg, st) && st.immutable_hits == 1u, "expected immutable hit on load #2");

  // Per-request CRC32 mismatch MUST STILL fail closed on an immutable cache hit!
  {
    MongrelKvRequest bad_crc = ireq;
    bad_crc.expected_crc32 = *ireq.expected_crc32 ^ 1u;
    CHECK(!mongrelkv_load_and_stage(icfg, bad_crc, out, err),
          "wrong expected_crc32 must fail closed even on immutable cache hit");
  }
  // Distinct tenant_id MUST MISS immutable cache (and fail because file was removed)!
  {
    MongrelKvRequest other_tenant = ireq;
    other_tenant.tenant_id = "tenant-beta";
    CHECK(!mongrelkv_load_and_stage(icfg, other_tenant, out, err),
          "distinct tenant_id must NOT hit another tenant's immutable cache entry");
  }
  // invalidate_caches() clears immutable cache so same tenant now misses disk!
  icfg.invalidate_caches();
  CHECK(!mongrelkv_load_and_stage(icfg, ireq, out, err),
        "after invalidate_caches(), missing file must fail closed");
  // Restore file -> succeeds again and reloads HMAC/bfp cleanly!
  write_all_bytes(page_path, valid_mkkv.data(), valid_mkkv.size());
  CHECK(mongrelkv_load_and_stage(icfg, ireq, out, err), "reload after invalidate_caches() failed: " + err);

  fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
  test_fast_crc32_and_sha256_parity();
  test_raw_wire_staging_and_fast_packers_parity();
  test_native_packers_and_transposes();
  test_gemma4_coverage_and_qwen4_slot_indexing();
  test_scope_8_generic_global_30l_60l_e2b();
  const fs::path conf = find_conformance_dir();
  if (!conf.empty()) {
    std::printf("test_mongrelkv_core: running conformance + security suite against %s\n", conf.string().c_str());
    test_official_conformance(conf);
    test_security_adversarial(conf);
    test_host_cache_safety_and_toctou(conf);
  } else {
    std::printf("test_mongrelkv_core: MONGRELKV_CONFORMANCE_DIR not found; ran native packer tests only\n");
  }
  if (g_failures > 0) {
    std::fprintf(stderr, "test_mongrelkv_core: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mongrelkv_core: ALL PASSED\n");
  return 0;
}
