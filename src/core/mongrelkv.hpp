// SPDX-License-Identifier: Apache-2.0
// Fail-closed Mindfall MongrelKV staging, security verification, RoPE rebasing, and native YASAKANI layout packers.
// Consumes the canonical <mongrelkv.h> codec and src/kv/rotg4_codec.cuh directly (zero duplicated codec math).
#pragma once

#include <mongrelkv.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace yskn::core {

constexpr size_t kMongrelKvMaxPageBytes = 1024ull * 1024ull * 1024ull;
constexpr size_t kMongrelKvMaxInlineBytes = 32u * 1024u * 1024u;
constexpr size_t kMongrelKvMaxManifestBytes = 4u * 1024u * 1024u;

struct MongrelKvHostCache;

struct MongrelKvCacheStats {
  uint64_t digest_hits = 0;
  uint64_t digest_misses = 0;
  uint64_t immutable_hits = 0;
  uint64_t immutable_misses = 0;
  uint64_t hmac_loads = 0;
  uint64_t base_fp_loads = 0;
  size_t digest_entries = 0;
  size_t digest_bytes = 0;
  size_t immutable_entries = 0;
  size_t immutable_bytes = 0;
};

struct MongrelKvConfig {
  std::vector<std::string> allowed_dirs;
  std::string hmac_key_file;
  std::string hmac_key_raw;
  std::string base_fingerprint_file;
  std::string expected_vo_basis_sha256;
  std::optional<bool> expected_is_oscar_rv_folded;
  std::string expected_system_prompt_sha256;
  bool require_system_prompt_sha256 = false;
  bool require_base_fingerprint = false;
  bool allow_inline = false;
  size_t max_inline_bytes = kMongrelKvMaxInlineBytes;
  bool immutable_page_cache = false;
  size_t digest_cache_max_entries = 256u;
  size_t digest_cache_max_bytes = 64u * 1024u * 1024u;
  size_t immutable_cache_max_entries = 128u;
  size_t immutable_cache_max_bytes = 64u * 1024u * 1024u;
  mutable std::shared_ptr<MongrelKvHostCache> host_cache;

  bool enabled() const noexcept { return !allowed_dirs.empty() || allow_inline; }
  void invalidate_caches() const;
};

bool mongrelkv_host_cache_stats(const MongrelKvConfig& cfg, MongrelKvCacheStats& out) noexcept;

struct MongrelKvBaseFingerprint {
  std::string vo_basis_sha256;
  bool is_oscar_rv_folded = false;
};

struct MongrelKvManifest {
  std::string system_prompt_sha256;
  std::string content_hash;
  std::string checksum;
  std::string vo_basis_sha256;
  std::optional<bool> is_oscar_rv_folded;
  bool has_base_fingerprint = false;
  int64_t captured_token_origin = 0;
  std::optional<int64_t> valid_from_ts;
  std::optional<int64_t> valid_to_ts;
  std::string hmac_sha256;
};

struct MongrelKvRequest {
  std::string page_path;
  std::string inline_b64;
  std::string manifest_path;
  int64_t pos_offset = 0;
  std::string expected_sha256_hex;
  std::optional<uint32_t> expected_crc32;
  std::string expected_system_prompt_sha256;
  std::string expected_base_fingerprint_hex;
  std::optional<bool> expected_is_oscar_rv_folded;
  std::string tenant_id;
  std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_model_fp;
  std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_tokenizer_fp;
  std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_adapter_fp;
  std::vector<int32_t> prefix_tokens;

  bool active() const noexcept { return !page_path.empty() || !inline_b64.empty(); }
};

struct StagedMkkvLayer {
  uint16_t layer_id = 0;
  uint16_t head_dim = 0;
  bool is_global = false;
  mk_mkkv_quant_t quant = MK_MKKV_QUANT_BF16;
  std::vector<float> k_f32;  // [n_tokens, n_kv_heads, head_dim] (populated when expanded)
  std::vector<float> v_f32;  // [n_tokens, n_kv_heads, head_dim] (populated when expanded)
  // Optional compact raw-wire byte offsets into StagedMkkvPage::raw_wire_base() (copy/move-safe).
  size_t k_raw_off = 0;
  size_t k_raw_len = 0;
  size_t v_raw_off = 0;
  size_t v_raw_len = 0;
  size_t k_scales_off = 0;
  size_t k_scales_len = 0;
  size_t v_scales_off = 0;
  size_t v_scales_len = 0;
};

struct StagedMkkvPage {
  uint32_t version = 0;
  uint32_t scope = 0;
  uint16_t n_kv_heads = 0;
  uint32_t n_tokens = 0;
  int64_t captured_token_origin = 0;
  bool has_local_swa_layers = false;
  bool is_sparse_global_only = false;
  bool has_raw_wire = false;
  bool wire_validated_finite = false;
  bool f32_validated_finite = false;
  const uint8_t* borrowed_wire_ptr = nullptr;
  size_t borrowed_wire_len = 0;
  std::vector<uint8_t> wire_owner;
  std::vector<StagedMkkvLayer> layers;

  const uint8_t* raw_wire_base() const noexcept {
    return borrowed_wire_ptr ? borrowed_wire_ptr : (wire_owner.empty() ? nullptr : wire_owner.data());
  }
};

struct StagedMhspLayer {
  mk_mhsp_layer_row_t row{};
  std::vector<uint8_t> k_bytes;
  std::vector<uint8_t> v_bytes;
  std::vector<float> indexer_ring;
  std::vector<float> indexer_pooled_keys;
  std::vector<float> gdn_conv_state;
  std::vector<float> gdn_state;
};

struct StagedMhspPage {
  mk_hybrid_envelope_t envelope{};
  mk_mhsp_header_t header{};
  std::vector<StagedMhspLayer> layers;
  std::vector<float> ple_conv;
  std::vector<int32_t> tok_hist;
  std::vector<float> last_h_nextn;
};

struct StagedMongrelKv {
  mk_format_t format = MK_FORMAT_UNKNOWN;
  uint32_t crc32 = 0;
  std::string page_sha256_hex;
  std::string cache_salt;
  int64_t pos_offset = 0;
  std::optional<MongrelKvManifest> manifest;
  StagedMkkvPage mkkv;
  StagedMhspPage mhsp;
};

// Hardware-accelerated IEEE 802.3 CRC32 (0xEDB88320, PCLMULQDQ / ARM64 CRC / slicing-by-8)
// and FIPS 180-4 SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / scalar), bit-exact with <mongrelkv.h>.
struct MongrelKvSha256Ctx {
  uint32_t state[8] = {};
  uint64_t total_bits = 0;
  uint8_t buf[64] = {};
  size_t buf_len = 0;
};

uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept;
uint32_t mongrelkv_crc32(const uint8_t* data, size_t len) noexcept;
const char* mongrelkv_crc32_backend_name() noexcept;

void mongrelkv_sha256_init(MongrelKvSha256Ctx& ctx) noexcept;
void mongrelkv_sha256_update(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len) noexcept;
void mongrelkv_sha256_final(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES]) noexcept;
void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) noexcept;
const char* mongrelkv_sha256_backend_name() noexcept;

// Normative spec/SECURITY.md §5 cache salt & caller-salt escaping.
std::string mongrelkv_compute_cache_salt(const std::string& tenant_id,
                                         uint32_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& base_fingerprint,
                                         const std::vector<std::string>& page_sha256s);
std::string mongrelkv_escape_standard_cache_salt(const std::string& caller_salt);

// Strict base64 & JSON helpers (strict boolean validation).
bool mongrelkv_decode_base64(const std::string& b64, size_t max_bytes, std::vector<uint8_t>& out, std::string& err);
bool mongrelkv_parse_base_fingerprint_json(const std::string& text, MongrelKvBaseFingerprint& out, std::string& err);
bool mongrelkv_parse_manifest_json(const std::string& text, MongrelKvManifest& out, std::string& err);

// Confined POSIX disk read across allowlisted roots (O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, S_ISREG, component-wise no symlinks).
bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs,
                                   const std::string& rel_path,
                                   size_t max_bytes,
                                   std::vector<uint8_t>& out,
                                   std::string& err,
                                   std::string* matched_dir = nullptr);

// Phase-1 fail-closed load, security/integrity/provenance verification, and canonical wire decode.
// Fails closed on CHSP (UnsupportedArchitecture on YASAKANI).
bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg,
                              const MongrelKvRequest& req,
                              StagedMongrelKv& out,
                              std::string& err);

// Direct staging from verified raw wire bytes (used by C ABI after Python/host security checks or inline decode).
// Set compute_digests=true only if the caller inspects out.crc32 / out.page_sha256_hex / out.cache_salt.
bool mongrelkv_stage_wire_bytes(const uint8_t* raw,
                                size_t raw_len,
                                int64_t pos_offset,
                                int64_t captured_token_origin,
                                StagedMongrelKv& out,
                                std::string& err,
                                bool compute_digests = false);

// Zero-copy wire staging for scoped C ABI injection (caller must keep `raw` alive through inject_mongrel_kv).
// Avoids redundant digest recomputation, wire copies, and eager 256 MiB FP32 expansion on MKKV pages.
bool mongrelkv_stage_wire_for_inject(const uint8_t* raw,
                                     size_t raw_len,
                                     int64_t pos_offset,
                                     int64_t captured_token_origin,
                                     StagedMongrelKv& out,
                                     std::string& err);

// FP64 RoPE rebasing wrapper over canonical mk_rope_rebase_keys_f32 with spec/MKKV-v2.md §6 fail-closed guards.
bool mongrelkv_rebase_mkkv_rope(StagedMkkvPage& page,
                                int64_t pos_offset,
                                mk_rope_style_t style,
                                size_t rope_dim,
                                double rope_base,
                                double freq_scale,
                                bool has_k_norm_after_rope,
                                double yarn_ext_factor,
                                std::string& err);

// Precompute Gemma 4 proportional FP64 RoPE cos/sin table (head_dim=512, rope_dim=128) and apply in-place to 1 K head.
bool mongrelkv_build_gemma4_rope_table(int64_t delta_pos,
                                       double rope_base,
                                       double cos_tbl[64],
                                       double sin_tbl[64],
                                       std::string& err);
bool mongrelkv_apply_gemma4_rope_512(float k512[512],
                                     const double cos_tbl[64],
                                     const double sin_tbl[64],
                                     std::string& err);

// Direct single-head MKKV / MHSP row decoders (avoids full-layer FP32 expansion while keeping exact finiteness checks).
bool mongrelkv_dequant_mkkv_row_f32(const uint8_t* wire_base,
                                    const StagedMkkvLayer& lv,
                                    bool is_v,
                                    size_t row_idx,
                                    float* out_f32,
                                    std::string& err);
bool mongrelkv_copy_mkkv_bf16_row(const uint8_t* wire_base,
                                  const StagedMkkvLayer& lv,
                                  bool is_v,
                                  size_t row_idx,
                                  uint16_t* out_bf16,
                                  std::string& err);
bool mongrelkv_validate_mkkv_row_wire(const uint8_t* wire_base,
                                      const StagedMkkvLayer& lv,
                                      bool is_v,
                                      size_t row_idx,
                                      std::string& err);
bool mongrelkv_dequant_hybrid_kv_row_f32(const uint8_t* raw,
                                         uint8_t kv_type,
                                         size_t row_idx,
                                         size_t head_dim,
                                         float* out_f32,
                                         std::string& err);
bool mongrelkv_hybrid_kv_row_to_bf16(const uint8_t* raw,
                                     uint8_t kv_type,
                                     size_t row_idx,
                                     size_t head_dim,
                                     uint16_t* out_bf16,
                                     std::string& err);

// ---- Pure-Host Native YASAKANI Layout & 4-bit RotG4 Packers (0-ULP parity with GPU kernels) ----

// Gemma 4 global layer (head_dim = 512): packs one FP32 head into two 256-dim RotG4 blocks (256B payload, 8 uint16 scales)
// AND optionally exact un-rotated BF16 (512 uint16, pass nullptr when outside sink/ring).
bool mongrelkv_pack_gemma4_rotg4_512(const float* src512,
                                     uint8_t out_pay256[256],
                                     uint16_t out_scl8[8],
                                     uint16_t* out_bf16_512,
                                     std::string& err);
// In-place variant mutating a pre-validated finite stack buffer `x512[512]` (zero extra copy / finiteness rescan).
bool mongrelkv_pack_gemma4_rotg4_512_inplace(float x512[512],
                                             uint8_t out_pay256[256],
                                             uint16_t out_scl8[8],
                                             uint16_t* out_bf16_512,
                                             bool already_finite,
                                             std::string& err);

// Qwen4 QSA layer (head_dim = 256): packs one FP32 head into Qwen4 RotG4-256 (128B payload, uint64 scale)
// AND optionally exact FWHT-rotated BF16 (256 uint16, pass nullptr when outside sink/ring; matches q4_qsa_rotg4.cu:368-406).
bool mongrelkv_pack_qwen4_rotg4_256(const float* src256,
                                    uint8_t out_pay128[128],
                                    uint64_t& out_scl,
                                    uint16_t* out_rot_bf16_256,
                                    std::string& err);
// In-place variant mutating a pre-validated finite stack buffer `x256[256]` (zero extra copy / finiteness rescan).
bool mongrelkv_pack_qwen4_rotg4_256_inplace(float x256[256],
                                            uint8_t out_pay128[128],
                                            uint64_t& out_scl,
                                            uint16_t* out_rot_bf16_256,
                                            bool already_finite,
                                            std::string& err);

// Qwen4 QSA layer (head_dim = 256, BF16 mode): strict finite FP32 -> BF16 conversion.
bool mongrelkv_pack_qwen4_bf16_256(const float* src256, uint16_t out_bf16_256[256], std::string& err);

// Qwen4 QSA FP8-E4M3 pooled indexer key row (128 dims): matches q4_qsa_rotg4.cu:505-514.
bool mongrelkv_pack_qwen4_idx_fp8_128(const float* src128,
                                      uint8_t out_fp8_128[128],
                                      float& out_scale,
                                      std::string& err);

// Qwen4 QSA circular 64-entry indexer ring -> running unpooled sum `tail_k[128]` + `tail_pos0` + `tail_len`.
bool mongrelkv_extract_qwen4_idx_tail(const std::vector<float>& ring,
                                      uint32_t n_pos,
                                      uint32_t pool_stride,
                                      uint32_t idx_hd,
                                      std::vector<float>& out_tail_k,
                                      int32_t& out_tail_pos0,
                                      int32_t& out_tail_len,
                                      std::string& err);

// Qwen4 MHSP GDN recurrent state: [NV, DV, DK] -> YASAKANI [NV, DK, DV] (exact transpose per head).
bool mongrelkv_mhsp_gdn_state_to_qwen4(const float* src_nv_dv_dk,
                                       size_t nv,
                                       size_t dv,
                                       size_t dk,
                                       float* dst_nv_dk_dv,
                                       std::string& err);

// Qwen4 MHSP GDN conv_state: [dconv-1, C] -> YASAKANI [C, dconv-1].
bool mongrelkv_mhsp_gdn_conv_to_qwen4(const float* src_k_c,
                                      size_t k_rows,
                                      size_t channels,
                                      float* dst_c_k,
                                      std::string& err);

// Qwen4 MHSP PLE conv_state: [ple_rows=9, C=8192] -> YASAKANI [C=8192, ple_rows=9].
bool mongrelkv_mhsp_ple_conv_to_qwen4(const float* src_rows_c,
                                      size_t rows,
                                      size_t channels,
                                      float* dst_c_rows,
                                      std::string& err);

// Gemma 4 MKKV layer coverage & symmetry validator: enforces lv.is_global == model_is_global,
// rejects duplicate layers, requires 100% global layer coverage, and requires SWA layers to be
// either all-covered or zero-covered (sparse global-only).
bool mongrelkv_validate_gemma4_coverage(const StagedMkkvPage& work,
                                        const std::vector<bool>& model_layer_is_global,
                                        uint16_t gl_kvh,
                                        uint16_t gl_hd,
                                        uint16_t sl_kvh,
                                        uint16_t sl_hd,
                                        bool& out_any_swa_in_page,
                                        bool& out_any_uncovered_swa,
                                        std::string& err);

// Qwen4 MHSP wire-order-independent slot indexer & tok_hist bounds validator: maps rows directly
// into model gdn_idx/qsa_idx slots (rejecting duplicates, OOB, or missing slots) and validates
// every tok_hist entry against [0, vocab_size).
bool mongrelkv_index_qwen4_mhsp_layers(const StagedMhspPage& page,
                                       const std::vector<int>& layer_gdn_idx,
                                       const std::vector<int>& layer_qsa_idx,
                                       int n_gdn_base,
                                       int n_qsa_base,
                                       int vocab_size,
                                       std::vector<const StagedMhspLayer*>& out_gdn_by_slot,
                                       std::vector<const StagedMhspLayer*>& out_qsa_by_slot,
                                       std::string& err);

}  // namespace yskn::core
