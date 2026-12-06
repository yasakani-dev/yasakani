// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_loop.hpp"
#include "q4_format.hpp"
#include "q4_quant_dev.cuh"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace yskn_q4 {
namespace {

using json = nlohmann::json;

inline void ck_loop(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("q4-loop CUDA error in ") + what + ": " + cudaGetErrorString(e));
  }
}

inline float bf16_u16_to_f32(uint16_t u) {
  uint32_t bits = uint32_t(u) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

class SafeTensorFile {
 public:
  explicit SafeTensorFile(const std::string& path) { open(path); }
  ~SafeTensorFile() { close(); }

  SafeTensorFile(const SafeTensorFile&) = delete;
  SafeTensorFile& operator=(const SafeTensorFile&) = delete;

  void open(const std::string& path) {
    close();
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) throw std::runtime_error("q4-loop: cannot open adapter " + path);
#ifdef _WIN32
    _fseeki64(fp_, 0, SEEK_END);
    const int64_t fsz = _ftelli64(fp_);
    _fseeki64(fp_, 0, SEEK_SET);
#else
    fseeko(fp_, 0, SEEK_END);
    const int64_t fsz = int64_t(ftello(fp_));
    fseeko(fp_, 0, SEEK_SET);
#endif
    if (fsz < 8) {
      close();
      throw std::runtime_error("q4-loop: truncated safetensors file " + path);
    }
    file_size_ = uint64_t(fsz);
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, fp_) != 1 || hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > file_size_) {
      close();
      throw std::runtime_error("q4-loop: invalid safetensors header in " + path);
    }
    std::string raw(size_t(hlen), 0);
    if (std::fread(raw.data(), 1, size_t(hlen), fp_) != size_t(hlen)) {
      close();
      throw std::runtime_error("q4-loop: truncated safetensors header in " + path);
    }
    hdr_ = json::parse(raw);
    if (!hdr_.is_object()) {
      close();
      throw std::runtime_error("q4-loop: safetensors header must be a JSON object");
    }
    data_base_ = 8ull + hlen;
  }

  void close() noexcept {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
  }

  bool has(const std::string& key) const {
    return key != "__metadata__" && hdr_.contains(key);
  }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    for (auto it = hdr_.begin(); it != hdr_.end(); ++it) {
      if (it.key() != "__metadata__") out.push_back(it.key());
    }
    std::sort(out.begin(), out.end());
    return out;
  }

  std::string dtype(const std::string& key) const {
    if (!has(key)) throw std::runtime_error("q4-loop: missing tensor " + key);
    return hdr_.at(key).at("dtype").get<std::string>();
  }

  std::vector<int64_t> shape(const std::string& key) const {
    if (!has(key)) throw std::runtime_error("q4-loop: missing tensor " + key);
    return hdr_.at(key).at("shape").get<std::vector<int64_t>>();
  }

  void read_raw(const std::string& key, void* dst, size_t expected_bytes) const {
    if (!has(key)) throw std::runtime_error("q4-loop: missing tensor " + key);
    const json& info = hdr_.at(key);
    const auto offs = info.at("data_offsets").get<std::vector<uint64_t>>();
    if (offs.size() != 2 || offs[1] < offs[0]) {
      throw std::runtime_error("q4-loop: invalid data_offsets for " + key);
    }
    const uint64_t span = offs[1] - offs[0];
    if (span != expected_bytes || data_base_ + offs[1] > file_size_) {
      throw std::runtime_error("q4-loop: byte size/bounds mismatch for " + key);
    }
#ifdef _WIN32
    _fseeki64(fp_, static_cast<long long>(data_base_ + offs[0]), SEEK_SET);
#else
    fseeko(fp_, static_cast<off_t>(data_base_ + offs[0]), SEEK_SET);
#endif
    if (expected_bytes > 0 && std::fread(dst, 1, expected_bytes, fp_) != expected_bytes) {
      throw std::runtime_error("q4-loop: read failed for " + key);
    }
  }

  std::vector<float> read_f32(const std::string& key, size_t expected_numel) const {
    const std::string dt = dtype(key);
    const auto sh = shape(key);
    size_t numel = 1;
    for (int64_t d : sh) {
      if (d <= 0) throw std::runtime_error("q4-loop: non-positive dim in " + key);
      numel *= size_t(d);
    }
    if (numel != expected_numel) {
      throw std::runtime_error("q4-loop: numel mismatch for " + key);
    }
    std::vector<float> out(numel);
    if (dt == "F32") {
      read_raw(key, out.data(), numel * sizeof(float));
    } else if (dt == "BF16") {
      std::vector<uint16_t> tmp(numel);
      read_raw(key, tmp.data(), numel * sizeof(uint16_t));
      for (size_t i = 0; i < numel; ++i) out[i] = bf16_u16_to_f32(tmp[i]);
    } else {
      throw std::runtime_error("q4-loop: unsupported dtype " + dt + " for " + key);
    }
    return out;
  }

 private:
  std::FILE* fp_ = nullptr;
  uint64_t file_size_ = 0;
  uint64_t data_base_ = 0;
  json hdr_;
};

void* loop_alloc_gpu(Q4LoopState& st, size_t bytes, bool zero = false) {
  void* p = nullptr;
  const size_t sz = std::max<size_t>(bytes, 256);
  ck_loop(cudaMalloc(&p, sz), "cudaMalloc");
  st.allocs.push_back(p);
  st.vram_bytes += sz;
  if (zero) ck_loop(cudaMemset(p, 0, sz), "cudaMemset");
  return p;
}

float* loop_upload_f32(Q4LoopState& st, const std::vector<float>& vals) {
  const size_t nb = vals.size() * sizeof(float);
  float* dp = static_cast<float*>(loop_alloc_gpu(st, nb));
  ck_loop(cudaMemcpy(dp, vals.data(), nb, cudaMemcpyHostToDevice), "upload f32");
  return dp;
}

Q4Weight loop_upload_mat_t(Q4LoopState& st, const SafeTensorFile& rf,
                           const std::string& name, int64_t in_dim, int64_t out_dim, bool& is_f32) {
  const auto sh = rf.shape(name);
  if (sh.size() != 2 || sh[0] != in_dim || sh[1] != out_dim) {
    throw std::runtime_error("q4-loop: 2D shape mismatch for " + name);
  }
  const std::string dt = rf.dtype(name);
  Q4Weight w{};
  w.rows = int(out_dim);
  w.cols = int(in_dim);
  if (dt == "BF16") {
    is_f32 = false;
    w.dtype = DT_BF16;
    std::vector<uint16_t> src(size_t(in_dim) * size_t(out_dim));
    std::vector<uint16_t> dst(size_t(out_dim) * size_t(in_dim));
    rf.read_raw(name, src.data(), src.size() * sizeof(uint16_t));
    for (int64_t r = 0; r < in_dim; ++r) {
      for (int64_t c = 0; c < out_dim; ++c) {
        dst[size_t(c) * size_t(in_dim) + size_t(r)] = src[size_t(r) * size_t(out_dim) + size_t(c)];
      }
    }
    const size_t nb = dst.size() * sizeof(uint16_t);
    void* dp = loop_alloc_gpu(st, nb);
    ck_loop(cudaMemcpy(dp, dst.data(), nb, cudaMemcpyHostToDevice), "upload mat bf16");
    w.data = dp;
  } else if (dt == "F32") {
    is_f32 = true;
    w.dtype = DT_F32;
    std::vector<float> src(size_t(in_dim) * size_t(out_dim));
    std::vector<float> dst(size_t(out_dim) * size_t(in_dim));
    rf.read_raw(name, src.data(), src.size() * sizeof(float));
    for (int64_t r = 0; r < in_dim; ++r) {
      for (int64_t c = 0; c < out_dim; ++c) {
        dst[size_t(c) * size_t(in_dim) + size_t(r)] = src[size_t(r) * size_t(out_dim) + size_t(c)];
      }
    }
    const size_t nb = dst.size() * sizeof(float);
    void* dp = loop_alloc_gpu(st, nb);
    ck_loop(cudaMemcpy(dp, dst.data(), nb, cudaMemcpyHostToDevice), "upload mat f32");
    w.data = dp;
  } else {
    throw std::runtime_error("q4-loop: unsupported matrix dtype " + dt + " for " + name);
  }
  return w;
}

float* read_gate_tanh_or_raw(Q4LoopState& st, const SafeTensorFile& rf,
                             const std::string& tanh_key, const std::string& raw_key,
                             size_t numel, bool one_plus, bool apply_tanh_to_raw) {
  if (rf.has(tanh_key)) {
    return loop_upload_f32(st, rf.read_f32(tanh_key, numel));
  }
  std::vector<float> v = rf.read_f32(raw_key, numel);
  if (apply_tanh_to_raw) {
    for (float& x : v) {
      x = one_plus ? (1.0f + std::tanh(x - 1.0f)) : std::tanh(x);
    }
  }
  return loop_upload_f32(st, v);
}

// ---------------------------------------------------------------------------
// CUDA Kernels
// ---------------------------------------------------------------------------
__global__ void k_q4_loop_think_mask(const int32_t* __restrict__ d_tokens, int T,
                                     int start_id, int end_id,
                                     int32_t* __restrict__ d_think_state,
                                     int32_t* __restrict__ d_row_mask,
                                     bool update_state) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || T <= 0) return;
  int cur = *d_think_state;
  for (int t = 0; t < T; ++t) {
    const int32_t tok = q4_ldca_i32(d_tokens + t);
    if (tok == start_id) cur = 1;
    else if (tok == end_id) cur = 0;
    d_row_mask[t] = cur;
  }
  if (update_state) *d_think_state = cur;
}

__global__ void k_q4_loop_think_commit(const int32_t* __restrict__ d_row_mask,
                                       const int32_t* __restrict__ d_n_commit,
                                       int32_t* __restrict__ d_think_state) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int n = min(8, q4_ldca_i32(d_n_commit));
  if (n > 0) *d_think_state = q4_ldca_i32(d_row_mask + (n - 1));
}

__global__ void k_q4_loop_cd(float* __restrict__ h_state, const float* __restrict__ h_prev,
                             float omega, const int32_t* __restrict__ row_mask,
                             int T, int C, int H, float eps, bool rms_match) {
  __shared__ float sh_m[16];
  __shared__ float sh_c[16];
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= T) return;
  if (row_mask && !q4_ldca_i32(row_mask + t)) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  const size_t base = (size_t(t) * size_t(C) + size_t(c)) * size_t(H);
  float* hr = h_state + base;
  const float* hp = h_prev + base;

  float scale = 1.0f;
  if (rms_match) {
    float ss_m = 0.0f;
    float ss_c = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
      const float m = q4_ldca_f32(hr + d);
      const float r = q4_ldca_f32(hp + d);
      const float cv = m + omega * (m - r);
      ss_m += m * m;
      ss_c += cv * cv;
    }
    for (int off = 16; off > 0; off >>= 1) {
      ss_m += __shfl_xor_sync(0xffffffffu, ss_m, off);
      ss_c += __shfl_xor_sync(0xffffffffu, ss_c, off);
    }
    if (lane == 0) {
      sh_m[warp] = ss_m;
      sh_c[warp] = ss_c;
    }
    __syncthreads();

    if (warp == 0) {
      float tm = (lane < nwarps) ? sh_m[lane] : 0.0f;
      float tc = (lane < nwarps) ? sh_c[lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) {
        tm += __shfl_xor_sync(0xffffffffu, tm, off);
        tc += __shfl_xor_sync(0xffffffffu, tc, off);
      }
      if (lane == 0) {
        sh_m[0] = sqrtf(tm / float(H) + eps) / sqrtf(tc / float(H) + eps);
      }
    }
    __syncthreads();
    scale = sh_m[0];
  }

  for (int d = tid; d < H; d += blockDim.x) {
    const float m = q4_ldca_f32(hr + d);
    const float r = q4_ldca_f32(hp + d);
    hr[d] = (m + omega * (m - r)) * scale;
  }
}

__global__ void k_q4_loop_grouped_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                                              float* __restrict__ out, int out_col_offset, int out_row_stride,
                                              int T, int C, int D, float eps, bool add_one) {
  __shared__ float sh_red[16];
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= T) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;

  const size_t xbase = (size_t(t) * size_t(C) + size_t(c)) * size_t(D);
  const size_t obase = size_t(t) * size_t(out_row_stride) + size_t(out_col_offset) + size_t(c) * size_t(D);
  const float* xp = x + xbase;
  const float* wp = w + size_t(c) * size_t(D);
  float* op = out + obase;

  float ss = 0.0f;
  for (int d = tid; d < D; d += blockDim.x) {
    const float v = q4_ldca_f32(xp + d);
    ss += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) sh_red[warp] = ss;
  __syncthreads();

  if (warp == 0) {
    float v = (lane < nwarps) ? sh_red[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sh_red[0] = rsqrtf(v / float(D) + eps);
  }
  __syncthreads();

  const float inv = sh_red[0];
  for (int d = tid; d < D; d += blockDim.x) {
    const float sc = add_one ? (1.0f + __ldg(wp + d)) : __ldg(wp + d);
    op[d] = q4_ldca_f32(xp + d) * inv * sc;
  }
}

__global__ void k_q4_loop_hc_workspace_entry(const float* __restrict__ anchor,
                                             const float* __restrict__ cat_ns,
                                             const float* __restrict__ delta,
                                             const float* __restrict__ gs_tanh,
                                             const float* __restrict__ gm_eff,
                                             float* __restrict__ out,
                                             int cat_row_stride,
                                             int T, int C, int H, float eps,
                                             bool delta_rms_match) {
  __shared__ float sh_a[16];
  __shared__ float sh_d[16];
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= T) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;

  const size_t base = (size_t(t) * size_t(C) + size_t(c)) * size_t(H);
  const size_t ns_base = size_t(t) * size_t(cat_row_stride) + size_t(c) * size_t(H);
  const size_t w_base = size_t(c) * size_t(H);

  const float* ap = anchor + base;
  const float* nsp = cat_ns + ns_base;
  const float* dp = delta + base;
  const float* gsp = gs_tanh + w_base;
  const float* gmp = gm_eff + w_base;
  float* op = out + base;

  float ss_a = 0.0f;
  float ss_d = 0.0f;
  for (int d = tid; d < H; d += blockDim.x) {
    const float av = q4_ldca_f32(ap + d);
    ss_a += av * av;
    if (delta_rms_match) {
      const float dv = q4_ldca_f32(dp + d);
      ss_d += dv * dv;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    ss_a += __shfl_xor_sync(0xffffffffu, ss_a, off);
    if (delta_rms_match) ss_d += __shfl_xor_sync(0xffffffffu, ss_d, off);
  }
  if (lane == 0) {
    sh_a[warp] = ss_a;
    if (delta_rms_match) sh_d[warp] = ss_d;
  }
  __syncthreads();

  if (warp == 0) {
    float ta = (lane < nwarps) ? sh_a[lane] : 0.0f;
    float td = (delta_rms_match && lane < nwarps) ? sh_d[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      ta += __shfl_xor_sync(0xffffffffu, ta, off);
      if (delta_rms_match) td += __shfl_xor_sync(0xffffffffu, td, off);
    }
    if (lane == 0) {
      const float rms_a = sqrtf(ta / float(H) + eps);
      sh_a[0] = rms_a;
      sh_d[0] = delta_rms_match ? (rms_a / sqrtf(td / float(H) + eps)) : 1.0f;
    }
  }
  __syncthreads();

  const float rms_a = sh_a[0];
  const float d_scale = sh_d[0];
  for (int d = tid; d < H; d += blockDim.x) {
    const float a = q4_ldca_f32(ap + d);
    const float s_hat = q4_ldca_f32(nsp + d) * rms_a;
    const float gs = __ldg(gsp + d);
    const float gm = __ldg(gmp + d);
    op[d] = a + gs * (s_hat - a) + gm * (q4_ldca_f32(dp + d) * d_scale);
  }
}

__global__ void k_q4_loop_hc_cross_mixer(float* __restrict__ x_state,
                                           const float* __restrict__ delta,
                                           const float* __restrict__ one_plus_dk_eff,
                                           const float* __restrict__ gamma_eff,
                                           int T, int C, int H, float eps,
                                           bool delta_rms_match) {
  __shared__ float sh_x[16];
  __shared__ float sh_d[16];
  const int c = blockIdx.x;
  const int t = blockIdx.y;
  if (c >= C || t >= T) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;

  const size_t base = (size_t(t) * size_t(C) + size_t(c)) * size_t(H);
  const size_t w_base = size_t(c) * size_t(H);
  float* xp = x_state + base;
  const float* dp = delta + base;
  const float* dkp = one_plus_dk_eff + w_base;
  const float* gp = gamma_eff + w_base;

  float d_scale = 1.0f;
  if (delta_rms_match) {
    float ss_x = 0.0f;
    float ss_d = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
      const float xv = q4_ldca_f32(xp + d);
      const float dv = q4_ldca_f32(dp + d);
      ss_x += xv * xv;
      ss_d += dv * dv;
    }
    for (int off = 16; off > 0; off >>= 1) {
      ss_x += __shfl_xor_sync(0xffffffffu, ss_x, off);
      ss_d += __shfl_xor_sync(0xffffffffu, ss_d, off);
    }
    if (lane == 0) {
      sh_x[warp] = ss_x;
      sh_d[warp] = ss_d;
    }
    __syncthreads();

    if (warp == 0) {
      float tx = (lane < nwarps) ? sh_x[lane] : 0.0f;
      float td = (lane < nwarps) ? sh_d[lane] : 0.0f;
      for (int off = 16; off > 0; off >>= 1) {
        tx += __shfl_xor_sync(0xffffffffu, tx, off);
        td += __shfl_xor_sync(0xffffffffu, td, off);
      }
      if (lane == 0) {
        sh_x[0] = sqrtf(tx / float(H) + eps) / sqrtf(td / float(H) + eps);
      }
    }
    __syncthreads();
    d_scale = sh_x[0];
  }

  for (int d = tid; d < H; d += blockDim.x) {
    const float dk1 = __ldg(dkp + d);
    const float gam = __ldg(gp + d);
    xp[d] = dk1 * q4_ldca_f32(xp + d) + gam * (q4_ldca_f32(dp + d) * d_scale);
  }
}

template <bool IsF32>
__global__ void k_q4_loop_linear_fallback(const void* __restrict__ W, const float* __restrict__ X,
                                            float* __restrict__ Y, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  const int t = blockIdx.y;
  if (row >= N) return;

  const float* xp = X + size_t(t) * size_t(K);
  float acc = 0.0f;
  if constexpr (IsF32) {
    const float* wp = static_cast<const float*>(W) + size_t(row) * size_t(K);
    for (int k = lane; k < K; k += 32) {
      acc += __ldg(wp + k) * q4_ldca_f32(xp + k);
    }
  } else {
    const uint16_t* wp = static_cast<const uint16_t*>(W) + size_t(row) * size_t(K);
    for (int k = lane; k < K; k += 32) {
      const float wf = __uint_as_float(uint32_t(__ldg(wp + k)) << 16);
      acc += wf * q4_ldca_f32(xp + k);
    }
  }
  acc = q4_warp_sum(acc);
  if (lane == 0) Y[size_t(t) * size_t(N) + size_t(row)] = acc;
}

void run_loop_linear(const Q4Weight& w, bool is_f32, const float* x, float* y, int T, cudaStream_t s) {
  if (!is_f32 && (w.cols & 31) == 0 && (w.rows & 3) == 0) {
    if (T >= 2 && T <= 8 && w.rows >= 64) {
      launch_q4_linear_tc_m8(w, x, nullptr, nullptr, nullptr, y, T, s, false);
    } else {
      launch_q4_linear(w, x, nullptr, y, T, s, false);
    }
    return;
  }
  if (is_f32) {
    k_q4_loop_linear_fallback<true><<<dim3((w.rows + 3) / 4, T), 128, 0, s>>>(w.data, x, y, w.rows, w.cols);
  } else {
    k_q4_loop_linear_fallback<false><<<dim3((w.rows + 3) / 4, T), 128, 0, s>>>(w.data, x, y, w.rows, w.cols);
  }
}

void launch_grouped_rmsnorm(const float* x, const float* w, float* out,
                            int out_col_offset, int out_row_stride,
                            int T, int C, int D, float eps, bool add_one, cudaStream_t s) {
  if (T <= 0 || C <= 0 || D <= 0) return;
  const int nt = (D >= 512) ? 512 : ((D >= 256) ? 256 : ((D >= 128) ? 128 : 64));
  k_q4_loop_grouped_rmsnorm_f32<<<dim3(C, T), nt, 0, s>>>(
      x, w, out, out_col_offset, out_row_stride, T, C, D, eps, add_one);
}

}  // namespace

void Q4LoopState::release() noexcept {
  for (void* p : allocs) {
    if (p) cudaFree(p);
  }
  allocs.clear();
  pass_entry.clear();
  mixers.clear();
  core_mixer_idx.clear();
  pass_mixers.clear();
  core_gdn_idx.clear();
  core_qsa_idx.clear();
  gdn_S_pools.clear();
  gdn_conv_pools.clear();
  states.clear();
  ver_gdn_qkvz8.clear();
  ver_gdn_q8.clear();
  ver_gdn_k8.clear();
  ver_gdn_v8.clear();
  ver_gdn_b8.clear();
  ver_gdn_g8.clear();
  d_prev = d_anchor = d_mprev = d_entry_cat = d_rank = d_delta = nullptr;
  d_think_state = d_row_think_mask = nullptr;
  allocs.clear();
  vram_bytes = 0;
  passes = 1;
  core_start = 0;
  core_end = 0;
  omega = 0.0f;
  think_only = 0;
  think_start_id = 248068;
  think_end_id = 248069;
  ref_first = false;
  cd_rms_match = 1;
  adapter_on = false;
  delta_rms_match = true;
  zero_mode = false;
  rank = 0;
  max_T = 0;
  hc = 0;
  H = 0;
  adapter_path.clear();
  entry = Q4LoopEntryWeights{};
  n_core_gdn = 0;
  n_core_qsa = 0;
}

void q4_loop_init_from_env(Q4LoopState& st, const std::vector<bool>& layer_is_qsa,
                           int ple_layer_idx, int max_T, int max_ctx, int hc, int H,
                           bool use_rotg4) {
  st.release();
  st.max_T = max_T;
  st.hc = hc;
  st.H = H;
  const int HC = hc * H;
  const int nL = int(layer_is_qsa.size());

  const char* passes_env = std::getenv("YSKN_Q4_LOOP_PASSES");
  const bool has_passes_env = (passes_env && passes_env[0] != 0);
  if (has_passes_env) {
    st.passes = std::atoi(passes_env);
    if (st.passes < 1 || st.passes > 8) {
      throw std::runtime_error("YSKN_Q4_LOOP_PASSES must be in 1..8");
    }
  }

  bool has_omega_env = false;
  if (const char* e = std::getenv("YSKN_Q4_LOOP_OMEGA"); e && e[0]) {
    has_omega_env = true;
    char* endp = nullptr;
    st.omega = std::strtof(e, &endp);
    if (endp == e || *endp != 0) {
      throw std::runtime_error("YSKN_Q4_LOOP_OMEGA must be a finite float");
    }
  }
  if (!std::isfinite(st.omega) || st.omega < -1.0f || st.omega > 1.0f) {
    throw std::runtime_error("YSKN_Q4_LOOP_OMEGA must be in [-1.0, 1.0]");
  }

  if (const char* e = std::getenv("YSKN_Q4_LOOP_THINK_ONLY"); e && e[0]) {
    st.think_only = (std::atoi(e) != 0) ? 1 : 0;
  }
  if (const char* e = std::getenv("YSKN_Q4_LOOP_THINK_START"); e && e[0]) {
    st.think_start_id = std::atoi(e);
  }
  if (const char* e = std::getenv("YSKN_Q4_LOOP_THINK_END"); e && e[0]) {
    st.think_end_id = std::atoi(e);
  }

  bool has_cd_rms_env = false;
  if (const char* e = std::getenv("YSKN_Q4_LOOP_CD_RMS"); e && e[0]) {
    has_cd_rms_env = true;
    st.cd_rms_match = (std::atoi(e) != 0) ? 1 : 0;
  }

  if (const char* e = std::getenv("YSKN_Q4_LOOP_ZERO"); e && e[0] && std::atoi(e) != 0) {
    st.zero_mode = true;
  }

  bool has_ref_env = false;
  if (const char* e = std::getenv("YSKN_Q4_LOOP_REF"); e && e[0]) {
    has_ref_env = true;
    if (std::strcmp(e, "first") == 0) {
      st.ref_first = true;
    } else if (std::strcmp(e, "prev") == 0) {
      st.ref_first = false;
    } else {
      throw std::runtime_error("YSKN_Q4_LOOP_REF must be first or prev");
    }
  }

  const char* adapter_env = std::getenv("YSKN_Q4_LOOP_ADAPTER");
  const bool has_adapter_env = (adapter_env && adapter_env[0] != 0);
  const bool want_adapter = has_adapter_env && !st.zero_mode && !(has_passes_env && st.passes == 1);

  bool adapter_delta_rms_match = true;
  bool adapter_sushi_compat = false;
  int adapter_json_core_s = -1;
  int adapter_json_core_e = -1;
  int adapter_json_passes = -1;
  bool adapter_json_has_ref = false;
  bool adapter_json_ref_first = true;
  bool adapter_json_has_omega = false;
  float adapter_json_omega = 0.0f;
  bool adapter_json_has_cd_rms = false;
  int adapter_json_cd_rms = 1;
  std::vector<int> adapter_json_mixers;
  std::unique_ptr<SafeTensorFile> rf;
  int adapter_max_pass = 0;

  if (want_adapter) {
    namespace fs = std::filesystem;
    fs::path ap(adapter_env);
    fs::path jp;
    if (fs::is_directory(ap)) {
      st.adapter_path = (ap / "loop_adapter_mlx.safetensors").string();
      if (fs::exists(ap / "loop_adapter_mlx.json")) jp = ap / "loop_adapter_mlx.json";
    } else {
      st.adapter_path = ap.string();
      fs::path stem_jp = ap.parent_path() / (ap.stem().string() + ".json");
      if (fs::exists(stem_jp)) jp = stem_jp;
      else if (fs::exists(ap.parent_path() / "loop_adapter_mlx.json")) jp = ap.parent_path() / "loop_adapter_mlx.json";
    }
    if (!jp.empty()) {
      std::ifstream jf(jp);
      if (!jf) throw std::runtime_error("q4-loop: cannot read " + jp.string());
      json jr = json::parse(jf);
      if (jr.contains("hc_count") && jr["hc_count"].is_number_integer() && jr["hc_count"].get<int>() != hc) {
        throw std::runtime_error("q4-loop: adapter hc_count mismatch");
      }
      if (jr.contains("hidden_size") && jr["hidden_size"].is_number_integer() && jr["hidden_size"].get<int>() != H) {
        throw std::runtime_error("q4-loop: adapter hidden_size mismatch");
      }
      if (jr.contains("num_passes") && jr["num_passes"].is_number_integer()) {
        adapter_json_passes = jr["num_passes"].get<int>();
      }
      if (jr.contains("core_start") && jr["core_start"].is_number_integer() &&
          jr.contains("core_end") && jr["core_end"].is_number_integer()) {
        adapter_json_core_s = jr["core_start"].get<int>();
        adapter_json_core_e = jr["core_end"].get<int>();
      }
      if (jr.contains("delta_rms_match") && jr["delta_rms_match"].is_boolean()) {
        adapter_delta_rms_match = jr["delta_rms_match"].get<bool>();
      }
      if (jr.contains("sushi_compat") && jr["sushi_compat"].is_boolean()) {
        adapter_sushi_compat = jr["sushi_compat"].get<bool>();
      }
      if (jr.contains("loop_cd_omega") && jr["loop_cd_omega"].is_number()) {
        adapter_json_has_omega = true;
        adapter_json_omega = jr["loop_cd_omega"].get<float>();
      }
      if (jr.contains("loop_cd_rms_match") && jr["loop_cd_rms_match"].is_boolean()) {
        adapter_json_has_cd_rms = true;
        adapter_json_cd_rms = jr["loop_cd_rms_match"].get<bool>() ? 1 : 0;
      }
      if (jr.contains("loop_cd_ref") && jr["loop_cd_ref"].is_string()) {
        const std::string rs = jr["loop_cd_ref"].get<std::string>();
        if (rs == "first" || rs == "prev") {
          adapter_json_has_ref = true;
          adapter_json_ref_first = (rs == "first");
        }
      }
      if (jr.contains("mixer_layers") && jr["mixer_layers"].is_array()) {
        for (const auto& mv : jr["mixer_layers"]) {
          if (mv.is_number_integer()) adapter_json_mixers.push_back(mv.get<int>());
        }
      }
    }

    rf = std::make_unique<SafeTensorFile>(st.adapter_path);
    for (const std::string& k : rf->names()) {
      if (k.rfind("pass.", 0) == 0) {
        const size_t dot = k.find('.', 5);
        if (dot != std::string::npos && k.compare(dot, std::string::npos, ".workspace_entry.gs_tanh") == 0) {
          const int pidx = std::stoi(k.substr(5, dot - 5));
          if (pidx > adapter_max_pass) adapter_max_pass = pidx;
        }
      }
    }
    if (adapter_max_pass < 1) {
      throw std::runtime_error("q4-loop: no pass.*.workspace_entry.gs_tanh tensors in " + st.adapter_path);
    }
    if (!has_passes_env) {
      st.passes = (adapter_json_passes >= 1) ? adapter_json_passes : (adapter_max_pass + 1);
      if (st.passes < 1 || st.passes > 8) {
        throw std::runtime_error("q4-loop: adapter num_passes out of range 1..8");
      }
    }
    if (!has_omega_env && adapter_json_has_omega) {
      st.omega = adapter_json_omega;
      if (!std::isfinite(st.omega) || st.omega < -1.0f || st.omega > 1.0f) {
        throw std::runtime_error("q4-loop: adapter loop_cd_omega out of [-1.0, 1.0]");
      }
    }
    if (!has_cd_rms_env && adapter_json_has_cd_rms) {
      st.cd_rms_match = adapter_json_cd_rms;
    }
    st.adapter_on = (st.passes > 1);
    st.delta_rms_match = adapter_delta_rms_match;
  }

  if (!has_ref_env) {
    if (st.adapter_on) {
      st.ref_first = adapter_json_has_ref ? adapter_json_ref_first : true;
    } else {
      st.ref_first = false;
    }
  }

  if (st.passes <= 1) {
    if (has_adapter_env && has_passes_env && st.passes == 1) {
      std::fprintf(stderr, "[q4-loop] T=1 stock pass (adapter ignored for bit-exact T=1)\n");
    }
    return;
  }

  const int min_core = std::max(2, ple_layer_idx + 1);
  if (nL <= min_core) {
    throw std::runtime_error("q4-loop: model has too few non-PLE layers for core loop");
  }
  int req_s = (nL == 40) ? 12 : min_core;
  int req_e = (nL == 40) ? 28 : nL;
  if (st.adapter_on && adapter_json_core_s >= 0 && adapter_json_core_e > adapter_json_core_s) {
    req_s = adapter_json_core_s;
    req_e = adapter_json_core_e;
  }
  if (const char* e = std::getenv("YSKN_Q4_LOOP_CORE"); e && e[0]) {
    int a = 0, b = 0, consumed = 0;
    if (std::sscanf(e, "%d,%d%n", &a, &b, &consumed) != 2 || e[consumed] != 0) {
      throw std::runtime_error("YSKN_Q4_LOOP_CORE must be \x27start,end\x27");
    }
    if (a < nL) {
      req_s = a;
      req_e = b;
    }
  }
  st.core_start = std::clamp(req_s, min_core, nL - 1);
  st.core_end = std::clamp(req_e, st.core_start + 1, nL);

  const int n_core = st.core_end - st.core_start;
  const int n_extra = st.passes - 1;
  const int max_groups = (max_ctx + 3) / 4;

  st.core_gdn_idx.assign(size_t(n_core), -1);
  st.core_qsa_idx.assign(size_t(n_core), -1);
  for (int j = 0; j < n_core; ++j) {
    if (layer_is_qsa[size_t(st.core_start + j)]) {
      st.core_qsa_idx[size_t(j)] = st.n_core_qsa++;
    } else {
      st.core_gdn_idx[size_t(j)] = st.n_core_gdn++;
    }
  }

  st.gdn_S_pools.assign(size_t(n_extra), nullptr);
  st.gdn_conv_pools.assign(size_t(n_extra), nullptr);
  st.states.assign(size_t(n_extra), std::vector<Q4LoopPassState>(size_t(n_core)));

  const size_t before_cache = st.vram_bytes;
  for (int e = 0; e < n_extra; ++e) {
    if (st.n_core_gdn > 0) {
      st.gdn_S_pools[size_t(e)] = static_cast<float*>(
          loop_alloc_gpu(st, size_t(st.n_core_gdn) * 32ull * 128 * 128 * sizeof(float)));
      st.gdn_conv_pools[size_t(e)] = static_cast<float*>(
          loop_alloc_gpu(st, size_t(st.n_core_gdn) * 8192ull * 3 * sizeof(float)));
    }
    for (int j = 0; j < n_core; ++j) {
      Q4LoopPassState& ps = st.states[size_t(e)][size_t(j)];
      if (!layer_is_qsa[size_t(st.core_start + j)]) {
        const size_t gi = size_t(st.core_gdn_idx[size_t(j)]);
        ps.gdn_conv_st = st.gdn_conv_pools[size_t(e)] + gi * 8192ull * 3;
        ps.gdn_S = st.gdn_S_pools[size_t(e)] + gi * 32ull * 128 * 128;
      } else {
        if (!use_rotg4) {
          const size_t kv_bytes = size_t(2) * size_t(max_ctx) * 256 * sizeof(uint16_t);
          ps.k_bf16 = static_cast<uint16_t*>(loop_alloc_gpu(st, kv_bytes));
          ps.v_bf16 = static_cast<uint16_t*>(loop_alloc_gpu(st, kv_bytes));
        } else {
          ps.rotg4.enabled = true;
          ps.rotg4.max_ctx = max_ctx;
          ps.rotg4.kp = static_cast<uint8_t*>(loop_alloc_gpu(st, size_t(2) * size_t(max_ctx) * 128));
          ps.rotg4.vp = static_cast<uint8_t*>(loop_alloc_gpu(st, size_t(2) * size_t(max_ctx) * 128));
          ps.rotg4.ks = static_cast<uint64_t*>(loop_alloc_gpu(st, size_t(2) * size_t(max_ctx) * sizeof(uint64_t)));
          ps.rotg4.vs = static_cast<uint64_t*>(loop_alloc_gpu(st, size_t(2) * size_t(max_ctx) * sizeof(uint64_t)));
          ps.rotg4.ksink = static_cast<uint16_t*>(loop_alloc_gpu(st, size_t(2) * Q4RotG4Layer::kSinks * 256 * 2));
          ps.rotg4.vsink = static_cast<uint16_t*>(loop_alloc_gpu(st, size_t(2) * Q4RotG4Layer::kSinks * 256 * 2));
          ps.rotg4.kring = static_cast<uint16_t*>(loop_alloc_gpu(st, size_t(2) * Q4RotG4Layer::kRing * 256 * 2));
          ps.rotg4.vring = static_cast<uint16_t*>(loop_alloc_gpu(st, size_t(2) * Q4RotG4Layer::kRing * 256 * 2));
          ps.rotg4.rtag = static_cast<int32_t*>(loop_alloc_gpu(st, size_t(Q4RotG4Layer::kRing) * sizeof(int32_t)));
        }
        ps.idx_kp_fp8 = static_cast<uint8_t*>(loop_alloc_gpu(st, size_t(max_groups) * 128));
        ps.idx_kp_sc = static_cast<float*>(loop_alloc_gpu(st, size_t(max_groups) * sizeof(float)));
        ps.idx_tail_k = static_cast<float*>(loop_alloc_gpu(st, 128 * sizeof(float)));
        ps.idx_tail_pos0 = static_cast<int32_t*>(loop_alloc_gpu(st, sizeof(int32_t)));
        ps.idx_tail_len = static_cast<int32_t*>(loop_alloc_gpu(st, sizeof(int32_t)));
      }
    }
  }
  const size_t extra_cache_bytes = st.vram_bytes - before_cache;

  q4_loop_ensure_cd_buffers(st);

  if (st.adapter_on) {
    const auto ea_sh = rf->shape("workspace_entry.entry_a_t");
    if (ea_sh.size() != 2 || ea_sh[0] != 2 * HC || ea_sh[1] <= 0 || ea_sh[1] > HC) {
      throw std::runtime_error("q4-loop: invalid workspace_entry.entry_a_t shape");
    }
    st.rank = int(ea_sh[1]);
    bool ea_f32 = false, eb_f32 = false;
    st.entry.entry_a = loop_upload_mat_t(st, *rf, "workspace_entry.entry_a_t", 2 * HC, st.rank, ea_f32);
    st.entry.entry_b = loop_upload_mat_t(st, *rf, "workspace_entry.entry_b_t", st.rank, HC, eb_f32);
    if (ea_f32 != eb_f32) throw std::runtime_error("q4-loop: mismatched entry_a_t/entry_b_t dtypes");
    st.entry.entry_f32 = ea_f32;
    st.entry.norm_s_w = loop_upload_f32(st, rf->read_f32("workspace_entry.norm_s.weight", size_t(HC)));
    st.entry.norm_a_w = loop_upload_f32(st, rf->read_f32("workspace_entry.norm_a.weight", size_t(HC)));

    std::vector<int> mixer_lids;
    for (const std::string& k : rf->names()) {
      if (k.rfind("mixer.", 0) == 0) {
        const size_t dot = k.find('.', 6);
        if (dot != std::string::npos && k.compare(dot, std::string::npos, ".norm.weight") == 0) {
          mixer_lids.push_back(std::stoi(k.substr(6, dot - 6)));
        }
      }
    }
    std::sort(mixer_lids.begin(), mixer_lids.end());
    mixer_lids.erase(std::unique(mixer_lids.begin(), mixer_lids.end()), mixer_lids.end());
    for (int jl : adapter_json_mixers) {
      if (std::find(mixer_lids.begin(), mixer_lids.end(), jl) == mixer_lids.end()) {
        throw std::runtime_error("q4-loop: missing mixer." + std::to_string(jl) + " weights");
      }
    }

    st.core_mixer_idx.assign(size_t(n_core), -1);
    st.mixers.reserve(mixer_lids.size());
    for (int lid : mixer_lids) {
      if (lid < st.core_start || lid >= st.core_end) {
        throw std::runtime_error("q4-loop: mixer layer " + std::to_string(lid) + " outside core");
      }
      Q4LoopMixerWeights mw{};
      mw.layer_id = lid;
      const std::string mpfx = "mixer." + std::to_string(lid) + ".";
      bool ma_f32 = false, mb_f32 = false;
      mw.mix_a = loop_upload_mat_t(st, *rf, mpfx + "mix_a_t", HC, st.rank, ma_f32);
      mw.mix_b = loop_upload_mat_t(st, *rf, mpfx + "mix_b_t", st.rank, HC, mb_f32);
      if (ma_f32 != mb_f32) throw std::runtime_error("q4-loop: mismatched mix_a_t/mix_b_t dtypes");
      mw.w_f32 = ma_f32;
      mw.norm_w = loop_upload_f32(st, rf->read_f32(mpfx + "norm.weight", size_t(HC)));
      st.core_mixer_idx[size_t(lid - st.core_start)] = int(st.mixers.size());
      st.mixers.push_back(mw);
    }

    const bool apply_tanh_raw = st.delta_rms_match && !adapter_sushi_compat;
    st.pass_entry.resize(size_t(n_extra));
    st.pass_mixers.assign(size_t(n_extra), std::vector<Q4LoopPassMixerGates>(st.mixers.size()));
    for (int e = 0; e < n_extra; ++e) {
      const int req_p = e + 1;
      const int src_p = std::min(req_p, adapter_max_pass);
      if (req_p > adapter_max_pass) {
        std::fprintf(stderr, "[q4-loop] WARNING: adapter has max pass %d; clamping pass %d -> %d\n",
                     adapter_max_pass, req_p, src_p);
      }
      const std::string ppfx = "pass." + std::to_string(src_p) + ".";
      st.pass_entry[size_t(e)].gs_tanh =
          loop_upload_f32(st, rf->read_f32(ppfx + "workspace_entry.gs_tanh", size_t(HC)));
      st.pass_entry[size_t(e)].gm_eff = read_gate_tanh_or_raw(
          st, *rf, ppfx + "workspace_entry.gm_tanh", ppfx + "workspace_entry.gm",
          size_t(HC), /*one_plus=*/false, apply_tanh_raw);
      for (size_t mi = 0; mi < st.mixers.size(); ++mi) {
        const std::string pm = ppfx + "mixer." + std::to_string(st.mixers[mi].layer_id) + ".";
        st.pass_mixers[size_t(e)][mi].gamma_eff = read_gate_tanh_or_raw(
            st, *rf, pm + "gamma_tanh", pm + "gamma", size_t(HC), /*one_plus=*/false, apply_tanh_raw);
        st.pass_mixers[size_t(e)][mi].one_plus_dk_eff = read_gate_tanh_or_raw(
            st, *rf, pm + "one_plus_dkappa_tanh", pm + "one_plus_dkappa",
            size_t(HC), /*one_plus=*/true, apply_tanh_raw);
      }
    }
    rf->close();

    st.d_anchor = static_cast<float*>(loop_alloc_gpu(st, size_t(max_T) * size_t(HC) * sizeof(float)));
    st.d_mprev = static_cast<float*>(loop_alloc_gpu(st, size_t(max_T) * size_t(HC) * sizeof(float)));
    st.d_entry_cat = static_cast<float*>(loop_alloc_gpu(st, size_t(max_T) * size_t(2 * HC) * sizeof(float)));
    st.d_rank = static_cast<float*>(loop_alloc_gpu(st, size_t(max_T) * size_t(st.rank) * sizeof(float)));
    st.d_delta = static_cast<float*>(loop_alloc_gpu(st, size_t(max_T) * size_t(HC) * sizeof(float)));
  }

  std::fprintf(stderr,
               "[q4-loop] T=%d core=%d..%d omega=%.3f ref=%s think_only=%d cd_rms=%d adapter=%s rank=%d mixers=%zu delta_rms=%d extra_caches=%.1f MiB\n",
               st.passes, st.core_start, st.core_end, st.omega,
               st.ref_first ? "first" : "prev", st.think_only, st.cd_rms_match,
               st.adapter_on ? st.adapter_path.c_str() : (st.zero_mode ? "zero" : "off"),
               st.rank, st.mixers.size(), st.delta_rms_match ? 1 : 0,
               double(extra_cache_bytes) / (1024.0 * 1024.0));
}

void q4_loop_ensure_cd_buffers(Q4LoopState& st) {
  if (!st.active() || st.omega == 0.0f || st.max_T <= 0 || st.hc <= 0 || st.H <= 0) return;
  const size_t hc_dim = size_t(st.hc) * size_t(st.H);
  if (!st.d_prev) {
    st.d_prev = static_cast<float*>(loop_alloc_gpu(st, size_t(st.max_T) * hc_dim * sizeof(float)));
  }
  if (!st.d_think_state) {
    st.d_think_state = static_cast<int32_t*>(loop_alloc_gpu(st, sizeof(int32_t), /*zero=*/true));
  }
  if (!st.d_row_think_mask) {
    st.d_row_think_mask = static_cast<int32_t*>(loop_alloc_gpu(st, size_t(st.max_T) * sizeof(int32_t), /*zero=*/true));
  }
}

void q4_loop_ensure_verify_buffers(Q4LoopState& st) {
  if (!st.active() || st.n_core_gdn <= 0 || !st.ver_gdn_qkvz8.empty()) return;
  const size_t n_extra = size_t(st.passes - 1);
  const size_t ng = size_t(st.n_core_gdn);
  st.ver_gdn_qkvz8.resize(n_extra);
  st.ver_gdn_q8.resize(n_extra);
  st.ver_gdn_k8.resize(n_extra);
  st.ver_gdn_v8.resize(n_extra);
  st.ver_gdn_b8.resize(n_extra);
  st.ver_gdn_g8.resize(n_extra);
  for (size_t e = 0; e < n_extra; ++e) {
    st.ver_gdn_qkvz8[e] = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 8192 * sizeof(float)));
    st.ver_gdn_q8[e]    = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 2048 * sizeof(float)));
    st.ver_gdn_k8[e]    = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 2048 * sizeof(float)));
    st.ver_gdn_v8[e]    = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 4096 * sizeof(float)));
    st.ver_gdn_b8[e]    = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 32 * sizeof(float)));
    st.ver_gdn_g8[e]    = static_cast<float*>(loop_alloc_gpu(st, ng * 8ull * 32 * sizeof(float)));
  }
}

void q4_loop_reset(Q4LoopState& st, const std::vector<bool>& layer_is_qsa, cudaStream_t stream) {
  if (!st.active()) return;
  const int n_extra = st.passes - 1;
  const int n_core = st.core_end - st.core_start;
  for (int e = 0; e < n_extra; ++e) {
    if (st.n_core_gdn > 0) {
      ck_loop(cudaMemsetAsync(st.gdn_conv_pools[size_t(e)], 0,
                              size_t(st.n_core_gdn) * 8192ull * 3 * sizeof(float), stream),
              "reset loop gdn_conv");
      ck_loop(cudaMemsetAsync(st.gdn_S_pools[size_t(e)], 0,
                              size_t(st.n_core_gdn) * 32ull * 128 * 128 * sizeof(float), stream),
              "reset loop gdn_S");
    }
    for (int j = 0; j < n_core; ++j) {
      if (!layer_is_qsa[size_t(st.core_start + j)]) continue;
      const Q4LoopPassState& ps = st.states[size_t(e)][size_t(j)];
      if (ps.rotg4.enabled) {
        ck_loop(cudaMemsetAsync(ps.rotg4.rtag, 0, size_t(Q4RotG4Layer::kRing) * sizeof(int32_t), stream),
                "reset loop rtag");
      }
      ck_loop(cudaMemsetAsync(ps.idx_tail_k, 0, 128 * sizeof(float), stream), "reset loop idx_tail_k");
      ck_loop(cudaMemsetAsync(ps.idx_tail_pos0, 0, sizeof(int32_t), stream), "reset loop idx_tail_pos0");
      ck_loop(cudaMemsetAsync(ps.idx_tail_len, 0, sizeof(int32_t), stream), "reset loop idx_tail_len");
    }
  }
  if (st.d_think_state) {
    ck_loop(cudaMemsetAsync(st.d_think_state, 0, sizeof(int32_t), stream), "reset loop think_state");
  }
}

void q4_launch_loop_workspace_entry(const Q4LoopState& st, int pass_e,
                                    const float* anchor, const float* m_prev, float* h_out,
                                    int T, int hc, int H, float eps, cudaStream_t stream) {
  const int HC = hc * H;
  const Q4LoopPassEntryGates& eg = st.pass_entry[size_t(pass_e)];
  launch_grouped_rmsnorm(m_prev, st.entry.norm_s_w, st.d_entry_cat, 0, 2 * HC, T, hc, H, eps, true, stream);
  launch_grouped_rmsnorm(anchor, st.entry.norm_a_w, st.d_entry_cat, HC, 2 * HC, T, hc, H, eps, true, stream);
  run_loop_linear(st.entry.entry_a, st.entry.entry_f32, st.d_entry_cat, st.d_rank, T, stream);
  run_loop_linear(st.entry.entry_b, st.entry.entry_f32, st.d_rank, st.d_delta, T, stream);
  const int nt = (H >= 512) ? 512 : ((H >= 256) ? 256 : ((H >= 128) ? 128 : 64));
  k_q4_loop_hc_workspace_entry<<<dim3(hc, T), nt, 0, stream>>>(
      anchor, st.d_entry_cat, st.d_delta, eg.gs_tanh, eg.gm_eff, h_out,
      2 * HC, T, hc, H, eps, st.delta_rms_match);
}

void q4_launch_loop_cross_mixer(const Q4LoopState& st, int pass_e, int mixer_idx,
                                 const float* m_prev, float* h_inout,
                                 int T, int hc, int H, float eps, cudaStream_t stream) {
  const int HC = hc * H;
  const Q4LoopMixerWeights& mw = st.mixers[size_t(mixer_idx)];
  const Q4LoopPassMixerGates& mg = st.pass_mixers[size_t(pass_e)][size_t(mixer_idx)];
  // Reuse d_entry_cat [0..HC-1] (stride HC) as normalized mixer input so d_Hn_ is never clobbered.
  launch_grouped_rmsnorm(m_prev, mw.norm_w, st.d_entry_cat, 0, HC, T, hc, H, eps, true, stream);
  run_loop_linear(mw.mix_a, mw.w_f32, st.d_entry_cat, st.d_rank, T, stream);
  run_loop_linear(mw.mix_b, mw.w_f32, st.d_rank, st.d_delta, T, stream);
  const int nt = (H >= 512) ? 512 : ((H >= 256) ? 256 : ((H >= 128) ? 128 : 64));
  k_q4_loop_hc_cross_mixer<<<dim3(hc, T), nt, 0, stream>>>(
      h_inout, st.d_delta, mg.one_plus_dk_eff, mg.gamma_eff, T, hc, H, eps, st.delta_rms_match);
}

void q4_launch_loop_think_mask(const int32_t* d_tokens, int T, int start_id, int end_id,
                               int32_t* d_think_state, int32_t* d_row_mask,
                               bool update_state, cudaStream_t stream) {
  if (T <= 0 || !d_tokens || !d_think_state || !d_row_mask) return;
  k_q4_loop_think_mask<<<1, 32, 0, stream>>>(
      d_tokens, T, start_id, end_id, d_think_state, d_row_mask, update_state);
}

void q4_launch_loop_think_commit(const int32_t* d_row_mask, const int32_t* d_n_commit,
                                 int32_t* d_think_state, cudaStream_t stream) {
  if (!d_row_mask || !d_n_commit || !d_think_state) return;
  k_q4_loop_think_commit<<<1, 32, 0, stream>>>(d_row_mask, d_n_commit, d_think_state);
}

void q4_launch_loop_cd(float* h_state, const float* h_prev, float omega,
                       const int32_t* row_mask, int T, int hc, int H, float eps,
                       bool rms_match, cudaStream_t stream) {
  if (T <= 0 || hc <= 0 || H <= 0 || omega == 0.0f) return;
  const int nt = (H >= 512) ? 512 : ((H >= 256) ? 256 : ((H >= 128) ? 128 : 64));
  k_q4_loop_cd<<<dim3(hc, T), nt, 0, stream>>>(
      h_state, h_prev, omega, row_mask, T, hc, H, eps, rms_match);
}

}  // namespace yskn_q4
