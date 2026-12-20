// The causal net's forward pass on Apple GPUs: src/net.hpp's math as Metal
// compute kernels, for src/net_metal.mm. CMake embeds this file in _net as a
// string; compiled at load time (newLibraryWithSource, fast math on).
//
// When F16=1, GEMM weights are stored as half and activations are cast to half
// (clamped to finite half range) inside the GEMM tile, using mixed-precision
// simdgroup_half8x8 -> simdgroup_float8x8 (2x ALU & weight bandwidth) while
// keeping all activation buffers, norms, embeddings, attention, and KV caches
// in float32 (zero FP16 overflow on bf16-trained checkpoints).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef F16
#define F16 0
#endif

#if F16
typedef half w_t;
typedef half4 w4_t;
typedef simdgroup_half8x8 mat_t;
#else
typedef float w_t;
typedef float4 w4_t;
typedef simdgroup_float8x8 mat_t;
#endif

constant constexpr uint SG = 4;  // SIMD-groups per threadgroup (128 threads)

// erf by Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7; MSL has no erf)
inline float erf_as(float x) {
  const float ax = fabs(x);
  const float t = 1.f / (1.f + 0.3275911f * ax);
  const float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
                      0.254829592f) * t;
  const float y = 1.f - poly * exp(-ax * ax);
  return x < 0.f ? -y : y;
}

inline float gelu(float x) { return 0.5f * x * (1.f + erf_as(x * 0.70710678118654752f)); }

inline float4 gelu4(float4 v) { return float4(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w)); }

#if F16
inline half4 to_half4(float4 v) { return half4(clamp(v, float4(-65504.f), float4(65504.f))); }
#endif

// ---- GEMM: y[M, N] (+)= f(x[M, K] W[N, K]^T + b) ----------------------------
// x's row m is x + (has_rows ? rows[m] : m) * lda. K, N, and lda are multiples
// of 4. Accumulates in float32; in F16 mode uses half tiles (9.2 KiB smem ->
// higher threadgroup occupancy) and 2-pass 32x64 epilogue staging.

struct GemmArgs {
  uint M, N, K, lda;
  uint has_bias, has_rows, gelu, accumulate;
};

constant constexpr uint BM = 64, BN = 64, BK = 32, LDS = BK + 4;

kernel void gemm(device const float* x [[buffer(0)]], device const w_t* W [[buffer(1)]],
                 device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                 device const uint* rows [[buffer(4)]], constant GemmArgs& a [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
#if F16
  // (64+64)*36 half = 9216 bytes; 32*64 float = 8192 bytes -> 9.2 KiB total smem!
  threadgroup half smem_raw[(BM + BN) * LDS];
  threadgroup half* As = smem_raw;
  threadgroup half* Bs = smem_raw + BM * LDS;
#else
  threadgroup float smem_raw[(BM + BN) * LDS];
  threadgroup float* As = smem_raw;
  threadgroup float* Bs = smem_raw + BM * LDS;
#endif
  const uint m0 = tg.y * BM, n0 = tg.x * BN;
  const uint sm = sg >> 1, sn = sg & 1;  // this SIMD-group's 32x32 quarter
  simdgroup_float8x8 acc[4][4];
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.f);

  const bool fast = (m0 + BM <= a.M) && (n0 + BN <= a.N) && ((a.K & (BK - 1)) == 0) && !a.has_rows;
  if (fast) {
    for (uint k0 = 0; k0 < a.K; k0 += BK) {
      for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
        const uint r = e >> 3, c = (e & 7) << 2, k = k0 + c;
        const float4 xa = *(device const float4*)(x + (m0 + r) * a.lda + k);
        const w4_t wb = *(device const w4_t*)(W + (n0 + r) * a.K + k);
#if F16
        *(threadgroup half4*)(As + r * LDS + c) = to_half4(xa);
#else
        *(threadgroup float4*)(As + r * LDS + c) = xa;
#endif
        *(threadgroup w4_t*)(Bs + r * LDS + c) = wb;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < BK; kk += 8) {
        mat_t af[4], bf[4];
        for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS + kk, LDS);
        for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS + kk, LDS, ulong2(0, 0), true);
        for (uint i = 0; i < 4; i++)
          for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    for (uint k0 = 0; k0 < a.K; k0 += BK) {
      for (uint e = tid; e < BM * BK / 4; e += SG * 32) {
        const uint r = e >> 3, c = (e & 7) << 2, k = k0 + c;
        float4 xa = 0.f;
        w4_t wb = w4_t(0);
        const uint m = m0 + r, n = n0 + r;
        if (m < a.M && k < a.K) xa = *(device const float4*)(x + (a.has_rows ? rows[m] : m) * a.lda + k);
        if (n < a.N && k < a.K) wb = *(device const w4_t*)(W + n * a.K + k);
#if F16
        *(threadgroup half4*)(As + r * LDS + c) = to_half4(xa);
#else
        *(threadgroup float4*)(As + r * LDS + c) = xa;
#endif
        *(threadgroup w4_t*)(Bs + r * LDS + c) = wb;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < BK; kk += 8) {
        mat_t af[4], bf[4];
        for (uint i = 0; i < 4; i++) simdgroup_load(af[i], As + (sm * 32 + i * 8) * LDS + kk, LDS);
        for (uint j = 0; j < 4; j++) simdgroup_load(bf[j], Bs + (sn * 32 + j * 8) * LDS + kk, LDS, ulong2(0, 0), true);
        for (uint i = 0; i < 4; i++)
          for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#if F16
  // Two 32x64 epilogue passes to keep total smem at 9.2 KiB (2-3x occupancy)
  threadgroup float* Cs = (threadgroup float*)smem_raw;
  for (uint half_m = 0; half_m < 2; half_m++) {
    if (sm == half_m) {
      for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], Cs + (i * 8) * BN + sn * 32 + j * 8, BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e4 = tid; e4 < (32 * BN) / 4; e4 += SG * 32) {
      const uint r = e4 >> 4, c = (e4 & 15) << 2;
      const uint m = m0 + half_m * 32 + r, n = n0 + c;
      if (m >= a.M || n >= a.N) continue;
      float4 v = *(threadgroup const float4*)(Cs + r * BN + c);
      if (a.has_bias) v += *(device const float4*)(bias + n);
      if (a.gelu) v = gelu4(v);
      device float4* o = (device float4*)(y + m * a.N + n);
      *o = a.accumulate ? (*o + v) : v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#else
  threadgroup float* Cs = smem_raw;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e4 = tid; e4 < (BM * BN) / 4; e4 += SG * 32) {
    const uint r = e4 >> 4, c = (e4 & 15) << 2;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 v = *(threadgroup const float4*)(Cs + r * BN + c);
    if (a.has_bias) v += *(device const float4*)(bias + n);
    if (a.gelu) v = gelu4(v);
    device float4* o = (device float4*)(y + m * a.N + n);
    *o = a.accumulate ? (*o + v) : v;
  }
#endif
}

// ---- layer norm: y[dst[r]] = norm(x[src[r]]) (+ P[posoff[r]]) ---------------
// One SIMD-group per row. Single-pass register-cached for d <= 512.

struct NormArgs {
  uint rows, d, has_src, has_dst, has_pos;
  float eps;
};

kernel void layer_norm(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                       device const float* w [[buffer(2)]], device const float* b [[buffer(3)]],
                       device const uint* src [[buffer(4)]], device const uint* dst [[buffer(5)]],
                       device const float* P [[buffer(6)]], device const uint* posoff [[buffer(7)]],
                       constant NormArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg * SG + sg;
  if (r >= a.rows) return;
  device const float4* xi = (device const float4*)(x + (a.has_src ? src[r] : r) * a.d);
  device float4* yi = (device float4*)(y + (a.has_dst ? dst[r] : r) * a.d);
  device const float4* wi = (device const float4*)w;
  device const float4* bi = (device const float4*)b;
  device const float4* pi = a.has_pos ? (device const float4*)(P + posoff[r]) : nullptr;
  const uint d4 = a.d >> 2;

  if (d4 <= 128) {
    float4 reg[4];
    float s = 0.f;
    uint k = 0;
    for (uint j4 = lane; j4 < d4; j4 += 32, k++) {
      float4 v4 = xi[j4];
      reg[k] = v4;
      s += (v4.x + v4.y) + (v4.z + v4.w);
    }
    const float mean = simd_sum(s) / float(a.d);
    float v = 0.f;
    for (uint i = 0; i < k; i++) {
      float4 t = reg[i] - mean;
      v += dot(t, t);
    }
    const float inv = rsqrt(simd_sum(v) / float(a.d) + a.eps);
    uint i = 0;
    for (uint j4 = lane; j4 < d4; j4 += 32, i++) {
      float4 outv = (reg[i] - mean) * inv * wi[j4] + bi[j4];
      if (a.has_pos) outv += pi[j4];
      yi[j4] = outv;
    }
    return;
  }

  float s = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 v4 = xi[j4];
    s += (v4.x + v4.y) + (v4.z + v4.w);
  }
  const float mean = simd_sum(s) / float(a.d);
  float v = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 t = xi[j4] - mean;
    v += dot(t, t);
  }
  const float inv = rsqrt(simd_sum(v) / float(a.d) + a.eps);
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 outv = (xi[j4] - mean) * inv * wi[j4] + bi[j4];
    if (a.has_pos) outv += pi[j4];
    yi[j4] = outv;
  }
}

// ---- token embeddings: out[t] = sum of coef * row over t's terms ------------
// Inverted loop (q outside, float4 accumulators in registers for d <= 256).

struct EmbedArgs {
  uint tokens, d;
};

kernel void embed(device const float* P [[buffer(0)]], device const float* A [[buffer(1)]],
                  device const uint* start [[buffer(2)]], device const uint* count [[buffer(3)]],
                  device const uint* off [[buffer(4)]], device const float* coef [[buffer(5)]],
                  device float* out [[buffer(6)]], constant EmbedArgs& a [[buffer(7)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * SG + sg;
  if (t >= a.tokens) return;
  const uint s0 = start[t], n = count[t], d4 = a.d >> 2;
  device float4* o4 = (device float4*)(out + t * a.d);

  if (d4 <= 64) {
    float4 acc0 = 0.f, acc1 = 0.f;
    const bool h0 = lane < d4, h1 = (lane + 32) < d4;
    for (uint q = 0; q < n; q++) {
      const uint o = off[s0 + q];
      const float c = coef[s0 + q];
      device const float4* src = (device const float4*)((o & 0x80000000u) ? (A + (o & 0x7FFFFFFFu)) : (P + o));
      if (h0) acc0 = fma(src[lane], c, acc0);
      if (h1) acc1 = fma(src[lane + 32], c, acc1);
    }
    if (h0) o4[lane] = acc0;
    if (h1) o4[lane + 32] = acc1;
    return;
  }

  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 acc = 0.f;
    for (uint q = 0; q < n; q++) {
      const uint o = off[s0 + q];
      device const float4* src = (device const float4*)((o & 0x80000000u) ? (A + (o & 0x7FFFFFFFu)) : (P + o));
      acc = fma(src[j4], coef[s0 + q], acc);
    }
    o4[j4] = acc;
  }
}

// ---- the line encoder's input: each slot's folded table row (vectorized) ----

struct SlotArgs {
  uint lines, fd, slots, hp_slot, hp_w, hp_b;
  uint tab[16];
};

kernel void line_slots(device const float* P [[buffer(0)]], device const int* v [[buffer(1)]],
                       device const float* hp [[buffer(2)]], device float* e [[buffer(3)]],
                       constant SlotArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const uint fd4 = a.fd >> 2, W4 = a.slots * fd4;
  if (gid >= a.lines * W4) return;
  const uint l = gid / W4, c4 = gid % W4, s = c4 / fd4, f4 = c4 % fd4;
  device float4* e4 = (device float4*)e;
  if (s == a.hp_slot) {
    const float h0 = hp[l * 2], h1 = hp[l * 2 + 1];
    const uint f = f4 << 2;
    float4 res;
    res.x = P[a.hp_w + (f + 0) * 2] * h0 + P[a.hp_w + (f + 0) * 2 + 1] * h1 + P[a.hp_b + f + 0];
    res.y = P[a.hp_w + (f + 1) * 2] * h0 + P[a.hp_w + (f + 1) * 2 + 1] * h1 + P[a.hp_b + f + 1];
    res.z = P[a.hp_w + (f + 2) * 2] * h0 + P[a.hp_w + (f + 2) * 2 + 1] * h1 + P[a.hp_b + f + 2];
    res.w = P[a.hp_w + (f + 3) * 2] * h0 + P[a.hp_w + (f + 3) * 2 + 1] * h1 + P[a.hp_b + f + 3];
    e4[gid] = res;
  } else {
    device const float4* src = (device const float4*)(P + a.tab[s] + uint(v[l * a.slots + s]) * a.fd);
    e4[gid] = src[f4];
  }
}

// ---- self-attention (smem-staged, coalesced, bank-conflict-free) ------------
// ATTN_BK=24: covers decision block (T=22) in one tile while keeping smem at
// ~13 KiB (2 threadgroups per core on Apple Silicon).

struct AttnArgs {
  uint d, heads, has_mask;
  float scale;
};

constant constexpr uint ATTN_BK = 24;

kernel void attend(device const float* qkv [[buffer(0)]], device const uint* start [[buffer(1)]],
                   device const uchar* mask [[buffer(2)]], device float* out [[buffer(3)]],
                   constant AttnArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float Qs[SG * 64];         // 1 KiB
  threadgroup float KsT[64 * ATTN_BK];   // 6 KiB
  threadgroup float Vs[ATTN_BK * 64];    // 6 KiB
  threadgroup uchar Ms[ATTN_BK];

  const uint seq = tg / a.heads, h = tg % a.heads, hd = a.d / a.heads, D3 = 3 * a.d;
  const uint s0 = start[seq], T = start[seq + 1] - s0;
  if (T == 0) return;

  threadgroup float* myQ = Qs + sg * 64;
  if (T <= ATTN_BK) {
    const uint total = T * hd;
    for (uint idx = tid; idx < total; idx += SG * 32) {
      const uint j = idx / hd, e = idx % hd;
      device const float* row = qkv + (s0 + j) * D3 + h * hd;
      KsT[e * ATTN_BK + j] = row[a.d + e];
      Vs[j * 64 + e] = row[2 * a.d + e];
    }
    if (tid < T) Ms[tid] = a.has_mask ? mask[s0 + tid] : uchar(1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_k = (lane < T) && (Ms[lane] != 0);
    for (uint i = sg; i < T; i += SG) {
      device const float* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = q[lane];
      if (lane + 32 < hd) myQ[lane + 32] = q[lane + 32];
      simdgroup_barrier(mem_flags::mem_threadgroup);

      float sc = -INFINITY;
      if (valid_k) {
        float dot = 0.f;
        for (uint e = 0; e < hd; e++) dot = fma(myQ[e], KsT[e * ATTN_BK + lane], dot);
        sc = dot * a.scale;
      }
      const float mx = simd_max(sc);
      const float w = valid_k ? exp(sc - mx) : 0.f;
      const float inv_z = 1.f / simd_sum(w);
      const float prob = w * inv_z;

      float o0 = 0.f, o1 = 0.f;
      for (uint j = 0; j < T; j++) {
        const float p = simd_shuffle(prob, ushort(j));
        if (lane < hd) o0 = fma(p, Vs[j * 64 + lane], o0);
        if (lane + 32 < hd) o1 = fma(p, Vs[j * 64 + lane + 32], o1);
      }
      device float* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = o0;
      if (lane + 32 < hd) o[lane + 32] = o1;
    }
    return;
  }

  for (uint q0 = 0; q0 < T; q0 += SG) {
    const uint i = q0 + sg;
    const bool has_q = i < T;
    if (has_q) {
      device const float* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = q[lane];
      if (lane + 32 < hd) myQ[lane + 32] = q[lane + 32];
    }
    float mx = -INFINITY, z = 0.f, o0 = 0.f, o1 = 0.f;
    for (uint k0 = 0; k0 < T; k0 += ATTN_BK) {
      const uint tile = min(ATTN_BK, T - k0);
      const uint total = tile * hd;
      for (uint idx = tid; idx < total; idx += SG * 32) {
        const uint j = idx / hd, e = idx % hd;
        device const float* row = qkv + (s0 + k0 + j) * D3 + h * hd;
        KsT[e * ATTN_BK + j] = row[a.d + e];
        Vs[j * 64 + e] = row[2 * a.d + e];
      }
      if (tid < tile) Ms[tid] = a.has_mask ? mask[s0 + k0 + tid] : uchar(1);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (has_q) {
        const bool valid_k = (lane < tile) && (Ms[lane] != 0);
        float sc = -INFINITY;
        if (valid_k) {
          float dot = 0.f;
          for (uint e = 0; e < hd; e++) dot = fma(myQ[e], KsT[e * ATTN_BK + lane], dot);
          sc = dot * a.scale;
        }
        const float mx_t = simd_max(sc);
        if (mx_t != -INFINITY) {
          const float mx_new = max(mx, mx_t);
          const float alpha = (mx == -INFINITY) ? 0.f : exp(mx - mx_new);
          const float w = valid_k ? exp(sc - mx_new) : 0.f;
          const float z_t = simd_sum(w);
          o0 *= alpha;
          o1 *= alpha;
          z = z * alpha + z_t;
          mx = mx_new;
          for (uint j = 0; j < tile; j++) {
            const float p = simd_shuffle(w, ushort(j));
            if (lane < hd) o0 = fma(p, Vs[j * 64 + lane], o0);
            if (lane + 32 < hd) o1 = fma(p, Vs[j * 64 + lane + 32], o1);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_q) {
      const float inv_z = 1.f / z;
      device float* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = o0 * inv_z;
      if (lane + 32 < hd) o[lane + 32] = o1 * inv_z;
    }
  }
}

// ---- causal attention (single new position per row, zero smem) --------------

struct CausalArgs {
  uint rows, d, heads, R;
  float scale;
};

kernel void causal_attend(device const float* qkv [[buffer(0)]], device const float* Kc [[buffer(1)]],
                          device const float* Vc [[buffer(2)]], device const uint* valid [[buffer(3)]],
                          device float* out [[buffer(4)]], device float* nk [[buffer(5)]],
                          device float* nv [[buffer(6)]], constant CausalArgs& a [[buffer(7)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint job = tg * SG + sg;
  if (job >= a.rows * a.heads) return;
  const uint i = job / a.heads, h = job % a.heads, hd = a.d / a.heads;
  const uint V = valid[i], T = V + 1;
  device const float* row = qkv + i * 3 * a.d;
  device const float* q = row + h * hd;
  device const float* kn = row + a.d + h * hd;
  device const float* vn = row + 2 * a.d + h * hd;

  const uint chunks = (T + 31) >> 5;
  float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float mx = -INFINITY;
  for (uint u = 0; u < chunks; u++) {
    const uint j = lane + (u << 5);
    if (j < T) {
      device const float* k = (j < V) ? (Kc + (i * a.R + j) * a.d + h * hd) : kn;
      float dot = 0.f;
      for (uint e = 0; e < hd; e++) dot = fma(q[e], k[e], dot);
      sc[u] = dot * a.scale;
    }
    mx = max(mx, sc[u]);
  }
  mx = simd_max(mx);
  float z = 0.f;
  for (uint u = 0; u < chunks; u++) {
    sc[u] = (sc[u] == -INFINITY) ? 0.f : exp(sc[u] - mx);
    z += sc[u];
  }
  const float inv_z = 1.f / simd_sum(z);
  for (uint u = 0; u < chunks; u++) sc[u] *= inv_z;

  float o0 = 0.f, o1 = 0.f;
  for (uint j = 0; j < T; j++) {
    const float mine = (j < 32) ? sc[0] : (j < 64) ? sc[1] : (j < 96) ? sc[2] : sc[3];
    const float p = simd_shuffle(mine, ushort(j & 31));
    device const float* v = (j < V) ? (Vc + (i * a.R + j) * a.d + h * hd) : vn;
    if (lane < hd) o0 = fma(p, v[lane], o0);
    if (lane + 32 < hd) o1 = fma(p, v[lane + 32], o1);
  }
  device float* o = out + i * a.d + h * hd;
  if (lane < hd) {
    o[lane] = o0;
    nk[i * a.d + h * hd + lane] = kn[lane];
    nv[i * a.d + h * hd + lane] = vn[lane];
  }
  if (lane + 32 < hd) {
    o[lane + 32] = o1;
    nk[i * a.d + h * hd + lane + 32] = kn[lane + 32];
    nv[i * a.d + h * hd + lane + 32] = vn[lane + 32];
  }
}

// ---- batched causal prefill attention ---------------------------------------

struct PrefillAttnArgs {
  uint d, heads, R;
  float scale;
};

kernel void causal_prefill_attend(device const float* qkv [[buffer(0)]], device const uint* seq_start [[buffer(1)]],
                                  device const uint* t0_arr [[buffer(2)]], device float* out [[buffer(3)]],
                                  device float* Kc [[buffer(4)]], device float* Vc [[buffer(5)]],
                                  constant PrefillAttnArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float Qs[SG * 64];
  threadgroup float KsT[64 * ATTN_BK];
  threadgroup float Vs[ATTN_BK * 64];

  const uint seq = tg / a.heads, h = tg % a.heads, hd = a.d / a.heads, D3 = 3 * a.d;
  const uint s0 = seq_start[seq], T = seq_start[seq + 1] - s0;
  if (T == 0) return;

  const uint t0 = t0_arr[seq];
  device float* kbase = Kc + (seq * a.R) * a.d + h * hd;
  device float* vbase = Vc + (seq * a.R) * a.d + h * hd;
  threadgroup float* myQ = Qs + sg * 64;

  const uint first_store = (T > a.R) ? (T - a.R) : 0u;
  const uint n_store = (T - first_store) * hd;
  for (uint idx = tid; idx < n_store; idx += SG * 32) {
    const uint j = first_store + idx / hd, e = idx % hd;
    device const float* row = qkv + (s0 + j) * D3 + h * hd;
    const uint slot = (t0 + j) % a.R;
    kbase[slot * a.d + e] = row[a.d + e];
    vbase[slot * a.d + e] = row[2 * a.d + e];
  }

  for (uint q0 = 0; q0 < T; q0 += SG) {
    const uint i = q0 + sg;
    const bool has_q = i < T;
    if (has_q) {
      device const float* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = q[lane];
      if (lane + 32 < hd) myQ[lane + 32] = q[lane + 32];
    }
    float mx = -INFINITY, z = 0.f, o0 = 0.f, o1 = 0.f;
    const uint max_i = min(q0 + SG - 1, T - 1);
    const uint lo_q0 = (q0 > a.R) ? (q0 - a.R) : 0u;
    for (uint k0 = (lo_q0 / ATTN_BK) * ATTN_BK; k0 <= max_i; k0 += ATTN_BK) {
      const uint tile = min(ATTN_BK, T - k0);
      const uint total = tile * hd;
      for (uint idx = tid; idx < total; idx += SG * 32) {
        const uint j = idx / hd, e = idx % hd;
        device const float* row = qkv + (s0 + k0 + j) * D3 + h * hd;
        KsT[e * ATTN_BK + j] = row[a.d + e];
        Vs[j * 64 + e] = row[2 * a.d + e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (has_q) {
        const uint lo_j = (i > a.R) ? (i - a.R) : 0u;
        const uint gj = k0 + lane;
        const bool valid_k = (lane < tile) && (gj >= lo_j) && (gj <= i);
        float sc = -INFINITY;
        if (valid_k) {
          float dot = 0.f;
          for (uint e = 0; e < hd; e++) dot = fma(myQ[e], KsT[e * ATTN_BK + lane], dot);
          sc = dot * a.scale;
        }
        const float mx_t = simd_max(sc);
        if (mx_t != -INFINITY) {
          const float mx_new = max(mx, mx_t);
          const float alpha = (mx == -INFINITY) ? 0.f : exp(mx - mx_new);
          const float w = valid_k ? exp(sc - mx_new) : 0.f;
          const float z_t = simd_sum(w);
          o0 *= alpha;
          o1 *= alpha;
          z = z * alpha + z_t;
          mx = mx_new;
          for (uint j = 0; j < tile; j++) {
            const float p = simd_shuffle(w, ushort(j));
            if (lane < hd) o0 = fma(p, Vs[j * 64 + lane], o0);
            if (lane + 32 < hd) o1 = fma(p, Vs[j * 64 + lane + 32], o1);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_q) {
      const float inv_z = 1.f / z;
      device float* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = o0 * inv_z;
      if (lane + 32 < hd) o[lane + 32] = o1 * inv_z;
    }
  }
}

// ---- the decision block's heads (vectorized float4 dot products) ------------

struct HeadArgs {
  uint rows, d, T, choices, req_tokens;
  uint value_w, value_b, key_b, ke;
  float inv_sqrt_d;
};

kernel void heads(device const float* P [[buffer(0)]], device const float* x [[buffer(1)]],
                  device const float* qv [[buffer(2)]], device const float* Kr [[buffer(3)]],
                  device const int* tgt [[buffer(4)]], device const uint* ch [[buffer(5)]],
                  device const uint* n [[buffer(6)]], device float* logits [[buffer(7)]],
                  device float* value [[buffer(8)]], constant HeadArgs& a [[buffer(9)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  const uint per = a.choices + 3, job = tg * SG + sg;
  if (job >= a.rows * per) return;
  const uint i = job / per, c = job % per, d4 = a.d >> 2;
  if (c >= a.choices) {
    const uint o = c - a.choices;
    device const float4* xi = (device const float4*)(x + i * a.T * a.d);
    device const float4* vw = (device const float4*)(P + a.value_w + o * a.d);
    float s = 0.f;
    for (uint j4 = lane; j4 < d4; j4 += 32) s += dot(vw[j4], xi[j4]);
    s = simd_sum(s);
    if (lane == 0) value[i * 3 + o] = s + P[a.value_b + o];
    return;
  }
  if (c >= n[i]) {
    if (lane == 0) logits[i * a.choices + c] = -INFINITY;
    return;
  }
  const int t = tgt[i * a.choices + c];
  const uint e = ch[i * a.choices + c];
  device const float4* q4 = (device const float4*)(qv + i * a.d);
  device const float4* ke4 = (device const float4*)(P + a.ke + e * a.d);
  device const float4* kb4 = (device const float4*)(P + a.key_b);
  device const float4* kr4 = (t >= 0) ? (device const float4*)(Kr + (i * a.req_tokens + uint(t)) * a.d) : nullptr;
  float s = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 k = ke4[j4] + kb4[j4];
    if (t >= 0) k += kr4[j4];
    s += dot(q4[j4], k);
  }
  s = simd_sum(s);
  if (lane == 0) logits[i * a.choices + c] = s * a.inv_sqrt_d;
}
