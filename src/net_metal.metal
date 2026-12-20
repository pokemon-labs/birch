// The causal net's forward pass on Apple GPUs: src/net.hpp's math as Metal
// compute kernels, for src/net_metal.mm. CMake embeds this file in _net as a
// string; compiled at load time (newLibraryWithSource, fast math on, F16=0
// for float32 or F16=1 for half weights/activations with float32 accumulation).
//
// Kernels assume 32-wide SIMD-groups (Apple GPUs; net_metal.mm checks) and
// 128-thread threadgroups. Layouts are net.hpp's: rows of d elements,
// qkv rows [q | k | v], linears' weights [out, in]. KV cache buffers (K, V)
// stay float32 so they can be shared zero-copy with numpy.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef F16
#define F16 0
#endif

#if F16
typedef half val_t;
typedef half4 val4_t;
typedef simdgroup_half8x8 mat_t;
#else
typedef float val_t;
typedef float4 val4_t;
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

// ---- GEMM: y[M, N] (+)= f(x[M, K] W[N, K]^T + b) ----------------------------
// x's row m is x + (has_rows ? rows[m] : m) * lda. K, N, and lda are multiples
// of 4. Accumulates in float32 regardless of F16.

struct GemmArgs {
  uint M, N, K, lda;
  uint has_bias, has_rows, gelu, accumulate;
};

constant constexpr uint BM = 64, BN = 64, BK = 32, LDS = BK + 4;

kernel void gemm(device const val_t* x [[buffer(0)]], device const val_t* W [[buffer(1)]],
                 device const val_t* bias [[buffer(2)]], device val_t* y [[buffer(3)]],
                 device const uint* rows [[buffer(4)]], constant GemmArgs& a [[buffer(5)]],
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
  // Large enough for both As+Bs ((64+64)*36 val_t) and Cs (64*64 float = 4096 float)
  threadgroup float smem[(BM + BN) * LDS];
  threadgroup val_t* As = (threadgroup val_t*)smem;
  threadgroup val_t* Bs = As + BM * LDS;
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
        *(threadgroup val4_t*)(As + r * LDS + c) = *(device const val4_t*)(x + (m0 + r) * a.lda + k);
        *(threadgroup val4_t*)(Bs + r * LDS + c) = *(device const val4_t*)(W + (n0 + r) * a.K + k);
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
        val4_t va = val4_t(0), vb = val4_t(0);
        const uint m = m0 + r, n = n0 + r;
        if (m < a.M && k < a.K) va = *(device const val4_t*)(x + (a.has_rows ? rows[m] : m) * a.lda + k);
        if (n < a.N && k < a.K) vb = *(device const val4_t*)(W + n * a.K + k);
        *(threadgroup val4_t*)(As + r * LDS + c) = va;
        *(threadgroup val4_t*)(Bs + r * LDS + c) = vb;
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

  threadgroup float* Cs = smem;
  for (uint i = 0; i < 4; i++)
    for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], Cs + (sm * 32 + i * 8) * BN + sn * 32 + j * 8, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Vectorized float4 epilogue (BN=64, N is a multiple of 4)
  for (uint e4 = tid; e4 < (BM * BN) / 4; e4 += SG * 32) {
    const uint r = e4 >> 4, c = (e4 & 15) << 2;
    const uint m = m0 + r, n = n0 + c;
    if (m >= a.M || n >= a.N) continue;
    float4 v = *(threadgroup const float4*)(Cs + r * BN + c);
    if (a.has_bias) v += float4(*(device const val4_t*)(bias + n));
    if (a.gelu) v = gelu4(v);
    device val4_t* o = (device val4_t*)(y + m * a.N + n);
    *o = a.accumulate ? val4_t(float4(*o) + v) : val4_t(v);
  }
}

// Small-tile GEMM (16x32x32) for small M or narrow N (causal layers, query,
// prefill/root batches): 8x more threadgroups than 64x64.
constant constexpr uint SBM = 16, SBN = 32, SBK = 32, SLDS = SBK + 4;

kernel void gemm_small(device const val_t* x [[buffer(0)]], device const val_t* W [[buffer(1)]],
                       device const val_t* bias [[buffer(2)]], device val_t* y [[buffer(3)]],
                       device const uint* rows [[buffer(4)]], constant GemmArgs& a [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float smem[(SBM + SBN) * SLDS];
  threadgroup val_t* As = (threadgroup val_t*)smem;
  threadgroup val_t* Bs = As + SBM * SLDS;
  const uint m0 = tg.y * SBM, n0 = tg.x * SBN;
  const uint sm = sg >> 1, sn = sg & 1;  // 2x2 grid of 8x16 SIMD-group tiles
  simdgroup_float8x8 acc[2];
  acc[0] = make_filled_simdgroup_matrix<float, 8>(0.f);
  acc[1] = make_filled_simdgroup_matrix<float, 8>(0.f);

  const uint ra = tid >> 3, ca = (tid & 7) << 2;  // 16*32/4 = 128 -> 1 val4_t/thread
  const uint rb0 = tid >> 3, cb = (tid & 7) << 2; // 32*32/4 = 256 -> 2 val4_t/thread
  const bool fast = (m0 + SBM <= a.M) && (n0 + SBN <= a.N) && ((a.K & (SBK - 1)) == 0) && !a.has_rows;

  if (fast) {
    for (uint k0 = 0; k0 < a.K; k0 += SBK) {
      *(threadgroup val4_t*)(As + ra * SLDS + ca) = *(device const val4_t*)(x + (m0 + ra) * a.lda + k0 + ca);
      *(threadgroup val4_t*)(Bs + rb0 * SLDS + cb) = *(device const val4_t*)(W + (n0 + rb0) * a.K + k0 + cb);
      *(threadgroup val4_t*)(Bs + (rb0 + 16) * SLDS + cb) =
          *(device const val4_t*)(W + (n0 + rb0 + 16) * a.K + k0 + cb);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < SBK; kk += 8) {
        mat_t af, bf0, bf1;
        simdgroup_load(af, As + sm * 8 * SLDS + kk, SLDS);
        simdgroup_load(bf0, Bs + (sn * 16) * SLDS + kk, SLDS, ulong2(0, 0), true);
        simdgroup_load(bf1, Bs + (sn * 16 + 8) * SLDS + kk, SLDS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0], af, bf0, acc[0]);
        simdgroup_multiply_accumulate(acc[1], af, bf1, acc[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    for (uint k0 = 0; k0 < a.K; k0 += SBK) {
      const uint k = k0 + ca;
      val4_t va = val4_t(0);
      if (m0 + ra < a.M && k < a.K)
        va = *(device const val4_t*)(x + (a.has_rows ? rows[m0 + ra] : (m0 + ra)) * a.lda + k);
      *(threadgroup val4_t*)(As + ra * SLDS + ca) = va;

      val4_t vb0 = val4_t(0), vb1 = val4_t(0);
      if (n0 + rb0 < a.N && k < a.K) vb0 = *(device const val4_t*)(W + (n0 + rb0) * a.K + k);
      if (n0 + rb0 + 16 < a.N && k < a.K) vb1 = *(device const val4_t*)(W + (n0 + rb0 + 16) * a.K + k);
      *(threadgroup val4_t*)(Bs + rb0 * SLDS + cb) = vb0;
      *(threadgroup val4_t*)(Bs + (rb0 + 16) * SLDS + cb) = vb1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0; kk < SBK; kk += 8) {
        mat_t af, bf0, bf1;
        simdgroup_load(af, As + sm * 8 * SLDS + kk, SLDS);
        simdgroup_load(bf0, Bs + (sn * 16) * SLDS + kk, SLDS, ulong2(0, 0), true);
        simdgroup_load(bf1, Bs + (sn * 16 + 8) * SLDS + kk, SLDS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0], af, bf0, acc[0]);
        simdgroup_multiply_accumulate(acc[1], af, bf1, acc[1]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float* Cs = smem;
  simdgroup_store(acc[0], Cs + sm * 8 * SBN + sn * 16, SBN);
  simdgroup_store(acc[1], Cs + sm * 8 * SBN + sn * 16 + 8, SBN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 16*32/4 = 128 -> 1 val4_t per thread
  const uint r = tid >> 3, c = (tid & 7) << 2;
  const uint m = m0 + r, n = n0 + c;
  if (m < a.M && n < a.N) {
    float4 v = *(threadgroup const float4*)(Cs + r * SBN + c);
    if (a.has_bias) v += float4(*(device const val4_t*)(bias + n));
    if (a.gelu) v = gelu4(v);
    device val4_t* o = (device val4_t*)(y + m * a.N + n);
    *o = a.accumulate ? val4_t(float4(*o) + v) : val4_t(v);
  }
}

// ---- layer norm: y[dst[r]] = norm(x[src[r]]) (+ P[posoff[r]]) ---------------
// One SIMD-group per row. Single-pass register-cached for d <= 512.

struct NormArgs {
  uint rows, d, has_src, has_dst, has_pos;
  float eps;
};

kernel void layer_norm(device const val_t* x [[buffer(0)]], device val_t* y [[buffer(1)]],
                       device const val_t* w [[buffer(2)]], device const val_t* b [[buffer(3)]],
                       device const uint* src [[buffer(4)]], device const uint* dst [[buffer(5)]],
                       device const val_t* P [[buffer(6)]], device const uint* posoff [[buffer(7)]],
                       constant NormArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg * SG + sg;
  if (r >= a.rows) return;
  device const val4_t* xi = (device const val4_t*)(x + (a.has_src ? src[r] : r) * a.d);
  device val4_t* yi = (device val4_t*)(y + (a.has_dst ? dst[r] : r) * a.d);
  device const val4_t* wi = (device const val4_t*)w;
  device const val4_t* bi = (device const val4_t*)b;
  device const val4_t* pi = a.has_pos ? (device const val4_t*)(P + posoff[r]) : nullptr;
  const uint d4 = a.d >> 2;

  if (d4 <= 128) {  // d <= 512: up to 4 float4s per lane in registers
    float4 reg[4];
    float s = 0.f;
    uint k = 0;
    for (uint j4 = lane; j4 < d4; j4 += 32, k++) {
      float4 v4 = float4(xi[j4]);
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
      float4 outv = (reg[i] - mean) * inv * float4(wi[j4]) + float4(bi[j4]);
      if (a.has_pos) outv += float4(pi[j4]);
      yi[j4] = val4_t(outv);
    }
    return;
  }

  float s = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 v4 = float4(xi[j4]);
    s += (v4.x + v4.y) + (v4.z + v4.w);
  }
  const float mean = simd_sum(s) / float(a.d);
  float v = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 t = float4(xi[j4]) - mean;
    v += dot(t, t);
  }
  const float inv = rsqrt(simd_sum(v) / float(a.d) + a.eps);
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 outv = (float4(xi[j4]) - mean) * inv * float4(wi[j4]) + float4(bi[j4]);
    if (a.has_pos) outv += float4(pi[j4]);
    yi[j4] = val4_t(outv);
  }
}

// ---- token embeddings: out[t] = sum of coef * row over t's terms ------------
// Inverted loop (q outside, float4 accumulators in registers for d <= 256).

struct EmbedArgs {
  uint tokens, d;
};

kernel void embed(device const val_t* P [[buffer(0)]], device const val_t* A [[buffer(1)]],
                  device const uint* start [[buffer(2)]], device const uint* count [[buffer(3)]],
                  device const uint* off [[buffer(4)]], device const float* coef [[buffer(5)]],
                  device val_t* out [[buffer(6)]], constant EmbedArgs& a [[buffer(7)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * SG + sg;
  if (t >= a.tokens) return;
  const uint s0 = start[t], n = count[t], d4 = a.d >> 2;
  device val4_t* o4 = (device val4_t*)(out + t * a.d);

  if (d4 <= 64) {  // d <= 256: at most 2 float4s per lane
    float4 acc0 = 0.f, acc1 = 0.f;
    const bool h0 = lane < d4, h1 = (lane + 32) < d4;
    for (uint q = 0; q < n; q++) {
      const uint o = off[s0 + q];
      const float c = coef[s0 + q];
      device const val4_t* src = (device const val4_t*)((o & 0x80000000u) ? (A + (o & 0x7FFFFFFFu)) : (P + o));
      if (h0) acc0 = fma(float4(src[lane]), c, acc0);
      if (h1) acc1 = fma(float4(src[lane + 32]), c, acc1);
    }
    if (h0) o4[lane] = val4_t(acc0);
    if (h1) o4[lane + 32] = val4_t(acc1);
    return;
  }

  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 acc = 0.f;
    for (uint q = 0; q < n; q++) {
      const uint o = off[s0 + q];
      device const val4_t* src = (device const val4_t*)((o & 0x80000000u) ? (A + (o & 0x7FFFFFFFu)) : (P + o));
      acc = fma(float4(src[j4]), coef[s0 + q], acc);
    }
    o4[j4] = val4_t(acc);
  }
}

// ---- the line encoder's input: each slot's folded table row (vectorized) ----

struct SlotArgs {
  uint lines, fd, slots, hp_slot, hp_w, hp_b;
  uint tab[16];
};

kernel void line_slots(device const val_t* P [[buffer(0)]], device const int* v [[buffer(1)]],
                       device const float* hp [[buffer(2)]], device val_t* e [[buffer(3)]],
                       constant SlotArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const uint fd4 = a.fd >> 2, W4 = a.slots * fd4;
  if (gid >= a.lines * W4) return;
  const uint l = gid / W4, c4 = gid % W4, s = c4 / fd4, f4 = c4 % fd4;
  device val4_t* e4 = (device val4_t*)e;
  if (s == a.hp_slot) {
    const float h0 = hp[l * 2], h1 = hp[l * 2 + 1];
    const uint f = f4 << 2;
    float4 res;
    res.x = float(P[a.hp_w + (f + 0) * 2]) * h0 + float(P[a.hp_w + (f + 0) * 2 + 1]) * h1 + float(P[a.hp_b + f + 0]);
    res.y = float(P[a.hp_w + (f + 1) * 2]) * h0 + float(P[a.hp_w + (f + 1) * 2 + 1]) * h1 + float(P[a.hp_b + f + 1]);
    res.z = float(P[a.hp_w + (f + 2) * 2]) * h0 + float(P[a.hp_w + (f + 2) * 2 + 1]) * h1 + float(P[a.hp_b + f + 2]);
    res.w = float(P[a.hp_w + (f + 3) * 2]) * h0 + float(P[a.hp_w + (f + 3) * 2 + 1]) * h1 + float(P[a.hp_b + f + 3]);
    e4[gid] = val4_t(res);
  } else {
    device const val4_t* src = (device const val4_t*)(P + a.tab[s] + uint(v[l * a.slots + s]) * a.fd);
    e4[gid] = src[f4];
  }
}

// ---- self-attention (smem-staged, coalesced, bank-conflict-free) ------------
// A threadgroup (4 SIMD-groups) per (sequence, head). Head size <= 64.
// Fast path for T <= 32 loads K and V into smem once for the whole sequence;
// T > 32 tiles K and V in blocks of 32 with online softmax.

struct AttnArgs {
  uint d, heads, has_mask;
  float scale;
};

constant constexpr uint ATTN_BK = 32;

kernel void attend(device const val_t* qkv [[buffer(0)]], device const uint* start [[buffer(1)]],
                   device const uchar* mask [[buffer(2)]], device val_t* out [[buffer(3)]],
                   constant AttnArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float Qs[SG * 64];
  threadgroup float KsT[64 * ATTN_BK];  // [e][j]: lane j reads stride-1
  threadgroup float Vs[ATTN_BK * 64];   // [j][e]: lane e reads stride-1
  threadgroup uchar Ms[ATTN_BK];

  const uint seq = tg / a.heads, h = tg % a.heads, hd = a.d / a.heads, D3 = 3 * a.d;
  const uint s0 = start[seq], T = start[seq + 1] - s0;
  if (T == 0) return;

  if (T <= ATTN_BK) {
    // Load K and V once for all queries (coalesced)
    const uint total = T * hd;
    for (uint idx = tid; idx < total; idx += SG * 32) {
      const uint j = idx / hd, e = idx % hd;
      device const val_t* row = qkv + (s0 + j) * D3 + h * hd;
      KsT[e * ATTN_BK + j] = float(row[a.d + e]);
      Vs[j * 64 + e] = float(row[2 * a.d + e]);
    }
    if (tid < T) Ms[tid] = a.has_mask ? mask[s0 + tid] : uchar(1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_k = (lane < T) && (Ms[lane] != 0);
    threadgroup float* myQ = Qs + sg * 64;
    for (uint i = sg; i < T; i += SG) {
      device const val_t* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = float(q[lane]);
      if (lane + 32 < hd) myQ[lane + 32] = float(q[lane + 32]);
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
      device val_t* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = val_t(o0);
      if (lane + 32 < hd) o[lane + 32] = val_t(o1);
    }
    return;
  }

  // T > 32: tiled online softmax in blocks of ATTN_BK=32 keys
  threadgroup float* myQ = Qs + sg * 64;
  for (uint q0 = 0; q0 < T; q0 += SG) {
    const uint i = q0 + sg;
    const bool has_q = i < T;
    if (has_q) {
      device const val_t* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = float(q[lane]);
      if (lane + 32 < hd) myQ[lane + 32] = float(q[lane + 32]);
    }
    float mx = -INFINITY, z = 0.f, o0 = 0.f, o1 = 0.f;
    for (uint k0 = 0; k0 < T; k0 += ATTN_BK) {
      const uint tile = min(ATTN_BK, T - k0);
      const uint total = tile * hd;
      for (uint idx = tid; idx < total; idx += SG * 32) {
        const uint j = idx / hd, e = idx % hd;
        device const val_t* row = qkv + (s0 + k0 + j) * D3 + h * hd;
        KsT[e * ATTN_BK + j] = float(row[a.d + e]);
        Vs[j * 64 + e] = float(row[2 * a.d + e]);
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
      device val_t* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = val_t(o0 * inv_z);
      if (lane + 32 < hd) o[lane + 32] = val_t(o1 * inv_z);
    }
  }
}

// ---- causal attention (single new position per row, coalesced K/V) ----------
// When direct_kv != 0, reads K/V directly from the caller's [S, R, d] layer
// slice using keys[i] and writes the new key/value directly into slot t[i] % R
// after all reads complete (zero-copy). Otherwise uses gathered [rows, R, d]
// scratch buffers and writes nk/nv [rows, d].

struct CausalArgs {
  uint rows, d, heads, R, direct_kv;
  float scale;
};

kernel void causal_attend(device const val_t* qkv [[buffer(0)]], device float* Kc [[buffer(1)]],
                          device float* Vc [[buffer(2)]], device const uint* keys [[buffer(3)]],
                          device const uint* pos_t [[buffer(4)]], device val_t* out [[buffer(5)]],
                          device float* nk [[buffer(6)]], device float* nv [[buffer(7)]],
                          constant CausalArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sc_all[SG * 128];
  const uint job = tg * SG + sg;
  if (job >= a.rows * a.heads) return;
  const uint i = job / a.heads, h = job % a.heads, hd = a.d / a.heads;
  const uint t_i = pos_t[i];
  const uint V = min(t_i, a.R);
  const uint T = V + 1;
  const uint kv_row = a.direct_kv ? keys[i] : i;

  device const val_t* row = qkv + i * 3 * a.d;
  device const val_t* q = row + h * hd;
  device const val_t* kn = row + a.d + h * hd;
  device const val_t* vn = row + 2 * a.d + h * hd;
  device float* kbase = Kc + (kv_row * a.R) * a.d + h * hd;
  device float* vbase = Vc + (kv_row * a.R) * a.d + h * hd;

  const bool l0 = lane < hd, l1 = (lane + 32) < hd;
  const float q0 = l0 ? float(q[lane]) : 0.f;
  const float q1 = l1 ? float(q[lane + 32]) : 0.f;
  const float kn0 = l0 ? float(kn[lane]) : 0.f;
  const float kn1 = l1 ? float(kn[lane + 32]) : 0.f;
  const float vn0 = l0 ? float(vn[lane]) : 0.f;
  const float vn1 = l1 ? float(vn[lane + 32]) : 0.f;

  threadgroup float* sc = sc_all + sg * 128;
  float mx = -INFINITY;
  for (uint j = 0; j < V; j++) {
    device const float* k = kbase + j * a.d;
    const float k0 = l0 ? k[lane] : 0.f;
    const float k1 = l1 ? k[lane + 32] : 0.f;
    const float dot = simd_sum(fma(q0, k0, q1 * k1)) * a.scale;
    if (lane == 0) sc[j] = dot;
    mx = max(mx, dot);
  }
  {
    const float dot = simd_sum(fma(q0, kn0, q1 * kn1)) * a.scale;
    if (lane == 0) sc[V] = dot;
    mx = max(mx, dot);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float z = 0.f;
  for (uint j = lane; j < T; j += 32) {
    const float e = exp(sc[j] - mx);
    sc[j] = e;
    z += e;
  }
  const float inv_z = 1.f / simd_sum(z);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float o0 = 0.f, o1 = 0.f;
  for (uint j = 0; j < V; j++) {
    const float p = sc[j];
    device const float* v = vbase + j * a.d;
    if (l0) o0 = fma(p, v[lane], o0);
    if (l1) o1 = fma(p, v[lane + 32], o1);
  }
  {
    const float p = sc[V];
    if (l0) o0 = fma(p, vn0, o0);
    if (l1) o1 = fma(p, vn1, o1);
  }

  device val_t* o = out + i * a.d + h * hd;
  if (l0) o[lane] = val_t(o0 * inv_z);
  if (l1) o[lane + 32] = val_t(o1 * inv_z);

  // All reads of kbase/vbase are complete; now write the new K/V slot.
  if (a.direct_kv) {
    const uint slot = t_i % a.R;
    if (l0) {
      kbase[slot * a.d + lane] = kn0;
      vbase[slot * a.d + lane] = vn0;
    }
    if (l1) {
      kbase[slot * a.d + lane + 32] = kn1;
      vbase[slot * a.d + lane + 32] = vn1;
    }
  } else {
    if (l0) {
      nk[i * a.d + h * hd + lane] = kn0;
      nv[i * a.d + h * hd + lane] = vn0;
    }
    if (l1) {
      nk[i * a.d + h * hd + lane + 32] = kn1;
      nv[i * a.d + h * hd + lane + 32] = vn1;
    }
  }
}

// ---- batched causal prefill attention ---------------------------------------
// Runs entire sequences [seq_start[s], seq_start[s+1]) in parallel with a
// sliding-window causal mask (window = R + 1), writing each position's K/V to
// K/V cache slot (t0[s] + i) % R (for the last min(T, R) positions).

struct PrefillAttnArgs {
  uint d, heads, R, direct_kv;
  float scale;
};

kernel void causal_prefill_attend(device const val_t* qkv [[buffer(0)]], device const uint* seq_start [[buffer(1)]],
                                  device const uint* keys [[buffer(2)]], device const uint* t0_arr [[buffer(3)]],
                                  device val_t* out [[buffer(4)]], device float* Kc [[buffer(5)]],
                                  device float* Vc [[buffer(6)]], constant PrefillAttnArgs& a [[buffer(7)]],
                                  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float Qs[SG * 64];
  threadgroup float KsT[64 * ATTN_BK];
  threadgroup float Vs[ATTN_BK * 64];

  const uint seq = tg / a.heads, h = tg % a.heads, hd = a.d / a.heads, D3 = 3 * a.d;
  const uint s0 = seq_start[seq], T = seq_start[seq + 1] - s0;
  if (T == 0) return;

  const uint kv_row = a.direct_kv ? keys[seq] : seq;
  const uint t0 = t0_arr[seq];
  device float* kbase = Kc + (kv_row * a.R) * a.d + h * hd;
  device float* vbase = Vc + (kv_row * a.R) * a.d + h * hd;
  threadgroup float* myQ = Qs + sg * 64;

  if (T <= ATTN_BK) {
    const uint total = T * hd;
    for (uint idx = tid; idx < total; idx += SG * 32) {
      const uint j = idx / hd, e = idx % hd;
      device const val_t* row = qkv + (s0 + j) * D3 + h * hd;
      const float kv = float(row[a.d + e]);
      const float vv = float(row[2 * a.d + e]);
      KsT[e * ATTN_BK + j] = kv;
      Vs[j * 64 + e] = vv;
      if (j + a.R >= T) {
        const uint slot = (t0 + j) % a.R;
        kbase[slot * a.d + e] = kv;
        vbase[slot * a.d + e] = vv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sg; i < T; i += SG) {
      device const val_t* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = float(q[lane]);
      if (lane + 32 < hd) myQ[lane + 32] = float(q[lane + 32]);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint lo_j = (i > a.R) ? (i - a.R) : 0u;
      const bool valid_k = (lane >= lo_j) && (lane <= i);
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
      for (uint j = lo_j; j <= i; j++) {
        const float p = simd_shuffle(prob, ushort(j));
        if (lane < hd) o0 = fma(p, Vs[j * 64 + lane], o0);
        if (lane + 32 < hd) o1 = fma(p, Vs[j * 64 + lane + 32], o1);
      }
      device val_t* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = val_t(o0);
      if (lane + 32 < hd) o[lane + 32] = val_t(o1);
    }
    return;
  }

  // General T > 32: write the last min(T, R) K/V entries, then tiled causal attention
  const uint first_store = (T > a.R) ? (T - a.R) : 0u;
  const uint n_store = (T - first_store) * hd;
  for (uint idx = tid; idx < n_store; idx += SG * 32) {
    const uint j = first_store + idx / hd, e = idx % hd;
    device const val_t* row = qkv + (s0 + j) * D3 + h * hd;
    const uint slot = (t0 + j) % a.R;
    kbase[slot * a.d + e] = float(row[a.d + e]);
    vbase[slot * a.d + e] = float(row[2 * a.d + e]);
  }

  for (uint q0 = 0; q0 < T; q0 += SG) {
    const uint i = q0 + sg;
    const bool has_q = i < T;
    if (has_q) {
      device const val_t* q = qkv + (s0 + i) * D3 + h * hd;
      if (lane < hd) myQ[lane] = float(q[lane]);
      if (lane + 32 < hd) myQ[lane + 32] = float(q[lane + 32]);
    }
    float mx = -INFINITY, z = 0.f, o0 = 0.f, o1 = 0.f;
    const uint max_i = min(q0 + SG - 1, T - 1);
    const uint lo_q0 = (q0 > a.R) ? (q0 - a.R) : 0u;
    for (uint k0 = (lo_q0 / ATTN_BK) * ATTN_BK; k0 <= max_i; k0 += ATTN_BK) {
      const uint tile = min(ATTN_BK, T - k0);
      const uint total = tile * hd;
      for (uint idx = tid; idx < total; idx += SG * 32) {
        const uint j = idx / hd, e = idx % hd;
        device const val_t* row = qkv + (s0 + k0 + j) * D3 + h * hd;
        KsT[e * ATTN_BK + j] = float(row[a.d + e]);
        Vs[j * 64 + e] = float(row[2 * a.d + e]);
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
      device val_t* o = out + (s0 + i) * a.d + h * hd;
      if (lane < hd) o[lane] = val_t(o0 * inv_z);
      if (lane + 32 < hd) o[lane + 32] = val_t(o1 * inv_z);
    }
  }
}

// ---- the decision block's heads (vectorized val4_t dot products) ------------

struct HeadArgs {
  uint rows, d, T, choices, req_tokens;
  uint value_w, value_b, key_b, ke;
  float inv_sqrt_d;
};

kernel void heads(device const val_t* P [[buffer(0)]], device const val_t* x [[buffer(1)]],
                  device const val_t* qv [[buffer(2)]], device const val_t* Kr [[buffer(3)]],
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
    device const val4_t* xi = (device const val4_t*)(x + i * a.T * a.d);
    device const val4_t* vw = (device const val4_t*)(P + a.value_w + o * a.d);
    float s = 0.f;
    for (uint j4 = lane; j4 < d4; j4 += 32) s += dot(float4(vw[j4]), float4(xi[j4]));
    s = simd_sum(s);
    if (lane == 0) value[i * 3 + o] = s + float(P[a.value_b + o]);
    return;
  }
  if (c >= n[i]) {
    if (lane == 0) logits[i * a.choices + c] = -INFINITY;
    return;
  }
  const int t = tgt[i * a.choices + c];
  const uint e = ch[i * a.choices + c];
  device const val4_t* q4 = (device const val4_t*)(qv + i * a.d);
  device const val4_t* ke4 = (device const val4_t*)(P + a.ke + e * a.d);
  device const val4_t* kb4 = (device const val4_t*)(P + a.key_b);
  device const val4_t* kr4 = (t >= 0) ? (device const val4_t*)(Kr + (i * a.req_tokens + uint(t)) * a.d) : nullptr;
  float s = 0.f;
  for (uint j4 = lane; j4 < d4; j4 += 32) {
    float4 k = float4(ke4[j4]) + float4(kb4[j4]);
    if (t >= 0) k += float4(kr4[j4]);
    s += dot(float4(q4[j4]), k);
  }
  s = simd_sum(s);
  if (lane == 0) logits[i * a.choices + c] = s * a.inv_sqrt_d;
}
