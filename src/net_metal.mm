// src/net.hpp's forward pass on the GPU: the same math as Net::act and
// Net::prefill, every layer on Metal (the kernels: src/net_metal.metal).
// Supports float32 (default, matches CPU to ~1e-5) and FP16 mixed-precision
// (fp16=true: half weights/activations, float32 accumulation & norms/softmax).
//
// Optimizations:
// - MTLResourceStorageModePrivate for weights and all intermediate activations
//   (enables Apple Silicon GPU memory compression).
// - Zero-copy KV cache via newBufferWithBytesNoCopy when K/V are page-aligned
//   with no duplicate keys in the batch (eliminates ~65-130 MB/call memcpy).
// - Small-tile GEMM (16x32) for small M / narrow N (causal layers, query, root).
// - Fused update_norm + causal position add.
// - Batched parallel causal prefill (one command buffer for all history turns).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "net.hpp"
#include "net_metal_src.h"  // kMetalSource: src/net_metal.metal (CMake)

namespace birch::net {

namespace {

constexpr uint32_t ACT = 0x80000000u;  // a term in the activation buffer, not the parameters
constexpr int TG = 128;                // threads per threadgroup (4 SIMD-groups)

// IEEE-754 float32 -> float16 (round-to-nearest-even)
inline uint16_t float_to_f16(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    if ((mant & 0x00001000u) && ((mant & 0x00002FFFu) != 0x00001000u)) mant += 0x00002000u;
    return uint16_t(sign | (mant >> 13));
  }
  if (exp >= 31) {
    if (exp == 143 && mant != 0) return uint16_t(sign | 0x7E00u | (mant >> 13));  // NaN
    return uint16_t(sign | 0x7C00u);                                              // Inf
  }
  if ((mant & 0x00001000u) && ((mant & 0x00002FFFu) != 0x00001000u)) {
    mant += 0x00002000u;
    if (mant & 0x00800000u) {
      mant = 0;
      if (exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
      return uint16_t(sign | (uint32_t(exp + 1) << 10));
    }
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

// net_metal.metal's argument structs (must match layout exactly)
struct GemmArgs {
  uint32_t M, N, K, lda, has_bias, has_rows, gelu, accumulate;
};
struct NormArgs {
  uint32_t rows, d, has_src, has_dst, has_pos;
  float eps;
};
struct EmbedArgs {
  uint32_t tokens, d;
};
struct SlotArgs {
  uint32_t lines, fd, slots, hp_slot, hp_w, hp_b;
  uint32_t tab[16];
};
struct AttnArgs {
  uint32_t d, heads, has_mask;
  float scale;
};
struct CausalArgs {
  uint32_t rows, d, heads, R, direct_kv;
  float scale;
};
struct PrefillAttnArgs {
  uint32_t d, heads, R, direct_kv;
  float scale;
};
struct HeadArgs {
  uint32_t rows, d, T, choices, req_tokens, value_w, value_b, key_b, ke;
  float inv_sqrt_d;
};

struct Lin {
  uint32_t w = 0, b = 0, wt = 0;
  int out = 0, in = 0;
  bool bias = false;
};
struct Nrm {
  uint32_t w = 0, b = 0;
};
struct Lay {
  Nrm n1, n2;
  Lin qkv, out, lin1, lin2;
};

// Shared (CPU + GPU) buffer that only grows
struct Buf {
  id<MTLBuffer> b = nil;
  size_t cap = 0;
  template <class T>
  T* get(id<MTLDevice> dev, size_t n) {
    const size_t bytes = std::max<size_t>(n * sizeof(T), 64);
    if (bytes > cap) {
      const size_t c = std::max(bytes, cap + cap / 2);
      b = [dev newBufferWithLength:c options:MTLResourceStorageModeShared];
      if (!b) throw std::runtime_error("net (Metal): out of memory");
      cap = c;
    }
    return static_cast<T*>([b contents]);
  }
};

// Private (GPU-only) buffer that only grows — enables GPU memory compression
struct PrivBuf {
  id<MTLBuffer> b = nil;
  size_t cap = 0;
  void ensure(id<MTLDevice> dev, size_t n_elems, size_t elem_bytes) {
    const size_t bytes = std::max<size_t>(n_elems * elem_bytes, 64);
    if (bytes > cap) {
      const size_t c = std::max(bytes, cap + cap / 2);
      b = [dev newBufferWithLength:c options:MTLResourceStorageModePrivate];
      if (!b) throw std::runtime_error("net (Metal): out of memory (private)");
      cap = c;
    }
  }
};

// One row's tokens' terms: the row owns [base, base + cap) of the term arrays
struct Emit {
  uint32_t* off;
  float* coef;
  uint32_t *ts, *tc;
  uint32_t base, cap, n = 0, tok = 0, t0 = 0;
  void begin(uint32_t t) {
    tok = t;
    t0 = base + n;
  }
  void add(uint32_t o, float c) {
    if (n >= cap) throw std::logic_error("net (Metal): a row's terms overflow");
    off[base + n] = o;
    coef[base + n] = c;
    n++;
  }
  void row(uint32_t table, int r, int d) { add(table + uint32_t(r) * uint32_t(d), 1.f); }
  void col(const Lin& L, int k, float c) {
    if (c != 0.f) add(L.wt + uint32_t(k) * uint32_t(L.out), c);
  }
  void end() {
    ts[tok] = t0;
    tc[tok] = base + n - t0;
  }
};

}  // namespace

struct MetalForward {
  Net& net;
  bool fp16 = false;
  size_t elem_bytes = 4;
  size_t page_size = 16384;

  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> p_gemm = nil, p_gemm_small = nil, p_norm = nil, p_embed = nil, p_slots = nil,
                              p_attend = nil, p_causal = nil, p_prefill = nil, p_heads = nil;
  id<MTLBuffer> params = nil;
  std::mutex mu;

  // Parameter offsets (in elements, not bytes)
  std::vector<float> P;
  uint32_t tab[SLOTS] = {}, hp_w = 0, hp_b = 0;
  Lin line1, line2, header, move_scalars, mon_scalars, value_head, query, key;
  Lin field_scalars, active_scalars, mon_state;
  Nrm line_norm, update_norm, out_norm, norm;
  std::vector<Lay> update_layers, history_layers, causal_layers;
  uint32_t line_pos = 0, summary = 0, request_kind = 0, req_type = 0, species = 0, status = 0, move = 0, pos = 0;
  uint32_t gender = 0, ability = 0, item = 0;
  uint32_t value_token = 0, h_type = 0, weather = 0, type_emb = 0, lock = 0, state_type = 0, choice_key = 0;

  // GPU-only private activation scratch
  PrivBuf e, m, lines, xu, h, qkv, att, f, hist, xd, qv, kr;
  // Shared CPU<->GPU buffers
  Buf lidx, lhp, ustart, umask, uts, utc, uoff, ucoef, posoff, keys_b, t_b, seq_start;
  Buf kc, vc, nk, nv;  // fallback KV scratch when K/V aren't page-aligned or have duplicate keys
  Buf dstart, dts, dtc, doff, dcoef, nrows, qrows, krows, tgt, chb, nn, lo, vo;

  // Generation counter for O(D) duplicate-key detection
  std::vector<uint32_t> seen_key;
  uint32_t seen_gen = 1;

  MetalForward(Net& n, bool use_fp16) : net(n), fp16(use_fp16), elem_bytes(use_fp16 ? 2 : 4) {
    const long ps = ::sysconf(_SC_PAGESIZE);
    page_size = ps > 0 ? size_t(ps) : 16384;
  }

  // ---- parameters ----

  uint32_t put(const float* p, size_t n) {
    const size_t o = (P.size() + 15) & ~size_t(15);  // 16-element aligned (32B fp16 / 64B fp32)
    if (o + n >= (size_t(1) << 31)) throw std::runtime_error("net (Metal): parameters past 2^31 elements");
    P.resize(o + n, 0.f);
    if (n) std::memcpy(P.data() + o, p, n * 4);
    return uint32_t(o);
  }
  uint32_t put(const std::vector<float>& v) { return put(v.data(), v.size()); }
  Lin lin(const Linear& L, bool transposed) {
    Lin r;
    r.out = L.out;
    r.in = L.in;
    r.w = put(L.w, size_t(L.out) * L.in);
    if (L.b) {
      r.b = put(L.b, L.out);
      r.bias = true;
    }
    if (transposed) {
      std::vector<float> t(size_t(L.in) * L.out);
      for (int j = 0; j < L.out; j++)
        for (int k = 0; k < L.in; k++) t[size_t(k) * L.out + j] = L.w[size_t(j) * L.in + k];
      r.wt = put(t);
    }
    return r;
  }
  Nrm nrm(const Norm& n) { return {put(n.w, net.c_.d), put(n.b, net.c_.d)}; }
  Lay lay(const Layer& L) {
    return {nrm(L.n1), nrm(L.n2), lin(L.qkv, false), lin(L.out, false), lin(L.lin1, false), lin(L.lin2, false)};
  }

  id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, const char* name, std::string& why) {
    if (!why.empty()) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
      why = std::string("no kernel ") + name;
      return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
      why = std::string("kernel ") + name + ": " + (err ? err.localizedDescription.UTF8String : "?");
      return nil;
    }
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < NSUInteger(TG)) {
      why = std::string("kernel ") + name + ": SIMD width " + std::to_string(p.threadExecutionWidth) +
            ", max threads " + std::to_string(p.maxTotalThreadsPerThreadgroup);
      return nil;
    }
    return p;
  }

  std::string init() {
    @autoreleasepool {
      const Config& c = net.c_;
      const int d = c.d;
      if (d % 4 || c.ff % 4 || c.line_ff % 4 || c.field_d % 4) return "dimensions not multiples of 4";
      if (SLOTS > 16) return "over 16 line slots";
      if (d / c.heads > 64) return "head size over 64";
      if (c.window > 128) return "window over 128";
      dev = MTLCreateSystemDefaultDevice();
      if (!dev) return "no Metal device";
      queue = [dev newCommandQueue];
      if (!queue) return "no command queue";

      MTLCompileOptions* opt = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opt.fastMathEnabled = YES;
#pragma clang diagnostic pop
      opt.preprocessorMacros = @{@"F16" : fp16 ? @1 : @0};

      NSError* err = nil;
      id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                                             options:opt
                                               error:&err];
      if (!lib) return std::string("Metal compile: ") + (err ? err.localizedDescription.UTF8String : "?");

      std::string why;
      p_gemm = pipeline(lib, "gemm", why);
      p_gemm_small = pipeline(lib, "gemm_small", why);
      p_norm = pipeline(lib, "layer_norm", why);
      p_embed = pipeline(lib, "embed", why);
      p_slots = pipeline(lib, "line_slots", why);
      p_attend = pipeline(lib, "attend", why);
      p_causal = pipeline(lib, "causal_attend", why);
      p_prefill = pipeline(lib, "causal_prefill_attend", why);
      p_heads = pipeline(lib, "heads", why);
      if (!why.empty()) return why;

      build();

      // Upload parameters to Private (GPU-only) memory via one-time blit
      const size_t n_elems = P.size();
      const size_t bytes = n_elems * elem_bytes;
      id<MTLBuffer> staging = nil;
      if (fp16) {
        std::vector<uint16_t> hP(n_elems);
        for (size_t i = 0; i < n_elems; i++) hP[i] = float_to_f16(P[i]);
        staging = [dev newBufferWithBytes:hP.data() length:bytes options:MTLResourceStorageModeShared];
      } else {
        staging = [dev newBufferWithBytes:P.data() length:bytes options:MTLResourceStorageModeShared];
      }
      P.clear();
      P.shrink_to_fit();
      if (!staging) return "out of memory for parameter staging";

      params = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
      if (!params) return "out of memory for private parameters";
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
      [blit copyFromBuffer:staging sourceOffset:0 toBuffer:params destinationOffset:0 size:bytes];
      [blit endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) return "parameter upload failed";
      return "";
    }
  }

  void build() {
    Net& n = net;
    const Config& c = n.c_;
    const int d = c.d;
    for (int sl = 0; sl < SLOTS; sl++)
      if (sl != HP_SLOT) tab[sl] = put(n.slot_tab_[sl]);
    hp_w = put(n.hp_w_);
    hp_b = put(n.hp_b_);
    line1 = lin(n.line1_, false);
    line2 = lin(n.line2_, false);
    line_norm = nrm(n.line_norm_);
    line_pos = put(n.line_pos_, size_t(c.max_lines) * d);
    summary = put(n.summary_token_, d);
    request_kind = put(n.request_kind_, size_t(3) * d);
    req_type = put(n.req_type_, size_t(REQUEST_TOKENS) * d);
    species = put(n.species_, size_t(SPECIES_N) * d);
    status = put(n.status_, size_t(BYTE) * d);
    move = put(n.move_, size_t(MOVES_N) * d);
    gender = put(n.gender_, size_t(GENDERS) * d);
    ability = put(n.ability_, size_t(ABILITIES_N) * d);
    item = put(n.item_, size_t(ITEMS_N) * d);
    header = lin(n.header_, true);
    move_scalars = lin(n.move_scalars_, true);
    mon_scalars = lin(n.mon_scalars_, true);
    for (const Layer& L : n.update_layers_) update_layers.push_back(lay(L));
    update_norm = nrm(n.update_norm_);
    pos = put(n.pos_, size_t(c.max_pos) * d);
    for (const Layer& L : n.causal_layers_) causal_layers.push_back(lay(L));
    out_norm = nrm(n.out_norm_);
    value_token = put(n.value_token_, d);
    h_type = put(n.h_type_, d);
    for (const Layer& L : n.history_layers_) history_layers.push_back(lay(L));
    norm = nrm(n.norm_);
    value_head = lin(n.value_head_, false);
    query = lin(n.query_, false);
    key = lin(n.key_, false);
    {
      std::vector<float> t(size_t(256) * d);
      gemm(n.choice_, 256, d, n.key_.w, d, nullptr, t.data());
      choice_key = put(t);
    }
    if (c.state) {
      weather = put(n.weather_, size_t(WEATHERS) * d);
      field_scalars = lin(n.field_scalars_, true);
      type_emb = put(n.type_emb_, size_t(TYPES) * d);
      active_scalars = lin(n.active_scalars_, true);
      mon_state = lin(n.mon_state_, true);
      lock = put(n.lock_tab_);
      state_type = put(n.state_type_, size_t(STATE_TOKENS) * d);
    }
  }

  // ---- terms ----

  static constexpr int REQUEST_TERMS =
      (HEADER + 2) + ACTIVE_MOVES * (3 + 3) + SIDE * (MON_SCALARS + 1 + 5 + 4 + 1);
  static constexpr int STATE_TERMS =
      (FIELD_SCALARS + 3) + 2 * (ACTIVE_SCALARS + 1 + 3 + 4 + 2 + 1) + 6 * (MON_STATE + 1 + 2 + 4 + 1);

  void emit_request(Emit& E, uint32_t t0, const int16_t* q) {
    Net& n = net;
    const int d = n.c_.d;
    E.begin(t0);
    for (int j = 0; j < HEADER; j++) E.col(header, j, std::clamp(float(q[j]), 0.f, 8.f));
    E.add(header.b, 1.f);
    E.row(req_type, 0, d);
    E.end();
    for (int i = 0; i < ACTIVE_MOVES; i++) {
      const int16_t* mv = q + HEADER + i * MOVE_FIELDS;
      const float pp = mv[1], maxpp = mv[2];
      const float sc[3] = {pp / std::max(maxpp, 1.f), maxpp / 64.f, float(mv[3])};
      E.begin(t0 + 1 + i);
      for (int k = 0; k < 3; k++) E.col(move_scalars, k, sc[k]);
      E.add(move_scalars.b, 1.f);
      E.row(move, n.idx(mv[0], MOVES_N), d);
      E.row(req_type, 1 + i, d);
      E.end();
    }
    for (int i = 0; i < SIDE; i++) {
      const int16_t* p = q + HEADER + ACTIVE_MOVES * MOVE_FIELDS + i * POKEMON_FIELDS;
      const float sc[MON_SCALARS] = {p[1] / 100.f,          p[3] / std::max(float(p[4]), 1.f),
                                     float(p[6]),           p[0] == 0 ? 1.f : 0.f,
                                     p[7] / 512.f,          p[8] / 512.f,
                                     p[9] / 512.f,          p[10] / 512.f,
                                     p[11] / 512.f};
      E.begin(t0 + 1 + ACTIVE_MOVES + i);
      for (int k = 0; k < MON_SCALARS; k++) E.col(mon_scalars, k, sc[k]);
      E.add(mon_scalars.b, 1.f);
      E.row(species, n.idx(p[0], SPECIES_N), d);
      E.row(gender, std::clamp<int>(p[2], 0, GENDERS - 1), d);
      E.row(status, p[5] & 0xFF, d);
      E.row(ability, n.idx(p[20], ABILITIES_N), d);
      E.row(item, n.idx(p[21], ITEMS_N), d);
      for (int k = 12; k < 16; k++) E.row(move, n.idx(p[k], MOVES_N), d);
      E.row(req_type, 1 + ACTIVE_MOVES + i, d);
      E.end();
    }
  }

  void emit_state(Emit& E, uint32_t t0, const int16_t* s) {
    Net& n = net;
    const int d = n.c_.d;
    {
      float sc[FIELD_SCALARS];
      sc[0] = s[0] / 100.f;
      sc[1] = s[2] / 5.f;
      sc[2] = float(s[3]);
      for (int j = 0; j < 2 * SIDE_CONDITIONS; j++) sc[3 + j] = s[4 + j] / COND_SCALE[j];
      E.begin(t0);
      for (int j = 0; j < FIELD_SCALARS; j++) E.col(field_scalars, j, sc[j]);
      E.add(field_scalars.b, 1.f);
      E.row(weather, std::clamp<int>(s[1], 0, WEATHERS - 1), d);
      E.row(state_type, 0, d);
      E.end();
    }
    for (int side = 0; side < 2; side++) {
      const int16_t* a = s + FIELD_FIELDS + side * ACTIVE_FIELDS;
      float sc[ACTIVE_SCALARS];
      int k = 0;
      for (int j = 3; j < 10; j++) sc[k++] = a[j] / 6.f;
      for (int j = 16; j < 16 + ACTIVE_COUNTERS; j++) sc[k++] = a[j] / 6.f;
      const int flags0 = a[ACTIVE_FIELDS - 2], flags1 = a[ACTIVE_FIELDS - 1];
      for (int bit = 0; bit < 16; bit++) sc[k++] = float((flags0 >> bit) & 1);
      for (int bit = 0; bit < STATE_FLAGS - 16; bit++) sc[k++] = float((flags1 >> bit) & 1);
      E.begin(t0 + 1 + side);
      for (int j = 0; j < ACTIVE_SCALARS; j++) E.col(active_scalars, j, sc[j]);
      E.add(active_scalars.b, 1.f);
      E.row(species, n.idx(a[0], SPECIES_N), d);
      E.row(type_emb, std::clamp<int>(a[1], 0, TYPES - 1), d);
      E.row(type_emb, std::clamp<int>(a[2], 0, TYPES - 1), d);
      for (int m = 10; m < 14; m++) E.row(move, n.idx(a[m], MOVES_N), d);
      E.row(lock, n.idx(a[14], MOVES_N), d);
      E.row(lock, n.idx(a[15], MOVES_N), d);
      E.row(state_type, 1 + side, d);
      E.end();
    }
    for (int i = 0; i < 6; i++) {
      const int16_t* m = s + FIELD_FIELDS + 2 * ACTIVE_FIELDS + i * MON_FIELDS;
      const float hp = m[4], max_hp = m[5];
      const float sc[MON_STATE] = {float(m[0]), float(m[1]), m[3] / 100.f, hp / std::max(max_hp, 1.f),
                                   max_hp > 0 ? 1.f : 0.f};
      E.begin(t0 + 3 + i);
      for (int k = 0; k < MON_STATE; k++) E.col(mon_state, k, sc[k]);
      E.add(mon_state.b, 1.f);
      E.row(species, n.idx(m[2], SPECIES_N), d);
      E.row(status, m[6] & 0xFF, d);
      for (int k = 7; k < 11; k++) E.row(move, n.idx(m[k], MOVES_N), d);
      E.row(state_type, 3 + i, d);
      E.end();
    }
  }

  // ---- helpers ----

  bool can_direct_kv(const int64_t* keys, int64_t count, float* K, float* V, int64_t S, size_t kv_bytes) {
    if ((uintptr_t(K) % page_size) != 0 || (uintptr_t(V) % page_size) != 0 || (kv_bytes % page_size) != 0)
      return false;
    if (seen_key.size() < size_t(S)) seen_key.assign(size_t(S), 0);
    if (++seen_gen == 0) {
      std::fill(seen_key.begin(), seen_key.end(), 0);
      seen_gen = 1;
    }
    for (int64_t i = 0; i < count; i++) {
      const size_t k = size_t(keys[i]);
      if (seen_key[k] == seen_gen) return false;  // duplicate key in batch
      seen_key[k] = seen_gen;
    }
    return true;
  }

  // ---- dispatches ----

  static void groups(id<MTLComputeCommandEncoder> enc, size_t n) {
    [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
  }
  template <class A>
  static void args(id<MTLComputeCommandEncoder> enc, const A& a, int i) {
    [enc setBytes:&a length:sizeof(A) atIndex:i];
  }

  void gemm_gpu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t lda, id<MTLBuffer> rows, uint32_t M,
                const Lin& W, bool bias, id<MTLBuffer> y, bool gelu, bool accumulate) {
    if (M == 0) return;
    const uint32_t tg64 = ((uint32_t(W.out) + 63) / 64) * ((M + 63) / 64);
    const bool use_small = (M <= 32) || (tg64 < 32);
    [enc setComputePipelineState:(use_small ? p_gemm_small : p_gemm)];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:params offset:size_t(W.w) * elem_bytes atIndex:1];
    [enc setBuffer:params offset:size_t(bias && W.bias ? W.b : 0) * elem_bytes atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBuffer:(rows ? rows : params) offset:0 atIndex:4];
    const GemmArgs a{M, uint32_t(W.out), uint32_t(W.in), lda, uint32_t(bias && W.bias), uint32_t(rows != nil),
                     uint32_t(gelu), uint32_t(accumulate)};
    args(enc, a, 5);
    if (use_small) {
      [enc dispatchThreadgroups:MTLSizeMake((W.out + 31) / 32, (M + 15) / 16, 1)
          threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((W.out + 63) / 64, (M + 63) / 64, 1)
          threadsPerThreadgroup:MTLSizeMake(TG, 1, 1)];
    }
  }

  void norm_gpu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t rows, const Nrm& n,
                id<MTLBuffer> src, id<MTLBuffer> dst, id<MTLBuffer> pos_buf = nil) {
    if (rows == 0) return;
    [enc setComputePipelineState:p_norm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:y offset:0 atIndex:1];
    [enc setBuffer:params offset:size_t(n.w) * elem_bytes atIndex:2];
    [enc setBuffer:params offset:size_t(n.b) * elem_bytes atIndex:3];
    [enc setBuffer:(src ? src : params) offset:0 atIndex:4];
    [enc setBuffer:(dst ? dst : params) offset:0 atIndex:5];
    [enc setBuffer:params offset:0 atIndex:6];
    [enc setBuffer:(pos_buf ? pos_buf : params) offset:0 atIndex:7];
    const NormArgs a{rows, uint32_t(net.c_.d), uint32_t(src != nil), uint32_t(dst != nil), uint32_t(pos_buf != nil),
                     LN_EPS};
    args(enc, a, 8);
    groups(enc, (rows + 3) / 4);
  }

  void embed_gpu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> act, Buf& ts, Buf& tc, Buf& off, Buf& coef,
                 id<MTLBuffer> out, uint32_t tokens) {
    if (tokens == 0) return;
    [enc setComputePipelineState:p_embed];
    [enc setBuffer:params offset:0 atIndex:0];
    [enc setBuffer:act offset:0 atIndex:1];
    [enc setBuffer:ts.b offset:0 atIndex:2];
    [enc setBuffer:tc.b offset:0 atIndex:3];
    [enc setBuffer:off.b offset:0 atIndex:4];
    [enc setBuffer:coef.b offset:0 atIndex:5];
    [enc setBuffer:out offset:0 atIndex:6];
    const EmbedArgs a{tokens, uint32_t(net.c_.d)};
    args(enc, a, 7);
    groups(enc, (tokens + 3) / 4);
  }

  void encode_gpu(id<MTLComputeCommandEncoder> enc, const std::vector<Lay>& layers, id<MTLBuffer> x, uint32_t N,
                  id<MTLBuffer> start, uint32_t seqs, id<MTLBuffer> mask) {
    const Config& c = net.c_;
    const uint32_t d = c.d;
    for (const Lay& L : layers) {
      norm_gpu(enc, x, h.b, N, L.n1, nil, nil);
      gemm_gpu(enc, h.b, d, nil, N, L.qkv, true, qkv.b, false, false);
      [enc setComputePipelineState:p_attend];
      [enc setBuffer:qkv.b offset:0 atIndex:0];
      [enc setBuffer:start offset:0 atIndex:1];
      [enc setBuffer:(mask ? mask : params) offset:0 atIndex:2];
      [enc setBuffer:att.b offset:0 atIndex:3];
      const AttnArgs a{d, uint32_t(c.heads), uint32_t(mask != nil), 1.f / std::sqrt(float(d / c.heads))};
      args(enc, a, 4);
      groups(enc, size_t(seqs) * c.heads);
      gemm_gpu(enc, att.b, d, nil, N, L.out, true, x, false, true);
      norm_gpu(enc, x, h.b, N, L.n2, nil, nil);
      gemm_gpu(enc, h.b, d, nil, N, L.lin1, true, f.b, true, false);
      gemm_gpu(enc, f.b, uint32_t(c.ff), nil, N, L.lin2, true, x, false, true);
    }
  }

  // Shared prep for lines + update encoder over D rows
  void prep_summaries(int D, const int16_t* tokens, const int64_t* offsets, const int16_t* request, uint32_t& NL,
                      uint32_t& Nu) {
    Net& n = net;
    const Config& c = n.c_;
    const int d = c.d, fd = c.field_d;

    std::vector<int64_t> first(D), keep(D), line0(D + 1, 0);
    for (int i = 0; i < D; i++) {
      const int64_t len = offsets[i + 1] - offsets[i];
      if (len < 0) throw std::out_of_range("net: offsets");
      keep[i] = std::min<int64_t>(len, c.max_lines);
      first[i] = offsets[i + 1] - keep[i];
      line0[i + 1] = line0[i] + keep[i];
    }
    NL = uint32_t(line0[D]);
    int32_t* lv = lidx.get<int32_t>(dev, size_t(NL) * SLOTS);
    float* lh = lhp.get<float>(dev, size_t(NL) * 2);
    parallel_for(D, [&](int64_t i) {
      for (int64_t l = 0; l < keep[i]; l++) {
        int v[SLOTS];
        n.line_indices(tokens + (first[i] + l) * COLUMNS, v, lh + (line0[i] + l) * 2);
        std::copy(v, v + SLOTS, lv + (line0[i] + l) * SLOTS);
      }
    });
    e.ensure(dev, size_t(NL) * SLOTS * fd, elem_bytes);
    m.ensure(dev, size_t(NL) * c.line_ff, elem_bytes);
    lines.ensure(dev, size_t(NL) * d, elem_bytes);

    constexpr int PRE = 2 + REQUEST_TOKENS;
    uint32_t* us = ustart.get<uint32_t>(dev, size_t(D) + 1);
    us[0] = 0;
    for (int i = 0; i < D; i++) us[i + 1] = us[i] + uint32_t(PRE + keep[i]);
    Nu = us[D];
    const uint32_t UROW = uint32_t(2 + REQUEST_TERMS + 2 * c.max_lines);
    uint8_t* um = umask.get<uint8_t>(dev, Nu);
    uint32_t* uts_ = uts.get<uint32_t>(dev, Nu);
    uint32_t* utc_ = utc.get<uint32_t>(dev, Nu);
    uint32_t* uoff_ = uoff.get<uint32_t>(dev, size_t(D) * UROW);
    float* ucoef_ = ucoef.get<float>(dev, size_t(D) * UROW);
    parallel_for(D, [&](int64_t i) {
      Emit E{uoff_, ucoef_, uts_, utc_, uint32_t(i) * UROW, UROW};
      const uint32_t t0 = us[i];
      const int16_t* q = request + i * REQUEST_FIELDS;
      E.begin(t0);
      E.add(summary, 1.f);
      E.end();
      E.begin(t0 + 1);
      E.row(request_kind, n.idx(q[0], 3), d);
      E.end();
      emit_request(E, t0 + 2, q);
      for (int p = 0; p < PRE; p++) um[t0 + p] = 1;
      for (int64_t l = 0; l < keep[i]; l++) {
        E.begin(t0 + PRE + uint32_t(l));
        E.add(ACT | uint32_t((line0[i] + l) * d), 1.f);
        E.row(line_pos, int(l), d);
        E.end();
        um[t0 + PRE + l] = tokens[(first[i] + l) * COLUMNS + KIND] != 0;
      }
    });
  }

  void encode_summaries(id<MTLComputeCommandEncoder> enc, int D, uint32_t NL, uint32_t Nu) {
    const Config& c = net.c_;
    const int fd = c.field_d;
    if (NL) {
      [enc setComputePipelineState:p_slots];
      [enc setBuffer:params offset:0 atIndex:0];
      [enc setBuffer:lidx.b offset:0 atIndex:1];
      [enc setBuffer:lhp.b offset:0 atIndex:2];
      [enc setBuffer:e.b offset:0 atIndex:3];
      SlotArgs sa{NL, uint32_t(fd), uint32_t(SLOTS), uint32_t(HP_SLOT), hp_w, hp_b, {}};
      std::copy(tab, tab + SLOTS, sa.tab);
      args(enc, sa, 4);
      groups(enc, (size_t(NL) * SLOTS * (fd / 4) + TG - 1) / TG);
      gemm_gpu(enc, e.b, uint32_t(SLOTS * fd), nil, NL, line1, true, m.b, true, false);
      gemm_gpu(enc, m.b, uint32_t(c.line_ff), nil, NL, line2, true, lines.b, false, false);
      norm_gpu(enc, lines.b, lines.b, NL, line_norm, nil, nil);
    }
    embed_gpu(enc, lines.b, uts, utc, uoff, ucoef, xu.b, Nu);
    encode_gpu(enc, update_layers, xu.b, Nu, ustart.b, uint32_t(D), umask.b);
    // Fused update_norm + causal position embedding add into hist
    norm_gpu(enc, xu.b, hist.b, uint32_t(D), update_norm, ustart.b, nil, posoff.b);
  }

  // ---- one batch ----

  std::string act(const Batch& b, float* K, float* V, int64_t S, float* logits, float* value) {
    std::lock_guard<std::mutex> g_lock(mu);
    {
      Net& n = net;
      const Config& c = n.c_;
      const int d = c.d, D = int(b.D), R = n.R(), L = c.causal_depth;
      const bool decide = logits != nullptr;

      uint32_t NL = 0, Nu = 0;
      prep_summaries(D, b.tokens, b.offsets, b.request, NL, Nu);

      // 3. causal step: positions, keys, and (only if unaligned/duplicate) KV gather
      uint32_t* po = posoff.get<uint32_t>(dev, D);
      uint32_t* kb = keys_b.get<uint32_t>(dev, D);
      uint32_t* tb = t_b.get<uint32_t>(dev, D);
      for (int i = 0; i < D; i++) {
        po[i] = pos + uint32_t(std::min<int64_t>(b.t[i], c.max_pos - 1) * d);
        kb[i] = uint32_t(b.keys[i]);
        tb[i] = uint32_t(b.t[i]);
      }

      const size_t layer_kv_elems = size_t(S) * size_t(R) * size_t(d);
      const size_t kv_bytes = size_t(L) * layer_kv_elems * sizeof(float);
      const bool direct = can_direct_kv(b.keys, D, K, V, S, kv_bytes);
      const size_t per = size_t(D) * R * d;
      float *kc_ = nullptr, *vc_ = nullptr, *nk_ = nullptr, *nv_ = nullptr;
      if (!direct) {
        kc_ = kc.get<float>(dev, size_t(L) * per);
        vc_ = vc.get<float>(dev, size_t(L) * per);
        nk_ = nk.get<float>(dev, size_t(L) * D * d);
        nv_ = nv.get<float>(dev, size_t(L) * D * d);
        parallel_for(D, [&](int64_t i) {
          const int64_t v = std::min<int64_t>(b.t[i], R);
          for (int l = 0; l < L; l++) {
            const size_t src = ((size_t(l) * S + b.keys[i]) * R) * d, dst = size_t(l) * per + size_t(i) * R * d;
            std::memcpy(kc_ + dst, K + src, size_t(v) * d * 4);
            std::memcpy(vc_ + dst, V + src, size_t(v) * d * 4);
          }
        });
      }
      hist.ensure(dev, size_t(D) * d, elem_bytes);

      // 4. decision block tokens
      const int T = 2 + REQUEST_TOKENS + (c.state ? STATE_TOKENS : 0);
      const uint32_t Nd = decide ? uint32_t(D * T) : 0;
      if (decide) {
        const uint32_t DROW = uint32_t(3 + REQUEST_TERMS + (c.state ? STATE_TERMS : 0));
        uint32_t* ds = dstart.get<uint32_t>(dev, size_t(D) + 1);
        for (int i = 0; i <= D; i++) ds[i] = uint32_t(i * T);
        uint32_t* dts_ = dts.get<uint32_t>(dev, Nd);
        uint32_t* dtc_ = dtc.get<uint32_t>(dev, Nd);
        uint32_t* doff_ = doff.get<uint32_t>(dev, size_t(D) * DROW);
        float* dcoef_ = dcoef.get<float>(dev, size_t(D) * DROW);
        uint32_t* nr = nrows.get<uint32_t>(dev, size_t(D) * (1 + REQUEST_TOKENS));
        uint32_t* qr = qrows.get<uint32_t>(dev, D);
        uint32_t* kr_ = krows.get<uint32_t>(dev, size_t(D) * REQUEST_TOKENS);
        int32_t* tg_ = tgt.get<int32_t>(dev, size_t(D) * CHOICES);
        uint32_t* ch_ = chb.get<uint32_t>(dev, size_t(D) * CHOICES);
        uint32_t* nn_ = nn.get<uint32_t>(dev, D);
        parallel_for(D, [&](int64_t i) {
          Emit E{doff_, dcoef_, dts_, dtc_, uint32_t(i) * DROW, DROW};
          const uint32_t t0 = uint32_t(i * T);
          E.begin(t0);
          E.add(value_token, 1.f);
          E.end();
          E.begin(t0 + 1);
          E.add(ACT | uint32_t(i * d), 1.f);
          E.add(h_type, 1.f);
          E.end();
          const int16_t* q = b.request + i * REQUEST_FIELDS;
          const int16_t* s = c.state ? b.state + i * STATE_FIELDS : nullptr;
          emit_request(E, t0 + 2, q);
          if (s) emit_state(E, t0 + 2 + REQUEST_TOKENS, s);
          nr[i * (1 + REQUEST_TOKENS)] = t0;
          for (int r = 0; r < REQUEST_TOKENS; r++) {
            nr[i * (1 + REQUEST_TOKENS) + 1 + r] = t0 + 2 + r;
            kr_[i * REQUEST_TOKENS + r] = t0 + 2 + r;
          }
          qr[i] = t0 + 2 + 1 + ACTIVE_MOVES;
          const uint8_t* ch = b.choices + i * CHOICES;
          const int nc = b.n[i];
          nn_[i] = uint32_t(nc);
          for (int k = 0; k < CHOICES; k++) {
            tg_[i * CHOICES + k] = -1;
            ch_[i * CHOICES + k] = ch[k];
            if (k >= nc) continue;
            const int kind = ch[k] & 3, slot = ch[k] >> 2;
            const int target = kind == 2 ? ACTIVE_MOVES + slot : slot;
            if (target != 0) tg_[i * CHOICES + k] = n.idx(target, REQUEST_TOKENS);
          }
        });
        xd.ensure(dev, size_t(Nd) * d, elem_bytes);
        qv.ensure(dev, size_t(D) * d, elem_bytes);
        kr.ensure(dev, size_t(D) * REQUEST_TOKENS * d, elem_bytes);
        lo.get<float>(dev, size_t(D) * CHOICES);
        vo.get<float>(dev, size_t(D) * 3);
      }

      const uint32_t Nmax = std::max(Nu, std::max(Nd, uint32_t(D)));
      xu.ensure(dev, size_t(Nu) * d, elem_bytes);
      h.ensure(dev, size_t(Nmax) * d, elem_bytes);
      qkv.ensure(dev, size_t(Nmax) * 3 * d, elem_bytes);
      att.ensure(dev, size_t(Nmax) * d, elem_bytes);
      f.ensure(dev, size_t(Nmax) * c.ff, elem_bytes);

      std::string failed;
      @autoreleasepool {
        id<MTLBuffer> k_buf = nil, v_buf = nil;
        if (direct) {
          k_buf = [dev newBufferWithBytesNoCopy:K length:kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
          v_buf = [dev newBufferWithBytesNoCopy:V length:kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
          if (!k_buf || !v_buf) return "failed to wrap K/V no-copy";
        } else {
          k_buf = kc.b;
          v_buf = vc.b;
        }

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        encode_summaries(enc, D, NL, Nu);

        for (int l = 0; l < L; l++) {
          const Lay& Ly = causal_layers[l];
          norm_gpu(enc, hist.b, h.b, uint32_t(D), Ly.n1, nil, nil);
          gemm_gpu(enc, h.b, uint32_t(d), nil, uint32_t(D), Ly.qkv, true, qkv.b, false, false);
          [enc setComputePipelineState:p_causal];
          [enc setBuffer:qkv.b offset:0 atIndex:0];
          const size_t kv_off = (direct ? size_t(l) * layer_kv_elems : size_t(l) * per) * sizeof(float);
          [enc setBuffer:k_buf offset:kv_off atIndex:1];
          [enc setBuffer:v_buf offset:kv_off atIndex:2];
          [enc setBuffer:keys_b.b offset:0 atIndex:3];
          [enc setBuffer:t_b.b offset:0 atIndex:4];
          [enc setBuffer:att.b offset:0 atIndex:5];
          [enc setBuffer:(direct ? params : nk.b) offset:(direct ? 0 : size_t(l) * D * d * 4) atIndex:6];
          [enc setBuffer:(direct ? params : nv.b) offset:(direct ? 0 : size_t(l) * D * d * 4) atIndex:7];
          const CausalArgs ca{uint32_t(D), uint32_t(d), uint32_t(c.heads), uint32_t(R), uint32_t(direct),
                              1.f / std::sqrt(float(d / c.heads))};
          args(enc, ca, 8);
          groups(enc, (size_t(D) * c.heads + 3) / 4);
          if (!decide && l == L - 1) break;  // prefill only needs the K/V writes
          gemm_gpu(enc, att.b, uint32_t(d), nil, uint32_t(D), Ly.out, true, hist.b, false, true);
          norm_gpu(enc, hist.b, h.b, uint32_t(D), Ly.n2, nil, nil);
          gemm_gpu(enc, h.b, uint32_t(d), nil, uint32_t(D), Ly.lin1, true, f.b, true, false);
          gemm_gpu(enc, f.b, uint32_t(c.ff), nil, uint32_t(D), Ly.lin2, true, hist.b, false, true);
        }

        if (decide) {
          norm_gpu(enc, hist.b, hist.b, uint32_t(D), out_norm, nil, nil);
          embed_gpu(enc, hist.b, dts, dtc, doff, dcoef, xd.b, Nd);
          encode_gpu(enc, history_layers, xd.b, Nd, dstart.b, uint32_t(D), nil);
          norm_gpu(enc, xd.b, xd.b, uint32_t(D) * (1 + REQUEST_TOKENS), norm, nrows.b, nrows.b);
          gemm_gpu(enc, xd.b, uint32_t(d), qrows.b, uint32_t(D), query, true, qv.b, false, false);
          gemm_gpu(enc, xd.b, uint32_t(d), krows.b, uint32_t(D) * REQUEST_TOKENS, key, false, kr.b, false, false);
          [enc setComputePipelineState:p_heads];
          [enc setBuffer:params offset:0 atIndex:0];
          [enc setBuffer:xd.b offset:0 atIndex:1];
          [enc setBuffer:qv.b offset:0 atIndex:2];
          [enc setBuffer:kr.b offset:0 atIndex:3];
          [enc setBuffer:tgt.b offset:0 atIndex:4];
          [enc setBuffer:chb.b offset:0 atIndex:5];
          [enc setBuffer:nn.b offset:0 atIndex:6];
          [enc setBuffer:lo.b offset:0 atIndex:7];
          [enc setBuffer:vo.b offset:0 atIndex:8];
          const HeadArgs ha{uint32_t(D),    uint32_t(d),  uint32_t(T), uint32_t(CHOICES), uint32_t(REQUEST_TOKENS),
                            value_head.w,   value_head.b, key.b,       choice_key,        1.f / std::sqrt(float(d))};
          args(enc, ha, 9);
          groups(enc, (size_t(D) * (CHOICES + 3) + 3) / 4);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          NSError* err = cb.error;
          failed = std::string("command buffer: ") + (err ? err.localizedDescription.UTF8String : "failed");
        } else {
          n.gpu_seconds_ += cb.GPUEndTime - cb.GPUStartTime;
        }
      }  // @autoreleasepool
      if (!failed.empty()) return failed;

      if (!direct) {
        parallel_for(D, [&](int64_t i) {
          const int64_t slot = b.t[i] % R;
          for (int l = 0; l < L; l++) {
            const size_t dst = ((size_t(l) * S + b.keys[i]) * R + slot) * d, src = (size_t(l) * D + i) * d;
            std::memcpy(K + dst, nk_ + src, size_t(d) * 4);
            std::memcpy(V + dst, nv_ + src, size_t(d) * 4);
          }
        });
      }
      if (decide) {
        std::memcpy(logits, [lo.b contents], size_t(D) * CHOICES * 4);
        std::memcpy(value, [vo.b contents], size_t(D) * 3 * 4);
      }
      return "";
    }
  }

  // ---- batched parallel causal prefill ----

  std::string prefill(const PrefillBatch& pb, float* K, float* V, int64_t S) {
    std::lock_guard<std::mutex> g_lock(mu);
    {
      Net& n = net;
      const Config& c = n.c_;
      const int d = c.d, Y = int(pb.Y), R = n.R(), L = c.causal_depth;
      const int N = int(pb.seq_offsets[Y]);

      uint32_t NL = 0, Nu = 0;
      prep_summaries(N, pb.tokens, pb.offsets, pb.request, NL, Nu);

      uint32_t* ss = seq_start.get<uint32_t>(dev, size_t(Y) + 1);
      uint32_t* kb = keys_b.get<uint32_t>(dev, Y);
      uint32_t* tb = t_b.get<uint32_t>(dev, Y);
      uint32_t* po = posoff.get<uint32_t>(dev, N);
      for (int s = 0; s < Y; s++) {
        ss[s] = uint32_t(pb.seq_offsets[s]);
        kb[s] = uint32_t(pb.keys[s]);
        tb[s] = uint32_t(pb.t0[s]);
        const int64_t s0 = pb.seq_offsets[s], T = pb.seq_offsets[s + 1] - s0;
        for (int64_t i = 0; i < T; i++) po[s0 + i] = pos + uint32_t(std::min<int64_t>(pb.t0[s] + i, c.max_pos - 1) * d);
      }
      ss[Y] = uint32_t(N);

      const size_t layer_kv_elems = size_t(S) * size_t(R) * size_t(d);
      const size_t kv_bytes = size_t(L) * layer_kv_elems * sizeof(float);
      const bool direct = can_direct_kv(pb.keys, Y, K, V, S, kv_bytes);
      const size_t per = size_t(Y) * R * d;
      float *kc_ = nullptr, *vc_ = nullptr;
      if (!direct) {
        kc_ = kc.get<float>(dev, size_t(L) * per);
        vc_ = vc.get<float>(dev, size_t(L) * per);
      }

      const uint32_t Nmax = std::max(Nu, uint32_t(N));
      hist.ensure(dev, size_t(N) * d, elem_bytes);
      xu.ensure(dev, size_t(Nu) * d, elem_bytes);
      h.ensure(dev, size_t(Nmax) * d, elem_bytes);
      qkv.ensure(dev, size_t(Nmax) * 3 * d, elem_bytes);
      att.ensure(dev, size_t(Nmax) * d, elem_bytes);
      f.ensure(dev, size_t(Nmax) * c.ff, elem_bytes);

      std::string failed;
      @autoreleasepool {
        id<MTLBuffer> k_buf = nil, v_buf = nil;
        if (direct) {
          k_buf = [dev newBufferWithBytesNoCopy:K length:kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
          v_buf = [dev newBufferWithBytesNoCopy:V length:kv_bytes options:MTLResourceStorageModeShared deallocator:nil];
          if (!k_buf || !v_buf) return "failed to wrap K/V no-copy";
        } else {
          k_buf = kc.b;
          v_buf = vc.b;
        }

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        encode_summaries(enc, N, NL, Nu);

        for (int l = 0; l < L; l++) {
          const Lay& Ly = causal_layers[l];
          norm_gpu(enc, hist.b, h.b, uint32_t(N), Ly.n1, nil, nil);
          gemm_gpu(enc, h.b, uint32_t(d), nil, uint32_t(N), Ly.qkv, true, qkv.b, false, false);
          [enc setComputePipelineState:p_prefill];
          [enc setBuffer:qkv.b offset:0 atIndex:0];
          [enc setBuffer:seq_start.b offset:0 atIndex:1];
          [enc setBuffer:keys_b.b offset:0 atIndex:2];
          [enc setBuffer:t_b.b offset:0 atIndex:3];
          [enc setBuffer:att.b offset:0 atIndex:4];
          const size_t kv_off = (direct ? size_t(l) * layer_kv_elems : size_t(l) * per) * sizeof(float);
          [enc setBuffer:k_buf offset:kv_off atIndex:5];
          [enc setBuffer:v_buf offset:kv_off atIndex:6];
          const PrefillAttnArgs pa{uint32_t(d), uint32_t(c.heads), uint32_t(R), uint32_t(direct),
                                   1.f / std::sqrt(float(d / c.heads))};
          args(enc, pa, 7);
          groups(enc, size_t(Y) * c.heads);
          if (l == L - 1) break;  // final layer only writes K/V
          gemm_gpu(enc, att.b, uint32_t(d), nil, uint32_t(N), Ly.out, true, hist.b, false, true);
          norm_gpu(enc, hist.b, h.b, uint32_t(N), Ly.n2, nil, nil);
          gemm_gpu(enc, h.b, uint32_t(d), nil, uint32_t(N), Ly.lin1, true, f.b, true, false);
          gemm_gpu(enc, f.b, uint32_t(c.ff), nil, uint32_t(N), Ly.lin2, true, hist.b, false, true);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          NSError* err = cb.error;
          failed = std::string("command buffer: ") + (err ? err.localizedDescription.UTF8String : "failed");
        } else {
          n.gpu_seconds_ += cb.GPUEndTime - cb.GPUStartTime;
        }
      }  // @autoreleasepool
      if (!failed.empty()) return failed;

      if (!direct) {
        parallel_for(Y, [&](int64_t s) {
          const int64_t T = pb.seq_offsets[s + 1] - pb.seq_offsets[s];
          if (T == 0) return;
          const int64_t first_store = T > R ? T - R : 0;
          for (int l = 0; l < L; l++) {
            float* kd = K + ((size_t(l) * S + pb.keys[s]) * R) * d;
            float* vd = V + ((size_t(l) * S + pb.keys[s]) * R) * d;
            const float* ks = kc_ + (size_t(l) * per + size_t(s) * R * d);
            const float* vs = vc_ + (size_t(l) * per + size_t(s) * R * d);
            for (int64_t j = first_store; j < T; j++) {
              const int64_t slot = (pb.t0[s] + j) % R;
              std::memcpy(kd + slot * d, ks + slot * d, size_t(d) * 4);
              std::memcpy(vd + slot * d, vs + slot * d, size_t(d) * 4);
            }
          }
        });
      }
      return "";
    }
  }
};

std::string Net::set_gpu(bool on, bool fp16) {
  if (!on) {
    gpu_.reset();
    return "";
  }
  if (gpu_ && gpu_->fp16 == fp16) return "";
  gpu_.reset();
  try {
    auto g = std::make_shared<MetalForward>(*this, fp16);
    const std::string why = g->init();
    if (!why.empty()) return why;
    gpu_ = g;
    return "";
  } catch (const std::exception& e) {
    return std::string("net (Metal): ") + e.what();
  }
}

bool Net::gpu_fp16() const { return gpu_ && gpu_->fp16; }

std::string Net::gpu_device() const {
  if (!gpu_ || !gpu_->dev) return "";
  return std::string(gpu_->dev.name.UTF8String ?: "");
}

bool Net::metal_act(const Batch& b, float* K, float* V, int64_t S, float* logits, float* value) {
  const std::string why = gpu_->act(b, K, V, S, logits, value);
  if (why.empty()) return true;
  if (why != "cpu") {
    std::fprintf(stderr, "net: the GPU failed (%s), the CPU from now on\n", why.c_str());
    gpu_.reset();
  }
  return false;
}

bool Net::metal_prefill(const PrefillBatch& pb, float* K, float* V, int64_t S) {
  const std::string why = gpu_->prefill(pb, K, V, S);
  if (why.empty()) return true;
  if (why != "cpu") {
    std::fprintf(stderr, "net: the GPU failed (%s), the CPU from now on\n", why.c_str());
    gpu_.reset();
  }
  return false;
}

}  // namespace birch::net
