// The causal net's forward pass by hand, for the release binary (draft,
// 2026-11-09, the user's ask: no ONNX runtime): python/nn/causal.py's
// CausalPolicy and CausalActor at one decision a step, float32 on the CPU.
//
//   Weights w = Weights::parse(bytes);   // python/play/export_net.py's file
//   Net net(w);
//   Session s(net);                      // one per battle (the actor's cache)
//   Output o = s.decide(tokens, request, state, choices, n);
//
// `decide` takes what Client::take gives (src/client.hpp): the update's
// tokens since the last decision, the request's REQUEST_FIELDS, the
// bookkeeping state's STATE_FIELDS, the Choice bytes and their count; it
// returns the choices' logits (the first n) and the value's (loss, draw,
// win) logits, as CausalActor.act on the CPU without autocast.
//
// It follows the Python, not the other way round:
//   - nn.TransformerEncoderLayer (norm_first, GELU by erf, no dropout) for
//     the update encoder and the decision block; its in_proj splits q, k, v;
//   - an update keeps its last max_lines lines (pad_chunks); padded lines
//     are keys no query sees, so only the real ones are run;
//   - the history's ring keeps the last window - 1 positions' keys and values
//     per causal layer; its order doesn't matter (no positions inside
//     attention; `pos` is added before the layers).
// An index past its table throws std::out_of_range (Python would raise too).
//
// Skipped: batching, half precision, threads. tests/py/test_infer.py checks
// it against CausalActor on self-play games (tools/experiments/check_infer.cpp
// runs the dump).

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "state_tokens.hpp"
#include "tokens.hpp"

namespace birch::infer {

inline constexpr size_t CHOICES = hoenn::MAX_CHOICES;
inline constexpr size_t REQUEST_TOKENS = 1 + ACTIVE_MOVES + SIDE;
inline constexpr char MAGIC[8] = {'B', 'I', 'R', 'C', 'H', 'N', 'N', '1'};

// python/nn/causal.py's CausalConfig, as the file stores it.
struct Config {
  int d, heads, ff, depth, update_depth, field_d, line_ff, max_lines, causal_depth, window, max_pos, state;
};
inline constexpr size_t CONFIG_INTS = sizeof(Config) / sizeof(int);

struct Tensor {
  std::vector<int> shape;
  std::vector<float> data;
};

// The exported file: MAGIC, u32 CONFIG_INTS, the ints, u32 tensor count,
// then per tensor u16 name length, the name, u8 ndim, u32 dims, f32 data;
// all little-endian.
class Weights {
 public:
  static Weights parse(std::span<const uint8_t> b) {
    Weights w;
    size_t at = 0;
    auto need = [&](size_t k) {
      if (at + k > b.size()) throw std::runtime_error("weights: truncated");
    };
    auto u32 = [&] {
      need(4);
      uint32_t v;
      std::memcpy(&v, b.data() + at, 4);
      at += 4;
      return v;
    };
    need(8);
    if (std::memcmp(b.data(), MAGIC, 8) != 0) throw std::runtime_error("weights: bad magic");
    at = 8;
    if (u32() != CONFIG_INTS) throw std::runtime_error("weights: config size");
    int* c = &w.config.d;
    for (size_t i = 0; i < CONFIG_INTS; i++) c[i] = int(int32_t(u32()));
    const uint32_t count = u32();
    for (uint32_t i = 0; i < count; i++) {
      need(2);
      uint16_t len;
      std::memcpy(&len, b.data() + at, 2);
      at += 2;
      need(len + 1);
      std::string name(reinterpret_cast<const char*>(b.data() + at), len);
      at += len;
      const uint8_t ndim = b[at++];
      Tensor t;
      size_t numel = 1;
      for (uint8_t k = 0; k < ndim; k++) {
        t.shape.push_back(int(u32()));
        numel *= size_t(t.shape.back());
      }
      need(4 * numel);
      t.data.resize(numel);
      std::memcpy(t.data.data(), b.data() + at, 4 * numel);
      at += 4 * numel;
      w.tensors.emplace(std::move(name), std::move(t));
    }
    if (at != b.size()) throw std::runtime_error("weights: trailing bytes");
    return w;
  }

  // The tensor `name`, which must have `shape`.
  const float* get(const std::string& name, std::initializer_list<int> shape) const {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("weights: missing " + name);
    if (!std::equal(shape.begin(), shape.end(), it->second.shape.begin(), it->second.shape.end())) {
      throw std::runtime_error("weights: shape of " + name);
    }
    return it->second.data.data();
  }

  Config config{};
  std::unordered_map<std::string, Tensor> tensors;
};

namespace detail {

struct Linear {
  const float* w = nullptr; // [out, in]
  const float* b = nullptr; // [out] or none
  int in = 0, out = 0;

  void operator()(const float* x, float* y) const {
    for (int o = 0; o < out; o++) {
      const float* r = w + size_t(o) * in;
      float s = b ? b[o] : 0.0f;
      for (int i = 0; i < in; i++) s += r[i] * x[i];
      y[o] = s;
    }
  }
  // y += W x (+ b)
  void add(const float* x, float* y) const {
    for (int o = 0; o < out; o++) {
      const float* r = w + size_t(o) * in;
      float s = b ? b[o] : 0.0f;
      for (int i = 0; i < in; i++) s += r[i] * x[i];
      y[o] += s;
    }
  }
};

struct Norm {
  const float* g = nullptr;
  const float* b = nullptr;
  int n = 0;

  void operator()(const float* x, float* y) const {
    float mean = 0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= float(n);
    float var = 0;
    for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= float(n);
    const float r = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * r * g[i] + b[i];
  }
};

inline float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

struct Table {
  const float* w = nullptr;
  int rows = 0, d = 0;

  const float* operator[](long i) const {
    if (i < 0 || i >= rows) throw std::out_of_range("embedding index");
    return w + size_t(i) * d;
  }
  void add(long i, float* y) const {
    const float* r = (*this)[i];
    for (int k = 0; k < d; k++) y[k] += r[k];
  }
};

// Multi-head attention of queries q [nq, d] over keys k and values v [nk,
// d] (rows `stride` apart), keys with keep[j] false left out. out [nq, d].
inline void attend(const float* q, int nq, const float* k, const float* v, int nk, size_t stride, const bool* keep,
                   int d, int heads, float* out) {
  const int dh = d / heads;
  const float scale = 1.0f / std::sqrt(float(dh));
  std::vector<float> s(static_cast<size_t>(nk));
  for (int i = 0; i < nq; i++) {
    for (int h = 0; h < heads; h++) {
      const float* qi = q + size_t(i) * stride + size_t(h) * dh;
      float top = -INFINITY;
      for (int j = 0; j < nk; j++) {
        if (keep && !keep[j]) continue;
        const float* kj = k + size_t(j) * stride + size_t(h) * dh;
        float x = 0;
        for (int e = 0; e < dh; e++) x += qi[e] * kj[e];
        s[size_t(j)] = x * scale;
        top = std::max(top, s[size_t(j)]);
      }
      float sum = 0;
      for (int j = 0; j < nk; j++) {
        if (keep && !keep[j]) continue;
        s[size_t(j)] = std::exp(s[size_t(j)] - top);
        sum += s[size_t(j)];
      }
      float* o = out + size_t(i) * d + size_t(h) * dh;
      for (int e = 0; e < dh; e++) o[e] = 0;
      for (int j = 0; j < nk; j++) {
        if (keep && !keep[j]) continue;
        const float p = s[size_t(j)] / sum;
        const float* vj = v + size_t(j) * stride + size_t(h) * dh;
        for (int e = 0; e < dh; e++) o[e] += p * vj[e];
      }
    }
  }
}

// nn.TransformerEncoderLayer(norm_first=True, activation="gelu").
struct EncoderLayer {
  Linear in_proj, out_proj, linear1, linear2;
  Norm norm1, norm2;
  int heads = 1;

  // x [n, d] in place; keep [n] (none: every position).
  void operator()(float* x, int n, const bool* keep) const {
    const int d = norm1.n;
    std::vector<float> h(size_t(n) * d), qkv(size_t(n) * 3 * d), a(size_t(n) * d), f(static_cast<size_t>(linear1.out));
    for (int i = 0; i < n; i++) {
      norm1(x + size_t(i) * d, h.data() + size_t(i) * d);
      in_proj(h.data() + size_t(i) * d, qkv.data() + size_t(i) * 3 * d);
    }
    attend(qkv.data(), n, qkv.data() + d, qkv.data() + 2 * d, n, size_t(3 * d), keep, d, heads, a.data());
    for (int i = 0; i < n; i++) out_proj.add(a.data() + size_t(i) * d, x + size_t(i) * d);
    for (int i = 0; i < n; i++) {
      norm2(x + size_t(i) * d, h.data());
      linear1(h.data(), f.data());
      for (float& e : f) e = gelu(e);
      linear2.add(f.data(), x + size_t(i) * d);
    }
  }
};

} // namespace detail

struct Output {
  std::array<float, CHOICES> logits{}; // the first n are the choices'
  std::array<float, 3> value{};        // (loss, draw, win) logits
};

class Net {
 public:
  explicit Net(const Weights& w) : c(w.config) {
    const int d = c.d;
    if (d <= 0 || c.heads <= 0 || d % c.heads != 0 || c.window < 2 || c.max_lines < 1 || c.max_pos < 1) {
      throw std::runtime_error("weights: bad config");
    }
    auto lin = [&](const std::string& n, int in, int out, bool bias = true) {
      return detail::Linear{w.get(n + ".weight", {out, in}), bias ? w.get(n + ".bias", {out}) : nullptr, in, out};
    };
    auto norm = [&](const std::string& n) {
      return detail::Norm{w.get(n + ".weight", {d}), w.get(n + ".bias", {d}), d};
    };
    auto table = [&](const std::string& n, int rows) {
      return detail::Table{w.get(n + ".weight", {rows, d}), rows, d};
    };
    auto encoder = [&](const std::string& n, int depth) {
      std::vector<detail::EncoderLayer> out;
      for (int i = 0; i < depth; i++) {
        const std::string p = n + ".layers." + std::to_string(i) + ".";
        detail::EncoderLayer l;
        l.in_proj = {w.get(p + "self_attn.in_proj_weight", {3 * d, d}), w.get(p + "self_attn.in_proj_bias", {3 * d}),
                     d, 3 * d};
        l.out_proj = lin(p + "self_attn.out_proj", d, d);
        l.linear1 = lin(p + "linear1", d, c.ff);
        l.linear2 = lin(p + "linear2", c.ff, d);
        l.norm1 = norm(p + "norm1");
        l.norm2 = norm(p + "norm2");
        l.heads = c.heads;
        out.push_back(l);
      }
      return out;
    };
    kind = table("kind", 76);
    sub = table("sub", 256);
    sub2 = table("sub2", 256);
    ident = table("ident", 17);
    other = table("other", 17);
    move = table("move", 371);
    species = table("species", 390);
    item = table("item", 75);
    ability = table("ability", 78);
    num = table("num", 256);
    status = table("status", 256);
    hp = lin("hp", 2, d);
    req_type = w.get("req_type", {int(REQUEST_TOKENS), d});
    header = lin("header", int(REQUEST_HEADER), d);
    move_scalars = lin("move_scalars", 3, d);
    mon_scalars = lin("mon_scalars", 9, d);
    gender = table("gender", 4);
    value_token = w.get("value_token", {d});
    out_n = norm("norm");
    value_head = lin("value_head", d, 3);
    query = lin("query", d, d);
    key = lin("key", d, d);
    for (int i = 0; i < SLOTS; i++) slot[i] = lin("line_encoder.slot." + std::to_string(i), d, c.field_d, false);
    mlp0 = lin("line_encoder.mlp.0", SLOTS * c.field_d, c.line_ff);
    mlp2 = lin("line_encoder.mlp.2", c.line_ff, d);
    mlp_norm = norm("line_encoder.mlp.3");
    line_pos = w.get("line_pos", {c.max_lines, d});
    summary_token = w.get("update_encoder.summary_token", {d});
    update = encoder("update_encoder.encoder", c.update_depth);
    update_norm = norm("update_encoder.norm");
    request_kind = table("request_kind", 3);

    decision = encoder("history_encoder", c.depth);
    choice = table("choice", 256);
    for (int i = 0; i < c.causal_depth; i++) {
      const std::string p = "layers." + std::to_string(i) + ".";
      causal.push_back({norm(p + "ln1"), norm(p + "ln2"), lin(p + "qkv", d, 3 * d), lin(p + "out", d, d),
                        lin(p + "ff.0", d, c.ff), lin(p + "ff.2", c.ff, d)});
    }
    pos = w.get("pos", {c.max_pos, d});
    hist_norm = norm("out_norm");
    h_type = w.get("h_type", {d});
    if (c.state) {
      weather = table("weather", 8);
      field_scalars = lin("field_scalars", int(3 + 2 * SIDE_CONDITIONS), d);
      type_emb = table("type_emb", 32);
      active_scalars = lin("active_scalars", int(7 + ACTIVE_COUNTERS + STATE_FLAGS), d);
      lock_move = lin("lock_move", d, d, false);
      mon_state = lin("mon_state", 5, d);
      state_type = w.get("state_type", {int(STATE_TOKENS), d});
    }
  }

  // The request's 11 tokens [REQUEST_TOKENS, d] (encoders.py embed_request).
  void embed_request(const int16_t* q, float* out) const {
    const int d = c.d;
    std::fill(out, out + REQUEST_TOKENS * d, 0.0f);
    float hdr[REQUEST_HEADER];
    for (size_t i = 0; i < REQUEST_HEADER; i++) hdr[i] = std::clamp(float(q[i]), 0.0f, 8.0f);
    header(hdr, out);
    for (size_t m = 0; m < ACTIVE_MOVES; m++) {
      const int16_t* f = q + REQUEST_HEADER + m * MOVE_FIELDS;
      float* o = out + (1 + m) * d;
      const float pp = f[1], maxpp = f[2];
      const float s[3] = {pp / std::max(maxpp, 1.0f), maxpp / 64.0f, float(f[3])};
      move_scalars(s, o);
      move.add(f[0], o);
    }
    for (size_t k = 0; k < SIDE; k++) {
      const int16_t* s = q + REQUEST_HEADER + ACTIVE_MOVES * MOVE_FIELDS + k * POKEMON_FIELDS;
      float* o = out + (1 + ACTIVE_MOVES + k) * d;
      const float sc[9] = {float(s[1]) / 100.0f, float(s[3]) / std::max(float(s[4]), 1.0f), float(s[6]),
                           s[0] == 0 ? 1.0f : 0.0f, float(s[7]) / 512, float(s[8]) / 512, float(s[9]) / 512,
                           float(s[10]) / 512, float(s[11]) / 512};
      mon_scalars(sc, o);
      species.add(s[0], o);
      gender.add(std::clamp<long>(s[2], 0, 3), o);
      status.add(long(s[5]) & 0xFF, o);
      for (int j = 12; j < 16; j++) move.add(s[j], o);
      ability.add(s[20], o);
      item.add(s[21], o);
    }
    for (size_t i = 0; i < REQUEST_TOKENS * size_t(d); i++) out[i] += req_type[i];
  }

  // One log line -> [d] (embed_lines).
  void embed_line(const Token& t, float* out) const {
    const int d = c.d;
    const int16_t* v = t.c;
    std::vector<float> e(static_cast<size_t>(d)), cat(static_cast<size_t>(SLOTS * c.field_d)), h(static_cast<size_t>(c.line_ff));
    auto field = [&](int s, const detail::Table& tab, long i) {
      const float* r = tab[i];
      slot[s](r, cat.data() + size_t(s) * c.field_d);
    };
    field(0, kind, v[KIND]);
    field(1, sub, v[SUB]);
    field(2, sub2, v[SUB2]);
    field(3, ident, v[ACTOR]);
    field(4, other, v[OTHER]);
    field(5, move, v[MOVE]);
    field(6, move, v[MOVE2]);
    field(7, species, v[SPECIES]);
    field(8, item, v[ITEM]);
    field(9, ability, v[ABILITY]);
    field(10, ability, v[ABILITY2]);
    field(11, num, std::clamp<long>(v[NUM], 0, 255));
    const float max_hp = v[MAX_HP];
    const float x[2] = {float(v[HP]) / std::max(max_hp, 1.0f), max_hp > 0 ? 1.0f : 0.0f};
    hp(x, e.data());
    slot[12](e.data(), cat.data() + size_t(12) * c.field_d);
    field(13, status, long(v[STATUS]) & 0xFF);
    mlp0(cat.data(), h.data());
    for (float& f : h) f = detail::gelu(f);
    mlp2(h.data(), e.data());
    mlp_norm(e.data(), out);
  }

  // An update's summary [d] (summarize): its last max_lines lines and the
  // request that ends it.
  void summarize(std::span<const Token> lines, const int16_t* request, float* out) const {
    const int d = c.d;
    if (lines.size() > size_t(c.max_lines)) lines = lines.subspan(lines.size() - size_t(c.max_lines));
    const size_t n = 2 + REQUEST_TOKENS + lines.size();
    std::vector<float> x(n * d);
    std::copy(summary_token, summary_token + d, x.data());
    const float* rk = request_kind[request[0]];
    std::copy(rk, rk + d, x.data() + d);
    embed_request(request, x.data() + 2 * d);
    for (size_t i = 0; i < lines.size(); i++) {
      float* o = x.data() + (2 + REQUEST_TOKENS + i) * d;
      embed_line(lines[i], o);
      for (int k = 0; k < d; k++) o[k] += line_pos[i * d + k];
    }
    for (const detail::EncoderLayer& l : update) l(x.data(), int(n), nullptr);
    update_norm(x.data(), out);
  }

  // The bookkeeping state's tokens [STATE_TOKENS, d] (embed_state).
  void embed_state(const int16_t* s, float* out) const {
    const int d = c.d;
    std::fill(out, out + STATE_TOKENS * d, 0.0f);
    static constexpr float COND[7] = {3, 5, 5, 5, 5, 2, 3};
    float f[3 + 2 * SIDE_CONDITIONS];
    f[0] = float(s[0]) / 100;
    f[1] = float(s[2]) / 5;
    f[2] = float(s[3]);
    for (size_t i = 0; i < 2 * SIDE_CONDITIONS; i++) f[3 + i] = float(s[4 + i]) / COND[i % 7];
    field_scalars(f, out);
    weather.add(std::clamp<long>(s[1], 0, 7), out);
    for (int side = 0; side < 2; side++) {
      const int16_t* a = s + FIELD_FIELDS + size_t(side) * ACTIVE_FIELDS;
      float* o = out + size_t(1 + side) * d;
      float sc[7 + ACTIVE_COUNTERS + STATE_FLAGS];
      for (int i = 0; i < 7; i++) sc[i] = float(a[3 + i]) / 6;
      for (size_t i = 0; i < ACTIVE_COUNTERS; i++) sc[7 + i] = float(a[16 + i]) / 6;
      const int lo = a[ACTIVE_FIELDS - 2], hi = a[ACTIVE_FIELDS - 1];
      for (size_t b = 0; b < STATE_FLAGS; b++) {
        sc[7 + ACTIVE_COUNTERS + b] = float(b < 16 ? (lo >> b) & 1 : (hi >> (b - 16)) & 1);
      }
      active_scalars(sc, o);
      species.add(a[0], o);
      type_emb.add(std::clamp<long>(a[1], 0, 31), o);
      type_emb.add(std::clamp<long>(a[2], 0, 31), o);
      for (int j = 10; j < 14; j++) move.add(a[j], o);
      std::vector<float> lm(size_t(d), 0.0f);
      move.add(a[14], lm.data());
      move.add(a[15], lm.data());
      lock_move.add(lm.data(), o);
    }
    for (int k = 0; k < 6; k++) {
      const int16_t* m = s + FIELD_FIELDS + 2 * ACTIVE_FIELDS + size_t(k) * MON_FIELDS;
      float* o = out + size_t(3 + k) * d;
      const float hpv = m[4], max_hp = m[5];
      const float sc[5] = {float(m[0]), float(m[1]), float(m[3]) / 100, hpv / std::max(max_hp, 1.0f),
                           max_hp > 0 ? 1.0f : 0.0f};
      mon_state(sc, o);
      species.add(m[2], o);
      status.add(long(m[6]) & 0xFF, o);
      for (int j = 7; j < 11; j++) move.add(m[j], o);
    }
    for (size_t i = 0; i < STATE_TOKENS * size_t(d); i++) out[i] += state_type[i];
  }

  // The decision block and heads (CausalPolicy.decide) on the history's
  // output h [d].
  Output decide(const float* h, const int16_t* request, const int16_t* state, const uint8_t* choices,
                int n) const {
    const int d = c.d;
    if (n < 1 || n > int(CHOICES)) throw std::out_of_range("choice count");
    const size_t len = 2 + REQUEST_TOKENS + (c.state ? STATE_TOKENS : 0);
    std::vector<float> x(len * d);
    std::copy(value_token, value_token + d, x.data());
    for (int k = 0; k < d; k++) x[size_t(d) + k] = h[k] + h_type[k];
    embed_request(request, x.data() + 2 * d);
    if (c.state) embed_state(state, x.data() + (2 + REQUEST_TOKENS) * d);
    for (const detail::EncoderLayer& l : decision) l(x.data(), int(len), nullptr);
    for (size_t i = 0; i < len; i++) out_n(x.data() + i * d, x.data() + i * d);
    Output o;
    value_head(x.data(), o.value.data());
    const float* req = x.data() + 2 * d; // header, 4 moves, 6 side slots
    std::vector<float> q(static_cast<size_t>(d)), t(static_cast<size_t>(d)), k(static_cast<size_t>(d));
    query(req + (1 + ACTIVE_MOVES) * d, q.data());
    const float scale = 1.0f / std::sqrt(float(d));
    for (int i = 0; i < n; i++) {
      const uint8_t ch = choices[i];
      const int kind = ch & 3, slot_ = ch >> 2;
      const int idx = kind == 2 ? int(ACTIVE_MOVES) + slot_ : slot_; // into (nothing, moves, side)
      if (idx > int(ACTIVE_MOVES + SIDE)) throw std::out_of_range("choice target");
      const float* e = choice[ch];
      for (int j = 0; j < d; j++) t[j] = e[j] + (idx == 0 ? 0.0f : req[size_t(idx) * d + j]);
      key(t.data(), k.data());
      float s = 0;
      for (int j = 0; j < d; j++) s += q[j] * k[j];
      o.logits[size_t(i)] = s * scale;
    }
    for (size_t i = size_t(n); i < CHOICES; i++) o.logits[i] = -INFINITY;
    return o;
  }

  struct CausalLayer {
    detail::Norm ln1, ln2;
    detail::Linear qkv, out, ff0, ff2;
  };

  Config c;
  static constexpr int SLOTS = 14;
  detail::Table kind, sub, sub2, ident, other, move, species, item, ability, num, status, gender, request_kind, choice,
      weather, type_emb;
  detail::Linear hp, header, move_scalars, mon_scalars, value_head, query, key, mlp0, mlp2, field_scalars,
      active_scalars, lock_move, mon_state;
  detail::Linear slot[SLOTS];
  detail::Norm out_n, mlp_norm, update_norm, hist_norm;
  const float *req_type = nullptr, *value_token = nullptr, *line_pos = nullptr, *summary_token = nullptr,
              *pos = nullptr, *h_type = nullptr, *state_type = nullptr;
  std::vector<detail::EncoderLayer> update, decision;
  std::vector<CausalLayer> causal;
};

// One battle's history (CausalActor's cache for one (battle, player)).
class Session {
 public:
  explicit Session(const Net& net)
      : net_(net), R_(net.c.window - 1),
        k_(size_t(net.c.causal_depth) * R_ * net.c.d), v_(k_.size()) {}

  // The decision for the latest request: the tokens since the last one.
  Output decide(std::span<const Token> tokens, const int16_t* request, const int16_t* state, const uint8_t* choices,
                int n) {
    const Config& c = net_.c;
    const int d = c.d;
    std::vector<float> x(static_cast<size_t>(d)), h(static_cast<size_t>(d)), qkv(static_cast<size_t>(3 * d)), a(static_cast<size_t>(d)), f(static_cast<size_t>(c.ff));
    net_.summarize(tokens, request, x.data());
    const float* p = net_.pos + size_t(std::min(t_, c.max_pos - 1)) * d;
    for (int k = 0; k < d; k++) x[k] += p[k];
    const int slot = t_ % R_;
    const int filled = std::min(t_, R_);
    // keys and values: the ring's filled slots, then this position's
    std::vector<float> K(size_t(R_ + 1) * d), V(K.size());
    for (size_t l = 0; l < net_.causal.size(); l++) {
      const Net::CausalLayer& L = net_.causal[l];
      L.ln1(x.data(), h.data());
      L.qkv(h.data(), qkv.data());
      float* kc = k_.data() + l * R_ * d;
      float* vc = v_.data() + l * R_ * d;
      std::copy(kc, kc + size_t(R_) * d, K.data());
      std::copy(vc, vc + size_t(R_) * d, V.data());
      std::copy(qkv.begin() + d, qkv.begin() + 2 * d, K.begin() + size_t(R_) * d);
      std::copy(qkv.begin() + 2 * d, qkv.end(), V.begin() + size_t(R_) * d);
      bool keep[256];
      if (R_ + 1 > 256) throw std::runtime_error("window too long");
      for (int j = 0; j < R_; j++) keep[j] = j < filled;
      keep[R_] = true;
      detail::attend(qkv.data(), 1, K.data(), V.data(), R_ + 1, size_t(d), keep, d, c.heads, a.data());
      std::copy(qkv.begin() + d, qkv.begin() + 2 * d, kc + size_t(slot) * d);
      std::copy(qkv.begin() + 2 * d, qkv.end(), vc + size_t(slot) * d);
      L.out.add(a.data(), x.data());
      L.ln2(x.data(), h.data());
      L.ff0(h.data(), f.data());
      for (float& e : f) e = detail::gelu(e);
      L.ff2.add(f.data(), x.data());
    }
    net_.hist_norm(x.data(), h.data());
    t_++;
    return net_.decide(h.data(), request, state, choices, n);
  }

  int decisions() const { return t_; }

 private:
  const Net& net_;
  int R_;
  std::vector<float> k_, v_;
  int t_ = 0;
};

} // namespace birch::infer
