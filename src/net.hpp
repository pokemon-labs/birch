// The causal net's forward pass without torch (2026-11-28): python/nn/causal.py
// (CausalPolicy) and encoders.py at inference, float32, as CausalActor runs
// it on the CPU: an update's summary (LineEncoder, UpdateEncoder), one
// position of the causal history against each layer's cached keys and
// values, and the decision block's heads (logits and value). Ported from
// ataraxos's src/net.hpp (oak, main2) with birch's Gen 3 inputs.
//
// Weights: python/nn/export.py's file (its docstring), memory-mapped.
// Lookups that are linear in an embedding are folded into tables at load
// (a line slot's projection of each table row; lock_move's of each move),
// so results match torch to float rounding, not bit for bit. Every index
// is checked: one past its table marks the batch bad (row 0 used, then
// act throws), where torch's embedding would raise.
//
// Rows are batched: every linear layer is one GEMM over all the batch's
// tokens (Accelerate's on Apple, Eigen's when found, else plain loops),
// attention and the per-row embedding work split over threads (GCD on
// Apple, OpenMP elsewhere when built with it).
//
// With BIRCH_METAL (macOS builds) `set_gpu(true)` runs the same forward on
// the GPU (src/net_metal.mm, src/net_metal.metal); off by default.

#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#elif defined(BIRCH_EIGEN)
#include <Eigen/Core>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace birch::net {

// src/tokens.hpp's and src/state_tokens.hpp's layouts (python/_ext/net.cpp
// static_asserts them), encoders.py's and causal.py's table sizes
constexpr int COLUMNS = 15;
enum Column { KIND, SUB, SUB2, ACTOR, OTHER, MOVE, MOVE2, SPECIES, ITEM, ABILITY, ABILITY2, NUM, HP, MAX_HP, STATUS };
constexpr int SLOTS = 14, HP_SLOT = 12;  // the line slots: the columns, HP and MAX_HP as one
constexpr int ARG_TYPES = 76, SPECIES_N = 390, MOVES_N = 371, ITEMS_N = 75, ABILITIES_N = 78, IDENTS = 17,
              BYTE = 256, GENDERS = 4, WEATHERS = 8, TYPES = 32;
constexpr int HEADER = 9, ACTIVE_MOVES = 4, MOVE_FIELDS = 4, SIDE = 6, POKEMON_FIELDS = 23;
constexpr int REQUEST_FIELDS = HEADER + ACTIVE_MOVES * MOVE_FIELDS + SIDE * POKEMON_FIELDS;
constexpr int REQUEST_TOKENS = 1 + ACTIVE_MOVES + SIDE;
constexpr int CHOICES = 9;
constexpr int SIDE_CONDITIONS = 7, FIELD_FIELDS = 4 + 2 * SIDE_CONDITIONS, STATE_FLAGS = 18, ACTIVE_COUNTERS = 14;
constexpr int ACTIVE_FIELDS = 1 + 2 + 7 + 4 + 2 + ACTIVE_COUNTERS + (STATE_FLAGS + 15) / 16;
constexpr int MON_FIELDS = 7 + 4;
constexpr int STATE_FIELDS = FIELD_FIELDS + 2 * ACTIVE_FIELDS + 6 * MON_FIELDS;
constexpr int STATE_TOKENS = 1 + 2 + 6;  // the field, the two actives, the foe's 6
constexpr int FIELD_SCALARS = 3 + 2 * SIDE_CONDITIONS, ACTIVE_SCALARS = 7 + ACTIVE_COUNTERS + STATE_FLAGS;
constexpr int MON_SCALARS = 4 + 5, MON_STATE = 5;
constexpr float COND_SCALE[2 * SIDE_CONDITIONS] = {3, 5, 5, 5, 5, 2, 3, 3, 5, 5, 5, 5, 2, 3};
constexpr float LN_EPS = 1e-5f;

struct Config {
  int d = 0, heads = 0, window = 0, ff = 0, field_d = 0, line_ff = 0, max_lines = 0, max_pos = 0;
  int depth = 0, update_depth = 0, causal_depth = 0;
  bool state = false;
};

// ---- threads and math -------------------------------------------------------

inline int& threads_setting() {
  static int n = 1;
  return n;
}

// f(i) for i in [0, n), split over the threads (each takes a contiguous range)
template <class F>
void parallel_for(int64_t n, const F& f) {
  const int T = int(std::max<int64_t>(1, std::min<int64_t>(threads_setting(), n)));
  if (T <= 1) {
    for (int64_t i = 0; i < n; i++) f(i);
    return;
  }
#if defined(__APPLE__)
  const F* fp = &f;
  dispatch_apply(size_t(T), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
    const int64_t a = n * int64_t(w) / T, b = n * int64_t(w + 1) / T;
    for (int64_t i = a; i < b; i++) (*fp)(i);
  });
#elif defined(_OPENMP)
#pragma omp parallel for num_threads(T) schedule(static)
  for (int64_t i = 0; i < n; i++) f(i);
#else
  for (int64_t i = 0; i < n; i++) f(i);
#endif
}

// y[M, N] = x[M, K] W[N, K]^T (+ b[N])
inline void gemm(const float* x, int64_t M, int64_t K, const float* W, int64_t N, const float* b, float* y) {
  if (M == 0) return;
#ifdef __APPLE__
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(M), int(N), int(K), 1.f, x, int(K), W, int(K), 0.f, y,
              int(N));
#elif defined(BIRCH_EIGEN)
  using Mat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const Mat> X(x, M, K), Wm(W, N, K);
  Eigen::Map<Mat> Y(y, M, N);
  Y.noalias() = X * Wm.transpose();
#else
  parallel_for(M, [&](int64_t i) {
    const float* xi = x + i * K;
    for (int64_t j = 0; j < N; j++) {
      const float* w = W + j * K;
      float s = 0;
      for (int64_t k = 0; k < K; k++) s += xi[k] * w[k];
      y[i * N + j] = s;
    }
  });
#endif
  if (b) {
    parallel_for(M, [&](int64_t i) {
      float* r = y + i * N;
      for (int64_t j = 0; j < N; j++) r[j] += b[j];
    });
  }
}

// y[N] (+)= W[N, K] x[K] (+ b): one row, no threads
inline void gemv(const float* W, int N, int K, const float* x, const float* b, float* y, bool accumulate = false) {
  for (int j = 0; j < N; j++) {
    const float* w = W + int64_t(j) * K;
    float s = b ? b[j] : 0.f;
    for (int k = 0; k < K; k++) s += w[k] * x[k];
    y[j] = accumulate ? y[j] + s : s;
  }
}

inline float gelu(float x) { return 0.5f * x * (1.f + std::erf(x * float(M_SQRT1_2))); }

inline void layer_norm_row(const float* x, int d, const float* w, const float* b, float* y) {
  double mean = 0, var = 0;
  for (int j = 0; j < d; j++) mean += x[j];
  mean /= d;
  for (int j = 0; j < d; j++) var += (x[j] - mean) * (x[j] - mean);
  var /= d;
  const float inv = float(1.0 / std::sqrt(var + LN_EPS));
  for (int j = 0; j < d; j++) y[j] = float(x[j] - mean) * inv * w[j] + b[j];
}

// ---- weights ----------------------------------------------------------------

struct Tensor {
  const float* p = nullptr;
  std::vector<int64_t> shape;
  int64_t size() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

struct Linear {
  const float* w = nullptr;  // [out, in]
  const float* b = nullptr;  // [out] or null
  int out = 0, in = 0;
};

struct Norm {
  const float* w = nullptr;
  const float* b = nullptr;
};

// nn.TransformerEncoderLayer (norm_first, GELU) or CausalLayer: the same
// pieces (in_proj = qkv, out_proj = out, lin1/lin2 = ff.0/ff.2)
struct Layer {
  Norm n1, n2;
  Linear qkv, out, lin1, lin2;
};

class Weights {
 public:
  explicit Weights(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("net: can't open " + path);
    struct stat st{};
    ::fstat(fd, &st);
    size_ = size_t(st.st_size);
    base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (base_ == MAP_FAILED) throw std::runtime_error("net: can't map " + path);
    const char* text = static_cast<const char*>(base_);
    const size_t head = std::min<size_t>(size_, HEADER_BYTES);
    std::string header(text, strnlen(text, head));
    std::istringstream in(header);
    std::string line;
    if (!std::getline(in, line) || line != "BIRNET1") throw std::runtime_error("net: " + path + " isn't a net file");
    bool ended = false;
    while (std::getline(in, line)) {
      std::istringstream ls(line);
      std::string kind, name;
      ls >> kind;
      if (kind == "end") {
        ended = true;
        break;
      }
      ls >> name;
      if (kind == "cfg") {
        std::string v;
        ls >> v;
        cfg_[name] = v;
      } else if (kind == "t") {
        int64_t off = 0, s = 0;
        ls >> off;
        Tensor t;
        while (ls >> s) t.shape.push_back(s);
        if (HEADER_BYTES + size_t(off) + size_t(t.size()) * 4 > size_) throw std::runtime_error("net: truncated " + name);
        t.p = reinterpret_cast<const float*>(text + HEADER_BYTES + off);
        tensors_[name] = t;
      }
    }
    if (!ended) throw std::runtime_error("net: header without end");
  }
  ~Weights() {
    if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
  }
  Weights(const Weights&) = delete;
  Weights& operator=(const Weights&) = delete;

  int cfg(const std::string& k) const {
    auto it = cfg_.find(k);
    if (it == cfg_.end()) throw std::runtime_error("net: no config " + k);
    return std::stoi(it->second);
  }
  const float* get(const std::string& name, std::vector<int64_t> shape) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("net: no tensor " + name);
    if (it->second.shape != shape) {
      std::string s;
      for (auto x : it->second.shape) s += " " + std::to_string(x);
      throw std::runtime_error("net: " + name + " has shape" + s);
    }
    return it->second.p;
  }
  Linear linear(const std::string& name, int out, int in, bool bias = true) const {
    return {get(name + ".weight", {out, in}), bias ? get(name + ".bias", {out}) : nullptr, out, in};
  }
  Norm norm(const std::string& name, int d) const { return {get(name + ".weight", {d}), get(name + ".bias", {d})}; }

  static constexpr size_t HEADER_BYTES = 1 << 16;  // export.py's HEADER

 private:
  void* base_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, std::string> cfg_;
  std::map<std::string, Tensor> tensors_;
};

// ---- the net ----------------------------------------------------------------

struct MetalForward;  // src/net_metal.mm

// One batch: D decisions (rows), their update's lines (tokens [T, COLUMNS] by
// offsets [D + 1]), request [D, REQUEST_FIELDS], state [D, STATE_FIELDS]
// (null without `state`), choices [D, CHOICES], n [D]; each row's cache key
// and position t (its decision index in the game).
struct Batch {
  int64_t D = 0;
  const int16_t* tokens = nullptr;
  const int64_t* offsets = nullptr;
  const int16_t* request = nullptr;
  const int16_t* state = nullptr;
  const uint8_t* choices = nullptr;
  const uint8_t* n = nullptr;
  const int64_t* keys = nullptr;
  const int64_t* t = nullptr;
};

struct PrefillBatch {
  int64_t Y = 0;
  const int64_t* seq_offsets = nullptr;  // [Y + 1]
  const int16_t* tokens = nullptr;       // [total_lines, COLUMNS]
  const int64_t* offsets = nullptr;      // [N + 1]
  const int16_t* request = nullptr;      // [N, REQUEST_FIELDS]
  const int64_t* keys = nullptr;         // [Y]
  const int64_t* t0 = nullptr;           // [Y]
};

class Net {
 public:
  explicit Net(const std::string& path) : w_(path) {
    Config& c = c_;
    c.d = w_.cfg("d");
    c.heads = w_.cfg("heads");
    c.window = w_.cfg("window");
    c.ff = w_.cfg("ff");
    c.field_d = w_.cfg("field_d");
    c.line_ff = w_.cfg("line_ff");
    c.max_lines = w_.cfg("max_lines");
    c.max_pos = w_.cfg("max_pos");
    c.depth = w_.cfg("depth");
    c.update_depth = w_.cfg("update_depth");
    c.causal_depth = w_.cfg("causal_depth");
    c.state = w_.cfg("state");
    if (c.d % c.heads) throw std::runtime_error("net: d % heads");
    if (c.window < 2) throw std::runtime_error("net: window < 2");
    load();
  }

  const Config& config() const { return c_; }
  int R() const { return c_.window - 1; }

  // Runs the batch: summaries, one causal position each (reading K, V [L,
  // S, R, d] at the rows' keys, then writing the new keys and values at
  // slot t % R), and with `logits` the decision block: logits [D, CHOICES]
  // (-inf past n) and value logits [D, 3]. Without, a prefill.
  void act(const Batch& b, float* K, float* V, int64_t S, float* logits, float* value) {
    const int d = c_.d, D = int(b.D);
    if (D == 0) return;
    for (int64_t i = 0; i < D; i++) {
      if (b.keys[i] < 0 || b.keys[i] >= S) throw std::out_of_range("net: cache key");
      if (b.t[i] < 0) throw std::out_of_range("net: t");
    }
    if (logits && c_.state && !b.state) throw std::invalid_argument("net: the net reads the state");
    const auto tic = std::chrono::steady_clock::now();
    calls_++;
    rows_ += D;
    bad_ = false;
#ifdef BIRCH_METAL
    if (gpu_ && metal_act(b, K, V, S, logits, value)) {
      seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
      if (bad_) throw std::out_of_range("net: an index past its table (tokens, request or state)");
      return;
    }
#endif
    std::vector<float> h(size_t(D) * d);
    summarize(b, h.data());
    causal(b, h.data(), K, V, S);
    if (logits) decide(b, h.data(), logits, value);
    seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    if (bad_) throw std::out_of_range("net: an index past its table (tokens, request or state)");
  }

  // Batched causal prefill: runs all Y sequences' summaries in one pass and
  // writes each sequence's last min(T, R) keys/values into K, V [L, S, R, d].
  void prefill(const PrefillBatch& pb, float* K, float* V, int64_t S) {
    const int d = c_.d, Y = int(pb.Y);
    if (Y == 0) return;
    for (int i = 0; i < Y; i++) {
      if (pb.seq_offsets[i + 1] < pb.seq_offsets[i]) throw std::out_of_range("net: seq_offsets");
      if (pb.keys[i] < 0 || pb.keys[i] >= S) throw std::out_of_range("net: cache key");
      if (pb.t0[i] < 0) throw std::out_of_range("net: t0");
    }
    const int64_t N = pb.seq_offsets[Y];
    if (N == 0) return;
    const auto tic = std::chrono::steady_clock::now();
    calls_++;
    rows_ += N;
    bad_ = false;
#ifdef BIRCH_METAL
    if (gpu_ && metal_prefill(pb, K, V, S)) {
      seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
      if (bad_) throw std::out_of_range("net: an index past its table (tokens, request or state)");
      return;
    }
#endif
    Batch sb;
    sb.D = N;
    sb.tokens = pb.tokens;
    sb.offsets = pb.offsets;
    sb.request = pb.request;
    std::vector<float> x(size_t(N) * d);
    summarize(sb, x.data());
    causal_prefill(pb, x.data(), K, V, S);
    seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    if (bad_) throw std::out_of_range("net: an index past its table (tokens, request or state)");
  }

  // act's totals: calls, rows, wall seconds, the GPU's own seconds
  int64_t calls() const { return calls_; }
  int64_t rows() const { return rows_; }
  double seconds() const { return seconds_; }
  double gpu_seconds() const { return gpu_seconds_; }

#ifdef BIRCH_METAL
  // The GPU forward on or off: "" when done, else why not (then off).
  // With fp16=true, weights and activations use half with float32 accumulation.
  std::string set_gpu(bool on, bool fp16 = false);
  bool gpu() const { return bool(gpu_); }
  bool gpu_fp16() const;
  std::string gpu_device() const;
#endif

 private:
  friend struct MetalForward;
  Weights w_;
  Config c_;
  std::atomic<bool> bad_{false};
  int64_t calls_ = 0, rows_ = 0;
  double seconds_ = 0, gpu_seconds_ = 0;
#ifdef BIRCH_METAL
  std::shared_ptr<MetalForward> gpu_;
  bool metal_act(const Batch& b, float* K, float* V, int64_t S, float* logits, float* value);
  bool metal_prefill(const PrefillBatch& pb, float* K, float* V, int64_t S);
#endif

  // tables
  const float *kind_, *sub_, *sub2_, *ident_, *other_, *move_, *species_, *item_, *ability_, *num_, *status_, *gender_;
  Linear hp_, header_, move_scalars_, mon_scalars_, value_head_, query_, key_;
  const float *req_type_, *value_token_, *line_pos_, *summary_token_, *request_kind_, *choice_, *pos_, *h_type_;
  Norm norm_, update_norm_, out_norm_, line_norm_;
  Linear line1_, line2_;
  std::vector<Layer> update_layers_, history_layers_, causal_layers_;
  // state
  const float *weather_ = nullptr, *type_emb_ = nullptr, *state_type_ = nullptr;
  Linear field_scalars_, active_scalars_, mon_state_;
  // folded: each line slot's projection per table row [rows, field_d], hp's
  // slot as a [field_d, 2] linear; lock_move's per move [MOVES_N, d]
  std::vector<float> slot_tab_[SLOTS];
  std::vector<float> hp_w_, hp_b_, lock_tab_;

  Layer layer(const std::string& p, bool causal) const {
    const int d = c_.d, ff = c_.ff;
    Layer L;
    if (causal) {
      L.n1 = w_.norm(p + ".ln1", d);
      L.n2 = w_.norm(p + ".ln2", d);
      L.qkv = w_.linear(p + ".qkv", 3 * d, d);
      L.out = w_.linear(p + ".out", d, d);
      L.lin1 = w_.linear(p + ".ff.0", ff, d);
      L.lin2 = w_.linear(p + ".ff.2", d, ff);
    } else {
      L.n1 = w_.norm(p + ".norm1", d);
      L.n2 = w_.norm(p + ".norm2", d);
      L.qkv = {w_.get(p + ".self_attn.in_proj_weight", {3 * d, d}), w_.get(p + ".self_attn.in_proj_bias", {3 * d}),
               3 * d, d};
      L.out = w_.linear(p + ".self_attn.out_proj", d, d);
      L.lin1 = w_.linear(p + ".linear1", ff, d);
      L.lin2 = w_.linear(p + ".linear2", d, ff);
    }
    return L;
  }

  void load() {
    const int d = c_.d, fd = c_.field_d;
    kind_ = w_.get("kind.weight", {ARG_TYPES, d});
    sub_ = w_.get("sub.weight", {BYTE, d});
    sub2_ = w_.get("sub2.weight", {BYTE, d});
    ident_ = w_.get("ident.weight", {IDENTS, d});
    other_ = w_.get("other.weight", {IDENTS, d});
    move_ = w_.get("move.weight", {MOVES_N, d});
    species_ = w_.get("species.weight", {SPECIES_N, d});
    item_ = w_.get("item.weight", {ITEMS_N, d});
    ability_ = w_.get("ability.weight", {ABILITIES_N, d});
    num_ = w_.get("num.weight", {BYTE, d});
    status_ = w_.get("status.weight", {BYTE, d});
    gender_ = w_.get("gender.weight", {GENDERS, d});
    hp_ = w_.linear("hp", d, 2);
    req_type_ = w_.get("req_type", {REQUEST_TOKENS, d});
    header_ = w_.linear("header", d, HEADER);
    move_scalars_ = w_.linear("move_scalars", d, 3);
    mon_scalars_ = w_.linear("mon_scalars", d, MON_SCALARS);
    value_token_ = w_.get("value_token", {d});
    norm_ = w_.norm("norm", d);
    value_head_ = w_.linear("value_head", 3, d);
    query_ = w_.linear("query", d, d);
    key_ = w_.linear("key", d, d);
    line1_ = w_.linear("line_encoder.mlp.0", c_.line_ff, SLOTS * fd);
    line2_ = w_.linear("line_encoder.mlp.2", d, c_.line_ff);
    line_norm_ = w_.norm("line_encoder.mlp.3", d);
    line_pos_ = w_.get("line_pos", {c_.max_lines, d});
    summary_token_ = w_.get("update_encoder.summary_token", {d});
    update_norm_ = w_.norm("update_encoder.norm", d);
    request_kind_ = w_.get("request_kind.weight", {3, d});
    choice_ = w_.get("choice.weight", {256, d});
    pos_ = w_.get("pos", {c_.max_pos, d});
    out_norm_ = w_.norm("out_norm", d);
    h_type_ = w_.get("h_type", {d});
    for (int i = 0; i < c_.update_depth; i++)
      update_layers_.push_back(layer("update_encoder.encoder.layers." + std::to_string(i), false));
    for (int i = 0; i < c_.depth; i++)
      history_layers_.push_back(layer("history_encoder.layers." + std::to_string(i), false));
    for (int i = 0; i < c_.causal_depth; i++) causal_layers_.push_back(layer("layers." + std::to_string(i), true));
    if (c_.state) {
      weather_ = w_.get("weather.weight", {WEATHERS, d});
      field_scalars_ = w_.linear("field_scalars", d, FIELD_SCALARS);
      type_emb_ = w_.get("type_emb.weight", {TYPES, d});
      active_scalars_ = w_.linear("active_scalars", d, ACTIVE_SCALARS);
      mon_state_ = w_.linear("mon_state", d, MON_STATE);
      state_type_ = w_.get("state_type", {STATE_TOKENS, d});
      Linear lock = w_.linear("lock_move", d, d, false);
      lock_tab_.resize(size_t(MOVES_N) * d);
      gemm(move_, MOVES_N, d, lock.w, d, nullptr, lock_tab_.data());
    }
    // the line slots' tables, in encoders.py's order
    const float* tabs[SLOTS] = {kind_,  sub_,  sub2_, ident_, other_, move_,   move_,
                                species_, item_, ability_, ability_, num_, nullptr, status_};
    const int rows[SLOTS] = {ARG_TYPES, BYTE, BYTE, IDENTS, IDENTS, MOVES_N, MOVES_N,
                             SPECIES_N, ITEMS_N, ABILITIES_N, ABILITIES_N, BYTE, 0, BYTE};
    for (int s = 0; s < SLOTS; s++) {
      const float* W = w_.get("line_encoder.slot." + std::to_string(s) + ".weight", {fd, d});
      if (s == HP_SLOT) {  // slot(hp(x)) = (W hp.W) x + W hp.b
        hp_w_.assign(size_t(fd) * 2, 0.f);
        hp_b_.assign(fd, 0.f);
        for (int f = 0; f < fd; f++) {
          for (int j = 0; j < d; j++) {
            hp_w_[f * 2] += W[size_t(f) * d + j] * hp_.w[j * 2];
            hp_w_[f * 2 + 1] += W[size_t(f) * d + j] * hp_.w[j * 2 + 1];
            hp_b_[f] += W[size_t(f) * d + j] * hp_.b[j];
          }
        }
        continue;
      }
      slot_tab_[s].resize(size_t(rows[s]) * fd);
      gemm(tabs[s], rows[s], d, W, fd, nullptr, slot_tab_[s].data());
    }
  }

  // a table row, or row 0 and the batch marked bad when out of range
  int idx(int v, int rows) {
    if (v < 0 || v >= rows) {
      bad_ = true;
      return 0;
    }
    return v;
  }

  // a line's slot indices (HP_SLOT's unused) and its hp linear's inputs
  void line_indices(const int16_t* t, int* v, float* hp) {
    v[0] = idx(t[KIND], ARG_TYPES);
    v[1] = idx(t[SUB], BYTE);
    v[2] = idx(t[SUB2], BYTE);
    v[3] = idx(t[ACTOR], IDENTS);
    v[4] = idx(t[OTHER], IDENTS);
    v[5] = idx(t[MOVE], MOVES_N);
    v[6] = idx(t[MOVE2], MOVES_N);
    v[7] = idx(t[SPECIES], SPECIES_N);
    v[8] = idx(t[ITEM], ITEMS_N);
    v[9] = idx(t[ABILITY], ABILITIES_N);
    v[10] = idx(t[ABILITY2], ABILITIES_N);
    v[11] = std::clamp<int>(t[NUM], 0, BYTE - 1);
    v[12] = 0;
    v[13] = t[STATUS] & 0xFF;
    const float max_hp = t[MAX_HP];
    hp[0] = t[HP] / std::max(max_hp, 1.f);
    hp[1] = max_hp > 0 ? 1.f : 0.f;
  }

  // ---- shared blocks ----

  // multi-head attention of queries q (stride qs) over keys k, values v
  // (stride kvs; Tk of them, `allowed` null or a 0/1 mask) -> out (stride os)
  void attend(const float* q, int64_t qs, int Tq, const float* k, const float* v, int64_t kvs, int Tk,
              const uint8_t* allowed, float* out, int64_t os, std::vector<float>& sc) const {
    const int H = c_.heads, hd = c_.d / H;
    const float scale = 1.f / std::sqrt(float(hd));
    sc.resize(Tk);
    for (int i = 0; i < Tq; i++) {
      for (int h = 0; h < H; h++) {
        const float* qi = q + i * qs + h * hd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < Tk; j++) {
          if (allowed && !allowed[j]) {
            sc[j] = -std::numeric_limits<float>::infinity();
            continue;
          }
          const float* kj = k + j * kvs + h * hd;
          float s = 0;
          for (int e = 0; e < hd; e++) s += qi[e] * kj[e];
          sc[j] = s * scale;
          mx = std::max(mx, sc[j]);
        }
        float z = 0;
        for (int j = 0; j < Tk; j++) {
          sc[j] = (allowed && !allowed[j]) ? 0.f : std::exp(sc[j] - mx);
          z += sc[j];
        }
        float* o = out + i * os + h * hd;
        std::fill(o, o + hd, 0.f);
        for (int j = 0; j < Tk; j++) {
          if (sc[j] == 0.f) continue;
          const float p = sc[j] / z;
          const float* vj = v + j * kvs + h * hd;
          for (int e = 0; e < hd; e++) o[e] += p * vj[e];
        }
      }
    }
  }

  void norm_rows(const float* x, int64_t N, const Norm& n, float* y) const {
    const int d = c_.d;
    parallel_for(N, [&](int64_t i) { layer_norm_row(x + i * d, d, n.w, n.b, y + i * d); });
  }

  // x += lin2(gelu(lin1(norm2(x)))) over N rows
  void feed_forward(const Layer& L, float* x, int64_t N, std::vector<float>& h, std::vector<float>& f) const {
    const int d = c_.d, ff = c_.ff;
    h.resize(size_t(N) * d);
    f.resize(size_t(N) * ff);
    norm_rows(x, N, L.n2, h.data());
    gemm(h.data(), N, d, L.lin1.w, ff, L.lin1.b, f.data());
    parallel_for(N, [&](int64_t i) {
      float* r = f.data() + i * ff;
      for (int j = 0; j < ff; j++) r[j] = gelu(r[j]);
    });
    gemm(f.data(), N, ff, L.lin2.w, d, L.lin2.b, h.data());
    parallel_for(N, [&](int64_t i) {
      for (int j = 0; j < d; j++) x[i * d + j] += h[i * d + j];
    });
  }

  // pre-LN encoder layers over sequences [start[s], start[s + 1]) of x
  // [N, d], each attending within itself; `allowed` [N] null or the key mask
  void encode(const std::vector<Layer>& layers, float* x, const std::vector<int64_t>& start,
              const uint8_t* allowed) const {
    const int d = c_.d;
    const int64_t N = start.back(), B = int64_t(start.size()) - 1;
    std::vector<float> h(size_t(N) * d), qkv(size_t(N) * 3 * d), a(size_t(N) * d), f;
    for (const Layer& L : layers) {
      norm_rows(x, N, L.n1, h.data());
      gemm(h.data(), N, d, L.qkv.w, 3 * d, L.qkv.b, qkv.data());
      parallel_for(B, [&](int64_t s) {
        thread_local std::vector<float> sc;
        const int64_t s0 = start[s], T = start[s + 1] - s0;
        const float* base = qkv.data() + s0 * 3 * d;
        attend(base, 3 * d, int(T), base + d, base + 2 * d, 3 * d, int(T), allowed ? allowed + s0 : nullptr,
               a.data() + s0 * d, d, sc);
      });
      gemm(a.data(), N, d, L.out.w, d, L.out.b, h.data());
      parallel_for(N, [&](int64_t i) {
        for (int j = 0; j < d; j++) x[i * d + j] += h[i * d + j];
      });
      feed_forward(L, x, N, h, f);
    }
  }

  // encoders.py's embed_request: q [REQUEST_FIELDS] -> out [REQUEST_TOKENS, d]
  void embed_request(const int16_t* q, float* out) {
    const int d = c_.d;
    float hd[HEADER];
    for (int j = 0; j < HEADER; j++) hd[j] = std::clamp(float(q[j]), 0.f, 8.f);
    gemv(header_.w, d, HEADER, hd, header_.b, out);
    for (int i = 0; i < ACTIVE_MOVES; i++) {
      const int16_t* m = q + HEADER + i * MOVE_FIELDS;
      const float pp = m[1], maxpp = m[2];
      const float sc[3] = {pp / std::max(maxpp, 1.f), maxpp / 64.f, float(m[3])};
      float* o = out + (1 + i) * d;
      gemv(move_scalars_.w, d, 3, sc, move_scalars_.b, o);
      const float* e = move_ + size_t(idx(m[0], MOVES_N)) * d;
      for (int j = 0; j < d; j++) o[j] += e[j];
    }
    for (int i = 0; i < SIDE; i++) {
      const int16_t* s = q + HEADER + ACTIVE_MOVES * MOVE_FIELDS + i * POKEMON_FIELDS;
      const float sc[MON_SCALARS] = {s[1] / 100.f,  s[3] / std::max(float(s[4]), 1.f), float(s[6]),
                                     s[0] == 0 ? 1.f : 0.f, s[7] / 512.f, s[8] / 512.f,
                                     s[9] / 512.f,  s[10] / 512.f, s[11] / 512.f};
      float* o = out + (1 + ACTIVE_MOVES + i) * d;
      gemv(mon_scalars_.w, d, MON_SCALARS, sc, mon_scalars_.b, o);
      const float* sp = species_ + size_t(idx(s[0], SPECIES_N)) * d;
      const float* g = gender_ + size_t(std::clamp<int>(s[2], 0, GENDERS - 1)) * d;
      const float* st = status_ + size_t(s[5] & 0xFF) * d;
      const float* ab = ability_ + size_t(idx(s[20], ABILITIES_N)) * d;
      const float* it = item_ + size_t(idx(s[21], ITEMS_N)) * d;
      for (int j = 0; j < d; j++) o[j] += sp[j] + g[j] + st[j] + ab[j] + it[j];
      for (int k = 12; k < 16; k++) {
        const float* e = move_ + size_t(idx(s[k], MOVES_N)) * d;
        for (int j = 0; j < d; j++) o[j] += e[j];
      }
    }
    for (int64_t j = 0; j < int64_t(REQUEST_TOKENS) * d; j++) out[j] += req_type_[j];
  }

  // causal.py's embed_state: s [STATE_FIELDS] -> out [STATE_TOKENS, d]
  void embed_state(const int16_t* s, float* out) {
    const int d = c_.d;
    {  // the field
      float sc[FIELD_SCALARS];
      sc[0] = s[0] / 100.f;
      sc[1] = s[2] / 5.f;
      sc[2] = float(s[3]);
      for (int j = 0; j < 2 * SIDE_CONDITIONS; j++) sc[3 + j] = s[4 + j] / COND_SCALE[j];
      gemv(field_scalars_.w, d, FIELD_SCALARS, sc, field_scalars_.b, out);
      const float* w = weather_ + size_t(std::clamp<int>(s[1], 0, WEATHERS - 1)) * d;
      for (int j = 0; j < d; j++) out[j] += w[j];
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
      float* o = out + (1 + side) * d;
      gemv(active_scalars_.w, d, ACTIVE_SCALARS, sc, active_scalars_.b, o);
      const float* sp = species_ + size_t(idx(a[0], SPECIES_N)) * d;
      const float* t1 = type_emb_ + size_t(std::clamp<int>(a[1], 0, TYPES - 1)) * d;
      const float* t2 = type_emb_ + size_t(std::clamp<int>(a[2], 0, TYPES - 1)) * d;
      const float* l1 = lock_tab_.data() + size_t(idx(a[14], MOVES_N)) * d;
      const float* l2 = lock_tab_.data() + size_t(idx(a[15], MOVES_N)) * d;
      for (int j = 0; j < d; j++) o[j] += sp[j] + t1[j] + t2[j] + l1[j] + l2[j];
      for (int m = 10; m < 14; m++) {
        const float* e = move_ + size_t(idx(a[m], MOVES_N)) * d;
        for (int j = 0; j < d; j++) o[j] += e[j];
      }
    }
    for (int i = 0; i < 6; i++) {
      const int16_t* m = s + FIELD_FIELDS + 2 * ACTIVE_FIELDS + i * MON_FIELDS;
      const float hp = m[4], max_hp = m[5];
      const float sc[MON_STATE] = {float(m[0]), float(m[1]), m[3] / 100.f, hp / std::max(max_hp, 1.f),
                                   max_hp > 0 ? 1.f : 0.f};
      float* o = out + (3 + i) * d;
      gemv(mon_state_.w, d, MON_STATE, sc, mon_state_.b, o);
      const float* sp = species_ + size_t(idx(m[2], SPECIES_N)) * d;
      const float* st = status_ + size_t(m[6] & 0xFF) * d;
      for (int j = 0; j < d; j++) o[j] += sp[j] + st[j];
      for (int k = 7; k < 11; k++) {
        const float* e = move_ + size_t(idx(m[k], MOVES_N)) * d;
        for (int j = 0; j < d; j++) o[j] += e[j];
      }
    }
    for (int64_t j = 0; j < int64_t(STATE_TOKENS) * d; j++) out[j] += state_type_[j];
  }

  // ---- 1. summaries ----

  void summarize(const Batch& b, float* out) {
    const int d = c_.d, fd = c_.field_d, D = int(b.D);
    // kept lines: each update's last max_lines (pad_chunks)
    std::vector<int64_t> first(D), keep(D), line0(D + 1, 0);
    for (int i = 0; i < D; i++) {
      const int64_t len = b.offsets[i + 1] - b.offsets[i];
      if (len < 0) throw std::out_of_range("net: offsets");
      keep[i] = std::min<int64_t>(len, c_.max_lines);
      first[i] = b.offsets[i + 1] - keep[i];
      line0[i + 1] = line0[i] + keep[i];
    }
    const int64_t NL = line0[D];
    std::vector<float> e(size_t(NL) * SLOTS * fd), m(size_t(NL) * c_.line_ff), lines(size_t(NL) * d);
    parallel_for(D, [&](int64_t i) {
      for (int64_t l = 0; l < keep[i]; l++) {
        const int16_t* t = b.tokens + (first[i] + l) * COLUMNS;
        float* o = e.data() + (line0[i] + l) * SLOTS * fd;
        int v[SLOTS];
        float hp[2];
        line_indices(t, v, hp);
        for (int s = 0; s < SLOTS; s++) {
          float* os = o + s * fd;
          if (s == HP_SLOT) {
            for (int f = 0; f < fd; f++) os[f] = hp_w_[f * 2] * hp[0] + hp_w_[f * 2 + 1] * hp[1] + hp_b_[f];
          } else {
            std::memcpy(os, slot_tab_[s].data() + size_t(v[s]) * fd, fd * 4);
          }
        }
      }
    });
    gemm(e.data(), NL, SLOTS * fd, line1_.w, c_.line_ff, line1_.b, m.data());
    parallel_for(NL, [&](int64_t i) {
      float* r = m.data() + i * c_.line_ff;
      for (int j = 0; j < c_.line_ff; j++) r[j] = gelu(r[j]);
    });
    gemm(m.data(), NL, c_.line_ff, line2_.w, d, line2_.b, lines.data());
    norm_rows(lines.data(), NL, line_norm_, lines.data());
    // the update encoder's sequences: summary, request kind, request, lines
    constexpr int PRE = 2 + REQUEST_TOKENS;
    std::vector<int64_t> start(D + 1, 0);
    for (int i = 0; i < D; i++) start[i + 1] = start[i] + PRE + keep[i];
    std::vector<float> x(size_t(start[D]) * d);
    std::vector<uint8_t> allowed(start[D], 1);
    parallel_for(D, [&](int64_t i) {
      float* o = x.data() + start[i] * d;
      std::memcpy(o, summary_token_, d * 4);
      const int16_t* q = b.request + i * REQUEST_FIELDS;
      std::memcpy(o + d, request_kind_ + size_t(idx(q[0], 3)) * d, d * 4);
      embed_request(q, o + 2 * d);
      for (int64_t l = 0; l < keep[i]; l++) {
        float* ol = o + (PRE + l) * d;
        const float* src = lines.data() + (line0[i] + l) * d;
        for (int j = 0; j < d; j++) ol[j] = src[j] + line_pos_[l * d + j];
        allowed[start[i] + PRE + l] = b.tokens[(first[i] + l) * COLUMNS + KIND] != 0;
      }
    });
    encode(update_layers_, x.data(), start, allowed.data());
    parallel_for(D, [&](int64_t i) {
      layer_norm_row(x.data() + start[i] * d, d, update_norm_.w, update_norm_.b, out + i * d);
    });
  }

  // ---- 2. the causal history, one position ----

  void causal(const Batch& b, float* x, float* K, float* V, int64_t S) {
    const int d = c_.d, D = int(b.D), R = this->R();
    for (int i = 0; i < D; i++) {
      const float* p = pos_ + std::min<int64_t>(b.t[i], c_.max_pos - 1) * d;
      for (int j = 0; j < d; j++) x[size_t(i) * d + j] += p[j];
    }
    std::vector<float> h(size_t(D) * d), qkv(size_t(D) * 3 * d), a(size_t(D) * d), f;
    for (size_t l = 0; l < causal_layers_.size(); l++) {
      const Layer& L = causal_layers_[l];
      norm_rows(x, D, L.n1, h.data());
      gemm(h.data(), D, d, L.qkv.w, 3 * d, L.qkv.b, qkv.data());
      parallel_for(D, [&](int64_t i) {
        thread_local std::vector<float> kv, sc;
        const int valid = int(std::min<int64_t>(b.t[i], R));
        float* kc = K + ((int64_t(l) * S + b.keys[i]) * R) * d;
        float* vc = V + ((int64_t(l) * S + b.keys[i]) * R) * d;
        const float* row = qkv.data() + i * 3 * d;
        kv.resize(size_t(2) * (valid + 1) * d);
        float* kk = kv.data();
        float* vv = kv.data() + size_t(valid + 1) * d;
        std::memcpy(kk, kc, size_t(valid) * d * 4);
        std::memcpy(vv, vc, size_t(valid) * d * 4);
        std::memcpy(kk + size_t(valid) * d, row + d, d * 4);
        std::memcpy(vv + size_t(valid) * d, row + 2 * d, d * 4);
        attend(row, 3 * d, 1, kk, vv, d, valid + 1, nullptr, a.data() + i * d, d, sc);
        const int64_t slot = b.t[i] % R;
        std::memcpy(kc + slot * d, row + d, d * 4);
        std::memcpy(vc + slot * d, row + 2 * d, d * 4);
      });
      gemm(a.data(), D, d, L.out.w, d, L.out.b, h.data());
      for (int64_t j = 0; j < int64_t(D) * d; j++) x[j] += h[j];
      feed_forward(L, x, D, h, f);
    }
    norm_rows(x, D, out_norm_, x);
  }

  void causal_prefill(const PrefillBatch& pb, float* x, float* K, float* V, int64_t S) {
    const int d = c_.d, Y = int(pb.Y), R = this->R();
    const int64_t N = pb.seq_offsets[Y];
    for (int s = 0; s < Y; s++) {
      const int64_t s0 = pb.seq_offsets[s], T = pb.seq_offsets[s + 1] - s0;
      for (int64_t i = 0; i < T; i++) {
        const float* p = pos_ + std::min<int64_t>(pb.t0[s] + i, c_.max_pos - 1) * d;
        for (int j = 0; j < d; j++) x[size_t(s0 + i) * d + j] += p[j];
      }
    }
    std::vector<float> h(size_t(N) * d), qkv(size_t(N) * 3 * d), a(size_t(N) * d), f;
    for (size_t l = 0; l < causal_layers_.size(); l++) {
      const Layer& L = causal_layers_[l];
      norm_rows(x, N, L.n1, h.data());
      gemm(h.data(), N, d, L.qkv.w, 3 * d, L.qkv.b, qkv.data());
      parallel_for(Y, [&](int64_t s) {
        thread_local std::vector<float> sc;
        const int64_t s0 = pb.seq_offsets[s], T = pb.seq_offsets[s + 1] - s0;
        if (T == 0) return;
        const float* base = qkv.data() + s0 * 3 * d;
        for (int64_t i = 0; i < T; i++) {
          const int64_t lo = i > R ? i - R : 0;
          attend(base + i * 3 * d, 3 * d, 1, base + lo * 3 * d + d, base + lo * 3 * d + 2 * d, 3 * d, int(i - lo + 1),
                 nullptr, a.data() + (s0 + i) * d, d, sc);
        }
        float* kc = K + ((int64_t(l) * S + pb.keys[s]) * R) * d;
        float* vc = V + ((int64_t(l) * S + pb.keys[s]) * R) * d;
        const int64_t first_store = T > R ? T - R : 0;
        for (int64_t j = first_store; j < T; j++) {
          const int64_t slot = (pb.t0[s] + j) % R;
          std::memcpy(kc + slot * d, base + j * 3 * d + d, size_t(d) * 4);
          std::memcpy(vc + slot * d, base + j * 3 * d + 2 * d, size_t(d) * 4);
        }
      });
      gemm(a.data(), N, d, L.out.w, d, L.out.b, h.data());
      for (int64_t j = 0; j < N * d; j++) x[j] += h[j];
      feed_forward(L, x, N, h, f);
    }
  }

  // ---- 3. the decision block ----

  void decide(const Batch& b, const float* hist, float* logits, float* value) {
    const int d = c_.d, D = int(b.D);
    const int T = 2 + REQUEST_TOKENS + (c_.state ? STATE_TOKENS : 0);
    std::vector<int64_t> start(D + 1);
    for (int i = 0; i <= D; i++) start[i] = int64_t(i) * T;
    std::vector<float> x(size_t(D) * T * d);
    parallel_for(D, [&](int64_t i) {
      float* o = x.data() + i * T * d;
      std::memcpy(o, value_token_, d * 4);
      for (int j = 0; j < d; j++) o[d + j] = hist[i * d + j] + h_type_[j];
      embed_request(b.request + i * REQUEST_FIELDS, o + 2 * d);
      if (c_.state) embed_state(b.state + i * STATE_FIELDS, o + (2 + REQUEST_TOKENS) * d);
    });
    encode(history_layers_, x.data(), start, nullptr);
    parallel_for(D, [&](int64_t i) {
      float* o = x.data() + i * T * d;
      layer_norm_row(o, d, norm_.w, norm_.b, o);  // value token
      for (int t = 2; t < 2 + REQUEST_TOKENS; t++) layer_norm_row(o + t * d, d, norm_.w, norm_.b, o + t * d);
      gemv(value_head_.w, 3, d, o, value_head_.b, value + i * 3);
      // the logit of choice c: query(mons[0]) . key(target + E[c]) / sqrt(d)
      std::vector<float> qv(d), tc(d), kk(d);
      const float* req = o + 2 * d;
      gemv(query_.w, d, d, req + (1 + ACTIVE_MOVES) * d, query_.b, qv.data());
      const uint8_t* ch = b.choices + i * CHOICES;
      const int n = b.n[i];
      for (int c = 0; c < CHOICES; c++) {
        if (c >= n) {
          logits[i * CHOICES + c] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const int kind = ch[c] & 3, slot = ch[c] >> 2;
        const int target = kind == 2 ? ACTIVE_MOVES + slot : slot;  // into (nothing, moves, side)
        const float* e = choice_ + size_t(ch[c]) * d;
        if (target == 0) {
          std::memcpy(tc.data(), e, d * 4);
        } else {
          const float* p = req + size_t(idx(target, REQUEST_TOKENS)) * d;
          for (int j = 0; j < d; j++) tc[j] = p[j] + e[j];
        }
        gemv(key_.w, d, d, tc.data(), key_.b, kk.data());
        float s = 0;
        for (int j = 0; j < d; j++) s += qv[j] * kk[j];
        logits[i * CHOICES + c] = s / std::sqrt(float(d));
      }
    });
  }
};

}  // namespace birch::net
