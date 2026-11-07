// Ataraxos's test-time search, its rollouts (ataraxos's src/rollouts.hpp on
// main2, the user's design; on hoenn 2026-11-04): at a root decision of ours,
// `worlds` history samples (history_sampler.hpp), and in each world `reps`
// rollouts per legal choice of ours (Pokémon is stochastic, and the foe's
// choices are sampled too), worlds * reps * n in all. A rollout plays our
// choice first (forced: the root's net already ran on that summary), then both
// sides' nets choose (their picks come from Python, as SelfPlay's), the foe's
// from its rebuilt history. After `depth` turns, our next decision is the
// leaf: the net's value there is the rollout's (`step`'s `values`); a game that
// ends first is its outcome. `q(root)` is each choice's mean over its rollouts,
// our side's (+1 a win).
//
// Not every root can be searched (`searchable`, root_request's): `add` then
// adds a root with no rollouts, and its `q` is empty. A world that isn't valid
// is dropped, and so is a rollout whose forced choice the world doesn't allow
// (`dead`: a hidden trap or Imprison of the guess's); a choice with no rollout
// left reads the other choices' mean.
//
// Gathering is SelfPlay's: a request with one choice is answered here and its
// tokens join the player's next decision, except at the leaf, which is always
// asked (its value is wanted). A pick Showdown would reject is asked again from
// the updated request, as in training. Each decision's `battle` is its
// rollout's index. The foe's history for the net's cache is `World::prefill`:
// its summaries before its first rollout decision, the one-choice ones joined
// to the next as in training, the last `keep`; `t0` is the first one's position
// in the foe's game.
//
// The rollouts are split into fixed shards, each with its own RNG, run on any
// thread.
//
// Joint roots (`add_joint`; ataraxos's CLAUDE.md "Joint search"): a Bayesian
// game over types, `a` of ours (A0 our real team, the rest guessed from what
// the foe has seen of us: a Sampler of our side on Sample::foe, own_side) and
// `b` of the foe's (the sampler's guesses). Each type has its own history (ours
// as type A: Sampler::own; A0 is the real actor's cache) and, when it has a
// choice at the root, its root decision, which the caller runs on that type's
// cache for its policy. Rollouts come in rounds: `schedule` puts `count` in
// cell (A, B, i, j), world (A, B) is B's world with our side as A's (hidden
// counters and battle seed fresh per rollout), and both sides' root choices, i
// of A's and j of B's, are forced. The caller keeps each cell's values
// (`clear_rollouts` between rounds keeps the types).

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "env.hpp"
#include "history_sampler.hpp"

namespace birch {

// What a player's look-back rules can need of the updates before a rollout's
// (bookkeeping.hpp's History: at most an Uproar's turns back).
inline constexpr size_t HISTORY_TAIL = 16;

struct Root {
  hoenn::Player player;
  uint8_t n; // our choices
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> options;
  uint32_t first_world, worlds;
  uint32_t first_rollout, rollouts;
};

struct World {
  uint32_t root;
  Guess::Source source;
  // the foe's prefill summaries: summary i is tokens [ends[i - 1], ends[i])
  std::vector<Token> tokens;
  std::vector<uint32_t> ends;
  std::vector<int16_t> requests; // REQUEST_FIELDS per summary
  uint32_t t0 = 0;
};

struct Rollout {
  uint32_t root, world;
  uint8_t action;
  uint16_t until; // the leaf's turn
  bool done = false;
  bool dead = false;    // the world doesn't allow the forced choice
  bool differs = false; // the world's choices for us aren't the root's
  float value = 0;
  // joint: `root` a joint root, the cell's types and the foe's root choice
  bool joint = false;
  uint8_t a = 0, b = 0, foe_action = 0;
};

// One type of one side at a joint root.
struct JointType {
  uint32_t root;
  uint8_t side; // 0 ours, 1 the foe's
  bool real = false; // A0: our real team, the real actor's cache
  Guess guess;
  // its summaries before the root decision (none for A0)
  World prefill;
  // its choices at the root (1 when it waits)
  uint8_t n = 1;
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> options{};
  // n >= 2: the root decision, run on its cache (not for A0): its tokens and
  // request; else its tokens join its first rollout decision (`first`)
  bool decides = false;
  std::vector<Token> chunk, first;
  RequestData request{};
  // ours: our side as this type; the foe's: its Bookkeeping, and its world
  // (hidden counters as bookkeeping's)
  Bookkeeping bk;
  hoenn::Side ours{};
  hoenn::Battle world{};
};

// What a root's rollouts share: the Bookkeeping, the updates its look-back
// rules read, the views and the requests' Result.
struct RootState {
  Bookkeeping now;
  std::vector<std::vector<Obs>> tail;
  hoenn::protocol::View views[2];
  hoenn::Result result;
  hoenn::Durations durations;
};

struct JointRoot {
  hoenn::Player player;
  uint8_t a, b;
  uint32_t first; // types [first, first + a) ours, the next b the foe's
  uint32_t state; // its RootState
  uint16_t turn, depth;
};

class Rollouts {
 public:
  // `keep`: the foe's prefill summaries kept (the net's window - 1).
  Rollouts(std::vector<hoenn::Team> pool, size_t keep, size_t shards = 64, int threads = 8, bool state = true,
           double ratio = 1)
      : pool_(std::move(pool), ratio), keep_(keep), shards_(shards), threads_(threads), state_(state) {}

  Pool& pool() { return pool_; }

  void clear() {
    roots_.clear();
    worlds_.clear();
    rollouts_.clear();
    states_.clear();
    joints_.clear();
    types_.clear();
    release();
  }

  // The rollouts only (between joint rounds).
  void clear_rollouts() { rollouts_.clear(); }

  // Whether a decision of `now` can be searched.
  static bool searchable(const Bookkeeping& now, std::span<const std::vector<Obs>> updates,
                         std::span<const Bookkeeping> after) {
    return root_request(now, updates, after).has_value();
  }

  // A search at player p's decision now. `updates` and `after` are p's view
  // and Bookkeeping after each update (the sampler's), `own` our side now,
  // `options` p's Showdown choices; `fixed`, a guess every world takes
  // (tests). Returns the root's index.
  size_t add(hoenn::Player p, const Bookkeeping& now, std::span<const std::vector<Obs>> updates,
             std::span<const Bookkeeping> after, const hoenn::Side& own, std::span<const hoenn::Choice> options,
             uint32_t worlds, uint32_t reps, uint16_t depth, uint64_t seed, const Guess* fixed = nullptr) {
    assert(options.size() >= 1 && options.size() <= hoenn::MAX_CHOICES);
    Root r{p, uint8_t(options.size()), {}, uint32_t(worlds_.size()), 0, uint32_t(rollouts_.size()), 0};
    std::copy(options.begin(), options.end(), r.options.begin());
    const size_t root = roots_.size();
    const std::optional<hoenn::Request> request = root_request(now, updates, after);
    if (!request) {
      roots_.push_back(r);
      root_state_.push_back(0);
      return root;
    }
    root_state_.push_back(uint32_t(states_.size()));
    add_state(p, now, updates);
    std::mt19937_64 rng(seed);
    const hoenn::Player foe = hoenn::foe(p);
    Sampler sampler(pool_, now, foe);
    std::vector<Guess> guesses(worlds);
    std::vector<uint64_t> seeds(worlds);
    for (uint32_t w = 0; w < worlds; w++) {
      guesses[w] = fixed ? *fixed : sampler.guess(rng);
      seeds[w] = rng();
    }
    std::vector<Sample> samples(worlds);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint32_t w = 0; w < worlds; w++) {
      samples[w] = sampler.sample(guesses[w], updates, after, own, *request, seeds[w]);
    }
    const uint16_t turn = now.battle.turn;
    const bool foe_waits = now.result.request(foe) == hoenn::Choice::Pass;
    for (uint32_t w = 0; w < worlds; w++) {
      Sample& s = samples[w];
      if (!s.valid) {
        invalid_++;
        continue;
      }
      World& x = worlds_.emplace_back();
      x.root = uint32_t(root);
      x.source = s.guess.source;
      prefill(s, s.ends.size() - (!foe_waits && !s.ends.empty() ? 1 : 0), x, first_chunk_.emplace_back());
      samples_.push_back(std::move(s));
      r.worlds++;
      for (uint8_t a = 0; a < r.n; a++) {
        for (uint32_t k = 0; k < reps; k++) {
          rollouts_.push_back({uint32_t(root), uint32_t(worlds_.size() - 1), a, uint16_t(turn + depth)});
          r.rollouts++;
        }
      }
    }
    roots_.push_back(r);
    return root;
  }

  // A joint root at player p's decision now (add's arguments), with `a` of
  // our types and `b` of the foe's. `fixed`: the foe's types all take it
  // (tests). Returns the joint root's index; a root that can't be searched
  // has no types (a = b = 0).
  size_t add_joint(hoenn::Player p, const Bookkeeping& now, std::span<const std::vector<Obs>> updates,
                   std::span<const Bookkeeping> after, const hoenn::Side& own, const RequestData& request,
                   std::span<const hoenn::Choice> options, uint8_t a, uint8_t b, uint16_t depth, uint64_t seed,
                   const Guess* fixed = nullptr) {
    assert(a >= 1 && b >= 1 && options.size() >= 1 && options.size() <= hoenn::MAX_CHOICES);
    const hoenn::Player foe = hoenn::foe(p);
    const size_t root = joints_.size();
    const std::optional<hoenn::Request> req = root_request(now, updates, after);
    if (!req) {
      joints_.push_back({p, 0, 0, uint32_t(types_.size()), 0, now.battle.turn, depth});
      return root;
    }
    joints_.push_back({p, a, b, uint32_t(types_.size()), uint32_t(states_.size()), now.battle.turn, depth});
    add_state(p, now, updates);
    std::mt19937_64 rng(seed);
    Sampler foes(pool_, now, foe);
    std::vector<Guess> gb(b);
    std::vector<uint64_t> seeds(b);
    for (uint8_t k = 0; k < b; k++) {
      gb[k] = fixed ? *fixed : foes.guess(rng);
      seeds[k] = rng();
    }
    std::vector<Sample> samples(b);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint8_t k = 0; k < b; k++) samples[k] = foes.sample(gb[k], updates, after, own, *req, seeds[k], false);
    // our side as the foe has seen it is the same in every world
    Sampler ours(pool_, samples[0].foe, p);
    Sampler our_view(pool_, now, p); // the same guesses filled into our Bookkeeping's history
    std::vector<Guess> ga(a);
    for (uint8_t k = 1; k < a; k++) ga[k] = ours.guess(rng);
    std::vector<Summaries> histories(a);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (uint8_t k = 1; k < a; k++) histories[k] = our_view.own(ga[k], updates, after);

    const hoenn::Battle& w0 = samples[0].battle;
    const hoenn::Result result = now.result;
    const bool foe_waits = result.request(foe) == hoenn::Choice::Pass;
    for (uint8_t k = 0; k < a; k++) {
      JointType& t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 0;
      t.real = k == 0;
      t.guess = ga[k];
      t.ours = k == 0 ? own : ours.own_side(own, ga[k]);
      t.prefill.root = uint32_t(root);
      t.prefill.source = t.guess.source;
      if (k == 0) {
        t.request = request;
        t.n = uint8_t(options.size());
        std::copy(options.begin(), options.end(), t.options.begin());
        continue;
      }
      hoenn::Battle w = w0;
      w.side(p) = t.ours;
      t.request = request_data(w, p, result);
      t.n = choices(t.request, t.options);
      t.decides = t.n >= 2;
      const Summaries& h = histories[k];
      prefill(h, h.ends.size() - (t.decides && !h.ends.empty() ? 1 : 0), t.prefill, t.decides ? t.chunk : t.first);
    }
    for (uint8_t k = 0; k < b; k++) {
      Sample& s = samples[k];
      JointType& t = types_.emplace_back();
      t.root = uint32_t(root);
      t.side = 1;
      t.guess = s.guess;
      t.world = s.battle;
      t.bk = s.foe;
      t.prefill.root = uint32_t(root);
      t.prefill.source = t.guess.source;
      if (!foe_waits) {
        t.request = request_data(t.world, foe, result);
        t.n = choices(t.request, t.options);
      } else {
        t.request.kind = RequestData::Wait;
      }
      t.decides = t.n >= 2;
      prefill(s, s.ends.size() - (!foe_waits && !s.ends.empty() ? 1 : 0), t.prefill, t.decides ? t.chunk : t.first);
    }
    return root;
  }

  // `count` rollouts in cell (a, b, i, j) of joint root `root`: our type a's
  // choice i and the foe's type b's choice j.
  void schedule(size_t root, uint8_t a, uint8_t b, uint8_t i, uint8_t j, uint32_t count) {
    const JointRoot& J = joints_[root];
    assert(a < J.a && b < J.b && i < types_[J.first + a].n && j < types_[J.first + J.a + b].n);
    Rollout r{uint32_t(root), 0, i, uint16_t(J.turn + J.depth)};
    r.joint = true;
    r.a = a;
    r.b = b;
    r.foe_action = j;
    rollouts_.insert(rollouts_.end(), count, r);
  }

  // Resumes every rollout from its world, plays our forced choice and
  // gathers the first decisions.
  void start(uint64_t seed) {
    if (battles_size_ < rollouts_.size()) {
      battles_ = std::make_unique<BattleData[]>(rollouts_.size());
      battles_size_ = rollouts_.size();
    }
    const size_t n = std::max<size_t>(1, std::min(shards_, rollouts_.size()));
    shards_v_.assign(n, Shard{});
    leaf_.assign(n, {});
    for (size_t s = 0; s < n; s++) {
      shards_v_[s].begin = rollouts_.size() * s / n;
      shards_v_[s].end = rollouts_.size() * (s + 1) / n;
      shards_v_[s].rng.seed(seed + s);
    }
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < n; s++) {
      Shard& sh = shards_v_[s];
      for (size_t i = sh.begin; i < sh.end; i++) {
        Rollout& r = rollouts_[i];
        if (r.joint) {
          start_joint(i, seed);
          continue;
        }
        const Root& root = roots_[r.root];
        const Sample& w = samples_[r.world];
        const RootState& st = states_[root_state_[r.root]];
        const hoenn::Player p = root.player, foe = hoenn::foe(p);
        BattleData& d = battles_[i];
        d.track = state_;
        Bookkeeping bks[2];
        bks[size_t(p)] = st.now;
        bks[size_t(foe)] = w.foe;
        // a fresh battle seed per rollout (the world's for the first)
        hoenn::Battle b = w.battle;
        b.rng.seed = w.battle.rng.seed + i * 0x9E3779B97F4A7C15ull;
        d.resume(b, st.result, st.views, bks, &st.tail);
        d.chunk[size_t(foe)] = first_chunk_[r.world];
        std::array<hoenn::Choice, hoenn::MAX_CHOICES> mine;
        const uint8_t m = choices(d.request[size_t(p)], mine);
        r.differs = m != root.n || !std::equal(root.options.begin(), root.options.begin() + root.n, mine.begin());
        force(r, d, p, root.options[r.action]);
      }
      gather(s);
    }
  }

  // `picks[i]` answers decision i of the last gather; `values[i]` is the
  // decision's player's value (P(win) - P(loss)), read at the leaves.
  void step(std::span<const uint8_t> picks, std::span<const float> values) {
    std::vector<size_t> at(shards_v_.size());
    size_t total = 0;
    for (size_t s = 0; s < shards_v_.size(); s++) at[s] = total, total += shards_v_[s].decisions.size();
    assert(picks.size() == total && values.size() == total);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_v_.size(); s++) {
      Shard& sh = shards_v_[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Decision& x = sh.decisions[k];
        Rollout& r = rollouts_[x.battle];
        BattleData& d = battles_[x.battle];
        d.asked[size_t(x.player)] = false;
        if (r.done) continue;
        if (leaf_[s][k]) {
          r.value = values[at[s] + k];
          r.done = true;
          continue;
        }
        assert(picks[at[s] + k] < x.n);
        answer(r, d, x.player, x.options[picks[at[s] + k]]);
      }
      gather(s);
    }
  }

  // No decision left: every rollout is done.
  bool done() const {
    for (const Shard& sh : shards_v_) {
      if (!sh.decisions.empty()) return false;
    }
    return true;
  }

  // Each of the root's choices' mean value over its rollouts; empty when it
  // has none.
  std::vector<double> q(size_t root) const {
    const Root& r = roots_[root];
    std::vector<double> sum(r.n, 0);
    std::vector<uint32_t> count(r.n, 0);
    double all = 0;
    uint32_t total = 0;
    for (uint32_t i = r.first_rollout; i < r.first_rollout + r.rollouts; i++) {
      const Rollout& x = rollouts_[i];
      assert(x.done);
      if (x.dead) continue;
      sum[x.action] += x.value;
      count[x.action]++;
      all += x.value;
      total++;
    }
    if (total == 0) return {};
    for (uint8_t a = 0; a < r.n; a++) sum[a] = count[a] ? sum[a] / count[a] : all / total;
    return sum;
  }

  const std::vector<Root>& roots() const { return roots_; }
  const std::vector<World>& worlds() const { return worlds_; }
  const std::vector<Rollout>& rollouts() const { return rollouts_; }
  const std::vector<JointRoot>& joints() const { return joints_; }
  const std::vector<JointType>& types() const { return types_; }
  const std::vector<Shard>& shards() const { return shards_v_; }
  const std::vector<std::vector<uint8_t>>& leaves() const { return leaf_; }
  const BattleData& battle(size_t i) const { return battles_[i]; }
  int threads() const { return threads_; }
  bool state() const { return state_; }
  // Worlds dropped as not valid, since construction.
  size_t invalid() const { return invalid_; }

  // Drops the samples, keeping roots, worlds and rollouts (call after
  // `start`, which reads them).
  void release() {
    samples_.clear();
    first_chunk_.clear();
    root_state_.clear();
  }

 private:
  Pool pool_;
  size_t keep_, shards_;
  int threads_;
  bool state_;
  size_t invalid_ = 0;
  std::vector<Root> roots_;
  std::vector<World> worlds_;
  std::vector<Rollout> rollouts_;
  // per world, until `release`
  std::vector<Sample> samples_;
  std::vector<std::vector<Token>> first_chunk_;
  std::vector<uint32_t> root_state_; // per root, into states_
  std::vector<RootState> states_;
  std::vector<JointRoot> joints_;
  std::vector<JointType> types_;
  std::unique_ptr<BattleData[]> battles_;
  size_t battles_size_ = 0;
  std::vector<Shard> shards_v_;
  std::vector<std::vector<uint8_t>> leaf_;

  void add_state(hoenn::Player p, const Bookkeeping& now, std::span<const std::vector<Obs>> updates) {
    RootState& st = states_.emplace_back();
    st.now = now;
    st.result = now.result;
    st.durations = now.durations;
    const size_t from = updates.size() > HISTORY_TAIL ? updates.size() - HISTORY_TAIL : 0;
    st.tail.assign(updates.begin() + long(from), updates.end());
    world_views(now, p, st.views);
  }

  hoenn::Player us_of(const Rollout& r) const { return r.joint ? joints_[r.root].player : roots_[r.root].player; }

  // Joint rollout i: world (A, B), both root choices forced.
  void start_joint(size_t i, uint64_t seed) {
    Rollout& r = rollouts_[i];
    const JointRoot& J = joints_[r.root];
    const JointType& A = types_[J.first + r.a];
    const JointType& B = types_[J.first + J.a + r.b];
    const RootState& st = states_[J.state];
    const hoenn::Player p = J.player, foe = hoenn::foe(p);
    BattleData& d = battles_[i];
    d.track = state_;
    hoenn::Battle w = B.world;
    w.side(p) = A.ours;
    w.rng.seed = B.world.rng.seed + (seed * 0x100000001B3ull + i) * 0x9E3779B97F4A7C15ull;
    hoenn::randomize_hidden(w, st.durations);
    Bookkeeping bks[2];
    bks[size_t(p)] = st.now;
    bks[size_t(foe)] = B.bk;
    d.resume(w, st.result, st.views, bks, &st.tail);
    d.chunk[size_t(p)] = A.first;
    d.chunk[size_t(foe)] = B.first;
    std::array<hoenn::Choice, hoenn::MAX_CHOICES> o;
    const auto same = [&](const JointType& t, hoenn::Player q) {
      if (!d.needs_choice(q)) return t.request.kind == RequestData::Wait;
      const uint8_t m = choices(d.request[size_t(q)], o);
      return m == t.n && std::equal(t.options.begin(), t.options.begin() + t.n, o.begin());
    };
    r.differs = !same(A, p) || !same(B, foe);
    // Asked before ours is answered: when the foe waits, ours runs the update
    // and it's asked anew.
    const bool foe_chooses = d.needs_choice(foe);
    force(r, d, p, A.options[r.action]);
    if (!r.done && foe_chooses) force(r, d, foe, B.options[r.foe_action]);
  }

  // A player's summaries before its first rollout decision (the first `m`
  // of s), one-choice ones joined to the next, the last `keep_` (into x),
  // and the tokens after them (its first chunk).
  void prefill(const Summaries& s, size_t m, World& x, std::vector<Token>& first) const {
    struct Merged {
      uint32_t begin, end; // tokens
      size_t request;
    };
    std::vector<Merged> merged;
    uint32_t begin = 0;
    for (size_t i = 0; i < m; i++) {
      std::array<hoenn::Choice, hoenn::MAX_CHOICES> o;
      if (choices(s.requests[i], o) < 2) continue; // joins the next
      merged.push_back({begin, s.ends[i], i});
      begin = s.ends[i];
    }
    first.assign(s.tokens.begin() + begin, s.tokens.end());
    const size_t from = merged.size() > keep_ ? merged.size() - keep_ : 0;
    x.t0 = uint32_t(from);
    for (size_t i = from; i < merged.size(); i++) {
      x.tokens.insert(x.tokens.end(), s.tokens.begin() + merged[i].begin, s.tokens.begin() + merged[i].end);
      x.ends.push_back(uint32_t(x.tokens.size()));
      const size_t at = x.requests.size();
      x.requests.resize(at + REQUEST_FIELDS);
      encode(s.requests[merged[i].request], &x.requests[at]);
    }
  }

  // A forced root choice: the rollout is dead when the world doesn't allow it.
  void force(Rollout& r, BattleData& d, hoenn::Player p, hoenn::Choice c) {
    std::array<hoenn::Choice, hoenn::MAX_CHOICES> legal{};
    const uint8_t n = hoenn::choices(d.battle, p, d.result.request(p), legal);
    bool ok = false;
    for (uint8_t k = 0; k < n; k++) ok |= legal[k] == c || (legal[k] == hoenn::Choice::move(0) && c.type() == hoenn::Choice::Move);
    if (!ok) {
      r.dead = r.done = true;
      return;
    }
    answer(r, d, p, c);
  }

  void answer(Rollout& r, BattleData& d, hoenn::Player p, hoenn::Choice c) {
    if (d.choose(p, c) != BattleData::Ended) return;
    const bool p1 = us_of(r) == hoenn::Player::P1;
    const hoenn::Result::Type t = d.result.type();
    r.value = t == hoenn::Result::Win ? (p1 ? 1.f : -1.f) : t == hoenn::Result::Lose ? (p1 ? -1.f : 1.f) : 0.f;
    r.dead = t == hoenn::Result::Error;
    r.done = true;
  }

  // SelfPlay's gather, with the leaf.
  void gather(size_t s) {
    Shard& sh = shards_v_[s];
    std::vector<uint8_t>& leaf = leaf_[s];
    sh.decisions.clear();
    sh.tokens.clear();
    sh.lengths.clear();
    sh.requests.clear();
    sh.states.clear();
    leaf.clear();
    for (size_t i = sh.begin; i < sh.end; i++) {
      Rollout& r = rollouts_[i];
      BattleData& d = battles_[i];
      const hoenn::Player us = us_of(r);
      for (bool again = true; again && !r.done;) {
        again = false;
        for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
          const size_t pi = size_t(p);
          if (d.asked[pi] || !d.needs_choice(p)) continue;
          const bool is_leaf = p == us && d.battle.turn >= r.until;
          Decision x{uint32_t(i), 0, p, 0, {}};
          x.n = choices(d.request[pi], x.options);
          assert(x.n >= 1);
          if (x.n == 1 && !is_leaf) {
            answer(r, d, p, x.options[0]);
            again = true;
            break;
          }
          sh.tokens.insert(sh.tokens.end(), d.chunk[pi].begin(), d.chunk[pi].end());
          sh.lengths.push_back(uint32_t(d.chunk[pi].size()));
          d.chunk[pi].clear();
          const size_t at = sh.requests.size();
          sh.requests.resize(at + REQUEST_FIELDS);
          encode(d.request[pi], &sh.requests[at]);
          if (state_) {
            const size_t st = sh.states.size();
            sh.states.resize(st + STATE_FIELDS);
            encode_state(d.bk[pi], p, &sh.states[st]);
          }
          d.asked[pi] = true;
          sh.decisions.push_back(x);
          leaf.push_back(is_leaf);
          // the leaf ends the rollout: the foe's decision with it isn't asked
          if (is_leaf) break;
        }
      }
    }
  }
};

} // namespace birch
