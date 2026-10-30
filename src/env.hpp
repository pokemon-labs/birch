// Lockstep self-play over many battles, for the Python trainer (draft,
// 2026-10-23; birch/_ext/birch_env.cpp binds it).
//
// `step` takes one pick per decision of the last gather (an index into that
// decision's choices), answers them, and gathers the next decisions: every
// player with a request to answer and at least two choices. A request with
// one choice is answered here and never reaches the network; its update's
// tokens join the player's next decision. A finished battle is reported as
// an End and restarts on two new teams: two drawn from the pool,
// independently from the team weights (`set_team_weights`, uniform until
// set; birch/rl/teams.py's Exp3 sets them), or with no pool two truly random ones
// (random_team.hpp). Each End carries its teams and the probability each was
// drawn with, for Exp3's importance weights; `team_counts` counts the draws.
// `schedule` queues games with given teams and probabilities, which new games
// take before drawing; `add_teams` appends teams to the pool, with weight 0
// until set (2026-10-28, the teambuilder branch: nn/team_rl.py). With
// `set_idle(true)` (2026-10-29) a battle whose shard has nothing queued
// waits, asking nothing, instead of drawing a game, and starts the next game
// queued to its shard at a later gather. `play` (2026-10-29) queues games
// that bring their own two teams, outside the pool; their End reports the
// caller's tag as both teams' index, with probability 0.
// With `max_turns`, a battle still going as turn max_turns + 1 starts ends
// as a tie with `capped` set, as Showdown's turn limit is (turn 1000 played,
// data.hpp's MAX_TURNS); the trainer's `at_cap` decides what it counts as
// (birch/rl/buffer.py; the user's, 2026-10-26).
//
// With `state` (2026-10-26, off by default), each decision also carries its
// player's bookkeeping state (state_tokens.hpp), STATE_FIELDS int16s.
//
// The battles are split into fixed shards, each with its own RNG and run on
// any thread, so the output depends on the seed and the shard count, not on
// the thread count.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "battle_data.hpp"
#include "helpers.hpp"
#include "random_team.hpp"
#include "showdown.hpp"
#include "state_tokens.hpp"

namespace birch {



// Every team in `files`, pooled, as every hoenn tool takes them (hoenn's
// docs/TESTING.md, "Team input"); `errors` counts the teams that don't parse,
// which are skipped. `names` gets each kept team's name (the `===` line).
inline std::vector<Team> load_teams(const std::vector<std::string>& files, size_t& errors,
                                    std::vector<std::string>* names = nullptr) {
  std::vector<Team> teams;
  RNG rng{0};
  errors = 0;
  for (const std::string& file : files) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("can't read " + file);
    std::stringstream ss;
    ss << in.rdbuf();
    for (const auto& team : showdown::parse_teams(ss.str(), rng)) {
      if (team.value) {
        teams.push_back(team.value->pokemon);
        if (names) names->push_back(team.value->name);
      } else {
        errors++;
      }
    }
  }
  return teams;
}

// A set as SET_FIELDS int16s, for birch/rl/matchup.py: species (0 for an empty
// slot), the 4 moves (Hidden Power as its typed move, from the IVs; 0 past
// the last), item, ability, nature, level, gender, happiness, then the IVs,
// the EVs and the stats, each in hoenn's Stats order (HP, Atk, Def, Spe, SpA,
// SpD).
enum SetField : uint8_t {
  SET_SPECIES, SET_MOVES, SET_ITEM = SET_MOVES + 4, SET_ABILITY, SET_NATURE, SET_LEVEL, SET_GENDER,
  SET_HAPPINESS, SET_IVS, SET_EVS = SET_IVS + 6, SET_STATS = SET_EVS + 6, SET_FIELDS = SET_STATS + 6,
};

inline void encode_set(const helpers::Pokemon& p, int16_t* out) {
  const auto stats6 = [](const Stats& s) { return std::array<uint16_t, 6>{s.hp, s.atk, s.def, s.spe, s.spa, s.spd}; };
  const HiddenPower hp = hidden_power(p.ivs);
  out[SET_SPECIES] = int16_t(p.species);
  for (size_t i = 0; i < 4; i++) {
    out[SET_MOVES + i] = int16_t(p.moves[i] == Move::HiddenPower ? hp.move : p.moves[i]);
  }
  out[SET_ITEM] = int16_t(p.item);
  out[SET_ABILITY] = int16_t(p.ability);
  out[SET_NATURE] = int16_t(p.nature);
  out[SET_LEVEL] = p.level;
  out[SET_GENDER] = int16_t(p.gender);
  out[SET_HAPPINESS] = p.happiness;
  const auto ivs = stats6(p.ivs), evs = stats6(p.evs);
  const auto stats = stats6(calc_stats(p.species, p.nature, p.ivs, p.evs, p.level));
  for (size_t i = 0; i < 6; i++) {
    out[SET_IVS + i] = int16_t(ivs[i]);
    out[SET_EVS + i] = int16_t(evs[i]);
    out[SET_STATS + i] = int16_t(stats[i]);
  }
}

struct Decision {
  uint32_t battle;
  uint32_t game; // the battle's game count when it was asked
  Player player;
  uint8_t n;     // choices, at least 2
  std::array<Choice, MAX_CHOICES> options;
};

// A game's teams: pool indices and the probability each was drawn with (-1
// and 0 without a pool).
struct Teams {
  std::array<int32_t, 2> index{-1, -1};
  std::array<double, 2> prob{0, 0};
};

struct End {
  uint32_t battle;
  uint32_t game;
  Result::Type type; // P1's view: Win, Lose or Tie
  Teams teams;
  bool capped = false; // a Tie by max_turns
};

// A scheduled game: pool teams, or its own (`play`).
struct Queued {
  Teams teams;
  std::shared_ptr<const std::array<Team, 2>> own;
};

struct Shard {
  size_t begin = 0, end = 0;
  std::mt19937_64 rng;
  std::vector<Decision> decisions;
  std::vector<Token> tokens;      // each decision's chunk, in order
  std::vector<uint32_t> lengths;  // tokens per decision
  std::vector<int16_t> requests;  // REQUEST_FIELDS per decision
  std::vector<int16_t> states;    // STATE_FIELDS per decision, with `state`
  std::vector<End> ends;          // since the last step began
  std::vector<uint64_t> team_counts; // draws per pool team, both sides
  std::deque<Queued> queue;          // scheduled games, taken before drawing
  uint64_t forced = 0, errors = 0, games = 0, capped = 0;
};

class SelfPlay {
 public:
  // An empty `teams` plays truly random teams; `max_turns` 0 is hoenn's limit.
  SelfPlay(size_t battles, uint64_t seed, size_t shards, int threads, std::vector<Team> teams,
           uint16_t max_turns, bool state = false)
      : battles_(new BattleData[battles]), size_(battles), games_(battles, 0), teams_of_(battles),
        shards_(std::min(shards, battles)), threads_(threads), teams_(std::move(teams)),
        max_turns_(max_turns), state_(state) {
    assert(battles > 0 && shards > 0);
    for (size_t b = 0; b < battles; b++) battles_[b].track = state;
    set_team_weights(std::vector<double>(teams_.size(), 1.0));
    const size_t k = shards_.size();
    for (size_t s = 0; s < k; s++) {
      Shard& sh = shards_[s];
      sh.begin = battles * s / k;
      sh.end = battles * (s + 1) / k;
      std::seed_seq seq{seed, uint64_t(s)};
      sh.rng.seed(seq);
      sh.team_counts.assign(teams_.size(), 0);
    }
  }

  // The distribution new games draw teams from, one weight per pool team
  // (normalized here). Call between steps.
  void set_team_weights(const std::vector<double>& w) {
    if (w.size() != teams_.size()) throw std::invalid_argument("one weight per team");
    double total = 0;
    for (double x : w) {
      if (!(x >= 0)) throw std::invalid_argument("weights must be nonnegative");
      total += x;
    }
    if (!teams_.empty() && !(total > 0)) throw std::invalid_argument("weights sum to 0");
    prob_.resize(w.size());
    cdf_.resize(w.size());
    double acc = 0;
    for (size_t i = 0; i < w.size(); i++) {
      prob_[i] = w[i] / total;
      acc += prob_[i];
      cdf_[i] = acc;
    }
  }
  // Appends teams to the pool, with weight 0; returns the first's index.
  // Call between steps.
  size_t add_teams(std::vector<Team> teams) {
    const size_t first = teams_.size();
    for (Team& t : teams) teams_.push_back(std::move(t));
    const double last = cdf_.empty() ? 0 : cdf_.back();
    prob_.resize(teams_.size(), 0);
    cdf_.resize(teams_.size(), last);
    for (Shard& sh : shards_) sh.team_counts.resize(teams_.size(), 0);
    return first;
  }

  // Queues games: each new game takes the shortest queue's first, if any,
  // before drawing. `prob` is what its End reports. Call between steps.
  void schedule(std::span<const Teams> games) {
    for (const Teams& g : games) {
      for (size_t s = 0; s < 2; s++) {
        if (g.index[s] < 0 || size_t(g.index[s]) >= teams_.size()) throw std::invalid_argument("no such team");
      }
      shortest_queue().push_back({g, nullptr});
    }
  }
  // Queues games with their own teams (each 1-6 Pokémon), outside the pool;
  // game i's End reports {tags[i], tags[i]} as its teams, probability 0. Call
  // between steps.
  void play(std::vector<std::array<Team, 2>> games, std::span<const int32_t> tags) {
    if (tags.size() != games.size()) throw std::invalid_argument("one tag per game");
    for (size_t i = 0; i < games.size(); i++) {
      Teams t;
      t.index = {tags[i], tags[i]};
      shortest_queue().push_back({t, std::make_shared<const std::array<Team, 2>>(std::move(games[i]))});
    }
  }
  void set_idle(bool on) { idle_when_empty_ = on; }
  // Records each battle's omniscient log from its next game on (BattleData::trace).
  void set_trace(bool on) {
    for (size_t b = 0; b < size_; b++) battles_[b].trace = on;
  }
  const BattleData& battle_data(size_t b) const { return battles_[b]; }
  size_t idle() const {
    size_t n = 0;
    for (uint8_t x : idle_) n += x;
    return n;
  }
  size_t scheduled() const {
    size_t n = 0;
    for (const Shard& sh : shards_) n += sh.queue.size();
    return n;
  }

  const std::vector<double>& team_probs() const { return prob_; }
  size_t pool_size() const { return teams_.size(); }
  const std::vector<Team>& pool() const { return teams_; }

  // Starts every battle and gathers the first decisions.
  void reset() {
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_.size(); s++) {
      Shard& sh = shards_[s];
      sh.ends.clear();
      for (size_t b = sh.begin; b < sh.end; b++) {
        games_[b] = 0;
        start(sh, b);
      }
      gather(sh);
    }
  }

  // `picks[i]` answers decision i of the last gather, in shard order.
  void step(std::span<const uint8_t> picks) {
    assert(picks.size() == decisions());
    std::vector<size_t> at(shards_.size());
    for (size_t s = 0; s < shards_.size(); s++) at[s] = first(s);
#pragma omp parallel for schedule(dynamic) num_threads(threads_)
    for (size_t s = 0; s < shards_.size(); s++) {
      Shard& sh = shards_[s];
      sh.ends.clear();
      const uint8_t* pick = picks.data() + at[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Decision& d = sh.decisions[k];
        assert(pick[k] < d.n);
        // A battle's decisions are both players' of one request, so neither
        // can end the game before the other is answered.
        assert(games_[d.battle] == d.game);
        battles_[d.battle].asked[size_t(d.player)] = false;
        answer(sh, d.battle, d.player, d.options[pick[k]]);
      }
      gather(sh);
    }
  }

  size_t decisions() const {
    size_t n = 0;
    for (const Shard& sh : shards_) n += sh.decisions.size();
    return n;
  }
  // The index of shard `s`'s first decision.
  size_t first(size_t s) const {
    size_t n = 0;
    for (size_t t = 0; t < s; t++) n += shards_[t].decisions.size();
    return n;
  }
  const std::vector<Shard>& shards() const { return shards_; }
  size_t size() const { return size_; }
  int threads() const { return threads_; }
  bool state() const { return state_; }

 private:
  std::unique_ptr<BattleData[]> battles_;
  size_t size_;
  std::vector<uint32_t> games_;
  std::vector<Teams> teams_of_; // each battle's current game's
  std::vector<Shard> shards_;
  int threads_;
  std::vector<Team> teams_;
  uint16_t max_turns_;
  bool state_;
  std::vector<double> prob_, cdf_;
  bool idle_when_empty_ = false;
  std::vector<uint8_t> idle_ = std::vector<uint8_t>(size_, 0); // waiting for a scheduled game

  std::deque<Queued>& shortest_queue() {
    size_t best = 0;
    for (size_t s = 1; s < shards_.size(); s++) {
      if (shards_[s].queue.size() < shards_[best].queue.size()) best = s;
    }
    return shards_[best].queue;
  }

  size_t draw(Shard& sh) {
    const double u = std::uniform_real_distribution<double>(0, cdf_.back())(sh.rng);
    // cdf_[i - 1] <= u < cdf_[i], so prob_[i] > 0; u == cdf_.back() (a
    // rounding the distribution allows) takes the last team with weight.
    size_t i = size_t(std::upper_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin());
    if (i == cdf_.size()) {
      for (i--; prob_[i] == 0; i--) {}
    }
    sh.team_counts[i]++;
    return i;
  }

  void start(Shard& sh, size_t b) {
    Teams& t = teams_of_[b];
    idle_[b] = 0;
    if (!sh.queue.empty()) {
      const Queued q = std::move(sh.queue.front());
      sh.queue.pop_front();
      t = q.teams;
      const Team& t1 = q.own ? (*q.own)[0] : teams_[t.index[0]];
      const Team& t2 = q.own ? (*q.own)[1] : teams_[t.index[1]];
      battles_[b].reset(*helpers::init_battle(sh.rng(), t1, t2));
      return;
    }
    if (idle_when_empty_) {
      idle_[b] = 1;
      return;
    }
    if (teams_.empty()) {
      t = Teams{};
      const Team t1 = random_team(sh.rng);
      const Team t2 = random_team(sh.rng);
      battles_[b].reset(*helpers::init_battle(sh.rng(), t1, t2));
      return;
    }
    for (size_t s = 0; s < 2; s++) {
      const size_t i = draw(sh);
      t.index[s] = int32_t(i);
      t.prob[s] = prob_[i];
    }
    battles_[b].reset(*helpers::init_battle(sh.rng(), teams_[t.index[0]], teams_[t.index[1]]));
  }

  void end(Shard& sh, size_t b, Result::Type type, bool capped = false) {
    sh.ends.push_back({uint32_t(b), games_[b], type, teams_of_[b], capped});
    sh.games++;
    games_[b]++;
    start(sh, b);
  }

  void answer(Shard& sh, size_t b, Player p, Choice c) {
    BattleData& d = battles_[b];
    switch (d.choose(p, c)) {
    case BattleData::Error: sh.errors++; break;
    case BattleData::Held: break;
    case BattleData::Advanced:
      if (max_turns_ && d.battle.turn > max_turns_) {
        sh.capped++;
        end(sh, b, Result::Tie, true);
      }
      break;
    case BattleData::Ended:
      assert(d.result.type() != Result::Error);
      end(sh, b, d.result.type());
      break;
    }
  }

  // Answers every one-choice request, then asks every other one.
  void gather(Shard& sh) {
    sh.decisions.clear();
    sh.tokens.clear();
    sh.lengths.clear();
    sh.requests.clear();
    sh.states.clear();
    for (size_t b = sh.begin; b < sh.end; b++) {
      if (idle_[b]) {
        if (sh.queue.empty()) continue;
        start(sh, b);
      }
      BattleData& d = battles_[b];
      for (bool again = true; again && !idle_[b];) { // a forced answer can end the game
        again = false;
        for (Player p : {Player::P1, Player::P2}) {
          const size_t i = size_t(p);
          if (d.asked[i] || !d.needs_choice(p)) continue;
          Decision x{uint32_t(b), games_[b], p, 0, {}};
          x.n = choices(d.request[i], x.options);
          if (x.n == 1) {
            sh.forced++;
            answer(sh, b, p, x.options[0]);
            again = true;
            break;
          }
          sh.tokens.insert(sh.tokens.end(), d.chunk[i].begin(), d.chunk[i].end());
          sh.lengths.push_back(uint32_t(d.chunk[i].size()));
          d.chunk[i].clear();
          const size_t at = sh.requests.size();
          sh.requests.resize(at + REQUEST_FIELDS);
          encode(d.request[i], &sh.requests[at]);
          if (state_) {
            const size_t st = sh.states.size();
            sh.states.resize(st + STATE_FIELDS);
            encode_state(d.bk[i], p, &sh.states[st]);
          }
          d.asked[i] = true;
          sh.decisions.push_back(x);
        }
      }
    }
  }
};

} // namespace birch
