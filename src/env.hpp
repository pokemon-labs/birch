// Lockstep self-play over many battles, for the Python trainer (draft,
// 2026-10-23; nn/birch_env.cpp binds it).
//
// `step` takes one pick per decision of the last gather (an index into that
// decision's choices), answers them, and gathers the next decisions: every
// player with a request to answer and at least two choices. A request with
// one choice is answered here and never reaches the network; its update's
// tokens join the player's next decision. A finished battle is reported as
// an End and restarts on two new teams: two drawn from the pool, uniformly
// and independently, or with no pool two truly random ones (random_team.hpp).
// With `max_turns`, a battle still going as turn max_turns + 1 starts is a
// tie, as Showdown's turn limit is (turn 1000 played, data.hpp's MAX_TURNS).
//
// The battles are split into fixed shards, each with its own RNG and run on
// any thread, so the output depends on the seed and the shard count, not on
// the thread count.

#pragma once

#include <array>
#include <cassert>
#include <cstdint>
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

namespace birch {

using namespace hoenn;

// Every team in `files`, pooled, as every hoenn tool takes them (hoenn's
// docs/TESTING.md, "Team input"); `errors` counts the teams that don't parse,
// which are skipped.
inline std::vector<Team> load_teams(const std::vector<std::string>& files, size_t& errors) {
  std::vector<Team> teams;
  RNG rng{0};
  errors = 0;
  for (const std::string& file : files) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("can't read " + file);
    std::stringstream ss;
    ss << in.rdbuf();
    for (const auto& team : showdown::parse_teams(ss.str(), rng)) {
      if (team.value) teams.push_back(team.value->pokemon);
      else errors++;
    }
  }
  return teams;
}

struct Decision {
  uint32_t battle;
  uint32_t game; // the battle's game count when it was asked
  Player player;
  uint8_t n;     // choices, at least 2
  std::array<Choice, MAX_CHOICES> options;
};

struct End {
  uint32_t battle;
  uint32_t game;
  Result::Type type; // P1's view: Win, Lose or Tie
};

struct Shard {
  size_t begin = 0, end = 0;
  std::mt19937_64 rng;
  std::vector<Decision> decisions;
  std::vector<Token> tokens;      // each decision's chunk, in order
  std::vector<uint32_t> lengths;  // tokens per decision
  std::vector<int16_t> requests;  // REQUEST_FIELDS per decision
  std::vector<End> ends;          // since the last step began
  uint64_t forced = 0, errors = 0, games = 0, capped = 0;
};

class SelfPlay {
 public:
  // An empty `teams` plays truly random teams; `max_turns` 0 is hoenn's limit.
  SelfPlay(size_t battles, uint64_t seed, size_t shards, int threads, std::vector<Team> teams,
           uint16_t max_turns)
      : battles_(new BattleData[battles]), size_(battles), games_(battles, 0),
        shards_(std::min(shards, battles)), threads_(threads), teams_(std::move(teams)),
        max_turns_(max_turns) {
    assert(battles > 0 && shards > 0);
    const size_t k = shards_.size();
    for (size_t s = 0; s < k; s++) {
      Shard& sh = shards_[s];
      sh.begin = battles * s / k;
      sh.end = battles * (s + 1) / k;
      std::seed_seq seq{seed, uint64_t(s)};
      sh.rng.seed(seq);
    }
  }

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

 private:
  std::unique_ptr<BattleData[]> battles_;
  size_t size_;
  std::vector<uint32_t> games_;
  std::vector<Shard> shards_;
  int threads_;
  std::vector<Team> teams_;
  uint16_t max_turns_;

  void start(Shard& sh, size_t b) {
    if (teams_.empty()) {
      const Team t1 = random_team(sh.rng);
      const Team t2 = random_team(sh.rng);
      battles_[b].reset(*helpers::init_battle(sh.rng(), t1, t2));
      return;
    }
    const Team& t1 = teams_[sh.rng() % teams_.size()];
    const Team& t2 = teams_[sh.rng() % teams_.size()];
    battles_[b].reset(*helpers::init_battle(sh.rng(), t1, t2));
  }

  void end(Shard& sh, size_t b, Result::Type type) {
    sh.ends.push_back({uint32_t(b), games_[b], type});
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
        end(sh, b, Result::Tie);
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
    for (size_t b = sh.begin; b < sh.end; b++) {
      BattleData& d = battles_[b];
      for (bool again = true; again;) {
        again = false;
        for (Player p : {Player::P1, Player::P2}) {
          const size_t i = size_t(p);
          if (d.asked[i] || !d.needs_choice(p)) continue;
          Decision x{uint32_t(b), games_[b], p, 0, {}};
          x.n = choices(d.battle, d.request[i], p, x.options);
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
          d.asked[i] = true;
          sh.decisions.push_back(x);
        }
      }
    }
  }
};

} // namespace birch
