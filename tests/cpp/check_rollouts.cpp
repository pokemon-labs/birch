// Checks src/rollouts.hpp on self-play (uniform Showdown choices, as
// check_history_sampler): at one decision in EVERY of each player, a search
// of WORLDS worlds and REPS rollouts per choice, played out with uniform
// picks and value 0 at the leaves, and a joint root of 2 x 2 types with a
// rollout in every cell. Counts:
// - "differs": rollouts whose world gives us choices other than the root's
//   (a lock the log hides, a hidden trap of the guess's);
// - "dead": rollouts whose world doesn't allow the forced choice;
// - "leaf too early", "not done": must be 0;
// - how rollouts end (a leaf, the game's end) and the steps they take.
//
//   check_rollouts [GAMES] [SEED] [POOL] [WORLDS] [REPS] [DEPTH] [EVERY]

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include "battle_data.hpp"
#include "rollouts.hpp"

using namespace birch;
using hoenn::Player;

namespace {

std::map<std::string, size_t> counts;

template <class RNG> void play(Rollouts& ro, uint64_t seed, RNG& rng) {
  ro.start(seed);
  ro.release();
  size_t steps = 0;
  while (!ro.done()) {
    size_t D = 0;
    for (const Shard& sh : ro.shards()) D += sh.decisions.size();
    std::vector<uint8_t> picks;
    for (size_t s = 0; s < ro.shards().size(); s++) {
      const Shard& sh = ro.shards()[s];
      for (size_t k = 0; k < sh.decisions.size(); k++) {
        const Decision& x = sh.decisions[k];
        if (ro.leaves()[s][k] && ro.battle(x.battle).battle.turn < ro.rollouts()[x.battle].until) counts["leaf too early"]++;
        picks.push_back(uint8_t(rng() % x.n));
      }
    }
    ro.step(picks, std::vector<float>(D, 0.f));
    if (++steps > 5000) {
      counts["stuck"]++;
      return;
    }
  }
  counts["steps"] += steps;
  for (const Rollout& r : ro.rollouts()) {
    counts["rollouts"]++;
    if (!r.done) counts["not done"]++;
    if (r.differs) counts["differs"]++;
    if (r.dead) {
      counts[r.joint ? "dead (joint)" : "dead (plain)"]++;
      if (std::getenv("DEBUG") && counts[r.joint ? "pj" : "pp"]++ < 6) {
        const BattleData& d = ro.battle(size_t(&r - ro.rollouts().data()));
        const JointRoot* J = r.joint ? &ro.joints()[r.root] : nullptr;
        const Player us = J ? J->player : ro.roots()[r.root].player;
        for (const Player q : {us, hoenn::foe(us)}) {
          std::array<hoenn::Choice, hoenn::MAX_CHOICES> o{};
          const uint8_t n = hoenn::choices(d.battle, q, d.result.request(q), o);
          const hoenn::Choice want = q == us ? (J ? ro.types()[J->first + r.a].options[r.action] : ro.roots()[r.root].options[r.action])
                                     : J ? ro.types()[J->first + J->a + r.b].options[r.foe_action] : hoenn::Choice::pass();
          std::printf("%s joint %d chosen %d req %d want %d/%d allows", q == us ? "us " : "foe", r.joint, d.chosen[size_t(q)], int(d.result.request(q)), int(want.type()), want.data());
          for (uint8_t k = 0; k < n; k++) std::printf(" %d/%d", int(o[k].type()), o[k].data());
          const hoenn::ActivePokemon& a = d.battle.side(q).active;
          std::printf(" | moves %d %d %d %d kind %d cm %d enc %d dis %d abil %d item %d\n", int(a.moves[0].id), int(a.moves[1].id), int(a.moves[2].id), int(a.moves[3].id), int(a.volatiles.kind), int(a.volatiles.choice_move), int(a.volatiles.encored_move), int(a.volatiles.disabled_move), int(d.battle.side(hoenn::foe(q)).active.ability), int(d.battle.side(q).get(1).item));
        }
      }
    }
    if (!r.dead) counts[ro.battle(size_t(&r - ro.rollouts().data())).over() ? "ended: game over" : "ended: leaf"]++;
  }
}

} // namespace

int main(int argc, char** argv) {
  const size_t games = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 50;
  std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  const std::string path = argc > 3 ? argv[3] : "teams/ladder/hank.txt";
  const uint32_t worlds = argc > 4 ? uint32_t(std::strtoul(argv[4], nullptr, 10)) : 4;
  const uint32_t reps = argc > 5 ? uint32_t(std::strtoul(argv[5], nullptr, 10)) : 2;
  const uint16_t depth = argc > 6 ? uint16_t(std::strtoul(argv[6], nullptr, 10)) : 4;
  const size_t every = argc > 7 ? std::max<size_t>(1, std::strtoul(argv[7], nullptr, 10)) : 5;
  size_t errors = 0;
  std::vector<hoenn::Team> all = load_teams({path}, errors);
  std::vector<hoenn::Team> game_teams(all.begin() + long(all.size() / 2), all.end());
  all.resize(all.size() / 2);
  Rollouts ro(all, 31, 16, 4, true);

  size_t decision = 0;
  for (size_t g = 0; g < games; g++) {
    BattleData bd;
    bd.track = true;
    bd.keep_after = true;
    bd.reset(*hoenn::helpers::init_battle(rng(), game_teams[rng() % game_teams.size()], game_teams[rng() % game_teams.size()]));
    for (int step = 0; step < 2000 && !bd.over(); step++) {
      for (Player p : {Player::P1, Player::P2}) {
        const size_t i = size_t(p);
        if (!bd.needs_choice(p)) continue;
        std::array<hoenn::Choice, hoenn::MAX_CHOICES> o;
        const uint8_t n = choices(bd.request[i], o);
        if (n < 2 || decision++ % every) continue;
        if (!Rollouts::searchable(bd.bk[i], bd.history[i], bd.after[i])) {
          counts["not searchable"]++;
          continue;
        }
        const std::span<const hoenn::Choice> options(o.data(), n);
        ro.clear();
        const size_t root = ro.add(p, bd.bk[i], bd.history[i], bd.after[i], bd.battle.side(p), options, worlds, reps, depth, rng());
        counts["searches"]++;
        play(ro, rng(), rng);
        if (ro.q(root).size() != n) counts["no q"]++;

        ro.clear();
        const size_t j = ro.add_joint(p, bd.bk[i], bd.history[i], bd.after[i], bd.battle.side(p), bd.request[i], options, 2, 2, depth, rng());
        const JointRoot& J = ro.joints()[j];
        for (uint8_t a = 0; a < J.a; a++) {
          for (uint8_t b = 0; b < J.b; b++) {
            const JointType &A = ro.types()[J.first + a], &B = ro.types()[J.first + J.a + b];
            for (uint8_t x = 0; x < A.n; x++) {
              for (uint8_t y = 0; y < B.n; y++) ro.schedule(j, a, b, x, y, 1);
            }
          }
        }
        counts["joint searches"]++;
        play(ro, rng(), rng);
      }
      for (Player p : {Player::P1, Player::P2}) {
        if (!bd.needs_choice(p)) continue;
        std::array<hoenn::Choice, hoenn::MAX_CHOICES> o;
        const uint8_t n = choices(bd.request[size_t(p)], o);
        const auto r = bd.choose(p, o[rng() % n]);
        if (r != BattleData::Held && r != BattleData::Error) break;
      }
    }
  }
  counts.try_emplace("leaf too early", 0);
  counts.try_emplace("not done", 0);
  counts.try_emplace("stuck", 0);
  std::printf("invalid worlds %zu\n", ro.invalid());
  for (const auto& [what, n] : counts) std::printf("%-30s %zu\n", what.c_str(), n);
  return counts["leaf too early"] || counts["not done"] || counts["stuck"] || ro.invalid();
}
