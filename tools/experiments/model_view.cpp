// Eyeballing the coarse model (CoarseTracker over Bookkeeping, the model
// search's worlds are built from): one random self-play game, and after
// every update the omniscient log and, per tracking player, the true state
// painted by what that player's model holds (model/display.hpp:
// blue known, plain hidden, red truth outside the bounds, a bar per foe
// stat), after the hits and orders the tracker was fed. With --raw, the
// older separate dumps instead: the truth, the Bookkeeping and the coarse
// model (describe.hpp, model/describe_model.hpp), and each foe's true key
// against its bounds.
//
// Two teams drawn from the corpus by the seed, both sides choosing
// uniformly at random among their legal choices. As check_stats_coarse,
// Quick Claw is taken off every team (the Speed rules ignore it).
//
// A prebuilt binary is kept at tools/bin/model_view (gitignored); run it
// from the repo root (the team file's default path is relative).
//
//   model_view SEED [--teams FILE] [--side 1|2|both] [--keys] [--turns N]
//              [--assume none|spent|max] [--raw] [--color|--no-color]
//
//   --teams  team file (default teams/selfplay/adv_ou_teams_showdown.txt)
//   --side   whose model to print (default 1)
//   --keys   also every stat key's bounds, by (ability, item) and nature
//            effect
//   --turns  stop after this turn (default: the whole game)
//   --assume the stat bars under a spread assumption (stats_coarse.hpp's
//            SpreadRule): none (default), spent (every EV spent), max
//            (every EV spent, every IV 30 or 31); per Pokémon, a weaker
//            level when no spread fits it
//   --raw    the older separate dumps instead of the painted view
//   --color  ANSI colors (default: when stdout is a terminal; for a pager,
//            --color | less -R)

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "bookkeeping.hpp"
#include "model/describe_model.hpp"
#include "model/display.hpp"
#include "hits.hpp"
#include "model/coarse_tracker.hpp"
#include "obs.hpp"
#include "request_data.hpp"
#include "showdown.hpp"
#include "view.hpp"

using birch::Bounds;
using birch::StatId;
using birch::StatKey;
using hoenn::Player;
namespace describe = birch::describe;

namespace {

struct Tracker {
  Player p;
  hoenn::protocol::View view;
  birch::Bookkeeping bk;
  birch::CoarseTracker tracker;
  std::vector<std::vector<birch::Obs>> history;
};

uint16_t true_stat(const hoenn::Pokemon& p, StatId s) {
  switch (s) {
  case StatId::Atk: return p.stats.atk;
  case StatId::Def: return p.stats.def;
  case StatId::SpA: return p.stats.spa;
  case StatId::SpD: return p.stats.spd;
  case StatId::Spe: return p.stats.spe;
  default: return p.stats.hp;
  }
}

// Per foe Pokémon the model has stats for: its true key's bounds and
// whether they hold the truth.
std::string truth(const Tracker& me, const hoenn::Battle& battle, const hoenn::harness::Team& foe_team) {
  std::string out;
  const hoenn::Side& truth = battle.side(hoenn::foe(me.p));
  for (const auto& [k, c] : me.tracker.foes) {
    uint8_t pos = 0;
    for (uint8_t i = 0; i < 6; ++i) {
      if (me.view.numbers[i] == k) pos = uint8_t(i + 1);
    }
    if (pos == 0) continue;
    const hoenn::Pokemon& tp = truth.pokemon[pos - 1];
    const hoenn::helpers::Pokemon& set = foe_team[pos - 1];
    const birch::World w{set.nature, set.ability, set.item};
    out += describe::fmt("  truth for foe #%u %s (%s, %s @ %s):", unsigned(k), describe::species(set.species).c_str(),
                         describe::nature(set.nature).c_str(), describe::ability(set.ability).c_str(),
                         describe::item(set.item).c_str());
    for (const StatId s : {StatId::Atk, StatId::SpA, StatId::Spe, StatId::Def, StatId::SpD}) {
      const StatKey key = birch::key(s, w, set.species);
      const bool product = s == StatId::Def || s == StatId::SpD;
      std::string b;
      bool in;
      uint32_t v;
      if (product) {
        v = uint32_t(tp.stats.hp) * true_stat(tp, s);
        const Bounds<uint32_t> x = c.product(key);
        b = describe::bounds(x);
        in = x.contains(v);
      } else {
        v = true_stat(tp, s);
        const Bounds<uint16_t> x = c.value(key);
        b = describe::bounds(x);
        in = x.contains(uint16_t(v));
      }
      out += describe::fmt("\n    %s%-3s %s%u in %s  %s", product ? "HPx" : "", describe::stat_name(s),
                           product ? describe::fmt("%ux%u=", unsigned(tp.stats.hp), unsigned(true_stat(tp, s))).c_str()
                                   : "",
                           unsigned(v), b.c_str(), in ? "ok" : "MISS");
    }
    out += "\n";
  }
  return out;
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s SEED [--teams FILE] [--side 1|2|both] [--keys] [--turns N] [--assume none|spent|max] [--raw] [--color|--no-color]\n",
                 argv[0]);
    return 2;
  }
  const uint64_t seed = std::strtoull(argv[1], nullptr, 10);
  std::string file = "teams/selfplay/adv_ou_teams_showdown.txt";
  bool sides[2] = {true, false};
  bool keys = false, raw = false;
  birch::SpreadRule rule = birch::SpreadRule::none();
  describe::Paint paint{isatty(STDOUT_FILENO) != 0};
  unsigned max_turns = ~0u;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--teams" && i + 1 < argc) file = argv[++i];
    else if (a == "--side" && i + 1 < argc) {
      const std::string v = argv[++i];
      sides[0] = v == "1" || v == "both";
      sides[1] = v == "2" || v == "both";
    } else if (a == "--keys") keys = true;
    else if (a == "--raw") raw = true;
    else if (a == "--assume" && i + 1 < argc) {
      const std::string v = argv[++i];
      if (v == "none") rule = birch::SpreadRule::none();
      else if (v == "spent") rule = birch::SpreadRule::spent();
      else if (v == "max") rule = birch::SpreadRule::max_ivs();
      else {
        std::fprintf(stderr, "--assume none|spent|max\n");
        return 2;
      }
    }
    else if (a == "--color") paint.on = true;
    else if (a == "--no-color") paint.on = false;
    else if (a == "--turns" && i + 1 < argc) max_turns = unsigned(std::strtoul(argv[++i], nullptr, 10));
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }

  std::ifstream in(file);
  if (!in) {
    std::fprintf(stderr, "can't read %s\n", file.c_str());
    return 2;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  hoenn::RNG parse_rng{0};
  std::vector<hoenn::showdown::Team> teams;
  for (auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng)) {
    if (!t.value) continue;
    for (hoenn::helpers::Pokemon& p : t.value->pokemon) {
      if (p.item == hoenn::Item::QuickClaw) p.item = hoenn::Item::None;
    }
    teams.push_back(std::move(*t.value));
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", file.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  const hoenn::showdown::Team& t1 = teams[rng() % teams.size()];
  const hoenn::showdown::Team& t2 = teams[rng() % teams.size()];
  const hoenn::harness::Team* party[2] = {&t1.pokemon, &t2.pokemon};
  std::printf("seed %llu, %zu teams in %s\nP1: %s\nP2: %s\n", (unsigned long long)seed, teams.size(), file.c_str(),
              t1.name.c_str(), t2.name.c_str());
  if (!raw) std::printf("%s", describe::legend(paint).c_str());

  hoenn::harness::Game g(t1.pokemon, t2.pokemon, rng() >> 1);
  const std::array<uint8_t, 2> teamsize{uint8_t(t1.pokemon.size()), uint8_t(t2.pokemon.size())};
  Tracker trackers[2] = {
      {Player::P1, {Player::P1}, birch::Bookkeeping(teamsize), birch::CoarseTracker(Player::P1, birch::Format::OU), {}},
      {Player::P2, {Player::P2}, birch::Bookkeeping(teamsize), birch::CoarseTracker(Player::P2, birch::Format::OU), {}},
  };

  describe::BattleOptions omniscient;
  hoenn::harness::Lines lines;
  hoenn::Choice c1 = hoenn::Choice::pass(), c2 = hoenn::Choice::pass();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> o1{}, o2{};
  std::vector<uint8_t> copy;
  for (unsigned update = 0;; ++update) {
    const hoenn::Result result = g.step(c1, c2, lines);
    std::printf("\n%s\n", paint.bold(describe::fmt("================ update %u, turn %u ================", update,
                                                     unsigned(g.battle.turn)))
                               .c_str());
    for (const std::string& l : lines) std::printf("%s\n", paint.dim(l).c_str());
    if (raw) std::printf("\n-- truth\n%s", describe::battle(g.battle, g.o.chance.durations, omniscient).c_str());

    for (Tracker& me : trackers) {
      copy.assign(g.buffer.begin(), g.buffer.begin() + g.writer.pos);
      copy.resize(me.view.apply(copy));
      std::vector<birch::Obs> obs = birch::split(copy);
      me.tracker.update(obs, me.history, me.bk);
      me.history.push_back(std::move(obs));
      if (!result.over()) me.tracker.request(birch::request_data(g.battle, me.p, result), me.bk);
      if (!sides[uint8_t(me.p)]) continue;
      if (!raw) {
        std::printf("\n%s\n%s", paint.bold(describe::fmt("-- P%u's model", unsigned(me.p) + 1)).c_str(),
                    describe::fed_this_update(me.tracker).c_str());
        std::printf("%s", describe::display(g.battle, g.o.chance.durations, {*party[0], *party[1]}, me.p,
                                             me.view.numbers, me.bk, me.tracker, paint, rule)
                              .c_str());
        if (keys) {
          for (const auto& [k, c] : me.tracker.foes) {
            std::printf("  foe #%u (by appearance) keys:\n%s", unsigned(k), describe::coarse_stats(c, true).c_str());
          }
        }
        continue;
      }
      describe::BattleOptions o;
      o.view = me.p;
      o.names = me.p == Player::P1 ? std::array<std::string, 2>{"P1 (us)", "P2 (foe)"}
                                   : std::array<std::string, 2>{"P1 (foe)", "P2 (us)"};
      std::printf("\n-- P%u's model: bookkeeping\n%s", unsigned(me.p) + 1,
                  describe::battle(me.bk.battle, me.bk.durations, o).c_str());
      std::printf("-- P%u's model: foe sets and coarse stats\n%s", unsigned(me.p) + 1,
                  describe::coarse_tracker(me.tracker, me.bk, keys).c_str());
      std::printf("%s", truth(me, g.battle, *party[1 - uint8_t(me.p)]).c_str());
    }
    if (result.over() || g.battle.turn > max_turns) break;
    const uint8_t n1 = hoenn::choices(g.battle, Player::P1, result.p1(), o1);
    const uint8_t n2 = hoenn::choices(g.battle, Player::P2, result.p2(), o2);
    c1 = o1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    c2 = o2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
  }
  return 0;
}
