// Random self-play on teams/ou/, feeding our (P1's) hits on the foe (P2) to
// FineStats::as_defender and checking after each one that the truth is still
// inside: the foe's true HP t and Def or SpD t are in their keys' sets and
// the (HP, Def or SpD) pair in the grid, its whole true t vector is contained
// (every t in its key's set, both grids), and its exact HP now is in the
// chain's cell for the truth. Every IV and EV is representable, so every hit
// is checked.
//
// Every rolled hit is fed, each in the battle as it was at its roll
// (tests/cpp/hits.hpp), except confusion self-hits, called moves, hits into a
// Substitute, moves that aren't table power, and moves whose lines mention
// Endure or Focus Band. The percentages are the log's (the line after each
// exact |-damage|p2a line, which is what P1 sees). The chain restarts
// (forget_hp) whenever the foe's true HP before a hit isn't what our last fed
// hit left: the real tracker reads that from the log's other HP lines.
//
// At the end, per foe Pokémon and stat hit, against an oracle fed the same
// hits with the true roll: the (HP, Def or SpD) pairs left under the true
// key, of 95²; the HP values and the stat values left under the true ability
// and item, as a share of the values before any hit; and log2 of the t
// vectors left under the true world (about 39.2 untouched).
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_as_defender.cpp
//   ./a.out [games [seed [teams dir]]]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "hits.hpp"
#include "model/stats_fine.hpp"
#include "showdown.hpp"

using birch::FineStats;
using birch::StatId;
using birch::StatKey;
using birch::TSet;

namespace {

struct Final {
  uint32_t hits;
  double pairs, oracle_pairs;   // under the true key, of 95²
  double hp_values, values;     // share of unhit
  double log2, oracle_log2;     // t vectors under the true world
};

struct Counts {
  uint64_t hits = 0, later = 0, kos = 0, resets = 0, failures = 0, guarded = 0;
  uint64_t fates[hoenn::harness::FATES] = {};
  std::vector<Final> finals[2]; // Def, SpD
};

birch::World world(const hoenn::helpers::Pokemon& p) { return {p.nature, p.ability, p.item}; }

std::array<uint8_t, 6> true_t(const hoenn::helpers::Pokemon& p) {
  return {uint8_t(p.ivs.hp + p.evs.hp / 4),   uint8_t(p.ivs.atk + p.evs.atk / 4),
          uint8_t(p.ivs.def + p.evs.def / 4), uint8_t(p.ivs.spe + p.evs.spe / 4),
          uint8_t(p.ivs.spa + p.evs.spa / 4), uint8_t(p.ivs.spd + p.evs.spd / 4)};
}

void fail(Counts& n, uint64_t game, uint16_t turn, hoenn::Species sp, const char* what) {
  std::printf("FAIL game %llu turn %u: %s: %s\n", (unsigned long long)game, turn,
              hoenn::display::SPECIES_NAMES[size_t(sp)].data(), what);
  n.failures++;
}

void check(const FineStats& f, const hoenn::helpers::Pokemon& truth, StatId s, int hp_now, uint64_t game, uint16_t turn,
           Counts& n) {
  const hoenn::Species sp = truth.species;
  const auto k = f.keys(world(truth));
  const auto t = true_t(truth);
  const uint8_t th = t[0], ts = t[size_t(s)];
  const StatKey& ks = k[size_t(s)];
  if (!f.set(k[0]).contains(th)) return fail(n, game, turn, sp, "true HP t not in the set");
  if (!f.set(ks).contains(ts)) return fail(n, game, turn, sp, "true Def/SpD t not in the set");
  if (!f.grid(ks).rows[th].contains(ts)) return fail(n, game, turn, sp, "true (HP, Def/SpD) pair not in the grid");
  for (const StatId x : birch::STAT_IDS) {
    if (!f.set(k[size_t(x)]).contains(t[size_t(x)])) return fail(n, game, turn, sp, "true t vector not contained");
  }
  if (!f.grid(k[size_t(StatId::Def)]).rows[th].contains(t[size_t(StatId::Def)]) ||
      !f.grid(k[size_t(StatId::SpD)]).rows[th].contains(t[size_t(StatId::SpD)])) {
    return fail(n, game, turn, sp, "true t vector not in the grids");
  }
  const auto c = f.chain.cells.find({ks.ability, ks.item});
  if (!f.chain.active || f.chain.stat != s || c == f.chain.cells.end()) {
    return fail(n, game, turn, sp, "no chain for the true class");
  }
  const uint16_t max = birch::stat_value(sp, StatId::HP, birch::Effect::Neutral, th, f.level);
  const auto [lo, hi] = FineStats::bin(f.chain.percent, max);
  const uint32_t m = c->second[FineStats::cell(th, ks.effect, ts)];
  if (hp_now < lo || hp_now > hi || !(m >> (hp_now - lo) & 1)) {
    return fail(n, game, turn, sp, "the exact HP isn't in the truth's cell");
  }
}

// The values of `s` the true ability and item's keys allow, over the nature
// effects (HP has one).
std::set<uint16_t> stat_values(const FineStats& f, const hoenn::helpers::Pokemon& p, StatId s) {
  std::set<uint16_t> values;
  StatKey k = birch::key(s, world(p), p.species);
  for (const birch::Effect e : {birch::Effect::Minus, birch::Effect::Neutral, birch::Effect::Plus}) {
    if (s == StatId::HP && e != birch::Effect::Neutral) continue;
    k.effect = e;
    f.set(k).each([&](uint8_t t) { values.insert(birch::stat_value(p.species, s, e, t, f.level)); });
  }
  return values;
}

double pairs(const FineStats& f, const hoenn::helpers::Pokemon& p, StatId s) {
  const auto k = f.keys(world(p));
  const TSet x = f.set(k[size_t(s)]);
  const birch::Grid g = f.grid(k[size_t(s)]);
  double out = 0;
  f.set(k[0]).each([&](uint8_t h) { out += (x & g.rows[h]).count(); });
  return out / (95.0 * 95.0);
}

double log2_count(const FineStats& f, const hoenn::helpers::Pokemon& p) {
  const double c = double(f.count(world(p)));
  return c > 0 ? std::log2(c) : -1;
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, uint64_t game, std::mt19937_64& rng, Counts& n) {
  hoenn::harness::Game g(t1, t2, seed);
  std::map<hoenn::Species, FineStats> stats, oracle;
  std::map<hoenn::Species, const hoenn::helpers::Pokemon*> truth;
  std::map<hoenn::Species, std::array<uint32_t, 2>> fed; // hits on Def, SpD
  std::map<hoenn::Species, int> last_hp;                 // after our last fed hit; -1 none
  for (const hoenn::helpers::Pokemon& p : t2) {
    stats.emplace(p.species, FineStats(p.species, p.level, birch::Format::OU));
    oracle.emplace(p.species, FineStats(p.species, p.level, birch::Format::OU));
    truth[p.species] = &p;
    last_hp[p.species] = -1;
  }

  hoenn::harness::Lines lines;
  hoenn::Result result = g.step(hoenn::Choice::pass(), hoenn::Choice::pass(), lines);
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c1{}, c2{};
  while (!result.over()) {
    const hoenn::Battle& battle = g.battle;
    const uint8_t n1 = hoenn::choices(battle, hoenn::Player::P1, result.p1(), c1);
    const uint8_t n2 = choices(battle, hoenn::Player::P2, result.p2(), c2);
    const hoenn::Choice x = c1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    const hoenn::Choice y = c2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
    result = g.step(x, y, lines);

    const hoenn::harness::Move_ m = rolled(g, hoenn::Player::P1, lines);
    if (m.hits.empty() && m.fate == hoenn::harness::Fed) continue; // no roll
    n.fates[m.fate]++;
    if (m.fate != hoenn::harness::Fed) continue;
    if (m.guarded) {
      n.guarded++;
      continue;
    }
    const hoenn::Hit hit = hoenn::Hit::of(m.move);
    const bool physical = hoenn::detail::typeless(hit) || hit.type < hoenn::Type::Mystery;
    const StatId s = physical ? StatId::Def : StatId::SpD;
    for (const hoenn::harness::Rolled& r : m.hits) {
      const hoenn::Battle& b = *r.battle;
      const hoenn::Species sp = b.side(hoenn::Player::P2).get(1).species;
      const hoenn::helpers::Pokemon& tr = *truth.at(sp);
      FineStats& f = stats.at(sp);
      FineStats& o = oracle.at(sp);
      if (last_hp.at(sp) != r.hp_before) {
        f.forget_hp();
        o.forget_hp();
        n.resets++;
      }
      const bool item_known = b.side(hoenn::Player::P2).get(1).item != tr.item;
      const bool ability_known = b.side(hoenn::Player::P2).active.ability != tr.ability;
      // A lethal hit records no roll.
      const uint8_t lo = r.roll ? uint8_t(r.roll - 85) : 0, hi = r.roll ? lo : 15;
      f.as_defender(b, hoenn::Player::P1, m.move, r.crit, r.percent_before, r.percent_after, item_known, 0, 15,
                    ability_known);
      o.as_defender(b, hoenn::Player::P1, m.move, r.crit, r.percent_before, r.percent_after, item_known, lo, hi,
                    ability_known);
      last_hp.at(sp) = r.hp_after;
      n.hits++;
      n.later += r.hit > 0;
      n.kos += r.hp_after == 0;
      fed[sp][physical ? 0 : 1]++;
      check(f, tr, s, r.hp_after, game, b.turn, n);
      check(o, tr, s, r.hp_after, game, b.turn, n);
      if (r.hp_after == 0) break;
    }
  }

  for (const auto& [sp, counts] : fed) {
    const hoenn::helpers::Pokemon& tr = *truth.at(sp);
    const FineStats& f = stats.at(sp);
    const FineStats& o = oracle.at(sp);
    const FineStats untouched(sp, tr.level, birch::Format::OU);
    for (size_t i = 0; i < 2; i++) {
      if (counts[i] == 0) continue;
      const StatId s = i == 0 ? StatId::Def : StatId::SpD;
      n.finals[i].push_back(
          {counts[i], pairs(f, tr, s), pairs(o, tr, s),
           double(stat_values(f, tr, StatId::HP).size()) / double(stat_values(untouched, tr, StatId::HP).size()),
           double(stat_values(f, tr, s).size()) / double(stat_values(untouched, tr, s).size()), log2_count(f, tr),
           log2_count(o, tr)});
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
  const std::string dir = argc > 3 ? argv[3] : std::string(getenv("HOME")) + "/hoenn/teams/ou";

  std::vector<std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  std::vector<hoenn::harness::Team> teams;
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    hoenn::RNG parse_rng{0};
    for (const auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng)) {
      if (t.value) teams.push_back(t.value->pokemon);
    }
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", dir.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t i = 0; i < games; i++) {
    const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
    const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
    play(t1, t2, rng() >> 1, i, rng, n);
  }
  std::printf("%llu games, %llu hits fed (%llu later hits of a multi-hit move, %llu KOs), %llu chain restarts, "
              "%llu failures\n",
              (unsigned long long)games, (unsigned long long)n.hits, (unsigned long long)n.later,
              (unsigned long long)n.kos, (unsigned long long)n.resets, (unsigned long long)n.failures);
  uint64_t rolled = 0;
  for (const uint64_t f : n.fates) rolled += f;
  std::printf("\nour %llu hits that took a roll:\n", (unsigned long long)rolled);
  for (size_t f = 0; f < hoenn::harness::FATES; f++) {
    std::printf("  %5.1f%%  %s\n", 100.0 * double(n.fates[f]) / double(rolled), hoenn::harness::FATE_NAMES[f]);
  }
  std::printf("  of those fed, %.1f%% skipped for Endure or Focus Band\n",
              100.0 * double(n.guarded) / double(n.fates[hoenn::harness::Fed]));
  for (size_t i = 0; i < 2; i++) {
    const std::vector<Final>& f = n.finals[i];
    if (f.empty()) continue;
    std::printf("\n%s, %zu foe Pokémon (a game each) with a hit fed:\n", i == 0 ? "Def" : "SpD", f.size());
    std::printf("  %-9s %6s %22s %10s %14s %22s\n", "hits fed", "count", "pairs left % (oracle)", "HP vals %",
                "stat vals %", "log2 t vectors (oracle)");
    std::map<uint32_t, std::array<double, 7>> by_hits;
    for (const Final& x : f) {
      for (const uint32_t h : {0u, std::min<uint32_t>(x.hits, 6)}) {
        auto& b = by_hits[h];
        b[0] += x.pairs;
        b[1] += x.oracle_pairs;
        b[2] += x.hp_values;
        b[3] += x.values;
        b[4] += x.log2;
        b[5] += x.oracle_log2;
        b[6]++;
      }
    }
    for (const auto& [h, b] : by_hits) {
      char label[16];
      std::snprintf(label, sizeof label, h == 0 ? "all" : h == 6 ? "6+" : "%u", h);
      std::printf("  %-9s %6.0f %13.1f (%5.1f) %10.1f %14.1f %14.1f (%5.1f)\n", label, b[6], 100 * b[0] / b[6],
                  100 * b[1] / b[6], 100 * b[2] / b[6], 100 * b[3] / b[6], b[4] / b[6], b[5] / b[6]);
    }
  }
  return n.failures != 0;
}
