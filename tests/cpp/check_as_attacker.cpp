// Random self-play on teams/ou/, feeding the foe's (P2's) hits on P1 to
// FineStats::as_attacker and checking after each one that the truth is still
// inside: the key of the foe's true nature effect, ability and item holds
// the true t = IV + EV / 4. Every IV and EV is representable, so every hit
// is checked.
//
// Every rolled hit is fed, each in the battle as it was at its roll
// (tests/cpp/hits.hpp), except confusion self-hits, called moves, hits into a
// Substitute and moves that aren't table power. The HP lost is from the
// log's exact |-damage| line.
//
// How well the hits narrow, per foe Pokémon and game, against an oracle fed
// the same hits with the true roll (what the hits could tell if the 85-100%
// roll were known):
// - the true key's t left (95 untouched);
// - the stat under the true ability and item: the values its three nature
//   effects' keys allow, as a share of the values before any hit.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_as_attacker.cpp
//   ./a.out [games [seed [teams dir]]]

#include <algorithm>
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
  uint8_t width, oracle_width;     // the true key's t left
  double values, oracle_values;    // the true tuple's stat values, share of unhit
};

struct Counts {
  uint64_t hits = 0, later = 0, capped = 0, failures = 0;
  uint64_t fates[hoenn::harness::FATES] = {};
  std::vector<Final> finals[2]; // Atk, SpA
};

birch::World world(const hoenn::helpers::Pokemon& p) { return {p.nature, p.ability, p.item}; }

uint8_t true_t(const hoenn::helpers::Pokemon& p, StatId s) {
  return s == StatId::Atk ? uint8_t(p.ivs.atk + p.evs.atk / 4) : uint8_t(p.ivs.spa + p.evs.spa / 4);
}

// The values of `s` that the true ability and item's keys allow, over the
// three nature effects.
std::set<uint16_t> stat_values(const FineStats& f, const hoenn::helpers::Pokemon& p, StatId s) {
  std::set<uint16_t> values;
  StatKey k = birch::key(s, world(p), p.species);
  for (const birch::Effect e : {birch::Effect::Minus, birch::Effect::Neutral, birch::Effect::Plus}) {
    k.effect = e;
    f.set(k).each([&](uint8_t t) { values.insert(birch::stat_value(p.species, s, e, t, f.level)); });
  }
  return values;
}

void check(const FineStats& f, const hoenn::helpers::Pokemon& truth, StatId s, uint64_t game, uint16_t turn,
           Counts& n) {
  const StatKey k = birch::key(s, world(truth), truth.species);
  const uint8_t t = true_t(truth, s);
  if (!f.sets.contains(k)) {
    std::printf("FAIL game %llu turn %u: %s %s: the true key isn't held (%s, %s)\n", (unsigned long long)game,
                turn, hoenn::display::SPECIES_NAMES[size_t(truth.species)].data(), s == StatId::Atk ? "Atk" : "SpA",
                hoenn::display::ABILITY_NAMES[uint8_t(k.ability)].data(), hoenn::display::ITEM_NAMES[uint8_t(k.item)].data());
    n.failures++;
    return;
  }
  const TSet& set = f.sets.at(k);
  if (!set.contains(t)) {
    std::printf("FAIL game %llu turn %u: %s %s: t %u not in the set (%u in [%u, %u])\n", (unsigned long long)game,
                turn, hoenn::display::SPECIES_NAMES[size_t(truth.species)].data(), s == StatId::Atk ? "Atk" : "SpA", t,
                set.count(), set.empty() ? 0 : set.min(), set.empty() ? 0 : set.max());
    n.failures++;
  }
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, uint64_t game, std::mt19937_64& rng, Counts& n) {
  hoenn::harness::Game g(t1, t2, seed);
  std::map<hoenn::Species, FineStats> stats, oracle;
  std::map<hoenn::Species, const hoenn::helpers::Pokemon*> truth;
  std::map<hoenn::Species, std::array<uint32_t, 2>> fed; // hits by Atk, SpA
  for (const hoenn::helpers::Pokemon& p : t2) {
    stats.emplace(p.species, FineStats(p.species, p.level, birch::Format::OU));
    oracle.emplace(p.species, FineStats(p.species, p.level, birch::Format::OU));
    truth[p.species] = &p;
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

    const hoenn::harness::Move_ m = rolled(g, hoenn::Player::P2, lines);
    if (m.hits.empty() && m.fate == hoenn::harness::Fed) continue; // no roll
    n.fates[m.fate]++;
    if (m.fate != hoenn::harness::Fed) continue;
    const hoenn::Hit hit = hoenn::Hit::of(m.move);
    const bool physical = hoenn::detail::typeless(hit) || hit.type < hoenn::Type::Mystery;
    const StatId s = physical ? StatId::Atk : StatId::SpA;
    for (const hoenn::harness::Rolled& r : m.hits) {
      const hoenn::Battle& b = *r.battle;
      const hoenn::Species species = b.side(hoenn::Player::P2).get(1).species;
      const hoenn::helpers::Pokemon& tr = *truth.at(species);
      const bool item_known = b.side(hoenn::Player::P2).get(1).item != tr.item;
      const bool ability_known = b.side(hoenn::Player::P2).active.ability != tr.ability;
      const uint16_t damage = uint16_t(r.hp_before - r.hp_after);
      const bool capped = r.hp_after <= 1;
      stats.at(species).as_attacker(b, hoenn::Player::P2, m.move, r.crit, damage, capped, item_known, 0, 15,
                                  ability_known);
      // A lethal hit records no roll.
      const uint8_t lo = r.roll ? uint8_t(r.roll - 85) : 0, hi = r.roll ? lo : 15;
      oracle.at(species).as_attacker(b, hoenn::Player::P2, m.move, r.crit, damage, capped, item_known, lo, hi,
                                   ability_known);
      n.hits++;
      n.later += r.hit > 0;
      n.capped += capped;
      fed[species][physical ? 0 : 1]++;
      check(stats.at(species), tr, s, game, b.turn, n);
      check(oracle.at(species), tr, s, game, b.turn, n);
      if (capped) break;
    }
  }

  for (const auto& [species, counts] : fed) {
    const hoenn::helpers::Pokemon& tr = *truth.at(species);
    for (size_t i = 0; i < 2; i++) {
      if (counts[i] == 0) continue;
      const StatId s = i == 0 ? StatId::Atk : StatId::SpA;
      const StatKey k = birch::key(s, world(tr), species);
      const FineStats& f = stats.at(species);
      const FineStats& o = oracle.at(species);
      if (!f.sets.contains(k) || !o.sets.contains(k)) continue; // already a failure
      const double unhit = double(stat_values(FineStats(species, tr.level, birch::Format::OU), tr, s).size());
      n.finals[i].push_back({counts[i], f.sets.at(k).count(), o.sets.at(k).count(),
                             double(stat_values(f, tr, s).size()) / unhit,
                             double(stat_values(o, tr, s).size()) / unhit});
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
  std::printf("%llu games, %llu hits fed (%llu later hits of a multi-hit move, %llu capped), %llu failures\n",
              (unsigned long long)games, (unsigned long long)n.hits, (unsigned long long)n.later,
              (unsigned long long)n.capped, (unsigned long long)n.failures);
  uint64_t rolled = 0;
  for (const uint64_t f : n.fates) rolled += f;
  std::printf("\nthe foe's %llu hits that took a roll:\n", (unsigned long long)rolled);
  for (size_t f = 0; f < hoenn::harness::FATES; f++) {
    std::printf("  %5.1f%%  %s\n", 100.0 * double(n.fates[f]) / double(rolled), hoenn::harness::FATE_NAMES[f]);
  }
  for (size_t i = 0; i < 2; i++) {
    const std::vector<Final>& f = n.finals[i];
    if (f.empty()) continue;
    std::printf("\n%s, %zu foe Pokémon (a game each) with a hit fed:\n", i == 0 ? "Atk" : "SpA", f.size());
    std::printf("  %-9s %6s %16s %24s\n", "hits fed", "count", "t left (oracle)", "stat values % (oracle)");
    std::map<uint32_t, std::array<double, 5>> by_hits;
    for (const Final& x : f) {
      for (const uint32_t h : {0u, std::min<uint32_t>(x.hits, 6)}) {
        auto& b = by_hits[h];
        b[0] += x.width;
        b[1] += x.oracle_width;
        b[2] += x.values;
        b[3] += x.oracle_values;
        b[4]++;
      }
    }
    for (const auto& [h, b] : by_hits) {
      char label[16];
      std::snprintf(label, sizeof label, h == 0 ? "all" : h == 6 ? "6+" : "%u", h);
      std::printf("  %-9s %6.0f %8.1f (%5.1f) %14.1f (%5.1f)\n", label, b[4], b[0] / b[4], b[1] / b[4],
                  100 * b[2] / b[4], 100 * b[3] / b[4]);
    }
  }
  return n.failures != 0;
}
