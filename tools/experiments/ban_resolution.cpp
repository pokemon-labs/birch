// How much ruling out Choice Band and the type-boosting items sharpens what
// the foe's hits tell. Self-play on teams/ou/, both sides attacking whenever
// they can (as rollout_spreads), on team pairs rejection-sampled until
// neither team holds one of those items. The foe's (P2's) hits on P1 go to
// two FineStats per foe Pokémon: `full` allows every item the format allows;
// `banned` has every Atk and SpA key of a banned item emptied from the start.
//
// Per foe Pokémon and stat (Atk, SpA) hit at least once, at the game's end:
// - the stat's values over every world still feasible (any nature, ability
//   and item), as [min, max] width, against the untouched model's;
// - the natures still possible (out of 25).
// Under the true world the two models narrow alike: each key is narrowed on
// its own, and the true world's keys hold no banned item.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tools/experiments/ban_resolution.cpp
//   ./a.out [games [seed [teams dir]]]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "hits.hpp"
#include "model/stats_fine.hpp"
#include "showdown.hpp"

using birch::FineStats;
using birch::StatId;

namespace {

bool banned(hoenn::Item i) {
  const hoenn::HoldEffect e = hoenn::detail::item_data(i).effect;
  return e == hoenn::HoldEffect::ChoiceBand || hoenn::detail::boosted_type(e) != hoenn::Type::Mystery;
}

bool clean(const hoenn::harness::Team& t) {
  return std::none_of(t.begin(), t.end(), [](const hoenn::helpers::Pokemon& p) { return banned(p.item); });
}

FineStats make(hoenn::Species sp, uint8_t level, bool ban) {
  FineStats f(sp, level, birch::Format::OU);
  if (ban)
    for (auto& [k, set] : f.sets)
      if (k.item != hoenn::Item::None && banned(k.item)) set = birch::TSet::none();
  return f;
}

// Over every world the format (and the ban) allows: the stat's values
// [min, max] still feasible, and the natures with a feasible world.
struct Marginal {
  uint16_t lo = UINT16_MAX, hi = 0;
  int natures = 0;
  int width() const { return hi >= lo ? hi - lo : 0; }
};

Marginal marginal(const FineStats& f, StatId s, bool ban) {
  const birch::ItemObs items(f.species, birch::Format::OU, birch::Assumptions::None);
  const birch::AbilityObs abilities(f.species, birch::Format::OU, birch::Assumptions::None);
  std::map<std::array<birch::StatKey, 6>, birch::Projection> cache;
  Marginal m;
  for (uint8_t n = 0; n < hoenn::NATURES; ++n) {
    bool any = false;
    for (uint8_t a = 0; a < hoenn::ABILITIES; ++a) {
      if (!abilities[hoenn::Ability(a)]) continue;
      for (uint8_t i = 0; i < hoenn::ITEMS; ++i) {
        if (!items[hoenn::Item(i)] || (ban && banned(hoenn::Item(i)))) continue;
        const birch::World w{hoenn::Nature(n), hoenn::Ability(a), hoenn::Item(i)};
        const auto [it, fresh] = cache.try_emplace(f.keys(w));
        if (fresh) it->second = f.project(w);
        const birch::TSet& t = it->second.t[size_t(s)];
        if (t.empty()) continue;
        any = true;
        const birch::Effect e = birch::effect(w.nature, s);
        m.lo = std::min(m.lo, birch::stat_value(f.species, s, e, t.min(), f.level));
        m.hi = std::max(m.hi, birch::stat_value(f.species, s, e, t.max(), f.level));
      }
    }
    m.natures += any;
  }
  return m;
}

struct Row {
  int untouched, full, ban;      // marginal width
  int natures_full, natures_ban; // natures left
  uint32_t hits;
};

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, std::mt19937_64& rng, std::vector<Row> (&rows)[2],
          uint64_t& failures) {
  hoenn::harness::Game g(t1, t2, seed);
  std::map<hoenn::Species, FineStats> full, ban;
  std::map<hoenn::Species, const hoenn::helpers::Pokemon*> truth;
  std::map<hoenn::Species, std::array<uint32_t, 2>> fed;
  for (const hoenn::helpers::Pokemon& p : t2) {
    full.emplace(p.species, make(p.species, p.level, false));
    ban.emplace(p.species, make(p.species, p.level, true));
    truth[p.species] = &p;
  }
  const auto pick = [&](const std::array<hoenn::Choice, hoenn::MAX_CHOICES>& c, uint8_t n) {
    uint8_t moves[hoenn::MAX_CHOICES], k = 0;
    for (uint8_t i = 0; i < n; ++i)
      if (c[i].type() == hoenn::Choice::Move) moves[k++] = i;
    if (k) return c[moves[std::uniform_int_distribution<uint8_t>(0, k - 1)(rng)]];
    return c[std::uniform_int_distribution<uint8_t>(0, n - 1)(rng)];
  };

  hoenn::harness::Lines lines;
  hoenn::Result result = g.step(hoenn::Choice::pass(), hoenn::Choice::pass(), lines);
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c1{}, c2{};
  while (!result.over()) {
    const uint8_t n1 = hoenn::choices(g.battle, hoenn::Player::P1, result.p1(), c1);
    const uint8_t n2 = choices(g.battle, hoenn::Player::P2, result.p2(), c2);
    const hoenn::Choice x = pick(c1, n1), y = pick(c2, n2);
    result = g.step(x, y, lines);

    const hoenn::harness::Move_ m = rolled(g, hoenn::Player::P2, lines);
    if (m.fate != hoenn::harness::Fed || m.hits.empty()) continue;
    const hoenn::Hit hit = hoenn::Hit::of(m.move);
    const bool physical = hoenn::detail::typeless(hit) || hit.type < hoenn::Type::Mystery;
    for (const hoenn::harness::Rolled& r : m.hits) {
      const hoenn::Battle& b = *r.battle;
      const hoenn::Species species = b.side(hoenn::Player::P2).get(1).species;
      const hoenn::helpers::Pokemon& tr = *truth.at(species);
      const bool item_known = b.side(hoenn::Player::P2).get(1).item != tr.item;
      const bool ability_known = b.side(hoenn::Player::P2).active.ability != tr.ability;
      const uint16_t damage = uint16_t(r.hp_before - r.hp_after);
      const bool capped = r.hp_after <= 1;
      for (auto* f : {&full.at(species), &ban.at(species)})
        f->as_attacker(b, hoenn::Player::P2, m.move, r.crit, damage, capped, item_known, 0, 15, ability_known);
      fed[species][physical ? 0 : 1]++;
      if (capped) break;
    }
  }

  for (const auto& [species, counts] : fed) {
    const hoenn::helpers::Pokemon& tr = *truth.at(species);
    const birch::World w{tr.nature, tr.ability, tr.item};
    for (size_t i = 0; i < 2; ++i) {
      if (counts[i] == 0) continue;
      const StatId s = i == 0 ? StatId::Atk : StatId::SpA;
      const uint8_t t = s == StatId::Atk ? uint8_t(tr.ivs.atk + tr.evs.atk / 4) : uint8_t(tr.ivs.spa + tr.evs.spa / 4);
      for (const FineStats* f : {&full.at(species), &ban.at(species)})
        if (!f->set(f->keys(w)[size_t(s)]).contains(t) || !f->feasible(w)) failures++;
      const Marginal u = marginal(make(species, tr.level, false), s, false);
      const Marginal a = marginal(full.at(species), s, false);
      const Marginal b = marginal(ban.at(species), s, true);
      rows[i].push_back({u.width(), a.width(), b.width(), a.natures, b.natures, counts[i]});
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200;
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
  const size_t all = teams.size();
  // Rejection sampling over the pool is the same as drawing from its clean
  // teams.
  std::erase_if(teams, [](const hoenn::harness::Team& t) { return !clean(t); });
  std::printf("%zu of %zu teams hold no Choice Band or type-boosting item\n", teams.size(), all);
  if (teams.empty()) return 2;

  std::mt19937_64 rng(seed);
  std::vector<Row> rows[2];
  uint64_t failures = 0;
  for (uint64_t i = 0; i < games; i++) {
    const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
    const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
    play(t1, t2, rng() >> 1, rng, rows, failures);
  }
  std::printf("%llu games, %llu failures (true t or world ruled out)\n", (unsigned long long)games,
              (unsigned long long)failures);
  for (size_t i = 0; i < 2; ++i) {
    const std::vector<Row>& r = rows[i];
    if (r.empty()) continue;
    std::printf("\n%s, %zu foe Pokémon hit us with it\n", i == 0 ? "Atk" : "SpA", r.size());
    std::printf("  %-9s %6s %22s %22s %22s\n", "hits fed", "count", "range over worlds", "",
                "natures left");
    std::printf("  %-9s %6s %7s %7s %7s %7s %10s %10s\n", "", "", "before", "full", "banned", "ratio", "full",
                "banned");
    std::map<uint32_t, std::array<double, 7>> by;
    for (const Row& x : r)
      for (const uint32_t h : {0u, std::min<uint32_t>(x.hits, 4)}) {
        auto& b = by[h];
        b[0] += x.untouched;
        b[1] += x.full;
        b[2] += x.ban;
        b[3] += x.full ? double(x.ban) / x.full : 1;
        b[4] += x.natures_full;
        b[5] += x.natures_ban;
        b[6]++;
      }
    for (const auto& [h, b] : by) {
      char label[16];
      std::snprintf(label, sizeof label, h == 0 ? "all" : h == 4 ? "4+" : "%u", h);
      std::printf("  %-9s %6.0f %7.1f %7.1f %7.1f %7.2f %10.1f %10.1f\n", label, b[6], b[0] / b[6], b[1] / b[6],
                  b[2] / b[6], b[3] / b[6], b[4] / b[6], b[5] / b[6]);
    }
  }
  return failures != 0;
}
