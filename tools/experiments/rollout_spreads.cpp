// Plays one self-play game on teams/ou/ in which both sides attack whenever
// they can (a uniform move choice; a switch only when no move is legal),
// feeding the foe's (P2's) hits on P1 to FineStats::hit_taken as
// check_hit_taken does. Our hits on the foe would go to hit_dealt, which
// isn't ported yet, so only Atk and SpA narrow.
//
// Then, for each foe Pokémon: its real set; per stat the real value, the
// range the true world still allows, and the range before any hit; the
// natures, abilities and items the stats now rule out (a world is ruled out
// when no t vector fits it); the t vectors left under the true world and
// over every world, against the untouched model; and a few spreads sampled
// under the true world (uniform, and preferring IV 31 and a full budget),
// with their stats.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tools/experiments/rollout_spreads.cpp
//   ./a.out [seed [samples [teams dir]]]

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
#include "model/spread_sampler.hpp"
#include "model/stats_fine.hpp"
#include "showdown.hpp"

using birch::FineStats;
using birch::StatId;

namespace {

constexpr const char* NATURE_NAMES[hoenn::NATURES] = {
    "Hardy", "Lonely", "Brave", "Adamant", "Naughty", "Bold",   "Docile", "Relaxed", "Impish",
    "Lax",   "Timid",  "Hasty", "Serious", "Jolly",   "Naive",  "Modest", "Mild",    "Quiet",
    "Bashful", "Rash", "Calm",  "Gentle",  "Sassy",   "Careful", "Quirky"};
constexpr const char* STAT_NAMES[6] = {"HP", "Atk", "Def", "Spe", "SpA", "SpD"};

const char* species_name(hoenn::Species s) { return hoenn::display::SPECIES_NAMES[size_t(s)].data(); }

birch::World world(const hoenn::helpers::Pokemon& p) { return {p.nature, p.ability, p.item}; }

uint16_t at(const hoenn::Stats& s, StatId i) { return (&s.hp)[size_t(i)]; }

// The stat values the world's t sets allow, as [min, max]; {0, 0} if none.
std::pair<uint16_t, uint16_t> range(const FineStats& f, const birch::World& w, StatId s) {
  const birch::Projection p = f.project(w);
  const birch::TSet& t = p.t[size_t(s)];
  if (t.empty()) return {0, 0};
  const birch::Effect e = birch::effect(w.nature, s);
  return {birch::stat_value(f.species, s, e, t.min(), f.level), birch::stat_value(f.species, s, e, t.max(), f.level)};
}

hoenn::Stats stats_of(hoenn::Species sp, hoenn::Nature n, const birch::Spread& s, uint8_t level) {
  const hoenn::Stats iv{s.iv[0], s.iv[1], s.iv[2], s.iv[3], s.iv[4], s.iv[5]};
  const hoenn::Stats ev{s.ev[0], s.ev[1], s.ev[2], s.ev[3], s.ev[4], s.ev[5]};
  return calc_stats(sp, n, iv, ev, level);
}

void print_row(const char* label, const uint8_t (&v)[6]) {
  std::printf("    %-14s", label);
  for (const uint8_t x : v) std::printf(" %4u", x);
  std::printf("\n");
}

void report(const hoenn::helpers::Pokemon& truth, const FineStats& f, const std::array<uint32_t, 2>& fed,
            uint64_t samples, std::mt19937_64& rng) {
  const FineStats untouched(truth.species, truth.level, birch::Format::OU);
  const birch::World w = world(truth);
  const hoenn::Stats real = calc_stats(truth.species, truth.nature, truth.ivs, truth.evs, truth.level);

  std::printf("\n%s (L%u) @ %s, %s, %s; hits fed: %u Atk, %u SpA\n", species_name(truth.species), truth.level,
              hoenn::display::ITEM_NAMES[uint8_t(truth.item)].data(), hoenn::display::ABILITY_NAMES[uint8_t(truth.ability)].data(),
              NATURE_NAMES[uint8_t(truth.nature)], fed[0], fed[1]);
  std::printf("    %-14s", "");
  for (const char* s : STAT_NAMES) std::printf(" %4s", s);
  std::printf("\n");
  const uint16_t* ivs = &truth.ivs.hp;
  const uint16_t* evs = &truth.evs.hp;
  uint8_t iv[6], ev[6], t[6];
  for (size_t i = 0; i < 6; ++i) {
    iv[i] = uint8_t(ivs[i]);
    ev[i] = uint8_t(evs[i]);
    t[i] = uint8_t(ivs[i] + evs[i] / 4);
  }
  print_row("IV", iv);
  print_row("EV", ev);
  print_row("t", t);

  // Per stat, under the true world: the real value, the range left, the
  // range untouched.
  std::printf("  under the true nature, ability and item:\n");
  std::printf("    %-5s %5s %13s %13s %8s %8s\n", "stat", "real", "range now", "range before", "t now", "t before");
  const birch::Projection now = f.project(w), before = untouched.project(w);
  for (const StatId s : birch::STAT_IDS) {
    const auto [lo, hi] = range(f, w, s);
    const auto [lo0, hi0] = range(untouched, w, s);
    std::printf("    %-5s %5u %6u-%-6u %6u-%-6u %8u %8u%s\n", STAT_NAMES[size_t(s)], at(real, s), lo, hi, lo0, hi0,
                now.t[size_t(s)].count(), before.t[size_t(s)].count(), at(real, s) < lo || at(real, s) > hi ? "  OUTSIDE" : "");
  }
  const uint64_t c = f.count(w), c0 = untouched.count(w);
  std::printf("    t vectors: %.3g of %.3g (%.2f%%)\n", double(c), double(c0), 100.0 * double(c) / double(c0));

  // What the stats rule out among the worlds the format allows.
  const birch::ItemObs items(truth.species, birch::Format::OU, birch::Assumptions::None);
  const birch::AbilityObs abilities(truth.species, birch::Format::OU, birch::Assumptions::None);
  long double total = 0, total0 = 0;
  std::vector<std::string> out_items, out_abilities, out_natures;
  bool nature_ok[hoenn::NATURES] = {}, ability_ok[hoenn::ABILITIES] = {}, item_ok[hoenn::ITEMS] = {};
  // Worlds with the same six keys count alike.
  std::map<std::array<birch::StatKey, 6>, std::pair<uint64_t, uint64_t>> counted;
  for (uint8_t n = 0; n < hoenn::NATURES; ++n)
    for (uint8_t a = 0; a < hoenn::ABILITIES; ++a) {
      if (!abilities[hoenn::Ability(a)]) continue;
      for (uint8_t i = 0; i < hoenn::ITEMS; ++i) {
        if (!items[hoenn::Item(i)]) continue;
        const birch::World x{hoenn::Nature(n), hoenn::Ability(a), hoenn::Item(i)};
        const auto [it, fresh] = counted.try_emplace(f.keys(x));
        if (fresh) it->second = {f.count(x), untouched.count(x)};
        const uint64_t k = it->second.first;
        total += k;
        total0 += it->second.second;
        if (k) nature_ok[n] = ability_ok[a] = item_ok[i] = true;
      }
    }
  for (uint8_t n = 0; n < hoenn::NATURES; ++n)
    if (!nature_ok[n]) out_natures.push_back(NATURE_NAMES[n]);
  for (uint8_t a = 0; a < hoenn::ABILITIES; ++a)
    if (abilities[hoenn::Ability(a)] && !ability_ok[a]) out_abilities.emplace_back(hoenn::display::ABILITY_NAMES[a]);
  for (uint8_t i = 0; i < hoenn::ITEMS; ++i)
    if (items[hoenn::Item(i)] && !item_ok[i]) out_items.emplace_back(hoenn::display::ITEM_NAMES[i]);
  const auto list = [](const char* what, const std::vector<std::string>& v) {
    std::printf("  %s ruled out (%zu):", what, v.size());
    for (const std::string& s : v) std::printf(" %s", s.c_str());
    std::printf("\n");
  };
  list("natures", out_natures);
  list("abilities", out_abilities);
  list("items", out_items);
  std::printf("  t vectors over every world: %.3Lg of %.3Lg (%.2Lf%%)\n", total, total0, 100 * total / total0);
  if (!nature_ok[uint8_t(truth.nature)] || !ability_ok[uint8_t(truth.ability)] || !item_ok[uint8_t(truth.item)] || c == 0)
    std::printf("  FAIL: the true world is ruled out\n");

  // Spreads sampled under the true world.
  if (samples == 0 || c == 0) return;
  const struct {
    const char* name;
    birch::IvPrior ivs;
    birch::BudgetWeight budget;
  } priors[] = {{"uniform", birch::IvPrior::any(), birch::BudgetWeight::at_most(birch::BUDGET)},
                {"IV 31, full budget", birch::IvPrior::fixed({31, 31, 31, 31, 31, 31}), birch::BudgetWeight::exact(birch::BUDGET)}};
  for (const auto& p : priors) {
    const birch::SpreadSampler sampler(f, w, p.ivs, p.budget);
    if (sampler.total() == 0) {
      std::printf("  sampled (%s): none fit\n", p.name);
      continue;
    }
    std::printf("  sampled (%s): EVs, then stats\n", p.name);
    for (uint64_t i = 0; i < samples; ++i) {
      const std::optional<birch::Spread> s = sampler.sample(rng);
      if (!s) continue;
      const hoenn::Stats st = stats_of(truth.species, truth.nature, *s, truth.level);
      std::printf("    EV");
      for (const uint8_t e : s->ev) std::printf(" %3u", e);
      std::printf("   IV");
      for (const uint8_t v : s->iv) std::printf(" %2u", v);
      std::printf("   stats");
      for (const StatId x : birch::STAT_IDS) std::printf(" %3u", at(st, x));
      std::printf("\n");
    }
  }
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, uint64_t samples, std::mt19937_64& rng) {
  hoenn::harness::Game g(t1, t2, seed);
  std::map<hoenn::Species, FineStats> stats;
  std::map<hoenn::Species, const hoenn::helpers::Pokemon*> truth;
  std::map<hoenn::Species, std::array<uint32_t, 2>> fed;
  for (const hoenn::helpers::Pokemon& p : t2) {
    stats.emplace(p.species, FineStats(p.species, p.level, birch::Format::OU));
    truth[p.species] = &p;
  }
  std::printf("P1:");
  for (const hoenn::helpers::Pokemon& p : t1) std::printf(" %s", species_name(p.species));
  std::printf("\nP2 (the foe):");
  for (const hoenn::helpers::Pokemon& p : t2) std::printf(" %s", species_name(p.species));
  std::printf("\n\nthe foe's hits fed (true key's t left after):\n");

  // A move if any is legal, else anything.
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
  uint64_t failures = 0;
  while (!result.over()) {
    const hoenn::Battle& battle = g.battle;
    const uint8_t n1 = hoenn::choices(battle, hoenn::Player::P1, result.p1(), c1);
    const uint8_t n2 = choices(battle, hoenn::Player::P2, result.p2(), c2);
    const hoenn::Choice x = pick(c1, n1), y = pick(c2, n2);
    result = g.step(x, y, lines);

    const hoenn::harness::Move_ m = rolled(g, hoenn::Player::P2, lines);
    if (m.fate != hoenn::harness::Fed || m.hits.empty()) continue;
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
      FineStats& f = stats.at(species);
      f.as_attacker(b, hoenn::Player::P2, m.move, r.crit, damage, capped, item_known, 0, 15, ability_known);
      fed[species][physical ? 0 : 1]++;
      const birch::TSet set = f.set(birch::key(s, world(tr), species));
      const uint8_t t = s == StatId::Atk ? uint8_t(tr.ivs.atk + tr.evs.atk / 4) : uint8_t(tr.ivs.spa + tr.evs.spa / 4);
      std::printf("  turn %3u %-12s %-14s %3u dmg%s%s  %s t: %2u in [%u, %u]%s\n", b.turn, species_name(species),
                  hoenn::display::MOVE_NAMES[size_t(m.move)].data(), damage, r.crit ? " crit" : "", capped ? " capped" : "",
                  STAT_NAMES[size_t(s)], set.count(), set.empty() ? 0 : set.min(), set.empty() ? 0 : set.max(),
                  set.contains(t) ? "" : "  FAIL: true t ruled out");
      failures += !set.contains(t);
      if (capped) break;
    }
  }
  std::printf("\n%s wins after %u turns\n", result.type() == hoenn::Result::Win ? "P1" : result.type() == hoenn::Result::Lose ? "P2" : "nobody",
              g.battle.turn);
  for (const hoenn::helpers::Pokemon& p : t2) report(p, stats.at(p.species), fed[p.species], samples, rng);
  if (failures) std::printf("\n%llu FAILURES\n", (unsigned long long)failures);
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1;
  const uint64_t samples = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 3;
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
  const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
  const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
  play(t1, t2, rng() >> 1, samples, rng);
}
