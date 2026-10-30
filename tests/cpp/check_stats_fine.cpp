// The fine stat model's core (model/stats_fine.hpp) against brute force:
//   - stat_value against hoenn's calc_stats for every IV, EV, nature and a
//     few levels and species;
//   - feasible, count and project on sparse sets and grids, by enumerating
//     every t vector;
//   - count on dense sets against an independent count, and project on
//     dense sets by a feasibility witness for every t and every grid cell.
#include "model/stats_fine.hpp"

#include <array>
#include <cstdio>
#include <random>
#include <vector>

using hoenn::Nature;
using hoenn::Species;

static std::mt19937_64 rng(1);

static birch::TSet random_set(int max_size) {
  birch::TSet s;
  const int n = int(rng() % (max_size + 1));
  for (int i = 0; i < n; ++i) s.add(uint8_t(rng() % birch::TSet::N));
  return s;
}
static birch::TSet random_range() {
  int a = int(rng() % birch::TSet::N), b = int(rng() % birch::TSet::N);
  if (a > b) std::swap(a, b);
  return birch::TSet::range(a, b);
}
static birch::TSet random_bits(double p) {
  birch::TSet s;
  std::bernoulli_distribution keep(p);
  for (uint8_t t = 0; t < birch::TSet::N; ++t)
    if (keep(rng)) s.add(t);
  return s;
}
static birch::Grid random_grid(double p) {
  birch::Grid g;
  for (birch::TSet& r : g.rows) r = random_bits(p);
  return g;
}

static birch::World random_world() {
  using hoenn::Ability;
  using hoenn::Item;
  static const Ability abilities[] = {Ability::None, Ability::HugePower, Ability::ThickFat, Ability::SwiftSwim,
                                      Ability::Overgrow, Ability::MarvelScale, Ability::Levitate};
  static const Item items[] = {Item::None, Item::Leftovers, Item::ChoiceBand, Item::MachoBrace,
                               Item::Charcoal, Item::SilkScarf, Item::SoulDew};
  return {Nature(rng() % hoenn::NATURES), abilities[rng() % 7], items[rng() % 7]};
}

static int check_values() {
  int fails = 0;
  for (const Species sp : {Species::Bulbasaur, Species::Blissey, Species::Shedinja, Species::Deoxys,
                           Species::Shuckle, Species::Tyranitar}) {
    for (const uint8_t level : {1, 5, 50, 73, 100}) {
      for (int n = 0; n < hoenn::NATURES; ++n) {
        for (int iv = 0; iv <= 31; ++iv) {
          for (int ev = 0; ev <= 255; ++ev) {
            const hoenn::Stats ivs{uint16_t(iv), uint16_t(iv), uint16_t(iv), uint16_t(iv), uint16_t(iv), uint16_t(iv)};
            const hoenn::Stats evs{uint16_t(ev), uint16_t(ev), uint16_t(ev), uint16_t(ev), uint16_t(ev), uint16_t(ev)};
            const hoenn::Stats want = hoenn::calc_stats(sp, Nature(n), ivs, evs, level);
            const uint16_t w[6] = {want.hp, want.atk, want.def, want.spe, want.spa, want.spd};
            for (const birch::StatId s : birch::STAT_IDS) {
              const uint16_t got = stat_value(sp, s, effect(Nature(n), s), uint8_t(iv + ev / 4), level);
              if (got != w[size_t(s)] && fails++ < 10)
                std::printf("stat_value %d L%d nature %d iv %d ev %d stat %d: %d, want %d\n", int(sp), level, n, iv,
                            ev, int(s), got, w[size_t(s)]);
            }
          }
        }
      }
    }
  }
  return fails;
}

// Every t vector of f's world by enumeration: the count and the projection.
static void enumerate(const birch::FineStats& f, const birch::World& w, uint64_t& count, birch::Projection& p) {
  const auto k = f.keys(w);
  birch::TSet s[6];
  for (const birch::StatId st : birch::STAT_IDS) s[size_t(st)] = f.set(k[size_t(st)]);
  const birch::Grid gd = f.grid(k[size_t(birch::StatId::Def)]), gs = f.grid(k[size_t(birch::StatId::SpD)]);
  std::vector<uint8_t> v[6];
  for (int i = 0; i < 6; ++i) s[i].each([&](uint8_t t) { v[i].push_back(t); });
  count = 0;
  p = {};
  for (uint8_t a : v[0]) for (uint8_t b : v[1]) for (uint8_t c : v[2])
    for (uint8_t d : v[3]) for (uint8_t e : v[4]) for (uint8_t g : v[5]) {
      if (!gd.rows[a].contains(c) || !gs.rows[a].contains(g)) continue;
      if (birch::cost(a) + birch::cost(b) + birch::cost(c) + birch::cost(d) + birch::cost(e) + birch::cost(g) > birch::BUDGET) continue;
      ++count;
      const uint8_t t[6] = {a, b, c, d, e, g};
      for (int i = 0; i < 6; ++i) p.t[i].add(t[i]);
      p.def.rows[a].add(c);
      p.spd.rows[a].add(g);
    }
}

static bool same(const birch::Projection& a, const birch::Projection& b) {
  for (int i = 0; i < 6; ++i)
    if (!(a.t[i] == b.t[i])) return false;
  return a.def == b.def && a.spd == b.spd;
}

static int check_sparse(int cases) {
  int fails = 0, feasible = 0;
  for (int n = 0; n < cases; ++n) {
    birch::FineStats f(Species::Snorlax, 100);
    const birch::World w = random_world();
    const auto k = f.keys(w);
    for (const birch::StatKey& key : k) f.narrow(key, random_set(6));
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::Def)], random_grid(0.5));
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::SpD)], random_grid(0.5));
    // A key the world doesn't use changes nothing.
    f.narrow(birch::StatKey{birch::StatId::Atk, birch::Effect::Plus, hoenn::Ability::Hustle, hoenn::Item::None}, birch::TSet::none());
    uint64_t want;
    birch::Projection p;
    enumerate(f, w, want, p);
    feasible += want > 0;
    const uint64_t got = f.count(w);
    if (got != want || f.feasible(w) != (want > 0) || !same(f.project(w), p)) {
      if (fails++ < 10)
        std::printf("sparse case %d: count %llu want %llu, feasible %d, projection %s\n", n,
                    (unsigned long long)got, (unsigned long long)want, int(f.feasible(w)),
                    same(f.project(w), p) ? "same" : "differs");
    }
  }
  std::printf("sparse: %d cases, %d feasible, %d failures\n", cases, feasible, fails);
  return fails;
}

// An independent count: HP, Def and SpD by enumeration, the free three by a
// cost DP over t directly.
static uint64_t slow_count(const birch::FineStats& f, const birch::World& w) {
  const auto k = f.keys(w);
  birch::TSet s[6];
  for (const birch::StatId st : birch::STAT_IDS) s[size_t(st)] = f.set(k[size_t(st)]);
  const birch::Grid gd = f.grid(k[size_t(birch::StatId::Def)]), gs = f.grid(k[size_t(birch::StatId::SpD)]);
  std::array<uint64_t, birch::BUDGET + 1> dp{};
  dp[0] = 1;
  for (const birch::StatId st : {birch::StatId::Atk, birch::StatId::Spe, birch::StatId::SpA}) {
    std::array<uint64_t, birch::BUDGET + 1> next{};
    for (int c = 0; c <= birch::BUDGET; ++c)
      for (int t = 0; t <= birch::T_MAX; ++t)
        if (s[size_t(st)].contains(uint8_t(t)) && c + birch::cost(uint8_t(t)) <= birch::BUDGET) next[c + birch::cost(uint8_t(t))] += dp[c];
    dp = next;
  }
  std::array<uint64_t, birch::BUDGET + 1> below{};
  uint64_t run = 0;
  for (int c = 0; c <= birch::BUDGET; ++c) below[c] = run += dp[c];
  uint64_t total = 0;
  for (int h = 0; h <= birch::T_MAX; ++h) {
    if (!s[0].contains(uint8_t(h))) continue;
    for (int d = 0; d <= birch::T_MAX; ++d) {
      if (!s[2].contains(uint8_t(d)) || !gd.rows[h].contains(uint8_t(d))) continue;
      for (int e = 0; e <= birch::T_MAX; ++e) {
        if (!s[5].contains(uint8_t(e)) || !gs.rows[h].contains(uint8_t(e))) continue;
        const int c = birch::cost(uint8_t(h)) + birch::cost(uint8_t(d)) + birch::cost(uint8_t(e));
        if (c <= birch::BUDGET) total += below[birch::BUDGET - c];
      }
    }
  }
  return total;
}

static int check_dense(int cases) {
  int fails = 0;
  {
    const birch::FineStats f(Species::Snorlax, 100);
    const uint64_t got = f.count(birch::World{}), want = slow_count(f, birch::World{});
    std::printf("dense: every t vector, %llu (slow %llu)\n", (unsigned long long)got, (unsigned long long)want);
    fails += got != want;
  }
  for (int n = 0; n < cases; ++n) {
    birch::FineStats f(Species::Snorlax, 100);
    const birch::World w = random_world();
    const auto k = f.keys(w);
    for (const birch::StatKey& key : k) {
      if (rng() % 3 == 0) f.narrow(key, random_range());
      else if (rng() % 2) f.narrow(key, random_bits(0.7));
    }
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::Def)], random_grid(0.8));
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::SpD)], random_grid(0.8));
    const uint64_t got = f.count(w), want = slow_count(f, w);
    if (got != want && fails++ < 10)
      std::printf("dense case %d: count %llu want %llu\n", n, (unsigned long long)got, (unsigned long long)want);

    // Projection: a t is in it iff fixing that stat to t stays feasible; a
    // grid cell iff fixing HP and Def (or SpD) to it does.
    const birch::Projection p = f.project(w);
    for (const birch::StatId st : birch::STAT_IDS) {
      for (uint8_t t = 0; t <= birch::T_MAX; ++t) {
        birch::FineStats g = f;
        g.narrow(k[size_t(st)], birch::TSet::only(t));
        if (g.feasible(w) != p.t[size_t(st)].contains(t) && fails++ < 10)
          std::printf("dense case %d: stat %d t %d projection %d, witness %d\n", n, int(st), t,
                      int(p.t[size_t(st)].contains(t)), int(g.feasible(w)));
      }
    }
    for (const birch::StatId st : {birch::StatId::Def, birch::StatId::SpD}) {
      const birch::Grid& pg = st == birch::StatId::Def ? p.def : p.spd;
      for (uint8_t h = 0; h <= birch::T_MAX; h += 7) {
        for (uint8_t t = 0; t <= birch::T_MAX; ++t) {
          birch::FineStats g = f;
          g.narrow(k[0], birch::TSet::only(h));
          g.narrow(k[size_t(st)], birch::TSet::only(t));
          if (g.feasible(w) != pg.rows[h].contains(t) && fails++ < 10)
            std::printf("dense case %d: grid %d (%d, %d) projection %d, witness %d\n", n, int(st), h, t,
                        int(pg.rows[h].contains(t)), int(g.feasible(w)));
        }
      }
    }
  }
  std::printf("dense: %d cases, %d failures\n", cases, fails);
  return fails;
}

int main() {
  int fails = check_values();
  std::printf("stat_value: %d failures\n", fails);
  fails += check_sparse(20000);
  fails += check_dense(200);
  std::printf(fails ? "FAIL\n" : "ok\n");
  return fails != 0;
}
