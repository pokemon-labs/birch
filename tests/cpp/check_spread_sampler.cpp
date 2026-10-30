// The spread sampler (model/spread_sampler.hpp) against brute force:
//   - sparse sets, IV weights and budget weights: total() against the
//     enumerated sum, every sample in the support, and the sample
//     frequencies against the enumerated weights (chi-square);
//   - dense sets and grids with every IV 31: total() under at_most(127)
//     against FineStats::count on the t ≥ 31 part;
//   - closed forms on full sets (any IV; exact totals);
//   - every sample of dense cases inside the model, and the soft prior's
//     full budget when one exists.
#include "model/spread_sampler.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

using hoenn::Nature;
using hoenn::Species;

static std::mt19937_64 rng(2);

static birch::TSet random_bits(double p) {
  birch::TSet s;
  std::bernoulli_distribution keep(p);
  for (uint8_t t = 0; t < birch::TSet::N; ++t)
    if (keep(rng)) s.add(t);
  return s;
}
static birch::TSet random_range() {
  int a = int(rng() % birch::TSet::N), b = int(rng() % birch::TSet::N);
  if (a > b) std::swap(a, b);
  return birch::TSet::range(a, b);
}
static birch::Grid random_grid(double p) {
  birch::Grid g;
  for (birch::TSet& r : g.rows) r = random_bits(p);
  return g;
}
static birch::World random_world() {
  using hoenn::Ability;
  using hoenn::Item;
  static const Ability abilities[] = {Ability::None, Ability::HugePower, Ability::ThickFat, Ability::SwiftSwim};
  static const Item items[] = {Item::None, Item::Leftovers, Item::ChoiceBand, Item::MachoBrace};
  return {Nature(rng() % hoenn::NATURES), abilities[rng() % 4], items[rng() % 4]};
}
static birch::BudgetWeight random_budget() {
  switch (rng() % 4) {
  case 0: return birch::BudgetWeight::exact(int(rng() % (birch::BUDGET + 1)));
  case 1: return birch::BudgetWeight::at_most(int(rng() % (birch::BUDGET + 1)));
  case 2: return birch::BudgetWeight::soft(birch::Real(0.05 + 0.95 * double(rng() % 1000) / 1000));
  default: {
    birch::BudgetWeight b;
    for (birch::Real& x : b.g) x = rng() % 3 ? birch::Real(rng() % 5) : 0;
    return b;
  }
  }
}

// A spread as a map key.
using Key = std::array<uint8_t, 12>;
static Key key_of(const birch::Spread& s) {
  Key k;
  for (int i = 0; i < 6; ++i) k[i] = s.iv[i], k[6 + i] = s.ev[i];
  return k;
}

// Every spread of the model and its weight under the prior.
static std::map<Key, birch::Real> enumerate(const birch::FineStats& f, const birch::World& w, const birch::IvPrior& prior, const birch::BudgetWeight& b) {
  const auto k = f.keys(w);
  birch::TSet s[6];
  for (const birch::StatId st : birch::STAT_IDS) s[size_t(st)] = f.set(k[size_t(st)]);
  const birch::Grid gd = f.grid(k[size_t(birch::StatId::Def)]), gs = f.grid(k[size_t(birch::StatId::SpD)]);
  std::map<Key, birch::Real> out;
  struct Opt { uint8_t iv, p, t; birch::Real w; };
  for (const birch::IvPrior::Term& term : prior.terms) {
    std::vector<Opt> o[6];
    for (int i = 0; i < 6; ++i)
      s[i].each([&](uint8_t t) {
        for (int iv = 0; iv <= birch::IV_MAX; ++iv) {
          const int p = t - iv;
          if (p < 0 || p > birch::MAX_COST || term.ivs.w[i][iv] == 0) continue;
          o[i].push_back({uint8_t(iv), uint8_t(p), t, term.ivs.w[i][iv]});
        }
      });
    for (const Opt& a : o[0]) for (const Opt& c : o[2]) {
      if (!gd.rows[a.t].contains(c.t)) continue;
      for (const Opt& e : o[5]) {
        if (!gs.rows[a.t].contains(e.t)) continue;
        for (const Opt& bb : o[1]) for (const Opt& d : o[3]) for (const Opt& x : o[4]) {
          const int total = a.p + bb.p + c.p + d.p + x.p + e.p;
          if (total > birch::BUDGET) continue;
          const birch::Real wt = term.weight * a.w * bb.w * c.w * d.w * x.w * e.w * b.g[size_t(total)];
          if (wt == 0) continue;
          const Opt* opts[6] = {&a, &bb, &c, &d, &x, &e};
          birch::Spread sp;
          for (int i = 0; i < 6; ++i) sp.iv[i] = opts[i]->iv, sp.ev[i] = uint8_t(4 * opts[i]->p);
          out[key_of(sp)] += wt;
        }
      }
    }
  }
  return out;
}

static bool close(birch::Real a, birch::Real b) { return std::fabs(double(a - b)) <= 1e-9 * std::fmax(1.0, std::fabs(double(b))); }

// Sparse: few t per stat, few IVs per stat, 1-3 terms.
static int check_sparse(int cases) {
  int fails = 0, nonempty = 0, chi_cases = 0;
  for (int n = 0; n < cases; ++n) {
    birch::FineStats f(Species::Snorlax, 100);
    const birch::World w = random_world();
    const auto k = f.keys(w);
    birch::IvPrior prior;
    const int nterms = 1 + int(rng() % 3);
    for (int j = 0; j < nterms; ++j) {
      birch::IvWeights iw;
      for (auto& st : iw.w)
        for (int m = 1 + int(rng() % 2); m > 0; --m) st[rng() % (birch::IV_MAX + 1)] = birch::Real(1 + rng() % 4);
      prior.terms.push_back({iw, birch::Real(1 + rng() % 3)});
    }
    // t near the first term's IVs so the points fit.
    for (int i = 0; i < 6; ++i) {
      birch::TSet s;
      for (int m = 1 + int(rng() % 3); m > 0; --m) {
        const auto& st = prior.terms[rng() % prior.terms.size()].ivs.w[i];
        int iv = 0;
        for (int tries = 0; tries < 100 && st[size_t(iv)] == 0; ++tries) iv = int(rng() % (birch::IV_MAX + 1));
        s.add(uint8_t(iv + rng() % (birch::MAX_COST + 1)));
      }
      if (rng() % 8) f.narrow(k[size_t(i)], s);
    }
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::Def)], random_grid(0.6));
    if (rng() % 2) f.narrow(k[size_t(birch::StatId::SpD)], random_grid(0.6));
    // Sets left at every t make enumeration too large: cap them.
    for (int i = 0; i < 6; ++i)
      if (f.set(k[size_t(i)]).count() > 3) f.narrow(k[size_t(i)], birch::TSet::range(40, 42));
    const birch::BudgetWeight b = random_budget();

    const auto want = enumerate(f, w, prior, b);
    birch::Real want_total = 0;
    for (const auto& [key, wt] : want) want_total += wt;
    const birch::SpreadSampler sampler(f, w, prior, b);
    if (!close(sampler.total(), want_total)) {
      if (fails++ < 10)
        std::printf("sparse case %d: total %.12Lg want %.12Lg\n", n, sampler.total(), want_total);
      continue;
    }
    if (want.empty()) {
      if (sampler.sample(rng)) {
        if (fails++ < 10) std::printf("sparse case %d: sampled with no support\n", n);
      }
      continue;
    }
    ++nonempty;
    const bool chi = want.size() <= 30;
    const int draws = chi ? 4000 : 200;
    std::map<Key, int> seen;
    for (int d = 0; d < draws; ++d) {
      const auto sp = sampler.sample(rng);
      if (!sp || !want.count(key_of(*sp))) {
        if (fails++ < 10) std::printf("sparse case %d: sample outside the support\n", n);
        break;
      }
      ++seen[key_of(*sp)];
    }
    if (!chi) continue;
    ++chi_cases;
    double x2 = 0;
    for (const auto& [key, wt] : want) {
      const double e = draws * double(wt / want_total);
      const double o = seen.count(key) ? seen[key] : 0;
      x2 += (o - e) * (o - e) / e;
    }
    const double df = double(want.size()) - 1;
    if (x2 > df + 8 * std::sqrt(2 * df) + 10 && fails++ < 10)
      std::printf("sparse case %d: chi-square %.1f on %.0f df\n", n, x2, df);
  }
  std::printf("sparse: %d cases, %d nonempty, %d chi-square, %d failures\n", cases, nonempty, chi_cases, fails);
  return fails;
}

// Is the spread inside f's world?
static bool inside(const birch::FineStats& f, const birch::World& w, const birch::Spread& sp) {
  const auto k = f.keys(w);
  int total = 0;
  uint8_t t[6];
  for (int i = 0; i < 6; ++i) {
    if (sp.iv[i] > birch::IV_MAX || sp.ev[i] % 4 || sp.ev[i] / 4 > birch::MAX_COST) return false;
    t[i] = uint8_t(sp.iv[i] + sp.ev[i] / 4);
    total += sp.ev[i] / 4;
    if (!f.set(k[size_t(i)]).contains(t[i])) return false;
  }
  return total <= birch::BUDGET && f.grid(k[size_t(birch::StatId::Def)]).rows[t[0]].contains(t[2]) &&
         f.grid(k[size_t(birch::StatId::SpD)]).rows[t[0]].contains(t[5]);
}

static int check_dense(int cases) {
  int fails = 0;
  const std::array<uint8_t, 6> max_ivs = {31, 31, 31, 31, 31, 31};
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

    // IVs 31: points = t − 31 = cost(t), so the spreads are the t vectors
    // with every t ≥ 31.
    birch::FineStats g = f;
    for (const birch::StatKey& key : k) g.narrow(key, birch::TSet::range(birch::T_FREE, birch::T_MAX));
    const birch::Real got = birch::SpreadSampler(f, w, birch::IvPrior::fixed(max_ivs), birch::BudgetWeight::at_most(birch::BUDGET)).total();
    const uint64_t want = g.count(w);
    if (!close(got, birch::Real(want)) && fails++ < 10)
      std::printf("dense case %d: total %.12Lg want %llu\n", n, got, (unsigned long long)want);

    // Samples under the soft prior and any IV stay inside the model.
    const birch::SpreadSampler soft(f, w, birch::IvPrior::any(), birch::BudgetWeight::soft(0.5));
    if ((soft.total() > 0) != f.feasible(w) && fails++ < 10)
      std::printf("dense case %d: total %.6Lg, feasible %d\n", n, soft.total(), int(f.feasible(w)));
    for (int d = 0; d < 200 && soft.total() > 0; ++d) {
      const auto sp = soft.sample(rng);
      if ((!sp || !inside(f, w, *sp)) && fails++ < 10) std::printf("dense case %d: sample outside the model\n", n);
    }

    // A tiny λ spends the full budget whenever it can.
    const bool full = birch::SpreadSampler(f, w, birch::IvPrior::any(), birch::BudgetWeight::exact(birch::BUDGET)).total() > 0;
    const birch::SpreadSampler tight(f, w, birch::IvPrior::any(), birch::BudgetWeight::soft(1e-30L));
    for (int d = 0; d < 50 && full; ++d) {
      const auto sp = tight.sample(rng);
      int spent = 0;
      for (int i = 0; i < 6; ++i) spent += sp->ev[i] / 4;
      if (spent != birch::BUDGET && fails++ < 10) std::printf("dense case %d: soft(1e-30) spent %d\n", n, spent);
    }
  }
  std::printf("dense: %d cases, %d failures\n", cases, fails);
  return fails;
}

// Full sets: closed forms.
static int check_full() {
  int fails = 0;
  const birch::FineStats f(Species::Snorlax, 100);
  // ways[c]: point vectors (each 0-63) summing to c.
  std::array<uint64_t, 6 * birch::MAX_COST + 1> ways{};
  ways[0] = 1;
  for (int i = 0; i < 6; ++i) {
    std::array<uint64_t, 6 * birch::MAX_COST + 1> next{};
    for (int c = 0; c <= 6 * birch::MAX_COST; ++c)
      for (int p = 0; p <= birch::MAX_COST && c + p <= 6 * birch::MAX_COST; ++p) next[size_t(c + p)] += ways[size_t(c)];
    ways = next;
  }
  uint64_t below = 0;
  for (int c = 0; c <= birch::BUDGET; ++c) below += ways[size_t(c)];
  const birch::Real any_want = birch::Real(below) * std::pow(32.0L, 6);
  const birch::Real any_got = birch::SpreadSampler(f, birch::World{}, birch::IvPrior::any(), birch::BudgetWeight::at_most(birch::BUDGET)).total();
  if (!close(any_got, any_want)) ++fails, std::printf("full, any IV: %.12Lg want %.12Lg\n", any_got, any_want);
  for (const int total : {0, 1, 63, 126, 127}) {
    const birch::Real got = birch::SpreadSampler(f, birch::World{}, birch::IvPrior::fixed({31, 0, 31, 31, 31, 31}), birch::BudgetWeight::exact(total)).total();
    if (!close(got, birch::Real(ways[size_t(total)])))
      ++fails, std::printf("full, exact %d: %.12Lg want %llu\n", total, got, (unsigned long long)ways[size_t(total)]);
  }
  // A two-term mixture is the weighted sum of its terms.
  birch::IvPrior mix{{{birch::IvWeights::fixed({31, 31, 31, 31, 31, 31}), 2}, {birch::IvWeights::any(), 0.25L}}};
  const birch::BudgetWeight b = birch::BudgetWeight::soft(0.3L);
  const birch::Real m = birch::SpreadSampler(f, birch::World{}, mix, b).total();
  const birch::Real a = birch::SpreadSampler(f, birch::World{}, birch::IvPrior::fixed({31, 31, 31, 31, 31, 31}), b).total();
  const birch::Real c = birch::SpreadSampler(f, birch::World{}, birch::IvPrior::any(), b).total();
  if (!close(m, 2 * a + 0.25L * c)) ++fails, std::printf("full, mixture: %.12Lg want %.12Lg\n", m, 2 * a + 0.25L * c);

  // Timing on full sets.
  const auto t0 = std::chrono::steady_clock::now();
  const birch::SpreadSampler s(f, birch::World{}, birch::IvPrior::any(), birch::BudgetWeight::soft(0.5L));
  const auto t1 = std::chrono::steady_clock::now();
  for (int d = 0; d < 1000; ++d) (void)s.sample(rng);
  const auto t2 = std::chrono::steady_clock::now();
  const birch::SpreadSampler sf(f, birch::World{}, birch::IvPrior::fixed({31, 31, 31, 31, 31, 31}), birch::BudgetWeight::exact(birch::BUDGET));
  const auto t3 = std::chrono::steady_clock::now();
  using us = std::chrono::duration<double, std::micro>;
  std::printf("full: %d failures; build %.0f us (any IV), %.0f us (fixed IVs), sample %.1f us\n", fails,
              us(t1 - t0).count(), us(t3 - t2).count(), us(t2 - t1).count() / 1000);
  return fails;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int fails = check_full();
  fails += check_sparse(1000);
  fails += check_dense(200);
  std::printf(fails ? "FAIL\n" : "ok\n");
  return fails != 0;
}
