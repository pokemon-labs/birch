// The spread sampler (CLAUDE.md, "IVs and spreads"): IVs and EVs for one
// world of a FineStats, drawn in proportion to a prior over the spreads the
// model allows. A spread is an IV (0-31) and EV points (0-63) per stat with
// t = IV + points in that stat's set, (HP, Def) and (HP, SpD) in the grids,
// and at most BUDGET points in all. Its weight is
//
//   Σ_k π_k · Π_s w_k,s(IV_s) · g(points spent),
//
// a mixture of per-stat IV weights (IvPrior) times a weight on the total
// (BudgetWeight). The prior only shapes the draw: the model's sets are never
// narrowed by it. Uniform means uniform over (IV, points) spreads, not over
// stat vectors; with the IVs fixed the two are the same. An EV is 4 · points.
//
// Weights are long doubles, so the soft default λ^(127 − c) stays nonzero
// down to small λ. Exact counting stays FineStats::count's.

#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <vector>

#include "model/stats_fine.hpp"

namespace birch {

inline constexpr uint8_t IV_MAX = 31;

using Real = long double;

// Per stat (StatId order), a weight for each IV 0-31.
struct IvWeights {
  std::array<std::array<Real, IV_MAX + 1>, 6> w{};

  static IvWeights any() {
    IvWeights x;
    for (auto& s : x.w) s.fill(1);
    return x;
  }
  // Only these IVs, StatId order.
  static IvWeights fixed(const std::array<uint8_t, 6>& iv) {
    IvWeights x;
    for (size_t s = 0; s < 6; ++s) {
      assert(iv[s] <= IV_MAX);
      x.w[s][iv[s]] = 1;
    }
    return x;
  }
};

// A mixture of IV weights.
struct IvPrior {
  struct Term {
    IvWeights ivs;
    Real weight = 1;
  };
  std::vector<Term> terms;

  static IvPrior any() { return {{{IvWeights::any(), 1}}}; }
  static IvPrior fixed(const std::array<uint8_t, 6>& iv) { return {{{IvWeights::fixed(iv), 1}}}; }
};

// g[c]: the weight of c points spent in all, 0-127.
struct BudgetWeight {
  std::array<Real, BUDGET + 1> g{};

  static BudgetWeight exact(int total) {
    BudgetWeight b;
    if (total >= 0 && total <= BUDGET) b.g[size_t(total)] = 1;
    return b;
  }
  static BudgetWeight at_most(int total) {
    BudgetWeight b;
    for (int c = 0; c <= total && c <= BUDGET; ++c) b.g[size_t(c)] = 1;
    return b;
  }
  // λ^(127 − c), 0 < λ ≤ 1: the full budget preferred, every total allowed.
  static BudgetWeight soft(Real lambda) {
    assert(lambda > 0 && lambda <= 1);
    BudgetWeight b;
    Real x = 1;
    for (int c = BUDGET; c >= 0; --c, x *= lambda) b.g[size_t(c)] = x;
    return b;
  }
};

// StatId order.
struct Spread {
  std::array<uint8_t, 6> iv{}, ev{};
};

// The tables for one world and prior; sample as often as wanted.
class SpreadSampler {
public:
  SpreadSampler(const FineStats& f, const World& w, const IvPrior& prior, const BudgetWeight& budget)
      : g(budget.g) {
    const std::array<StatKey, 6> k = f.keys(w);
    for (const StatId st : STAT_IDS) s[size_t(st)] = f.set(k[size_t(st)]);
    const Grid gd = f.grid(k[size_t(StatId::Def)]), gs = f.grid(k[size_t(StatId::SpD)]);
    for (int h = 0; h < TSet::N; ++h) {
      const bool hp = s[0].contains(uint8_t(h));
      def_row[h] = hp ? s[size_t(StatId::Def)] & gd.rows[h] : TSet::none();
      spd_row[h] = hp ? s[size_t(StatId::SpD)] & gs.rows[h] : TSet::none();
    }
    terms.reserve(prior.terms.size());
    for (const IvPrior::Term& p : prior.terms) {
      assert(p.weight >= 0);
      terms.push_back(build(p));
      sum += terms.back().weight;
    }
  }

  // The prior's total weight over every spread the model allows; 0 iff no
  // allowed spread has weight.
  Real total() const { return sum; }

  // A spread in proportion to its weight, or none if total() is 0.
  template <typename Rng> std::optional<Spread> sample(Rng& rng) const {
    if (!(sum > 0)) return std::nullopt;
    const Term& tm = terms[pick(rng, terms.size(), [&](size_t i) { return terms[i].weight; })];
    const IvWeights& w = tm.ivs;
    Spread out;
    // The split of the total between HP, Def and SpD (c2) and the free stats.
    const size_t c2 = pick(rng, BUDGET + 1, [&](size_t c) { return tm.coupled[c] * tm.free_g[c]; });
    const size_t c1 = pick(rng, BUDGET + 1 - c2, [&](size_t c) { return tm.free[2][c] * g[c + c2]; });

    // HP's t and points, then Def's and SpD's points, then their IVs.
    const auto& wh = w.w[0];
    // HP t = h with p points: IV h − p, the rest of c2 to Def and SpD.
    const auto hp = [&](size_t hh, size_t p) -> Real {
      return p <= hh && hh - p <= IV_MAX && p <= c2 && p <= MAX_COST ? wh[hh - p] * tm.pair[hh][c2 - p] : 0;
    };
    const size_t h = pick(rng, TSet::N, [&](size_t hh) -> Real {
      if (!s[0].contains(uint8_t(hh))) return 0;
      Real x = 0;
      for (size_t p = hh > IV_MAX ? hh - IV_MAX : 0; p <= hh && p <= MAX_COST; ++p) x += hp(hh, p);
      return x;
    });
    const size_t ph = pick(rng, MAX_COST + 1, [&](size_t p) { return hp(h, p); });
    const size_t r = c2 - ph;
    const auto& dh = tm.def[h];
    const auto& eh = tm.spd[h];
    const size_t pd = pick(rng, MAX_COST + 1, [&](size_t p) -> Real {
      return p <= r && r - p <= MAX_COST ? dh[p] * eh[r - p] : 0;
    });
    const size_t pe = r - pd;
    set_stat(out, StatId::HP, uint8_t(h - ph), uint8_t(ph));
    set_stat(out, StatId::Def, draw_iv(rng, w, StatId::Def, def_row[h], pd), uint8_t(pd));
    set_stat(out, StatId::SpD, draw_iv(rng, w, StatId::SpD, spd_row[h], pe), uint8_t(pe));

    // The free stats backwards through their convolutions: SpA, Spe, Atk.
    const auto& fa = tm.hist[0];
    const auto& fs = tm.hist[1];
    const auto& fp = tm.hist[2];
    const size_t pp = pick(rng, MAX_COST + 1, [&](size_t p) -> Real { return p <= c1 ? tm.free[1][c1 - p] * fp[p] : 0; });
    const size_t rest = c1 - pp;
    const size_t ps = pick(rng, MAX_COST + 1, [&](size_t p) -> Real {
      return p <= rest && rest - p <= MAX_COST ? fa[rest - p] * fs[p] : 0;
    });
    const size_t pa = rest - ps;
    set_stat(out, StatId::Atk, draw_iv(rng, w, StatId::Atk, s[size_t(StatId::Atk)], pa), uint8_t(pa));
    set_stat(out, StatId::Spe, draw_iv(rng, w, StatId::Spe, s[size_t(StatId::Spe)], ps), uint8_t(ps));
    set_stat(out, StatId::SpA, draw_iv(rng, w, StatId::SpA, s[size_t(StatId::SpA)], pp), uint8_t(pp));
    return out;
  }

private:
  using Hist = std::array<Real, MAX_COST + 1>;   // by one stat's points
  using Total = std::array<Real, BUDGET + 1>;    // by points spent, truncated

  struct Term {
    IvWeights ivs;
    Real weight = 0;                 // π · the term's total
    Hist hist[3];                    // Atk, Spe, SpA by points
    Total free[3];                   // Atk; Atk * Spe; Atk * Spe * SpA
    std::vector<Hist> def, spd;      // per HP t, Def's and SpD's points in the row
    std::vector<Total> pair;         // per HP t, def * spd
    Total coupled{};                 // HP, Def and SpD by points spent
    Total free_g{};                  // free_g[c2] = Σ_c1 free[2][c1] g[c1 + c2]
  };

  Total g;
  TSet s[6];
  TSet def_row[TSet::N], spd_row[TSet::N];
  std::vector<Term> terms;
  Real sum = 0;

  // The weight of each points value for a stat whose t must be in x.
  static Hist hist(const std::array<Real, IV_MAX + 1>& w, const TSet& x) {
    Hist out{};
    if (x.empty()) return out;
    for (size_t p = 0; p <= MAX_COST; ++p)
      for (size_t iv = 0; iv <= IV_MAX; ++iv)
        if (w[iv] != 0 && x.contains(uint8_t(p + iv))) out[p] += w[iv];
    return out;
  }
  template <size_t A, size_t B> static Total conv(const std::array<Real, A>& a, const std::array<Real, B>& b) {
    Total out{};
    for (size_t i = 0; i < A && i <= BUDGET; ++i)
      if (a[i] != 0)
        for (size_t j = 0; j < B && i + j <= BUDGET; ++j) out[i + j] += a[i] * b[j];
    return out;
  }

  Term build(const IvPrior::Term& p) const {
    Term tm;
    tm.ivs = p.ivs;
    const auto& w = p.ivs.w;
    tm.hist[0] = hist(w[size_t(StatId::Atk)], s[size_t(StatId::Atk)]);
    tm.hist[1] = hist(w[size_t(StatId::Spe)], s[size_t(StatId::Spe)]);
    tm.hist[2] = hist(w[size_t(StatId::SpA)], s[size_t(StatId::SpA)]);
    tm.free[0] = {};
    for (size_t c = 0; c <= MAX_COST; ++c) tm.free[0][c] = tm.hist[0][c];
    tm.free[1] = conv(tm.free[0], tm.hist[1]);
    tm.free[2] = conv(tm.free[1], tm.hist[2]);

    tm.def.assign(TSet::N, Hist{});
    tm.spd.assign(TSet::N, Hist{});
    tm.pair.assign(TSet::N, Total{});
    for (size_t h = 0; h < TSet::N; ++h) {
      if (def_row[h].empty() || spd_row[h].empty()) continue;
      tm.def[h] = hist(w[size_t(StatId::Def)], def_row[h]);
      tm.spd[h] = hist(w[size_t(StatId::SpD)], spd_row[h]);
      tm.pair[h] = conv(tm.def[h], tm.spd[h]);
      for (size_t ph = 0; ph <= h && ph <= MAX_COST; ++ph) {
        const size_t iv = h - ph;
        if (iv > IV_MAX || w[0][iv] == 0) continue;
        for (size_t c = 0; c + ph <= BUDGET; ++c) tm.coupled[c + ph] += w[0][iv] * tm.pair[h][c];
      }
    }
    Real z = 0;
    for (size_t c2 = 0; c2 <= BUDGET; ++c2) {
      Real x = 0;
      for (size_t c1 = 0; c1 + c2 <= BUDGET; ++c1) x += tm.free[2][c1] * g[c1 + c2];
      tm.free_g[c2] = x;
      z += tm.coupled[c2] * x;
    }
    tm.weight = p.weight * z;
    return tm;
  }

  // An index below n in proportion to weight(i); the total must be positive.
  template <typename Rng, typename F> static size_t pick(Rng& rng, size_t n, F weight) {
    Real total = 0;
    for (size_t i = 0; i < n; ++i) total += weight(i);
    assert(total > 0);
    Real u = total * Real(rng() >> 11) * 0x1p-53L;
    size_t last = 0;
    for (size_t i = 0; i < n; ++i) {
      const Real x = weight(i);
      if (x <= 0) continue;
      last = i;
      if (u < x) return i;
      u -= x;
    }
    return last; // rounding
  }

  // An IV for stat st with `points` points, its t in x.
  template <typename Rng>
  static uint8_t draw_iv(Rng& rng, const IvWeights& w, StatId st, const TSet& x, size_t points) {
    const auto& ws = w.w[size_t(st)];
    return uint8_t(pick(rng, IV_MAX + 1, [&](size_t iv) -> Real {
      return x.contains(uint8_t(points + iv)) ? ws[iv] : 0;
    }));
  }

  static void set_stat(Spread& out, StatId st, uint8_t iv, uint8_t points) {
    out.iv[size_t(st)] = iv;
    out.ev[size_t(st)] = uint8_t(4 * points);
  }
};

} // namespace birch
