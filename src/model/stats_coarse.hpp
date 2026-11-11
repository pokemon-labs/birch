// The coarse stat model (CLAUDE.md, "1-player models: coarse and fine"):
// per stat key, bounds on the computed stat values, never on t, IVs or EVs.
// Atk, SpA and Spe each have an interval of values; Def and SpD each have
// an interval on the product of max HP and that stat, which is what a
// percent drop reads. The keys are FineStats' (stats_fine.hpp's StatKey),
// from battle start; an empty interval rules its key out.
//
// The evidence rules take a DamageArgs (damage_args.hpp) with everything
// but the foe's side of it filled in from Bookkeeping and the request; each
// key writes in its stat, ability and item. Not exact: the bounds are the
// hull of what fits, not the set.
//
// as_attacker: the foe's hit took `damage` from us. Damage is monotone in
// the attacking stat, so the bound is the least stat whose max roll reaches
// it and the greatest whose min roll doesn't pass it, by bisection.
//
// as_defender: our hit took its shown HP from one percent to another.
// Damage doesn't depend on the defender's HP, so per max HP H the
// defending stats that fit are an interval (bisection again), and the
// product's new bound is the hull of H × that interval over every H.
//
// hp_lost, hp_left: max HP's bounds from an HP change whose size depends
// on no stat but max HP H (log_hp.hpp: Substitute's cost, fixed damage,
// Endeavor): per H, whether some HP in the before percent's bin goes to one
// in the after's; the bound is the hull of the H that fit. Each change
// alone, from its shown percents (no HP carried from one to the next).
//
// speed_order: the foe's Speed was at least (or at most) a value, from the
// orders the log shows (log_order.hpp); Speed is monotone in the stat, so
// by bisection again. Closed: a tie is either order.
//
// budget(rule): the shared EV budget across the stats, per world: each
// distinct tuple of keys a nature, ability and item give (the format's,
// under Assumptions::None). A rule (SpreadRule) bounds each IV below by
// `iv_floor` and the points spent in all below by `need` (and above by 127,
// stats_fine.hpp's BUDGET), so a stat at t costs from max(0, t - 31) to
// min(63, t - iv_floor) points, and t is at least iv_floor. Per world, a
// stat's t is capped by what the others' least costs leave of 127 and
// raised to what their greatest costs leave short of `need`. HP is shared
// by both products, so HP, Def and SpD are costed together per HP row, and
// the products are the hull over the rows that fit, which bounds max HP
// too (and max HP's bounds limit the rows). Each key takes the hull
// over its live worlds (empty if none), met with its bounds; repeated to a
// fixpoint (a product's floor can rise, raising the least costs).
//
// SpreadRule::none() (iv_floor 0, need 0) is format rules only: sound, and
// what CoarseTracker applies after each update's evidence. spent() (every
// EV spent) and max_ivs() (every EV spent, every IV 30 or 31, which a
// Hidden Power of power 70 allows) are assumptions: the stored bounds stay
// under none(), and under(rule) gives a copy narrowed by one, or nothing
// when no world fits it (the truth broke it). strongest(rule) steps down
// a level per Pokémon (max_ivs -> spent -> none) until one fits. A truth
// that breaks a rule but leaves some other world fitting is not detected
// (docs/spread_assumptions.md).

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "formats.hpp"
#include "model/damage_args.hpp"
#include "model/stats_fine.hpp"

namespace birch {

// [lo, hi], closed; empty when lo > hi.
template <typename T> struct Bounds {
  T lo = 1;
  T hi = 0;
  constexpr bool empty() const { return lo > hi; }
  constexpr bool contains(T x) const { return lo <= x && x <= hi; }
  constexpr T width() const { return empty() ? 0 : T(hi - lo); }
  constexpr Bounds& operator&=(const Bounds& o) {
    lo = std::max(lo, o.lo);
    hi = std::min(hi, o.hi);
    return *this;
  }
  constexpr bool operator==(const Bounds&) const = default;
};

// Whether the foe's `move` has the power and type its table gives (with
// what the log shows: Weather Ball's weather, Magnitude's number, Low
// Kick's species), so its hit on us is evidence. Out: the moves whose power
// or type the log hides (CLAUDE.md, "dmg()"'s gaps).
constexpr bool foe_power_known(hoenn::Move move) {
  using hoenn::Move;
  switch (move) {
  case Move::HiddenPower:
  case Move::Return:
  case Move::Frustration:
  case Move::Flail:
  case Move::Reversal:
  case Move::Eruption:
  case Move::WaterSpout:
  case Move::Present:
  case Move::BeatUp: return false;
  default: return true;
  }
}

// What a spread is assumed to be: each IV at least `iv_floor`, at least
// `need` EV points (EV / 4) spent in all.
struct SpreadRule {
  uint8_t iv_floor = 0;
  uint8_t need = 0;
  static constexpr SpreadRule none() { return {0, 0}; }
  static constexpr SpreadRule spent() { return {0, BUDGET}; }
  static constexpr SpreadRule max_ivs() { return {30, BUDGET}; }
  friend constexpr bool operator==(SpreadRule, SpreadRule) = default;
  // One level weaker: max_ivs -> spent -> none; none stays.
  constexpr SpreadRule weaker() const { return iv_floor ? spent() : none(); }
  constexpr const char* name() const { return iv_floor ? "max_ivs" : need ? "spent" : "none"; }
};

struct CoarseStats {
  hoenn::Species species = hoenn::Species::None;
  uint8_t level = 100;
  // Atk, SpA and Spe keys: the stat value.
  std::map<StatKey, Bounds<uint16_t>> values;
  // Def and SpD keys: max HP × the stat.
  std::map<StatKey, Bounds<uint32_t>> products;
  // Max HP (HP has the one key).
  Bounds<uint16_t> max_hp{};
  // Every world's keys: Atk, Def, SpA, SpD, Spe (HP has only Neutral).
  std::vector<std::array<StatKey, 5>> worlds;

  CoarseStats() = default;
  // Every key the format allows, each from no investment to full (t 0 to
  // 94) in its stat, and in HP too for the products.
  CoarseStats(hoenn::Species sp, uint8_t lv, Format format) : species(sp), level(lv) {
    assert(sp != hoenn::Species::None && uint16_t(sp) < hoenn::SPECIES);
    const Bounds<uint16_t> hp = range(StatId::HP, Effect::Neutral);
    max_hp = hp;
    for (const StatKey& k : all_keys(sp, format)) {
      if (k.stat == StatId::HP) continue;
      const Bounds<uint16_t> v = range(k.stat, k.effect);
      if (k.stat == StatId::Def || k.stat == StatId::SpD)
        products.emplace(k, Bounds<uint32_t>{uint32_t(hp.lo) * v.lo, uint32_t(hp.hi) * v.hi});
      else
        values.emplace(k, v);
    }
    const ItemObs items(sp, format, Assumptions::None);
    const AbilityObs abilities(sp, format, Assumptions::None);
    // The (ability, item) pairs as the stats fold them, then each nature.
    std::set<std::array<std::pair<hoenn::Ability, hoenn::Item>, 5>> folded;
    static constexpr StatId FIVE[5] = {StatId::Atk, StatId::Def, StatId::SpA, StatId::SpD, StatId::Spe};
    for (uint8_t a = 0; a < hoenn::ABILITIES; ++a) {
      if (!abilities[hoenn::Ability(a)]) continue;
      for (uint16_t i = 0; i < hoenn::ITEMS; ++i) {
        if (!items[hoenn::Item(i)]) continue;
        std::array<std::pair<hoenn::Ability, hoenn::Item>, 5> f;
        for (size_t j = 0; j < 5; ++j) {
          f[j] = {ability_class(FIVE[j], hoenn::Ability(a)), item_class(FIVE[j], hoenn::Item(i), sp)};
        }
        folded.insert(f);
      }
    }
    std::set<std::array<StatKey, 5>> ws;
    for (uint8_t n = 0; n < hoenn::NATURES; ++n) {
      for (const auto& f : folded) {
        std::array<StatKey, 5> w;
        for (size_t j = 0; j < 5; ++j) w[j] = {FIVE[j], effect(hoenn::Nature(n), FIVE[j]), f[j].first, f[j].second};
        ws.insert(w);
      }
    }
    worlds.assign(ws.begin(), ws.end());
    index_worlds();
  }

  // The budget under `rule` (the header's "budget"), to a fixpoint; false
  // when no world fits it (every bound is then empty).
  bool budget(SpreadRule rule = SpreadRule::none()) {
    bool live = true;
    while (budget_pass(rule, live)) {
    }
    return live;
  }

  // A copy narrowed by `rule`, or nothing when no world fits it.
  std::optional<CoarseStats> under(SpreadRule rule) const {
    CoarseStats c = *this;
    if (!c.budget(rule)) return std::nullopt;
    return c;
  }

  // A copy under the strongest level from `rule` down (max_ivs, spent,
  // none) that some world fits, and that level. Per Pokémon: one whose
  // spread breaks a level steps down alone. Bounds only narrow, so a level
  // that fails once fails for the rest of the game.
  std::pair<CoarseStats, SpreadRule> strongest(SpreadRule rule) const {
    for (;;) {
      if (std::optional<CoarseStats> c = under(rule)) return {std::move(*c), rule};
      if (rule == SpreadRule::none()) return {*this, rule}; // never: none() always fits
      rule = rule.weaker();
    }
  }

  // The stat's values from t 0 to 94 under `e`.
  Bounds<uint16_t> range(StatId s, Effect e) const {
    return {stat_value(species, s, e, 0, level), stat_value(species, s, e, T_MAX, level)};
  }

  // The foe's hit on us took `damage` HP. `args` is the hit as computed,
  // with the foe as the attacker: our side from the request (our def, its
  // stage, our ability, our item as item_class folds it for our Def or
  // SpD), the field from Bookkeeping, the weather as the field and our
  // ability leave it. Each Atk key (physical hit) or SpA key (special) gets
  // its stat, and its ability and item unless `ability_known` or
  // `item_known` (then args' are used for every key); a key's Cloud Nine or
  // Air Lock clears the weather. `capped`: the HP lost may be less than
  // the damage (a KO, Endure, Focus Band, a Substitute's HP). `pinch_unsure`:
  // its HP percent doesn't tell whether it's at a third or less, so both
  // ways are tried. Precondition: the hit wasn't an immunity.
  void as_attacker(DamageArgs args, uint16_t damage, bool capped = false, bool item_known = false,
                   bool ability_known = false, bool pinch_unsure = false) {
    if (!foe_power_known(args.move)) return;
    const StatId narrowed = args.physical() ? StatId::Atk : StatId::SpA;
    const hoenn::Weather weather = args.weather;
    for (auto& [k, b] : values) {
      if (k.stat != narrowed || b.empty()) continue;
      if (!ability_known) args.atk_ability = k.ability;
      if (!item_known) args.atk_item = k.item;
      args.weather = suppresses(args.atk_ability) ? hoenn::Weather::None : weather;
      Bounds<uint16_t> fit{};
      for (const bool pinch : {false, true}) {
        if (pinch_unsure) args.pinch = pinch;
        else if (pinch) break;
        const Bounds<uint16_t> f = attacker_fit(args, b, damage, capped);
        if (f.empty()) continue;
        fit = fit.empty() ? f : Bounds<uint16_t>{std::min(fit.lo, f.lo), std::max(fit.hi, f.hi)};
      }
      b &= fit;
    }
  }

  // Our hit on it took its shown HP from `percent_before` to
  // `percent_after`. `args` is the hit as computed, with us as the
  // attacker: our side from the request, the field from Bookkeeping, the
  // weather as the field and our ability leave it. Each Def key (physical
  // hit) or SpD key (special) gets its ability and item unless
  // `ability_known` or `item_known`, as in as_attacker. Not for a hit
  // Endure, Focus Band or a Substitute took. Precondition: the hit wasn't
  // an immunity.
  void as_defender(DamageArgs args, uint8_t percent_before, uint8_t percent_after, bool item_known = false,
                   bool ability_known = false) {
    if (args.move == hoenn::Move::Present || args.move == hoenn::Move::BeatUp) return;
    const StatId narrowed = args.physical() ? StatId::Def : StatId::SpD;
    const hoenn::Weather weather = args.weather;

    // The max HP values, each once.
    std::set<uint16_t> hps;
    for (uint8_t t = 0; t <= T_MAX; ++t) {
      const uint16_t h = stat_value(species, StatId::HP, Effect::Neutral, t, level);
      if (max_hp.contains(h)) hps.insert(h);
    }

    // Keys that read the hit alike (same ability and item) share one damage
    // table over every stat value their effects reach.
    std::map<std::pair<hoenn::Ability, hoenn::Item>, std::vector<uint32_t>> tables;
    const uint16_t lo = range(narrowed, Effect::Minus).lo, hi = range(narrowed, Effect::Plus).hi;

    for (auto& [k, b] : products) {
      if (k.stat != narrowed || b.empty()) continue;
      const hoenn::Ability ability = ability_known ? args.def_ability : k.ability;
      const hoenn::Item item = item_known ? args.def_item : k.item;
      std::vector<uint32_t>& table = tables[{ability, item}];
      if (table.empty()) {
        args.def_ability = ability;
        args.def_item = item;
        args.weather = suppresses(ability) ? hoenn::Weather::None : weather;
        table.resize(hi - lo + 1);
        for (uint16_t v = lo; v <= hi; ++v) {
          args.def = v;
          table[v - lo] = birch::damage(args);
        }
      }
      const auto at = [&](uint16_t v) { return table[v - lo]; };

      const Bounds<uint16_t> stat = range(narrowed, k.effect);
      Bounds<uint32_t> fit{};
      for (const uint16_t h : hps) {
        const auto [b0, b1] = FineStats::bin(percent_before, h);
        const auto [a0, a1] = FineStats::bin(percent_after, h);
        if (b0 > b1 || a0 > a1 || b1 < a0) continue;
        // The HP it lost: [lost_lo, lost_hi]; a KO only needs the damage
        // to reach the HP it had.
        const uint32_t lost_lo = b0 > a1 ? uint32_t(b0 - a1) : 0;
        const bool ko = percent_after == 0;
        const uint32_t lost_hi = uint32_t(b1 - a0);
        // The stats this H allows by the product's bound so far.
        Bounds<uint16_t> s = stat;
        s &= Bounds<uint16_t>{uint16_t(std::min<uint32_t>((b.lo + h - 1) / h, 0xFFFF)),
                              uint16_t(std::min<uint32_t>(b.hi / h, 0xFFFF))};
        if (s.empty()) continue;
        // Damage falls as the stat rises. The least stat whose min roll is
        // at most lost_hi, and the greatest whose max roll reaches lost_lo.
        uint16_t first = s.lo;
        if (!ko) {
          if (hoenn::apply_roll(at(s.hi), 0) > lost_hi) continue;
          first = lowest(s, [&](uint16_t v) { return hoenn::apply_roll(at(v), 0) <= lost_hi; });
        }
        if (hoenn::apply_roll(at(first), 15) < lost_lo) continue;
        const uint16_t last = highest({first, s.hi}, [&](uint16_t v) { return hoenn::apply_roll(at(v), 15) >= lost_lo; });
        const Bounds<uint32_t> f{uint32_t(h) * first, uint32_t(h) * last};
        fit = fit.empty() ? f : Bounds<uint32_t>{std::min(fit.lo, f.lo), std::max(fit.hi, f.hi)};
      }
      b &= fit;
    }
  }

  // Its HP went from `percent_before` to `percent_after` by losing
  // `lost(h)` at max HP h (at least 1; a loss past its HP leaves 0).
  template <typename F> void hp_lost(uint8_t percent_before, uint8_t percent_after, F lost) {
    narrow_hp([&](uint16_t h) {
      const auto [b0, b1] = FineStats::bin(percent_before, h);
      const auto [a0, a1] = FineStats::bin(percent_after, h);
      if (b0 > b1 || a0 > a1 || b0 == 0) return false;
      const uint32_t d = lost(h);
      if (percent_after == 0) return b0 <= d;
      // The HP before that survive it: [max(b0, d + 1), b1], minus d.
      const uint32_t lo = std::max<uint32_t>(b0, d + 1);
      return lo <= b1 && lo - d <= a1 && b1 - d >= a0;
    });
  }

  // Its HP went from `percent_before` to exactly `hp`, shown as
  // `percent_after`, and was above it (Endeavor).
  void hp_left(uint8_t percent_before, uint8_t percent_after, uint16_t hp) {
    narrow_hp([&](uint16_t h) {
      const auto [b0, b1] = FineStats::bin(percent_before, h);
      const auto [a0, a1] = FineStats::bin(percent_after, h);
      return hp <= h && a0 <= hp && hp <= a1 && b0 <= b1 && b1 > hp;
    });
  }

  // Speed's evidence: under each Spe key k, its Speed as compared,
  // `speed(k, v)` from the stat v (non-decreasing in v), was at least `s`
  // (`at_least`) or at most `s`; closed, since a tie goes either way.
  template <typename F> void speed_order(F speed, bool at_least, uint32_t s) {
    for (auto& [k, b] : values) {
      if (k.stat != StatId::Spe || b.empty()) continue;
      const auto fits = [&](uint16_t v) { return at_least ? speed(k, v) >= s : speed(k, v) <= s; };
      if (at_least) {
        if (!fits(b.hi)) b = {};
        else b.lo = lowest(b, fits);
      } else {
        if (!fits(b.lo)) b = {};
        else b.hi = highest(b, fits);
      }
    }
  }

  // Empty for a key the format doesn't allow.
  Bounds<uint16_t> value(const StatKey& k) const {
    const auto it = values.find(k);
    return it == values.end() ? Bounds<uint16_t>{} : it->second;
  }
  Bounds<uint32_t> product(const StatKey& k) const {
    const auto it = products.find(k);
    return it == products.end() ? Bounds<uint32_t>{} : it->second;
  }

private:
  // t from 0 to T_MAX.
  static constexpr size_t TS = T_MAX + 1;
  // A t interval, empty when lo > hi.
  struct TRange {
    int lo = 1, hi = 0;
    bool empty() const { return lo > hi; }
  };
  // The stat's values over t (non-decreasing), by StatId and Effect.
  using Table = std::array<uint16_t, TS>;
  std::array<std::array<Table, 3>, 6> tables{};
  // worlds by index: values' keys for Atk, SpA, Spe (each map's order),
  // then the index in `pairs` of its Def and SpD keys (products' order).
  std::vector<std::array<uint16_t, 4>> world_ix;
  std::vector<std::array<uint16_t, 2>> pairs;

  const Table& table(StatId s, Effect e) const { return tables[size_t(s)][size_t(e)]; }
  // The t whose value lies in [lo, hi].
  static TRange t_range(const Table& v, uint32_t lo, uint32_t hi) {
    if (lo > hi) return {};
    const int a = int(std::lower_bound(v.begin(), v.end(), lo) - v.begin());
    const int b = int(std::upper_bound(v.begin(), v.end(), hi) - v.begin()) - 1;
    return {a, b};
  }

  void index_worlds() {
    for (const StatId s : STAT_IDS) {
      for (const Effect e : {Effect::Minus, Effect::Neutral, Effect::Plus}) {
        for (size_t t = 0; t < TS; ++t) tables[size_t(s)][size_t(e)][t] = stat_value(species, s, e, uint8_t(t), level);
      }
    }
    std::map<StatKey, uint16_t> vi, pi_of;
    for (const auto& [k, b] : values) vi.emplace(k, uint16_t(vi.size()));
    for (const auto& [k, b] : products) pi_of.emplace(k, uint16_t(pi_of.size()));
    const auto at_v = [&](const StatKey& k) { return vi.at(k); };
    const auto at_p = [&](const StatKey& k) { return pi_of.at(k); };
    world_ix.clear();
    pairs.clear();
    for (const std::array<StatKey, 5>& w : worlds) {
      const std::array<uint16_t, 2> pair{at_p(w[1]), at_p(w[3])};
      const auto it = std::find(pairs.begin(), pairs.end(), pair);
      const uint16_t pi = uint16_t(it - pairs.begin());
      if (it == pairs.end()) pairs.push_back(pair);
      world_ix.push_back({at_v(w[0]), at_v(w[2]), at_v(w[4]), pi});
    }
  }

  // One pass; whether any bounds changed. `live`: whether any world fits.
  bool budget_pass(SpreadRule rule, bool& live) {
    const int floor = rule.iv_floor, need = rule.need;
    // A t's least and greatest cost; t below the floor can't be.
    const auto cmin = [](int t) { return int(cost(uint8_t(t))); };
    const auto cmax = [&](int t) { return std::min(int(MAX_COST), t - floor); };
    const auto raise = [&](TRange r) { return TRange{std::max(r.lo, floor), r.hi}; };
    const Table& hp = table(StatId::HP, Effect::Neutral);
    // Per value key its t range; per product key and HP row, the stat's.
    std::vector<std::map<StatKey, Bounds<uint16_t>>::iterator> vs;
    std::vector<std::map<StatKey, Bounds<uint32_t>>::iterator> ps;
    std::vector<TRange> free_t;
    std::vector<std::array<TRange, TS>> rows;
    for (auto it = values.begin(); it != values.end(); ++it) {
      vs.push_back(it);
      const Bounds<uint16_t> b = it->second;
      free_t.push_back(b.empty() ? TRange{} : raise(t_range(table(it->first.stat, it->first.effect), b.lo, b.hi)));
    }
    for (auto it = products.begin(); it != products.end(); ++it) {
      ps.push_back(it);
      std::array<TRange, TS>& r = rows.emplace_back();
      const Bounds<uint32_t> b = it->second;
      if (b.empty()) continue;
      // As HP rises both ends fall, so two pointers walk down once.
      const Table& v = table(it->first.stat, it->first.effect);
      int a = int(TS), z = int(TS) - 1;
      for (size_t h = 0; h < TS; ++h) {
        const uint32_t lo = (b.lo + hp[h] - 1) / hp[h], hi = b.hi / hp[h];
        while (a > 0 && v[a - 1] >= lo) --a;
        while (z >= 0 && v[z] > hi) --z;
        r[h] = int(h) < floor || !max_hp.contains(hp[h]) ? TRange{} : raise(TRange{a, z});
      }
    }

    // HP, Def and SpD's least and greatest cost, per (Def key, SpD key)
    // pair, each over the HP rows.
    std::vector<int> coupled_min(pairs.size(), BUDGET + 1), coupled_max(pairs.size(), -1);
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
      const std::array<TRange, TS>& dr = rows[pairs[pi][0]];
      const std::array<TRange, TS>& sr = rows[pairs[pi][1]];
      for (int h = floor; h < int(TS); ++h) {
        if (dr[h].empty() || sr[h].empty()) continue;
        coupled_min[pi] = std::min(coupled_min[pi], cmin(h) + cmin(dr[h].lo) + cmin(sr[h].lo));
        coupled_max[pi] = std::max(coupled_max[pi], cmax(h) + cmax(dr[h].hi) + cmax(sr[h].hi));
      }
    }

    // Per key, the hull over its live worlds: t for the values; per pair,
    // the least and greatest free costs of its live worlds (which allow the
    // most).
    std::vector<TRange> value_t(vs.size());
    std::vector<int> pair_min(pairs.size(), BUDGET + 1), pair_max(pairs.size(), -1);
    live = false;
    for (const std::array<uint16_t, 4>& w : world_ix) {
      const TRange* f[3] = {&free_t[w[0]], &free_t[w[1]], &free_t[w[2]]};
      if (f[0]->empty() || f[1]->empty() || f[2]->empty()) continue;
      const int free_min = cmin(f[0]->lo) + cmin(f[1]->lo) + cmin(f[2]->lo);
      const int free_max = cmax(f[0]->hi) + cmax(f[1]->hi) + cmax(f[2]->hi);
      if (coupled_max[w[3]] < 0 || free_min + coupled_min[w[3]] > BUDGET || free_max + coupled_max[w[3]] < need)
        continue;
      // A free stat's t: at most what the rest's least leave of 127, at
      // least what their greatest leave short of `need`.
      TRange r[3];
      for (size_t i = 0; i < 3; ++i) {
        const int over = BUDGET - coupled_min[w[3]] - (free_min - cmin(f[i]->lo));
        const int under = need - coupled_max[w[3]] - (free_max - cmax(f[i]->hi));
        r[i] = {std::max(f[i]->lo, floor + under), std::min(f[i]->hi, T_FREE + over)};
      }
      if (r[0].empty() || r[1].empty() || r[2].empty()) continue;
      live = true;
      pair_min[w[3]] = std::min(pair_min[w[3]], free_min);
      pair_max[w[3]] = std::max(pair_max[w[3]], free_max);
      for (size_t i = 0; i < 3; ++i) {
        TRange& acc = value_t[w[i]];
        acc = acc.empty() ? r[i] : TRange{std::min(acc.lo, r[i].lo), std::max(acc.hi, r[i].hi)};
      }
    }

    // The products over the HP rows that fit, per pair with a live world.
    std::vector<Bounds<uint32_t>> product_b(ps.size());
    Bounds<uint16_t> hp_b{};
    const auto widen = [](Bounds<uint32_t>& a, uint32_t lo, uint32_t hi) {
      a = a.empty() ? Bounds<uint32_t>{lo, hi} : Bounds<uint32_t>{std::min(a.lo, lo), std::max(a.hi, hi)};
    };
    for (size_t pi = 0; pi < pairs.size(); ++pi) {
      if (pair_max[pi] < 0) continue;
      const auto [d, sd] = pairs[pi];
      const std::array<TRange, TS>& dr = rows[d];
      const std::array<TRange, TS>& sr = rows[sd];
      const Table& dv = table(ps[d]->first.stat, ps[d]->first.effect);
      const Table& sv = table(ps[sd]->first.stat, ps[sd]->first.effect);
      for (int h = floor; h < int(TS); ++h) {
        if (dr[h].empty() || sr[h].empty()) continue;
        // What's left for Def and SpD together, at most and at least.
        const int over = BUDGET - pair_min[pi] - cmin(h);
        const int under = need - pair_max[pi] - cmax(h);
        if (cmin(dr[h].lo) + cmin(sr[h].lo) > over || cmax(dr[h].hi) + cmax(sr[h].hi) < under) continue;
        const TRange dt{std::max(dr[h].lo, floor + under - cmax(sr[h].hi)),
                        std::min(dr[h].hi, T_FREE + over - cmin(sr[h].lo))};
        const TRange st{std::max(sr[h].lo, floor + under - cmax(dr[h].hi)),
                        std::min(sr[h].hi, T_FREE + over - cmin(dr[h].lo))};
        if (dt.empty() || st.empty()) continue;
        hp_b = hp_b.empty() ? Bounds<uint16_t>{hp[h], hp[h]}
                            : Bounds<uint16_t>{std::min(hp_b.lo, hp[h]), std::max(hp_b.hi, hp[h])};
        widen(product_b[d], hp[h] * dv[dt.lo], hp[h] * dv[dt.hi]);
        widen(product_b[sd], hp[h] * sv[st.lo], hp[h] * sv[st.hi]);
      }
    }

    // Write back: met with the bounds, empty for a key in no live world.
    bool changed = false;
    for (size_t i = 0; i < vs.size(); ++i) {
      Bounds<uint16_t>& b = vs[i]->second;
      if (b.empty()) continue;
      Bounds<uint16_t> n{};
      if (!value_t[i].empty()) {
        const Table& v = table(vs[i]->first.stat, vs[i]->first.effect);
        n = b;
        n &= Bounds<uint16_t>{v[value_t[i].lo], v[value_t[i].hi]};
        if (n.empty()) n = {};
      }
      changed |= !(n == b);
      b = n;
    }
    for (size_t i = 0; i < ps.size(); ++i) {
      Bounds<uint32_t>& b = ps[i]->second;
      if (b.empty()) continue;
      Bounds<uint32_t> n{};
      if (!product_b[i].empty()) {
        n = b;
        n &= product_b[i];
        if (n.empty()) n = {};
      }
      changed |= !(n == b);
      b = n;
    }
    if (!max_hp.empty()) {
      Bounds<uint16_t> n{};
      if (!hp_b.empty()) {
        n = max_hp;
        n &= hp_b;
        if (n.empty()) n = {};
      }
      changed |= !(n == max_hp);
      max_hp = n;
    }
    return changed;
  }

  // Max HP met with the hull of the values fit(h) keeps.
  template <typename P> void narrow_hp(P fit) {
    if (max_hp.empty()) return;
    Bounds<uint16_t> f{};
    for (uint8_t t = 0; t <= T_MAX; ++t) {
      const uint16_t h = stat_value(species, StatId::HP, Effect::Neutral, t, level);
      if (!max_hp.contains(h) || !fit(h)) continue;
      f = f.empty() ? Bounds<uint16_t>{h, h} : Bounds<uint16_t>{std::min(f.lo, h), std::max(f.hi, h)};
    }
    max_hp &= f;
    if (max_hp.empty()) max_hp = {};
  }

  static constexpr bool suppresses(hoenn::Ability a) {
    return a == hoenn::Ability::CloudNine || a == hoenn::Ability::AirLock;
  }

  // The least v in s with p(v), p monotone false to true; s.hi when none.
  template <typename P> static uint16_t lowest(Bounds<uint16_t> s, P p) {
    while (s.lo < s.hi) {
      const uint16_t mid = uint16_t(s.lo + (s.hi - s.lo) / 2);
      if (p(mid)) s.hi = mid;
      else s.lo = uint16_t(mid + 1);
    }
    return s.lo;
  }
  // The greatest v in s with p(v), p monotone true to false; s.lo when none.
  template <typename P> static uint16_t highest(Bounds<uint16_t> s, P p) {
    while (s.lo < s.hi) {
      const uint16_t mid = uint16_t(s.lo + (s.hi - s.lo + 1) / 2);
      if (p(mid)) s.lo = mid;
      else s.hi = uint16_t(mid - 1);
    }
    return s.lo;
  }

  // The attacking stats in b whose hit fits `damage`; damage rises with
  // the stat.
  static Bounds<uint16_t> attacker_fit(DamageArgs& args, const Bounds<uint16_t>& b, uint16_t damage, bool capped) {
    const auto max_roll = [&](uint16_t v) {
      args.atk = v;
      return hoenn::apply_roll(birch::damage(args), 15);
    };
    const auto min_roll = [&](uint16_t v) {
      args.atk = v;
      return hoenn::apply_roll(birch::damage(args), 0);
    };
    if (max_roll(b.hi) < damage) return {};
    const uint16_t first = lowest(b, [&](uint16_t v) { return max_roll(v) >= damage; });
    if (capped) return {first, b.hi};
    if (min_roll(first) > damage) return {};
    return {first, highest({first, b.hi}, [&](uint16_t v) { return min_roll(v) <= damage; })};
  }
};

} // namespace birch
