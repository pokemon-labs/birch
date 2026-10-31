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
// speed_order: the foe's Speed was at least (or at most) a value, from the
// orders the log shows (log_order.hpp); Speed is monotone in the stat, so
// by bisection again. Closed: a tie is either order.

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <map>
#include <set>
#include <utility>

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

struct CoarseStats {
  hoenn::Species species = hoenn::Species::None;
  uint8_t level = 100;
  // Atk, SpA and Spe keys: the stat value.
  std::map<StatKey, Bounds<uint16_t>> values;
  // Def and SpD keys: max HP × the stat.
  std::map<StatKey, Bounds<uint32_t>> products;

  CoarseStats() = default;
  // Every key the format allows, each from no investment to full (t 0 to
  // 94) in its stat, and in HP too for the products.
  CoarseStats(hoenn::Species sp, uint8_t lv, Format format) : species(sp), level(lv) {
    assert(sp != hoenn::Species::None && uint16_t(sp) < hoenn::SPECIES);
    const Bounds<uint16_t> hp = range(StatId::HP, Effect::Neutral);
    for (const StatKey& k : all_keys(sp, format)) {
      if (k.stat == StatId::HP) continue;
      const Bounds<uint16_t> v = range(k.stat, k.effect);
      if (k.stat == StatId::Def || k.stat == StatId::SpD)
        products.emplace(k, Bounds<uint32_t>{uint32_t(hp.lo) * v.lo, uint32_t(hp.hi) * v.hi});
      else
        values.emplace(k, v);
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
    for (uint8_t t = 0; t <= T_MAX; ++t) hps.insert(stat_value(species, StatId::HP, Effect::Neutral, t, level));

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
