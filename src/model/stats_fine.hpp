// The fine stat model's core (CLAUDE.md, "IVs and spreads" and "Stat
// keys"): per stat key, the set of t = IV + EV points still possible, the
// HP × Def and HP × SpD grids, and the shared budget, and the evidence rules
// that narrow them, each computing hits in a scratch copy of the battle the
// tracker gives it: as_attacker (its hit on us: Atk or SpA), as_defender (our
// hit on it: HP and Def or SpD); Speed to come.
//
// Every IV is 0-31 and a stat depends on its IV and points (EV / 4) only
// through t (0-94). Reaching t costs at least max(0, t − 31) points, so a t
// vector is feasible iff every t is in its set, the grids hold, and those
// costs sum to at most 127.

#pragma once

#include <array>
#include <cassert>
#include <compare>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "assumptions.hpp"
#include "damage.hpp"
#include "data.hpp"
#include "formats.hpp"
#include "model/ability_obs.hpp"
#include "model/item_obs.hpp"

namespace birch {

inline constexpr uint8_t T_MAX = 94;     // IV 31 + 63 points
inline constexpr uint8_t T_FREE = 31;    // t up to here costs no points
inline constexpr uint8_t BUDGET = 127;   // 510 EVs
inline constexpr uint8_t MAX_COST = 63;  // cost(T_MAX)

// The least points that reach t.
constexpr uint8_t cost(uint8_t t) { return t > T_FREE ? uint8_t(t - T_FREE) : 0; }

// A set of t, 0-94.
struct TSet {
  static constexpr uint8_t N = T_MAX + 1;
  uint64_t w[2] = {};

  static constexpr TSet all() { return range(0, T_MAX); }
  static constexpr TSet none() { return {}; }
  // [lo, hi], empty if lo > hi; hi past T_MAX is T_MAX.
  static constexpr TSet range(int lo, int hi) {
    TSet s;
    if (hi > T_MAX) hi = T_MAX;
    for (int t = lo < 0 ? 0 : lo; t <= hi; ++t) s.add(uint8_t(t));
    return s;
  }
  static constexpr TSet only(uint8_t t) {
    TSet s;
    s.add(t);
    return s;
  }
  // The t that cost at most `points`.
  static constexpr TSet within(int points) { return points < 0 ? none() : range(0, T_FREE + points); }

  constexpr bool contains(uint8_t t) const { return t < N && (w[t / 64] >> (t % 64) & 1); }
  constexpr void add(uint8_t t) {
    assert(t < N);
    w[t / 64] |= uint64_t(1) << (t % 64);
  }
  constexpr void remove(uint8_t t) { w[t / 64] &= ~(uint64_t(1) << (t % 64)); }
  constexpr uint8_t count() const { return uint8_t(__builtin_popcountll(w[0]) + __builtin_popcountll(w[1])); }
  constexpr bool empty() const { return (w[0] | w[1]) == 0; }
  // Of a nonempty set.
  constexpr uint8_t min() const {
    return w[0] ? uint8_t(__builtin_ctzll(w[0])) : uint8_t(64 + __builtin_ctzll(w[1]));
  }
  constexpr uint8_t max() const {
    return w[1] ? uint8_t(127 - __builtin_clzll(w[1])) : uint8_t(63 - __builtin_clzll(w[0]));
  }

  constexpr TSet& operator&=(const TSet& o) {
    w[0] &= o.w[0], w[1] &= o.w[1];
    return *this;
  }
  constexpr TSet& operator|=(const TSet& o) {
    w[0] |= o.w[0], w[1] |= o.w[1];
    return *this;
  }
  friend constexpr TSet operator&(TSet a, const TSet& b) { return a &= b; }
  friend constexpr TSet operator|(TSet a, const TSet& b) { return a |= b; }
  constexpr bool operator==(const TSet&) const = default;
  // Every t of this is in o.
  constexpr bool subset_of(const TSet& o) const { return (w[0] & ~o.w[0]) == 0 && (w[1] & ~o.w[1]) == 0; }

  // f(t) for each t in the set, ascending.
  template <typename F> constexpr void each(F f) const {
    for (int i = 0; i < 2; ++i)
      for (uint64_t x = w[i]; x; x &= x - 1) f(uint8_t(64 * i + __builtin_ctzll(x)));
  }
};

// Stats order (hoenn's Stats). Not effects.hpp's Stat, the boost index.
enum class StatId : uint8_t { HP, Atk, Def, Spe, SpA, SpD };
inline constexpr StatId STAT_IDS[6] = {StatId::HP, StatId::Atk, StatId::Def, StatId::Spe, StatId::SpA, StatId::SpD};

enum class Effect : uint8_t { Minus, Neutral, Plus };

constexpr Effect effect(hoenn::Nature n, StatId s) {
  if (s == StatId::HP) return Effect::Neutral;
  // nature_modifier's index: Atk, Def, Spe, SpA, SpD.
  const int8_t m = hoenn::nature_modifier(n, uint8_t(uint8_t(s) - 1));
  return m > 0 ? Effect::Plus : m < 0 ? Effect::Minus : Effect::Neutral;
}

// The ability as stat s's key sees it: itself if it acts on s (damage.hpp's
// ModifyAtk to ModifySpD and the pinch abilities, effects.hpp's speed), else
// None. Cloud Nine and Air Lock suppress the weather without a message in gen
// 3, which changes weather-boosted hits, Weather Ball's type and power, Solar
// Beam and both sides' Swift Swim and Chlorophyll: every stat but HP. Plus
// and Minus look at every active Pokémon in gen 3 (Showdown's gen3 mod), so
// the defender's acts on the attacker's SpA: SpD too. Flash Fire acts
// through a public volatile, so it's not here. Checked by
// tests/cpp/check_stat_keys.cpp.
constexpr hoenn::Ability ability_class(StatId s, hoenn::Ability a) {
  using enum hoenn::Ability;
  if (s != StatId::HP && (a == CloudNine || a == AirLock)) return a;
  bool acts = false;
  switch (s) {
  case StatId::HP: break;
  case StatId::Atk: acts = a == HugePower || a == PurePower || a == Guts || a == Hustle || a == Swarm; break;
  case StatId::Def: acts = a == MarvelScale; break;
  case StatId::Spe: acts = a == SwiftSwim || a == Chlorophyll; break;
  case StatId::SpA: acts = a == Overgrow || a == Blaze || a == Torrent || a == Plus || a == Minus; break;
  case StatId::SpD: acts = a == ThickFat || a == Plus || a == Minus; break;
  }
  return acts ? a : None;
}

// The item as stat s's key sees it: itself if it acts on s for this species,
// else None. A type item acts on Atk for a physical type and on SpA for a
// special one (gen 3 splits by type). Quick Claw changes the order, not the
// Speed, but the order is Speed's evidence.
constexpr hoenn::Item item_class(StatId s, hoenn::Item i, hoenn::Species sp) {
  using hoenn::HoldEffect;
  using hoenn::Species;
  using hoenn::Type;
  const HoldEffect e = hoenn::detail::item_data(i).effect;
  const Type boosted = hoenn::detail::boosted_type(e);
  const bool latias = sp == Species::Latias || sp == Species::Latios;
  bool acts = false;
  switch (s) {
  case StatId::HP: break;
  case StatId::Atk:
    acts = e == HoldEffect::ChoiceBand ||
           (e == HoldEffect::ThickClub && (sp == Species::Cubone || sp == Species::Marowak)) ||
           boosted < Type::Mystery;
    break;
  case StatId::Def: acts = e == HoldEffect::MetalPowder && sp == Species::Ditto; break;
  case StatId::Spe: acts = e == HoldEffect::MachoBrace || e == HoldEffect::QuickClaw; break;
  case StatId::SpA:
    acts = (e == HoldEffect::DeepSeaTooth && sp == Species::Clamperl) ||
           (e == HoldEffect::LightBall && sp == Species::Pikachu) || (e == HoldEffect::SoulDew && latias) ||
           boosted > Type::Mystery;
    break;
  case StatId::SpD:
    acts = (e == HoldEffect::SoulDew && latias) || (e == HoldEffect::DeepSeaScale && sp == Species::Clamperl);
    break;
  }
  return acts ? i : hoenn::Item::None;
}

// What a stat's t set is keyed by: the stat, its nature effect, and the
// ability and item that act on it (CLAUDE.md, "Stat keys").
struct StatKey {
  StatId stat = StatId::HP;
  Effect effect = Effect::Neutral;
  hoenn::Ability ability = hoenn::Ability::None;
  hoenn::Item item = hoenn::Item::None;
  friend constexpr auto operator<=>(const StatKey&, const StatKey&) = default;
};

// Every key the format allows for the species: the item and ability fields
// under Assumptions::None, folded per stat. HP has only Neutral.
inline std::set<StatKey> all_keys(hoenn::Species sp, Format format) {
  const ItemObs items(sp, format, Assumptions::None);
  const AbilityObs abilities(sp, format, Assumptions::None);
  std::set<StatKey> keys;
  for (const StatId s : STAT_IDS) {
    for (uint8_t a = 0; a < hoenn::ABILITIES; ++a) {
      if (!abilities[hoenn::Ability(a)]) continue;
      for (uint8_t i = 0; i < hoenn::ITEMS; ++i) {
        if (!items[hoenn::Item(i)]) continue;
        for (const Effect e : {Effect::Minus, Effect::Neutral, Effect::Plus}) {
          if (s == StatId::HP && e != Effect::Neutral) continue;
          keys.insert({s, e, ability_class(s, hoenn::Ability(a)), item_class(s, hoenn::Item(i), sp)});
        }
      }
    }
  }
  return keys;
}

// The fields of a Pokémon its stats depend on besides t.
struct World {
  hoenn::Nature nature = hoenn::Nature::Hardy;
  hoenn::Ability ability = hoenn::Ability::None;
  hoenn::Item item = hoenn::Item::None;
};

constexpr StatKey key(StatId s, const World& w, hoenn::Species sp) {
  return {s, effect(w.nature, s), ability_class(s, w.ability), item_class(s, w.item, sp)};
}

// The stat at t, as calc_stats.
constexpr uint16_t stat_value(hoenn::Species sp, StatId s, Effect e, uint8_t t, uint8_t level) {
  assert(t <= T_MAX && level >= 1 && level <= 100);
  const hoenn::BaseStats& b = hoenn::get(sp).stats;
  if (s == StatId::HP) {
    if (sp == hoenn::Species::Shedinja) return 1;
    return uint16_t((2 * b.hp + t) * level / 100 + level + 10);
  }
  const uint8_t base = s == StatId::Atk ? b.atk : s == StatId::Def ? b.def : s == StatId::Spe ? b.spe
                     : s == StatId::SpA ? b.spa : b.spd;
  const uint16_t v = uint16_t((2 * base + t) * level / 100 + 5);
  return e == Effect::Plus ? uint16_t(uint32_t(v) * 110 / 100) : e == Effect::Minus ? uint16_t(uint32_t(v) * 90 / 100) : v;
}

// Pairs (HP t, Def or SpD t): row h is the other stat's t allowed with HP
// t = h.
struct Grid {
  TSet rows[TSet::N];
  static constexpr Grid all() {
    Grid g;
    for (TSet& r : g.rows) r = TSet::all();
    return g;
  }
  static constexpr Grid none() { return {}; }
  constexpr Grid& operator&=(const Grid& o) {
    for (int h = 0; h < TSet::N; ++h) rows[h] &= o.rows[h];
    return *this;
  }
  constexpr bool operator==(const Grid&) const = default;
};

// What the feasible t vectors of a world use: each stat's t, and the (HP,
// Def) and (HP, SpD) pairs. All empty when the world is infeasible.
struct Projection {
  TSet t[6];
  Grid def, spd;
};

// Whether `move`'s power is its table power, so a hit's damage reads as
// Hit::of(move). Fixed damage (bp 0 or 1) and the power callbacks (base_hit
// and the strike loop in hoenn) are out, as are Brick Break, which breaks the
// screens before it hits, and Future Sight, which hits later.
inline bool table_power(hoenn::Move move) {
  using E = hoenn::Effect;
  const hoenn::MoveData& data = hoenn::get(move);
  if (data.bp <= 1) return false;
  switch (data.effect) {
  case E::HiddenPower:
  case E::Return:
  case E::Frustration:
  case E::Flail:
  case E::Eruption:
  case E::WeatherBall:
  case E::Revenge:
  case E::Smellingsalt:
  case E::SpitUp:
  case E::LowKick:
  case E::Magnitude:
  case E::Rollout:
  case E::FuryCutter:
  case E::Present:
  case E::Pursuit:
  case E::TripleKick:
  case E::BeatUp:
  case E::FutureSight:
  case E::BrickBreak: return false;
  default: return true;
  }
}

struct FineStats {
  hoenn::Species species = hoenn::Species::None;
  uint8_t level = 100;
  // An absent key has every t; a key ruled out has an empty set.
  std::map<StatKey, TSet> sets;
  // Keyed by a Def or SpD key; an absent grid allows every pair.
  std::map<StatKey, Grid> grids;

  FineStats() = default;
  FineStats(hoenn::Species sp, uint8_t lv) : species(sp), level(lv) {
    assert(sp != hoenn::Species::None && uint16_t(sp) < hoenn::SPECIES);
  }
  // Every key the format allows, each with every t (CLAUDE.md, "Decided").
  // The evidence rules narrow the keys held here.
  FineStats(hoenn::Species sp, uint8_t lv, Format format) : FineStats(sp, lv) {
    for (const StatKey& k : all_keys(sp, format)) sets.emplace(k, TSet::all());
  }

  TSet set(const StatKey& k) const {
    const auto it = sets.find(k);
    return it == sets.end() ? TSet::all() : it->second;
  }
  Grid grid(const StatKey& k) const {
    const auto it = grids.find(k);
    return it == grids.end() ? Grid::all() : it->second;
  }
  void narrow(const StatKey& k, const TSet& keep) {
    const auto [it, fresh] = sets.try_emplace(k, keep);
    if (!fresh) it->second &= keep;
  }
  void narrow(const StatKey& k, const Grid& keep) {
    assert(k.stat == StatId::Def || k.stat == StatId::SpD);
    const auto [it, fresh] = grids.try_emplace(k, keep);
    if (!fresh) it->second &= keep;
  }

  std::array<StatKey, 6> keys(const World& w) const {
    std::array<StatKey, 6> k;
    for (const StatId s : STAT_IDS) k[size_t(s)] = key(s, w, species);
    return k;
  }

  // As the attacker: its hit with `move` took `damage` HP from our active
  // Pokémon.
  // `battle` is the battle as the hit is computed, with `attacker` the foe; a
  // scratch copy gets each key's stat and ability, so their values in
  // `battle` don't matter. Its item too, unless `item_known`: the item it
  // holds now is public (shown, eaten, knocked off, stolen or Tricked), and
  // every key reads the hit with it. A key's item is the one the Pokémon
  // started with. `ability_known` is the same for the ability: the active
  // one isn't the Pokémon's own (Trace, Skill Swap, Role Play, all shown).
  // Narrows the Atk keys for a physical type and the SpA keys for a special
  // one.
  //
  // A t stays when one of the rolls gives exactly `damage`. `capped` means
  // the HP lost may be less than the damage (a KO, Endure, Focus Band), so a
  // t stays when a roll reaches it. `roll_min` and `roll_max` narrow the
  // roll index (apply_roll's, 0-15) when more is known about it, as for a
  // test's oracle that knows the roll.
  void as_attacker(const hoenn::Battle& battle, hoenn::Player attacker, hoenn::Move move, bool crit,
                   uint16_t damage, bool capped = false, bool item_known = false, uint8_t roll_min = 0,
                   uint8_t roll_max = 15, bool ability_known = false) {

    if (!table_power(move)) return;
    hoenn::Hit hit = hoenn::Hit::of(move);
    hit.crit = crit;
    // As damage(): Beat Up and Future Sight, the typeless special hits, are
    // out above.
    const bool physical = hoenn::detail::typeless(hit) || hit.type < hoenn::Type::Mystery;
    const StatId narrowed = physical ? StatId::Atk : StatId::SpA;

    hoenn::Battle scratch = battle;
    hoenn::Side& side = scratch.side(attacker);
    hoenn::ActivePokemon& active = side.active;
    hoenn::Pokemon& mon = side.get(1);
    assert(mon.species == species && mon.level == level);
    uint16_t& stat_a = physical ? active.stats.atk : active.stats.spa;
    uint16_t& stat_m = physical ? mon.stats.atk : mon.stats.spa;

    for (auto& [k, set] : sets) {
      if (k.stat != narrowed || set.empty()) continue;
      if (!ability_known) active.ability = mon.ability = k.ability;
      if (!item_known) mon.item = k.item;
      // Neighbouring t often give the same stat.
      uint16_t last_value = 0;
      bool last_fits = false;
      TSet keep;
      set.each([&](uint8_t t) {
        const uint16_t value = stat_value(species, narrowed, k.effect, t, level);
        if (value != last_value || t == set.min()) {
          stat_a = stat_m = value;
          const uint32_t d = hoenn::damage(scratch, attacker, foe(attacker), hit);
          last_fits = false;
          for (uint8_t r = roll_min; r <= roll_max && !last_fits; ++r) {
            const uint32_t x = hoenn::apply_roll(d, r);
            last_fits = capped ? x >= damage : x == damage;
          }
          last_value = value;
        }
        if (last_fits) keep.add(t);
      });
      set &= keep;
    }
  }

  // The HP values shown as q at max HP `max` (format.hpp's health:
  // ceil(100 hp / max), and 99 below max): [lo, hi], empty if lo > hi.
  static constexpr std::pair<uint16_t, uint16_t> bin(uint8_t q, uint16_t max) {
    if (q == 0) return {0, 0};
    if (q == 100) return {max, max};
    const uint16_t lo = uint16_t(uint32_t(q - 1) * max / 100 + 1);
    const uint16_t hi = q == 99 ? uint16_t(max - 1) : uint16_t(uint32_t(q) * max / 100);
    return {lo, hi};
  }

  // Its exact HP, carried from one as_defender hit to the next. Per class
  // (a Def or SpD key without its effect: keys in one read every hit alike)
  // and per cell (HP t, effect, Def or SpD t), the HP values still possible,
  // as a mask from the shown percentage's bin's lo. An empty mask rules the
  // cell out. One stat at a time: a hit on the other one restarts it (sound;
  // what it loses is the carry across Def and SpD).
  using Class = std::pair<hoenn::Ability, hoenn::Item>;
  struct HpChain {
    bool active = false;
    StatId stat = StatId::Def;
    uint8_t percent = 0; // shown now
    std::map<Class, std::vector<uint32_t>> cells;
  };
  HpChain chain;

  static constexpr size_t CELLS = size_t(TSet::N) * 3 * TSet::N;
  static constexpr size_t cell(uint8_t hp_t, Effect e, uint8_t t) {
    return (size_t(hp_t) * 3 + size_t(e)) * TSet::N + t;
  }
  static constexpr StatKey HP_KEY = {StatId::HP, Effect::Neutral, hoenn::Ability::None, hoenn::Item::None};

  // Its HP changed by something the chain doesn't model; the next hit starts
  // from the shown percentage.
  void forget_hp() { chain = {}; }

  // As the defender: our hit with `move` took its shown HP from
  // `percent_before` to `percent_after`. `battle` is the battle as the hit is
  // computed, with `attacker` us; the scratch copy gets each class's ability
  // and item and each cell's Def or SpD, as in as_attacker (`item_known` and
  // `ability_known` the same). The chain carries on when it's on this stat
  // and still at `percent_before`; the caller calls forget_hp() for any other
  // change to its HP. Not for a hit Endure or Focus Band capped. `roll_min`
  // and `roll_max` as in as_attacker.
  //
  // Each cell's HP values move by each roll and stay where the new HP shows
  // as `percent_after`. Then the grids of the stat's keys are narrowed to the
  // cells left, the keys' sets to the grids' rows, and HP's set to the t with
  // a cell left.
  void as_defender(const hoenn::Battle& battle, hoenn::Player attacker, hoenn::Move move, bool crit,
                   uint8_t percent_before, uint8_t percent_after, bool item_known = false,
                   uint8_t roll_min = 0, uint8_t roll_max = 15, bool ability_known = false) {

    if (!table_power(move)) {
      forget_hp();
      return;
    }
    hoenn::Hit hit = hoenn::Hit::of(move);
    hit.crit = crit;
    const bool physical = hoenn::detail::typeless(hit) || hit.type < hoenn::Type::Mystery;
    const StatId narrowed = physical ? StatId::Def : StatId::SpD;
    const hoenn::Player defender = foe(attacker);

    hoenn::Battle scratch = battle;
    hoenn::Side& side = scratch.side(defender);
    hoenn::ActivePokemon& active = side.active;
    hoenn::Pokemon& mon = side.get(1);
    assert(mon.species == species && mon.level == level);
    uint16_t& stat_a = physical ? active.stats.def : active.stats.spd;
    uint16_t& stat_m = physical ? mon.stats.def : mon.stats.spd;

    uint16_t max_hp[TSet::N];
    for (uint8_t h = 0; h < TSet::N; ++h) max_hp[h] = stat_value(species, StatId::HP, Effect::Neutral, h, level);

    std::set<Class> classes;
    for (const auto& [k, set] : sets)
      if (k.stat == narrowed) classes.insert({k.ability, k.item});
    if (classes.empty()) return;

    bool carry = chain.active && chain.stat == narrowed && chain.percent == percent_before;
    for (const Class& c : classes) carry = carry && chain.cells.contains(c);
    if (!carry) start(narrowed, percent_before, classes, max_hp);

    for (const Class& c : classes) {
      std::vector<uint32_t>& cells = chain.cells.at(c);
      if (!ability_known) active.ability = mon.ability = c.first;
      if (!item_known) mon.item = c.second;
      if (matchup(scratch, attacker, hit) & hoenn::MoveResult::NO_EFFECT) {
        std::fill(cells.begin(), cells.end(), 0);
        continue;
      }
      std::map<uint16_t, uint32_t> damage_at; // by the defender's stat
      for (uint8_t h = 0; h < TSet::N; ++h) {
        const auto [lo0, hi0] = bin(percent_before, max_hp[h]);
        const auto [lo1, hi1] = bin(percent_after, max_hp[h]);
        for (const Effect e : {Effect::Minus, Effect::Neutral, Effect::Plus}) {
          for (uint8_t t = 0; t < TSet::N; ++t) {
            uint32_t& m = cells[cell(h, e, t)];
            if (m == 0) continue;
            if (lo1 > hi1) {
              m = 0;
              continue;
            }
            const uint16_t value = stat_value(species, narrowed, e, t, level);
            auto it = damage_at.find(value);
            if (it == damage_at.end()) {
              stat_a = stat_m = value;
              it = damage_at.emplace(value, hoenn::damage(scratch, attacker, defender, hit)).first;
            }
            uint32_t out = 0;
            for (uint32_t left = m; left != 0; left &= left - 1) {
              const uint32_t hp = lo0 + uint32_t(__builtin_ctz(left));
              for (uint8_t r = roll_min; r <= roll_max; ++r) {
                const uint32_t d = hoenn::apply_roll(it->second, r);
                const uint32_t after = d >= hp ? 0 : hp - d;
                if (after >= lo1 && after <= hi1) out |= uint32_t(1) << (after - lo1);
              }
            }
            m = out;
          }
        }
      }
    }
    chain.percent = percent_after;
    write_back(narrowed, classes);
  }

  bool feasible(const World& w) const { return Joint(*this, w).feasible(); }
  // The number of feasible t vectors (at most 95^6, about 7.4e11).
  uint64_t count(const World& w) const { return Joint(*this, w).count(); }
  Projection project(const World& w) const { return Joint(*this, w).project(); }

private:
  // Starts the chain on `s` at the shown `percent`: every cell the sets and
  // grids still allow holds its whole bin.
  void start(StatId s, uint8_t percent, const std::set<Class>& classes, const uint16_t (&max_hp)[TSet::N]) {
    chain = {};
    chain.active = true;
    chain.stat = s;
    chain.percent = percent;
    const TSet hp = set(HP_KEY);
    for (const Class& c : classes) {
      std::vector<uint32_t>& cells = chain.cells[c];
      cells.assign(CELLS, 0);
      for (const Effect e : {Effect::Minus, Effect::Neutral, Effect::Plus}) {
        const StatKey k{s, e, c.first, c.second};
        const TSet x = set(k);
        const Grid g = grid(k);
        hp.each([&](uint8_t h) {
          const auto [lo, hi] = bin(percent, max_hp[h]);
          if (lo > hi) return;
          assert(hi - lo < 32);
          const uint32_t full = uint32_t((uint64_t(1) << (hi - lo + 1)) - 1);
          (x & g.rows[h]).each([&](uint8_t t) { cells[cell(h, e, t)] = full; });
        });
      }
    }
  }

  // Writes the chain's cells into the grids of `s`'s keys, then narrows
  // their sets to the t some row allows, and HP's set to the t with a cell
  // left.
  void write_back(StatId s, const std::set<Class>& classes) {
    TSet hp_alive;
    for (const Class& c : classes) {
      const std::vector<uint32_t>& cells = chain.cells.at(c);
      for (const Effect e : {Effect::Minus, Effect::Neutral, Effect::Plus}) {
        Grid g;
        TSet used;
        for (uint8_t h = 0; h < TSet::N; ++h) {
          for (uint8_t t = 0; t < TSet::N; ++t)
            if (cells[cell(h, e, t)]) g.rows[h].add(t);
          if (!g.rows[h].empty()) hp_alive.add(h);
          used |= g.rows[h];
        }
        const StatKey k{s, e, c.first, c.second};
        narrow(k, g);
        narrow(k, used);
      }
    }
    narrow(HP_KEY, hp_alive);
  }

  // One world's sets and grids, with HP's rows resolved: the Def and SpD t
  // allowed with each HP t. Atk, Spe and SpA are free of HP, so they enter
  // only through the least total cost they need.
  struct Joint {
    TSet s[6];
    TSet def_row[TSet::N], spd_row[TSet::N];
    int free_min = 0; // least cost of Atk, Spe and SpA; > BUDGET if one is empty

    Joint(const FineStats& f, const World& w) {
      const std::array<StatKey, 6> k = f.keys(w);
      for (const StatId st : STAT_IDS) s[size_t(st)] = f.set(k[size_t(st)]);
      const Grid gd = f.grid(k[size_t(StatId::Def)]), gs = f.grid(k[size_t(StatId::SpD)]);
      for (int h = 0; h < TSet::N; ++h) {
        const bool hp = s[0].contains(uint8_t(h));
        def_row[h] = hp ? s[size_t(StatId::Def)] & gd.rows[h] : TSet::none();
        spd_row[h] = hp ? s[size_t(StatId::SpD)] & gs.rows[h] : TSet::none();
      }
      for (const StatId st : {StatId::Atk, StatId::Spe, StatId::SpA}) {
        const TSet& x = s[size_t(st)];
        free_min += x.empty() ? BUDGET + 1 : cost(x.min());
      }
    }

    // The points HP t = h leaves for Def and SpD after HP and the free
    // stats' least, or -1 if no Def or SpD fits the row.
    int coupled_min(int h) const {
      if (def_row[h].empty() || spd_row[h].empty()) return -1;
      return cost(uint8_t(h)) + cost(def_row[h].min()) + cost(spd_row[h].min());
    }

    // The least cost of HP, Def and SpD together, > BUDGET if none.
    int hp_min() const {
      int best = BUDGET + 1;
      for (int h = 0; h < TSet::N; ++h) {
        const int c = coupled_min(h);
        if (c >= 0 && c < best) best = c;
      }
      return best;
    }

    bool feasible() const { return free_min + hp_min() <= BUDGET; }

    // hist[c]: the t in x with cost c.
    static std::array<uint64_t, MAX_COST + 1> hist(const TSet& x) {
      std::array<uint64_t, MAX_COST + 1> out{};
      x.each([&](uint8_t t) { ++out[cost(t)]; });
      return out;
    }
    // a * b, truncated at BUDGET.
    template <size_t A, size_t B> static std::array<uint64_t, BUDGET + 1> conv(const std::array<uint64_t, A>& a,
                                                                                const std::array<uint64_t, B>& b) {
      std::array<uint64_t, BUDGET + 1> out{};
      for (size_t i = 0; i < A; ++i)
        if (a[i])
          for (size_t j = 0; j < B && i + j <= BUDGET; ++j) out[i + j] += a[i] * b[j];
      return out;
    }

    uint64_t count() const {
      if (!feasible()) return 0;
      const auto free = conv(conv(hist(s[size_t(StatId::Atk)]), hist(s[size_t(StatId::Spe)])),
                             hist(s[size_t(StatId::SpA)]));
      std::array<uint64_t, BUDGET + 1> below{}; // below[c]: free vectors costing at most c
      uint64_t run = 0;
      for (int c = 0; c <= BUDGET; ++c) below[c] = run += free[c];
      uint64_t total = 0;
      for (int h = 0; h < TSet::N; ++h) {
        if (coupled_min(h) < 0) continue;
        const auto pair = conv(hist(def_row[h]), hist(spd_row[h]));
        for (int c = 0; c + cost(uint8_t(h)) <= BUDGET; ++c)
          if (pair[c]) total += pair[c] * below[BUDGET - cost(uint8_t(h)) - c];
      }
      return total;
    }

    Projection project() const {
      Projection p;
      const int hmin = hp_min();
      if (free_min + hmin > BUDGET) return p;
      // A free stat's t fits with the other two free stats' least and HP,
      // Def and SpD's least.
      for (const StatId st : {StatId::Atk, StatId::Spe, StatId::SpA}) {
        const TSet& x = s[size_t(st)];
        p.t[size_t(st)] = x & TSet::within(BUDGET - hmin - (free_min - cost(x.min())));
      }
      // Def's t at row h fits with HP's cost, SpD's least in the row and
      // the free least; likewise SpD's.
      for (int h = 0; h < TSet::N; ++h) {
        const int c = coupled_min(h);
        if (c < 0 || c + free_min > BUDGET) continue;
        const int left = BUDGET - free_min - cost(uint8_t(h));
        p.def.rows[h] = def_row[h] & TSet::within(left - cost(spd_row[h].min()));
        p.spd.rows[h] = spd_row[h] & TSet::within(left - cost(def_row[h].min()));
        p.t[size_t(StatId::HP)].add(uint8_t(h));
        p.t[size_t(StatId::Def)] |= p.def.rows[h];
        p.t[size_t(StatId::SpD)] |= p.spd.rows[h];
      }
      return p;
    }
  };
};

} // namespace birch
