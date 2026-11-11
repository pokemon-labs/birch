// Feeds one player's CoarseStats (stats_coarse.hpp), one per foe Pokémon,
// from that player's view of the log and their requests (CLAUDE.md, the
// coarse model's plan, 2026-10-30). Atk, SpA, the bulk products and Speed.
// Draft, not approved.
//
// Per update, in place of Bookkeeping::update: tracker.update(obs, history,
// bk) applies the update to `bk` and, before each damage message that is a
// rolled hit between the actives (log_hits.hpp), builds the hit's
// DamageArgs from bk's state there (`hit_args`) and narrows:
//   - the foe's hit on us: as_attacker, with the HP we lost (exact in our
//     view), capped (a lower bound only) on a KO, when Endure or Focus
//     Band held, or False Swipe left us at 1 HP;
//   - our hit on the foe: as_defender, with its percent before and after;
//     not when Endure or Focus Band held, nor False Swipe's.
// And max HP from the HP changes log_hp.hpp finds (Substitute's cost on the
// foe; our fixed damage or Endeavor on it, not when Endure or Focus Band
// held): CoarseStats' hp_lost and hp_left, with its percent before and
// after (Endeavor: left at our HP, exact in our view).
// And Speed from the orders the update shows (log_order.hpp), each read
// with bk's state before its message: the foe's Speed as hoenn's speed()
// computes it (a scratch Battle with its stat, ability and item written in)
// was at least ours, or at most; a replacement order compares the stored
// Speeds. Our Speed gets both ways of a foe's unknown ability (Cloud Nine
// or Air Lock may cancel our Swift Swim or Chlorophyll). Quick Claw is
// ignored (the user's, 2026-10-30).
// Then, per foe Pokémon given evidence in the update, CoarseStats::budget:
// the shared EV budget across its stats (the user's, 2026-11-10).
//
// After each request, tracker.request(r, bk) keeps our side's stats, base
// ability and item by party position (bk numbers our side by party
// position, and the request lists it in SLOT order).
//
// Our side reads from the request (stats; ability and item unless bk's
// current ones are known), the field and both sides' boosts, types,
// statuses and volatiles from bk. The foe's item and ability are its keys'
// unless bk shows the current ones (then every key reads the hit with them,
// which is sound: a stat doesn't depend on its holder's item or ability).
//
// Skipped, as no evidence (sound, looser): moves whose power isn't their
// table power (stats_fine.hpp's table_power: Hidden Power, Return, Weather
// Ball, Rollout, ...); either active transformed; an ability bk shows as
// None (moved by Skill Swap or Transform unnamed); Gust, Twister,
// Earthquake, Magnitude, Surf and Whirlpool when the defender's last action
// was Fly, Bounce, Dig or Dive's charge (bk doesn't track Volatiles::kind).
// Speed's are log_order.hpp's, and either active transformed.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <optional>
#include <span>
#include <vector>

#include "bookkeeping.hpp"
#include "effects.hpp"
#include "formats.hpp"
#include "model/damage_args.hpp"
#include "model/log_hits.hpp"
#include "model/log_hp.hpp"
#include "model/log_order.hpp"
#include "model/stats_coarse.hpp"
#include "model/stats_fine.hpp"
#include "request_data.hpp"

namespace birch {

// Our Pokémon as the latest request showed it.
struct OwnPokemon {
  bool known = false;
  hoenn::Stats stats{};
  hoenn::Ability ability = hoenn::Ability::None;
  hoenn::Item item = hoenn::Item::None;
};

// A hit as computed, with what of the foe's side the keys fill in.
struct HitArgs {
  DamageArgs args;
  bool item_known = false;    // the foe's current item, from bk
  bool ability_known = false; // the foe's current ability, from bk
  bool pinch_unsure = false;  // the foe attacks and its percent doesn't tell
};

namespace coarse {

constexpr bool doubled_on_semi_invulnerable(hoenn::Move m) {
  using hoenn::Move;
  return m == Move::Gust || m == Move::Twister || m == Move::Earthquake || m == Move::Magnitude || m == Move::Surf ||
         m == Move::Whirlpool;
}

// Whether `p`'s last action in the history is a two-turn move's charge that
// leaves it semi-invulnerable.
constexpr bool maybe_semi_invulnerable(const History& history, hoenn::Player p) {
  using hoenn::protocol::ArgType;
  const Obs* o = history.find_back([p](const Obs& m) {
    return (m.type == ArgType::Prepare || m.type == ArgType::Move || m.type == ArgType::Switch ||
            m.type == ArgType::Drag) &&
           m.id(0).player() == p;
  });
  if (!o || o->type != ArgType::Prepare) return false;
  const hoenn::Move m = o->move(1);
  using hoenn::Move;
  return m == Move::Fly || m == Move::Bounce || m == Move::Dig || m == Move::Dive;
}

} // namespace coarse

// The DamageArgs of `attacker`'s hit with `move` on the other active, as
// bk shows the battle to `us`, with our side from `own` (by party
// position). The foe's stat, and its item and ability unless known, are
// left for the keys. Empty when the hit is skipped (the header's list).
inline std::optional<HitArgs> hit_args(const Bookkeeping& bk, hoenn::Player us,
                                       const std::array<OwnPokemon, 6>& own, hoenn::Player attacker,
                                       hoenn::Move move, bool crit, const History& history) {
  using hoenn::Ability;
  if (!table_power(move)) return std::nullopt;
  const hoenn::Player defender = hoenn::foe(attacker);
  if (coarse::doubled_on_semi_invulnerable(move) && coarse::maybe_semi_invulnerable(history, defender)) {
    return std::nullopt;
  }
  const hoenn::Side& as = bk.battle.side(attacker);
  const hoenn::Side& ds = bk.battle.side(defender);
  const hoenn::ActivePokemon& aa = as.active;
  const hoenn::ActivePokemon& da = ds.active;
  if (aa.volatiles.transformed || da.volatiles.transformed) return std::nullopt;
  const hoenn::Pokemon& am = as.pokemon[as.order[0] - 1];
  const hoenn::Pokemon& dm = ds.pokemon[ds.order[0] - 1];

  HitArgs h;
  DamageArgs& a = h.args;
  const hoenn::Hit hit = hoenn::Hit::of(move);
  a.move = move;
  a.power = hit.power;
  a.type = hit.type;
  a.crit = crit;
  const bool physical = a.physical();
  const StatId atk_stat = physical ? StatId::Atk : StatId::SpA;
  const StatId def_stat = physical ? StatId::Def : StatId::SpD;

  // The current ability and item: bk's when it shows them, else ours from
  // the request, or the foe's keys'.
  const auto ability = [&](const hoenn::ActivePokemon& active, bool ours,
                           const OwnPokemon& o) -> std::optional<Ability> {
    if (active.ability == Ability::None) return std::nullopt;
    if (active.ability != Bookkeeping::UNKNOWN_ABILITY) return active.ability;
    if (ours) return o.ability;
    return Ability::None; // the key's
  };
  const auto item = [&](const hoenn::Pokemon& mon, bool ours, const OwnPokemon& o) {
    if (mon.item != Bookkeeping::UNKNOWN_ITEM) return mon.item;
    return ours ? o.item : hoenn::Item::None; // the key's
  };

  const bool we_attack = attacker == us;
  const OwnPokemon& o = own[(we_attack ? as.order[0] : ds.order[0]) - 1];
  if (!o.known) return std::nullopt;
  const std::optional<Ability> atk_ability = ability(aa, we_attack, o);
  const std::optional<Ability> def_ability = ability(da, !we_attack, o);
  if (!atk_ability || !def_ability) return std::nullopt;
  const hoenn::ActivePokemon& foe_active = we_attack ? da : aa;
  const hoenn::Pokemon& foe_mon = we_attack ? dm : am;
  h.ability_known = foe_active.ability != Bookkeeping::UNKNOWN_ABILITY;
  h.item_known = foe_mon.item != Bookkeeping::UNKNOWN_ITEM;

  a.level = am.level;
  a.atk = we_attack ? (physical ? o.stats.atk : o.stats.spa) : 0;
  a.atk_stage = physical ? aa.boosts.atk : aa.boosts.spa;
  a.atk_types = {aa.types[0], aa.types[1]};
  a.atk_ability = *atk_ability;
  a.atk_item = item_class(atk_stat, item(am, we_attack, o), aa.species);
  a.atk_status = am.status;
  if (we_attack) {
    a.pinch = am.hp <= am.stats.hp / 3;
  } else {
    // Its HP is a percent, ceil(100 hp / max): a third or less shows as
    // 34% at most, and 24% or less is a third or less from max HP 8 up.
    a.pinch = am.hp < 25;
    h.pinch_unsure = am.hp >= 25 && am.hp <= 34;
  }
  a.charged_up = aa.volatiles.charged_up;
  a.flash_fire = aa.volatiles.flash_fire;

  a.def = we_attack ? 0 : (physical ? o.stats.def : o.stats.spd);
  a.def_stage = physical ? da.boosts.def : da.boosts.spd;
  a.def_types = {da.types[0], da.types[1]};
  a.def_ability = *def_ability;
  a.def_item = item_class(def_stat, item(dm, !we_attack, o), da.species);
  a.def_status = dm.status;
  a.def_minimized = da.volatiles.minimized;

  // Cloud Nine and Air Lock: ours, or the foe's when shown; the keys' in
  // CoarseStats.
  const auto suppresses = [](Ability x) { return x == Ability::CloudNine || x == Ability::AirLock; };
  a.weather = suppresses(a.atk_ability) || suppresses(a.def_ability) ? hoenn::Weather::None : bk.battle.field.weather;
  a.screen = (physical ? ds.conditions.reflect : ds.conditions.light_screen) != 0;
  for (const hoenn::Side& s : bk.battle.sides) {
    a.mud_sport += s.active.volatiles.mud_sport;
    a.water_sport += s.active.volatiles.water_sport;
  }
  return h;
}

struct CoarseTracker {
  hoenn::Player us = hoenn::Player::P1;
  Format format = Format::OU;
  // Our side by party position, from the latest request.
  std::array<OwnPokemon, 6> own{};
  // The foe's Pokémon by bk's numbering (first appearance), made when first
  // hit or hitting.
  std::map<uint8_t, CoarseStats> foes;
  // Evidence fed per foe Pokémon: hits for Atk, SpA (as attacker), Def,
  // SpD (as defender); orders for Spe.
  std::map<uint8_t, std::array<uint32_t, 5>> fed;
  // HP changes fed per foe Pokémon, for max HP.
  std::map<uint8_t, uint32_t> hp_fed;
  // HP changes fed, by LogHpLoss::Kind (for tests).
  std::array<uint64_t, 3> hp_kinds_fed{};
  // Orders fed, by SpeedOrder::Kind (for tests).
  std::array<uint64_t, 4> orders_fed{};
  // The orders found in the latest update (for tests).
  std::vector<SpeedOrder> last_orders;
  // The hits fed in the latest update, as fed (for tests).
  struct Fed {
    LogHit hit;
    uint8_t position; // the foe Pokémon's
    HitArgs args;
    uint16_t before;  // the target's HP before, as shown
    bool capped;
  };
  std::vector<Fed> last;
  HitFinder finder;
  HpLossFinder hp_finder;
  // The foe Pokémon given evidence in this update.
  std::set<uint8_t> touched;

  CoarseTracker() = default;
  CoarseTracker(hoenn::Player p, Format f) : us(p), format(f) {}

  void request(const RequestData& r, const Bookkeeping& bk) {
    const hoenn::Side& side = bk.battle.side(us);
    for (uint8_t i = 0; i < r.size; ++i) {
      OwnPokemon& o = own[side.order[i] - 1];
      o.known = true;
      o.stats = r.side[i].stats;
      o.ability = r.side[i].base_ability;
      o.item = r.side[i].item;
    }
  }

  CoarseStats& stats(const hoenn::Battle& battle, uint8_t position) {
    touched.insert(position);
    const auto it = foes.find(position);
    if (it != foes.end()) return it->second;
    const hoenn::Pokemon& p = battle.side(hoenn::foe(us)).pokemon[position - 1];
    return foes.emplace(position, CoarseStats(p.species, p.level, format)).first->second;
  }

  void update(const std::vector<Obs>& latest, std::span<const std::vector<Obs>> history, Bookkeeping& bk) {
    finder.begin();
    hp_finder.begin();
    last.clear();
    bool fainted[2];
    for (const hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
      const hoenn::Side& s = bk.battle.side(p);
      fainted[uint8_t(p)] = s.order[0] != 0 && s.get(1).fainted();
    }
    const std::vector<SpeedOrder> orders =
        speed_orders(latest, history.empty() ? std::span<const Obs>() : std::span<const Obs>(history.back()), fainted);
    std::vector<hoenn::Battle> at(orders.size());
    size_t i = 0;
    bk.update(latest, history, [&](const Obs& o, const History& h) {
      for (size_t j = 0; j < orders.size(); ++j) {
        if (orders[j].at == i) at[j] = bk.battle;
      }
      ++i;
      const std::optional<LogHit> hit = finder.see(o);
      if (hit) feed(*hit, bk, h);
      if (const std::optional<LogHpLoss> l = hp_finder.see(o)) feed(*l, bk);
    });
    last_orders = orders;
    for (size_t j = 0; j < orders.size(); ++j) feed(orders[j], at[j]);
    // The budget across each foe Pokémon's stats, once its evidence is in
    // (the others' bounds are unchanged, so already at its fixpoint).
    for (const uint8_t pos : touched) foes.at(pos).budget();
    touched.clear();
  }

private:
  void feed(const LogHit& hit, const Bookkeeping& bk, const History& history) {
    const hoenn::Side& ds = bk.battle.side(hoenn::foe(hit.attacker));
    if (ds.order[0] != hit.target.position()) return;
    const std::optional<HitArgs> h = hit_args(bk, us, own, hit.attacker, hit.move, hit.crit, history);
    if (!h) return;
    const uint16_t before = ds.pokemon[hit.target.position() - 1].hp;
    if (hit.hp > before) return;
    const bool physical = h->args.physical();
    if (hit.attacker != us) {
      const uint8_t pos = bk.battle.side(hit.attacker).order[0];
      // A hit leaves the HP it had only through Endure or Focus Band (both
      // shown) or False Swipe (silent, at 1 HP).
      const bool capped = hit.hp == 0 || hit.guarded || (hit.move == hoenn::Move::FalseSwipe && hit.hp == 1);
      stats(bk.battle, pos).as_attacker(h->args, uint16_t(before - hit.hp), capped, h->item_known, h->ability_known,
                                 h->pinch_unsure);
      fed[pos][physical ? 0 : 1]++;
      last.push_back({hit, pos, *h, before, capped});
    } else {
      if (hit.guarded || hit.move == hoenn::Move::FalseSwipe) return;
      const uint8_t pos = hit.target.position();
      stats(bk.battle, pos).as_defender(h->args, uint8_t(before), uint8_t(hit.hp), h->item_known, h->ability_known);
      fed[pos][physical ? 2 : 3]++;
      last.push_back({hit, pos, *h, before, false});
    }
  }

  // An HP change's evidence, read in bk's state before its message.
  void feed(const LogHpLoss& l, const Bookkeeping& bk) {
    const hoenn::Player them = hoenn::foe(us);
    if (l.target.player() != them || l.guarded) return;
    const hoenn::Side& theirs = bk.battle.side(them);
    const uint8_t pos = theirs.order[0];
    if (pos == 0 || pos != l.target.position()) return;
    const uint16_t before = theirs.pokemon[pos - 1].hp;
    if (l.hp > before || before > 100) return;
    const uint8_t b = uint8_t(before), a = uint8_t(l.hp);
    const hoenn::Side& ours = bk.battle.side(us);
    switch (l.kind) {
    case LogHpLoss::Kind::Substitute:
      stats(bk.battle, pos).hp_lost(b, a, [](uint16_t h) { return std::max<uint32_t>(h / 4u, 1u); });
      break;
    case LogHpLoss::Kind::Fixed: {
      if (ours.order[0] == 0) return;
      const uint16_t d = fixed_damage(l.move, ours.get(1).level);
      stats(bk.battle, pos).hp_lost(b, a, [d](uint16_t) { return uint32_t(d); });
      break;
    }
    case LogHpLoss::Kind::Endeavor:
      if (ours.order[0] == 0) return;
      stats(bk.battle, pos).hp_left(b, a, ours.get(1).hp);
      break;
    }
    fed[pos]; // held for every foe Pokémon with evidence
    hp_fed[pos]++;
    hp_kinds_fed[uint8_t(l.kind)]++;
  }

  // An order's evidence, read in `b`, bk's state before its message.
  void feed(const SpeedOrder& e, hoenn::Battle b) {
    using hoenn::Ability;
    const hoenn::Player them = hoenn::foe(us);
    hoenn::Side& ours = b.side(us);
    hoenn::Side& theirs = b.side(them);
    if (ours.order[0] == 0 || theirs.order[0] == 0) return;
    const uint8_t pos = theirs.order[0];
    const OwnPokemon& o = own[ours.order[0] - 1];
    if (!o.known) return;
    const bool foe_first = e.first == them;
    if (e.kind == SpeedOrder::Kind::Replacements) {
      stats(b, pos).speed_order([](const StatKey&, uint16_t v) { return uint32_t(v); }, foe_first, o.stats.spe);
      fed[pos][4]++;
      orders_fed[uint8_t(e.kind)]++;
      return;
    }
    hoenn::ActivePokemon& oa = ours.active;
    hoenn::ActivePokemon& fa = theirs.active;
    if (oa.volatiles.transformed || fa.volatiles.transformed) return;
    if (oa.ability == Ability::None || fa.ability == Ability::None) return;
    if (oa.ability == Bookkeeping::UNKNOWN_ABILITY) oa.ability = o.ability;
    if (ours.get(1).item == Bookkeeping::UNKNOWN_ITEM) ours.get(1).item = o.item;
    oa.stats.spe = o.stats.spe;

    // Ours, both ways of the foe's ability if unknown.
    const bool ability_known = fa.ability != Bookkeeping::UNKNOWN_ABILITY;
    const bool item_known = theirs.get(1).item != Bookkeeping::UNKNOWN_ITEM;
    const Ability foe_ability = fa.ability;
    const hoenn::Item foe_item = theirs.get(1).item;
    uint32_t lo, hi;
    if (ability_known) {
      lo = hi = hoenn::detail::speed(b, us);
    } else {
      fa.ability = Ability::None;
      lo = hi = hoenn::detail::speed(b, us);
      fa.ability = Ability::CloudNine;
      const uint32_t s = hoenn::detail::speed(b, us);
      lo = std::min(lo, s);
      hi = std::max(hi, s);
    }
    const auto speed = [&](const StatKey& k, uint16_t v) {
      fa.ability = ability_known ? foe_ability : k.ability;
      theirs.get(1).item = item_known ? foe_item : k.item;
      fa.stats.spe = v;
      return hoenn::detail::speed(b, them);
    };
    stats(b, pos).speed_order(speed, foe_first, foe_first ? lo : hi);
    fed[pos][4]++;
    orders_fed[uint8_t(e.kind)]++;
  }
};

} // namespace birch
