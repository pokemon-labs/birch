// Speed's evidence in an update: the orders its log shows that hoenn
// decides by Speed (effects.hpp's speed(), speed_order and log_order;
// mechanics.hpp's first, replacement_order and end_of_turn), found from
// the Obs alone, for the stat models' Speed rules.
//
// Each order says `first`'s Speed was at least the other's (closed: a tie
// goes either way) at the message `at`, before which the tracker reads the
// battle's state (Bookkeeping's per-message hook):
//   - Moves: both actives' first Move lines, neither called ([from]), with
//     equal table priority (first: priority, then Speed). Read at the
//     update's start, where hoenn computes the Speeds. Not when the second
//     was Encored before its line: Encore replaces the move it chose, whose
//     priority set the order (a Focus Punch Encored into Substitute).
//   - Replacements: both actives fainted at the update's start and both
//     sides switch in it (replacement_order): the fainted Pokémon's stored
//     Speed, no stage, paralysis, weather or item. Not when either side
//     switched in the update before: a replacement that fainted to Spikes
//     is asked again while the other waits, and its new choice goes first
//     (mechanics.hpp's `pending`, Showdown's commitChoices).
//   - Residuals: the first per-Pokémon residual line and a later one of the
//     other side (battler_pass: with unequal Speeds every stage of the
//     faster's, then the other's; a tie draws per stage). Read at the
//     first residual line, before which nothing changes a Speed: the
//     residual Speeds are taken before any of them.
//   - Weather: sand or hail hurting both, by the same residual Speeds.
//
// Quick Claw is ignored (the user's, 2026-10-30), as is everything hoenn
// orders by Speed that isn't above: the start's and a double
// replacement's switch-in effects, Focus Punch's charge lines, Wish, the
// future attacks, Perish Song's counts, the lock and Disable residuals,
// White Herb, Forecast, Damp, Uproar against Insomnia. Not found either:
// an order where one side's line is missing (a Pokémon KOed before it
// acts, a `|cant|`, a confusion self-hit), since its priority is unknown.
//
// The per-Pokémon residual lines recognised: Ingrain, Rain Dish, Shed Skin,
// Speed Boost, Leftovers, Leech Seed's damage (on the seeded Pokémon, whose
// pass it is), poison, burn, Nightmare, Curse and a bind's damage. The
// residual phase starts at the first of those, sand or hail damage, or a
// weather's upkeep or end; each appears only there.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "data.hpp"
#include "obs.hpp"
#include "protocol.hpp"

namespace birch {

struct SpeedOrder {
  enum class Kind : uint8_t { Moves, Replacements, Residuals, Weather };
  Kind kind;
  hoenn::Player first;
  size_t at; // the message before which the Speeds are read
};

namespace order {

using hoenn::protocol::ArgType;
namespace pr = hoenn::protocol;

// A per-Pokémon residual's line (battler_stage), whose pass is id(0)'s.
constexpr bool battler_residual(const Obs& o) {
  switch (o.type) {
  case ArgType::Damage: {
    const pr::Damage d = pr::Damage(o.u8(6));
    return d == pr::Damage::Poison || d == pr::Damage::Burn || d == pr::Damage::LeechSeed ||
           d == pr::Damage::Nightmare || d == pr::Damage::Curse || d == pr::Damage::Bound;
  }
  case ArgType::Heal: {
    const pr::Heal h = pr::Heal(o.u8(6));
    if (h == pr::Heal::Ingrain) return true;
    if (h == pr::Heal::Item) return hoenn::Item(o.u8(7)) == hoenn::Item::Leftovers;
    if (h == pr::Heal::Ability) return hoenn::Ability(o.u8(7)) == hoenn::Ability::RainDish;
    return false;
  }
  case ArgType::Activate:
    return pr::Activate(o.u8(1)) == pr::Activate::Ability && hoenn::Ability(o.u8(2)) == hoenn::Ability::ShedSkin;
  case ArgType::Ability:
    return hoenn::Ability(o.u8(1)) == hoenn::Ability::SpeedBoost && pr::AbilityFrom(o.u8(2)) == pr::AbilityFrom::Boost;
  default: return false;
  }
}

constexpr bool weather_damage(const Obs& o) {
  if (o.type != ArgType::Damage) return false;
  const pr::Damage d = pr::Damage(o.u8(6));
  return d == pr::Damage::Sandstorm || d == pr::Damage::Hail;
}

constexpr bool weather_upkeep(const Obs& o) {
  return o.type == ArgType::Weather &&
         (hoenn::Weather(o.u8(0)) == hoenn::Weather::None || pr::WeatherFrom(o.u8(1)) == pr::WeatherFrom::Upkeep);
}

constexpr bool residual(const Obs& o) { return battler_residual(o) || weather_damage(o) || weather_upkeep(o); }

} // namespace order

// The orders in one update, after `previous` (empty for the first).
// `fainted[i]`: player i's active had fainted at the update's start
// (Bookkeeping's state there).
inline std::vector<SpeedOrder> speed_orders(std::span<const Obs> update, std::span<const Obs> previous,
                                            const bool fainted[2]) {
  using hoenn::Player;
  using hoenn::protocol::ArgType;
  namespace pr = hoenn::protocol;
  std::vector<SpeedOrder> out;

  // Moves: each side's first Move line, before the residuals.
  std::optional<size_t> residual_at;
  std::optional<size_t> first_move[2];
  std::optional<size_t> first_switch[2];
  std::optional<size_t> encored[2];
  for (size_t i = 0; i < update.size(); ++i) {
    const Obs& o = update[i];
    if (order::residual(o)) {
      residual_at = i;
      break;
    }
    const uint8_t p = uint8_t(o.id(0).player());
    if (o.type == ArgType::Move && !first_move[p]) first_move[p] = i;
    if (o.type == ArgType::Switch && !first_switch[p]) first_switch[p] = i;
    if (o.type == ArgType::Start && pr::Start(o.u8(1)) == pr::Start::Encore && !encored[p]) encored[p] = i;
  }
  if (first_move[0] && first_move[1]) {
    const Obs& a = update[*first_move[0]];
    const Obs& b = update[*first_move[1]];
    const bool called = hoenn::protocol::MoveFrom(a.u8(4)) == hoenn::protocol::MoveFrom::From ||
                        hoenn::protocol::MoveFrom(b.u8(4)) == hoenn::protocol::MoveFrom::From;
    const uint8_t second = *first_move[0] < *first_move[1] ? 1 : 0;
    const bool reencored = encored[second] && *encored[second] < *first_move[second];
    if (!called && !reencored && hoenn::get(a.move(1)).priority == hoenn::get(b.move(1)).priority) {
      out.push_back({SpeedOrder::Kind::Moves, second == 1 ? Player::P1 : Player::P2, 0});
    }
  }
  const bool reasked = std::any_of(previous.begin(), previous.end(),
                                   [](const Obs& o) { return o.type == ArgType::Switch; });
  if (fainted[0] && fainted[1] && first_switch[0] && first_switch[1] && !reasked) {
    out.push_back(
        {SpeedOrder::Kind::Replacements, *first_switch[0] < *first_switch[1] ? Player::P1 : Player::P2, 0});
  }

  if (!residual_at) return out;
  std::optional<Player> battler, weather;
  bool battler_done = false, weather_done = false;
  for (size_t i = *residual_at; i < update.size(); ++i) {
    const Obs& o = update[i];
    if (o.type == ArgType::Turn) break;
    const bool b = order::battler_residual(o), w = order::weather_damage(o);
    if (!b && !w) continue;
    const Player p = o.id(0).player();
    std::optional<Player>& seen = b ? battler : weather;
    bool& done = b ? battler_done : weather_done;
    if (done) continue;
    if (!seen) {
      seen = p;
    } else if (*seen != p) {
      out.push_back({b ? SpeedOrder::Kind::Residuals : SpeedOrder::Kind::Weather, *seen, *residual_at});
      done = true;
    }
  }
  return out;
}

} // namespace birch
