// Everything in Showdown's Gen 3 singles |request| JSON, typed: enums and
// numbers where the JSON has names. The ladder fills it from the JSON, and
// training from the true battle (`request_data`), so the tracker reads one
// struct either way.
//
// Showdown's fields (sim/side.ts getRequestData, sim/pokemon.ts
// getMoveRequestData, getSwitchRequestData:1153, getMoves:964):
//
// - `side.pokemon` in Showdown's order, which puts the active Pokémon first
//   and swaps on every switch: hoenn's SLOT order. `stats` are
//   baseStoredStats (a Transform doesn't change them). `moves` are the
//   Pokémon's current ones (a Transform's or a Mimic's included), Hidden
//   Power with its type, Return and Frustration with their power.
//   `baseAbility` (gen 3 sends no current ability) and `item`.
// - `active[0]` for a move request: each move slot's PP, max PP and
//   whether it's disabled, or one locked entry with no PP (a lock or
//   Recharge). A disable whose source is hidden (Imprison, Showdown's
//   'hidden') shows as usable. `trapped` is known trapping, `maybeTrapped`
//   a trapping ability the player can't see.
// - `forceSwitch` for a replacement, `wait` while the foe replaces.

#pragma once

#include <cstdint>

#include "data.hpp"
#include "mechanics.hpp"
#include "view.hpp"

namespace birch {

using namespace hoenn;

struct RequestData {
  enum Kind : uint8_t { Move_, Switch, Wait };

  struct ActiveMove {
    Move id;
    uint8_t pp;
    uint8_t maxpp;
    bool disabled;
  };

  struct Active {
    ActiveMove moves[4];
    // One move with no PP: the locked move, or Recharge (moves[0].id None).
    bool locked;
    bool recharge;
    bool trapped;
    bool maybe_trapped;
    bool maybe_disabled;
    bool maybe_locked;
  };

  struct Pokemon {
    Species species;
    uint8_t level;
    Gender gender;
    uint16_t hp;
    uint16_t max_hp;
    Status status; // as the text shows it (view.hpp's view_status)
    bool active;
    Stats stats;   // baseStoredStats; `hp` is max_hp
    Move moves[4]; // Hidden Power typed
    uint8_t power[4]; // Return's and Frustration's power, else 0
    Ability base_ability;
    Item item;
  };

  uint16_t rqid;
  Kind kind;
  Active active; // Move_ only
  Pokemon side[6];
  uint8_t size;  // side's Pokémon
};

// The request Showdown would send `player` after an update that returned
// `result` (training: the truth is at hand). `rqid` is the caller's.
constexpr RequestData request_data(const Battle& battle, Player player, Result result,
                                   uint16_t rqid = 0) {
  RequestData r{};
  r.rqid = rqid;
  const Choice::Type type = result.request(player);
  r.kind = type == Choice::Move     ? RequestData::Move_
           : type == Choice::Switch ? RequestData::Switch
                                    : RequestData::Wait;
  const Side& side = battle.side(player);
  for (uint8_t s = 1; s <= 6; s++) {
    const Pokemon& p = side.get(s);
    if (p.species == Species::None) continue;
    RequestData::Pokemon& q = r.side[r.size++];
    q.species = p.species;
    q.level = p.level;
    q.gender = p.personality.gender();
    q.hp = p.hp;
    q.max_hp = p.stats.hp;
    uint8_t status = p.status.bits;
    protocol::detail::view_status(status);
    q.status = Status{status};
    q.active = s == 1 && battle.turn != 0;
    q.stats = p.stats;
    const bool active = q.active;
    for (uint8_t i = 0; i < 4; i++) {
      q.moves[i] = active ? side.active.moves[i].id : p.moves[i].id;
      // basePowerCallback: floor(happiness * 10 / 25) || 1.
      const auto power = [](int h) { return uint8_t(h * 10 / 25 ? h * 10 / 25 : 1); };
      if (q.moves[i] == Move::Return) q.power[i] = power(p.happiness);
      if (q.moves[i] == Move::Frustration) q.power[i] = power(255 - p.happiness);
    }
    q.base_ability = p.ability;
    q.item = p.item;
  }
  if (r.kind != RequestData::Move_) return r;

  const ActivePokemon& a = side.active;
  RequestData::Active& act = r.active;
  if (hoenn::detail::forced(a)) {
    act.locked = true;
    act.recharge = a.volatiles.recharge;
    if (!act.recharge) act.moves[0].id = a.locked_move;
    return r;
  }
  // usable_moves without Imprison, which Showdown hides.
  Battle copy = battle;
  copy.side(foe(player)).active.volatiles.imprisoned_others = false;
  const uint8_t usable = hoenn::detail::usable_moves(copy, player);
  for (uint8_t i = 0; i < 4; i++) {
    const MoveSlot& ms = a.moves[i];
    if (ms.id == Move::None) continue;
    act.moves[i] = {ms.id, ms.pp, max_pp(ms.id), !(usable & (1 << i))};
  }
  act.trapped = a.volatiles.trapped() || a.volatiles.rooted;
  act.maybe_trapped = !act.trapped && hoenn::detail::trapped(battle, player);
  return r;
}

} // namespace birch
