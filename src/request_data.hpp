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
//   whether it's disabled, or one entry with no PP: a lock or Recharge
//   (getMoveRequestData:1105, getMoves:986), or Struggle when no move is
//   usable (getMoves returns none, getMoveRequestData:1124). A lock always
//   says `trapped`, with or without a Pokémon to switch to (:1137). (Gen 3
//   has no semi-lock: no gen 3 effect has onSemiLockMove.) A disable whose
//   source is hidden (Imprison, Showdown's 'hidden') shows as usable. With a
//   Pokémon to switch to: `trapped` for a known trap (a trapping move,
//   Ingrain, and gen 3's Shadow Tag, which traps openly:
//   mods/gen3/abilities.ts:170), else `maybeTrapped`
//   when the foe's species has a trapping ability that would hold us, its
//   true one or not (battle.ts:1726-1757). `maybeDisabled` (and so
//   `maybeLocked`, pokemon.ts:1121) while the foe's Imprison is up
//   (moves.ts:9509), whether or not it shares a move.
//
// Showdown accepts a choice the request allows, then rejects it with an
// error and an `update` request when it was hidden-illegal (side.ts:731-760,
// 985-1000): a switch under a hidden trap, a move under the foe's Imprison.
// battle_data.hpp emulates that, setting `update`.
// - `forceSwitch` for a replacement, `wait` while the foe replaces.

#pragma once

#include <cstdint>

#include "data.hpp"
#include "mechanics.hpp"
#include "view.hpp"

namespace birch {

struct RequestData {
  enum Kind : uint8_t { Move_, Switch, Wait };

  struct ActiveMove {
    hoenn::Move id;
    uint8_t pp;
    uint8_t maxpp;
    bool disabled;
  };

  struct Active {
    ActiveMove moves[4];
    // One move with no PP: the locked move, Struggle, or Recharge
    // (moves[0].id None).
    bool locked;
    bool recharge;
    bool trapped;
    bool maybe_trapped;
    bool maybe_disabled;
    bool maybe_locked;
  };

  struct Pokemon {
    hoenn::Species species;
    uint8_t level;
    hoenn::Gender gender;
    uint16_t hp;
    uint16_t max_hp;
    hoenn::Status status; // as the text shows it (view.hpp's view_status)
    bool active;
    hoenn::Stats stats;   // baseStoredStats; `hp` is max_hp
    hoenn::Move moves[4]; // Hidden Power typed
    uint8_t power[4]; // Return's and Frustration's power, else 0
    hoenn::Ability base_ability;
    hoenn::Item item;
  };

  uint16_t rqid;
  Kind kind;
  bool update;   // re-sent after an error, with the rejected choice ruled out
  Active active; // Move_ only
  Pokemon side[6];
  uint8_t size;  // side's Pokémon
};

// The request Showdown would send `player` after an update that returned
// `result` (training: the truth is at hand). `rqid` is the caller's.
constexpr RequestData request_data(const hoenn::Battle& battle, hoenn::Player player, hoenn::Result result,
                                   uint16_t rqid = 0) {
  RequestData r{};
  r.rqid = rqid;
  const hoenn::Choice::Type type = result.request(player);
  r.kind = type == hoenn::Choice::Move     ? RequestData::Move_
           : type == hoenn::Choice::Switch ? RequestData::Switch
                                    : RequestData::Wait;
  const hoenn::Side& side = battle.side(player);
  for (uint8_t s = 1; s <= 6; s++) {
    const hoenn::Pokemon& p = side.get(s);
    if (p.species == hoenn::Species::None) continue;
    RequestData::Pokemon& q = r.side[r.size++];
    q.species = p.species;
    q.level = p.level;
    q.gender = p.personality.gender();
    q.hp = p.hp;
    q.max_hp = p.stats.hp;
    uint8_t status = p.status.bits;
    hoenn::protocol::detail::view_status(status);
    q.status = hoenn::Status{status};
    q.active = s == 1 && battle.turn != 0;
    q.stats = p.stats;
    const bool active = q.active;
    for (uint8_t i = 0; i < 4; i++) {
      q.moves[i] = active ? side.active.moves[i].id : p.moves[i].id;
      // basePowerCallback: floor(happiness * 10 / 25) || 1.
      const auto power = [](int h) { return uint8_t(h * 10 / 25 ? h * 10 / 25 : 1); };
      if (q.moves[i] == hoenn::Move::Return) q.power[i] = power(p.happiness);
      if (q.moves[i] == hoenn::Move::Frustration) q.power[i] = power(255 - p.happiness);
    }
    q.base_ability = p.ability;
    q.item = p.item;
  }
  if (r.kind != RequestData::Move_) return r;

  const hoenn::ActivePokemon& a = side.active;
  RequestData::Active& act = r.active;
  bool can_switch = false;
  for (uint8_t s = 2; s <= 6; s++) {
    const hoenn::Pokemon& p = side.get(s);
    can_switch |= p.species != hoenn::Species::None && !p.fainted();
  }
  const hoenn::ActivePokemon& f = battle.side(foe(player)).active;
  act.maybe_disabled = act.maybe_locked = f.volatiles.imprisoned_others;
  if (hoenn::detail::forced(a)) {
    act.locked = true;
    act.trapped = true;
    act.recharge = a.volatiles.kind == hoenn::Volatiles::Kind::Recharge;
    if (!act.recharge) act.moves[0].id = a.volatiles.locked_move;
    return r;
  }
  // usable_moves without Imprison, which Showdown hides.
  hoenn::Battle copy = battle;
  copy.side(hoenn::foe(player)).active.volatiles.imprisoned_others = false;
  const uint8_t usable = hoenn::detail::usable_moves(copy, player);
  if (usable == 0) {
    act.locked = true;
    act.moves[0].id = hoenn::Move::Struggle;
  } else {
    for (uint8_t i = 0; i < 4; i++) {
      const hoenn::MoveSlot& ms = a.moves[i];
      if (ms.id == hoenn::Move::None) continue;
      act.moves[i] = {ms.id, ms.pp, hoenn::max_pp(ms.id), !(usable & (1 << i))};
    }
  }
  if (!can_switch) return r;
  act.trapped = a.volatiles.trapped() || a.volatiles.rooted || f.ability == hoenn::Ability::ShadowTag;
  if (act.trapped) return r;
  // Assumes our type is known (Showdown's knownType), so a type change the
  // foe hasn't seen isn't modelled.
  const auto holds = [&](hoenn::Ability ability) {
    switch (ability) {
    case hoenn::Ability::ShadowTag: return a.ability != hoenn::Ability::ShadowTag;
    case hoenn::Ability::ArenaTrap:
      return !hoenn::detail::has_type(a, hoenn::Type::Flying) && a.ability != hoenn::Ability::Levitate;
    case hoenn::Ability::MagnetPull: return hoenn::detail::has_type(a, hoenn::Type::Steel);
    default: return false;
    }
  };
  const hoenn::SpeciesData& sp = get(f.species);
  act.maybe_trapped = holds(f.ability) || holds(sp.abilities[0]) || holds(sp.abilities[1]);
  return r;
}

} // namespace birch
