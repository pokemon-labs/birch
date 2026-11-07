// The bookkeeping state as network input (draft, 2026-10-26; the user's
// go-ahead for additive bookkeeping input): what one player's Bookkeeping
// (bookkeeping.hpp) holds at a decision, flattened to STATE_FIELDS int16s,
// as encode() flattens the request. Sides are relative to the viewer: "ours"
// is the viewer's, "foe" the other.
//
// Layout:
//   field (FIELD_FIELDS): turn (clamped to 255), weather, weather_turns,
//     permanent, then per side, ours first: spikes, reflect, light_screen,
//     safeguard, mist, wish, future_sight.
//   2 actives, ours first (ACTIVE_FIELDS each): species (0 none), types
//     (2), boosts (7: atk, def, spe, spa, spd, acc, eva), the moves (4, as
//     the active has them: Mimic's and Transform's), disabled_move,
//     wrapped_move, then counters: taunt, perish_song, lock_on, first_turn,
//     stall, protect_uses, yawn, status_counter, stockpile, and the
//     Durations: confusion, disable, encore, binding, attacking; then the
//     flags (FLAGS bits, 16 per int16): infatuated, focus_energy,
//     transformed, substitute, escape_prevention, nightmare, cursed,
//     foresight, defense_curl, torment, leech_seed, minimized, charged_up,
//     rooted, imprisoned_others, mud_sport, water_sport, flash_fire.
//   the foe's 6 Pokémon by SLOT, the active first (MON_FIELDS each): exists
//     (within the team size), seen, species (0 unseen), level, hp, max_hp
//     (as the view shows them: percent/100), status (the raw byte), the
//     moves seen (4, 0 unseen).
// Our own Pokémon are the request's.

#pragma once

#include <cstdint>

#include "bookkeeping.hpp"

namespace birch {

inline constexpr size_t SIDE_CONDITIONS = 7;
inline constexpr size_t FIELD_FIELDS = 4 + 2 * SIDE_CONDITIONS;
inline constexpr size_t STATE_FLAGS = 18;
inline constexpr size_t ACTIVE_COUNTERS = 14;
inline constexpr size_t ACTIVE_FIELDS = 1 + 2 + 7 + 4 + 2 + ACTIVE_COUNTERS + (STATE_FLAGS + 15) / 16;
inline constexpr size_t MON_FIELDS = 7 + 4;
inline constexpr size_t STATE_FIELDS = FIELD_FIELDS + 2 * ACTIVE_FIELDS + 6 * MON_FIELDS;
inline constexpr size_t STATE_TOKENS = 1 + 2 + 6; // the field, the two actives, the foe's 6

namespace detail {

inline int16_t move_id(hoenn::Move m) {
  return m == Bookkeeping::UNKNOWN_MOVE ? 0 : int16_t(m);
}

inline int16_t* conditions(const hoenn::SideConditions& c, int16_t* o) {
  for (uint8_t x : {c.spikes, c.reflect, c.light_screen, c.safeguard, c.mist, c.wish, c.future_sight}) *o++ = x;
  return o;
}

inline int16_t* active(const hoenn::Side& side, const hoenn::Durations::Side& d, int16_t* o) {
  const hoenn::ActivePokemon& a = side.active;
  const hoenn::Volatiles& v = a.volatiles;
  const bool none = a.species == hoenn::Species::None || a.species == Bookkeeping::UNKNOWN;
  *o++ = none ? 0 : int16_t(a.species);
  *o++ = int16_t(a.types[0]);
  *o++ = int16_t(a.types[1]);
  for (int8_t b : {a.boosts.atk, a.boosts.def, a.boosts.spe, a.boosts.spa, a.boosts.spd, a.boosts.acc,
                   a.boosts.eva}) {
    *o++ = b;
  }
  for (const hoenn::MoveSlot& m : a.moves) *o++ = move_id(m.id);
  *o++ = move_id(v.disabled_move);
  *o++ = move_id(v.wrapped_move);
  for (uint8_t x : {uint8_t(v.taunt), uint8_t(v.perish_song), uint8_t(v.lock_on), uint8_t(v.first_turn),
                    uint8_t(v.stall), uint8_t(v.protect_uses), uint8_t(v.yawn), uint8_t(v.status_counter),
                    uint8_t(v.stockpile), d.confusion, d.disable, d.encore, d.binding, d.attacking}) {
    *o++ = x;
  }
  const bool flags[STATE_FLAGS] = {v.infatuated, v.focus_energy, v.transformed, v.substitute,
                                   v.escape_prevention, v.nightmare, v.cursed, v.foresight,
                                   v.defense_curl, v.torment, v.leech_seed, v.minimized,
                                   v.charged_up, v.rooted, v.imprisoned_others, v.mud_sport,
                                   v.water_sport, v.flash_fire};
  for (size_t w = 0; w < (STATE_FLAGS + 15) / 16; w++) {
    uint16_t bits = 0;
    for (size_t i = 0; i < 16 && w * 16 + i < STATE_FLAGS; i++) bits |= uint16_t(flags[w * 16 + i]) << i;
    *o++ = int16_t(bits);
  }
  return o;
}

} // namespace detail

// `bk` read from `viewer`'s view; `out` gets STATE_FIELDS int16s.
inline void encode_state(const Bookkeeping& bk, hoenn::Player viewer, int16_t* out) {
  const hoenn::Battle& b = bk.battle;
  const hoenn::Player foe = viewer == hoenn::Player::P1 ? hoenn::Player::P2 : hoenn::Player::P1;
  int16_t* o = out;
  *o++ = int16_t(b.turn < 255 ? b.turn : 255);
  *o++ = int16_t(b.field.weather);
  *o++ = b.field.weather_turns;
  *o++ = b.field.permanent;
  o = detail::conditions(b.side(viewer).conditions, o);
  o = detail::conditions(b.side(foe).conditions, o);
  o = detail::active(b.side(viewer), bk.durations.get(viewer), o);
  o = detail::active(b.side(foe), bk.durations.get(foe), o);
  const hoenn::Side& f = b.side(foe);
  for (uint8_t slot = 1; slot <= 6; slot++) {
    const hoenn::Pokemon& p = f.get(slot);
    const bool exists = p.species != hoenn::Species::None;
    const bool seen = exists && p.species != Bookkeeping::UNKNOWN;
    *o++ = exists;
    *o++ = seen;
    *o++ = seen ? int16_t(p.species) : 0;
    *o++ = seen ? p.level : 0;
    *o++ = seen ? int16_t(p.hp) : 0;
    *o++ = seen ? int16_t(p.stats.hp) : 0;
    *o++ = seen ? p.status.bits : 0;
    for (const hoenn::MoveSlot& m : p.moves) *o++ = seen ? detail::move_id(m.id) : 0;
  }
  assert(o == out + STATE_FIELDS);
}

} // namespace birch
