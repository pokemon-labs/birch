// The network's input (draft, 2026-10-23): one Token per protocol message of
// hoenn's binary log, and the request flattened to fixed int16 fields.
//
// A Token is a fixed row of int16 columns. The categorical ones index an
// embedding table each (0 is none); NUM, HP, MAX_HP and STATUS are numbers
// (STATUS the raw status byte). Pokémon are relative to the viewer: an ident
// column is 1 + (side << 3 | position), side 0 the viewer's and 1 the foe's,
// position 0 for a side itself (Win, SideStart).
//
// The layouts are protocol.hpp's encodings; message_size gives each one's
// length and tokenize asserts it read exactly that. A typed Hidden Power is
// written as Move::HiddenPower, as Showdown's text shows it (the request
// gives our own types).

#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "log.hpp"
#include "protocol.hpp"
#include "request_data.hpp"

namespace birch {

enum Column : uint8_t {
  KIND,     // ArgType
  SUB,      // the message's reason or effect enum
  SUB2,     // a second enum: Weather's weather, Switch's gender
  ACTOR,    // ident
  OTHER,    // target, of, source
  MOVE,
  MOVE2,    // Move's [from] move
  SPECIES,
  ITEM,
  ABILITY,
  ABILITY2, // Trace's and Role Play's old ability
  NUM,      // turn, stages, hits, level, Magnitude, Perish, type, ...
  HP,
  MAX_HP,
  STATUS,
  COLUMNS,
};

struct Token {
  int16_t c[COLUMNS];
};
static_assert(sizeof(Token) == 2 * COLUMNS);

namespace detail {

struct Reader {
  const uint8_t* p;
  uint8_t byte() { return *p++; }
  uint16_t u16() {
    uint16_t v;
    std::memcpy(&v, p, 2);
    p += 2;
    return v;
  }
};

inline int16_t ident(uint8_t bits, hoenn::Player viewer) {
  const hoenn::ID id{bits};
  const uint8_t side = id.player() == viewer ? 0 : 1;
  return int16_t(1 + ((side << 3) | id.position()));
}

inline int16_t side_of(uint8_t player, hoenn::Player viewer) {
  return int16_t(1 + ((hoenn::Player(player) == viewer ? 0 : 1) << 3));
}

} // namespace detail

// Appends one Token per message of `bytes` (one update's log, up to and
// including its None) to `out`, as `viewer` sees them.
inline void tokenize(std::span<const uint8_t> bytes, hoenn::Player viewer, std::vector<Token>& out) {
  using hoenn::protocol::ArgType;
  namespace pr = hoenn::protocol;
  size_t i = 0;
  while (i < bytes.size()) {
    const ArgType type = ArgType(bytes[i]);
    if (type == ArgType::None) break;
    const size_t size = pr::message_size(type, &bytes[i + 1]);
    detail::Reader r{&bytes[i + 1]};
    Token t{};
    int16_t* c = t.c;
    c[KIND] = int16_t(type);
    const auto id = [&](Column col) { c[col] = detail::ident(r.byte(), viewer); };
    const auto hp = [&] {
      c[HP] = int16_t(r.u16());
      c[MAX_HP] = int16_t(r.u16());
      c[STATUS] = r.byte();
    };
    const auto sub = [&](Column col = SUB) { c[col] = r.byte(); };
    switch (type) {
    case ArgType::Move:
      id(ACTOR);
      c[MOVE] = int16_t(r.u16());
      id(OTHER);
      sub();
      if (pr::MoveFrom(c[SUB]) == pr::MoveFrom::From) c[MOVE2] = int16_t(r.u16());
      break;
    case ArgType::LastStill:
    case ArgType::LastMiss:
    case ArgType::LastNoTarget:
    case ArgType::OHKO:
    case ArgType::Tie:
    case ArgType::ClearAllBoost:
    case ArgType::Nothing: break;
    case ArgType::NoTarget:
    case ArgType::Faint:
    case ArgType::CureTeam:
    case ArgType::SetBoost:
    case ArgType::ClearNegativeBoost:
    case ArgType::Crit:
    case ArgType::SuperEffective:
    case ArgType::Resisted:
    case ArgType::MustRecharge: id(ACTOR); break;
    case ArgType::Win: c[ACTOR] = detail::side_of(r.byte(), viewer); break;
    case ArgType::FieldActivate: sub(); break;
    case ArgType::Miss:
    case ArgType::CopyBoost:
    case ArgType::Transform:
      id(ACTOR);
      id(OTHER);
      break;
    case ArgType::Turn: c[NUM] = int16_t(r.u16()); break;
    case ArgType::HitCount:
      id(ACTOR);
      c[NUM] = r.byte();
      break;
    case ArgType::SingleTurn:
    case ArgType::SingleMove:
      id(ACTOR);
      sub();
      break;
    case ArgType::FormeChange:
      id(ACTOR);
      c[NUM] = r.byte(); // Castform's type
      break;
    case ArgType::Prepare:
      id(ACTOR);
      c[MOVE] = int16_t(r.u16());
      break;
    case ArgType::Anim:
      id(ACTOR);
      c[MOVE] = int16_t(r.u16());
      id(OTHER);
      break;
    case ArgType::Fail:
      id(ACTOR);
      sub();
      if (r.p < &bytes[i + 1 + size]) c[ABILITY] = r.byte();
      break;
    case ArgType::Immune:
      id(ACTOR);
      sub();
      if (r.p < &bytes[i + 1 + size]) c[ABILITY] = r.byte();
      break;
    case ArgType::Activate: {
      id(ACTOR);
      sub();
      const pr::Activate a = pr::Activate(c[SUB]);
      if (a == pr::Activate::Ability) c[ABILITY] = r.byte();
      if (a == pr::Activate::Magnitude) c[NUM] = r.byte();
      if (a == pr::Activate::Spite) {
        c[MOVE] = int16_t(r.u16());
        c[NUM] = r.byte();
      }
      if (pr::activate_move(a)) c[MOVE] = int16_t(r.u16());
      if (pr::activate_of(a)) id(OTHER);
      break;
    }
    case ArgType::Start: {
      id(ACTOR);
      sub();
      const pr::Start s = pr::Start(c[SUB]);
      if (s == pr::Start::Disable) {
        c[MOVE] = int16_t(r.u16());
      } else if (s >= pr::Start::Curse && s <= pr::Start::AttractCuteCharm) {
        id(OTHER);
      } else if (s >= pr::Start::TypeChange) {
        c[NUM] = r.byte(); // the type, or Stockpile's or Perish's count
      }
      break;
    }
    case ArgType::End:
      id(ACTOR);
      sub();
      if (pr::end_move(pr::End(c[SUB]))) c[MOVE] = int16_t(r.u16());
      break;
    case ArgType::SetHP:
      id(ACTOR);
      hp();
      c[NUM] = r.byte(); // silent
      break;
    case ArgType::Switch:
    case ArgType::Drag:
      id(ACTOR);
      c[SPECIES] = int16_t(r.u16());
      sub(SUB2); // gender
      c[NUM] = r.byte(); // level
      hp();
      sub(); // SwitchFrom
      break;
    case ArgType::Cant: {
      id(ACTOR);
      sub();
      const pr::Cant why = pr::Cant(c[SUB]);
      if (pr::names_move(why)) c[MOVE] = int16_t(r.u16());
      if (why == pr::Cant::Damp) id(OTHER);
      break;
    }
    case ArgType::Damage: {
      id(ACTOR);
      hp();
      sub();
      const pr::Damage d = pr::Damage(c[SUB]);
      if (d == pr::Damage::LeechSeed) id(OTHER);
      if (d == pr::Damage::Bound) c[MOVE] = int16_t(r.u16());
      if (d == pr::Damage::Ability) {
        c[ABILITY] = r.byte();
        id(OTHER);
      }
      break;
    }
    case ArgType::Heal: {
      id(ACTOR);
      hp();
      sub();
      const pr::Heal h = pr::Heal(c[SUB]);
      if (h == pr::Heal::Drain) id(OTHER);
      if (h == pr::Heal::Wish) c[NUM] = r.byte();
      if (h == pr::Heal::Item) {
        c[ITEM] = r.byte();
        id(OTHER);
      }
      if (h == pr::Heal::Ability) {
        c[ABILITY] = r.byte();
        id(OTHER);
      }
      break;
    }
    case ArgType::Status:
      id(ACTOR);
      c[STATUS] = r.byte();
      sub();
      if (pr::StatusFrom(c[SUB]) == pr::StatusFrom::Move) c[MOVE] = int16_t(r.u16());
      if (pr::StatusFrom(c[SUB]) == pr::StatusFrom::Ability) {
        c[ABILITY] = r.byte();
        id(OTHER);
      }
      break;
    case ArgType::CureStatus:
      id(ACTOR);
      c[STATUS] = r.byte();
      sub();
      c[NUM] = r.byte(); // bench
      if (pr::Cure(c[SUB]) == pr::Cure::Move) c[MOVE] = int16_t(r.u16());
      break;
    case ArgType::Boost:
      id(ACTOR);
      sub(); // stat | BOOST_DOWN | BOOST_ITEM
      c[NUM] = r.byte();
      if (c[SUB] & pr::BOOST_ITEM) c[ITEM] = r.byte();
      break;
    case ArgType::SideStart:
    case ArgType::SideEnd:
      c[ACTOR] = detail::side_of(r.byte(), viewer);
      sub();
      if (r.p < &bytes[i + 1 + size]) id(OTHER);
      break;
    case ArgType::Weather:
      sub(SUB2); // the weather
      sub();     // WeatherFrom
      if (r.p < &bytes[i + 1 + size]) {
        c[ABILITY] = r.byte();
        id(OTHER);
      }
      break;
    case ArgType::Item:
    case ArgType::EndItem:
      id(ACTOR);
      c[ITEM] = r.byte();
      sub();
      if (r.p < &bytes[i + 1 + size]) id(OTHER);
      break;
    case ArgType::Ability:
      id(ACTOR);
      c[ABILITY] = r.byte();
      sub();
      if (r.p < &bytes[i + 1 + size]) {
        c[ABILITY2] = r.byte();
        id(OTHER);
      }
      break;
    default: assert(false && "not a gen3 message");
    }
    assert(r.p == &bytes[i + 1 + size]);
    // The text names every Hidden Power "Hidden Power": its type isn't shown.
    for (const Column col : {MOVE, MOVE2}) {
      if (hoenn::is_hidden_power(hoenn::Move(c[col]))) c[col] = int16_t(hoenn::Move::HiddenPower);
    }
    out.push_back(t);
    i += 1 + size;
  }
}

// The request as fixed int16 fields, in this order:
//   header (9): kind, update, locked, recharge, trapped, maybe_trapped,
//     maybe_disabled, maybe_locked, size
//   active moves (4 x 4): id, pp, maxpp, disabled
//   side (6 x 23): species, level, gender, hp, max_hp, status, active,
//     atk, def, spe, spa, spd, 4 moves, 4 powers, base_ability, item, 0
inline constexpr size_t REQUEST_HEADER = 9;
inline constexpr size_t ACTIVE_MOVES = 4, MOVE_FIELDS = 4;
inline constexpr size_t SIDE = 6, POKEMON_FIELDS = 23;
inline constexpr size_t REQUEST_FIELDS = REQUEST_HEADER + ACTIVE_MOVES * MOVE_FIELDS + SIDE * POKEMON_FIELDS;

inline void encode(const RequestData& q, int16_t* out) {
  int16_t* o = out;
  *o++ = q.kind;
  *o++ = q.update;
  *o++ = q.active.locked;
  *o++ = q.active.recharge;
  *o++ = q.active.trapped;
  *o++ = q.active.maybe_trapped;
  *o++ = q.active.maybe_disabled;
  *o++ = q.active.maybe_locked;
  *o++ = q.size;
  for (const RequestData::ActiveMove& m : q.active.moves) {
    *o++ = int16_t(m.id);
    *o++ = m.pp;
    *o++ = m.maxpp;
    *o++ = m.disabled;
  }
  for (uint8_t s = 0; s < 6; s++) {
    const RequestData::Pokemon& p = q.side[s];
    *o++ = int16_t(p.species);
    *o++ = p.level;
    *o++ = int16_t(p.gender);
    *o++ = int16_t(p.hp);
    *o++ = int16_t(p.max_hp);
    *o++ = p.status.bits;
    *o++ = p.active;
    *o++ = int16_t(p.stats.atk);
    *o++ = int16_t(p.stats.def);
    *o++ = int16_t(p.stats.spe);
    *o++ = int16_t(p.stats.spa);
    *o++ = int16_t(p.stats.spd);
    for (hoenn::Move m : p.moves) *o++ = int16_t(m);
    for (uint8_t w : p.power) *o++ = w;
    *o++ = int16_t(p.base_ability);
    *o++ = int16_t(p.item);
    *o++ = 0;
  }
  assert(size_t(o - out) == REQUEST_FIELDS);
}

} // namespace birch
