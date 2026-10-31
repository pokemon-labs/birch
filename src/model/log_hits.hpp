// The rolled hits of a log, found from its Obs alone: tests/cpp/
// check_log_hits.cpp's text Parser, ported to Obs, for the stat models'
// evidence rules. It says which damage message was a rolled hit's, by whom,
// with which move, whether it crit and whether Endure or Focus Band held its
// target; the HP is the message's.
//
// Feed it every message of an update in order, before Bookkeeping applies
// it (Bookkeeping::update's `before`), with begin() at each update's start.
// Only hits that show a damage line on the attacker's foe are returned: not
// a hit into a Substitute, a crash, a confusion self-hit or a future
// attack's landing (all counted for `index`, as hoenn's hits[i], where the
// text shows them).
//
// What the text needs (check_log_hits.cpp's header): a miss is the actor's
// Miss or the foe's Activate Protect, not the Move's LastMiss; a hit that
// breaks a Substitute shows only End Substitute; Bide's release and a
// future attack's landing have no Move message.

#pragma once

#include <cstdint>
#include <optional>

#include "data.hpp"
#include "obs.hpp"
#include "protocol.hpp"

namespace birch {

// Whether `move` deals damage through a roll: fixed damage and OHKO moves
// don't; everything else with power does (power callbacks included).
constexpr bool rolls(hoenn::Move move) {
  using E = hoenn::Effect;
  const hoenn::MoveData& data = hoenn::get(move);
  if (data.bp == 0) return false;
  switch (data.effect) {
  case E::Bide:
  case E::Ohko:
  case E::SuperFang:
  case E::DragonRage:
  case E::LevelDamage:
  case E::Psywave:
  case E::Counter:
  case E::Sonicboom:
  case E::MirrorCoat:
  case E::Endeavor: return false;
  default: return true;
  }
}

struct LogHit {
  hoenn::Player attacker;
  uint8_t index; // as hoenn's Action::hits
  hoenn::Move move;
  hoenn::ID target;
  bool crit;
  bool guarded;  // Endure or Focus Band activated for it
  uint16_t hp;   // the target's HP after, as the message shows it
};

struct HitFinder {
  bool acting = false;
  hoenn::Player actor = hoenn::Player::P1;
  hoenn::Move move = hoenn::Move::None;
  bool rolled = false, missed = false, guard = false;
  uint8_t next[2] = {};
  bool crit[2] = {}; // by the side hit

  constexpr void begin() { *this = {}; }

  // The hit `o` shows, if it's a rolled hit's damage on the attacker's foe.
  constexpr std::optional<LogHit> see(const Obs& o) {
    using hoenn::protocol::ArgType;
    namespace pr = hoenn::protocol;
    switch (o.type) {
    case ArgType::Move:
      acting = true;
      actor = o.id(0).player();
      move = o.move(1);
      rolled = move != hoenn::Move::None && rolls(move);
      missed = false;
      break;
    case ArgType::Miss:
      if (acting && o.id(0).player() == actor) missed = true;
      break;
    case ArgType::Switch:
    case ArgType::Drag:
    case ArgType::Cant:
    case ArgType::Turn: acting = false; break;
    case ArgType::Crit: crit[uint8_t(o.id(0).player())] = true; break;
    case ArgType::Activate: {
      const hoenn::Player p = o.id(0).player();
      const pr::Activate a = pr::Activate(o.u8(1));
      if (a == pr::Activate::Endure || a == pr::Activate::FocusBand) guard = true;
      // Protect stops the move like a miss.
      if (a == pr::Activate::Protect && acting && p == hoenn::foe(actor)) missed = true;
      if (a == pr::Activate::SubstituteDamage) substitute(p);
      break;
    }
    case ArgType::End: {
      const pr::End e = pr::End(o.u8(1));
      // The hit that breaks a Substitute shows only this.
      if (e == pr::End::Substitute) substitute(o.id(0).player());
      // A future attack's landing and Bide's release: no Move message.
      if (e == pr::End::FutureMove || e == pr::End::Bide) acting = false;
      break;
    }
    case ArgType::Damage: {
      if (pr::Damage(o.u8(6)) != pr::Damage::None) break;
      const hoenn::ID target = o.id(0);
      if (!acting || !rolled || missed || target.player() != hoenn::foe(actor)) break;
      const uint8_t t = uint8_t(target.player());
      const LogHit hit{actor, next[uint8_t(actor)]++, move, target, crit[t], guard, o.u16(1)};
      crit[t] = false;
      guard = false;
      return hit;
    }
    default: break;
    }
    return std::nullopt;
  }

private:
  constexpr void substitute(hoenn::Player p) {
    if (acting && rolled && p == hoenn::foe(actor)) {
      next[uint8_t(actor)]++;
      crit[uint8_t(p)] = false;
      guard = false;
    }
  }
};

} // namespace birch
