// The HP losses of a log whose size doesn't depend on any stat but max HP,
// found from its Obs alone, for CoarseStats' max HP bounds
// (stats_coarse.hpp's hp_lost and hp_left):
//   - Substitute's cost: the user loses max HP / 4 (at least 1), the
//     damage message right after its -start;
//   - fixed damage: Seismic Toss and Night Shade (the user's level),
//     Dragon Rage (40), SonicBoom (20);
//   - Endeavor: the target is left at the user's HP.
// Each is the damage message on the Pokémon that lost the HP; the HP is the
// message's. Used like HitFinder (log_hits.hpp): every message of an update
// in order, before Bookkeeping applies it, begin() at each update's start.
//
// Skipped (sound, looser): a hit into a Substitute (no HP shown); fixed
// damage Endure or Focus Band held (`guarded`, for the caller to drop);
// Super Fang (half the current HP: no bound on max HP from a percent),
// Psywave (the user's choice, 2026-11-10); Counter, Mirror Coat and Bide
// (twice damage taken: not yet).

#pragma once

#include <cstdint>
#include <optional>

#include "data.hpp"
#include "obs.hpp"
#include "protocol.hpp"

namespace birch {

struct LogHpLoss {
  enum class Kind : uint8_t { Substitute, Fixed, Endeavor };
  Kind kind;
  hoenn::Move move; // the user's
  hoenn::ID target; // who lost the HP: the user for Substitute
  bool guarded;     // Endure or Focus Band activated for it
  uint16_t hp;      // the target's HP after, as the message shows it
};

// Whether `move` deals the same damage whatever the stats: the user's
// level, 40 or 20.
constexpr bool fixed_damage(hoenn::Move move) {
  using E = hoenn::Effect;
  const E e = hoenn::get(move).effect;
  return e == E::LevelDamage || e == E::DragonRage || e == E::Sonicboom;
}

// The damage of a fixed_damage move from a user at `level`.
constexpr uint16_t fixed_damage(hoenn::Move move, uint8_t level) {
  using E = hoenn::Effect;
  switch (hoenn::get(move).effect) {
  case E::LevelDamage: return level;
  case E::DragonRage: return 40;
  case E::Sonicboom: return 20;
  default: return 0;
  }
}

struct HpLossFinder {
  bool acting = false;
  hoenn::Player actor = hoenn::Player::P1;
  hoenn::Move move = hoenn::Move::None;
  bool missed = false, guard = false, substitute = false;

  constexpr void begin() { *this = {}; }

  constexpr std::optional<LogHpLoss> see(const Obs& o) {
    using hoenn::protocol::ArgType;
    namespace pr = hoenn::protocol;
    switch (o.type) {
    case ArgType::Move:
      acting = true;
      actor = o.id(0).player();
      move = o.move(1);
      missed = guard = substitute = false;
      break;
    case ArgType::Miss:
      if (acting && o.id(0).player() == actor) missed = true;
      break;
    case ArgType::Switch:
    case ArgType::Drag:
    case ArgType::Cant:
    case ArgType::Turn: acting = false; break;
    case ArgType::Start:
      if (acting && o.id(0).player() == actor && pr::Start(o.u8(1)) == pr::Start::Substitute) substitute = true;
      break;
    case ArgType::Activate: {
      const pr::Activate a = pr::Activate(o.u8(1));
      if (a == pr::Activate::Endure || a == pr::Activate::FocusBand) guard = true;
      if (acting && o.id(0).player() == hoenn::foe(actor) &&
          (a == pr::Activate::Protect || a == pr::Activate::SubstituteDamage)) {
        missed = true;
      }
      break;
    }
    case ArgType::End: {
      const pr::End e = pr::End(o.u8(1));
      if (e == pr::End::Substitute && acting && o.id(0).player() == hoenn::foe(actor)) missed = true;
      if (e == pr::End::FutureMove || e == pr::End::Bide) acting = false;
      break;
    }
    case ArgType::Damage: {
      if (!acting || pr::Damage(o.u8(6)) != pr::Damage::None) break;
      const hoenn::ID target = o.id(0);
      std::optional<LogHpLoss> l;
      if (move == hoenn::Move::Substitute && substitute && target.player() == actor) {
        l = LogHpLoss{LogHpLoss::Kind::Substitute, move, target, false, o.u16(1)};
      } else if (!missed && target.player() == hoenn::foe(actor) &&
                 (fixed_damage(move) || move == hoenn::Move::Endeavor)) {
        const LogHpLoss::Kind k = move == hoenn::Move::Endeavor ? LogHpLoss::Kind::Endeavor : LogHpLoss::Kind::Fixed;
        l = LogHpLoss{k, move, target, guard, o.u16(1)};
      }
      if (l) acting = false; // one per move
      guard = false;
      return l;
    }
    default: break;
    }
    return std::nullopt;
  }
};

} // namespace birch
