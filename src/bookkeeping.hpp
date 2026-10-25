// Bookkeeping: the part of the state that the log alone determines, with no
// guessing, ranges or inference, kept in a hoenn Battle + Durations + Result.
// Every use (self-play, the client, a 1- or 2-player model) does this once
// and shares it. Draft (2026-10-23, not approved).
//
// "Determines" allows fixed rules: a timer set by a message and stepped every
// end of turn is tracked, though no message prints each step. What needs a
// hidden value (an item, a stat, the moves, a hidden counter) is not.
//
// Pokémon are numbered as the log numbers them: our own side and the
// omniscient log by party position, the other side in a player's view by
// first appearance. A Pokémon not yet seen has species UNKNOWN; one past the
// team size, Species::None. `order` starts as the identity and follows the
// switches, so the k-th Pokémon to appear sits in SLOT k until it does (the
// first switch to a new one is `switch 2`): where the numbering is by
// appearance, the order is the true one up to relabelling the unseen.
// Moves are numbered the same way: a Pokémon's k-th move to appear is in
// move slot k, and an unseen one is UNKNOWN_MOVE.
//
// The rules are the same for every view (the user's, 2026-10-23): `hp` and
// `stats.hp` are the message's HP fields, so exact HP where the view shows
// it and percent/100 where it doesn't. Which view it was is the driver's.
//
// Tracked, everything else zero:
//   Battle      turn; field (weather, its turns, permanent).
//   Side        order (above); conditions (spikes, the screens, Mist,
//               Safeguard, wish, wisher, future_sight, future_user);
//               future_sight_move; recycle_item.
//   Pokemon     species, level, types, hp and stats.hp (as the message
//               shows them), the gender in personality, status
//               (its condition and Rest's flag, not the sleep counter), the
//               moves' IDs as they appear (not PP; Hidden Power untyped, as
//               the text shows it).
//   Active      species, types, boosts, the moves' IDs (Mimic's and
//               Transform's included). Volatiles: disabled_move, taunt,
//               perish_song, lock_on, lock_on_target, first_turn, stall,
//               protect_uses, yawn, wrapped_move, status_counter, stockpile,
//               infatuated, focus_energy, transformed, substitute,
//               escape_prevention, nightmare, cursed, foresight,
//               defense_curl, torment, leech_seed, minimized, charged_up,
//               rooted, imprisoned_others, mud_sport, water_sport,
//               flash_fire.
//   Durations   confusion, disable, encore, binding, attacking. Not sleep
//               (Early Bird).
//   Result      from |turn|, |faint|, Baton Pass, |win| and |tie|.
//
// The end-of-turn timers step once per turn: at the first message only the
// residuals print, or at |turn| if none came. A residual faint always comes
// after such a message, so a request after the residuals sees them stepped.
// A battle that ends mid-residuals may be left with them stepped early.

#pragma once


#include <array>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

#include "chance.hpp"
#include "data.hpp"
#include "model/known.hpp"
#include "obs.hpp"

namespace birch {

// The messages before the one being applied: the earlier updates, then the
// current update's messages so far.
struct History {
  std::span<const std::vector<Obs>> earlier;
  std::span<const Obs> current;

  // The newest message `f` accepts, or null.
  template <class F> constexpr const Obs* find_back(F f) const {
    for (size_t i = current.size(); i-- > 0;) {
      if (f(current[i])) return &current[i];
    }
    for (size_t u = earlier.size(); u-- > 0;) {
      for (size_t i = earlier[u].size(); i-- > 0;) {
        if (f(earlier[u][i])) return &earlier[u][i];
      }
    }
    return nullptr;
  }
};

struct Bookkeeping {
  static constexpr hoenn::Species UNKNOWN = Known<hoenn::Species>::UNKNOWN;
  static constexpr hoenn::Move UNKNOWN_MOVE = Known<hoenn::Move>::UNKNOWN;

  hoenn::Battle battle;
  hoenn::Durations durations;
  hoenn::Result result;

  // Showdown's |teamsize|, which hoenn's log drops.
  constexpr explicit Bookkeeping(std::array<uint8_t, 2> teamsize = {6, 6}) : battle{}, durations{}, result{} {
    for (uint8_t s = 0; s < 2; ++s) {
      assert(teamsize[s] >= 1 && teamsize[s] <= 6);
      for (uint8_t i = 0; i < 6; ++i) {
        battle.sides[s].order[i] = uint8_t(i + 1);
        hoenn::Pokemon& p = battle.sides[s].pokemon[i];
        if (i >= teamsize[s]) continue;
        p.species = UNKNOWN;
        for (hoenn::MoveSlot& m : p.moves) m.id = UNKNOWN_MOVE;
      }
    }
    result = hoenn::Result::init(hoenn::Result::None, hoenn::Choice::Pass, hoenn::Choice::Pass);
  }

  // `latest` is the newest update, `history` every update before it.
  constexpr void update(const std::vector<Obs>& latest, std::span<const std::vector<Obs>> history) {
    for (size_t i = 0; i < latest.size(); ++i) apply(latest[i], History{history, std::span(latest).first(i)});
  }

private:
  constexpr hoenn::Side& side(hoenn::ID id) { return battle.side(id.player()); }
  constexpr hoenn::Pokemon& mon(hoenn::ID id) {
    assert(id.position() >= 1 && id.position() <= 6);
    return battle.side(id.player()).pokemon[id.position() - 1];
  }
  constexpr hoenn::ActivePokemon& active(hoenn::ID id) {
    assert(battle.side(id.player()).order[0] == id.position());
    return battle.side(id.player()).active;
  }
  constexpr hoenn::Volatiles& volatiles(hoenn::ID id) { return active(id).volatiles; }

  constexpr void apply(const Obs& latest, const History& history);
  constexpr void end_of_turn(const bool thrash[2]);
  constexpr void reveal(hoenn::ID id, hoenn::Move move);
  constexpr void switch_in(hoenn::ID id, bool baton);
  constexpr void faint(hoenn::ID id);
};

namespace bookkeeping {

using hoenn::ID;
using hoenn::Player;
using hoenn::protocol::ArgType;
namespace pr = hoenn::protocol;

constexpr int8_t& stage(hoenn::Boosts& b, uint8_t stat) {
  switch (stat) {
  case 0: return b.atk;
  case 1: return b.def;
  case 2: return b.spe;
  case 3: return b.spa;
  case 4: return b.spd;
  case 5: return b.acc;
  default: assert(stat == 6); return b.eva;
  }
}

// A status byte as the text names it (no sleep counter), with Rest's flag
// from `rest`.
constexpr hoenn::Status status(uint8_t bits, bool rest) {
  const hoenn::Status s{bits};
  if (s.asleep()) return rest ? hoenn::Status::slf(1) : hoenn::Status::slp(1);
  if (s.badly_poisoned()) return hoenn::Status::tox();
  if (s.poisoned()) return hoenn::Status::psn();
  if (s.burned()) return hoenn::Status::brn();
  if (s.frozen()) return hoenn::Status::frz();
  if (s.paralyzed()) return hoenn::Status::par();
  return hoenn::Status::none();
}

// The HP fields at `at` (hp u16, max u16), as the message shows them.
constexpr void set_hp(hoenn::Pokemon& p, const Obs& o, size_t at) {
  p.hp = o.u16(at);
  p.stats.hp = o.u16(at + 2);
}

// [still], [miss] and [notarget]: amend the move line before them.
constexpr bool amends(const Obs& o) {
  return o.type == ArgType::LastStill || o.type == ArgType::LastMiss || o.type == ArgType::LastNoTarget;
}

// The move an -activate names, if any (Spite's or activate_move's).
constexpr hoenn::Move activate_move(const Obs& o) {
  const pr::Activate a = pr::Activate(o.u8(1));
  if (a == pr::Activate::Spite) return o.move(2);
  if (!pr::activate_move(a)) return hoenn::Move::None;
  return o.move(a == pr::Activate::Ability || a == pr::Activate::Magnitude ? 3 : 2);
}

// Whether `o` prints only in the end-of-turn residuals.
constexpr bool residual(const Obs& o) {
  switch (o.type) {
  case ArgType::Damage:
    switch (pr::Damage(o.u8(6))) {
    case pr::Damage::Poison:
    case pr::Damage::Burn:
    case pr::Damage::LeechSeed:
    case pr::Damage::Sandstorm:
    case pr::Damage::Hail:
    case pr::Damage::Curse:
    case pr::Damage::Nightmare:
    case pr::Damage::Bound: return true;
    default: return false;
    }
  case ArgType::Heal: {
    const pr::Heal cause = pr::Heal(o.u8(6));
    return cause == pr::Heal::Wish || cause == pr::Heal::Ingrain ||
           (cause == pr::Heal::Item && hoenn::Item(o.u8(7)) == hoenn::Item::Leftovers) ||
           (cause == pr::Heal::Ability && hoenn::Ability(o.u8(7)) == hoenn::Ability::RainDish);
  }
  case ArgType::Weather: {
    const pr::WeatherFrom from = pr::WeatherFrom(o.u8(1));
    return from == pr::WeatherFrom::Upkeep ||
           (from == pr::WeatherFrom::None && hoenn::Weather(o.u8(0)) == hoenn::Weather::None);
  }
  case ArgType::Start: {
    const pr::Start e = pr::Start(o.u8(1));
    return e == pr::Start::Perish || e == pr::Start::UproarUpkeep;
  }
  case ArgType::End:
    switch (pr::End(o.u8(1))) {
    case pr::End::FutureMove:
    case pr::End::Taunt:
    case pr::End::Yawn:
    case pr::End::Encore:
    case pr::End::Disable:
    case pr::End::Uproar: return true;
    default: return false;
    }
  default: return false;
  }
}

constexpr bool is_turn(const Obs& o) { return o.type == ArgType::Turn; }
constexpr bool is_switch(const Obs& o) { return o.type == ArgType::Switch || o.type == ArgType::Drag; }

// Whether the residuals have run since the last |turn|.
constexpr bool residuals_ran(const History& history) {
  const Obs* o = history.find_back([](const Obs& m) { return is_turn(m) || residual(m); });
  return o && !is_turn(*o);
}

// Whether p's side has acted (a move line, a cant or a switch) since the last
// |turn|.
constexpr bool acted(const History& history, Player p) {
  const Obs* o = history.find_back([p](const Obs& m) {
    return is_turn(m) ||
           ((m.type == ArgType::Move || m.type == ArgType::Cant || is_switch(m)) && m.id(0).player() == p);
  });
  return o && !is_turn(*o);
}

// The message before the newest, past its amendments: what the newest
// decides.
constexpr const Obs* previous(const History& history) {
  return history.find_back([](const Obs& m) { return !amends(m); });
}

// The move line just before, if `who`'s.
constexpr const Obs* last_move(const History& history, ID who) {
  const Obs* o = previous(history);
  return o && o->type == ArgType::Move && o->id(0) == who ? o : nullptr;
}

// Whether p's Durations::attacking counts an Uproar, not a Thrash.
constexpr bool uproar(const History& history, Player p) {
  const Obs* o = history.find_back([p](const Obs& m) {
    switch (m.type) {
    case ArgType::Start: {
      const pr::Start e = pr::Start(m.u8(1));
      return m.id(0).player() == p && (e == pr::Start::Uproar || e == pr::Start::UproarUpkeep);
    }
    case ArgType::End: return m.id(0).player() == p && pr::End(m.u8(1)) == pr::End::Uproar;
    case ArgType::Faint:
    case ArgType::Switch:
    case ArgType::Drag: return m.id(0).player() == p;
    default: return false;
    }
  });
  return o && o->type == ArgType::Start;
}

constexpr bool thrashes(hoenn::Move m) {
  return m == hoenn::Move::Thrash || m == hoenn::Move::Outrage || m == hoenn::Move::PetalDance;
}

constexpr bool protects(hoenn::Move m) {
  return m == hoenn::Move::Protect || m == hoenn::Move::Detect || m == hoenn::Move::Endure;
}

} // namespace bookkeeping
// `thrash`: whose Durations::attacking counts a Thrash.
constexpr void Bookkeeping::end_of_turn(const bool thrash[2]) {
  using hoenn::Weather;
  for (hoenn::Side& s : battle.sides) {
    hoenn::SideConditions& c = s.conditions;
    for (uint8_t* t : {&c.reflect, &c.light_screen, &c.mist, &c.safeguard}) {
      if (*t != 0) --*t;
    }
    if (c.wish != 0 && --c.wish == 0) c.wisher = 0;
    if (c.future_sight != 0 && --c.future_sight == 0) {
      c.future_user = 0;
      s.future_sight_move = hoenn::Move::None;
    }
    hoenn::Volatiles& v = s.active.volatiles;
    if (v.taunt != 0) v.taunt--;
    if (v.yawn != 0) v.yawn--;
    if (v.lock_on != 0 && --v.lock_on == 0) v.lock_on_target = 0;
    if (v.stall != 0 && --v.stall == 0) v.protect_uses = 0;
  }
  for (const hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
    hoenn::Durations::Side& d = durations.get(p);
    if (d.encore != 0) d.encore++;
    if (d.disable != 0) d.disable++;
    // Thrash's count (chance.hpp): 1 on the turn it starts, 2 after that
    // turn's residuals unless the user sleeps then, 0 after the next.
    if (thrash[uint8_t(p)]) d.attacking = d.attacking == 1 && !battle.side(p).get(1).status.asleep() ? 2 : 0;
  }
  hoenn::Field& f = battle.field;
  if (f.weather != Weather::None && !f.permanent && --f.weather_turns == 0) f.weather = Weather::None;
}

constexpr void Bookkeeping::switch_in(hoenn::ID id, bool baton) {
  hoenn::Side& s = side(id);
  const hoenn::Player p = id.player();
  const uint8_t position = id.position();
  if (s.active.species == hoenn::Species::None) {
    // A lead.
    assert(s.order[0] == position);
  } else {
    uint8_t slot = 1;
    while (s.order[slot - 1] != position) {
      ++slot;
      assert(slot <= 6);
    }
    hoenn::Volatiles& f = battle.side(hoenn::foe(p)).active.volatiles;
    f.infatuated = false;
    if (!baton) f.escape_prevention = false;
    const uint8_t out = s.order[0];
    s.order[0] = s.order[slot - 1];
    s.order[slot - 1] = out;
    durations.switched(p, slot, baton);
  }
  const hoenn::ActivePokemon old = s.active;
  hoenn::ActivePokemon& a = s.active;
  a = hoenn::ActivePokemon{};
  const hoenn::Pokemon& m = mon(id);
  a.species = m.species;
  a.types[0] = m.types[0];
  a.types[1] = m.types[1];
  a.volatiles.first_turn = 2;
  for (uint8_t k = 0; k < 4; ++k) a.moves[k].id = m.moves[k].id;
  if (baton) {
    const hoenn::Volatiles& v = old.volatiles;
    hoenn::Volatiles& n = a.volatiles;
    a.boosts = old.boosts;
    n.focus_energy = v.focus_energy;
    n.substitute = v.substitute;
    n.escape_prevention = v.escape_prevention;
    n.cursed = v.cursed;
    n.leech_seed = v.leech_seed;
    n.perish_song = v.perish_song;
    n.rooted = v.rooted;
    n.mud_sport = v.mud_sport;
    n.water_sport = v.water_sport;
    n.lock_on = v.lock_on;
    n.lock_on_target = v.lock_on_target;
    n.wrapped_move = v.wrapped_move;
  }
}

constexpr void Bookkeeping::faint(hoenn::ID id) {
  // Perish Song's and Destiny Bond's faints print no HP.
  mon(id).hp = 0;
  mon(id).status = hoenn::Status::none();
  hoenn::ActivePokemon& a = active(id);
  const hoenn::ActivePokemon kept = a;
  a = hoenn::ActivePokemon{};
  a.species = kept.species;
  for (uint8_t k = 0; k < 4; ++k) a.moves[k].id = kept.moves[k].id;
  const hoenn::Species species = a.species;
  a.types[0] = hoenn::get(species).types[0];
  a.types[1] = hoenn::get(species).types[1];
  a.volatiles.first_turn = 2;
  battle.side(hoenn::foe(id.player())).active.volatiles.escape_prevention = false;
  hoenn::Durations::Side& d = durations.get(id.player());
  d.sleep[0] = d.confusion = d.disable = d.encore = d.binding = d.attacking = 0;
}

// A move of `id`'s, seen: its active moves gain it in the first unseen slot,
// and so do its own unless it's transformed (Transform's moves are the
// target's; Mimic's slot is never unseen).
constexpr void Bookkeeping::reveal(hoenn::ID id, hoenn::Move move) {
  if (move == hoenn::Move::None || move == hoenn::Move::Struggle) return;
  if (hoenn::is_hidden_power(move)) move = hoenn::Move::HiddenPower;
  hoenn::ActivePokemon& a = active(id);
  for (const hoenn::MoveSlot& m : a.moves) {
    if (m.id == move) return;
  }
  for (uint8_t k = 0; k < 4; ++k) {
    if (a.moves[k].id != UNKNOWN_MOVE) continue;
    a.moves[k].id = move;
    if (!a.volatiles.transformed) {
      assert(mon(id).moves[k].id == UNKNOWN_MOVE);
      mon(id).moves[k].id = move;
    }
    return;
  }
  assert(false && "a fifth move");
}


constexpr void Bookkeeping::apply(const Obs& latest, const History& history) {
  using namespace bookkeeping;
  using hoenn::Choice;
  using hoenn::Result;
  const Obs& m = latest;

  // What the message before this one did, which this one decides. The update
  // never ends on either. An amendment decides nothing but [miss].
  if (const Obs* b = previous(history); b && m.type != ArgType::LastStill && m.type != ArgType::LastNoTarget) {
    // The Sleep Talk turns: |cant|slp ends the attempt unless the move is
    // Sleep Talk or Snore, whose attempt goes on with its user's next
    // canceler message or move line; that adds one, a plain |cant| zeroes.
    if (b->type == ArgType::Cant && pr::Cant(b->u8(1)) == pr::Cant::Sleep) {
      const ID who = b->id(0);
      bool talks = false;
      if (m.type == ArgType::Move || m.type == ArgType::Cant) talks = m.id(0) == who;
      if (m.type == ArgType::Activate) {
        const pr::Activate a = pr::Activate(m.u8(1));
        talks = m.id(0) == who && (a == pr::Activate::Confusion || a == pr::Activate::Attract);
      }
      if (m.type == ArgType::End) talks = m.id(0) == who && pr::End(m.u8(1)) == pr::End::Confusion;
      hoenn::Volatiles& v = volatiles(who);
      v.status_counter = talks ? uint8_t(v.status_counter + 1) : 0;
    }
    // A Thrash starts with a hit: not on a miss, an immunity, Protect or a
    // failure.
    if (b->type == ArgType::Move && thrashes(b->move(1)) && pr::MoveFrom(b->u8(4)) != pr::MoveFrom::LockedMove) {
      bool stopped = m.type == ArgType::LastMiss || m.type == ArgType::Miss || m.type == ArgType::Immune ||
                     m.type == ArgType::Fail;
      if (m.type == ArgType::Activate) stopped |= pr::Activate(m.u8(1)) == pr::Activate::Protect;
      if (!stopped) durations.get(b->id(0).player()).attacking = 1;
    }
    // Wish, unless snatched or failed.
    if (b->type == ArgType::Move && b->move(1) == hoenn::Move::Wish) {
      const ID user = b->id(0);
      const bool snatched = m.type == ArgType::Activate && pr::Activate(m.u8(1)) == pr::Activate::Snatch;
      const bool failed = m.type == ArgType::Fail && m.id(0) == user;
      hoenn::SideConditions& c = side(user).conditions;
      if (!snatched && !failed && c.wish == 0) {
        c.wish = 2;
        c.wisher = user.position();
      }
    }
  }

  const auto tick = [&] {
    bool thrash[2];
    for (const Player q : {Player::P1, Player::P2}) {
      thrash[uint8_t(q)] = durations.get(q).attacking != 0 && !uproar(history, q);
    }
    end_of_turn(thrash);
  };
  if (residual(m) && !residuals_ran(history)) tick();

  switch (m.type) {
  case ArgType::Switch:
  case ArgType::Drag: {
    const ID who = m.id(0);
    hoenn::Pokemon& n = mon(who);
    const hoenn::Species species = hoenn::Species(m.u16(1));
    const bool rest = n.status.self_inflicted() && hoenn::Status{m.u8(9)}.asleep();
    n.species = species;
    n.level = m.u8(4);
    n.types[0] = hoenn::get(species).types[0];
    n.types[1] = hoenn::get(species).types[1];
    n.personality = {m.u8(3)};
    n.status = status(m.u8(9), rest);
    set_hp(n, m, 5);
    switch_in(who, m.type == ArgType::Switch && pr::SwitchFrom(m.u8(10)) == pr::SwitchFrom::BatonPass);
    if (battle.turn != 0) {
      // A replacement or a Baton Pass recipient chooses nothing more.
      if (who.player() == Player::P1) {
        result = Result::init(Result::None, Choice::Pass, result.p2());
      } else {
        result = Result::init(Result::None, result.p1(), Choice::Pass);
      }
    }
    break;
  }
  case ArgType::Damage: {
    const ID who = m.id(0);
    set_hp(mon(who), m, 1);
    const pr::Damage cause = pr::Damage(m.u8(6));
    if (cause == pr::Damage::Poison && mon(who).status.badly_poisoned()) {
      hoenn::Volatiles& v = volatiles(who);
      if (v.status_counter != hoenn::Volatiles::MAX_TOXIC) v.status_counter++;
    }
    if (cause == pr::Damage::Bound) {
      uint8_t& b = durations.get(who.player()).binding;
      if (b != 0) b++;
    }
    break;
  }
  case ArgType::Heal:
  case ArgType::SetHP: set_hp(mon(m.id(0)), m, 1); break;
  case ArgType::Move: {
    const ID user = m.id(0);
    const hoenn::Move move = m.move(1);
    const pr::MoveFrom from = pr::MoveFrom(m.u8(4));
    hoenn::Volatiles& v = volatiles(user);
    if (move == hoenn::Move::BatonPass) {
      result = user.player() == Player::P1 ? Result::init(Result::None, Choice::Switch, Choice::Pass)
                                           : Result::init(Result::None, Choice::Pass, Choice::Switch);
    }
    if (protects(move) && v.stall == 0) v.protect_uses = 0;
    // The user's own move: not one another move called, unless Sleep
    // Talk (from its own moves) or Pursuit (itself); and not a forced
    // turn, whose first was seen unless a call started it.
    if (from == pr::MoveFrom::None ||
        (from == pr::MoveFrom::From && (m.move(5) == hoenn::Move::SleepTalk || m.move(5) == hoenn::Move::Pursuit))) {
      reveal(user, move);
    }
    break;
  }
  case ArgType::Cant: {
    const pr::Cant reason = pr::Cant(m.u8(1));
    if (pr::names_move(reason) && reason != pr::Cant::Damp) reveal(m.id(0), m.move(2));
    if (reason == pr::Cant::FocusPunch) reveal(m.id(0), hoenn::Move::FocusPunch);
    break;
  }
  case ArgType::Fail:
    if (const Obs* u = last_move(history, m.id(0))) {
      if (u->move(1) == hoenn::Move::BatonPass) result = Result::start();
      if (protects(u->move(1))) volatiles(m.id(0)).protect_uses = 0;
    }
    break;
  case ArgType::Faint: {
    const ID who = m.id(0);
    faint(who);
    const Choice::Type p1 =
        who.player() == Player::P1 || result.p1() == Choice::Switch ? Choice::Switch : Choice::Pass;
    const Choice::Type p2 =
        who.player() == Player::P2 || result.p2() == Choice::Switch ? Choice::Switch : Choice::Pass;
    result = Result::init(Result::None, p1, p2);
    break;
  }
  case ArgType::Turn:
    if (battle.turn != 0 && !residuals_ran(history)) tick();
    for (hoenn::Side& s : battle.sides) {
      if (s.active.volatiles.first_turn != 0) s.active.volatiles.first_turn--;
    }
    battle.turn = m.u16(0);
    result = Result::start();
    break;
  case ArgType::Win:
    result = Result::init(Player(m.u8(0) & 1) == Player::P1 ? Result::Win : Result::Lose, Choice::Pass,
                          Choice::Pass);
    break;
  case ArgType::Tie: result = Result::init(Result::Tie, Choice::Pass, Choice::Pass); break;
  case ArgType::Status: {
    const ID who = m.id(0);
    const bool asleep = hoenn::Status{m.u8(1)}.asleep();
    const bool rest = pr::StatusFrom(m.u8(2)) == pr::StatusFrom::Move && m.move(3) == hoenn::Move::Rest;
    mon(who).status = status(m.u8(1), rest);
    volatiles(who).status_counter = 0;
    // Yawn's sleep comes before Thrash's step in the residuals, which
    // may have been taken already.
    uint8_t& c = durations.get(who.player()).attacking;
    if (asleep && c == 2 && residuals_ran(history) && !uproar(history, who.player())) c = 0;
    break;
  }
  case ArgType::CureStatus:
    mon(m.id(0)).status = hoenn::Status::none();
    if (m.u8(3) == 0) volatiles(m.id(0)).status_counter = 0;
    break;
  case ArgType::CureTeam:
    for (hoenn::Pokemon& n : side(m.id(0)).pokemon) n.status = hoenn::Status::none();
    volatiles(m.id(0)).status_counter = 0;
    break;
  case ArgType::Boost: {
    const ID who = m.id(0);
    const uint8_t stat = m.u8(1);
    int8_t& b = stage(active(who).boosts, stat & 7);
    b = int8_t(stat & pr::BOOST_DOWN ? b - m.u8(2) : b + m.u8(2));
    assert(b >= -6 && b <= 6);
    // Defense Curl and Minimize set their flag with the raise, which
    // prints even at +6; a snatched one sets the snatcher's.
    if (const Obs* u = last_move(history, who)) {
      if (u->move(1) == hoenn::Move::DefenseCurl) volatiles(who).defense_curl = true;
      if (u->move(1) == hoenn::Move::Minimize) volatiles(who).minimized = true;
    }
    break;
  }
  case ArgType::SetBoost: active(m.id(0)).boosts.atk = 6; break;
  case ArgType::CopyBoost: active(m.id(0)).boosts = active(m.id(1)).boosts; break;
  case ArgType::ClearAllBoost:
    for (hoenn::Side& s : battle.sides) s.active.boosts = hoenn::Boosts{};
    break;
  case ArgType::ClearNegativeBoost: {
    hoenn::Boosts& b = active(m.id(0)).boosts;
    for (uint8_t i = 0; i < 7; ++i) {
      if (stage(b, i) < 0) stage(b, i) = 0;
    }
    break;
  }
  case ArgType::Transform: {
    hoenn::ActivePokemon& a = active(m.id(0));
    const hoenn::ActivePokemon& t = active(m.id(1));
    a.species = t.species;
    a.types[0] = t.types[0];
    a.types[1] = t.types[1];
    a.boosts = t.boosts;
    for (uint8_t k = 0; k < 4; ++k) a.moves[k].id = t.moves[k].id;
    a.volatiles.transformed = true;
    break;
  }
  case ArgType::Activate: {
    using A = pr::Activate;
    const ID who = m.id(0);
    switch (A(m.u8(1))) {
    case A::Confusion: {
      uint8_t& c = durations.get(who.player()).confusion;
      if (c != 0) c++;
      break;
    }
    case A::Bound:
      durations.get(who.player()).binding = 1;
      volatiles(who).wrapped_move = activate_move(m);
      break;
    case A::Trapped: volatiles(who).escape_prevention = true; break;
    case A::Mimic: {
      // Mimic's slot takes the move; Sketch's too, for good.
      const Obs* u = last_move(history, who);
      assert(u && (u->move(1) == hoenn::Move::Mimic || u->move(1) == hoenn::Move::Sketch));
      const hoenn::Move used = u->move(1);
      hoenn::ActivePokemon& a = active(who);
      hoenn::Move move = activate_move(m);
      if (hoenn::is_hidden_power(move)) move = hoenn::Move::HiddenPower;
      for (uint8_t k = 0; k < 4; ++k) {
        if (a.moves[k].id != used) continue;
        a.moves[k].id = move;
        if (used == hoenn::Move::Sketch) mon(who).moves[k].id = move;
      }
      break;
    }
    case A::Leppa:
    case A::Spite: reveal(who, activate_move(m)); break;
    case A::LockOn:
    case A::MindReader:
      volatiles(who).lock_on = 2;
      volatiles(who).lock_on_target = m.id(m.size() - 1).position();
      break;
    default: break;
    }
    break;
  }
  case ArgType::Start: {
    using S = pr::Start;
    const ID who = m.id(0);
    const S effect = S(m.u8(1));
    hoenn::Volatiles& v = volatiles(who);
    hoenn::Durations::Side& d = durations.get(who.player());
    switch (effect) {
    case S::Confusion:
    case S::ConfusionFatigue: d.confusion = 1; break;
    case S::Substitute: v.substitute = true; break;
    case S::LeechSeed: v.leech_seed = true; break;
    case S::Nightmare: v.nightmare = true; break;
    case S::Encore: d.encore = 1; break;
    case S::Taunt: v.taunt = 2; break;
    case S::Torment: v.torment = true; break;
    case S::Foresight: v.foresight = true; break;
    case S::Imprison: v.imprisoned_others = true; break;
    case S::Ingrain: v.rooted = true; break;
    case S::MudSport: v.mud_sport = true; break;
    case S::WaterSport: v.water_sport = true; break;
    case S::Charge: v.charged_up = true; break;
    case S::Uproar: d.attacking = 1; break;
    case S::UproarUpkeep:
      if (d.attacking != 0) d.attacking++;
      break;
    case S::FlashFire: v.flash_fire = true; break;
    case S::FocusEnergy: v.focus_energy = true; break;
    case S::FutureSight:
    case S::DoomDesire: {
      hoenn::Side& t = battle.side(hoenn::foe(who.player()));
      t.conditions.future_sight = 3;
      t.conditions.future_user = who.position();
      t.future_sight_move = effect == S::FutureSight ? hoenn::Move::FutureSight : hoenn::Move::DoomDesire;
      break;
    }
    case S::PerishSilent: v.perish_song = 4; break;
    case S::Perish: v.perish_song = m.u8(2); break;
    case S::Attract:
    case S::AttractCuteCharm: v.infatuated = true; break;
    case S::Curse: v.cursed = true; break;
    case S::Yawn: v.yawn = 2; break;
    case S::Disable:
      reveal(who, m.move(2));
      v.disabled_move = hoenn::is_hidden_power(m.move(2)) ? hoenn::Move::HiddenPower : m.move(2);
      d.disable = acted(history, who.player()) ? 1 : 2;
      break;
    case S::TypeChange:
    case S::ColorChange:
      active(who).types[0] = hoenn::Type(m.u8(2));
      active(who).types[1] = hoenn::Type(m.u8(2));
      break;
    case S::Stockpile: v.stockpile = m.u8(2) & 3; break;
    default: break;
    }
    break;
  }
  case ArgType::End: {
    using E = pr::End;
    const ID who = m.id(0);
    const E effect = E(m.u8(1));
    if (effect == E::FutureMove) {
      hoenn::Side& s = side(who);
      s.conditions.future_sight = 0;
      s.conditions.future_user = 0;
      s.future_sight_move = hoenn::Move::None;
      break;
    }
    hoenn::Volatiles& v = volatiles(who);
    hoenn::Durations::Side& d = durations.get(who.player());
    switch (effect) {
    case E::Confusion: d.confusion = 0; break;
    case E::Substitute: v.substitute = false; break;
    case E::LeechSeedRapidSpin: v.leech_seed = false; break;
    case E::Nightmare: v.nightmare = false; break;
    case E::Encore: d.encore = 0; break;
    case E::Disable:
      v.disabled_move = hoenn::Move::None;
      d.disable = 0;
      break;
    case E::Taunt: v.taunt = 0; break;
    case E::Torment: v.torment = false; break;
    case E::Yawn: v.yawn = 0; break;
    case E::Attract:
    case E::AttractOblivious:
    case E::AttractMentalHerb: v.infatuated = false; break;
    case E::Uproar: d.attacking = 0; break;
    case E::Stockpile: v.stockpile = 0; break;
    case E::Charge: v.charged_up = false; break;
    case E::FlashFire: v.flash_fire = false; break;
    case E::Bound:
    case E::BoundSilent:
      v.wrapped_move = hoenn::Move::None;
      d.binding = 0;
      break;
    default: break;
    }
    break;
  }
  case ArgType::SingleTurn: {
    const pr::SingleTurn effect = pr::SingleTurn(m.u8(1));
    if (effect == pr::SingleTurn::FocusPunch) reveal(m.id(0), hoenn::Move::FocusPunch);
    if (effect == pr::SingleTurn::Protect || effect == pr::SingleTurn::Endure) {
      hoenn::Volatiles& v = volatiles(m.id(0));
      if (v.protect_uses < 3) v.protect_uses++;
      v.stall = 2;
    }
    break;
  }
  case ArgType::SideStart: {
    using C = pr::SideCondition;
    hoenn::SideConditions& c = battle.side(Player(m.u8(0) & 1)).conditions;
    switch (C(m.u8(1))) {
    case C::Reflect: c.reflect = 5; break;
    case C::LightScreen: c.light_screen = 5; break;
    case C::Mist: c.mist = 5; break;
    case C::Safeguard: c.safeguard = 5; break;
    case C::Spikes: c.spikes++; break;
    case C::SpikesRapidSpin: assert(false); break;
    }
    break;
  }
  case ArgType::SideEnd: {
    using C = pr::SideCondition;
    hoenn::SideConditions& c = battle.side(Player(m.u8(0) & 1)).conditions;
    switch (C(m.u8(1))) {
    case C::Reflect: c.reflect = 0; break;
    case C::LightScreen: c.light_screen = 0; break;
    case C::Mist: c.mist = 0; break;
    case C::Safeguard: c.safeguard = 0; break;
    case C::Spikes:
    case C::SpikesRapidSpin: c.spikes = 0; break;
    }
    break;
  }
  case ArgType::Weather: {
    const pr::WeatherFrom from = pr::WeatherFrom(m.u8(1));
    if (from == pr::WeatherFrom::Upkeep) break;
    hoenn::Field& f = battle.field;
    f.weather = hoenn::Weather(m.u8(0));
    f.permanent = from == pr::WeatherFrom::Ability;
    f.weather_turns = f.weather != hoenn::Weather::None && !f.permanent ? 5 : 0;
    break;
  }
  case ArgType::Item:
    if (pr::ItemFrom(m.u8(2)) == pr::ItemFrom::Recycle) side(m.id(0)).recycle_item = hoenn::Item::None;
    break;
  case ArgType::EndItem: {
    const pr::EndItemFrom from = pr::EndItemFrom(m.u8(2));
    if (from == pr::EndItemFrom::None || from == pr::EndItemFrom::Eat) side(m.id(0)).recycle_item = hoenn::Item(m.u8(1));
    break;
  }
  case ArgType::FormeChange:
    active(m.id(0)).types[0] = hoenn::Type(m.u8(1));
    active(m.id(0)).types[1] = hoenn::Type(m.u8(1));
    break;
  default: break;
  }
}

} // namespace birch
