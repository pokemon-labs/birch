// hoenn's damage() (damage.hpp) on only what it reads, for the stat models'
// evidence rules: no Battle, just the hit, the two stats in play and the
// flags that switch each modifier. The arithmetic is hoenn's, step for step;
// tests/cpp/check_damage_args.cpp checks the two agree.
//
// What the caller resolves:
// - The items as the stat keys see them (stats_fine.hpp's item_class for the
//   attacking stat and for the defending one): the species gates (Thick
//   Club, Light Ball, Deep Sea Tooth and Scale, Soul Dew, Metal Powder) are
//   folded in, so no species is passed. Metal Powder is None on a
//   transformed Ditto.
// - The weather as effective_weather: None under Cloud Nine or Air Lock.
// - `screen`: Reflect or Light Screen, as the hit's category takes, is up on
//   the defender's side and the hit isn't a self-hit. A crit skips it here.
// - `pinch`: the attacker's HP is at most a third of its max.
// Beat Up's hits aren't covered.

#pragma once

#include <array>
#include <cstdint>

#include "damage.hpp"
#include "data.hpp"

namespace birch {

struct DamageArgs {
  // The hit: hoenn's Hit without Beat Up's ally.
  hoenn::Move move = hoenn::Move::None;
  uint16_t power = 0;
  hoenn::Type type = hoenn::Type::Normal;
  bool crit = false;

  // The attacker. `atk` is Atk for a physical hit and SpA for a special one.
  uint8_t level = 100;
  uint16_t atk = 0;
  int8_t atk_stage = 0;
  std::array<hoenn::Type, 2> atk_types{};
  hoenn::Ability atk_ability = hoenn::Ability::None;
  hoenn::Item atk_item = hoenn::Item::None;
  hoenn::Status atk_status{};
  bool pinch = false;
  bool charged_up = false;
  bool flash_fire = false;

  // The defender. `def` is Def for a physical hit and SpD for a special one.
  uint16_t def = 0;
  int8_t def_stage = 0;
  std::array<hoenn::Type, 2> def_types{};
  hoenn::Ability def_ability = hoenn::Ability::None;
  hoenn::Item def_item = hoenn::Item::None;
  hoenn::Status def_status{};
  hoenn::Volatiles::Kind def_kind{};
  bool def_bouncing = false; // def_kind is Bounce's OnAir, not Fly's
  bool def_minimized = false;

  // The field.
  hoenn::Weather weather = hoenn::Weather::None;
  bool screen = false;
  // The active Pokémon under Mud Sport or Water Sport, 0-2: each halves.
  uint8_t mud_sport = 0;
  uint8_t water_sport = 0;

  // As damage.hpp's: Struggle, Future Sight and Doom Desire.
  constexpr bool typeless() const {
    return move == hoenn::Move::Struggle || move == hoenn::Move::FutureSight || move == hoenn::Move::DoomDesire;
  }
  constexpr bool physical() const { return typeless() ? move != hoenn::Move::FutureSight : type < hoenn::Type::Mystery; }
};

// hoenn::damage(battle, player, target, hit) before the roll. Precondition,
// as hoenn's: no immunity (matchup()), a nonzero power, and def at least 4.
constexpr uint32_t damage(const DamageArgs& a) {
  using hoenn::Ability, hoenn::Effectiveness, hoenn::HoldEffect, hoenn::Item, hoenn::Move, hoenn::Type,
      hoenn::Volatiles, hoenn::Weather;
  using hoenn::detail::apply_stage, hoenn::detail::boosted_type, hoenn::detail::chain, hoenn::detail::item_data,
      hoenn::detail::modify, hoenn::detail::saturate;
  namespace mod = hoenn::detail::mod;
  using Effect = hoenn::Effect;

  const bool typeless = a.typeless();
  const Type type = typeless ? Type::Mystery : a.type;
  const bool physical = a.physical();
  const HoldEffect attacker_effect = item_data(a.atk_item).effect;
  const HoldEffect defender_effect = item_data(a.def_item).effect;
  const Effect effect = get(a.move).effect;

  uint32_t m = mod::ONE;
  if (a.charged_up && type == Type::Electric) m = chain(m, mod::DOUBLE);
  for (uint8_t i = 0; i < a.mud_sport && type == Type::Electric; i++) m = chain(m, mod::HALF);
  for (uint8_t i = 0; i < a.water_sport && type == Type::Fire; i++) m = chain(m, mod::HALF);
  if (a.pinch && ((type == Type::Grass && a.atk_ability == Ability::Overgrow) ||
                  (type == Type::Fire && a.atk_ability == Ability::Blaze) ||
                  (type == Type::Water && a.atk_ability == Ability::Torrent) ||
                  (type == Type::Bug && a.atk_ability == Ability::Swarm))) {
    m = chain(m, mod::ONE_AND_HALF);
  }
  if (a.def_ability == Ability::ThickFat && (type == Type::Fire || type == Type::Ice)) m = chain(m, mod::HALF);
  if (effect == Effect::Facade && a.atk_status.any() && !a.atk_status.asleep()) m = chain(m, mod::DOUBLE);
  if (a.move == Move::SolarBeam &&
      (a.weather == Weather::Rain || a.weather == Weather::Sandstorm || a.weather == Weather::Hail)) {
    m = chain(m, mod::HALF);
  }
  if (a.def_kind == Volatiles::Kind::OnAir && a.def_bouncing && (a.move == Move::Gust || a.move == Move::Twister)) {
    m = chain(m, mod::DOUBLE);
  }
  uint64_t power = modify(a.power, m);
  if (power == 0) power = 1;

  uint64_t atk = apply_stage(a.atk, a.crit && a.atk_stage < 0 ? 0 : a.atk_stage);
  m = mod::ONE;
  if (physical) {
    if (a.atk_ability == Ability::HugePower || a.atk_ability == Ability::PurePower) m = chain(m, mod::DOUBLE);
    if (a.atk_ability == Ability::Guts && a.atk_status.any()) m = chain(m, mod::ONE_AND_HALF);
    if (a.atk_ability == Ability::Hustle) atk = modify(atk, mod::ONE_AND_HALF);
    if (attacker_effect == HoldEffect::ChoiceBand) m = chain(m, mod::ONE_AND_HALF);
    if (attacker_effect == HoldEffect::ThickClub) m = chain(m, mod::DOUBLE);
  } else {
    // Plus or Minus on the other active Pokémon, the only one in singles.
    if ((a.atk_ability == Ability::Plus && a.def_ability == Ability::Minus) ||
        (a.atk_ability == Ability::Minus && a.def_ability == Ability::Plus)) {
      m = chain(m, mod::ONE_AND_HALF);
    }
    if (attacker_effect == HoldEffect::DeepSeaTooth || attacker_effect == HoldEffect::LightBall) {
      m = chain(m, mod::DOUBLE);
    }
    if (attacker_effect == HoldEffect::SoulDew) m = chain(m, mod::ONE_AND_HALF);
  }
  if (boosted_type(attacker_effect) == type && type != Type::Mystery) {
    m = chain(m, a.atk_item == Item::SeaIncense ? mod::TWENTIETH_MORE : mod::TENTH_MORE);
  }
  atk = modify(atk, m);

  uint64_t def = apply_stage(a.def, a.crit && a.def_stage > 0 ? 0 : a.def_stage);
  m = mod::ONE;
  if (physical) {
    if (a.def_ability == Ability::MarvelScale && a.def_status.any()) m = chain(m, mod::ONE_AND_HALF);
    if (defender_effect == HoldEffect::MetalPowder) m = chain(m, mod::DOUBLE);
  } else {
    if (defender_effect == HoldEffect::SoulDew) m = chain(m, mod::ONE_AND_HALF);
    if (defender_effect == HoldEffect::DeepSeaScale) m = chain(m, mod::DOUBLE);
  }
  def = modify(def, m);
  if (effect == Effect::Explosion && physical) def = def / 2 > 0 ? def / 2 : 1;

  uint64_t d = (2u * a.level / 5 + 2) * power * atk / def / 50;

  if (physical && a.atk_status.burned() && a.atk_ability != Ability::Guts) d = modify(d, mod::HALF);
  m = mod::ONE;
  if (!a.crit && a.screen) m = chain(m, mod::HALF);
  if (a.flash_fire && type == Type::Fire) m = chain(m, mod::ONE_AND_HALF);
  d = modify(d, m);
  if (a.weather == Weather::Rain) {
    if (type == Type::Water) d = modify(d, mod::ONE_AND_HALF);
    if (type == Type::Fire) d = modify(d, mod::HALF);
  } else if (a.weather == Weather::Sun) {
    if (type == Type::Fire) d = modify(d, mod::ONE_AND_HALF);
    if (type == Type::Water) d = modify(d, mod::HALF);
  }
  if (physical && d == 0) d = 1;
  d += 2;
  if (a.crit) d = modify(d, mod::DOUBLE);

  if (!typeless) {
    if (a.atk_types[0] == type || a.atk_types[1] == type) d = modify(d, mod::ONE_AND_HALF);
    const uint8_t n = a.def_types[0] == a.def_types[1] ? 1 : 2;
    int type_mod = 0;
    for (uint8_t i = 0; i < n; i++) {
      const Effectiveness e = effectiveness(type, a.def_types[i]);
      type_mod += e == Effectiveness::Super ? 1 : e == Effectiveness::Resisted ? -1 : 0;
    }
    for (; type_mod > 0; type_mod--) d *= 2;
    for (; type_mod < 0; type_mod++) d /= 2;
  }

  using K = Volatiles::Kind;
  const Move move = a.move;
  if ((a.def_kind == K::Underground && (move == Move::Earthquake || move == Move::Magnitude)) ||
      (a.def_kind == K::Underwater && (move == Move::Surf || move == Move::Whirlpool)) ||
      (a.def_kind == K::OnAir && !a.def_bouncing && (move == Move::Gust || move == Move::Twister)) ||
      (a.def_minimized && effect == Effect::FlinchMinimizeHit)) {
    d = modify(d, mod::DOUBLE);
  }
  return saturate(d);
}

} // namespace birch
