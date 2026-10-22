// Truly random teams (hoenn's docs/TESTING.md, "Truly random"), in-process,
// for the tests that play random self-play.

#pragma once

#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

#include "data.hpp"
#include "helpers.hpp"

namespace hoenn {

using Team = std::vector<helpers::Pokemon>;

// One truly random team, as gen_teams.cjs --mode random: 1-6 Pokémon; any
// species (repeats allowed), any ability, 1-4 distinct moves but Struggle
// (bare Hidden Power), any item or none 10% of the time, level 1-100, IVs
// 0-31, EVs 0-255 with no total, any nature, happiness 0-255, any gender.
// Only what Showdown names: no Cacophony, Mail or KnockedOff.
inline Team random_team(std::mt19937_64& rng) {
  const auto pick = [&](uint32_t n) { return uint32_t(rng() % n); };
  Team team(1 + pick(6));
  for (helpers::Pokemon& p : team) {
    p.species = Species(1 + pick(SPECIES - 1));
    do {
      p.ability = Ability(1 + pick(ABILITIES - 1));
    } while (p.ability == Ability::Cacophony);
    const uint8_t n = uint8_t(1 + pick(4));
    for (uint8_t i = 0; i < n; i++) {
      Move m;
      bool repeat;
      do {
        m = Move(1 + pick(CARTRIDGE_MOVES - 1));
        repeat = false;
        for (uint8_t j = 0; j < i; j++) repeat |= p.moves[j] == m;
      } while (m == Move::Struggle || repeat);
      p.moves[i] = m;
    }
    if (pick(10) != 0) {
      do {
        p.item = Item(1 + pick(uint32_t(Item::Other)));
      } while (p.item == Item::Mail);
    }
    p.level = uint8_t(1 + pick(100));
    p.nature = Nature(pick(NATURES));
    for (uint16_t* v : {&p.ivs.hp, &p.ivs.atk, &p.ivs.def, &p.ivs.spe, &p.ivs.spa, &p.ivs.spd}) {
      *v = uint16_t(pick(32));
    }
    for (uint16_t* v : {&p.evs.hp, &p.evs.atk, &p.evs.def, &p.evs.spe, &p.evs.spa, &p.evs.spd}) {
      *v = uint16_t(pick(256));
    }
    p.happiness = uint8_t(pick(256));
    p.gender = Gender(pick(3));
    assert(!helpers::check_pokemon(p));
  }
  return team;
}

} // namespace hoenn
