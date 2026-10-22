// MoveObs: what's known of a Pokémon's moveset, one Knows per value of hoenn's
// Move, indexed by the enum (CLAUDE.md, "Movesets"). Not the domain
// convention: seeing a move doesn't only clear bits, so updates go by value.
// Default: every move might be had. The count (at most 4 moves) and
// combinations of moves (egg and event moves together, Baton Pass + Mean
// Look) aren't kept here. A plain set of moves (a learnset, a movepool) is a
// MoveObs of CantHave and MightHave.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "data.hpp"
#include "model/assumptions.hpp"
#include "model/formats.hpp"
#include "model/learnsets.hpp"

namespace birch {

enum class Knows : uint8_t {
  CantHave = 0,
  MightHave = 1,
  Has = 2,
  Contradiction = 3,
};

struct MoveObs {
  std::array<Knows, hoenn::MOVES> data;

  constexpr MoveObs() { data.fill(Knows::MightHave); }

  // CantHave for what the species can't learn and what the format bans
  // (CLAUDE.md, "Movesets"). Hackmons and Custom allow every move, Struggle
  // included. No assumption rules out moves yet.
  constexpr MoveObs(hoenn::Species species, Format format, Assumptions) : MoveObs() {
    using enum hoenn::Move;
    rule_out(None);
    if (format == Format::Hackmons || format == Format::Custom) return;
    for (size_t m = 1; m < hoenn::MOVES; ++m)
      if (!learns(species, hoenn::Move(m))) rule_out(hoenn::Move(m));
    // Evasion Moves Clause, OHKO Clause.
    for (const hoenn::Move m : {DoubleTeam, Minimize, Fissure, Guillotine, HornDrill, SheerCold})
      rule_out(m);
    if (format == Format::OU) {
      rule_out(Assist);
      rule_out(Swagger);
      if (species == hoenn::Species::Smeargle) rule_out(Ingrain);
    }
  }

  constexpr Knows& operator[](hoenn::Move m) { return data[size_t(m)]; }
  constexpr Knows operator[](hoenn::Move m) const { return data[size_t(m)]; }

  // The foe has `m` (used it, say): MightHave becomes Has, CantHave a
  // Contradiction.
  constexpr void see(hoenn::Move m) {
    constexpr Knows next[4] = {Knows::Contradiction, Knows::Has, Knows::Has,
                               Knows::Contradiction};
    (*this)[m] = next[size_t((*this)[m])];
  }
  // The foe can't have `m`: MightHave becomes CantHave, Has a Contradiction.
  constexpr void rule_out(hoenn::Move m) {
    constexpr Knows next[4] = {Knows::CantHave, Knows::CantHave, Knows::Contradiction,
                               Knows::Contradiction};
    (*this)[m] = next[size_t((*this)[m])];
  }
};

} // namespace birch
