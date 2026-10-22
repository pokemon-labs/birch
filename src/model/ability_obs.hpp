// AbilityObs: one bool per value of hoenn's Ability, indexed by the enum, as
// ItemObs (item_obs.hpp). True means "can be". Default: every ability can be,
// None (Showdown's No Ability) included: Hackmons and Custom. Every other
// format gives each Pokémon its species' one or two.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "data.hpp"
#include "model/assumptions.hpp"
#include "model/formats.hpp"

namespace birch {

struct AbilityObs {
  std::array<bool, hoenn::ABILITIES> data;

  constexpr AbilityObs() { data.fill(true); }

  // Every ability in Hackmons and Custom; otherwise only the species'. No
  // format bans any yet: they come from the user per format (CLAUDE.md,
  // "Decided"). Competitive then rules out the usually useless abilities,
  // unless that would leave none (Eevee, Linoone, Plusle).
  constexpr AbilityObs(hoenn::Species species, Format format, Assumptions assumptions)
      : AbilityObs() {
    using enum hoenn::Ability;
    if (format != Format::Hackmons && format != Format::Custom) {
      data.fill(false);
      const hoenn::SpeciesData& sp = hoenn::get(species);
      (*this)[sp.abilities[0]] = true;
      if (sp.abilities[1] != None) (*this)[sp.abilities[1]] = true;
    }
    if (assumptions == Assumptions::None) return;

    // Usually useless in singles: nothing in battle (Stench does nothing in
    // Gen 3), redirection only (Lightning Rod), OHKO moves only (Sturdy; the
    // OHKO Clause bans them), or only against a foe with the other one (Plus,
    // Minus: Gen 3 counts every active Pokémon).
    AbilityObs useful = *this;
    for (const hoenn::Ability a : {Stench, Illuminate, RunAway, Pickup, Plus, Minus, LightningRod, Sturdy})
      useful[a] = false;
    if (!useful.empty()) *this = useful;
  }

  constexpr bool& operator[](hoenn::Ability a) { return data[size_t(a)]; }
  constexpr bool operator[](hoenn::Ability a) const { return data[size_t(a)]; }

  constexpr bool empty() const { return std::none_of(data.begin(), data.end(), [](bool b) { return b; }); }
};

} // namespace birch
