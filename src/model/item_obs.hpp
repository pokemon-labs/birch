// ItemObs: one bool per value of hoenn's Item, indexed by the enum. True means
// "can be". Default: every item can be.

#pragma once

#include <array>
#include <cstddef>

#include "data.hpp"
#include "model/assumptions.hpp"
#include "model/formats.hpp"

namespace birch {

struct ItemObs {
  std::array<bool, hoenn::ITEMS> data;

  constexpr ItemObs() { data.fill(true); }

  // Clears what the format bans, then what the assumptions rule out.
  constexpr ItemObs(hoenn::Species species, Format format, Assumptions assumptions) : ItemObs() {
    using hoenn::Species;
    using enum hoenn::Item;
    ItemObs& x = *this;
    if (format != Format::Custom) { // Evasion Clause.
      x[BrightPowder] = false;
      x[LaxIncense] = false;
    }
    if (format == Format::OU) x[QuickClaw] = false;
    if (assumptions == Assumptions::None) return;

    // Species-specific items only on their species.
    x[SoulDew] = species == Species::Latias || species == Species::Latios;
    x[DeepSeaTooth] = species == Species::Clamperl;
    x[DeepSeaScale] = species == Species::Clamperl;
    x[LightBall] = species == Species::Pikachu;
    x[LuckyPunch] = species == Species::Chansey;
    x[MetalPowder] = species == Species::Ditto;
    x[ThickClub] = species == Species::Cubone || species == Species::Marowak;
    x[Stick] = species == Species::Farfetchd;

    // Usually useless.
    for (const hoenn::Item i :
         {BerryJuice, OranBerry, PersimBerry, FigyBerry, WikiBerry, MagoBerry, AguavBerry,
          IapapaBerry, EnigmaBerry, MachoBrace, ExpShare, SootheBell, AmuletCoin, CleanseTag,
          SmokeBall, Everstone, LuckyEgg, DragonScale, UpGrade, Mail, Other})
      x[i] = false;
  }

  constexpr bool& operator[](hoenn::Item i) { return data[size_t(i)]; }
  constexpr bool operator[](hoenn::Item i) const { return data[size_t(i)]; }
};

} // namespace birch
