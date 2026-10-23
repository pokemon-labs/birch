// Known<E>: a hoenn enum value or Unknown, the 2-player model's set fields
// (CLAUDE.md, "Signals and the two kinds of model"). Unknown is the largest
// value of E's underlying type, so Known<E> is the size of E. An enum with a
// fixed underlying type holds any value of it, so no union is needed; get()
// asserts before the value reaches hoenn's tables. An encoder maps Unknown to
// its own index (e.g. the enum's count).
//
// KnownSet: one Pokémon's set without the spread, as one player knows it.
// Draft (2026-10-22, not approved): the moves in the order they were
// revealed. Left out: shiny and nickname (no mechanics), happiness (every u8
// is a value, so it needs its own sentinel) and Hidden Power's power (70 under Competitive; CLAUDE.md, "Open choices").
//
// Handles (the user's, 2026-10-22): the item, ability and moves a Pokémon
// started with stay in its KnownSet; what a Pokémon holds or shows now is a
// handle to some Pokémon's fields, so evidence about it narrows the owner's,
// back to turn 1. Skill Swap swaps the actives' ability handles without
// naming either ability; Transform copies the target's ability and moves
// handles, also silently; Role Play and Trace copy the ability handle and
// name it. Items move only publicly (Trick, Thief, Covet, Knock Off,
// Recycle), but a handle still ties a revealed item to its first holder.

#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "data.hpp"

namespace birch {

template <class E> struct Known {
  static_assert(std::is_enum_v<E>);
  using U = std::underlying_type_t<E>;
  static constexpr E UNKNOWN = E(std::numeric_limits<U>::max());

  E raw = UNKNOWN;

  constexpr Known() = default;
  constexpr Known(E e) : raw(e) {}

  constexpr bool known() const { return raw != UNKNOWN; }
  constexpr E get() const {
    assert(known());
    return raw;
  }
  friend constexpr bool operator==(Known, Known) = default;
};

// No hoenn value is the sentinel.
static_assert(hoenn::SPECIES < Known<hoenn::Species>::U(Known<hoenn::Species>::UNKNOWN));
static_assert(hoenn::MOVES < Known<hoenn::Move>::U(Known<hoenn::Move>::UNKNOWN));
static_assert(hoenn::ITEMS < Known<hoenn::Item>::U(Known<hoenn::Item>::UNKNOWN));
static_assert(hoenn::ABILITIES < Known<hoenn::Ability>::U(Known<hoenn::Ability>::UNKNOWN));
static_assert(hoenn::NATURES < Known<hoenn::Nature>::U(Known<hoenn::Nature>::UNKNOWN));
static_assert(hoenn::TYPES < Known<hoenn::Type>::U(Known<hoenn::Type>::UNKNOWN));
static_assert(sizeof(Known<hoenn::Item>) == 1 && sizeof(Known<hoenn::Move>) == 2);

struct KnownSet {
  // Public on switch-in; Unknown until then. Level 0 is unknown.
  Known<hoenn::Species> species;
  uint8_t level = 0;
  Known<hoenn::Gender> gender; // Gender::None is genderless, not unknown.

  // Revealed order, not slot order. A Hidden Power whose type isn't known
  // yet is Move::HiddenPower; the type then gives HiddenPowerX.
  std::array<Known<hoenn::Move>, 4> moves;

  Known<hoenn::Item> item; // as the set was built
  Known<hoenn::Ability> ability;
  Known<hoenn::Nature> nature;
};

static_assert(std::is_trivially_copyable_v<KnownSet> && sizeof(KnownSet) == 16);

// A Pokémon by side and party slot.
struct Ref {
  uint8_t i;
  static constexpr Ref of(uint8_t side, uint8_t slot) {
    assert(side < 2 && slot < 6);
    return {uint8_t(side * 6 + slot)};
  }
  constexpr uint8_t side() const { return i / 6; }
  constexpr uint8_t slot() const { return i % 6; }
  friend constexpr bool operator==(Ref, Ref) = default;
};

struct Handles {
  // Whose starting item each Pokémon holds, or NO_ITEM (none, or eaten) or
  // KNOCKED_OFF.
  static constexpr Ref NO_ITEM{12}, KNOCKED_OFF{13};
  Ref item[2][6];
  // Whose ability and moves each active Pokémon shows; its own at switch-in.
  Ref ability[2];
  Ref moves[2];

  // Every Pokémon holds its own item; slot 0 is out.
  constexpr Handles() {
    for (uint8_t s = 0; s < 2; ++s) {
      for (uint8_t k = 0; k < 6; ++k) item[s][k] = Ref::of(s, k);
      ability[s] = moves[s] = Ref::of(s, 0);
    }
  }

  constexpr void switch_in(uint8_t side, uint8_t slot) { ability[side] = moves[side] = Ref::of(side, slot); }
  constexpr void skill_swap() { std::swap(ability[0], ability[1]); }
  constexpr void copy_ability(uint8_t side) { ability[side] = ability[1 - side]; } // Role Play, Trace
  constexpr void transform(uint8_t side) {
    ability[side] = ability[1 - side];
    moves[side] = moves[1 - side];
  }
  // Trick between the actives in these slots.
  constexpr void trick(uint8_t slot0, uint8_t slot1) { std::swap(item[0][slot0], item[1][slot1]); }
  // Thief, Covet: the user's side takes the target's item.
  constexpr void steal(uint8_t side, uint8_t slot, uint8_t foe_slot) {
    item[side][slot] = item[1 - side][foe_slot];
    item[1 - side][foe_slot] = NO_ITEM;
  }
};

} // namespace birch
