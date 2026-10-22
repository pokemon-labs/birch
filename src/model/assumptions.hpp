// What the model assumes beyond the format's rules (CLAUDE.md, "Assumptions").
// None assumes nothing: any Pokémon can hold any item the format allows, so a
// model under None is never infeasible. Competitive assumes what players
// assume: species-specific items only on their species, and no item that's
// usually useless. The truth can break it (a ladder foe's Aguav Berry
// activates).

#pragma once

#include <cstdint>

namespace birch {

enum class Assumptions : uint8_t { None, Competitive };

} // namespace birch
