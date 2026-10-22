// The gen3 singles formats, each setting its banlist (CLAUDE.md, "Decided").

#pragma once

#include <cstdint>

namespace birch {

// Hackmons and Custom: any ability, None (No Ability) included.
enum class Format : uint8_t { OU, Hackmons, Custom };

} // namespace birch
