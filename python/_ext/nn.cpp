// The nets' input layouts for `birch.nn` (python/nn/__init__.py re-exports
// them): src/tokens.hpp's Column and request layout, src/state_tokens.hpp's
// state layout, and hoenn's MAX_CHOICES. Built by CMake as python/_ext/_nn.
//
// Only layouts: the nets' embedding table sizes are pinned in Python
// (python/nn/encoders.py), since a checkpoint's shapes must not follow
// hoenn's enum counts.

#include <pybind11/pybind11.h>

#include "state_tokens.hpp"
#include "tokens.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_nn, m) {
  // src/tokens.hpp's Column, by name.
  const char* columns[] = {"KIND", "SUB", "SUB2", "ACTOR", "OTHER", "MOVE", "MOVE2", "SPECIES",
                           "ITEM", "ABILITY", "ABILITY2", "NUM", "HP", "MAX_HP", "STATUS"};
  static_assert(sizeof(columns) / sizeof(columns[0]) == birch::COLUMNS);
  for (int i = 0; i < int(birch::COLUMNS); i++) m.attr(columns[i]) = i;
  m.attr("COLUMNS") = int(birch::COLUMNS);

  m.attr("REQUEST_HEADER") = int(birch::REQUEST_HEADER);
  m.attr("ACTIVE_MOVES") = int(birch::ACTIVE_MOVES);
  m.attr("MOVE_FIELDS") = int(birch::MOVE_FIELDS);
  m.attr("SIDE") = int(birch::SIDE);
  m.attr("POKEMON_FIELDS") = int(birch::POKEMON_FIELDS);
  m.attr("REQUEST_FIELDS") = int(birch::REQUEST_FIELDS);
  m.attr("REQUEST_TOKENS") = int(1 + birch::ACTIVE_MOVES + birch::SIDE);

  m.attr("SIDE_CONDITIONS") = int(birch::SIDE_CONDITIONS);
  m.attr("FIELD_FIELDS") = int(birch::FIELD_FIELDS);
  m.attr("STATE_FLAGS") = int(birch::STATE_FLAGS);
  m.attr("ACTIVE_COUNTERS") = int(birch::ACTIVE_COUNTERS);
  m.attr("ACTIVE_FIELDS") = int(birch::ACTIVE_FIELDS);
  m.attr("MON_FIELDS") = int(birch::MON_FIELDS);
  m.attr("STATE_FIELDS") = int(birch::STATE_FIELDS);
  m.attr("STATE_TOKENS") = int(birch::STATE_TOKENS);

  m.attr("CHOICES") = int(hoenn::MAX_CHOICES);
}
