// A team file's sets, for stats in Python:
//
//     teams, errors = birch_teams.load("teams/selfplay/adv_ou_teams_showdown.txt")
//     Counter(s["species"] for t in teams for s in t["sets"])
//
// `load` reads a file with hoenn's parser, the one the env's pool comes from
// (src/env.hpp's load_teams), so a set here is what the env plays. `teams` is a
// dict per team that parses: `format`, `folder` and `name`, from a header like
// "=== [gen3ou] my_teams/some team ===" ("" if it has no format or folder), and
// `sets`, its Pokémon in file order, the lead first. `errors` is a string per
// team that doesn't, saying why.
//
// A set is a dict of display names: `species`, `item` ("" for none), `ability`,
// `nature`, `moves` (1-4, Hidden Power without its type), `hidden_power` (the
// type from the IVs, None without the move), `evs`, `ivs` and `stats` (hoenn's
// computed stats), dicts by stat (hp, atk, def, spa, spd, spe), and `level` and
// `happiness`, with hoenn's defaults
// filled in: EVs 0, IVs 31, or the Hidden Power type's standard ones, a missing
// nature Hardy, an inferred ability. Gender's left out, as the parser draws it
// when the export doesn't say; so are nicknames, which it drops. No legality
// checks.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "data.hpp"
#include "data/display.hpp"
#include "helpers.hpp"
#include "showdown.hpp"

namespace py = pybind11;

namespace {

// "jolly" -> "Jolly": natures and types have ids only.
std::string title(std::string_view id) {
  std::string s(id);
  s[0] = char(std::toupper(uint8_t(s[0])));
  return s;
}

py::dict spread(const hoenn::Stats& s) {
  py::dict d;
  d["hp"] = s.hp;
  d["atk"] = s.atk;
  d["def"] = s.def;
  d["spa"] = s.spa;
  d["spd"] = s.spd;
  d["spe"] = s.spe;
  return d;
}

py::dict set_dict(const hoenn::helpers::Pokemon& p) {
  py::list moves;
  py::object hidden_power = py::none();
  for (const hoenn::Move m : p.moves) {
    if (m == hoenn::Move::None) continue;
    moves.append(std::string(hoenn::display::MOVE_NAMES[uint16_t(m)]));
    if (m == hoenn::Move::HiddenPower) {
      const hoenn::Type type = get(hoenn::hidden_power(p.ivs).move).type;
      hidden_power = py::str(title(hoenn::names::TYPE_IDS[uint8_t(type)]));
    }
  }
  py::dict d;
  d["species"] = std::string(hoenn::display::SPECIES_NAMES[uint16_t(p.species)]);
  d["item"] = std::string(hoenn::display::ITEM_NAMES[uint16_t(p.item)]);
  d["ability"] = std::string(hoenn::display::ABILITY_NAMES[uint16_t(p.ability)]);
  d["nature"] = title(hoenn::showdown::detail::NATURE_IDS[uint8_t(p.nature)]);
  d["moves"] = moves;
  d["hidden_power"] = hidden_power;
  d["evs"] = spread(p.evs);
  d["ivs"] = spread(p.ivs);
  d["stats"] = spread(hoenn::calc_stats(p.species, p.nature, p.ivs, p.evs, p.level));
  d["level"] = p.level;
  d["happiness"] = p.happiness;
  return d;
}

py::dict team_dict(const hoenn::showdown::Team& team) {
  std::string_view name = team.name, format, folder;
  if (name.starts_with('[')) {
    if (const size_t close = name.find(']'); close != name.npos) {
      format = name.substr(1, close - 1);
      name.remove_prefix(close + 1);
      while (name.starts_with(' ')) name.remove_prefix(1);
    }
  }
  if (const size_t slash = name.find('/'); slash != name.npos) {
    folder = name.substr(0, slash);
    name.remove_prefix(slash + 1);
  }
  py::list sets;
  for (const auto& p : team.pokemon) sets.append(set_dict(p));
  py::dict d;
  d["format"] = std::string(format);
  d["folder"] = std::string(folder);
  d["name"] = std::string(name);
  d["sets"] = sets;
  return d;
}

py::tuple load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("can't read " + path);
  std::stringstream ss;
  ss << in.rdbuf();
  hoenn::RNG rng{0};
  py::list teams;
  py::list errors;
  for (const auto& team : hoenn::showdown::parse_teams(ss.str(), rng)) {
    if (team.value) {
      teams.append(team_dict(*team.value));
    } else {
      errors.append(team.error);
    }
  }
  return py::make_tuple(teams, errors);
}

} // namespace

PYBIND11_MODULE(birch_teams, m) {
  m.doc() = "A team file's sets, for stats in Python.";
  m.def("load", &load, py::arg("path"));
}
