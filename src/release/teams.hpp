// The release binary's teams (draft, 2026-11-09): the baked export text
// (teams/cringe.txt as it is), listed and printed for the user verbatim, and
// packed for /utm in the fingerprint order.
//
// Fingerprint (the user's, 2026-11-09): the lead stays first; the other
// Pokémon are sorted by Showdown species ID, and each set's moves by
// Showdown move ID ("hiddenpower" for every Hidden Power). Showdown's
// validator repacks a team (Teams.pack(Teams.unpack(...))) but keeps slot
// and move order, so the order reaches the battle's input log
// (/exportinputlog). A human who pastes one of the teams sends the paste's
// order; the binary never prints the sorted one (`paste` is the file's own
// text). drm.signature ignores slot and move order, so a sorted team is
// still licensed; but the request lists the sorted order, so the net should
// be trained on sorted teams (`fingerprint` on the pool).
//
// `pack` follows python/play/team_request.py's pack: no nicknames, gender
// left to the server, Hidden Power named with its type from the IVs.

#pragma once

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "data.hpp"
#include "data/display.hpp"
#include "data/names.hpp"
#include "helpers.hpp"
#include "showdown.hpp"

namespace birch::release {

// One team of the baked text: its name (the header's, less "[format] "),
// its paste (the text after the header, as written) and its sets.
struct Team {
  std::string name;
  std::string paste;
  std::vector<hoenn::helpers::Pokemon> sets;
};

namespace detail {

inline std::string_view trim(std::string_view s) {
  while (!s.empty() && std::isspace(uint8_t(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(uint8_t(s.back()))) s.remove_suffix(1);
  return s;
}

inline std::string pack_name(std::string_view s) {
  std::string out;
  for (const char c : s) {
    if (std::isalnum(uint8_t(c))) out += c;
  }
  return out;
}

inline std::string title(std::string_view id) {
  std::string s(id);
  if (!s.empty()) s[0] = char(std::toupper(uint8_t(s[0])));
  return s;
}

// A Stats in packed order (HP, Atk, Def, SpA, SpD, Spe), `blank` values left
// out; empty if all are blank.
inline std::string spread(const hoenn::Stats& s, uint16_t blank) {
  const uint16_t v[6] = {s.hp, s.atk, s.def, s.spa, s.spd, s.spe};
  bool all = true;
  for (const uint16_t x : v) all &= x == blank;
  if (all) return "";
  std::string out;
  for (size_t i = 0; i < 6; i++) {
    if (i) out += ',';
    if (v[i] != blank) out += std::to_string(v[i]);
  }
  return out;
}

inline std::string hidden_power_type(const hoenn::Stats& ivs) {
  return title(hoenn::names::TYPE_IDS[uint8_t(hoenn::get(hoenn::hidden_power(ivs).move).type)]);
}

} // namespace detail

// Every team of a file of "=== [format] name ===" headers, in order. Throws
// std::runtime_error naming a team hoenn can't parse.
inline std::vector<Team> read_teams(std::string_view text) {
  std::vector<Team> out;
  size_t at = text.starts_with("===") ? 0 : text.find("\n===");
  if (at != std::string_view::npos && at > 0) at++;
  while (at != std::string_view::npos) {
    const size_t eol = std::min(text.find('\n', at), text.size());
    std::string_view header = detail::trim(text.substr(at, eol - at));
    const size_t next = text.find("\n===", eol);
    const std::string_view body = text.substr(eol, (next == std::string_view::npos ? text.size() : next + 1) - eol);
    header = detail::trim(header.substr(3, header.size() - 6));
    if (header.starts_with('[') && header.find("] ") != std::string_view::npos) {
      header.remove_prefix(header.find("] ") + 2);
    }
    hoenn::RNG rng{1};
    const auto parsed = hoenn::showdown::parse_team(body, rng);
    if (!parsed.value) throw std::runtime_error(std::string(header) + ": " + parsed.error);
    out.push_back({std::string(header), std::string(detail::trim(body)), parsed.value->pokemon});
    at = next == std::string_view::npos ? next : next + 1;
  }
  return out;
}

// The fingerprint order: the lead first, the rest by species ID, each set's
// moves by move ID (Nones last).
inline std::vector<hoenn::helpers::Pokemon> fingerprint(std::vector<hoenn::helpers::Pokemon> sets) {
  using namespace hoenn;
  auto species_id = [](const helpers::Pokemon& p) { return names::SPECIES_IDS[uint16_t(p.species)]; };
  if (sets.size() > 2) {
    std::stable_sort(sets.begin() + 1, sets.end(),
                     [&](const helpers::Pokemon& a, const helpers::Pokemon& b) { return species_id(a) < species_id(b); });
  }
  for (helpers::Pokemon& p : sets) {
    std::stable_sort(p.moves, p.moves + 4, [](Move a, Move b) {
      if (a == Move::None || b == Move::None) return a != Move::None && b == Move::None;
      return names::MOVE_IDS[uint16_t(a)] < names::MOVE_IDS[uint16_t(b)];
    });
  }
  return sets;
}

// Showdown's packed format, in the order given (pass `fingerprint(sets)`).
inline std::string pack(const std::vector<hoenn::helpers::Pokemon>& team) {
  using namespace hoenn;
  std::string out;
  for (const helpers::Pokemon& s : team) {
    if (!out.empty()) out += ']';
    std::string moves;
    for (const Move m : s.moves) {
      if (m == Move::None) continue;
      if (!moves.empty()) moves += ',';
      moves += detail::pack_name(display::MOVE_NAMES[uint16_t(m)]);
      if (m == Move::HiddenPower) moves += detail::hidden_power_type(s.ivs);
    }
    // name|species|item|ability|moves|nature|evs|gender|ivs|shiny|level|happiness
    out += detail::pack_name(display::SPECIES_NAMES[uint16_t(s.species)]) + "||" +
           detail::pack_name(display::ITEM_NAMES[uint8_t(s.item)]) + "|" +
           detail::pack_name(display::ABILITY_NAMES[uint8_t(s.ability)]) + "|" + moves + "|" +
           detail::title(showdown::detail::NATURE_IDS[uint8_t(s.nature)]) + "|" + detail::spread(s.evs, 0) + "||" +
           detail::spread(s.ivs, 31) + "||" + (s.level == 100 ? "" : std::to_string(s.level)) + "|" +
           (s.happiness == 255 ? "" : std::to_string(s.happiness));
  }
  return out;
}

// What `teams` prints: "  N. name" per team, numbered from 1.
inline std::string list(const std::vector<Team>& teams) {
  std::string out;
  for (size_t i = 0; i < teams.size(); i++) {
    const std::string n = std::to_string(i + 1);
    out += std::string(n.size() < 3 ? 3 - n.size() : 0, ' ') + n + ". " + teams[i].name + "\n";
  }
  return out;
}

// What `teams N` prints: the team's header and paste as the file has them.
inline std::string paste(const Team& t) { return "=== [gen3ou] " + t.name + " ===\n\n" + t.paste + "\n"; }

} // namespace birch::release
