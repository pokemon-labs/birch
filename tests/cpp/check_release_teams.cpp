// src/release/teams.hpp on a team file (draft, 2026-11-09):
//
//   check_release_teams [TEAMS] [PACKED_OUT] [SORTED_OUT]
//
// TEAMS is teams/cringe.txt by default. Checks:
//   - read_teams reads every team hoenn's parse_teams does, same names (less
//     "[format] ") and sets;
//   - fingerprint keeps the lead and every set (same fields, same moves as a
//     multiset), and sorts the rest by species ID and each set's moves by
//     move ID;
//   - `paste` reads back to the file's sets in the file's order.
// PACKED_OUT gets "name<TAB>packed" in the file's order (for comparing with
// python/play/team_request.py's pack), SORTED_OUT in the fingerprint order
// (for Showdown's validator). Prints the failures; exits 1 on any.

#include <cstdio>
#include <fstream>
#include <iterator>

#include "release/teams.hpp"

using namespace hoenn;

static bool same_set(const helpers::Pokemon& a, const helpers::Pokemon& b, bool moves_in_order) {
  Move ma[4], mb[4];
  std::copy(a.moves, a.moves + 4, ma);
  std::copy(b.moves, b.moves + 4, mb);
  if (!moves_in_order) {
    std::sort(ma, ma + 4);
    std::sort(mb, mb + 4);
  }
  return a.species == b.species && a.item == b.item && a.ability == b.ability && a.nature == b.nature &&
         a.level == b.level && a.happiness == b.happiness && a.ivs == b.ivs && a.evs == b.evs &&
         std::equal(ma, ma + 4, mb);
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "teams/cringe.txt";
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "can't read %s\n", path);
    return 2;
  }
  const std::string text{std::istreambuf_iterator<char>(f), {}};
  int fails = 0, sets = 0;
  auto fail = [&](const std::string& team, const std::string& why) {
    if (fails++ < 20) std::printf("FAIL %s: %s\n", team.c_str(), why.c_str());
  };
  const std::vector<birch::release::Team> teams = birch::release::read_teams(text);
  RNG rng{1};
  const auto ref = showdown::parse_teams(text, rng);
  if (ref.size() != teams.size()) fail("all", "team count " + std::to_string(teams.size()));
  std::ofstream packed(argc > 2 ? argv[2] : "/dev/null"), sorted(argc > 3 ? argv[3] : "/dev/null");
  for (size_t i = 0; i < std::min(ref.size(), teams.size()); i++) {
    const birch::release::Team& t = teams[i];
    if (!ref[i].value || ref[i].value->name.find(t.name) == std::string::npos ||
        ref[i].value->pokemon.size() != t.sets.size()) {
      fail(t.name, "differs from parse_teams");
      continue;
    }
    for (size_t k = 0; k < t.sets.size(); k++) {
      if (!same_set(t.sets[k], ref[i].value->pokemon[k], true)) fail(t.name, "set differs from parse_teams");
    }
    const std::vector<helpers::Pokemon> fp = birch::release::fingerprint(t.sets);
    packed << t.name << '\t' << birch::release::pack(t.sets) << '\n';
    sorted << t.name << '\t' << birch::release::pack(fp) << '\n';
    if (fp.size() != t.sets.size() || !same_set(fp[0], t.sets[0], false)) fail(t.name, "lead moved");
    std::vector<bool> used(t.sets.size());
    for (size_t k = 0; k < fp.size(); k++) {
      sets++;
      bool found = false;
      for (size_t j = 0; j < t.sets.size() && !found; j++) {
        if (!used[j] && same_set(fp[k], t.sets[j], false)) used[j] = found = true;
      }
      if (!found) fail(t.name, "set " + std::to_string(k + 1) + " isn't one of the team's");
      for (int m = 0; m + 1 < 4 && fp[k].moves[m + 1] != Move::None; m++) {
        if (names::MOVE_IDS[uint16_t(fp[k].moves[m])] > names::MOVE_IDS[uint16_t(fp[k].moves[m + 1])]) {
          fail(t.name, "moves not sorted");
        }
      }
      if (k >= 2 && names::SPECIES_IDS[uint16_t(fp[k - 1].species)] > names::SPECIES_IDS[uint16_t(fp[k].species)]) {
        fail(t.name, "species not sorted");
      }
    }
    const std::vector<birch::release::Team> back = birch::release::read_teams(birch::release::paste(t));
    if (back.size() != 1 || back[0].name != t.name || back[0].sets.size() != t.sets.size()) {
      fail(t.name, "paste doesn't read back");
      continue;
    }
    for (size_t k = 0; k < t.sets.size(); k++) {
      if (!same_set(back[0].sets[k], t.sets[k], true)) fail(t.name, "paste reads back different");
    }
  }
  std::printf("check_release_teams: %zu teams, %d sets, %d failures\n", teams.size(), sets, fails);
  return fails || teams.empty() ? 1 : 0;
}
