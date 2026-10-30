// The C++ validator against Showdown's verdicts: reads the cases
// fuzz_validator.cjs writes (gen 3 OU) and reports every disagreement.
//
//   node tests/cpp/fuzz_validator.cjs 20000 2000 1 > cases.txt
//   check_validator cases.txt
#include "model/validator.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: check_validator cases.txt\n");
    return 2;
  }
  std::ifstream file(argv[1]);
  std::string line;
  size_t sets = 0, teams = 0, threw = 0, fails = 0, legal = 0;
  while (std::getline(file, line)) {
    const size_t bar = line.find(" | ");
    const std::string head = line.substr(0, bar), why = bar == std::string::npos ? "" : line.substr(bar + 3);
    std::istringstream in(head);
    std::string kind;
    in >> kind;
    std::vector<birch::PokemonSet> team;
    int n = 1;
    if (kind == "team") in >> n;
    for (int k = 0; k < n; ++k) {
      int v[23];
      for (int& x : v) in >> x;
      birch::PokemonSet s;
      s.species = hoenn::Species(v[0]);
      s.ability = hoenn::Ability(v[1]);
      s.item = hoenn::Item(v[2]);
      s.nature = hoenn::Nature(v[3]);
      s.level = uint8_t(v[4]);
      s.gender = hoenn::Gender(v[5]);
      s.shiny = v[6];
      s.ivs = {uint16_t(v[7]), uint16_t(v[8]), uint16_t(v[9]), uint16_t(v[10]), uint16_t(v[11]), uint16_t(v[12])};
      s.evs = {uint16_t(v[13]), uint16_t(v[14]), uint16_t(v[15]), uint16_t(v[16]), uint16_t(v[17]), uint16_t(v[18])};
      for (int i = 0; i < 4; ++i) s.moves[i] = hoenn::Move(v[19 + i]);
      team.push_back(s);
    }
    int verdict;
    in >> verdict;
    if (verdict == 2) {
      ++threw;
      continue;
    }
    const char* got = kind == "team" ? validate_team<birch::Format::OU>(team) : birch::validate_set<birch::Format::OU>(team[0]);
    (kind == "team" ? teams : sets)++;
    legal += !verdict;
    if ((got != nullptr) != (verdict != 0)) {
      if (++fails <= 40) {
        std::printf("%s: showdown %s, port %s [%s]\n  %s\n", kind.c_str(), verdict ? "illegal" : "legal",
                    got ? "illegal" : "legal", got ? got : "", line.substr(0, 200).c_str());
        if (verdict) std::printf("  showdown: %s\n", why.substr(0, 300).c_str());
      }
    }
  }
  std::printf("%zu sets, %zu teams (%zu legal), %zu Showdown threw on, %zu disagreements\n", sets, teams, legal,
              threw, fails);
  return fails != 0;
}
