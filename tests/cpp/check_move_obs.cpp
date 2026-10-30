// MoveObs: the default, every update from every state, slot isolation, and
// the constructor. Every move of every set in the given team files (hoenn's
// teams/ou/*.txt, all legal in OU) must stay possible under OU.
#include "model/move_obs.hpp"
#include "showdown.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
int main(int argc, char** argv) {
  using hoenn::Move; using K = birch::Knows;
  int f = 0;
  birch::MoveObs d;
  for (size_t i = 0; i < hoenn::MOVES; ++i)
    if (d[Move(i)] != K::MightHave) { printf("default %zu\n", i); ++f; }
  const K see[4] = {K::Contradiction, K::Has, K::Has, K::Contradiction};
  const K out[4] = {K::CantHave, K::CantHave, K::Contradiction, K::Contradiction};
  for (size_t i = 0; i < hoenn::MOVES; ++i)
    for (int k = 0; k < 4; ++k) {
      birch::MoveObs a, b;
      a[Move(i)] = K(k); b[Move(i)] = K(k);
      a.see(Move(i)); b.rule_out(Move(i));
      if (a[Move(i)] != see[k] || b[Move(i)] != out[k]) { printf("update %zu %d\n", i, k); ++f; }
      for (size_t j = 0; j < hoenn::MOVES; ++j)
        if (j != i && (a[Move(j)] != K::MightHave || b[Move(j)] != K::MightHave)) {
          printf("neighbour %zu %zu\n", i, j); ++f; break;
        }
    }
  const auto N = birch::Assumptions::None;
  birch::MoveObs ty(hoenn::Species::Tyranitar, birch::Format::OU, N), sm(hoenn::Species::Smeargle, birch::Format::OU, N);
  if (ty[Move::DragonDance] != K::MightHave || ty[Move::Spore] != K::CantHave ||
      ty[Move::DoubleTeam] != K::CantHave || ty[Move::Fissure] != K::CantHave || ty[Move::Swagger] != K::CantHave ||
      ty[Move::None] != K::CantHave) { puts("tyranitar ou"); ++f; }
  if (sm[Move::Spore] != K::MightHave || sm[Move::Ingrain] != K::CantHave ||
      sm[Move::Struggle] != K::CantHave) { puts("smeargle ou"); ++f; }
  for (birch::Format fm : {birch::Format::Hackmons, birch::Format::Custom}) {
    birch::MoveObs h(hoenn::Species::Unown, fm, N);
    for (size_t i = 1; i < hoenn::MOVES; ++i)
      if (h[Move(i)] != K::MightHave) { printf("hackmons/custom %zu\n", i); ++f; break; }
  }
  size_t sets = 0;
  hoenn::RNG rng{0};
  for (int a = 1; a < argc; ++a) {
    std::ifstream in(argv[a]);
    std::stringstream ss;
    ss << in.rdbuf();
    for (const auto& team : hoenn::showdown::parse_teams(ss.str(), rng)) {
      if (!team.value) continue;
      for (const auto& p : team.value->pokemon) {
        ++sets;
        const birch::MoveObs o(p.species, birch::Format::OU, N);
        for (Move m : p.moves)
          if (m != Move::None && o[m] != K::MightHave) {
            printf("%s: move %d ruled out for species %d\n", argv[a], int(m), int(p.species)); ++f;
          }
      }
    }
  }
  printf("%zu sets from team files\n", sets);
  printf("%s\n", f ? "FAIL" : "ok");
  return f != 0;
}
