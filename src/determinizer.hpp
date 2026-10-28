// The determinizer (draft, 2026-10-28; the user's design): the other side's
// team drawn from a pool of teams by what the log has shown of it, the
// discrete facts in one side of Bookkeeping::sets (species, level, the moves,
// the starting item and ability).
//
// A team's distance to the facts is the number of seen Pokémon none of its
// sets can be, each set matched to one Pokémon at most (a maximum matching;
// under Species Clause, by species), plus the difference in team size. Its
// unmatched sets fill the unseen Pokémon, so a seen ABCDE and a team ABCDFG
// are at distance 1. A determinization draws uniformly from the nearest
// teams, whatever their distance. A team past 0 is used as it is, its
// leftover sets standing in for the Pokémon it can't be: for Ataraxos
// rollouts a wrong world is one sample among many.
//
// Not compared: the gender (a team file's is random when it gives none).

#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "helpers.hpp"
#include "model/known.hpp"

namespace birch {

namespace determinizer {

// Whether `p` can be the Pokémon `k` describes.
constexpr bool fits(const hoenn::helpers::Pokemon& p, const KnownSet& k) {
  if (!k.species.known() || k.species.get() != p.species) return false;
  if (k.level != 0 && k.level != p.level) return false;
  if (k.item.known() && k.item.get() != p.item) return false;
  if (k.ability.known() && k.ability.get() != p.ability) return false;
  for (const Known<hoenn::Move> m : k.moves) {
    if (!m.known()) continue;
    bool found = false;
    for (const hoenn::Move t : p.moves) {
      found |= t == m.get() || (hoenn::is_hidden_power(t) && hoenn::is_hidden_power(m.get()));
    }
    if (!found) return false;
  }
  return true;
}

// Kuhn's augmenting path from seen Pokémon i; `owner[j]` is the Pokémon set j
// is matched to, or -1.
constexpr bool augment(uint8_t i, const std::array<uint8_t, 6>& fit, uint8_t& tried, std::array<int8_t, 6>& owner) {
  for (uint8_t j = 0; j < 6; ++j) {
    if (!(fit[i] >> j & 1) || (tried >> j & 1)) continue;
    tried |= uint8_t(1 << j);
    if (owner[j] < 0 || augment(uint8_t(owner[j]), fit, tried, owner)) {
      owner[j] = int8_t(i);
      return true;
    }
  }
  return false;
}

} // namespace determinizer

struct Match {
  uint8_t distance;
  // The team's set for each Pokémon, numbered as `sets` are, or -1 past the
  // team's sets.
  std::array<int8_t, 6> set;
};

// `team` against `seen`, one side of Bookkeeping::sets, of a side of
// `teamsize` Pokémon.
constexpr Match match(std::span<const hoenn::helpers::Pokemon> team, const std::array<KnownSet, 6>& seen,
                      uint8_t teamsize) {
  using namespace determinizer;
  const size_t n = team.size() < 6 ? team.size() : 6;
  std::array<uint8_t, 6> fit{};
  uint8_t revealed = 0;
  for (uint8_t i = 0; i < 6; ++i) {
    if (!seen[i].species.known()) continue;
    revealed++;
    for (uint8_t j = 0; j < n; ++j) fit[i] |= uint8_t(fits(team[j], seen[i]) << j);
  }
  std::array<int8_t, 6> owner{-1, -1, -1, -1, -1, -1};
  uint8_t matched = 0;
  for (uint8_t i = 0; i < 6; ++i) {
    uint8_t tried = 0;
    if (fit[i] != 0 && augment(i, fit, tried, owner)) matched++;
  }
  Match out{uint8_t(revealed - matched + (n > teamsize ? n - teamsize : teamsize - n)), {-1, -1, -1, -1, -1, -1}};
  for (uint8_t j = 0; j < n; ++j) {
    if (owner[j] >= 0) out.set[owner[j]] = int8_t(j);
  }
  // The leftover sets, in the team's order, fill the rest.
  uint8_t next = 0;
  for (uint8_t i = 0; i < teamsize; ++i) {
    if (out.set[i] >= 0) continue;
    while (next < n && owner[next] >= 0) next++;
    if (next == n) break;
    out.set[i] = int8_t(next++);
  }
  return out;
}

// The indices of `pool`'s teams nearest `seen`; `distance` gets theirs.
inline std::vector<uint32_t> nearest(std::span<const std::vector<hoenn::helpers::Pokemon>> pool,
                                     const std::array<KnownSet, 6>& seen, uint8_t teamsize,
                                     uint8_t* distance = nullptr) {
  std::vector<uint32_t> out;
  uint8_t best = UINT8_MAX;
  for (uint32_t t = 0; t < pool.size(); ++t) {
    const uint8_t d = match(pool[t], seen, teamsize).distance;
    if (d > best) continue;
    if (d < best) {
      best = d;
      out.clear();
    }
    out.push_back(t);
  }
  if (distance) *distance = best;
  return out;
}

// One of `nearest`, uniformly.
template <class RNG> uint32_t sample(const std::vector<uint32_t>& nearest, RNG& rng) {
  return nearest[std::uniform_int_distribution<size_t>(0, nearest.size() - 1)(rng)];
}

} // namespace birch
