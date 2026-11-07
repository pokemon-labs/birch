// The history sampler (ataraxos's, ~/oak/ataraxos on main2; the user's design,
// 2026-11-01, ported to Gen 3 2026-11-04): a world for a search rollout, made
// up from our Bookkeeping and a guess at the foe's team, with the foe's
// history for the net to read before it plays the foe's side. Nothing is
// replayed: the world is our bookkeeping with the foe's unrevealed sets filled
// in, and our own side from what only we know (the truth in self-play, the
// request on the ladder: `own_from_request`). Bookkeeping stays what the log
// alone determines, since the state tokens read it.
//
// The guess, strongest first:
// - a pool team every revealed Pokémon fits (determinizer::fits: species,
//   level, the item and ability the log named, its revealed moves among the
//   set's; one set each, a maximum matching), drawn by the pool's prior: its
//   revealed Pokémon take their sets, the unseen ones its leftover sets;
// - no team fits: each pool set weighs the sum of prior / |team| over the
//   teams with it; a revealed Pokémon draws a set of its species that fits, an
//   unseen slot any set of a species not used yet;
// - no set of its species fits: its nearest set (the most revealed facts
//   matched), overridden by what's revealed; with no set of its species, a
//   flat spread, its first ability and random learnset moves. Only so a world
//   can always be built.
// The prior is uniform (the corpus isn't ordered by rating), rank decay by
// `ratio`, or any weights (`set_prior`).
//
// Not used: what the log rules out without naming it (no Leftovers heal, no
// Intimidate line, Speed orders, damage). A guess can contradict those.
//
// The foe's history: our own view's bytes, update by update, read as the foe
// (tokenize with viewer = the foe, so every ident flips), not what Showdown
// would have sent it. HP is made consistent: the foe's own HP is exact in its
// lines, each Pokémon's a running estimate from the percent we saw
// (sampler::hp_from_percent), out of the guess's max HP; ours becomes a
// percent of 100. Our Pressure line is dropped and the guess's Pressure added,
// as the foe's view has them. The foe's request after each
// update is request_data on our bookkeeping after that update with the same
// guess filled in and the foe's HP set to the same estimates, so its requests,
// its lines and the world agree. A Wait isn't a decision: its lines join the
// next summary, as BattleData's chunk does.
//
// The foe's Bookkeeping (Sample::foe, for its state tokens) is ours with the
// HP fields swapped: Bookkeeping reads every view alike and the two views
// differ only there (and in the Pressure above, so its PP can be off by what
// Pressure took).
//
// The numbering: our side by party position, the foe's by first appearance
// (our view's, and bookkeeping's storage), on both sides of the history and
// the world. A rollout's Views keep it (`views`).
//
// What hoenn holds and Bookkeeping doesn't is rebuilt from the log where it
// decides the choices (`restore_locks`: Choice Band, Encore's move, Recharge,
// the charges, Thrash, Uproar) and else left 0, for both sides of a ladder
// world: `attract_source`, `truant_turn`, Rollout's and Bide's locks, a future
// attack's damage (a future attack half known is dropped).
//
// `root_request`: the battle's Request at a decision, from the log. A faint
// replacement cancels the turn's other actions (hoenn's Phase), so a faint
// phase needs only whether the residuals have run. Not searched: a Baton
// Pass's switch (the foe's queued action is hidden) and a replacement asked
// again after another replacement.

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "bookkeeping.hpp"
#include "chance.hpp"
#include "determinizer.hpp"
#include "helpers.hpp"
#include "model/learnsets.hpp"
#include "random_team.hpp"
#include "obs.hpp"
#include "request_data.hpp"
#include "tokens.hpp"
#include "view.hpp"

namespace birch {

using Set = hoenn::helpers::Pokemon;

namespace sampler {

// The HP in [hp - 1, hp] percent of `max` nearest what we believed: `est`
// while it still shows `hp`, else the middle of that percent (hoenn's
// hp_percent rounds up).
constexpr uint16_t hp_from_percent(uint16_t est, uint16_t max, uint16_t hp, uint16_t of) {
  if (hp == 0) return 0;
  if (hoenn::protocol::hp_percent(est, max) == uint16_t(uint32_t(hp) * 100 / of)) return est;
  if (hp >= of) return max;
  const uint32_t lo = uint32_t(max) * (hp - 1) / of + 1;
  const uint32_t hi = hp == of - 1 ? max - 1u : uint32_t(max) * hp / of;
  return uint16_t((lo + std::max(lo, hi)) / 2);
}

inline bool has(const Set& s, hoenn::Move m) {
  for (const hoenn::Move t : s.moves) {
    if (t == m || (hoenn::is_hidden_power(t) && hoenn::is_hidden_power(m))) return true;
  }
  return false;
}

// What makes two sets one: everything but the gender (a team file's is random
// when it gives none) and the scenario fields.
inline std::string key(const Set& s) {
  std::string k;
  const auto add = [&](const auto& v) { k.append(reinterpret_cast<const char*>(&v), sizeof(v)); };
  add(s.species);
  std::array<hoenn::Move, 4> m{s.moves[0], s.moves[1], s.moves[2], s.moves[3]};
  std::sort(m.begin(), m.end());
  add(m);
  add(s.item);
  add(s.ability);
  add(s.level);
  add(s.nature);
  add(s.ivs);
  add(s.evs);
  add(s.happiness);
  return k;
}

// How many of `k`'s revealed facts `s` has.
inline int overlap(const Set& s, const KnownSet& k) {
  int n = 0;
  n += k.item.known() && k.item.get() == s.item;
  n += k.ability.known() && k.ability.get() == s.ability;
  for (const Known<hoenn::Move> m : k.moves) n += m.known() && has(s, m.get());
  return n;
}

// `s` with `k`'s revealed facts: its moves keep their slots, and a revealed
// move it lacks takes the first slot no revealed move holds.
inline Set overlay(Set s, const KnownSet& k) {
  s.species = k.species.get();
  if (k.level != 0) s.level = k.level;
  if (k.gender.known()) s.gender = k.gender.get();
  if (k.item.known()) s.item = k.item.get();
  if (k.ability.known()) s.ability = k.ability.get();
  if (s.ability == hoenn::Ability::None) s.ability = hoenn::get(s.species).abilities[0];
  bool revealed[4] = {};
  for (const Known<hoenn::Move> m : k.moves) {
    if (!m.known()) continue;
    for (int i = 0; i < 4; i++) {
      if (s.moves[i] == m.get() || (hoenn::is_hidden_power(s.moves[i]) && hoenn::is_hidden_power(m.get()))) {
        revealed[i] = true;
      }
    }
  }
  for (const Known<hoenn::Move> m : k.moves) {
    if (!m.known() || has(s, m.get())) continue;
    for (int i = 0; i < 4; i++) {
      if (revealed[i]) continue;
      s.moves[i] = hoenn::is_hidden_power(m.get()) ? hoenn::Move::HiddenPower : m.get();
      revealed[i] = true;
      break;
    }
  }
  // The moves packed at the front, as init_pokemon wants them.
  std::stable_partition(s.moves, s.moves + 4, [](hoenn::Move m) { return m != hoenn::Move::None; });
  return s;
}

// Random moves `species` learns in `s`'s empty slots.
template <class RNG> void fill_random(Set& s, RNG& rng) {
  std::vector<hoenn::Move> rest;
  for (uint16_t m = 1; m < hoenn::CARTRIDGE_MOVES; m++) {
    const hoenn::Move move = hoenn::Move(m);
    if (learns(s.species, move) && !hoenn::is_hidden_power(move) && !has(s, move)) rest.push_back(move);
  }
  std::shuffle(rest.begin(), rest.end(), rng);
  for (hoenn::Move& m : s.moves) {
    if (m != hoenn::Move::None || rest.empty()) continue;
    m = rest.back();
    rest.pop_back();
  }
}

// randomize_hidden resamples only counters already nonzero: marks those the
// Durations count for the active `a` (its party Pokémon `pm`).
inline void seed_counters(hoenn::ActivePokemon& a, const hoenn::Pokemon& pm, const hoenn::Durations::Side& dur) {
  hoenn::Volatiles& v = a.volatiles;
  if (dur.confusion && !v.confusion) v.confusion = 1;
  if (dur.disable && !v.disable_timer) v.disable_timer = 1;
  if (dur.encore && !v.encore_timer && v.encored_move != hoenn::Move::None) v.encore_timer = 1;
  if (dur.binding && !v.wrapped) v.wrapped = 1;
  if (!pm.status.asleep() && !pm.status.badly_poisoned()) v.status_counter = 0;
}

// The volatiles `who`'s active needs for its choices, which the log shows and
// Bookkeeping doesn't keep: `updates` end at the decision.
inline void restore_locks(hoenn::ActivePokemon& a, const hoenn::Pokemon& pm, hoenn::Player who,
                          const hoenn::Durations::Side& dur, std::span<const std::vector<Obs>> updates) {
  using hoenn::protocol::ArgType;
  using K = hoenn::Volatiles::Kind;
  hoenn::Move last = hoenn::Move::None, prepared = hoenn::Move::None;
  bool recharge = false, stop = false, missed = false;
  uint8_t rolls = 0; // Rollout's uses in a row
  int turns = 0; // |turn| lines passed: the last turn's messages are before one
  for (size_t u = updates.size(); u-- > 0 && !stop;) {
    const std::vector<Obs>& update = updates[u];
    for (size_t i = update.size(); i-- > 0;) {
      const Obs& o = update[i];
      if (o.type == ArgType::Turn) {
        turns++;
        continue;
      }
      if (o.type == ArgType::Switch || o.type == ArgType::Drag) {
        if (o.id(0).player() == who) {
          stop = true;
          break;
        }
        continue;
      }
      if (o.type == ArgType::Prepare && turns <= 1 && o.id(0).player() == who) {
        if (prepared == hoenn::Move::None && last == hoenn::Move::None) prepared = o.move(1);
      }
      if (o.type == ArgType::MustRecharge && turns <= 1 && o.id(0).player() == who) recharge = true;
      if (turns <= 1 && last == hoenn::Move::None) {
        // A miss ends a Rollout: the move line comes before these.
        missed |= (o.type == ArgType::Miss || o.type == ArgType::Fail || o.type == ArgType::Immune ||
                   o.type == ArgType::LastMiss || o.type == ArgType::Cant);
      }
      if (o.type == ArgType::Move && o.id(0).player() == who) {
        const hoenn::Move m = o.move(1);
        // Prepare's Move line comes first, so a later one is the release.
        if (last == hoenn::Move::None) last = m;
        if (m == last && (m == hoenn::Move::Rollout || m == hoenn::Move::IceBall)) {
          rolls++;
        } else if (last == hoenn::Move::Rollout || last == hoenn::Move::IceBall) {
          stop = true;
          break;
        }
      }
    }
    const bool rolling = last == hoenn::Move::Rollout || last == hoenn::Move::IceBall;
    if (last != hoenn::Move::None && turns >= 2 && !rolling) break;
  }
  hoenn::Volatiles& v = a.volatiles;
  v.last_move = last;
  if (last == hoenn::Move::None) return;
  if (pm.item == hoenn::Item::ChoiceBand && !a.volatiles.transformed) v.choice_move = last;
  if (dur.encore) {
    for (uint8_t k = 0; k < 4; k++) {
      const hoenn::Move m = a.moves[k].id;
      if (m == last || (hoenn::is_hidden_power(m) && hoenn::is_hidden_power(last))) {
        v.encored_move = m;
        v.encored_slot = k;
      }
    }
  }
  if (recharge) {
    v.kind = K::Recharge;
    v.lock = 1;
    v.locked_move = last;
  } else if (prepared != hoenn::Move::None) {
    v.kind = prepared == hoenn::Move::Fly || prepared == hoenn::Move::Bounce ? K::OnAir
             : prepared == hoenn::Move::Dig                                  ? K::Underground
             : prepared == hoenn::Move::Dive                                 ? K::Underwater
                                                                             : K::Charge;
    v.lock = 1;
    v.locked_move = prepared;
  } else if ((last == hoenn::Move::Rollout || last == hoenn::Move::IceBall) && rolls < 5 && !missed) {
    v.kind = K::Rollout;
    v.lock = rolls;
    v.locked_move = last;
  } else if (dur.attacking) {
    v.kind = last == hoenn::Move::Uproar ? K::Uproar : K::Thrash;
    v.lock = 1;
    v.locked_move = last;
  }
}

// A future attack the bookkeeping holds half of is dropped.
inline void tidy_future(hoenn::Side& s) {
  if ((s.conditions.future_sight == 0) == (s.future_sight_move == hoenn::Move::None)) return;
  s.future_sight_move = hoenn::Move::None;
  s.future_sight_damage = 0;
  s.conditions.future_sight = 0;
  s.conditions.future_user = 0;
}

constexpr bool seen(const hoenn::Pokemon& p) {
  return p.species != Bookkeeping::UNKNOWN && p.species != hoenn::Species::None;
}

} // namespace sampler

// The battle's Request at a decision of `now`, the Bookkeeping after
// `updates` (`after` after each), if it can be read off the log (above).
inline std::optional<hoenn::Request> root_request(const Bookkeeping& now, std::span<const std::vector<Obs>> updates,
                                                  std::span<const Bookkeeping> after) {
  using hoenn::Choice;
  using hoenn::protocol::ArgType;
  const hoenn::Result r = now.result;
  if (now.battle.turn == 0 || updates.empty() || r.over()) return std::nullopt;
  hoenn::Request q{};
  if (r.p1() == Choice::Move && r.p2() == Choice::Move) return q;
  if (r.p1() == Choice::Move || r.p2() == Choice::Move) return std::nullopt;
  const std::vector<Obs>& last = updates.back();
  const auto in_last = [&](ArgType t) {
    return std::any_of(last.begin(), last.end(), [&](const Obs& o) { return o.type == t; });
  };
  if (!in_last(ArgType::Faint)) return std::nullopt; // a Baton Pass
  if (after.size() >= 2) {
    const hoenn::Result before = after[after.size() - 2].result;
    const bool replacing = before.p1() != Choice::Move || before.p2() != Choice::Move;
    if (replacing && !in_last(ArgType::Turn)) return std::nullopt; // asked again
  }
  const History h{updates.first(updates.size() - 1), std::span(last)};
  q.phase = bookkeeping::residuals_ran(h) ? hoenn::Phase::FaintAfterResiduals : hoenn::Phase::FaintAfterAction;
  return q;
}

// Our side of a world from the last request: `party` its Pokémon's party
// positions, `bk` our Bookkeeping, `base` each party position's own moves (the
// request's are the active's now: Mimic's and Transform's). What the request
// doesn't give: the nature
// (Hardy; only the confusion berries read it), Hidden Power's power (70),
// happiness (from Return's or Frustration's power, else 255).
inline hoenn::Side own_from_request(const RequestData& rq, const std::array<uint8_t, 6>& party,
                                    const std::array<std::array<hoenn::Move, 4>, 6>& base, const Bookkeeping& bk,
                                    hoenn::Player us, std::span<const std::vector<Obs>> updates) {
  using namespace hoenn;
  const Side& kb = bk.battle.side(us);
  Side s = kb;
  s.attract_source = 0;
  s.truant_turn = 0;
  sampler::tidy_future(s);
  bool used[6] = {};
  for (uint8_t k = 0; k < rq.size; k++) {
    s.order[k] = uint8_t(party[k] + 1);
    used[party[k]] = true;
  }
  for (uint8_t k = rq.size, i = 0; k < 6; k++) {
    while (used[i]) i++;
    s.order[k] = uint8_t(++i);
  }
  for (Pokemon& p : s.pokemon) p = Pokemon{};
  for (uint8_t k = 0; k < rq.size; k++) {
    const RequestData::Pokemon& q = rq.side[k];
    const Pokemon& known = kb.pokemon[party[k]];
    const bool seen = sampler::seen(known);
    Pokemon& p = s.pokemon[party[k]];
    p.stats = q.stats;
    p.stats.hp = q.max_hp;
    p.hp = q.hp;
    p.species = q.species;
    const SpeciesData& sp = get(q.species);
    p.types[0] = seen && hoenn::detail::valid(known.types[0]) ? known.types[0] : sp.types[0];
    p.types[1] = seen && hoenn::detail::valid(known.types[1]) ? known.types[1] : sp.types[1];
    p.level = q.level;
    // The request's status has no sleep count or Rest flag; the bookkeeping's
    // has Rest's.
    p.status = q.hp == 0 ? Status::none() : seen && known.status.any() ? known.status : q.status;
    p.item = q.item;
    p.ability = q.base_ability;
    p.happiness = 255;
    p.personality = Personality::init(q.gender, Nature::Hardy);
    p.hidden_power = 70;
    p.hidden_power_type = Type::Dark;
    const RequestData::Active* active = q.active && rq.kind == RequestData::Move_ ? &rq.active : nullptr;
    for (int i = 0; i < 4; i++) {
      const Move m = base[party[k]][i];
      if (m == Move::None) continue;
      uint8_t pp = max_pp(m);
      if (seen) {
        for (const MoveSlot& ms : known.moves) {
          if (ms.id == Bookkeeping::UNKNOWN_MOVE) continue;
          const bool same = ms.id == m || (is_hidden_power(m) && (ms.id == Move::HiddenPower || is_hidden_power(ms.id)));
          if (same) pp = std::min(ms.pp, pp);
        }
      }
      if (active && !active->locked) {
        for (const RequestData::ActiveMove& a : active->moves) {
          if (a.id == m) pp = a.pp;
        }
      }
      p.moves[i] = {m, pp};
      if (is_hidden_power(m)) p.hidden_power_type = get(m).type;
      if (q.moves[i] != m) continue;
      if (m == Move::Return && q.power[i]) p.happiness = uint8_t(std::min(255, (q.power[i] * 25 + 9) / 10));
      if (m == Move::Frustration && q.power[i]) p.happiness = uint8_t(std::max(0, 255 - (q.power[i] * 25 + 9) / 10));
    }
  }
  const Pokemon& pm = s.get(1);
  ActivePokemon& a = s.active;
  const bool transformed = a.volatiles.transformed;
  const ActivePokemon& t = bk.battle.side(foe(us)).active;
  a.stats = transformed ? t.stats : pm.stats;
  a.stats.hp = 0;
  a.hidden_power = pm.hidden_power;
  a.hidden_power_type = pm.hidden_power_type;
  uint8_t mimicked = 0;
  for (int k = 0; k < 4; k++) {
    if (rq.kind != RequestData::Move_ || rq.active.locked) {
      a.moves[k] = pm.moves[k];
      continue;
    }
    const RequestData::ActiveMove& m = rq.active.moves[k];
    a.moves[k] = m.id == Move::None ? MoveSlot{} : MoveSlot{m.id, m.pp};
    if (!transformed && m.id != Move::None && m.id != pm.moves[k].id) mimicked = uint8_t(mimicked | 1 << k);
  }
  a.volatiles.mimicked = mimicked & 15;
  if (a.species == Bookkeeping::UNKNOWN || a.species == Species::None) a.species = pm.species;
  if (!hoenn::detail::valid(a.types[0]) || !hoenn::detail::valid(a.types[1])) {
    a.types[0] = pm.types[0];
    a.types[1] = pm.types[1];
  }
  if (a.ability == Bookkeeping::UNKNOWN_ABILITY || a.ability == Ability::None) {
    a.ability = transformed && t.ability != Bookkeeping::UNKNOWN_ABILITY ? t.ability : pm.ability;
  }
  sampler::restore_locks(a, pm, us, bk.durations.get(us), updates);
  sampler::seed_counters(a, pm, bk.durations.get(us));
  return s;
}

// A player's summaries: summary i is tokens [ends[i - 1], ends[i]) (from 0)
// and requests[i]. The last is the decision now unless the player waits;
// tokens past the last end then join its next one.
struct Summaries {
  std::vector<Token> tokens;
  std::vector<uint32_t> ends;
  std::vector<RequestData> requests;
};

// The pool and its prior.
struct Pool {
  std::vector<hoenn::Team> teams;
  std::vector<double> prior; // sums to 1
  // Each distinct pool set and its weight, sum(prior / |team|) over the teams
  // with it; by species, indices into `sets`.
  std::vector<Set> sets;
  std::vector<double> set_weight;
  std::unordered_map<uint16_t, std::vector<uint32_t>> by_species;

  // `ratio` is the last team's prior over the first's, geometric between (1
  // is uniform).
  explicit Pool(std::vector<hoenn::Team> t, double ratio = 1) : teams(std::move(t)) {
    assert(!teams.empty() && ratio > 0 && ratio <= 1);
    std::vector<double> w(teams.size());
    const double step = teams.size() > 1 ? std::log(ratio) / double(teams.size() - 1) : 0;
    for (size_t i = 0; i < w.size(); i++) w[i] = std::exp(step * double(i));
    set_prior(w);
  }

  // Any non-negative weights, one per team.
  void set_prior(std::span<const double> w) {
    assert(w.size() == teams.size());
    double total = 0;
    for (double x : w) total += x;
    assert(total > 0);
    prior.assign(w.begin(), w.end());
    for (double& x : prior) x /= total;
    sets.clear();
    set_weight.clear();
    by_species.clear();
    std::unordered_map<std::string, uint32_t> index;
    for (size_t t = 0; t < teams.size(); t++) {
      for (const Set& s : teams[t]) {
        const auto [at, fresh] = index.try_emplace(sampler::key(s), uint32_t(sets.size()));
        if (fresh) {
          sets.push_back(s);
          set_weight.push_back(0);
          by_species[uint16_t(s.species)].push_back(at->second);
        }
        set_weight[at->second] += prior[t] / double(teams[t].size());
      }
    }
  }
};

// A guess at one side's sets, built, by bookkeeping's numbering (position k in
// mons[k]); past the team, species None.
struct Guess {
  enum Source : uint8_t { FromTeam, FromSets, Random };
  std::array<hoenn::Pokemon, 6> mons{};
  Source source = FromTeam; // the weakest step any Pokémon took
  uint32_t team = UINT32_MAX; // the pool team, when every set is one team's
};

// `who`'s true Pokémon by `now`'s numbering, from the real battle's side
// `real` (for tests): each revealed Pokémon its own (by species), the rest in
// party order. With `identity`, as the real side numbers them.
inline Guess true_guess(const Bookkeeping& now, hoenn::Player who, const hoenn::Side& real, bool identity = false) {
  Guess g;
  if (identity) {
    for (uint8_t k = 0; k < 6; k++) g.mons[k] = real.pokemon[k];
    return g;
  }
  std::array<bool, 6> used{};
  const hoenn::Side& side = now.battle.side(who);
  for (uint8_t k = 0; k < 6; k++) {
    if (!sampler::seen(side.pokemon[k])) continue;
    for (uint8_t j = 0; j < 6; j++) {
      if (used[j] || real.pokemon[j].species != side.pokemon[k].species) continue;
      g.mons[k] = real.pokemon[j];
      used[j] = true;
      break;
    }
  }
  uint8_t k = 0;
  for (uint8_t j = 0; j < 6; j++) {
    if (used[j] || real.pokemon[j].species == hoenn::Species::None) continue;
    while (k < 6 && side.pokemon[k].species != Bookkeeping::UNKNOWN) k++;
    if (k < 6) g.mons[k++] = real.pokemon[j];
  }
  return g;
}

// One world: the battle to roll out from, and the foe's history.
struct Sample : Summaries {
  Guess guess;
  hoenn::Battle battle;
  // The foe's Bookkeeping now, for its state tokens (above).
  Bookkeeping foe;
  bool valid = false;
};

// The views a world resumes with: ours numbers the foe's seen Pokémon as the
// bookkeeping does, the foe's keeps our party positions.
inline void world_views(const Bookkeeping& now, hoenn::Player us, hoenn::protocol::View (&v)[2]) {
  const hoenn::Player them = foe(us);
  hoenn::protocol::View& mine = v[size_t(us)];
  hoenn::protocol::View& other = v[size_t(them)];
  mine = {us};
  other = {them};
  const hoenn::Side& side = now.battle.side(them);
  for (uint8_t k = 0; k < 6; k++) {
    if (!sampler::seen(side.pokemon[k])) continue;
    mine.numbers[k] = uint8_t(k + 1);
    mine.revealed++;
  }
  for (uint8_t k = 0; k < 6; k++) other.numbers[k] = uint8_t(k + 1);
  other.revealed = 6;
}

// The guesses at one side of one decision: the pool teams that fit what `bk`
// has seen of side `who` are found once. Holds `pool` and `bk` by reference.
class Sampler {
 public:
  Sampler(const Pool& pool, const Bookkeeping& bk, hoenn::Player who) : pool_(pool), bk_(bk), who_(who) {
    const hoenn::Side& side = bk.battle.side(who);
    const auto& known = bk.sets[size_t(who)];
    for (uint8_t k = 0; k < 6; k++) {
      if (side.pokemon[k].species == hoenn::Species::None) continue;
      teamsize_++;
      if (sampler::seen(side.pokemon[k])) seen_ |= uint8_t(1 << k);
    }
    for (uint32_t t = 0; t < pool.teams.size(); t++) {
      const hoenn::Team& team = pool.teams[t];
      const size_t n = std::min<size_t>(team.size(), 6);
      std::array<uint8_t, 6> fit{};
      for (uint8_t k = 0; k < 6; k++) {
        if (!seen(k)) continue;
        for (uint8_t j = 0; j < n; j++) fit[k] |= uint8_t(determinizer::fits(team[j], known[k]) << j);
      }
      std::array<int8_t, 6> owner{-1, -1, -1, -1, -1, -1};
      bool all = true;
      for (uint8_t k = 0; k < 6 && all; k++) {
        if (!seen(k)) continue;
        uint8_t tried = 0;
        all = fit[k] && determinizer::augment(k, fit, tried, owner);
      }
      if (!all) continue;
      matches_.push_back({t, owner});
      cdf_.push_back((cdf_.empty() ? 0 : cdf_.back()) + pool.prior[t]);
    }
  }

  // The pool teams that fit.
  size_t matches() const { return matches_.size(); }
  bool matches(uint32_t team) const {
    return std::any_of(matches_.begin(), matches_.end(), [&](const Match_& m) { return m.team == team; });
  }

  template <class RNG> Guess guess(RNG& rng) const {
    std::array<Set, 6> sets{};
    Guess g;
    if (!matches_.empty() && cdf_.back() > 0) {
      const double u = std::uniform_real_distribution<double>(0, cdf_.back())(rng);
      const size_t i = std::min<size_t>(std::upper_bound(cdf_.begin(), cdf_.end(), u) - cdf_.begin(), cdf_.size() - 1);
      from_team(matches_[i], sets, g, rng);
    } else {
      g.source = Guess::FromSets;
      const auto& known = bk_.sets[size_t(who_)];
      for (uint8_t k = 0; k < 6; k++) {
        if (!seen(k)) continue;
        const uint16_t species = uint16_t(known[k].species.get());
        const int j = draw_set(rng, species, [&](const Set& s) { return determinizer::fits(s, known[k]); });
        if (j >= 0) {
          sets[k] = pool_.sets[size_t(j)];
          continue;
        }
        g.source = Guess::Random;
        sets[k] = nearest_set(known[k], rng);
      }
      fill_unseen(sets, g, rng);
    }
    build(sets, g, rng);
    return g;
  }

  // The world and the foe's history for guess `g` (of side `who`, the foe of
  // `us`, `bk` our Bookkeeping): `updates` are our view's updates and `after`
  // our Bookkeeping after each, from the game's start; `own` our side now,
  // `request` the battle's Request now; `seed` the world's RNG.
  // With `randomize` off, the world's hidden counters are left as the
  // bookkeeping's (to be randomized per rollout).
  Sample sample(const Guess& g, std::span<const std::vector<Obs>> updates, std::span<const Bookkeeping> after,
                const hoenn::Side& own, const hoenn::Request& request, uint64_t seed, bool randomize = true) const {
    assert(updates.size() == after.size());
    using hoenn::protocol::ArgType;
    const hoenn::Player foe = who_, us = hoenn::foe(who_);
    Sample out;
    out.guess = g;
    std::array<uint16_t, 7> max{}, est{}; // by position; 0: not seen yet
    for (uint8_t k = 1; k <= 6; k++) max[k] = g.mons[k - 1].stats.hp;

    std::vector<uint8_t> bytes;
    uint8_t pressure = 0; // the ident of a Pressure line to write
    const auto flush = [&] {
      if (!pressure) return;
      Obs a{};
      a.type = ArgType::Ability;
      a.data[0] = pressure;
      a.data[1] = uint8_t(hoenn::Ability::Pressure);
      a.data[2] = uint8_t(hoenn::protocol::AbilityFrom::Pressure);
      bytes.push_back(uint8_t(a.type));
      bytes.insert(bytes.end(), a.data, a.data + a.size());
      pressure = 0;
    };
    for (size_t t = 0; t < updates.size(); t++) {
      bytes.clear();
      bool over = false;
      for (const Obs& o : updates[t]) {
        Obs x = o;
        if (!rewrite(x, max, est)) continue;
        over |= x.type == ArgType::Win || x.type == ArgType::Tie;
        const bool spikes = x.type == ArgType::Damage && hoenn::protocol::Damage(x.u8(6)) == hoenn::protocol::Damage::Spikes;
        if (!spikes && x.type != ArgType::Faint && x.type != ArgType::Switch && x.type != ArgType::Drag) flush();
        bytes.push_back(uint8_t(x.type));
        bytes.insert(bytes.end(), x.data, x.data + x.size());
        // The foe's own Pressure, which our view hides: after the switch-ins
        // and their Spikes.
        if ((x.type == ArgType::Switch || x.type == ArgType::Drag) && x.id(0).player() == foe &&
            g.mons[x.id(0).position() - 1].ability == hoenn::Ability::Pressure) {
          pressure = x.data[0];
        }
      }
      flush();
      bytes.push_back(0);
      tokenize(bytes, foe, out.tokens);
      if (over) break;
      const hoenn::Result r = after[t].result;
      if (r.request(foe) == hoenn::Choice::Pass) continue;
      hoenn::Battle b = after[t].battle;
      fill(b, after[t], g, &est, updates.first(t + 1));
      out.requests.push_back(request_data(b, foe, r));
      out.ends.push_back(uint32_t(out.tokens.size()));
    }

    hoenn::Battle world = bk_.battle;
    world.request = request;
    world.side(us) = own;
    sampler::tidy_future(world.side(foe));
    fill(world, bk_, g, &est, updates);
    // Transformed, our stats are the foe's: the guess's, on the ladder.
    hoenn::ActivePokemon& mine = world.side(us).active;
    if (mine.volatiles.transformed && mine.stats.atk == 0) {
      mine.stats = world.side(foe).active.stats;
      mine.stats.hp = 0;
    }

    // The foe's bookkeeping: ours with its HP exact and ours a percent.
    out.foe = bk_;
    for (uint8_t k = 0; k < 6; k++) {
      hoenn::Pokemon& f = out.foe.battle.side(foe).pokemon[k];
      if (sampler::seen(f)) {
        f.hp = world.side(foe).pokemon[k].hp;
        f.stats.hp = world.side(foe).pokemon[k].stats.hp;
      }
      hoenn::Pokemon& p = out.foe.battle.side(us).pokemon[k];
      if (sampler::seen(p)) {
        p.hp = hoenn::protocol::hp_percent(p.hp, p.stats.hp);
        p.stats.hp = 100;
      }
    }

    world.rng.seed = seed;
    if (randomize) hoenn::randomize_hidden(world, bk_.durations);
    out.valid = world.valid();
    out.battle = world;
    return out;
  }

  // For a Sampler of our own side (`bk` the foe's Bookkeeping, Sample::foe):
  // our side `real` with what the foe hasn't seen swapped for g's. Our stats,
  // HP and everything seen are kept; the unseen Pokémon, the moves not used,
  // and the item and ability not shown come from g.
  hoenn::Side own_side(const hoenn::Side& real, const Guess& g) const {
    hoenn::Side out = real;
    const hoenn::Side& shown = bk_.battle.side(who_);
    const auto& known = bk_.sets[size_t(who_)];
    for (uint8_t k = 0; k < 6; k++) {
      hoenn::Pokemon& p = out.pokemon[k];
      const hoenn::Pokemon& m = g.mons[k];
      if (real.pokemon[k].species == hoenn::Species::None || m.species == hoenn::Species::None) continue;
      if (!sampler::seen(shown.pokemon[k])) {
        p = m;
        continue;
      }
      if (!known[k].item.known() && shown.pokemon[k].item == Bookkeeping::UNKNOWN_ITEM) p.item = m.item;
      if (!known[k].ability.known()) p.ability = m.ability;
      swap_unused(p, shown.pokemon[k], m);
    }
    if (real.order[0] && !out.active.volatiles.transformed) {
      const hoenn::Pokemon& p = out.get(1);
      for (uint8_t i = 0; i < 4; i++) {
        if (real.active.volatiles.mimicked >> i & 1) continue;
        out.active.moves[i] = p.moves[i];
      }
      if (shown.active.ability == Bookkeeping::UNKNOWN_ABILITY) out.active.ability = p.ability;
    }
    return out;
  }

  // Our own history as type g (a Sampler as own_side's, `us` its side):
  // our view's tokens as they are, each request from our Bookkeeping after
  // that update with g's sets. `ours` is our Bookkeeping's after each.
  Summaries own(const Guess& g, std::span<const std::vector<Obs>> updates, std::span<const Bookkeeping> after) const {
    assert(updates.size() == after.size());
    using hoenn::protocol::ArgType;
    const hoenn::Player us = who_;
    Summaries out;
    std::vector<uint8_t> bytes;
    for (size_t t = 0; t < updates.size(); t++) {
      bytes.clear();
      bool over = false;
      for (const Obs& x : updates[t]) {
        over |= x.type == ArgType::Win || x.type == ArgType::Tie;
        bytes.push_back(uint8_t(x.type));
        bytes.insert(bytes.end(), x.data, x.data + x.size());
      }
      bytes.push_back(0);
      tokenize(bytes, us, out.tokens);
      if (over) break;
      const hoenn::Result r = after[t].result;
      if (r.request(us) == hoenn::Choice::Pass) continue;
      hoenn::Battle b = after[t].battle;
      fill(b, after[t], g, nullptr, updates.first(t + 1));
      out.requests.push_back(request_data(b, us, r));
      out.ends.push_back(uint32_t(out.tokens.size()));
    }
    return out;
  }

  // Side `who` of `b` (`at`'s battle) with `g` filled in: the revealed
  // Pokémon as `at` shows them with the rest from g (their HP from `est`, by
  // position; without it, `at`'s, exact), the unseen ones from g, and the
  // active to match. `updates` end at `at`.
  void fill(hoenn::Battle& b, const Bookkeeping& at, const Guess& g, const std::array<uint16_t, 7>* est,
            std::span<const std::vector<Obs>> updates) const {
    using namespace hoenn;
    hoenn::Side& side = b.side(who_);
    const hoenn::Side& kb = at.battle.side(who_);
    for (uint8_t k = 0; k < 6; k++) {
      const Pokemon& shown = kb.pokemon[k];
      Pokemon& p = side.pokemon[k];
      if (shown.species == Species::None) {
        p = Pokemon{};
        continue;
      }
      p = g.mons[k];
      if (!sampler::seen(shown) || p.species == Species::None) continue;
      p.species = shown.species;
      p.level = shown.level;
      p.personality = Personality::init(shown.personality.gender(), p.personality.nature());
      // The revealed moves' PP.
      for (const MoveSlot& r : shown.moves) {
        if (r.id == Bookkeeping::UNKNOWN_MOVE || r.id == Move::None) continue;
        for (MoveSlot& m : p.moves) {
          if (m.id == r.id || (is_hidden_power(m.id) && (r.id == Move::HiddenPower || is_hidden_power(r.id)))) {
            m.pp = std::min<uint8_t>(r.pp, max_pp(m.id));
          }
        }
      }
      if (est) {
        p.hp = est->at(k + 1) || shown.hp == 0 ? est->at(k + 1) : p.stats.hp;
      } else {
        p.hp = shown.hp;
        p.stats.hp = shown.stats.hp;
      }
      p.status = p.hp == 0 ? Status::none() : shown.status;
      if (shown.item != Bookkeeping::UNKNOWN_ITEM) p.item = shown.item;
      if (hoenn::detail::valid(shown.types[0]) && hoenn::detail::valid(shown.types[1])) {
        p.types[0] = shown.types[0];
        p.types[1] = shown.types[1];
      }
    }
    if (b.turn == 0) return;
    ActivePokemon& a = side.active;
    const ActivePokemon& ka = kb.active;
    const Pokemon& pm = side.get(1);
    if (pm.species == Species::None) return;
    if (a.volatiles.transformed) {
      const ActivePokemon& t = b.side(foe(who_)).active;
      a.stats = t.stats;
      for (int k = 0; k < 4; k++) {
        a.moves[k] = t.moves[k].id == Bookkeeping::UNKNOWN_MOVE ? MoveSlot{} : t.moves[k];
        if (a.moves[k].id != Move::None) a.moves[k].pp = std::min<uint8_t>(5, max_pp(a.moves[k].id));
      }
      a.volatiles.mimicked = 0;
      a.hidden_power = t.hidden_power;
      a.hidden_power_type = t.hidden_power_type;
      if (a.ability == Bookkeeping::UNKNOWN_ABILITY || a.ability == Ability::None) a.ability = t.ability;
    } else {
      a.stats = pm.stats;
      a.stats.hp = 0;
      // Mimic's slots keep the bookkeeping's move, moved to the slot Mimic has
      // in the set's order.
      const Pokemon& kp = kb.get(1);
      uint8_t mimicked = 0;
      for (int k = 0; k < 4; k++) a.moves[k] = pm.moves[k];
      for (int k = 0; k < 4; k++) {
        if (!(ka.volatiles.mimicked >> k & 1)) continue;
        for (int j = 0; j < 4; j++) {
          if (pm.moves[j].id == kp.moves[k].id && !(mimicked >> j & 1)) {
            a.moves[j] = ka.moves[k];
            mimicked = uint8_t(mimicked | 1 << j);
            break;
          }
        }
      }
      a.volatiles.mimicked = mimicked & 15;
      a.hidden_power = pm.hidden_power;
      a.hidden_power_type = pm.hidden_power_type;
      if (a.ability == Bookkeeping::UNKNOWN_ABILITY || a.ability == Ability::None) a.ability = pm.ability;
    }
    if (a.species == Bookkeeping::UNKNOWN || a.species == Species::None) a.species = pm.species;
    if (!hoenn::detail::valid(a.types[0]) || !hoenn::detail::valid(a.types[1])) {
      a.types[0] = pm.types[0];
      a.types[1] = pm.types[1];
    }
    sampler::restore_locks(a, pm, who_, at.durations.get(who_), updates);
    sampler::seed_counters(a, pm, at.durations.get(who_));
  }

 private:
  struct Match_ {
    uint32_t team;
    std::array<int8_t, 6> owner; // set j -> revealed Pokémon, or -1
  };

  const Pool& pool_;
  const Bookkeeping& bk_;
  hoenn::Player who_;
  uint8_t teamsize_ = 0;
  uint8_t seen_ = 0; // the positions with a Pokémon seen
  std::vector<Match_> matches_;
  std::vector<double> cdf_;

  bool seen(uint8_t k) const { return seen_ >> k & 1; }
  // Past the team: `bk`'s species None.
  bool slot(uint8_t k) const { return bk_.battle.side(who_).pokemon[k].species != hoenn::Species::None; }

  // The moves of `p` (ours) the foe hasn't seen (`shown`) swapped for `m`'s:
  // a move in both keeps its slot.
  static void swap_unused(hoenn::Pokemon& p, const hoenn::Pokemon& shown, const hoenn::Pokemon& m) {
    using hoenn::Move;
    const auto same = [](Move a, Move b) {
      return a == b || (hoenn::is_hidden_power(a) && (b == Move::HiddenPower || hoenn::is_hidden_power(b)));
    };
    const auto in = [&](const hoenn::MoveSlot* s, Move x) {
      for (int i = 0; i < 4; i++) {
        if (same(s[i].id, x)) return true;
      }
      return false;
    };
    bool keep[4];
    for (int i = 0; i < 4; i++) keep[i] = p.moves[i].id != Move::None && (in(shown.moves, p.moves[i].id) || in(m.moves, p.moves[i].id));
    for (int j = 0; j < 4; j++) {
      if (m.moves[j].id == Move::None || in(p.moves, m.moves[j].id)) continue;
      for (int i = 0; i < 4; i++) {
        if (keep[i]) continue;
        p.moves[i] = m.moves[j];
        keep[i] = true;
        break;
      }
    }
  }

  // `sets` (position k's) to the guess's Pokémon. A set init_pokemon refuses
  // (a pool set past what a world needs) becomes the fallback's.
  template <class RNG> void build(std::array<Set, 6>& sets, Guess& g, RNG& rng) const {
    const auto& known = bk_.sets[size_t(who_)];
    for (uint8_t k = 0; k < 6; k++) {
      if (sets[k].species == hoenn::Species::None) continue;
      Set s = seen(k) ? sampler::overlay(sets[k], known[k]) : sets[k];
      s.hp = std::nullopt;
      s.status = hoenn::Status::none();
      if (s.ability == hoenn::Ability::None) s.ability = hoenn::get(s.species).abilities[0];
      if (auto built = hoenn::helpers::init_pokemon(s)) {
        g.mons[k] = *built;
        continue;
      }
      g.source = Guess::Random;
      for (hoenn::Move& m : s.moves) m = hoenn::Move::None;
      if (seen(k)) s = sampler::overlay(s, known[k]);
      sampler::fill_random(s, rng);
      if (auto built = hoenn::helpers::init_pokemon(s)) g.mons[k] = *built;
    }
  }

  // The last step of the guess: revealed Pokémon `k`, no set of its fitting.
  template <class RNG> Set nearest_set(const KnownSet& k, RNG& rng) const {
    Set s{};
    int best = -1;
    double total = 0;
    const auto at = pool_.by_species.find(uint16_t(k.species.get()));
    if (at != pool_.by_species.end()) {
      for (const uint32_t j : at->second) {
        const int o = sampler::overlap(pool_.sets[j], k);
        if (o < best) continue;
        if (o > best) total = 0;
        best = o;
        total += pool_.set_weight[j];
        // A running weighted draw among the best.
        if (total > 0 && std::uniform_real_distribution<double>(0, total)(rng) < pool_.set_weight[j]) s = pool_.sets[j];
      }
    }
    if (s.species == hoenn::Species::None) {
      s.species = k.species.get();
      s.evs = {84, 84, 84, 84, 84, 84};
    }
    s = sampler::overlay(s, k);
    sampler::fill_random(s, rng);
    return s;
  }

  template <class RNG> void from_team(const Match_& m, std::array<Set, 6>& sets, Guess& g, RNG& rng) const {
    g.team = m.team;
    const hoenn::Team& team = pool_.teams[m.team];
    const size_t n = std::min<size_t>(team.size(), 6);
    for (uint8_t j = 0; j < n; j++) {
      if (m.owner[j] >= 0) sets[size_t(m.owner[j])] = team[j];
    }
    uint8_t k = 0;
    const auto next = [&] {
      while (k < 6 && (seen(k) || !slot(k))) k++;
    };
    for (uint8_t j = 0; j < n; j++) {
      if (m.owner[j] >= 0) continue;
      next();
      if (k == 6) break;
      sets[k++] = team[j];
    }
    next();
    if (k < 6) {
      g.source = Guess::FromSets;
      g.team = UINT32_MAX;
      fill_unseen(sets, g, rng);
    }
  }

  // Sets for the unseen slots still empty, species not used yet.
  template <class RNG> void fill_unseen(std::array<Set, 6>& sets, Guess&, RNG& rng) const {
    for (uint8_t k = 0; k < 6; k++) {
      if (seen(k) || !slot(k) || sets[k].species != hoenn::Species::None) continue;
      const int j = draw_set(rng, 0, [&](const Set& s) {
        return std::none_of(sets.begin(), sets.end(), [&](const Set& t) { return t.species == s.species; });
      });
      if (j < 0) break;
      sets[k] = pool_.sets[size_t(j)];
    }
  }

  // A pool set `ok` allows, of `species` (0: any), by its weight; -1 if none.
  template <class RNG, class F> int draw_set(RNG& rng, uint16_t species, F ok) const {
    int chosen = -1;
    double total = 0;
    const auto consider = [&](uint32_t j) {
      if (!ok(pool_.sets[j])) return;
      total += pool_.set_weight[j];
      if (total > 0 && std::uniform_real_distribution<double>(0, total)(rng) < pool_.set_weight[j]) chosen = int(j);
    };
    if (species) {
      const auto at = pool_.by_species.find(species);
      if (at == pool_.by_species.end()) return -1;
      for (const uint32_t j : at->second) consider(j);
    } else {
      for (uint32_t j = 0; j < pool_.sets.size(); j++) consider(j);
    }
    return chosen;
  }

  // One message of our view as the foe's: its own HP exact (the running
  // estimate out of its max), ours a percent of 100. `est` follows the foe's.
  // False: the foe's view has no such message.
  bool rewrite(Obs& o, const std::array<uint16_t, 7>& max, std::array<uint16_t, 7>& est) const {
    using hoenn::protocol::ArgType;
    namespace pr = hoenn::protocol;
    size_t at = 0;
    switch (o.type) {
    case ArgType::Faint:
      if (o.id(0).player() == who_) est[o.id(0).position()] = 0;
      return true;
    case ArgType::Ability: return o.id(0).player() == who_ || pr::AbilityFrom(o.u8(2)) != pr::AbilityFrom::Pressure;
    case ArgType::Switch:
    case ArgType::Drag: at = 5; break;
    case ArgType::Damage:
    case ArgType::Heal:
    case ArgType::SetHP: at = 1; break;
    default: return true;
    }
    const uint16_t hp = o.u16(at), m = o.u16(at + 2);
    uint16_t nhp, nmax;
    if (o.id(0).player() == who_) {
      const uint8_t k = o.id(0).position();
      const uint16_t full = max[k];
      // a first sight starts full, as bookkeeping's does
      nhp = m ? sampler::hp_from_percent(est[k] ? est[k] : full, full, hp, m) : hp;
      nmax = full;
      est[k] = nhp;
    } else {
      nhp = hoenn::protocol::hp_percent(hp, m);
      nmax = m ? 100 : 0;
    }
    o.data[at] = uint8_t(nhp);
    o.data[at + 1] = uint8_t(nhp >> 8);
    o.data[at + 2] = uint8_t(nmax);
    o.data[at + 3] = uint8_t(nmax >> 8);
    return true;
  }
};

} // namespace birch
