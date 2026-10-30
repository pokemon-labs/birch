// Showdown's team validator (sim/team-validator.ts at the server hoenn pins),
// ported for gen 3 singles. Function by function, with what can't happen in
// gen 3 left out: Pokémon GO, Dream World, Virtual Console, tradebacks, Hidden
// Abilities, Bottle Caps, Mints, HM transfers, formats with their own hooks.
// The data (learnset sources, events, the formats' rule tables) is generated
// by codegen/gen_validator_data.cjs into validator_data.hpp.
//
// A set is legal if Showdown's validateSet returns no problems; we return the
// first problem we find, or nullptr. Like Showdown, validation normalizes the
// set as it goes (gender from the species, IVs for a typed Hidden Power with
// all 31s), so the IVs a legal set battles with are `normalized(set).ivs`.
//
// The format is a template argument. Hackmons and Custom have no rule table
// and no clauses: every set and every team is legal.

#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

#include "data.hpp"
#include "model/formats.hpp"
#include "model/validator_data.hpp"

namespace birch {

// What Showdown's PokemonSet holds that the gen 3 validator reads. Moves are
// packed at the front, None after the last; a typed Hidden Power is
// "Hidden Power <type>" (its type must match the IVs), the generic one takes
// its type from the IVs. Gender None means unspecified (genderless species
// are fixed anyway).
struct PokemonSet {
  hoenn::Species species = hoenn::Species::None;
  hoenn::Item item = hoenn::Item::None;
  hoenn::Ability ability = hoenn::Ability::None;
  hoenn::Nature nature = hoenn::Nature::Serious;
  hoenn::Move moves[4] = {};
  hoenn::Stats ivs = {31, 31, 31, 31, 31, 31};
  hoenn::Stats evs = {};
  uint8_t level = 100;
  hoenn::Gender gender = hoenn::Gender::None;
  bool shiny = false;
};

namespace validator_detail {

inline const vdata::SpeciesInfo& sp(int16_t i) { return vdata::SPECIES_TABLE[i]; }

// Typed Hidden Powers are Hidden Power to the learnsets (their Showdown id).
constexpr hoenn::Move base_move(hoenn::Move m) {
  return uint16_t(m) >= uint16_t(hoenn::Move::HiddenPowerFighting) ? hoenn::Move::HiddenPower : m;
}
constexpr bool is_typed_hp(hoenn::Move m) { return base_move(m) != m; }

template <size_t N> constexpr bool listed(const hoenn::Move (&list)[N], hoenn::Move m) {
  return std::find(std::begin(list), std::end(list), m) != std::end(list);
}

// A PokemonSource: "3E<species>" for an egg (species set when the learner has
// a prevo, as Showdown names it), "3S<index> <species>" for an event.
struct Src {
  vdata::Source kind; // E or S
  uint8_t arg = 0;
  int16_t species = -1;
  friend bool operator==(const Src&, const Src&) = default;
};

// JS's undefined / null / array, for limitedEggMoves and pomegEventEgg.
enum class Tri : uint8_t { Undefined, Null, Set };

// PokemonSources. Every source in gen 3 is from gen 3, so sourcesBefore is 0
// or 3 and a source's generation is always 3.
struct Sources {
  std::vector<Src> sources;
  int before = 0;
  int after = 0;
  Tri limited_state = Tri::Undefined;
  std::vector<hoenn::Move> limited; // limitedEggMoves
  bool has_possibly = false;
  std::vector<std::pair<int, hoenn::Move>> possibly; // possiblyLimitedEggMoves
  bool has_level_up = false;
  std::vector<hoenn::Move> level_up; // levelUpEggMoves
  bool has_pomeg_moves = false; // pomegEggMoves (Pomeg Glitch Clause only)
  Tri pomeg_event_state = Tri::Undefined;
  Src pomeg_event;
  bool has_domain = false;
  std::vector<int16_t> domain; // learnsetDomain's gen 3 entries (base species)
  hoenn::Move restricted = hoenn::Move::None;
  int16_t baby_only = -1;
  hoenn::Move sketch_move = hoenn::Move::None;
  int move_evo_carry = 0;

  bool empty() const { return !before && sources.empty(); }
  int max_source_gen() const { return std::max(before, sources.empty() ? 0 : 3); }

  // add(source, limitedEggMove): `limited` is the move (Tri::Set), null
  // (Tri::Null) or undefined.
  void add(Src s, Tri limited_kind = Tri::Undefined, hoenn::Move m = hoenn::Move::None) {
    if (sources.empty() || !(sources.back() == s)) sources.push_back(s);
    if (limited_kind == Tri::Set && limited_state != Tri::Null) {
      limited_state = Tri::Set;
      limited = {m};
    } else if (limited_kind == Tri::Null) {
      limited_state = Tri::Null;
      limited.clear();
    }
  }
  void add_gen(int gen) {
    before = std::max(before, gen);
    limited_state = Tri::Null;
    limited.clear();
  }

  void intersect_with(Sources& o) {
    if (pomeg_event_state == Tri::Set && o.has_pomeg_moves) {
      for (Src& s : o.sources) if (s.kind == vdata::Source::E) s = pomeg_event;
    } else if (o.pomeg_event_state == Tri::Set && pomeg_event_state != Tri::Null) {
      for (Src& s : sources) if (s.kind == vdata::Source::E) s = o.pomeg_event;
      pomeg_event_state = Tri::Set;
      pomeg_event = o.pomeg_event;
    } else if (!o.has_pomeg_moves && !o.before) {
      pomeg_event_state = Tri::Null;
    }
    if (o.before || before) {
      if (o.before > before) {
        for (const Src& s : sources) if (3 <= o.before) o.sources.push_back(s);
      } else if (before > o.before) {
        for (const Src& s : o.sources) if (3 <= before) sources.push_back(s);
      }
      before = std::min(o.before, before);
    }
    if (!sources.empty()) {
      std::vector<Src> keep;
      for (const Src& s : sources) {
        if (std::find(o.sources.begin(), o.sources.end(), s) != o.sources.end()) keep.push_back(s);
      }
      sources = std::move(keep);
    }
    if (o.restricted != hoenn::Move::None && o.restricted != restricted) {
      if (restricted != hoenn::Move::None) {
        sources.clear();
        before = 0;
      } else {
        restricted = o.restricted;
      }
    }
    if (o.limited_state == Tri::Set) {
      if (limited_state != Tri::Set) {
        limited_state = Tri::Set;
        limited = o.limited;
      } else {
        limited.insert(limited.end(), o.limited.begin(), o.limited.end());
      }
    }
    if (o.has_possibly) {
      possibly.insert(possibly.end(), o.possibly.begin(), o.possibly.end());
      has_possibly = true;
    }
    if (o.has_level_up) {
      level_up.insert(level_up.end(), o.level_up.begin(), o.level_up.end());
      has_level_up = true;
    }
    has_pomeg_moves |= o.has_pomeg_moves;
    // Showdown filters without keeping the result: the first domain stays.
    if (o.has_domain && !has_domain) {
      has_domain = true;
      domain = o.domain;
    }
    if (has_possibly && !before) {
      bool any_egg = false;
      for (const Src& s : sources) any_egg |= s.kind == vdata::Source::E;
      if (any_egg) {
        const int min_egg_gen = 3;
        for (const auto& [gen, move] : possibly) {
          if (limited_state != Tri::Set) {
            limited_state = Tri::Set;
            limited.clear();
          }
          if (gen < min_egg_gen && std::find(limited.begin(), limited.end(), move) == limited.end()) {
            limited.push_back(move);
          }
        }
      }
    }
    move_evo_carry += o.move_evo_carry;
    if (o.after > after) after = o.after;
  }
};

// The learnset entries of species `s` for `move` (Showdown's learnset[move]).
inline std::span<const vdata::LearnEntry> learnset(int16_t s, hoenn::Move move) {
  const vdata::SpeciesInfo& i = sp(s);
  const vdata::LearnEntry* b = vdata::LEARN + i.learn_begin;
  const vdata::LearnEntry* e = vdata::LEARN + i.learn_end;
  const auto [lo, hi] = std::equal_range(
      b, e, vdata::LearnEntry{move, vdata::Source::N, 0},
      [](const vdata::LearnEntry& x, const vdata::LearnEntry& y) { return uint16_t(x.move) < uint16_t(y.move); });
  return {lo, hi};
}
inline std::span<const int16_t> chain(int16_t s) {
  return {vdata::CHAINS + sp(s).chain_begin, vdata::CHAINS + sp(s).chain_end};
}
inline std::span<const vdata::EventInfo> events(int16_t s) {
  return {vdata::EVENTS + sp(s).event_begin, vdata::EVENTS + sp(s).event_end};
}

inline bool mother_can_learn(int16_t s, hoenn::Move move) {
  const int16_t m = sp(s).mother_moves;
  if (m < 0) return false;
  for (const hoenn::Move x : vdata::MOTHER_MOVES[m]) if (x == move) return true;
  return false;
}

// The set as validation sees and normalizes it.
struct Work {
  int16_t species;
  hoenn::Item item;
  hoenn::Ability ability;
  hoenn::Nature nature;
  std::vector<hoenn::Move> moves;
  hoenn::Stats ivs, evs;
  uint8_t level;
  char gender; // 'M', 'F', 'N' or 0
  bool shiny;
  int hp_type = -1; // a Type, or -1
};

inline uint16_t& stat(hoenn::Stats& s, int i) {
  uint16_t* p[6] = {&s.hp, &s.atk, &s.def, &s.spe, &s.spa, &s.spd};
  return *p[i];
}
inline int stat(const hoenn::Stats& s, int i) {
  const uint16_t p[6] = {s.hp, s.atk, s.def, s.spe, s.spa, s.spd};
  return p[i];
}
inline int hp_type_of(const hoenn::Stats& ivs) { return int(get(hoenn::hidden_power(ivs).move).type); }

class Validator {
 public:
  explicit Validator(const vdata::FormatRules& r) : r_(r) {}

  // validateSet: the first problem, or nullptr.
  const char* validate_set(const PokemonSet& in) {
    Work w{vdata::FROM_HOENN[uint16_t(in.species)], in.item, in.ability, in.nature, {}, in.ivs, in.evs,
           in.level, 0, in.shiny};
    if (in.species == hoenn::Species::None || w.species < 0) return "no such species";
    for (const hoenn::Move m : in.moves) if (m != hoenn::Move::None) w.moves.push_back(m);
    if (!w.level) w.level = 100; // the default level
    if (w.level < r_.min_level || w.level > r_.max_level) return "level out of range";
    const vdata::SpeciesInfo& species = sp(w.species);

    Sources set_sources; // allSources(species)
    set_sources.before = 3;
    set_sources.after = std::max<int>(3, species.gen);

    if (r_.obtainable_misc) { // onChangeSet: one of each move
      for (size_t i = 0; i < w.moves.size(); ++i)
        for (size_t j = 0; j < i; ++j)
          if (base_move(w.moves[i]) == base_move(w.moves[j])) return "duplicate move";
    }
    w.gender = in.gender == hoenn::Gender::Male ? 'M' : in.gender == hoenn::Gender::Female ? 'F' : 0;
    if (species.gender) w.gender = species.gender;

    if (r_.banned_species[uint16_t(in.species)]) return "species banned";
    if (r_.banned_items[uint16_t(w.item)]) return "item banned or unobtainable";

    if (r_.obtainable_abilities) {
      if (w.ability == hoenn::Ability::None) return "needs an ability";
      if (w.ability != species.abilities[0] && w.ability != species.abilities[1]) return "species can't have this ability";
    }
    if (r_.banned_abilities[uint16_t(w.ability)] && w.ability != hoenn::Ability::None) return "ability banned";

    if (w.moves.empty()) return "no moves";
    if (w.moves.size() > r_.max_move_count) return "too many moves";

    if (r_.nonexistent_banned) {
      if (const char* p = validate_stats(w)) return p;
    }
    for (const hoenn::Move m : w.moves) if (r_.banned_moves[uint16_t(m)]) return "move banned";

    // isUnderleveled: below the level some evolution in its line needs.
    int16_t underleveled = -1;
    if (r_.obtainable_misc) {
      for (int16_t e = w.species; sp(e).prevo >= 0; e = sp(e).prevo) {
        if (w.level < sp(e).evo_level) {
          underleveled = e;
          break;
        }
      }
    }

    if (r_.obtainable_moves) {
      if (const char* p = validate_moves(w, set_sources)) return p;
    }

    if ((!set_sources.before && !set_sources.sources.empty()) || underleveled >= 0) {
      if (underleveled >= 0 && set_sources.sources.empty()) {
        for (int16_t e = w.species; sp(e).prevo >= 0; e = sp(e).prevo) {
          const auto ev = events(e);
          for (size_t i = 0; i < ev.size(); ++i) {
            if (ev[i].level && w.level >= ev[i].level) set_sources.sources.push_back({vdata::Source::S, uint8_t(i), e});
          }
          if (e == underleveled) break;
        }
      }
      std::vector<Src> legal;
      for (const Src& s : set_sources.sources) {
        if (underleveled >= 0) {
          if (s.kind != vdata::Source::S) continue;
          // Showdown takes the species from substr(3), which a two-digit
          // event index breaks: no species matches.
          if (s.arg >= 10) continue;
          const int16_t b = sp(s.species).base;
          if (b != species.base && b != sp(underleveled).base) continue;
        }
        if (s.kind == vdata::Source::E && w.level < 5) continue;
        if (!validate_source(w, s, set_sources, w.species)) continue;
        legal.push_back(s);
      }
      if (legal.empty()) {
        return underleveled >= 0 ? "underleveled" : "no source gives this move combination";
      }
      set_sources.sources = legal;
    } else if (r_.obtainable_misc) {
      int16_t event_species;
      if (event_only_data(w.species, false, event_species)) {
        bool ok = false;
        for (const vdata::EventInfo& e : events(event_species)) {
          if (valid_event(w, set_sources, e, event_species)) {
            ok = true;
            break;
          }
        }
        if (!ok) return "doesn't match any of its events";
      }
    }

    // Combination bans on one set.
    for (size_t i = 0; i < r_.n_complex; ++i) {
      if (const char* p = complex_ban(r_.complex[i], w)) return p;
    }
    if (r_.ohko_clause) {
      for (const hoenn::Move m : w.moves) if (listed(vdata::OHKO_MOVES, base_move(m))) return "OHKO Clause";
    }
    if (r_.accuracy_trap_clause) {
      bool drop = false, trap = false;
      for (const hoenn::Move m : w.moves) {
        drop |= listed(vdata::ACCURACY_DROP_MOVES, m);
        trap |= m == hoenn::Move::Block || m == hoenn::Move::MeanLook || m == hoenn::Move::SpiderWeb;
      }
      trap |= w.ability == hoenn::Ability::ArenaTrap || w.ability == hoenn::Ability::MagnetPull ||
              w.ability == hoenn::Ability::ShadowTag;
      if (drop && trap) return "Accuracy Trap Clause";
    }
    last_ = w;
    return nullptr;
  }

  // The set validate_set last accepted, normalized.
  const Work& last() const { return last_; }

 private:
  const vdata::FormatRules& r_;
  Work last_{};

  static bool has_atom(const vdata::BanAtom& a, const Work& w) {
    switch (a.kind) {
    case vdata::Atom::Species: return sp(w.species).hoenn == hoenn::Species(a.value);
    case vdata::Atom::Item: return w.item == hoenn::Item(a.value);
    case vdata::Atom::Ability: return w.ability == hoenn::Ability(a.value);
    case vdata::Atom::Move:
      for (const hoenn::Move m : w.moves) if (base_move(m) == hoenn::Move(a.value)) return true;
      return false;
    }
    return false;
  }
  static const char* complex_ban(const vdata::ComplexBan& b, const Work& w) {
    int count = 0;
    for (size_t i = 0; i < b.n; ++i) count += has_atom(b.atoms[i], w);
    if (b.limit && count > b.limit) return "over a combination limit";
    if (!b.limit && count >= b.n) return "banned combination";
    return nullptr;
  }

  // validateStats.
  const char* validate_stats(Work& w) {
    // Not Showdown's: IVs over 31 aren't representable there.
    for (int i = 0; i < 6; ++i) if (stat(w.ivs, i) > 31) return "IV over 31";
    for (const hoenn::Move m : w.moves) {
      if (!is_typed_hp(m)) continue;
      const int t = int(get(m).type);
      if (w.hp_type < 0) w.hp_type = t;
      else if (w.hp_type != t && r_.obtainable_misc) return "two Hidden Power types";
    }
    bool maxed = true;
    for (int i = 0; i < 6; ++i) maxed &= stat(w.ivs, i) == 31;
    if (w.hp_type >= 0 && maxed && r_.obtainable_misc) {
      for (int i = 0; i < 6; ++i) stat(w.ivs, i) = uint16_t(vdata::HP_IVS[w.hp_type][i]);
    }
    if (w.hp_type < 0) {
      for (const hoenn::Move m : w.moves) {
        if (base_move(m) == hoenn::Move::HiddenPower) {
          w.hp_type = hp_type_of(w.ivs);
          break;
        }
      }
    }
    if (w.hp_type >= 0 && w.hp_type != hp_type_of(w.ivs)) return "Hidden Power type doesn't match the IVs";
    int total = 0;
    for (int i = 0; i < 6; ++i) {
      if (stat(w.evs, i) > 255) return "more than 255 EVs in a stat";
      total += stat(w.evs, i);
    }
    if (w.level > 1 && r_.ev_limit != 0 && total == 0) return "0 EVs";
    if (w.level == 50 && r_.max_level != 50 && r_.ev_limit != 0 && total % 4 == 0) return "level 50";
    if (total > r_.ev_limit) return "over the EV limit";
    return nullptr;
  }

  // validateMoves.
  const char* validate_moves(Work& w, Sources& ss) {
    for (const hoenn::Move m : w.moves) {
      if (const char* p = check_can_learn(m, w, ss)) return p;
    }
    if (!ss.empty() && ss.move_evo_carry > 3) {
      if (ss.before < 6) ss.before = 0;
      ss.sources.clear(); // only gen 6+ eggs are kept
      if (ss.empty()) return "too many moves from before its move evolution";
    }
    if (ss.baby_only >= 0 && !ss.sources.empty()) {
      const vdata::SpeciesInfo& baby = sp(ss.baby_only);
      const int16_t baby_evo = baby.evo;
      std::vector<Src> keep;
      for (const Src& s : ss.sources) {
        if (s.kind == vdata::Source::S && s.species != ss.baby_only) continue;
        if (s.kind == vdata::Source::E && baby_evo >= 0 && s.species == baby_evo) continue;
        keep.push_back(s);
      }
      ss.sources = keep;
      if (ss.empty()) return "event or egg moves from an evolution clash with moves from its prevo";
    }
    if (ss.baby_only >= 0 && !ss.empty()) {
      const vdata::SpeciesInfo& baby = sp(ss.baby_only);
      if (baby.gen > 3) ss.sources.clear();
      if (ss.before < baby.gen) ss.before = 0;
      if (ss.empty()) return "moves from before its prevo's generation";
    }
    return nullptr;
  }

  // checkCanLearn: nullptr if `move` fits `ss`, which it narrows.
  const char* check_can_learn(hoenn::Move move_in, Work& w, Sources& ss) {
    const hoenn::Move move = base_move(move_in);
    const int16_t original = w.species;
    const vdata::SpeciesInfo& base = sp(original);
    const int level = w.level ? w.level : 100;
    std::vector<int16_t> can_learn_species;
    bool limit1 = true;
    bool sketch = false;
    int16_t baby_only = -1;
    int min_learn_gen = 3;
    Sources ms; // moveSources

    const auto full = chain(original);
    if (full.empty()) return "can't learn any moves";

    for (const int16_t s : full) {
      const vdata::SpeciesInfo& species = sp(s);
      const bool checking_prevo = species.base != base.base;
      if (checking_prevo && ms.empty()) {
        if (ss.baby_only < 0 || species.prevo < 0) baby_only = s;
      }

      std::vector<vdata::LearnEntry> sources;
      const auto own = learnset(s, move);
      if (move == hoenn::Move::Sketch) {
        sketch = true;
        sources.assign(own.begin(), own.end());
      } else if (!learnset(s, hoenn::Move::Sketch).empty()) {
        if (listed(vdata::NO_SKETCH_MOVES, move)) {
          sources.assign(own.begin(), own.end());
        } else {
          if (own.empty() || ms.empty()) sketch = true;
          const auto sk = learnset(s, hoenn::Move::Sketch);
          sources.assign(sk.begin(), sk.end());
          sources.insert(sources.end(), own.begin(), own.end());
        }
      } else {
        sources.assign(own.begin(), own.end());
      }

      for (vdata::LearnEntry learned : sources) {
        if (learned.kind == vdata::Source::N) continue; // a later gen's source
        // learnsetDomain (its exemption, gen 8+ eggs, never applies here).
        if (ss.has_domain && std::find(ss.domain.begin(), ss.domain.end(), species.base) == ss.domain.end()) {
          continue;
        }
        bool egg_any = false;
        if (learned.kind == vdata::Source::L) {
          if (level >= learned.arg) {
            // learned by now
          } else if (species.gender != 'N' && species.can_hatch) {
            if (species.gender == 'M' && !mother_can_learn(s, move)) continue;
            egg_any = true;
            learned.kind = vdata::Source::E;
          } else {
            continue;
          }
        }
        if (learned.kind == vdata::Source::L || learned.kind == vdata::Source::M || learned.kind == vdata::Source::T ||
            learned.kind == vdata::Source::R) {
          if (learned.kind != vdata::Source::R) {
            if (!ms.move_evo_carry && baby_only < 0) return nullptr;
          }
          if (learned.kind == vdata::Source::R) ms.restricted = move;
          limit1 = false;
          ms.add_gen(3);
        } else if (learned.kind == vdata::Source::E) {
          Tri limited = Tri::Undefined;
          if (egg_any) {
            if (species.gender == 'F') {
              limited = Tri::Set;
              ms.has_level_up = true;
              ms.level_up = {move};
            } else {
              limited = Tri::Null;
            }
          } else {
            limited = Tri::Set; // learnedGen < 6
          }
          ms.add({vdata::Source::E, 0, species.prevo >= 0 ? s : int16_t(-1)}, limited, move);
        } else if (learned.kind == vdata::Source::S) {
          const Src src{vdata::Source::S, learned.arg, s};
          ms.add(src);
          // Showdown reads the index with charAt(2): its first digit.
          const size_t digit = learned.arg < 10 ? learned.arg : learned.arg / 10;
          if (events(s)[digit].emerald_event_egg) {
            ms.pomeg_event_state = Tri::Set;
            ms.pomeg_event = src;
          }
        }
        if (std::find(can_learn_species.begin(), can_learn_species.end(), species.base) == can_learn_species.end()) {
          can_learn_species.push_back(species.base);
        }
        min_learn_gen = std::min(min_learn_gen, 3);
      }

      if (ms.empty() && species.level_move_evo && species.evo_move != move) ms.move_evo_carry = 1;
    }

    if (limit1 && sketch) {
      if (ss.sketch_move != hoenn::Move::None) return "can only Sketch one move";
      ss.sketch_move = move;
    }

    // learnsetDomain.
    int16_t next = original;
    if (!sp(next).has_learnset) next = sp(next).changes_from >= 0 ? sp(next).changes_from : sp(next).base;
    int species_count = 0;
    const int n_can = int(can_learn_species.size());
    while (next >= 0) {
      for (int gen = sp(next).gen; gen <= 3; ++gen) {
        const int16_t b = sp(next).base;
        const bool includes = std::find(can_learn_species.begin(), can_learn_species.end(), b) != can_learn_species.end();
        if (includes || (0 < species_count && species_count < n_can) ||
            (species_count == 0 && gen >= min_learn_gen) || (species_count == n_can && gen <= ms.before)) {
          ms.has_domain = true;
          if (gen == 3) ms.domain.push_back(b);
        }
      }
      if (std::find(can_learn_species.begin(), can_learn_species.end(), next) != can_learn_species.end()) ++species_count;
      next = sp(next).prevo;
    }

    if (ms.empty()) return "can't learn a move";
    bool egg = false;
    for (const Src& s : ms.sources) egg |= s.kind == vdata::Source::E;
    if (egg && ms.limited_state == Tri::Null && ms.before) {
      ms.has_possibly = true;
      ms.possibly = {{ms.before, move}};
    }
    ss.intersect_with(ms);
    if (ss.empty()) return "moves incompatible";
    if (baby_only >= 0) ss.baby_only = baby_only;
    return nullptr;
  }

  // getEventOnlyData.
  static bool event_only_data(int16_t s, bool no_recurse, int16_t& out) {
    if (!sp(s).event_only) {
      if (no_recurse || sp(s).prevo < 0) return false;
      return event_only_data(sp(s).prevo, true, out);
    }
    if (events(s).empty() && sp(s).forme) return event_only_data(sp(s).base, true, out);
    out = s;
    return !events(s).empty();
  }

  // validateSource: true if valid.
  bool validate_source(Work& w, const Src& s, const Sources& ss, int16_t species) {
    if (s.kind == vdata::Source::S) return valid_event(w, ss, events(s.species)[s.arg], s.species);
    std::vector<int16_t> blacklist;
    return find_egg_move_fathers(species, ss, 2, blacklist);
  }

  // validateEvent, fast return: true if valid.
  bool valid_event(Work& w, const Sources& ss, const vdata::EventInfo& e, int16_t event_species) {
    if (3 < e.generation) return false;
    if (e.level && w.level < e.level) return false;
    if (e.level == 100) {
      for (int i = 0; i < 6; ++i) {
        const int ev = stat(w.evs, i);
        if (ev > 100) return false;
        if (!(ev % 10 == 0 || (ev % 10 == 8 && ev % 4 == 0))) return false;
      }
    }
    if ((e.shiny == 2 && !w.shiny) || (e.shiny == 0 && w.shiny)) return false;
    const char eg = e.gender == hoenn::Gender::Male ? 'M' : e.gender == hoenn::Gender::Female ? 'F' : 0;
    if (eg && w.gender && eg != w.gender) return false;
    if (e.nature >= 0 && hoenn::Nature(e.nature) != w.nature) return false;
    if (e.has_ivs) {
      for (int i = 0; i < 6; ++i) {
        if (e.ivs[i] >= 0 && stat(w.ivs, i) != e.ivs[i]) return false;
      }
    } else if (e.perfect_ivs) {
      int perfect = 0;
      for (int i = 0; i < 6; ++i) perfect += stat(w.ivs, i) >= 31;
      if (perfect < e.perfect_ivs) return false;
      if (e.perfect_ivs >= 3 && w.hp_type == int(hoenn::Type::Fighting)) return false;
      if (e.perfect_ivs >= 5 && w.hp_type >= 0) {
        const hoenn::Type t = hoenn::Type(w.hp_type);
        if (t != hoenn::Type::Dark && t != hoenn::Type::Dragon && t != hoenn::Type::Electric && t != hoenn::Type::Steel && t != hoenn::Type::Ice) return false;
      }
    }
    if (r_.obtainable_moves) {
      const int max = ss.max_source_gen();
      if (max && e.generation > max) return false;
    }
    if (r_.obtainable_abilities && e.n_abilities == 1 && !e.is_hidden) {
      const vdata::SpeciesInfo& species = sp(w.species);
      if (w.species == event_species) {
        if (w.ability != e.ability) return false;
      } else {
        const hoenn::Ability a1 = sp(event_species).abilities[1];
        if (a1 != hoenn::Ability::None) {
          const int slot = e.ability == a1 ? 1 : 0;
          const hoenn::Ability required =
              species.abilities[slot] != hoenn::Ability::None ? species.abilities[slot] : species.abilities[0];
          if (w.ability != required) return false;
        }
      }
    }
    if (eg) w.gender = eg;
    return true;
  }

  static bool is(int16_t s, hoenn::Species h) { return sp(s).hoenn == h; }

  // findEggMoveFathers: can some father pass down `ss`'s limited egg moves?
  bool find_egg_move_fathers(int16_t species, const Sources& ss, int recurse, std::vector<int16_t>& blacklist) {
    if (std::find(blacklist.begin(), blacklist.end(), species) == blacklist.end()) blacklist.push_back(species);
    if (ss.limited_state != Tri::Set) return true;
    std::vector<hoenn::Move> egg_moves = ss.limited; // minus Pomeg moves (none here)
    if (egg_moves.size() <= 1 && !ss.has_level_up) return true;
    uint16_t groups = sp(species).egg_groups;
    if (is(species, hoenn::Species::Nidoqueen) || is(species, hoenn::Species::Nidorina)) {
      groups = sp(vdata::FROM_HOENN[uint16_t(hoenn::Species::NidoranF)]).egg_groups;
    } else if (is(species, hoenn::Species::Shedinja)) {
      groups = sp(vdata::FROM_HOENN[uint16_t(hoenn::Species::Nincada)]).egg_groups;
    }
    if (groups == vdata::EGG_UNDISCOVERED && sp(species).evo >= 0) groups = sp(sp(species).evo).egg_groups;
    if (groups == vdata::EGG_UNDISCOVERED || !groups) return false; // Showdown throws
    if (groups & vdata::EGG_FIELD) return true; // Smeargle can be the father

    for (int16_t f = 0; f < int16_t(vdata::N_FATHER_ORDER); ++f) {
      const vdata::SpeciesInfo& father = sp(f);
      if (father.gender == 'N' || father.gender == 'F') continue;
      if (!father.has_learnset) continue;
      if (std::find(blacklist.begin(), blacklist.end(), f) != blacklist.end() &&
          !is(f, hoenn::Species::Dragonite) && !is(f, hoenn::Species::Snorlax)) {
        continue;
      }
      if (father.evos) {
        const vdata::SpeciesInfo& evolved = sp(father.evo);
        if (evolved.gen <= 3 && evolved.gender != 'F') continue;
      }
      if (!(father.egg_groups & groups)) continue;
      if (!father_can_learn(species, f, egg_moves, blacklist, recurse)) continue;
      return true;
    }
    return false;
  }

  // fatherCanLearn.
  bool father_can_learn(int16_t base_species, int16_t f, const std::vector<hoenn::Move>& moves,
                        std::vector<int16_t>& blacklist, int recurse) {
    const vdata::SpeciesInfo& father = sp(f);
    if (!father.has_learnset) return false;
    if (father.smeargle) return true;
    const bool smeargle_father = father.egg_groups & vdata::EGG_FIELD;
    Sources all;
    all.before = 3;
    for (const hoenn::Move move : moves) {
      Sources egg;
      for (const int16_t cur : chain(f)) {
        const int16_t egg_pokemon = sp(cur).prevo >= 0 ? cur : int16_t(-1);
        for (const vdata::LearnEntry& src : learnset(cur, move)) {
          if (src.kind == vdata::Source::N) continue;
          const bool from_smeargle = src.kind == vdata::Source::E && smeargle_father;
          if ((src.kind != vdata::Source::E && src.kind != vdata::Source::S) || from_smeargle) {
            egg.add_gen(3);
            break;
          }
          if (src.kind == vdata::Source::E) egg.add({vdata::Source::E, 0, egg_pokemon}, Tri::Set, move);
          else egg.add({vdata::Source::S, src.arg, egg_pokemon});
        }
        if (egg.before == 3) break;
      }
      if (egg.before == 3) continue;
      if (!egg.before && egg.sources.empty()) return false;
      all.intersect_with(egg);
      if (all.empty()) return false;
    }
    blacklist.push_back(f);
    if (all.limited_state == Tri::Set && all.limited.size() > 1) {
      if (recurse <= 0) return false;
      const uint16_t other = father.egg_groups & ~sp(base_species).egg_groups;
      const bool fewer = all.limited.size() < moves.size();
      if (!other && !fewer) return false;
      Sources next;
      next.limited_state = Tri::Set;
      next.limited = all.limited;
      if (fewer) {
        std::vector<int16_t> fresh;
        return find_egg_move_fathers(f, next, recurse - 1, fresh);
      }
      return find_egg_move_fathers(f, next, recurse - 1, blacklist);
    }
    return true;
  }
};

constexpr bool boosts(hoenn::Move m) {
  using enum hoenn::Move;
  for (const hoenn::Move x : {AcidArmor, Agility, Amnesia, Barrier, BellyDrum, BulkUp, CalmMind, CosmicPower,
                       Curse, DefenseCurl, DragonDance, Growth, Harden, Howl, IronDefense, Meditate,
                       Recycle, Sharpen, SwordsDance, TailGlow, Withdraw}) {
    if (m == x) return true;
  }
  return false;
}
constexpr bool boosts(hoenn::Item i) {
  using enum hoenn::Item;
  return i == hoenn::Item::ApicotBerry || i == hoenn::Item::GanlonBerry || i == hoenn::Item::LiechiBerry || i == hoenn::Item::PetayaBerry || i == hoenn::Item::SalacBerry ||
         i == hoenn::Item::StarfBerry;
}

} // namespace validator_detail

// Showdown's validateSet: the first problem, or nullptr if the set is legal.
template <Format F> const char* validate_set(const PokemonSet& set) {
  constexpr const vdata::FormatRules* r = vdata::rules(F);
  if constexpr (r == nullptr) {
    return nullptr;
  } else {
    validator_detail::Validator v(*r);
    return v.validate_set(set);
  }
}

namespace validator_detail {

inline const char* validate_team(std::span<const PokemonSet> team, const vdata::FormatRules* r) {
  using hoenn::Move;
  if (team.size() < r->min_team_size || team.size() > r->max_team_size) return "team size";
  std::vector<Work> sets;
  hoenn::Species deoxys = hoenn::Species::None;
  for (const PokemonSet& s : team) {
    Validator v(*r);
    if (const char* p = v.validate_set(s)) return p;
    sets.push_back(v.last());
    const bool is_deoxys = s.species == hoenn::Species::Deoxys || s.species == hoenn::Species::DeoxysAttack ||
                           s.species == hoenn::Species::DeoxysDefense || s.species == hoenn::Species::DeoxysSpeed;
    if (is_deoxys && r->nonexistent_banned) {
      if (deoxys == hoenn::Species::None) deoxys = s.species;
      else if (deoxys != s.species) return "more than one Deoxys forme";
    }
  }
  for (size_t i = 0; i < r->n_complex_team; ++i) {
    const vdata::ComplexBan& b = r->complex_team[i];
    int count = 0;
    for (size_t a = 0; a < b.n; ++a) {
      int has = 0;
      for (const Work& w : sets) {
        const vdata::BanAtom& at = b.atoms[a];
        bool h = false;
        switch (at.kind) {
        case vdata::Atom::Species: h = sp(w.species).hoenn == hoenn::Species(at.value); break;
        case vdata::Atom::Item: h = w.item == hoenn::Item(at.value); break;
        case vdata::Atom::Ability: h = w.ability == hoenn::Ability(at.value); break;
        case vdata::Atom::Move:
          for (const Move m : w.moves) h |= base_move(m) == Move(at.value);
          break;
        }
        has += h;
      }
      if (has > 0) count += b.limit ? has : 1;
    }
    if (b.limit && count > b.limit) return "over a team limit";
    if (!b.limit && count >= b.n) return "banned team combination";
  }
  if (r->species_clause) {
    for (size_t i = 0; i < sets.size(); ++i)
      for (size_t j = 0; j < i; ++j)
        if (sp(sets[i].species).num == sp(sets[j].species).num) return "Species Clause";
  }
  if (r->one_boost_passer_clause) {
    int passers = 0;
    for (const Work& w : sets) {
      if (std::find(w.moves.begin(), w.moves.end(), Move::BatonPass) == w.moves.end()) continue;
      int n = 0;
      for (const Move m : w.moves) n += boosts(m);
      n += boosts(w.item);
      n += w.ability == hoenn::Ability::SpeedBoost;
      if (n == 1) ++passers;
      if (n > 1) return "One Boost Passer Clause";
      if (passers > 1) return "One Boost Passer Clause";
    }
  }
  if (r->speed_pass_clause) {
    for (const Work& w : sets) {
      if (std::find(w.moves.begin(), w.moves.end(), Move::BatonPass) == w.moves.end()) continue;
      bool speed = w.item == hoenn::Item::SalacBerry || w.item == hoenn::Item::StarfBerry ||
                   w.ability == hoenn::Ability::SpeedBoost;
      for (const Move m : w.moves) {
        speed |= m == Move::Agility || m == Move::DragonDance || m == Move::AncientPower || m == Move::SilverWind;
      }
      if (speed) return "Speed Pass Clause";
    }
  }
  return nullptr;
}

} // namespace validator_detail

// Showdown's validateTeam (every set, then the team rules).
template <Format F> const char* validate_team(std::span<const PokemonSet> team) {
  constexpr const vdata::FormatRules* r = vdata::rules(F);
  if constexpr (r == nullptr) return nullptr;
  else return validator_detail::validate_team(team, r);
}

} // namespace birch
