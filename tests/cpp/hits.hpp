// The harnesses' game and their source of hits: every rolled hit of a move,
// with the battle as it was when the roll was drawn.
//
// Chance's probability is observed at every roll, after the roll is recorded
// in Actions, while update() is mid-turn. Snapshots is a Rational that copies
// the battle there whenever a new hits[i].damage or hits[i].lethal appears (a
// lethal hit records no crit or roll), so each hit is
// computed in its own battle: after a switch, after the foe's move, between
// the hits of a multi-hit move (a contact ability's burn included). The real
// tracker gets the same state by replaying the log up to the hit; the
// harnesses take it from the engine.
//
// A rolled hit is matched to P1's view of the log: the attacker's |move| line
// (anywhere in the update) and, in order, the exact |-damage| lines of the
// defender after it (no [from], after |split|), with the percentage from the
// line after each. A lethal hit's crit is the log's |-crit| line before its
// damage line. A lethal hit whose every crit and roll is lethal records
// nothing and is missed.

#pragma once

#include <cassert>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "calc.hpp"
#include "chance.hpp"
#include "data/display.hpp"
#include "format.hpp"
#include "helpers.hpp"
#include "log.hpp"
#include "mechanics.hpp"
#include "options.hpp"
#include "rational.hpp"
#include "model/stats_fine.hpp"

namespace hoenn::harness {

// The HP the foe's side is shown (format.hpp's health): ceil(100 hp / max),
// and 99 below max.
inline uint8_t percent(uint16_t hp, uint16_t max) {
  if (hp == 0) return 0;
  const uint32_t p = (100u * hp + max - 1) / max;
  return uint8_t(p == 100 && hp < max ? 99 : p);
}

using Lines = std::vector<std::string>;
using Team = std::vector<helpers::Pokemon>;

struct Snapshot {
  Player player;
  uint8_t hit;
  Battle battle;
};

struct Snapshots : Rational<double> {
  const Battle* battle = nullptr;
  const Actions* actions = nullptr;
  uint16_t seen = 0; // bit 6p + i: hits[i].damage of player p snapshotted
  std::vector<Snapshot> taken;

  void reset() {
    Rational::reset();
    seen = 0;
    taken.clear();
  }

  using Rational::update;
  [[nodiscard]] bool update(uint64_t np, uint64_t nq) {
    const bool ok = Rational::update(np, nq);
    for (uint8_t p = 0; p < 2; p++) {
      const Action& a = actions->get(Player(p));
      for (uint8_t i = 0; i < MAX_HITS; i++) {
        const uint16_t bit = uint16_t(1 << (6 * p + i));
        if ((a.hits[i].damage != 0 || a.hits[i].lethal == Optional::True) && !(seen & bit)) {
          seen |= bit;
          taken.push_back({Player(p), i, *battle});
        }
      }
    }
    return ok;
  }
};

using Logged = Options<protocol::FixedLog, Chance<Snapshots>, NullCalc>;

struct Game {
  Battle battle;
  format::Names names;
  std::vector<uint8_t> buffer = std::vector<uint8_t>(protocol::MAX_LOG_SIZE);
  protocol::Writer writer{buffer.data(), buffer.size(), 0};
  Logged o{protocol::fixed_log(writer), {}, {}};

  Game(const Team& t1, const Team& t2, uint64_t seed)
      : battle(*helpers::init_battle(seed, t1, t2)) {
    const Team* teams[2] = {&t1, &t2};
    for (size_t s = 0; s < 2; s++) {
      for (size_t i = 0; i < teams[s]->size(); i++) {
        names.nickname[s][i] = display::SPECIES_NAMES[size_t((*teams[s])[i].species)];
      }
    }
    o.chance.probability.battle = &battle;
    o.chance.probability.actions = &o.chance.actions;
  }
  Game(const Game&) = delete;

  Result step(Choice c1, Choice c2, Lines& lines) {
    writer.reset();
    lines.clear();
    const Result r = update(battle, c1, c2, o);
    format::Formatter f(names);
    f.format(std::span<const uint8_t>(buffer.data(), writer.pos), lines);
    return r;
  }
};

// What became of a player's move that took a damage roll.
enum Fate : uint8_t {
  Fed,
  OtherMove,  // no |move| line of the attacker, or a called one ([from])
  Substitute, // the defender had a Substitute at the first hit
  Mismatch,   // fewer exact |-damage| lines than hits before a Substitute
  NotTable,   // not table power (Hidden Power, Return, ...)
  FATES
};
inline constexpr const char* FATE_NAMES[FATES] = {
    "fed", "no move line or a called move", "into a Substitute",
    "fewer damage lines than hits", "not table power"};

// One rolled hit, as P1's view shows it.
struct Rolled {
  const Battle* battle; // when the roll was drawn
  uint8_t hit;
  bool crit;
  uint8_t roll;         // 85-100, the truth (for the oracles); 0 if lethal
  int hp_before, hp_after; // the defender's exact HP
  uint8_t percent_before, percent_after;
};

struct Move_ {
  Move move = Move::None;
  Fate fate = Fed;
  bool guarded = false; // the move's lines mention Endure or Focus Band
  std::vector<Rolled> hits;
};

inline Move move_named(std::string_view name) {
  static const std::map<std::string_view, Move> by_name = [] {
    std::map<std::string_view, Move> m;
    for (size_t i = 0; i < MOVES; i++) m.emplace(display::MOVE_NAMES[i], Move(i));
    return m;
  }();
  const auto it = by_name.find(name);
  return it == by_name.end() ? Move::None : it->second;
}

// The rolled hits of player p's move this update, or an empty Move_ when it
// took no roll or was a confusion self-hit. Hits stop at the first one into
// a Substitute.
inline Move_ rolled(const Game& g, Player p, const Lines& lines) {
  Move_ out;
  const Action& action = g.o.chance.actions.get(p);
  if ((action.hits[0].damage == 0 && action.hits[0].lethal != Optional::True) ||
      action.confusion == Optional::True) {
    return out;
  }
  std::vector<const Snapshot*> snaps;
  for (const Snapshot& s : g.o.chance.probability.taken) {
    if (s.player == p) snaps.push_back(&s);
  }
  if (snaps.empty()) return out;
  const Player d = p == Player::P1 ? Player::P2 : Player::P1;
  const std::string me = p == Player::P1 ? "p1a: " : "p2a: ";
  const std::string foe = d == Player::P1 ? "p1a: " : "p2a: ";
  const std::string split = d == Player::P1 ? "|split|p1" : "|split|p2";
  const Species attacker = snaps.front()->battle.side(p).get(1).species;
  const std::string line =
      "|move|" + me + std::string(display::SPECIES_NAMES[size_t(attacker)]) + "|";
  size_t at = 0;
  while (at < lines.size() && !lines[at].starts_with(line)) at++;
  if (at == lines.size() || lines[at].find("[from]") != std::string::npos) {
    out.fate = OtherMove;
    return out;
  }
  const size_t bar = lines[at].find('|', line.size());
  out.move = move_named(std::string_view(lines[at]).substr(line.size(), bar - line.size()));
  if (out.move == Move::None) {
    out.fate = OtherMove;
    return out;
  }
  if (!birch::table_power(out.move)) {
    out.fate = NotTable;
    return out;
  }
  // The defender's exact HP lines after the move, up to the next action.
  struct After {
    int hp;
    uint8_t percent;
    bool crit; // a |-crit| line since the last damage line
  };
  std::vector<After> after;
  const std::string damage = "|-damage|" + foe;
  const std::string crit = "|-crit|" + foe;
  bool crit_seen = false;
  for (size_t i = at + 1; i < lines.size(); i++) {
    const std::string& l = lines[i];
    if (l.starts_with("|move|") || l.starts_with("|switch|") || l.starts_with("|drag|") ||
        l.starts_with("|turn|")) {
      break;
    }
    out.guarded |= l.find("Endure") != std::string::npos ||
                   l.find("Focus Band") != std::string::npos;
    crit_seen |= l.starts_with(crit);
    if (!l.starts_with(damage) || l.find("[from]") != std::string::npos ||
        lines[i - 1] != split || i + 1 >= lines.size()) {
      continue;
    }
    const std::string& shown = lines[i + 1];
    after.push_back({std::atoi(l.c_str() + l.find('|', damage.size()) + 1),
                     uint8_t(std::atoi(shown.c_str() + shown.find('|', damage.size()) + 1)), crit_seen});
    crit_seen = false;
  }
  size_t n = 0;
  while (n < snaps.size() && !snaps[n]->battle.side(d).active.volatiles.substitute) n++;
  if (n == 0) {
    out.fate = Substitute;
    return out;
  }
  if (after.size() < n) {
    out.fate = Mismatch;
    return out;
  }
  for (size_t h = 0; h < n; h++) {
    const Battle& b = snaps[h]->battle;
    const Pokemon& target = b.side(d).get(1);
    const bool lethal = action.hits[h].lethal == Optional::True;
    assert(lethal || after[h].crit == (action.hits[h].crit == Optional::True));
    out.hits.push_back({&b, snaps[h]->hit, lethal ? after[h].crit : action.hits[h].crit == Optional::True,
                        action.hits[h].damage, target.hp, after[h].hp,
                        percent(target.hp, target.stats.hp), after[h].percent});
  }
  return out;
}

} // namespace hoenn::harness
