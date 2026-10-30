// Finds every damage roll in P1's view of the log, from the text alone, and
// checks the result against Chance. This is the extractor half of the
// tracker: it says where a roll happened and what the text shows of it, and
// does no EV inference.
//
// Random self-play on teams/ou/ with the log and Chance on. Each update's
// lines go through P1's view (the |split| filter: exact HP for p1, the
// percentage for p2), and the parser finds the rolled hits in them. The
// truth is Chance's Actions: hits[i].damage != 0, or hits[i].lethal True,
// means player p's action rolled hit i. Each parsed hit must match a rolled
// one by (attacker, hit index) with the same crit (a lethal hit records no
// crit), and every rolled one must be found. A hit whose every crit and roll
// is lethal draws nothing (hoenn's HitDraws::lethal None), so a parsed hit
// with nothing drawn that faints its target, is held by Endure or Focus Band,
// or hits a Substitute is counted apart, unchecked.
//
// At the end it prints, per kind of event, how often it happened and what
// P1 sees of it: the places where EVs can be inferred.
//
// What the text needed, found by this test:
// - A miss is the actor's -miss line (or the foe's -activate|Protect), not
//   the |move| line's [miss]: Showdown's attrLastMove appends that to the
//   battle's last move line, so a future attack missing at its landing marks
//   whatever moved last that turn.
// - A hit that breaks a Substitute shows only -end|Substitute.
// - Bide's release has no |move| line, only -end|move: Bide.
// - A future attack is rolled at its use (-start) and lands as fixed damage
//   after -end|move: Future Sight, possibly into a Substitute.
// - A crash is hits[1], and its crit isn't shown.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_log_hits.cpp
//   ./a.out [games [seed [teams dir]]]

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "chance.hpp"
#include "data/display.hpp"
#include "helpers.hpp"
#include "mechanics.hpp"
#include "showdown.hpp"
#include "model/stats_fine.hpp"
#include "hits.hpp"

namespace {

// P1's view of an update: each |split|pN triplet becomes the exact line for
// p1 and the public line for p2 (Showdown's extractChannelMessages). A split
// with an empty public line (Pressure's) shows p2 nothing.
hoenn::harness::Lines p1_view(const hoenn::harness::Lines& lines) {
  hoenn::harness::Lines out;
  for (size_t i = 0; i < lines.size(); i++) {
    const std::string& l = lines[i];
    if (!l.starts_with("|split|")) {
      out.push_back(l);
      continue;
    }
    const std::string& shown = l[8] == '1' ? lines[i + 1] : lines[i + 2];
    if (!shown.empty()) out.push_back(shown);
    i += 2;
  }
  return out;
}

// What a rolled hit looks like in the text.
enum Kind : uint8_t {
  Hit,      // a -damage line on the target
  Sub,      // into a Substitute: -activate|Substitute|[damage], or its -end
  Crash,    // a miss's crash damage to the user (hits[1])
  Self,     // a confusion self-hit (hits[0] of the confused Pokémon)
  Deferred, // Future Sight or Doom Desire's use: rolled now, shown on landing
  KINDS
};
inline constexpr const char* KIND_NAMES[KINDS] = {"hit", "into a Substitute", "crash",
                                                  "confusion self-hit", "future attack's use"};

struct Parsed {
  hoenn::Player attacker;
  uint8_t index;
  Kind kind;
  hoenn::Move move;
  bool crit;
  bool ko;      // the damaged Pokémon fainted (shown as 0 fnt)
  bool guarded; // Endure or Focus Band activated just before it
};

// Lines of the view that show HP the parser didn't take as a rolled hit.
struct Unrolled {
  uint64_t fixed = 0;   // after a move that doesn't roll (Seismic Toss, ...)
  uint64_t landing = 0; // a future attack landing
  uint64_t unknown = 0; // a bare -damage the parser can't place
};

hoenn::Player side_of(std::string_view ident) { return ident[1] == '1' ? hoenn::Player::P1 : hoenn::Player::P2; }

// The ident field of a line: "|-damage|p2a: X|..." gives "p2a: X".
std::string_view field(std::string_view l, size_t n) {
  size_t at = 0;
  for (size_t k = 0; k <= n; k++) at = l.find('|', at) + 1;
  const size_t end = l.find('|', at);
  return l.substr(at, end == std::string_view::npos ? l.npos : end - at);
}

// Whether `move` deals damage through a roll. Fixed damage and OHKO moves
// don't; everything else with power does (power callbacks included).
bool rolls(hoenn::Move move) {
  const hoenn::MoveData& data = get(move);
  if (data.bp == 0) return false;
  switch (data.effect) {
  case hoenn::Effect::Bide:
  case hoenn::Effect::Ohko:
  case hoenn::Effect::SuperFang:
  case hoenn::Effect::DragonRage:
  case hoenn::Effect::LevelDamage:
  case hoenn::Effect::Psywave:
  case hoenn::Effect::Counter:
  case hoenn::Effect::Sonicboom:
  case hoenn::Effect::MirrorCoat:
  case hoenn::Effect::Endeavor:
    return false;
  default:
    return true;
  }
}

// The rolled hits in one update of P1's view, in order. Text only: it reads
// nothing from the battle.
struct Parser {
  std::vector<Parsed> hits;
  Unrolled unrolled;
  std::vector<std::string> anomalies;

  void parse(const hoenn::harness::Lines& view) {
    hits.clear();
    anomalies.clear();
    bool acting = false;
    hoenn::Player actor = hoenn::Player::P1;
    hoenn::Move move = hoenn::Move::None;
    bool rolled = false, missed = false;
    uint8_t next[2] = {};
    bool crit[2] = {}, landing[2] = {}, guard = false;

    auto add = [&](hoenn::Player p, uint8_t i, Kind k, bool ko) {
      hits.push_back({p, i, k, k == Self ? hoenn::Move::None : move, crit[uint8_t(p)], ko, guard});
      crit[uint8_t(p)] = false;
      guard = false;
    };
    // A hit on p's Substitute: a future attack landing, or the move's.
    auto substitute = [&](hoenn::Player p) {
      if (landing[uint8_t(p)]) {
        landing[uint8_t(p)] = false;
        unrolled.landing++;
      } else if (acting && rolled && p == hoenn::foe(actor)) {
        add(actor, next[uint8_t(actor)]++, Sub, false);
      }
    };

    for (size_t n = 0; n < view.size(); n++) {
      const std::string_view l = view[n];
      if (l.starts_with("|move|")) {
        acting = true;
        actor = side_of(field(l, 1));
        move = hoenn::harness::move_named(field(l, 2));
        rolled = move != hoenn::Move::None && rolls(move);
        // Not the line's [miss]: Showdown's attrLastMove appends it to the
        // last |move| line of the battle, so a future attack missing at its
        // landing marks the turn's last move (sim/battle.ts:3118).
        missed = false;
      } else if (l.starts_with("|-miss|")) {
        const std::string_view source = field(l, 1);
        if (acting && source[2] == 'a' && side_of(source) == actor) missed = true;
      } else if (l.starts_with("|switch|") || l.starts_with("|drag|") ||
                 l.starts_with("|cant|") || l.starts_with("|turn|")) {
        acting = false;
      } else if (l.starts_with("|-crit|")) {
        crit[uint8_t(hoenn::foe(side_of(field(l, 1))))] = true;
      } else if (l.starts_with("|-activate|")) {
        const hoenn::Player p = side_of(field(l, 1));
        const std::string_view what = field(l, 2);
        if (what == "move: Endure" || what == "item: Focus Band") guard = true;
        // Protect stops the move like a miss: High Jump Kick crashes.
        if (what == "Protect" && acting && p == hoenn::foe(actor)) missed = true;
        if (what == "Substitute") substitute(p);
      } else if (l.starts_with("|-end|")) {
        const hoenn::Player p = side_of(field(l, 1));
        const std::string_view what = field(l, 2);
        // A Substitute broken by a hit, unless its -activate came first.
        // The hit that breaks a Substitute shows only this line.
        if (what == "Substitute") substitute(p);
        // A future attack lands at the end of the turn, outside any move.
        if (what == "move: Future Sight" || what == "move: Doom Desire") {
          acting = false;
          landing[uint8_t(p)] = true;
        }
        // Bide's release has no |move| line: fixed damage from p.
        if (what == "move: Bide" && l.find("[silent]") == l.npos) {
          acting = true;
          actor = p;
          move = hoenn::Move::Bide;
          rolled = false;
          missed = false;
        }
      } else if (l.starts_with("|-start|")) {
        const std::string_view what = field(l, 2);
        if (what == "Future Sight" || what == "Doom Desire") {
          add(side_of(field(l, 1)), 0, Deferred, false);
        }
      } else if (l.starts_with("|-damage|")) {
        const hoenn::Player p = side_of(field(l, 1));
        const bool ko = field(l, 2).ends_with("fnt");
        if (l.find("[from] confusion") != l.npos) {
          add(p, 0, Self, ko);
        } else if (l.find("[from]") != l.npos) {
          continue;
        } else if (landing[uint8_t(p)]) {
          landing[uint8_t(p)] = false;
          unrolled.landing++;
        } else if (acting && !rolled) {
          unrolled.fixed++;
        } else if (acting && p == hoenn::foe(actor) && !missed) {
          add(actor, next[uint8_t(actor)]++, Hit, ko);
        } else if (acting && p == actor && missed) {
          add(actor, 1, Crash, ko);
        } else {
          unrolled.unknown++;
          anomalies.push_back("bare -damage the parser can't place: " + std::string(l));
        }
      }
    }
  }
};

// Per place: attacker, kind, table power (or not), and what P1 sees of the
// damage. The count, KOs and Endure / Focus Band.
using Place = std::tuple<hoenn::Player, Kind, bool>;
struct Seen {
  uint64_t count = 0, crits = 0, kos = 0, guarded = 0, later = 0;
};

struct Counts {
  uint64_t updates = 0, rolls = 0, failures = 0, undrawn = 0;
  std::map<Place, Seen> places;
  std::map<std::string, uint64_t> failure_kinds;
};

bool rolled(const hoenn::HitDraws& h) { return h.damage != 0 || h.lethal == hoenn::Optional::True; }

void report_failure(Counts& n, const std::string& kind, const std::string& detail,
                    const hoenn::harness::Lines& view, const hoenn::Actions& actions, uint64_t game, uint16_t turn) {
  n.failures++;
  if (n.failure_kinds[kind]++ >= 3) return; // the first few of each kind
  std::printf("FAIL game %llu turn %u: %s: %s\n", (unsigned long long)game, turn, kind.c_str(),
              detail.c_str());
  for (uint8_t p = 0; p < 2; p++) {
    const hoenn::Action& a = actions.get(hoenn::Player(p));
    std::printf("  p%u rolls:", p + 1);
    for (uint8_t i = 0; i < hoenn::MAX_HITS; i++) {
      if (a.hits[i].lethal == hoenn::Optional::True) std::printf(" [%u] lethal", i);
      if (a.hits[i].damage != 0) {
        std::printf(" [%u] %u%s", i, a.hits[i].damage,
                    a.hits[i].crit == hoenn::Optional::True ? " crit" : "");
      }
    }
    if (a.confusion == hoenn::Optional::True) std::printf(" (hit itself)");
    std::printf("\n");
  }
  for (const std::string& l : view) std::printf("  %s\n", l.c_str());
}

void check(const Parser& parser, const hoenn::harness::Lines& view, const hoenn::Actions& actions, uint64_t game,
           uint16_t turn, Counts& n) {
  for (const std::string& a : parser.anomalies) {
    report_failure(n, "anomaly", a, view, actions, game, turn);
  }
  bool found[2][hoenn::MAX_HITS] = {};
  for (const Parsed& h : parser.hits) {
    const hoenn::Action& a = actions.get(h.attacker);
    char where[64];
    std::snprintf(where, sizeof where, "p%u hit %u (%s, %s)", uint8_t(h.attacker) + 1, h.index,
                  KIND_NAMES[h.kind], hoenn::display::MOVE_NAMES[size_t(h.move)].data());
    if (h.index < hoenn::MAX_HITS && !rolled(a.hits[h.index]) && (h.ko || h.guarded || h.kind == Sub)) {
      n.undrawn++;
      found[uint8_t(h.attacker)][h.index] = true;
      continue;
    }
    if (h.index >= hoenn::MAX_HITS || !rolled(a.hits[h.index])) {
      report_failure(n, "parsed a hit Chance didn't roll", where, view, actions, game, turn);
      continue;
    }
    if (found[uint8_t(h.attacker)][h.index]) {
      report_failure(n, "parsed one roll twice", where, view, actions, game, turn);
      continue;
    }
    found[uint8_t(h.attacker)][h.index] = true;
    // The crash's crit isn't shown, and a future attack doesn't crit.
    if (h.kind != Crash && a.hits[h.index].lethal != hoenn::Optional::True &&
        h.crit != (a.hits[h.index].crit == hoenn::Optional::True)) {
      report_failure(n, "crit mismatch", where, view, actions, game, turn);
    }
    if ((h.kind == Self) != (a.confusion == hoenn::Optional::True && h.index == 0)) {
      report_failure(n, "confusion self-hit mismatch", where, view, actions, game, turn);
    }
    Seen& s = n.places[{h.attacker, h.kind, birch::table_power(h.move)}];
    s.count++;
    s.crits += h.crit;
    s.kos += h.ko;
    s.guarded += h.guarded;
    s.later += h.kind <= Sub && h.index > 0;
  }
  for (uint8_t p = 0; p < 2; p++) {
    for (uint8_t i = 0; i < hoenn::MAX_HITS; i++) {
      if (!rolled(actions.get(hoenn::Player(p)).hits[i])) continue;
      n.rolls++;
      if (!found[p][i]) {
        char where[32];
        std::snprintf(where, sizeof where, "p%u hit %u", p + 1, i);
        report_failure(n, "a roll the parser missed", where, view, actions, game, turn);
      }
    }
  }
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, uint64_t game, std::mt19937_64& rng,
          Parser& parser, Counts& n) {
  hoenn::harness::Game g(t1, t2, seed);
  hoenn::harness::Lines lines;
  hoenn::Result result = g.step(hoenn::Choice::pass(), hoenn::Choice::pass(), lines);
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> c1{}, c2{};
  while (!result.over()) {
    const hoenn::Battle& battle = g.battle;
    const uint8_t n1 = hoenn::choices(battle, hoenn::Player::P1, result.p1(), c1);
    const uint8_t n2 = choices(battle, hoenn::Player::P2, result.p2(), c2);
    const hoenn::Choice x = c1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    const hoenn::Choice y = c2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
    const uint16_t turn = battle.turn;
    result = g.step(x, y, lines);
    const hoenn::harness::Lines view = p1_view(lines);
    parser.parse(view);
    check(parser, view, g.o.chance.actions, game, turn, n);
    n.updates++;
  }
}

// What P1 sees of a place, and what it bounds (the foe is P2).
const char* evidence(hoenn::Player attacker, Kind k) {
  const bool us = attacker == hoenn::Player::P1;
  switch (k) {
  case Hit: return us ? "% of foe HP: foe HP, Def/SpD" : "exact damage: foe Atk/SpA";
  case Sub: return us ? "break or not: foe HP, Def/SpD (bound)" : "break or not (ours is known): foe Atk/SpA (bound)";
  case Crash: return us ? "exact, half the damage to the foe: foe Def" : "% of foe HP: foe Atk, HP";
  case Self: return us ? "exact: nothing (ours)" : "% of foe HP: foe Atk, Def, HP";
  case Deferred: return us ? "% on landing: foe HP, SpD" : "exact on landing (if on p1): foe SpA";
  default: return "";
  }
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
  const std::string dir = argc > 3 ? argv[3] : std::string(getenv("HOME")) + "/hoenn/teams/ou";

  std::vector<std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  std::vector<hoenn::harness::Team> teams;
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    hoenn::RNG parse_rng{0};
    for (const auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng)) {
      if (t.value) teams.push_back(t.value->pokemon);
    }
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", dir.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  Parser parser;
  Counts n;
  for (uint64_t i = 0; i < games; i++) {
    const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
    const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
    play(t1, t2, rng() >> 1, i, rng, parser, n);
  }

  std::printf("\n%llu games, %llu updates, %llu rolls, %llu failures (%llu lethal hits with "
              "nothing drawn, unchecked)\n",
              (unsigned long long)games, (unsigned long long)n.updates,
              (unsigned long long)n.rolls, (unsigned long long)n.failures,
              (unsigned long long)n.undrawn);
  for (const auto& [kind, count] : n.failure_kinds) {
    std::printf("  %8llu %s\n", (unsigned long long)count, kind.c_str());
  }
  std::printf("\nRolled hits found, by place (table = the move's power is its table power):\n");
  std::printf("  %-4s %-21s %-6s %8s %7s %6s %7s %7s  %s\n", "by", "kind", "table", "count",
              "later", "crits", "KOs", "guard", "what P1 sees: what it bounds");
  for (const auto& [place, s] : n.places) {
    const auto [p, k, table] = place;
    std::printf("  p%-3u %-21s %-6s %8llu %7llu %6llu %7llu %7llu  %s\n", uint8_t(p) + 1,
                KIND_NAMES[k], table ? "yes" : "no", (unsigned long long)s.count,
                (unsigned long long)s.later, (unsigned long long)s.crits,
                (unsigned long long)s.kos, (unsigned long long)s.guarded, evidence(p, k));
  }
  std::printf("\nHP lines that aren't a rolled hit: %llu after fixed damage, %llu future "
              "attacks landing, %llu unplaced\n",
              (unsigned long long)parser.unrolled.fixed,
              (unsigned long long)parser.unrolled.landing,
              (unsigned long long)parser.unrolled.unknown);
  return n.failures != 0;
}
