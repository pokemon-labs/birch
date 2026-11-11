// Checks CoarseStats (src/model/stats_coarse.hpp) as CoarseTracker
// (src/model/coarse_tracker.hpp) feeds it from each player's view of the log
// and their requests: after every update, each foe Pokémon's true stats must
// lie in its bounds under its true key (the starting nature effect, ability
// and item): Atk, SpA and Spe values, max HP × Def and max HP × SpD
// products, and max HP. A true key not held is a failure too.
//
// Random self-play on teams/ou/ (Format::OU), random choices. Both players
// track, each through its own Bookkeeping, view (hoenn's view.hpp) and the
// requests request_data builds from the true battle. Quick Claw is taken
// off every team (set to no item), since the Speed rules ignore it (the
// user's, 2026-10-30).
//
// How well it narrows, per foe Pokémon, stat and game with evidence fed, by
// the hits (Spe: the orders) fed to that stat (1-5, 6+, all):
//   - true: the width under the true key, as a share of its start;
//   - hull: the hull over the stat's keys still live, as a share of the
//     species' range (every nature effect, t 0 to 94);
//   - out: the share of the stat's keys ruled out;
//   - fine: FineStats fed the same hits (each in the true battle at its
//     roll, tests/cpp/hits.hpp), its true key's width in values (products:
//     the hull of max HP × stat over its grid) as a share of the same start,
//     beside `true` on the same Pokémon (`n fine`). Only Pokémon whose every
//     hit was matched to its roll: a KO whose every roll is lethal draws
//     nothing, so it has no battle to feed FineStats. FineStats' as_defender
//     is called without its HP chain (forget_hp() first), as CoarseStats has
//     none. Not for Spe: FineStats has no Speed rule.
// Max HP, per foe Pokémon with an HP change fed (log_hp.hpp: Substitute,
// fixed damage, Endeavor), at the end: its bounds' width as a share of the
// species' range, and how many are pinned to one value.
// And the time per update: Bookkeeping alone, and the tracker with it.
//
// The spread assumptions (SpreadRule::spent, max_ivs), at the end of each
// game per foe Pokémon with evidence: whether its true spread fits the rule
// (every EV spent; and every IV 30 or 31), and what CoarseStats::under
// gives: the truth kept, ruled out unseen (some other world fits), or no
// world fitting (detected). A spread that fits but is ruled out, or finds
// no world, is a failure. Beside it, the true key's width per stat (as
// `true` above) under none() and under the rule, over the spreads that fit.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_stats_coarse.cpp
//   ./a.out [games [seed [teams dir]]]
//
// FORCE_HP=1 tests max HP's evidence: every Pokémon gets Substitute and one
// of Seismic Toss, Night Shade, Dragon Rage, SonicBoom and Endeavor (drawn
// per Pokémon), each in place of a move unless it has it already.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "bookkeeping.hpp"
#include "format.hpp"
#include "hits.hpp"
#include "model/coarse_tracker.hpp"
#include "model/describe_model.hpp"
#include "model/stats_coarse.hpp"
#include "model/stats_fine.hpp"
#include "obs.hpp"
#include "request_data.hpp"
#include "showdown.hpp"
#include "view.hpp"

using birch::Bounds;
using birch::CoarseStats;
using birch::Effect;
using birch::FineStats;
using birch::StatId;
using birch::StatKey;
using hoenn::Player;

namespace {

constexpr size_t N_STATS = 5;
constexpr StatId STATS[N_STATS] = {StatId::Atk, StatId::SpA, StatId::Def, StatId::SpD, StatId::Spe};
constexpr const char* STAT_NAMES[N_STATS] = {"Atk", "SpA", "HP x Def", "HP x SpD", "Spe"};

bool is_product(StatId s) { return s == StatId::Def || s == StatId::SpD; }

// One foe Pokémon's narrowing at the end of a game, for one stat.
struct Final {
  uint32_t hits;
  double width, hull, out;
  bool compared; // every hit matched to its roll, so fed to FineStats too
  double fine;
};

// Per spread rule: outcomes by whether the truth fits, and the true key's
// width per stat under none() and the rule.
struct RuleCounts {
  uint64_t fits = 0, broke_kept = 0, broke_unseen = 0, broke_detected = 0;
  std::array<double, N_STATS> none{}, ruled{};
  std::array<uint64_t, N_STATS> widths{};
};

struct Counts {
  uint64_t games = 0, updates = 0, failures = 0, fed = 0, unmatched = 0, fine_misses = 0;
  RuleCounts rules[2];
  std::map<std::string, uint64_t> failure_kinds;
  std::vector<Final> finals[N_STATS];
  std::array<uint64_t, 4> orders{};
  std::array<uint64_t, 3> hp_kinds{};
  uint64_t hp_mons = 0, hp_pinned = 0;
  double hp_width = 0;
  double bk_seconds = 0, tracker_seconds = 0;
};

uint16_t true_stat(const hoenn::Pokemon& p, StatId s) {
  switch (s) {
  case StatId::Atk: return p.stats.atk;
  case StatId::Def: return p.stats.def;
  case StatId::SpA: return p.stats.spa;
  case StatId::SpD: return p.stats.spd;
  case StatId::Spe: return p.stats.spe;
  default: return 0;
  }
}

birch::World world(const hoenn::helpers::Pokemon& p) { return {p.nature, p.ability, p.item}; }

void fail(Counts& n, const std::string& kind, const std::string& detail) {
  n.failures++;
  if (n.failure_kinds[kind]++ < 5) std::printf("FAIL %s: %s\n", kind.c_str(), detail.c_str());
}

// The bounds' width under key k as a share of the key's start, or the hull
// over the stat's live keys as a share of `range`.
template <class T> double share(const Bounds<T>& b, const Bounds<T>& start) {
  return start.width() == 0 ? 0 : double(b.width()) / double(start.width());
}

// FineStats' true key, as values (or products) like CoarseStats'.
Bounds<uint32_t> fine_bounds(const FineStats& f, const StatKey& k) {
  const birch::TSet set = f.set(k);
  if (set.empty()) return {};
  if (!is_product(k.stat)) {
    return {birch::stat_value(f.species, k.stat, k.effect, set.min(), f.level),
            birch::stat_value(f.species, k.stat, k.effect, set.max(), f.level)};
  }
  const birch::Grid grid = f.grid(k);
  const birch::TSet hp = f.set(FineStats::HP_KEY);
  Bounds<uint32_t> b{};
  hp.each([&](uint8_t h) {
    birch::TSet row = grid.rows[h];
    row &= set;
    if (row.empty()) return;
    const uint32_t v = birch::stat_value(f.species, StatId::HP, Effect::Neutral, h, f.level);
    const uint32_t lo = v * birch::stat_value(f.species, k.stat, k.effect, row.min(), f.level);
    const uint32_t hi = v * birch::stat_value(f.species, k.stat, k.effect, row.max(), f.level);
    b = b.empty() ? Bounds<uint32_t>{lo, hi} : Bounds<uint32_t>{std::min(b.lo, lo), std::max(b.hi, hi)};
  });
  return b;
}

// One player's side of a game: its stream and its models of the foe.
struct Player_ {
  Player p;
  hoenn::protocol::View view;
  birch::Bookkeeping bk, plain;
  std::vector<std::vector<birch::Obs>> history;
  birch::CoarseTracker tracker;
  std::map<uint8_t, FineStats> fine; // by the foe's true party position
  std::set<uint8_t> unmatched;       // the foe's, by the view's numbering
};

// The foe's true party position (1-6) of the one the view numbers `k`.
uint8_t party_position(const hoenn::protocol::View& v, uint8_t k) {
  for (uint8_t i = 0; i < 6; ++i) {
    if (v.numbers[i] == k) return uint8_t(i + 1);
  }
  return 0;
}

void check_sound(const Player_& me, const hoenn::Battle& start, const hoenn::harness::Team& foe_team, uint64_t game,
                 uint16_t turn, Counts& n) {
  const hoenn::Side& truth = start.side(hoenn::foe(me.p));
  for (const auto& [k, c] : me.tracker.foes) {
    const uint8_t pos = party_position(me.view, k);
    if (pos == 0) {
      fail(n, "unnumbered foe", "game " + std::to_string(game));
      continue;
    }
    const hoenn::Pokemon& tp = truth.pokemon[pos - 1];
    const hoenn::helpers::Pokemon& set = foe_team[pos - 1];
    if (!c.max_hp.contains(tp.stats.hp)) {
      fail(n, "max HP out of bounds",
           birch::describe::fmt("game %llu turn %u, P%u's view of %s: %u not in %s", (unsigned long long)game, turn,
                                unsigned(me.p) + 1, hoenn::display::SPECIES_NAMES[size_t(set.species)].data(),
                                unsigned(tp.stats.hp), birch::describe::bounds(c.max_hp).c_str()));
    }
    for (size_t i = 0; i < N_STATS; ++i) {
      const StatId s = STATS[i];
      const StatKey key = birch::key(s, world(set), set.species);
      char where[160];
      std::snprintf(where, sizeof where, "game %llu turn %u, P%u's view of %s's %s (%s, %s)",
                    (unsigned long long)game, turn, unsigned(me.p) + 1,
                    hoenn::display::SPECIES_NAMES[size_t(set.species)].data(), STAT_NAMES[i],
                    hoenn::display::ABILITY_NAMES[uint8_t(key.ability)].data(),
                    hoenn::display::ITEM_NAMES[uint8_t(key.item)].data());
      if (is_product(s)) {
        if (!c.products.contains(key)) {
          fail(n, "true key not held", where);
          continue;
        }
        const Bounds<uint32_t> b = c.products.at(key);
        const uint32_t v = uint32_t(tp.stats.hp) * true_stat(tp, s);
        if (!b.contains(v)) {
          fail(n, "truth out of bounds",
               std::string(where) + ": " + std::to_string(v) + " not in [" + std::to_string(b.lo) + ", " +
                   std::to_string(b.hi) + "]");
        }
      } else {
        if (!c.values.contains(key)) {
          fail(n, "true key not held", where);
          continue;
        }
        const Bounds<uint16_t> b = c.values.at(key);
        const uint16_t v = true_stat(tp, s);
        if (!b.contains(v)) {
          fail(n, "truth out of bounds",
               std::string(where) + ": " + std::to_string(v) + " not in [" + std::to_string(b.lo) + ", " +
                   std::to_string(b.hi) + "]");
        }
      }
    }
  }
}

// FineStats fed the hits the tracker just fed, each in the true battle at
// its roll.
void feed_fine(Player_& me, const hoenn::harness::Game& g, Counts& n) {
  for (const birch::CoarseTracker::Fed& f : me.tracker.last) {
    n.fed++;
    const hoenn::harness::Snapshot* snap = nullptr;
    for (const hoenn::harness::Snapshot& s : g.o.chance.probability.taken) {
      if (s.player == f.hit.attacker && s.hit == f.hit.index) snap = &s;
    }
    if (!snap) {
      n.unmatched++;
      me.unmatched.insert(f.position);
      continue;
    }
    const uint8_t pos = party_position(me.view, f.position);
    const hoenn::Pokemon& tp = g.battle.side(hoenn::foe(me.p)).pokemon[pos - 1];
    FineStats& fs = me.fine.try_emplace(pos, tp.species, tp.level, birch::Format::OU).first->second;
    if (f.hit.attacker != me.p) {
      fs.as_attacker(snap->battle, f.hit.attacker, f.hit.move, f.hit.crit, uint16_t(f.before - f.hit.hp), f.capped,
                     f.args.item_known, 0, 15, f.args.ability_known);
    } else {
      fs.forget_hp();
      fs.as_defender(snap->battle, me.p, f.hit.move, f.hit.crit, uint8_t(f.before), uint8_t(f.hit.hp),
                     f.args.item_known, 0, 15, f.args.ability_known);
    }
  }
}

// The true key's bounds under stat i, as a share of its start.
double true_width(const CoarseStats& c, const CoarseStats& fresh, const StatKey& key) {
  if (is_product(key.stat)) return share(c.products.at(key), fresh.products.at(key));
  return share(c.values.at(key), fresh.values.at(key));
}
bool holds_truth(const CoarseStats& c, const StatKey& key, const hoenn::Pokemon& tp) {
  const uint16_t v = true_stat(tp, key.stat);
  if (is_product(key.stat)) return c.products.at(key).contains(uint32_t(tp.stats.hp) * v);
  return c.values.at(key).contains(v);
}

// One foe Pokémon under each spread rule (the header's last part).
void rules(const Player_& me, const hoenn::Battle& start, const hoenn::helpers::Pokemon& set, uint8_t pos,
           const CoarseStats& c, const CoarseStats& fresh, const std::array<uint32_t, 5>& fed, Counts& n) {
  const hoenn::Pokemon& tp = start.side(hoenn::foe(me.p)).pokemon[pos - 1];
  const hoenn::Stats& ev = set.evs;
  const hoenn::Stats& iv = set.ivs;
  const unsigned points = ev.hp / 4 + ev.atk / 4 + ev.def / 4 + ev.spa / 4 + ev.spd / 4 + ev.spe / 4;
  const unsigned iv_min = std::min({iv.hp, iv.atk, iv.def, iv.spa, iv.spd, iv.spe});
  const birch::SpreadRule rs[2] = {birch::SpreadRule::spent(), birch::SpreadRule::max_ivs()};
  for (size_t r = 0; r < 2; ++r) {
    RuleCounts& rc = n.rules[r];
    const bool fits = points >= rs[r].need && iv_min >= rs[r].iv_floor;
    const std::optional<CoarseStats> u = c.under(rs[r]);
    bool kept = u.has_value() && u->max_hp.contains(tp.stats.hp);
    for (size_t i = 0; i < N_STATS && u; ++i) kept &= holds_truth(*u, birch::key(STATS[i], world(set), set.species), tp);
    if (fits) {
      rc.fits++;
      if (!kept) {
        fail(n, "spread rule lost a fitting truth",
             birch::describe::fmt("rule %zu, %s", r, birch::describe::species(set.species).c_str()));
        continue;
      }
      for (size_t i = 0; i < N_STATS; ++i) {
        if (fed[i] == 0) continue;
        const StatKey key = birch::key(STATS[i], world(set), set.species);
        rc.none[i] += true_width(c, fresh, key);
        rc.ruled[i] += true_width(*u, fresh, key);
        rc.widths[i]++;
      }
    } else if (!u) rc.broke_detected++;
    else if (kept) rc.broke_kept++;
    else rc.broke_unseen++;
  }
}

void finish(const Player_& me, const hoenn::Battle& start, const hoenn::harness::Team& foe_team, Counts& n) {
  for (const auto& [k, c] : me.tracker.foes) {
    const uint8_t pos = party_position(me.view, k);
    if (pos == 0) continue;
    const hoenn::helpers::Pokemon& set = foe_team[pos - 1];
    const CoarseStats fresh(set.species, start.side(hoenn::foe(me.p)).pokemon[pos - 1].level, birch::Format::OU);
    if (const auto h = me.tracker.hp_fed.find(k); h != me.tracker.hp_fed.end() && h->second != 0) {
      n.hp_mons++;
      n.hp_width += share(c.max_hp, fresh.max_hp);
      n.hp_pinned += !c.max_hp.empty() && c.max_hp.lo == c.max_hp.hi;
    }
    const auto fit = me.tracker.fed.find(k);
    if (fit == me.tracker.fed.end()) continue; // HP evidence only
    const auto fed = fit->second;
    const auto fine = me.unmatched.contains(k) ? me.fine.end() : me.fine.find(pos);
    for (size_t i = 0; i < N_STATS; ++i) {
      const StatId s = STATS[i];
      if (fed[i] == 0) continue;
      const StatKey key = birch::key(s, world(set), set.species);
      Final x{fed[i], 0, 0, 0, s != StatId::Spe && fine != me.fine.end(), 1};
      uint32_t keys = 0, out = 0;
      if (is_product(s)) {
        if (!c.products.contains(key)) continue; // already a failure
        const Bounds<uint32_t> start_b = fresh.products.at(key);
        x.width = share(c.products.at(key), start_b);
        Bounds<uint32_t> hull{};
        for (const auto& [kk, b] : c.products) {
          if (kk.stat != s) continue;
          keys++;
          if (b.empty()) {
            out++;
            continue;
          }
          hull = hull.empty() ? b : Bounds<uint32_t>{std::min(hull.lo, b.lo), std::max(hull.hi, b.hi)};
        }
        const Bounds<uint16_t> hp = fresh.range(StatId::HP, Effect::Neutral);
        const Bounds<uint32_t> range{uint32_t(hp.lo) * fresh.range(s, Effect::Minus).lo,
                                     uint32_t(hp.hi) * fresh.range(s, Effect::Plus).hi};
        x.hull = share(hull, range);
        if (fine != me.fine.end()) x.fine = share(fine_bounds(fine->second, key), start_b);
      } else {
        if (!c.values.contains(key)) continue;
        const Bounds<uint16_t> start_b = fresh.values.at(key);
        x.width = share(c.values.at(key), start_b);
        Bounds<uint16_t> hull{};
        for (const auto& [kk, b] : c.values) {
          if (kk.stat != s) continue;
          keys++;
          if (b.empty()) {
            out++;
            continue;
          }
          hull = hull.empty() ? b : Bounds<uint16_t>{std::min(hull.lo, b.lo), std::max(hull.hi, b.hi)};
        }
        x.hull = share(hull, Bounds<uint16_t>{fresh.range(s, Effect::Minus).lo, fresh.range(s, Effect::Plus).hi});
        if (x.compared) {
          const Bounds<uint32_t> fb = fine_bounds(fine->second, key);
          x.fine = share(fb, Bounds<uint32_t>{start_b.lo, start_b.hi});
          if (!fb.contains(true_stat(start.side(hoenn::foe(me.p)).pokemon[pos - 1], s))) n.fine_misses++;
        }
      }
      x.out = keys ? double(out) / keys : 0;
      n.finals[i].push_back(x);
    }
    rules(me, start, set, pos, c, fresh, fed, n);
  }
}

void play(const hoenn::harness::Team& t1, const hoenn::harness::Team& t2, uint64_t seed, uint64_t game,
          std::mt19937_64& rng, Counts& n) {
  hoenn::harness::Game g(t1, t2, seed);
  const hoenn::Battle start = g.battle;
  const std::array<uint8_t, 2> teamsize{uint8_t(t1.size()), uint8_t(t2.size())};
  Player_ players[2] = {
      {Player::P1, {Player::P1}, birch::Bookkeeping(teamsize), birch::Bookkeeping(teamsize), {},
       birch::CoarseTracker(Player::P1, birch::Format::OU), {}, {}},
      {Player::P2, {Player::P2}, birch::Bookkeeping(teamsize), birch::Bookkeeping(teamsize), {},
       birch::CoarseTracker(Player::P2, birch::Format::OU), {}, {}},
  };
  const hoenn::harness::Team* teams[2] = {&t1, &t2};

  hoenn::harness::Lines lines;
  hoenn::Choice c1 = hoenn::Choice::pass(), c2 = hoenn::Choice::pass();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> o1{}, o2{};
  std::vector<uint8_t> copy;
  for (;;) {
    const hoenn::Result result = g.step(c1, c2, lines);
    n.updates++;
    static const char* dump = getenv("DUMP");
    const bool dumping = dump && std::strtoull(dump, nullptr, 10) == game;
    if (dumping) {
      static const hoenn::format::Names names;
      hoenn::format::Formatter f(names, true);
      std::printf("-- update %llu turn %u\n", (unsigned long long)n.updates, g.battle.turn);
      for (const std::string& line : f.format(std::span<const uint8_t>(g.buffer.data(), g.writer.pos)))
        std::printf("%s\n", line.c_str());
    }
    for (Player_& me : players) {
      copy.assign(g.buffer.begin(), g.buffer.begin() + g.writer.pos);
      copy.resize(me.view.apply(copy));
      std::vector<birch::Obs> obs = birch::split(copy);
      const auto t0 = std::chrono::steady_clock::now();
      me.plain.update(obs, me.history);
      const auto t1_ = std::chrono::steady_clock::now();
      me.tracker.update(obs, me.history, me.bk);
      const auto t2_ = std::chrono::steady_clock::now();
      n.bk_seconds += std::chrono::duration<double>(t1_ - t0).count();
      n.tracker_seconds += std::chrono::duration<double>(t2_ - t1_).count();
      me.history.push_back(std::move(obs));
      if (dumping) {
        for (const birch::SpeedOrder& e : me.tracker.last_orders)
          std::printf("   P%u's view: order kind %u, first P%u, at %zu\n", unsigned(me.p) + 1, unsigned(e.kind),
                      unsigned(e.first) + 1, e.at);
      }
      feed_fine(me, g, n);
      check_sound(me, start, *teams[1 - uint8_t(me.p)], game, g.battle.turn, n);
      if (!result.over()) me.tracker.request(birch::request_data(g.battle, me.p, result), me.bk);
    }
    if (result.over()) break;
    const uint8_t n1 = hoenn::choices(g.battle, Player::P1, result.p1(), o1);
    const uint8_t n2 = hoenn::choices(g.battle, Player::P2, result.p2(), o2);
    c1 = o1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    c2 = o2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
  }
  for (const Player_& me : players) {
    finish(me, start, *teams[1 - uint8_t(me.p)], n);
    for (size_t k = 0; k < 4; ++k) n.orders[k] += me.tracker.orders_fed[k];
    for (size_t k = 0; k < 3; ++k) n.hp_kinds[k] += me.tracker.hp_kinds_fed[k];
  }
  n.games++;
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 300;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;
  const std::string dir = argc > 3 ? argv[3] : std::string(getenv("HOME")) + "/hoenn/teams/ou";

  std::vector<std::string> files;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() == ".txt") files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  std::vector<hoenn::harness::Team> teams;
  const bool force_hp = getenv("FORCE_HP") && std::string(getenv("FORCE_HP")) != "0";
  std::mt19937_64 force_rng(0);
  const auto force = [&](hoenn::helpers::Pokemon& p) {
    using hoenn::Move;
    static constexpr Move FIXED[5] = {Move::SeismicToss, Move::NightShade, Move::DragonRage, Move::SonicBoom,
                                      Move::Endeavor};
    const auto at = [&](Move m) {
      for (int i = 0; i < 4; ++i)
        if (p.moves[i] == m) return i;
      return -1;
    };
    int s = at(Move::Substitute);
    if (s < 0) p.moves[s = 0] = Move::Substitute;
    const Move f = FIXED[force_rng() % 5];
    if (at(f) < 0) p.moves[s == 1 ? 2 : 1] = f;
  };
  for (const std::string& file : files) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    hoenn::RNG parse_rng{0};
    for (const auto& t : hoenn::showdown::parse_teams(ss.str(), parse_rng)) {
      if (!t.value) continue;
      hoenn::harness::Team team = t.value->pokemon;
      for (hoenn::helpers::Pokemon& p : team) {
        if (p.item == hoenn::Item::QuickClaw) p.item = hoenn::Item::None;
        if (force_hp) force(p);
      }
      teams.push_back(team);
    }
  }
  if (teams.empty()) {
    std::fprintf(stderr, "no teams in %s\n", dir.c_str());
    return 2;
  }

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t i = 0; i < games; i++) {
    const hoenn::harness::Team& t1 = teams[rng() % teams.size()];
    const hoenn::harness::Team& t2 = teams[rng() % teams.size()];
    play(t1, t2, rng() >> 1, i, rng, n);
  }

  std::printf("%llu games, %llu updates, %llu hits fed (%llu not matched to a roll, so not fed to FineStats), "
              "%llu failures\n",
              (unsigned long long)n.games, (unsigned long long)n.updates, (unsigned long long)n.fed,
              (unsigned long long)n.unmatched, (unsigned long long)n.failures);
  for (const auto& [kind, count] : n.failure_kinds) std::printf("  %8llu %s\n", (unsigned long long)count, kind.c_str());
  std::printf("orders fed: moves %llu, replacements %llu, residuals %llu, weather %llu\n",
              (unsigned long long)n.orders[0], (unsigned long long)n.orders[1], (unsigned long long)n.orders[2],
              (unsigned long long)n.orders[3]);
  std::printf("HP changes fed: Substitute %llu, fixed damage %llu, Endeavor %llu; max HP over %llu foe Pokémon "
              "with one: width %.1f%% of the species' range, %llu pinned to one value\n",
              (unsigned long long)n.hp_kinds[0], (unsigned long long)n.hp_kinds[1], (unsigned long long)n.hp_kinds[2],
              (unsigned long long)n.hp_mons, n.hp_mons ? 100 * n.hp_width / double(n.hp_mons) : 0.0,
              (unsigned long long)n.hp_pinned);
  std::printf("FineStats' true key missing the truth at the end (informational): %llu\n",
              (unsigned long long)n.fine_misses);
  const double per = 2.0 * double(n.updates); // two streams
  std::printf("per update and player: Bookkeeping %.2f us, tracker with Bookkeeping %.2f us\n",
              1e6 * n.bk_seconds / per, 1e6 * n.tracker_seconds / per);

  for (size_t i = 0; i < N_STATS; ++i) {
    const std::vector<Final>& f = n.finals[i];
    if (f.empty()) continue;
    std::printf("\n%s, %zu foe Pokémon (a game and view each) with %s fed (shares in %%):\n", STAT_NAMES[i],
                f.size(), STATS[i] == StatId::Spe ? "an order" : "a hit");
    std::printf("  %-9s %6s %8s %8s %8s %8s %8s %8s\n", "hits fed", "count", "true", "hull", "out", "n fine",
                "true", "fine");
    std::map<uint32_t, std::array<double, 7>> by_hits;
    for (const Final& x : f) {
      for (const uint32_t h : {0u, std::min<uint32_t>(x.hits, 6)}) {
        auto& b = by_hits[h];
        b[0] += x.width;
        b[1] += x.hull;
        b[2] += x.out;
        b[3]++;
        if (x.compared) {
          b[4]++;
          b[5] += x.width;
          b[6] += x.fine;
        }
      }
    }
    for (const auto& [h, b] : by_hits) {
      char label[16];
      std::snprintf(label, sizeof label, h == 0 ? "all" : h == 6 ? "6+" : "%u", h);
      const double m = std::max(b[4], 1.0);
      std::printf("  %-9s %6.0f %8.1f %8.1f %8.1f %8.0f %8.1f %8.1f\n", label, b[3], 100 * b[0] / b[3],
                  100 * b[1] / b[3], 100 * b[2] / b[3], b[4], 100 * b[5] / m, 100 * b[6] / m);
    }
  }
  const char* rule_names[2] = {"spent (every EV spent)", "max_ivs (every EV spent, every IV 30 or 31)"};
  for (size_t r = 0; r < 2; ++r) {
    const RuleCounts& rc = n.rules[r];
    std::printf("\nUnder %s, per foe Pokémon with evidence: %llu fit it; of those that break it, the truth kept "
                "%llu, ruled out unseen %llu, no world fitting %llu\n",
                rule_names[r], (unsigned long long)rc.fits, (unsigned long long)rc.broke_kept,
                (unsigned long long)rc.broke_unseen, (unsigned long long)rc.broke_detected);
    std::printf("  true key's width (%%), over those that fit, under none() -> the rule:");
    for (size_t i = 0; i < N_STATS; ++i) {
      if (rc.widths[i] == 0) continue;
      std::printf("  %s %.1f -> %.1f", STAT_NAMES[i], 100 * rc.none[i] / rc.widths[i], 100 * rc.ruled[i] / rc.widths[i]);
    }
    std::printf("\n");
  }
  return n.failures != 0;
}
