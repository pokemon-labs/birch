// Checks Bookkeeping (src/bookkeeping.hpp) against the true battle. Three
// Bookkeepings per game read the same updates as three streams: the
// omniscient log and each player's view (hoenn's view.hpp). After every
// update, each one's state is compared with the true Battle + Durations +
// Result on every field bookkeeping.hpp's header lists as tracked, the truth
// first put into the form that stream shows it:
//
//   - the other side's Pokémon, in a player's view, are numbered by first
//     appearance (View::numbers), and one not yet seen must be UNKNOWN;
//     party positions in the state (order, wisher, future_user,
//     lock_on_target) are mapped the same way, and of the order only the
//     active Pokémon's is checked (the bench's isn't public);
//   - the other side's HP, in a player's view, is percent/100;
//   - a status is its condition and Rest's flag, not the sleep counter;
//   - a move seen must be one of the true moves (Hidden Power untyped); a
//     move not yet seen is UNKNOWN_MOVE, which isn't checked: which moves
//     the log reveals isn't known here;
//   - a move seen has the true slot's PP, party and active: exactly in the
//     omniscient log; in a player's view only as a bound (bookkeeping's PP
//     at least the truth's), since the other side's Pressure has no public
//     line, nor has an ability Skill Swap or Transform gives. How often a
//     view's PP is off is printed, not counted as a mismatch;
//   - an item or ability known must be the true one: the item held now and
//     the active's ability (not None, another's), and in `sets` the
//     battle's starting ones, with the starting species, level, gender and
//     moves;
//   - Durations' sleep, Pokémon by Pokémon, only as a bound (bookkeeping's
//     count at most the truth's): bookkeeping steps it as if no Early Bird.
//     How often it's off is printed, not counted as a mismatch;
//   - each side's true team is at distance 0 from its `sets`
//     (determinizer.hpp), its seen Pokémon matched to their own sets;
//   - on a battle's last update, the end-of-turn timers aren't checked: a
//     battle that ends mid-residuals may leave them stepped early
//     (bookkeeping.hpp's header).
//
// Random self-play on truly random teams (src/random_team.hpp), random
// choices. A mismatch is counted per stream and field, with the first
// game, update and turn it happened on; set ONLY to a field's name to print
// the first few of its mismatches with both values, and DUMP to a game's
// number to print its omniscient log, update by update.
//
//   g++ -std=c++20 -O2 -I ~/hoenn/src -I src -I tests/cpp tests/cpp/check_bookkeeping.cpp
//   ./a.out [games [seed]]

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "bookkeeping.hpp"
#include "chance.hpp"
#include "determinizer.hpp"
#include "format.hpp"
#include "helpers.hpp"
#include "log.hpp"
#include "mechanics.hpp"
#include "obs.hpp"
#include "options.hpp"
#include "random_team.hpp"
#include "view.hpp"

namespace {

using Recorded = hoenn::Options<hoenn::protocol::FixedLog, hoenn::Chance<>, hoenn::NullCalc>;

constexpr const char* STREAMS[3] = {"omniscient", "p1", "p2"};

struct Counts {
  std::map<std::string, uint64_t> failures;
  std::map<std::string, std::string> first;
  uint64_t updates = 0, games = 0;
  // PP compared in the players' views, and how many were off.
  uint64_t view_pp = 0, view_pp_off = 0;
  // Sleep counts compared, and how many were off.
  uint64_t sleep = 0, sleep_off = 0;
  int printed = 0;
};

// Where one comparison is: the stream, the game, the update and its turn,
// whether it ended the battle, and the side (-1 for the battle's own fields).
struct Where {
  int stream;
  uint64_t game, update;
  uint16_t turn;
  bool last;
  int side = -1;
};

void fail(Counts& n, const Where& w, const std::string& field, long want, long got) {
  const std::string what =
      std::string(STREAMS[w.stream]) + " " + (w.side < 0 ? "" : w.side == 0 ? "p1." : "p2.") + field;
  if (n.failures[what]++ == 0) {
    n.first[what] = "game " + std::to_string(w.game) + " update " + std::to_string(w.update) + " turn " +
                    std::to_string(w.turn);
  }
  static const char* only = getenv("ONLY");
  if (only && field.find(only) != std::string::npos && n.printed < 12) {
    n.printed++;
    std::printf("FAIL %s (game %llu, update %llu, turn %u): truth %ld, bookkeeping %ld\n", what.c_str(),
                (unsigned long long)w.game, (unsigned long long)w.update, w.turn, want, got);
  }
}

#define CHECK(field, want, got)                                                                    \
  do {                                                                                             \
    const long w_ = long(want), g_ = long(got);                                                    \
    if (w_ != g_) fail(n, where, field, w_, g_);                                                   \
  } while (0)

// A field Bookkeeping::end_of_turn steps.
#define TIMER(field, want, got)                                                                    \
  do {                                                                                             \
    if (!where.last) CHECK(field, want, got);                                                      \
  } while (0)

// How stream `stream` numbers side s's party positions: the omniscient log
// and a player's own side by party position, the other side by first
// appearance.
struct Numbering {
  int stream;
  const hoenn::protocol::View* views;

  bool exact(size_t s) const { return stream == 0 || size_t(stream - 1) == s; }
  // Party position `pos` (1-6, or 0) of side s as the stream numbers it; 0
  // if not yet seen.
  uint8_t operator()(size_t s, uint8_t pos) const {
    if (pos == 0 || exact(s)) return pos;
    return views[stream - 1].numbers[pos - 1];
  }
};

hoenn::Move untyped(hoenn::Move m) { return is_hidden_power(m) ? hoenn::Move::HiddenPower : m; }

hoenn::Status shown(hoenn::Status s) { return birch::bookkeeping::status(s.bits, s.self_inflicted()); }

// Every move bookkeeping has seen is one of the true moves, once each. With
// `pp` (a field name), its PP is the true slot's: exactly in the omniscient
// log, at least it in a player's view.
void moves(const hoenn::MoveSlot (&truth)[4], const hoenn::MoveSlot (&seen)[4], const std::string& field, Counts& n,
           const Where& where, const char* pp = nullptr) {
  for (size_t k = 0; k < 4; ++k) {
    const hoenn::Move m = seen[k].id;
    if (m == birch::Bookkeeping::UNKNOWN_MOVE) continue;
    const hoenn::MoveSlot* found = nullptr;
    for (const hoenn::MoveSlot& t : truth) {
      if (untyped(t.id) == m) found = &t;
    }
    for (size_t j = 0; j < k; ++j) {
      if (seen[j].id == m) found = nullptr;
    }
    if (!found) {
      fail(n, where, field, -1, long(m));
    } else if (pp) {
      const bool off = seen[k].pp != found->pp;
      if (where.stream != 0) {
        n.view_pp++;
        n.view_pp_off += off;
      }
      if (where.stream == 0 ? off : seen[k].pp < found->pp) fail(n, where, pp, found->pp, seen[k].pp);
    }
  }
}

void compare_volatiles(const hoenn::Volatiles& t, const hoenn::Volatiles& b, uint8_t lock_on_target, Counts& n,
                       const Where& where) {
#define V(f) CHECK("volatiles." #f, t.f, b.f)
  CHECK("volatiles.disabled_move", untyped(t.disabled_move), b.disabled_move);
  CHECK("volatiles.wrapped_move", untyped(t.wrapped_move), b.wrapped_move);
  TIMER("volatiles.lock_on_target", lock_on_target, b.lock_on_target);
#define T(f) TIMER("volatiles." #f, t.f, b.f)
  T(taunt); T(yawn); T(lock_on); T(stall); T(protect_uses);
#undef T
  V(perish_song); V(first_turn);
  V(status_counter); V(stockpile); V(infatuated); V(focus_energy); V(transformed); V(substitute);
  V(escape_prevention); V(nightmare); V(cursed); V(foresight); V(defense_curl); V(torment);
  V(leech_seed); V(minimized); V(charged_up); V(rooted); V(imprisoned_others); V(mud_sport);
  V(water_sport); V(flash_fire);
#undef V
}

// `start` is the battle before its first update.
void compare_side(const hoenn::Battle& truth, const hoenn::Battle& start, const hoenn::Durations& durations,
                  const birch::Bookkeeping& bk, size_t s, const Numbering& number, Counts& n, Where where) {
  where.side = int(s);
  const hoenn::Side& ts = truth.sides[s];
  const hoenn::Side& bs = bk.battle.sides[s];
  const bool exact = number.exact(s);

  // The party, at the positions the stream gives it.
  bool seen[6] = {};
  for (uint8_t i = 0; i < 6; ++i) {
    const hoenn::Pokemon& t = ts.pokemon[i];
    const uint8_t at = number(s, uint8_t(i + 1));
    if (t.species == hoenn::Species::None) {
      CHECK("pokemon.species", hoenn::Species::None, bs.pokemon[i].species);
      continue;
    }
    if (at == 0) continue;
    seen[at - 1] = true;
    const hoenn::Pokemon& b = bs.pokemon[at - 1];
    if (b.species == birch::Bookkeeping::UNKNOWN) {
      // Numbered by first appearance but not seen by bookkeeping; by party
      // position, it may just not have appeared yet.
      if (!exact) fail(n, where, "pokemon.unseen", long(t.species), long(b.species));
      continue;
    }
    CHECK("pokemon.species", t.species, b.species);
    CHECK("pokemon.level", t.level, b.level);
    CHECK("pokemon.types[0]", t.types[0], b.types[0]);
    CHECK("pokemon.types[1]", t.types[1], b.types[1]);
    CHECK("pokemon.gender", t.personality.gender(), b.personality.gender());
    CHECK("pokemon.hp", exact ? t.hp : hoenn::protocol::hp_percent(t.hp, t.stats.hp), b.hp);
    CHECK("pokemon.stats.hp", exact ? t.stats.hp : 100, b.stats.hp);
    CHECK("pokemon.status", shown(t.status).bits, b.status.bits);
    moves(t.moves, b.moves, "pokemon.moves", n, where, "pokemon.pp");
    if (b.item != birch::Bookkeeping::UNKNOWN_ITEM) CHECK("pokemon.item", t.item, b.item);

    const hoenn::Pokemon& t0 = start.sides[s].pokemon[i];
    const birch::KnownSet& k = bk.sets[s][at - 1];
    CHECK("sets.species", t0.species, k.species.raw);
    CHECK("sets.level", t0.level, k.level);
    CHECK("sets.gender", t0.personality.gender(), k.gender.raw);
    hoenn::MoveSlot seen_moves[4];
    for (size_t j = 0; j < 4; ++j) seen_moves[j].id = k.moves[j].raw;
    moves(t0.moves, seen_moves, "sets.moves", n, where);
    if (k.item.known()) CHECK("sets.item", t0.item, k.item.raw);
    if (k.ability.known()) CHECK("sets.ability", t0.ability, k.ability.raw);
  }
  for (uint8_t j = 0; j < 6; ++j) {
    const hoenn::Species b = bs.pokemon[j].species;
    if (!seen[j] && b != birch::Bookkeeping::UNKNOWN && b != hoenn::Species::None) {
      fail(n, where, "pokemon.unseen", long(birch::Bookkeeping::UNKNOWN), long(b));
    }
  }
  // Numbered by appearance, only the active Pokémon's SLOT is public: the
  // log names Pokémon, not SLOTs, so the bench's order can't be followed.
  for (uint8_t k = 0; k < (exact ? 6 : 1); ++k) {
    if (ts.pokemon[ts.order[k] - 1].species == hoenn::Species::None) continue;
    const uint8_t want = number(s, ts.order[k]);
    if (want == 0) {
      if (bs.pokemon[bs.order[k] - 1].species != birch::Bookkeeping::UNKNOWN) {
        fail(n, where, "order", 0, bs.order[k]);
      }
    } else {
      CHECK("order", want, bs.order[k]);
    }
  }

  // The active Pokémon.
  const hoenn::ActivePokemon& ta = ts.active;
  const hoenn::ActivePokemon& ba = bs.active;
  CHECK("active.species", ta.species, ba.species);
  if (ta.species != hoenn::Species::None) {
    CHECK("active.types[0]", ta.types[0], ba.types[0]);
    CHECK("active.types[1]", ta.types[1], ba.types[1]);
    const hoenn::Boosts& x = ta.boosts;
    const hoenn::Boosts& y = ba.boosts;
    CHECK("active.boosts.atk", x.atk, y.atk);
    CHECK("active.boosts.def", x.def, y.def);
    CHECK("active.boosts.spe", x.spe, y.spe);
    CHECK("active.boosts.spa", x.spa, y.spa);
    CHECK("active.boosts.spd", x.spd, y.spd);
    CHECK("active.boosts.acc", x.acc, y.acc);
    CHECK("active.boosts.eva", x.eva, y.eva);
    moves(ta.moves, ba.moves, "active.moves", n, where, "active.pp");
    if (ba.ability != birch::Bookkeeping::UNKNOWN_ABILITY && ba.ability != hoenn::Ability::None) {
      CHECK("active.ability", ta.ability, ba.ability);
    }
    const size_t foe = 1 - s;
    compare_volatiles(ta.volatiles, ba.volatiles, number(foe, ta.volatiles.lock_on_target), n, where);
  }

  // The side's conditions; the future attacker is on the other side.
  const hoenn::SideConditions& x = ts.conditions;
  const hoenn::SideConditions& y = bs.conditions;
  CHECK("conditions.spikes", x.spikes, y.spikes);
  TIMER("conditions.reflect", x.reflect, y.reflect);
  TIMER("conditions.light_screen", x.light_screen, y.light_screen);
  TIMER("conditions.safeguard", x.safeguard, y.safeguard);
  TIMER("conditions.mist", x.mist, y.mist);
  TIMER("conditions.wish", x.wish, y.wish);
  TIMER("conditions.wisher", number(s, x.wisher), y.wisher);
  TIMER("conditions.future_sight", x.future_sight, y.future_sight);
  TIMER("conditions.future_user", number(1 - s, x.future_user), y.future_user);
  TIMER("future_sight_move", ts.future_sight_move, bs.future_sight_move);
  CHECK("recycle_item", ts.recycle_item, bs.recycle_item);

  const hoenn::Durations::Side& td = durations.get(hoenn::Player(s));
  const hoenn::Durations::Side& bd = bk.durations.get(hoenn::Player(s));
  // Sleep by SLOT: each side's own order, matched by Pokémon.
  for (uint8_t k = 0; k < 6; ++k) {
    if (ts.pokemon[ts.order[k] - 1].species == hoenn::Species::None) continue;
    const uint8_t at = number(s, ts.order[k]);
    if (at == 0) continue;
    uint8_t j = 0;
    while (j < 6 && bs.order[j] != at) ++j;
    if (j == 6) continue;
    n.sleep++;
    n.sleep_off += bd.sleep[j] != td.sleep[k];
    if (bd.sleep[j] > td.sleep[k]) fail(n, where, "durations.sleep", td.sleep[k], bd.sleep[j]);
  }
  CHECK("durations.confusion", td.confusion, bd.confusion);
  TIMER("durations.disable", td.disable, bd.disable);
  TIMER("durations.encore", td.encore, bd.encore);
  CHECK("durations.binding", td.binding, bd.binding);
  TIMER("durations.attacking", td.attacking, bd.attacking);
}

void compare(const hoenn::Battle& truth, const hoenn::Battle& start, const hoenn::Durations& durations, const hoenn::Result& result,
             const birch::Bookkeeping& bk, const Numbering& number, Counts& n, const Where& where) {
  CHECK("turn", truth.turn, bk.battle.turn);
  TIMER("field.weather", truth.field.weather, bk.battle.field.weather);
  TIMER("field.weather_turns", truth.field.weather_turns, bk.battle.field.weather_turns);
  CHECK("field.permanent", truth.field.permanent, bk.battle.field.permanent);
  CHECK("result.type", result.type(), bk.result.type());
  CHECK("result.p1", result.p1(), bk.result.p1());
  CHECK("result.p2", result.p2(), bk.result.p2());
  for (size_t s = 0; s < 2; ++s) compare_side(truth, start, durations, bk, s, number, n, where);
}

void play(const hoenn::Team& t1, const hoenn::Team& t2, uint64_t seed, uint64_t game, std::mt19937_64& rng, Counts& n) {
  hoenn::Battle battle = *hoenn::helpers::init_battle(seed, t1, t2);
  const hoenn::Battle start = battle;
  std::vector<uint8_t> buffer(hoenn::protocol::MAX_LOG_SIZE), copy;
  hoenn::protocol::Writer writer{buffer.data(), buffer.size(), 0};
  Recorded o{hoenn::protocol::fixed_log(writer), {}, {}};
  const std::array<uint8_t, 2> teamsize{uint8_t(t1.size()), uint8_t(t2.size())};
  birch::Bookkeeping bk[3] = {birch::Bookkeeping(teamsize), birch::Bookkeeping(teamsize),
                              birch::Bookkeeping(teamsize)};
  std::vector<std::vector<birch::Obs>> history[3];
  hoenn::protocol::View views[2] = {{hoenn::Player::P1}, {hoenn::Player::P2}};

  hoenn::Choice c1 = hoenn::Choice::pass(), c2 = hoenn::Choice::pass();
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> o1{}, o2{};
  for (uint64_t u = 0;; ++u) {
    writer.reset();
    const hoenn::Result result = update(battle, c1, c2, o);
    const std::span<const uint8_t> bytes(buffer.data(), writer.pos);
    n.updates++;
    static const char* dump = getenv("DUMP");
    if (dump && std::strtoull(dump, nullptr, 10) == game) {
      static const hoenn::format::Names names;
      hoenn::format::Formatter f(names, true);
      std::printf("-- update %llu\n", (unsigned long long)u);
      for (const std::string& line : f.format(bytes)) std::printf("%s\n", line.c_str());
    }
    for (int stream = 0; stream < 3; ++stream) {
      copy.assign(bytes.begin(), bytes.end());
      if (stream != 0) copy.resize(views[stream - 1].apply(copy));
      std::vector<birch::Obs> obs = birch::split(copy);
      bk[stream].update(obs, history[stream]);
      history[stream].push_back(std::move(obs));
      const Where where{stream, game, u, battle.turn, result.over()};
      const Numbering number{stream, views};
      compare(battle, start, o.chance.durations, result, bk[stream], number, n, where);
      for (size_t s = 0; s < 2; ++s) {
        const hoenn::Team& team = s == 0 ? t1 : t2;
        const birch::Match match = birch::match(team, bk[stream].sets[s], teamsize[s]);
        CHECK("determinizer.distance", 0, match.distance);
        for (uint8_t i = 0; i < team.size(); ++i) {
          const uint8_t at = number(s, uint8_t(i + 1));
          if (at != 0 && bk[stream].sets[s][at - 1].species.known()) {
            CHECK("determinizer.set", team[match.set[at - 1]].species, team[i].species);
          }
        }
      }
    }
    if (result.over()) break;
    const uint8_t n1 = hoenn::choices(battle, hoenn::Player::P1, result.p1(), o1);
    const uint8_t n2 = choices(battle, hoenn::Player::P2, result.p2(), o2);
    c1 = o1[std::uniform_int_distribution<uint8_t>(0, n1 - 1)(rng)];
    c2 = o2[std::uniform_int_distribution<uint8_t>(0, n2 - 1)(rng)];
  }
  n.games++;
}

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t g = 0; g < games; g++) {
    const hoenn::Team t1 = hoenn::random_team(rng);
    const hoenn::Team t2 = hoenn::random_team(rng);
    play(t1, t2, rng(), g, rng, n);
  }
  std::printf("%llu games, %llu updates (three streams each)\n", (unsigned long long)n.games,
              (unsigned long long)n.updates);
  std::printf("PP in the players' views: %llu of %llu off\n", (unsigned long long)n.view_pp_off,
              (unsigned long long)n.view_pp);
  std::printf("Sleep counts: %llu of %llu off\n", (unsigned long long)n.sleep_off,
              (unsigned long long)n.sleep);
  uint64_t total = 0;
  for (const auto& [what, count] : n.failures) {
    std::printf("  %-36s %10llu  first: %s\n", what.c_str(), (unsigned long long)count, n.first[what].c_str());
    total += count;
  }
  std::printf("%llu mismatches\n", (unsigned long long)total);
  return total != 0;
}
