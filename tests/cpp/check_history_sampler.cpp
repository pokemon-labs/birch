// Checks src/history_sampler.hpp on self-play: pool teams, uniform Showdown
// choices (BattleData with `track`, as training plays), and at every decision
// of each player, a Sampler on that player's Bookkeeping:
//
// - root_request against the true battle's Request: searchable decisions must
//   read the true phase and `next` ("root phase differs" must be 0), and the
//   rest are counted;
// - truth: the foe's true team is among the pool teams that fit (a miss is a
//   bookkeeping mismatch showing through);
// - with the foe's true Pokémon, the rebuilt history against the foe's real
//   one (BattleData's chunks and requests): the same summaries, the same
//   tokens, the same requests (our HP exactly, the foe's own as the same
//   percent, its max HP exactly). Counted, not 0: what the log can't say;
// - consistency, which must be 0: the world's foe HP is the last its lines
//   showed;
// - own_from_request against the true side (Pokémon, order, active);
// - our side as the foe sees it (the joint search's): with our true Pokémon,
//   own_side gives our real side back;
// - DRAWS pool guesses: the world is valid, gives us the real request's legal
//   choices, and plays out under random choices without an engine error.
//
//   check_history_sampler [GAMES] [SEED] [POOL] [DRAWS] [EVERY] [half]
// EVERY: check one decision in EVERY (default 1). `half`: the sampler's pool
// is POOL's first half and the games' teams come from its second (foes
// outside the pool, for the fallbacks). The `must be 0` lines fail the run.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "battle_data.hpp"
#include "env.hpp"
#include "history_sampler.hpp"

using namespace birch;
using hoenn::Player;
using hoenn::protocol::ArgType;

namespace {

std::map<std::string, size_t> counts;
void count(const std::string& what, size_t n = 1) { counts[what] += n; }
bool debug() { return std::getenv("DEBUG") != nullptr; }

uint8_t side_of(int16_t ident) { return ident ? uint8_t((ident - 1) >> 3) : 2; }

bool has_health(int16_t kind) {
  const ArgType t = ArgType(kind);
  return t == ArgType::Switch || t == ArgType::Drag || t == ArgType::Damage || t == ArgType::Heal || t == ArgType::SetHP;
}

uint16_t pct(int hp, int max) {
  if (hp > max || max == 0) {
    count("hp above max (must be 0)");
    if (debug() && counts["printed above"]++ < 8) std::printf("hp %d / %d\n", hp, max);
    return 0;
  }
  return hoenn::protocol::hp_percent(uint16_t(hp), uint16_t(max));
}

void compare(const Summaries& s, const std::vector<Token>& tokens, const std::vector<uint32_t>& ends,
             const std::vector<RequestData>& requests) {
  if (s.ends.size() != ends.size()) {
    count("summaries differ");
    if (debug() && counts["printed summaries"]++ < 6) {
      std::printf("summaries rebuilt %zu real %zu; kinds rebuilt:", s.ends.size(), ends.size());
      for (size_t i = s.requests.size() > 6 ? s.requests.size() - 6 : 0; i < s.requests.size(); i++) std::printf(" %u/%d", s.ends[i], int(s.requests[i].kind));
      std::printf(" real:");
      for (size_t i = requests.size() > 6 ? requests.size() - 6 : 0; i < requests.size(); i++) std::printf(" %u/%d%s", ends[i], int(requests[i].kind), requests[i].update ? "u" : "");
      std::printf("\n");
    }
    return;
  }
  count("summaries", ends.size());
  // the newest summary only: the earlier ones were checked at their own
  // decisions
  for (size_t i = ends.empty() ? 0 : ends.size() - 1; i < ends.size(); i++) {
    const uint32_t a = i ? s.ends[i - 1] : 0, b = i ? ends[i - 1] : 0;
    if (s.ends[i] - a != ends[i] - b) {
      count("summary lengths differ");
      if (debug() && counts["printed lengths"]++ < 6) {
        std::printf("lengths rebuilt %u real %u\n  rebuilt kinds:", s.ends[i] - a, ends[i] - b);
        for (uint32_t j = a; j < s.ends[i]; j++) std::printf(" %d", s.tokens[j].c[KIND]);
        std::printf("\n  real kinds:");
        for (uint32_t j = b; j < ends[i]; j++) std::printf(" %d", tokens[j].c[KIND]);
        std::printf("\n");
      }
    } else {
      for (uint32_t j = 0; j < ends[i] - b; j++) {
        const Token& x = s.tokens[a + j];
        const Token& y = tokens[b + j];
        count("tokens");
        bool same = true;
        for (Column c : {KIND, SUB, MOVE, MOVE2, SPECIES, STATUS}) same &= x.c[c] == y.c[c];
        // Wish's wisher is a party position, and the numbering differs.
        same &= ArgType(y.c[KIND]) == ArgType::Heal || x.c[NUM] == y.c[NUM];
        same &= side_of(x.c[ACTOR]) == side_of(y.c[ACTOR]) && side_of(x.c[OTHER]) == side_of(y.c[OTHER]);
        if (!same) {
          count("token fields differ");
          if (debug() && counts["printed fields"]++ < 8) {
            std::printf("token kind %d:", y.c[KIND]);
            for (int c = 0; c < int(COLUMNS); c++) {
              if (x.c[c] != y.c[c]) std::printf(" col %d %d/%d", c, x.c[c], y.c[c]);
            }
            std::printf("\n");
          }
        }
        if (!has_health(y.c[KIND])) continue;
        if (side_of(y.c[ACTOR]) == 1) {
          if (x.c[HP] != y.c[HP] || x.c[MAX_HP] != y.c[MAX_HP]) count("other side's hp differs");
        } else {
          if (x.c[MAX_HP] != y.c[MAX_HP]) count("own max hp differs");
          if (pct(x.c[HP], x.c[MAX_HP]) != pct(y.c[HP], y.c[MAX_HP])) count("own hp percent differs");
        }
      }
    }
    const RequestData& x = s.requests[i];
    const RequestData& y = requests[i];
    count("requests");
    if (x.kind != y.kind || x.size != y.size) {
      count("request kind/size differs");
      continue;
    }
    for (uint8_t j = 0; j < y.size; j++) {
      const RequestData::Pokemon& q = y.side[j];
      const RequestData::Pokemon* p = nullptr;
      for (uint8_t k = 0; k < x.size; k++) {
        if (x.side[k].species == q.species) p = &x.side[k];
      }
      if (!p) {
        count("request species differ");
        continue;
      }
      if (p->level != q.level || p->max_hp != q.max_hp) count("request level/max hp differs");
      if (pct(p->hp, p->max_hp) != pct(q.hp, q.max_hp)) count("request hp percent differs");
      if (p->status.bits != q.status.bits) count("request status differs");
      if (p->active != q.active) count("request active differs");
      std::vector<hoenn::Move> m1(p->moves, p->moves + 4), m2(q.moves, q.moves + 4);
      std::sort(m1.begin(), m1.end());
      std::sort(m2.begin(), m2.end());
      if (m1 != m2) count("request moves differ");
    }
    if (y.kind == RequestData::Move_) {
      if (x.active.locked != y.active.locked) {
        count("request locked differs");
        if (debug() && counts["printed locked"]++ < 10) {
          std::printf("locked rebuilt %d move %d recharge %d, real %d move %d recharge %d\n", x.active.locked, int(x.active.moves[0].id),
                      x.active.recharge, y.active.locked, int(y.active.moves[0].id), y.active.recharge);
        }
      }
      if (x.active.trapped != y.active.trapped) count("request trapped differs");
      std::array<hoenn::Choice, hoenn::MAX_CHOICES> o1, o2;
      if (!x.active.locked && !y.active.locked) {
        std::vector<std::pair<int, int>> p1, p2;
        for (uint8_t k = 0; k < 4; k++) {
          p1.emplace_back(int(x.active.moves[k].id), x.active.moves[k].pp);
          p2.emplace_back(int(y.active.moves[k].id), y.active.moves[k].pp);
        }
        std::sort(p1.begin(), p1.end());
        std::sort(p2.begin(), p2.end());
        if (p1 != p2) count("request active moves/pp differ");
      }
      if (choices(x, o1) != choices(y, o2)) count("request choice count differs");
    }
  }
}

void same_side(const hoenn::Side& a, const hoenn::Side& b, const std::string& what) {
  count(what + ": sides");
  bool same = std::memcmp(a.order, b.order, sizeof(a.order)) == 0;
  if (!same) count(what + ": order differs");
  for (uint8_t k = 0; k < 6; k++) {
    const hoenn::Pokemon &x = a.pokemon[k], &y = b.pokemon[k];
    if (x.species != y.species) count(what + ": species differs");
    if (x.hp != y.hp || x.stats.hp != y.stats.hp) count(what + ": hp differs");
    if (x.item != y.item) count(what + ": item differs");
    if (x.ability != y.ability) count(what + ": ability differs");
    if (std::memcmp(&x.stats, &y.stats, sizeof(x.stats))) count(what + ": stats differ");
    for (uint8_t i = 0; i < 4; i++) {
      if (x.moves[i].id != y.moves[i].id) count(what + ": moves differ");
      else if (x.moves[i].pp != y.moves[i].pp && k + 1 != a.order[0]) {
        count(what + ": pp differs");
        if (debug() && counts["printed pp"]++ < 6) {
          std::printf("%s pp slot %d order0 %d move %d: %d true %d\n", what.c_str(), k, a.order[0], int(x.moves[i].id), x.moves[i].pp, y.moves[i].pp);
        }
      }
    }
  }
  for (uint8_t i = 0; i < 4; i++) {
    if (a.active.moves[i].id != b.active.moves[i].id) count(what + ": active moves differ");
  }
}

template <class RNG> void play_out(const Sample& s, Player us, const BattleData& bd, hoenn::Result r, RNG& rng) {
  hoenn::Battle b = s.battle;
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> out{}, real{};
  const uint8_t n = hoenn::choices(b, us, r.request(us), out);
  const uint8_t m = hoenn::choices(bd.battle, us, bd.result.request(us), real);
  std::vector<uint8_t> mine, truth;
  for (uint8_t i = 0; i < n; i++) mine.push_back(out[i].bits);
  for (uint8_t i = 0; i < m; i++) truth.push_back(real[i].bits);
  std::sort(mine.begin(), mine.end());
  std::sort(truth.begin(), truth.end());
  if (mine != truth) count("draw: our choices differ");

  hoenn::Result now = r;
  for (int t = 0; t < 200; t++) {
    hoenn::Choice c[2];
    for (Player p : {Player::P1, Player::P2}) {
      const uint8_t k = hoenn::choices(b, p, now.request(p), out);
      c[size_t(p)] = k ? out[rng() % k] : hoenn::Choice::pass();
    }
    hoenn::Options<hoenn::protocol::NullLog, hoenn::NullChance, hoenn::NullCalc> options{};
    now = hoenn::update(b, c[0], c[1], options);
    if (now.type() == hoenn::Result::Error) {
      count("draw: engine error (must be 0)");
      return;
    }
    if (now.over()) return;
  }
}

} // namespace

int main(int argc, char** argv) {
  const size_t games = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 200;
  std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  const std::string path = argc > 3 ? argv[3] : "teams/ladder/hank.txt";
  const size_t draws = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 2;
  const size_t every = argc > 5 ? std::max<size_t>(1, std::strtoul(argv[5], nullptr, 10)) : 1;
  const std::string mode = argc > 6 ? argv[6] : "";
  size_t errors = 0;
  std::vector<hoenn::Team> all = load_teams({path}, errors);
  std::vector<hoenn::Team> game_teams = all;
  if (mode == "half") {
    game_teams.assign(all.begin() + long(all.size() / 2), all.end());
    all.resize(all.size() / 2);
  }
  const bool outside = !mode.empty();
  const Pool pool(all);
  std::printf("pool %zu teams, %zu distinct sets (%zu load errors)\n", pool.teams.size(), pool.sets.size(), errors);

  size_t decision = 0;
  for (size_t g = 0; g < games; g++) {
    const uint32_t ti[2] = {uint32_t(rng() % game_teams.size()), uint32_t(rng() % game_teams.size())};
    BattleData bd;
    bd.track = true;
    bd.keep_after = true;
    bd.reset(*hoenn::helpers::init_battle(rng(), game_teams[ti[0]], game_teams[ti[1]]));
    const hoenn::Battle start = bd.battle;
    std::vector<Token> tokens[2];
    std::vector<uint32_t> ends[2];
    std::vector<RequestData> requests[2];
    for (int step = 0; step < 2000 && !bd.over(); step++) {
      for (Player p : {Player::P1, Player::P2}) {
        const size_t i = size_t(p);
        // A re-ask after a hidden-illegal pick shows in no log.
        if (!bd.needs_choice(p) || bd.request[i].update) continue;
        tokens[i].insert(tokens[i].end(), bd.chunk[i].begin(), bd.chunk[i].end());
        bd.chunk[i].clear();
        ends[i].push_back(uint32_t(tokens[i].size()));
        requests[i].push_back(bd.request[i]);
      }
      for (Player p : {Player::P1, Player::P2}) {
        const size_t i = size_t(p);
        if (!bd.needs_choice(p) || bd.request[i].update || decision++ % every) continue;
        const Player foe = hoenn::foe(p);
        const Bookkeeping& now = bd.bk[i];
        const auto& updates = bd.history[i];
        const auto& after = bd.after[i];
        count("decisions");
        if (now.result.p1() != bd.result.p1() || now.result.p2() != bd.result.p2()) count("result differs");

        const std::optional<hoenn::Request> rq = root_request(now, updates, after);
        const hoenn::Request& truth_rq = bd.battle.request;
        count(std::string("phase ") + std::to_string(int(truth_rq.phase)) + (rq ? " searched" : " not searched"));
        if (rq && (rq->phase != truth_rq.phase || rq->next != truth_rq.next)) {
          count("root phase differs (must be 0)");
          if (debug()) {
            std::printf("phase: read %d/%d, true %d/%d, turn %d\n", int(rq->phase), rq->next, int(truth_rq.phase),
                        truth_rq.next, bd.battle.turn);
          }
        }
        if (!rq) continue;

        Sampler sampler(pool, now, foe);
        if (!outside) {
          if (!sampler.matches(ti[size_t(foe)])) count("true team not among the matches");
        }
        count("matching teams", sampler.matches());

        // The foe's true Pokémon, by bookkeeping's numbering.
        const hoenn::Side& own = bd.battle.side(p);
        const Guess truth = true_guess(now, foe, start.side(foe));
        const Sample s = sampler.sample(truth, updates, after, own, *rq, rng());
        if (!s.valid) {
          count("truth world not valid");
          if (debug() && counts["printed invalid"]++ < 6) {
            const hoenn::Battle& w = s.battle;
            std::printf("INVALID sides %d %d field %d request %d; active %d %d pokemon", w.sides[0].valid(), w.sides[1].valid(), w.field.valid(), w.request.valid(), w.side(foe).active.valid(), w.side(p).active.valid());
            for (const hoenn::Pokemon& q : w.side(foe).pokemon) std::printf(" %d", q.valid());
            std::printf(" vol %d kind %d lock %d status %d counter %d\n", w.side(foe).active.volatiles.valid(), int(w.side(foe).active.volatiles.kind), w.side(foe).active.volatiles.lock, w.side(foe).get(1).status.bits, w.side(foe).active.volatiles.status_counter);
          }
        }
        compare(s, tokens[size_t(foe)], ends[size_t(foe)], requests[size_t(foe)]);

        // The world's foe HP, against the true percent.
        for (const hoenn::Pokemon& q : s.battle.side(foe).pokemon) {
          if (q.species == hoenn::Species::None) continue;
          for (const hoenn::Pokemon& y : bd.battle.side(foe).pokemon) {
            if (y.species != q.species) continue;
            if (pct(q.hp, q.stats.hp) != pct(y.hp, y.stats.hp)) {
              count("world foe hp percent differs (must be 0)");
            }
          }
        }

        // Our side from the request.
        std::array<uint8_t, 6> party{};
        for (uint8_t k = 0; k < 6; k++) party[k] = uint8_t(own.order[k] - 1);
        std::array<std::array<hoenn::Move, 4>, 6> base{};
        for (uint8_t k = 0; k < 6; k++) {
          for (uint8_t m = 0; m < 4; m++) base[k][m] = start.side(p).pokemon[k].moves[m].id;
        }
        same_side(own_from_request(bd.request[i], party, base, now, p, updates), own, "request");

        // Our side as the foe has seen it.
        Sampler ours(pool, s.foe, p);
        if (!outside && !ours.matches(ti[i])) count("own: true team not among the matches");
        same_side(ours.own_side(own, true_guess(s.foe, p, own, true)), own, "own");

        for (size_t d = 0; d < draws; d++) {
          const Guess guess = sampler.guess(rng);
          count(guess.source == Guess::FromTeam ? "draw: from a team"
                : guess.source == Guess::FromSets ? "draw: from sets"
                                                  : "draw: fallback");
          const Sample w = sampler.sample(guess, updates, after, own, *rq, rng());
          if (!w.valid) {
            count("draw: world not valid (must be 0)");
            continue;
          }
          play_out(w, p, bd, now.result, rng);
        }
      }
      for (Player p : {Player::P1, Player::P2}) {
        if (!bd.needs_choice(p)) continue;
        std::array<hoenn::Choice, hoenn::MAX_CHOICES> o;
        const uint8_t n = choices(bd.request[size_t(p)], o);
        // one update per step, so each is recorded above
        const auto r = bd.choose(p, o[rng() % n]);
        if (r != BattleData::Held && r != BattleData::Error) break;
      }
    }
  }
  int failed = 0;
  for (const auto& [what, n] : counts) {
    std::printf("%-48s %zu\n", what.c_str(), n);
    failed |= what.find("must be 0") != std::string::npos && n != 0;
  }
  return failed;
}
