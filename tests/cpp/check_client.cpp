// Checks src/client.hpp against training's input: each player's Client,
// fed what Showdown would send it, must give the network the same tokens,
// request fields, choices and bookkeeping state BattleData (and so the env)
// gives that player.
//
// Per update, each player's message is its view (hoenn's View) printed by
// the Formatter's Stream::View with the other side numbered as the view
// numbers it, wrapped as Showdown's room sends it: the room's header lines
// before the first update, a blank line and a timestamp, `upkeep` before
// `turn`, a chat line now and then. Then each player's request, written as
// Showdown's JSON (sim/side.ts getRequestData, sim/pokemon.ts
// getMoveRequestData). A hidden-illegal choice gets an `error` line and the
// `update` request. Choices are uniform over the request's, hidden-illegal
// ones included; a battle stops at turn 300.
//
// The JSON writer is this file's reading of Showdown, so the reader is
// checked against it here and against Showdown itself only on a server
// (python/play/showdown.py).
//
// At each decision the search's inputs too (history_sampler.hpp): the Client
// reads the same root_request as BattleData's history, and own_from_request
// gives our true side (species, HP, item, ability, stats, order, moves but a
// Sketcher's), and a world from it is valid.
//
// Usage: check_client [GAMES] [SEED]

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "client.hpp"
#include "data/display.hpp"
#include "format.hpp"
#include "helpers.hpp"
#include "history_sampler.hpp"
#include "random_team.hpp"
#include "view.hpp"

using birch::BattleData;
using birch::Client;
using birch::RequestData;

namespace {

std::string id_of(hoenn::Item item) {
  if (item == hoenn::Item::None) return "";
  for (const hoenn::names::ItemName& n : hoenn::names::ITEM_IDS) {
    if (n.item == item) return std::string(n.id);
  }
  return "";
}

std::string quote(std::string_view s) {
  std::string out = "\"";
  for (const char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string status_text(hoenn::Status s) {
  if (s.asleep()) return " slp";
  if (s.badly_poisoned()) return " tox";
  if (s.poisoned()) return " psn";
  if (s.burned()) return " brn";
  if (s.frozen()) return " frz";
  if (s.paralyzed()) return " par";
  return "";
}

// A move's ID in an active entry (Hidden Power untyped, as moveSlot.id) or
// in side.pokemon (typed, and Return and Frustration with their power).
std::string move_text(hoenn::Move m, uint8_t power, bool side) {
  if (is_hidden_power(m) && !side) return "hiddenpower";
  std::string s(hoenn::names::MOVE_IDS[uint16_t(m)]);
  if (side && power) s += std::to_string(power);
  return s;
}

// `r` as Showdown's JSON for `player`, whose Pokémon in slot s are named by
// `names` at party position side.order[s - 1].
std::string to_json(const RequestData& r, const hoenn::Side& side, const hoenn::format::Names& names,
                    hoenn::Player player) {
  std::string j = "{";
  if (r.kind == RequestData::Move_) {
    const RequestData::Active& a = r.active;
    j += "\"active\":[{\"moves\":[";
    if (a.locked) {
      if (a.recharge) j += "{\"move\":\"Recharge\",\"id\":\"recharge\"}";
      else if (a.moves[0].id == hoenn::Move::Struggle)
        j += "{\"move\":\"Struggle\",\"id\":\"struggle\",\"target\":\"randomNormal\",\"disabled\":false}";
      else
        j += "{\"move\":" + quote(hoenn::display::MOVE_NAMES[uint16_t(a.moves[0].id)]) +
             ",\"id\":" + quote(move_text(a.moves[0].id, 0, false)) + "}";
    } else {
      bool first = true;
      for (const RequestData::ActiveMove& m : a.moves) {
        if (m.id == hoenn::Move::None) continue;
        if (!first) j += ",";
        first = false;
        j += "{\"move\":" + quote(hoenn::display::MOVE_NAMES[uint16_t(m.id)]) +
             ",\"id\":" + quote(move_text(m.id, 0, false)) + ",\"pp\":" + std::to_string(m.pp) +
             ",\"maxpp\":" + std::to_string(m.maxpp) + ",\"target\":\"normal\",\"disabled\":" +
             (m.disabled ? "true" : "false") + "}";
      }
    }
    j += "]";
    if (a.trapped) j += ",\"trapped\":true";
    if (a.maybe_trapped) j += ",\"maybeTrapped\":true";
    if (a.maybe_disabled) j += ",\"maybeDisabled\":true";
    if (a.maybe_locked) j += ",\"maybeLocked\":true";
    j += "}],";
  } else if (r.kind == RequestData::Switch) {
    j += "\"forceSwitch\":[true],";
  } else {
    j += "\"wait\":true,";
  }
  const size_t s = size_t(player);
  j += "\"side\":{\"name\":" + quote(names.player[s]) + ",\"id\":\"p" + std::to_string(s + 1) +
       "\",\"pokemon\":[";
  for (uint8_t i = 0; i < r.size; i++) {
    const RequestData::Pokemon& q = r.side[i];
    if (i) j += ",";
    std::string details(hoenn::display::SPECIES_NAMES[uint16_t(q.species)]);
    if (q.level != 100) details += ", L" + std::to_string(q.level);
    if (q.gender == hoenn::Gender::Male) details += ", M";
    if (q.gender == hoenn::Gender::Female) details += ", F";
    const std::string condition = q.hp == 0 ? "0 fnt"
                                            : std::to_string(q.hp) + "/" + std::to_string(q.max_hp) +
                                                  status_text(q.status);
    j += "{\"ident\":" + quote("p" + std::to_string(s + 1) + ": " + names.nickname[s][side.order[i] - 1]) +
         ",\"details\":" + quote(details) + ",\"condition\":" + quote(condition) +
         ",\"active\":" + (q.active ? "true" : "false") + ",\"stats\":{\"atk\":" +
         std::to_string(q.stats.atk) + ",\"def\":" + std::to_string(q.stats.def) +
         ",\"spa\":" + std::to_string(q.stats.spa) + ",\"spd\":" + std::to_string(q.stats.spd) +
         ",\"spe\":" + std::to_string(q.stats.spe) + "},\"moves\":[";
    bool first = true;
    for (uint8_t k = 0; k < 4; k++) {
      if (q.moves[k] == hoenn::Move::None) continue;
      if (!first) j += ",";
      first = false;
      j += quote(move_text(q.moves[k], q.power[k], true));
    }
    j += "],\"baseAbility\":" + quote(hoenn::names::ABILITY_IDS[uint8_t(q.base_ability)]) +
         ",\"item\":" + quote(id_of(q.item)) + ",\"pokeball\":\"pokeball\"}";
  }
  j += "]}";
  if (r.kind != RequestData::Wait) j += ",\"noCancel\":true";
  if (r.update) j += ",\"update\":true";
  j += ",\"rqid\":" + std::to_string(r.rqid) + "}";
  return j;
}

// As check_text_parser's: `names` with the other side numbered as `view` does.
void view_names(const hoenn::format::Names& names, const hoenn::protocol::View& view, hoenn::format::Names& viewed) {
  viewed = names;
  const size_t other = size_t(foe(view.player));
  for (size_t i = 0; i < 6; i++) viewed.nickname[other][i].clear();
  for (size_t i = 0; i < 6; i++) {
    const uint8_t k = view.numbers[i];
    if (k == 0) continue;
    viewed.nickname[other][k - 1] = names.nickname[other][i];
    viewed.shiny[other][k - 1] = names.shiny[other][i];
  }
}

struct Counts {
  uint64_t games = 0, decisions = 0, forced = 0, errors = 0, tokens = 0, capped = 0, searched = 0, struggles = 0;
  std::map<std::string, uint64_t> failures;
  std::map<std::string, uint64_t> unknown;
  int printed = 0;
};

struct Game {
  BattleData d;
  hoenn::format::Names names;
  hoenn::protocol::View views[2] = {{hoenn::Player::P1}, {hoenn::Player::P2}};
  hoenn::format::Names viewed[2];
  Client clients[2];
  const hoenn::Team* team = nullptr; // a pool for the Sampler
  hoenn::Battle start{};
  uint16_t rqid = 0;
  bool started = false;
  bool failed = false;
  std::mt19937_64* rng;
  Counts* n;
  uint64_t game;

  void fail(const std::string& what, const std::string& detail = "") {
    failed = true;
    n->failures[what]++;
    if (n->printed < 12 && n->failures[what] <= 2) {
      n->printed++;
      std::printf("FAIL %s (game %llu, turn %u)\n%s", what.c_str(), (unsigned long long)game,
                  d.battle.turn, detail.c_str());
    }
  }

  int team_size(hoenn::Player p) const {
    int k = 0;
    for (uint8_t s = 1; s <= 6; s++) k += d.battle.side(p).get(s).species != hoenn::Species::None;
    return k;
  }

  // Each player's message for the update in d.buffer, then its request.
  void send_update() {
    const std::span<const uint8_t> bytes(d.buffer.data(), d.writer.pos);
    for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
      const size_t i = size_t(p);
      std::vector<uint8_t> copy(bytes.begin(), bytes.end());
      copy.resize(views[i].apply(copy));
      view_names(names, views[i], viewed[i]);
      hoenn::format::Formatter formatter(viewed[i], false, hoenn::format::Stream::View);
      std::string msg;
      if (!started) {
        msg += "|init|battle\n|title|" + names.player[0] + " vs. " + names.player[1] + "\n|j|☆" +
               names.player[i] + "\n|player|p1|" + names.player[0] + "|1|\n|player|p2|" +
               names.player[1] + "|2|\n|teamsize|p1|" + std::to_string(team_size(hoenn::Player::P1)) +
               "\n|teamsize|p2|" + std::to_string(team_size(hoenn::Player::P2)) +
               "\n|gen|3\n|tier|[Gen 3] OU\n|rule|Sleep Clause Mod: Limit one foe put to sleep\n|\n|t:|1700000000\n|start\n";
      } else {
        msg += "|\n|t:|1700000000\n";
      }
      if ((*rng)() % 16 == 0) msg += "|c|☆" + names.player[1 - i] + "|gl hf\n";
      for (const std::string& l : formatter.format(copy)) {
        if (l.starts_with("|turn|")) msg += "|upkeep\n";
        msg += l + "\n";
      }
      if ((*rng)() % 64 == 0) msg += "|inactive|Battle timer is ON\n";
      deliver(p, msg);
    }
    started = true;
    if (d.over()) return;
    for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
      d.request[size_t(p)].rqid = ++rqid;
      ask(p);
    }
  }

  void deliver(hoenn::Player p, const std::string& msg) {
    if (failed) return;
    try {
      clients[size_t(p)].feed(msg);
    } catch (const std::exception& e) {
      fail(std::string("feed: ") + e.what());
    }
  }

  void ask(hoenn::Player p) {
    if (failed) return;
    const size_t i = size_t(p);
    const std::string json = to_json(d.request[i], d.battle.side(p), names, p);
    try {
      clients[i].request(json);
    } catch (const std::exception& e) {
      fail(std::string("request: ") + e.what(), "  " + json + "\n");
    }
  }

  void check_search(hoenn::Player p, const Client& c) {
    const size_t i = size_t(p);
    const std::optional<hoenn::Request> rq = birch::root_request(c.bookkeeping(), c.history(), c.after());
    const std::optional<hoenn::Request> want = birch::root_request(d.bk[i], d.history[i], d.after[i]);
    if (rq.has_value() != want.has_value() || (rq && rq->phase != want->phase)) return fail("root_request");
    if (!rq) return;
    n->searched++;
    const hoenn::Side own = birch::own_from_request(c.req, c.party(), c.base_moves(), c.bookkeeping(), p, c.history());
    const hoenn::Side& real = d.battle.side(p);
    if (std::memcmp(own.order, real.order, sizeof(own.order))) return fail("own order");
    for (uint8_t k = 0; k < 6; k++) {
      const hoenn::Pokemon &x = own.pokemon[k], &y = real.pokemon[k];
      if (x.species != y.species || x.hp != y.hp || x.stats.hp != y.stats.hp || x.item != y.item ||
          x.ability != y.ability || x.level != y.level) {
        return fail("own Pokemon", "  party position " + std::to_string(k) + "\n");
      }
      if (std::memcmp(&x.stats, &y.stats, sizeof(x.stats))) return fail("own stats");
      // Sketch rewrites a slot.
      bool sketch = false;
      for (const hoenn::MoveSlot& m : start.side(p).pokemon[k].moves) sketch |= m.id == hoenn::Move::Sketch;
      for (uint8_t m = 0; m < 4 && !sketch; m++) {
        if (x.moves[m].id != y.moves[m].id) {
          return fail("own moves", "  position " + std::to_string(k) + " slot " + std::to_string(m) + ": " +
                                       std::to_string(int(x.moves[m].id)) + " vs " + std::to_string(int(y.moves[m].id)) + ", base " +
                                       std::to_string(int(c.base_moves()[k][m])) + " hp " + std::to_string(y.hp) + " transformed " + std::to_string(real.active.volatiles.transformed) + " active " + std::to_string(real.order[0]) + "\n");
        }
      }
    }
    for (uint8_t m = 0; m < 4; m++) {
      if (c.req.kind == birch::RequestData::Move_ && !c.req.active.locked && own.active.moves[m].id != real.active.moves[m].id) {
        return fail("own active moves");
      }
    }
    const hoenn::Player foe = hoenn::foe(p);
    const birch::Pool pool(std::vector<hoenn::Team>{*team});
    const birch::Sampler sampler(pool, c.bookkeeping(), foe);
    const birch::Guess g = birch::true_guess(c.bookkeeping(), foe, d.battle.side(foe));
    const birch::Sample w = sampler.sample(g, c.history(), c.after(), own, *rq, 1);
    if (!w.valid) {
      const hoenn::Side& ws = w.battle.side(p);
      std::string detail = "  sides " + std::to_string(w.battle.side(p).valid()) + " " + std::to_string(w.battle.side(foe).valid()) +
                           " field " + std::to_string(w.battle.field.valid()) + " request " + std::to_string(w.battle.request.valid()) + "\n";
      detail += "  ours: active " + std::to_string(ws.active.valid()) + " vol " + std::to_string(ws.active.volatiles.valid()) + " conditions " + std::to_string(ws.conditions.valid()) +
                " kind " + std::to_string(int(ws.active.volatiles.kind)) + " lock " + std::to_string(ws.active.volatiles.lock) + " locked " + std::to_string(int(ws.active.volatiles.locked_move)) +
                " counter " + std::to_string(ws.active.volatiles.status_counter) + " status " + std::to_string(ws.get(1).status.bits) + " abil " + std::to_string(int(ws.active.ability)) + " species " + std::to_string(int(ws.active.species)) + " types " + std::to_string(int(ws.active.types[0])) + " pokemon";
      for (const hoenn::Pokemon& q : ws.pokemon) detail += " " + std::to_string(q.valid());
      return fail("world not valid", detail + "\n");
    }
  }

  // Compares p's Client with BattleData at a decision; `take`: the env's
  // network sees it (two or more choices), so the tokens are compared and
  // taken.
  void compare(hoenn::Player p, bool take) {
    if (failed) return;
    const size_t i = size_t(p);
    Client& c = clients[i];
    std::array<int16_t, birch::REQUEST_FIELDS> fields;
    birch::encode(d.request[i], fields.data());
    std::array<hoenn::Choice, hoenn::MAX_CHOICES> options{};
    const uint8_t k = birch::choices(d.request[i], options);
    if (fields != c.fields) {
      std::string detail = "  " + to_json(d.request[i], d.battle.side(p), names, p) + "\n  fields:";
      for (size_t f = 0; f < fields.size(); f++) {
        if (fields[f] != c.fields[f]) {
          detail += " [" + std::to_string(f) + "] " + std::to_string(fields[f]) + " vs " +
                    std::to_string(c.fields[f]);
        }
      }
      return fail("request fields", detail + "\n");
    }
    if (k != c.n || !std::equal(options.begin(), options.begin() + k, c.options.begin())) {
      return fail("choices");
    }
    for (uint8_t x = 0; x < k; x++) {
      const hoenn::Choice ch = options[x];
      const std::string want =
          "/choose " +
          (ch.type() == hoenn::Choice::Move ? "move " + std::to_string(ch.data() ? ch.data() : 1)
                                     : "switch " + std::to_string(ch.data())) +
          "|" + std::to_string(d.request[i].rqid);
      if (c.choice(x) != want) return fail("choice text", "  " + c.choice(x) + " vs " + want + "\n");
    }
    if (!take) return;
    std::array<int16_t, birch::STATE_FIELDS> state;
    birch::encode_state(d.bk[i], p, state.data());
    if (state != c.state()) {
      std::string detail = "  fields:";
      const std::array<int16_t, birch::STATE_FIELDS> got = c.state();
      for (size_t f = 0; f < state.size(); f++) {
        if (state[f] != got[f]) {
          detail += " [" + std::to_string(f) + "] " + std::to_string(state[f]) + " vs " + std::to_string(got[f]);
        }
      }
      return fail("state", detail + "\n");
    }
    const std::vector<birch::Token>& want = d.chunk[i];
    n->tokens += want.size();
    if (want.size() != c.tokens.size() ||
        std::memcmp(want.data(), c.tokens.data(), want.size() * sizeof(birch::Token)) != 0) {
      size_t at = 0;
      while (at < want.size() && at < c.tokens.size() &&
             std::memcmp(&want[at], &c.tokens[at], sizeof(birch::Token)) == 0) {
        at++;
      }
      std::string detail = "  " + std::to_string(want.size()) + " vs " +
                           std::to_string(c.tokens.size()) + " tokens, first difference at " +
                           std::to_string(at) + "\n";
      const auto row = [](const birch::Token& t) {
        std::string r;
        for (int16_t x : t.c) r += " " + std::to_string(x);
        return r;
      };
      for (size_t k = at; k < at + 3; k++) {
        if (k < want.size()) detail += "  want" + row(want[k]) + "\n";
        if (k < c.tokens.size()) detail += "  got " + row(c.tokens[k]) + "\n";
      }
      std::string what = "tokens";
      if (at < want.size()) what += " at kind " + std::to_string(want[at].c[birch::KIND]);
      return fail(what, detail);
    }
    check_search(p, c);
    if (failed) return;
    d.chunk[i].clear();
    c.tokens.clear();
  }

  void play(const hoenn::Battle& battle) {
    d.track = true;
    d.keep_after = true;
    start = battle;
    d.reset(battle);
    send_update();
    while (!d.over() && !failed) {
      if (d.battle.turn > 300) {
        n->capped++;
        break;
      }
      bool acted = false;
      for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
        if (failed || d.over() || !d.needs_choice(p)) continue;
        acted = true;
        std::array<hoenn::Choice, hoenn::MAX_CHOICES> options{};
        const uint8_t k = birch::choices(d.request[size_t(p)], options);
        compare(p, k > 1);
        if (k > 1) n->decisions++;
        else n->forced++;
        const hoenn::Choice c = options[std::uniform_int_distribution<uint8_t>(0, k - 1)(*rng)];
        const RequestData& asked = d.request[size_t(p)];
        if (c == hoenn::Choice::move(0) && asked.kind == RequestData::Move_ && asked.active.locked &&
            asked.active.moves[0].id == hoenn::Move::Struggle) {
          // Its own message, to this side alone (sim/side.ts chooseMove).
          deliver(p, std::string("|-activate|p") + (p == hoenn::Player::P1 ? "1" : "2") + "a: " +
                         names.nickname[size_t(p)][0] + "|move: Struggle\n");
          n->struggles++;
        }
        switch (d.choose(p, c)) {
        case BattleData::Error:
          n->errors++;
          deliver(p, "|error|[Invalid choice] Can't do that: hidden from you\n");
          d.request[size_t(p)].rqid = ++rqid;
          ask(p);
          break;
        case BattleData::Held: break;
        case BattleData::Advanced:
        case BattleData::Ended: send_update(); break;
        }
        break;
      }
      if (!acted) break;
    }
    for (const Client& c : clients) {
      for (const std::string& t : c.unknown) n->unknown[t]++;
    }
    n->games++;
  }
};

} // namespace

int main(int argc, char** argv) {
  const uint64_t games = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1000;
  const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1;

  std::mt19937_64 rng(seed);
  Counts n;
  for (uint64_t g = 0; g < games; g++) {
    const hoenn::Team t1 = hoenn::random_team(rng);
    const hoenn::Team t2 = hoenn::random_team(rng);
    auto game = std::make_unique<Game>();
    game->rng = &rng;
    game->n = &n;
    game->game = g;
    game->team = &t1;
    game->names.player = {"Alice Smith", "bob"};
    const hoenn::Team* teams[2] = {&t1, &t2};
    for (size_t s = 0; s < 2; s++) {
      std::map<std::string, int> seen;
      for (size_t i = 0; i < teams[s]->size(); i++) {
        std::string nick(hoenn::display::SPECIES_NAMES[uint16_t((*teams[s])[i].species)]);
        const int k = ++seen[nick];
        if (k > 1) nick += " " + std::to_string(k);
        game->names.nickname[s][i] = nick;
      }
    }
    game->play(*hoenn::helpers::init_battle(rng(), t1, t2));
  }
  std::printf("%llu games (%llu capped at turn 300), %llu decisions, %llu forced, %llu errors, "
              "%llu tokens compared\n",
              (unsigned long long)n.games, (unsigned long long)n.capped,
              (unsigned long long)n.decisions, (unsigned long long)n.forced,
              (unsigned long long)n.errors, (unsigned long long)n.tokens);
  for (const auto& [tag, count] : n.unknown) {
    std::printf("  unknown tag %-20s %llu\n", tag.c_str(), (unsigned long long)count);
  }
  uint64_t total = 0;
  for (const auto& [what, count] : n.failures) {
    std::printf("  %-50s %llu\n", what.c_str(), (unsigned long long)count);
    total += count;
  }
  std::printf("%llu Struggles\n", (unsigned long long)n.struggles);
  std::printf("%llu decisions searchable\n%llu games failed\n", (unsigned long long)n.searched, (unsigned long long)total);
  return total ? 1 : 0;
}
