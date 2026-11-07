// One Showdown battle as one player sees it (draft, 2026-10-25): the battle
// room's text and the |request| JSON in, the network's input out. That is
// the same tokens, request fields and choices BattleData gives that player
// in training (battle_data.hpp), checked by tests/cpp/check_client.cpp.
//
// The driver (python/play/showdown.py) hands over each message of the battle room,
// its ">room" header line removed (`feed`), and each request (`request`).
// Showdown sends each update's log in one message and then the requests
// (sim/battle.ts sendUpdates; server/room-battle.ts forwards them in order),
// so a request comes after the log it answers.
//
// (tokens.hpp's unscoped Column names SPECIES, so hoenn's counts are qualified
// wherever both are seen.)
//
// - The lines: those the TextParser reads; `player` lines name the sides
//   (for `win`); the rest (chat, timer, `upkeep`, `-message`, `-hint`, the
//   header, our own Struggle's `-activate`) are skipped, and a skipped tag not on the known list is kept in
//   `unknown` for the driver to log. Each message is parsed on its own, as
//   one update.
// - The names: our side's nicknames by party position, from the first
//   request with the switch-ins before it undone (a rejoin's first request
//   follows the replayed log; `name_side`); the other
//   side's numbered 1-6 in the order they first appear, as View numbers
//   them. Messages are held until the first request, since the leads come in
//   before it.
// - The request: RequestData from the JSON. A fainted Pokémon's condition is
//   "0 fnt", so its max HP is the last one shown.
// - The state (2026-10-28, for the causal net's state tokens): a Bookkeeping
//   over each parsed message's Obs, as BattleData's `track`, sized by the
//   `teamsize` lines; `state` is its encode_state.
//
// Text or JSON it can't read throws (ParseError, json's runtime_error); the
// driver gives up on modelling that battle and plays on from the requests.

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../tools/json.hpp" // hoenn's tools/json.hpp, through hoenn's src/ on the include path
#include "battle_data.hpp"
#include "showdown.hpp"
#include "state_tokens.hpp"
#include "text_parser.hpp"
#include "tokens.hpp"

namespace birch {

namespace detail {

// Every tag the TextParser reads.
inline constexpr std::string_view PARSED_TAGS[] = {
    "move", "-anim", "switch", "drag", "-damage", "-heal", "-sethp", "cant", "faint", "turn",
    "win", "tie", "-status", "-curestatus", "-cureteam", "-boost", "-unboost", "-setboost",
    "-copyboost", "-clearallboost", "-clearnegativeboost", "-crit", "-supereffective",
    "-resisted", "-ohko", "-nothing", "-transform", "-hitcount", "-prepare", "-mustrecharge",
    "-miss", "-notarget", "-fail", "-immune", "-activate", "-start", "-end", "-formechange",
    "-singleturn", "-singlemove", "-fieldactivate", "-sidestart", "-sideend", "-weather",
    "-item", "-enditem", "-ability",
};

// Tags Showdown sends a battle room that carry nothing the view's bytes do.
inline constexpr std::string_view SKIPPED_TAGS[] = {
    "", "init", "title", "j", "J", "l", "L", "n", "N", "c", "c:", "chat", "raw", "html", "uhtml",
    "uhtmlchange", "t:", "gametype", "player", "teamsize", "gen", "tier", "rated", "rule",
    "clearpoke", "start", "upkeep", "inactive", "inactiveoff", "-message", "message", "-hint",
    "bigerror", "error", "request", "debug", "seed", "deinit", "noinit", "expire", "unlink",
    "badge", "controlshtml", "timestamp", "sentchoice", "notify", "zbroadcast", "userstats",
};

inline bool listed(std::span<const std::string_view> list, std::string_view tag) {
  for (const std::string_view t : list) {
    if (t == tag) return true;
  }
  return false;
}

inline std::vector<std::string_view> fields(std::string_view line) {
  std::vector<std::string_view> p;
  size_t start = 0;
  while (true) {
    const size_t bar = line.find('|', start);
    p.push_back(line.substr(start, bar == std::string_view::npos ? bar : bar - start));
    if (bar == std::string_view::npos) return p;
    start = bar + 1;
  }
}

[[noreturn]] inline void bad_request(const std::string& what) {
  throw ParseError("request: " + what);
}

template <typename T, size_t N>
T id_named(const std::string_view (&ids)[N], std::string_view id, const char* what) {
  const auto found = hoenn::showdown::detail::find<T>(ids, id);
  if (!found) bad_request(std::string("unknown ") + what + " \"" + std::string(id) + "\"");
  return *found;
}

// A move ID as the request writes it: typed Hidden Power ("hiddenpowerfire",
// gen < 6 has no power), and Return and Frustration with their power
// ("return102"); `power` gets that power.
inline hoenn::Move move_id(std::string_view id, uint8_t* power = nullptr) {
  for (const std::string_view m : {std::string_view("return"), std::string_view("frustration")}) {
    if (id.size() > m.size() && id.starts_with(m) && id[m.size()] >= '0' && id[m.size()] <= '9') {
      unsigned n = 0;
      for (const char c : id.substr(m.size())) {
        if (c < '0' || c > '9') bad_request("bad move \"" + std::string(id) + "\"");
        n = n * 10 + unsigned(c - '0');
      }
      if (power) *power = uint8_t(n);
      id = m;
    }
  }
  const auto found = hoenn::showdown::detail::find<hoenn::Move>(hoenn::names::MOVE_IDS, id, hoenn::showdown::detail::MOVE_ALIASES);
  if (!found) bad_request("unknown move \"" + std::string(id) + "\"");
  return *found;
}

inline hoenn::Item item_id(std::string_view id) {
  if (id.empty()) return hoenn::Item::None;
  for (const hoenn::names::ItemName& n : hoenn::names::ITEM_IDS) {
    if (n.id == id) return n.item;
  }
  bad_request("unknown item \"" + std::string(id) + "\"");
}

inline uint16_t number(std::string_view s) {
  if (s.empty() || s.size() > 5) bad_request("bad number \"" + std::string(s) + "\"");
  unsigned n = 0;
  for (const char c : s) {
    if (c < '0' || c > '9') bad_request("bad number \"" + std::string(s) + "\"");
    n = n * 10 + unsigned(c - '0');
  }
  return uint16_t(n);
}

// "HP/MAX[ STATUS]" or "0 fnt" (the max then 0).
inline void condition(std::string_view s, uint16_t& hp, uint16_t& max, hoenn::Status& status) {
  status = hoenn::Status{};
  if (s == "0 fnt") {
    hp = max = 0;
    return;
  }
  const size_t slash = s.find('/'), space = s.find(' ');
  if (slash == std::string_view::npos) bad_request("bad condition \"" + std::string(s) + "\"");
  hp = number(s.substr(0, slash));
  max = number(s.substr(slash + 1, space == std::string_view::npos ? space : space - slash - 1));
  if (space == std::string_view::npos) return;
  const std::string_view st = s.substr(space + 1);
  status.bits = st == "slp"   ? hoenn::Status::slp(1).bits
                : st == "tox" ? hoenn::Status::TOX
                : st == "psn" ? hoenn::Status::PSN
                : st == "brn" ? hoenn::Status::BRN
                : st == "frz" ? hoenn::Status::FRZ
                : st == "par" ? hoenn::Status::PAR
                              : (bad_request("bad status \"" + std::string(st) + "\""), 0);
}

inline const std::string& text(const json::Value& v, const char* key) {
  const json::Value& x = v[key];
  if (x.type != json::Value::String) bad_request(std::string("no string ") + key);
  return x.string;
}

inline uint16_t integer(const json::Value& v, const char* key) {
  const json::Value& x = v[key];
  if (x.type != json::Value::Number || x.number < 0 || x.number > 65535) {
    bad_request(std::string("no number ") + key);
  }
  return uint16_t(x.number);
}

// A boolean field, false when absent. Showdown's `disabled` may be a string
// ('hidden', or a source), which counts as true.
inline bool flag(const json::Value& v, const char* key) {
  const json::Value& x = v[key];
  if (x.type == json::Value::Bool) return x.boolean;
  if (x.type == json::Value::String) return !x.string.empty();
  return false;
}

} // namespace detail

class Client {
 public:
  Client() : parser_(names_) {}
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  // One message of the battle room, its ">room" line removed.
  void feed(std::string_view message) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= message.size()) {
      const size_t nl = message.find('\n', start);
      const std::string_view line = message.substr(start, nl == std::string_view::npos ? nl : nl - start);
      start = nl == std::string_view::npos ? message.size() + 1 : nl + 1;
      if (line.empty() || line[0] != '|') continue;
      const std::vector<std::string_view> p = detail::fields(line);
      const std::string_view tag = p[1];
      // Sent only to the side that struggles, outside the log (sim/side.ts
      // chooseMove, gen <= 4), so training never sees it.
      if (tag == "-activate" && p.size() == 4 && p[3] == "move: Struggle") continue;
      // A rejoin's |init| message replays the whole log; each update in it
      // starts with a `t:` line, as each live message does, so it splits
      // into the live updates (after `start`: the header has one too).
      if (tag == "t:" && started_ && !lines.empty()) {
        pending_.push_back(std::move(lines));
        lines.clear();
      }
      if (tag == "start") started_ = true;
      if (tag == "player" && p.size() > 3 && (p[2] == "p1" || p[2] == "p2")) {
        names_.player[p[2] == "p1" ? 0 : 1] = std::string(p[3]);
      }
      if (tag == "teamsize" && p.size() > 3 && (p[2] == "p1" || p[2] == "p2")) {
        teamsize_[p[2] == "p1" ? 0 : 1] = uint8_t(detail::number(p[3]));
        bk_ = Bookkeeping(teamsize_);
      }
      if (detail::listed(detail::PARSED_TAGS, tag)) {
        lines.emplace_back(line);
      } else if (!detail::listed(detail::SKIPPED_TAGS, tag)) {
        unknown.emplace_back(tag);
      }
    }
    if (!lines.empty()) pending_.push_back(std::move(lines));
    if (named_) parse_pending();
  }

  // A request's JSON. Returns whether it asks for a choice (not a wait, not
  // "null"); `request`, `fields` and `choices` then describe it.
  bool request(std::string_view text) {
    if (text == "null" || text.empty()) return false;
    const json::Value v = json::parse(text);
    const json::Value& side = v["side"];
    const std::string& id = detail::text(side, "id");
    if (id != "p1" && id != "p2") detail::bad_request("bad side id");
    const hoenn::Player p = id == "p1" ? hoenn::Player::P1 : hoenn::Player::P2;
    if (!named_) {
      viewer_ = p;
      name_side(side);
      named_ = true;
      parse_pending();
    } else if (p != viewer_) {
      detail::bad_request("side changed");
    }
    req = read(v);
    const hoenn::Volatiles& own = bk_.battle.side(viewer_).active.volatiles;
    for (uint8_t k = 0; k < req.size; k++) {
      if (req.side[k].active && (own.transformed || own.mimicked)) continue;
      if (req.side[k].hp == 0) continue;
      std::copy(req.side[k].moves, req.side[k].moves + 4, base_moves_[party_[k]].begin());
    }
    encode(req, fields.data());
    n = choices(req, options);
    return req.kind != RequestData::Wait;
  }

  // The text to send for choice `i` of the last request.
  std::string choice(uint8_t i) const {
    if (i >= n) throw std::out_of_range("choice");
    const hoenn::Choice c = options[i];
    std::string s = "/choose ";
    switch (c.type()) {
    case hoenn::Choice::Move: s += "move " + std::to_string(c.data() == 0 ? 1 : c.data()); break;
    case hoenn::Choice::Switch: s += "switch " + std::to_string(c.data()); break;
    default: s += "pass"; break;
    }
    return s + "|" + std::to_string(req.rqid);
  }

  hoenn::Player viewer() const { return viewer_; }
  // Whether choice `i` of the last request names only what the log has
  // shown the other player (the user's, 2026-10-28, for redacted chat): a
  // switch to a Pokémon that has appeared, or a move the active Pokémon has
  // used (Hidden Power by its family). Struggle and a locked move count as
  // shown.
  bool revealed(uint8_t i) const {
    if (i >= n) throw std::out_of_range("choice");
    const hoenn::Choice c = options[i];
    const hoenn::Side& ours = bk_.battle.side(viewer_);
    if (c.type() == hoenn::Choice::Switch) {
      return ours.pokemon[party_[c.data() - 1]].species != Bookkeeping::UNKNOWN;
    }
    if (c.type() != hoenn::Choice::Move || c.data() == 0) return true;
    hoenn::Move m = req.active.moves[c.data() - 1].id;
    if (hoenn::is_hidden_power(m)) m = hoenn::Move::HiddenPower;
    for (const hoenn::MoveSlot& s : ours.active.moves) {
      if (s.id == m) return true;
    }
    return false;
  }
  // The bookkeeping state now, STATE_FIELDS int16s.
  std::array<int16_t, STATE_FIELDS> state() const {
    std::array<int16_t, STATE_FIELDS> out{};
    encode_state(bk_, viewer_, out.data());
    return out;
  }
  const hoenn::format::Names& names() const { return names_; }
  // For search (rollouts.hpp): the Bookkeeping now, every update as Obs, the
  // Bookkeeping after each, and the last request's Pokémon's party positions.
  const Bookkeeping& bookkeeping() const { return bk_; }
  const std::vector<std::vector<Obs>>& history() const { return history_; }
  const std::vector<Bookkeeping>& after() const { return after_; }
  const std::array<uint8_t, 6>& party() const { return party_; }
  // Each party position's own moves: the last request's, but for the active
  // under Transform or Mimic, whose request shows those, and the fainted, whose
  // requests keep showing Mimic's move.
  const std::array<std::array<hoenn::Move, 4>, 6>& base_moves() const { return base_moves_; }

  // The tokens since the driver last took them: every update parsed since.
  std::vector<Token> tokens;
  // Skipped tags not known to carry nothing, in order.
  std::vector<std::string> unknown;

  RequestData req{};
  std::array<int16_t, REQUEST_FIELDS> fields{};
  std::array<hoenn::Choice, hoenn::MAX_CHOICES> options{};
  uint8_t n = 0;

 private:
  hoenn::format::Names names_;
  TextParser parser_;
  hoenn::Player viewer_ = hoenn::Player::P1;
  bool named_ = false;
  bool started_ = false; // whether `start` has been fed
  uint8_t seen_ = 0; // the other side's Pokémon named so far
  std::vector<std::vector<std::string>> pending_;
  std::array<uint8_t, 2> teamsize_{6, 6};
  Bookkeeping bk_{teamsize_};
  std::vector<std::vector<Obs>> history_;
  std::vector<Bookkeeping> after_;
  // Our side's max HP by party position, for "0 fnt".
  std::array<uint16_t, 6> max_hp_{};
  // The last request's Pokémon's party positions, by request position.
  std::array<uint8_t, 6> party_{};
  std::array<std::array<hoenn::Move, 4>, 6> base_moves_{};

  // Our nicknames, by party position: the first request's order with our
  // switch-ins held so far undone. A request lists the side in its current
  // order, and a switch-in swaps the incoming Pokémon with the active one
  // (sim/side.ts), so on a rejoin, whose first request follows the whole
  // log, the first request's order isn't the team's.
  void name_side(const json::Value& side) {
    const json::Value& pokemon = side["pokemon"];
    if (pokemon.type != json::Value::Array || pokemon.size() == 0 || pokemon.size() > 6) {
      detail::bad_request("bad side");
    }
    std::array<std::string, 6>& order = names_.nickname[size_t(viewer_)];
    for (size_t i = 0; i < pokemon.size(); i++) {
      order[i] = nickname(detail::text(pokemon[i], "ident"));
    }
    const std::string ours = std::string(viewer_ == hoenn::Player::P1 ? "p1a: " : "p2a: ");
    std::vector<std::string> ins;
    std::vector<uint16_t> max; // each switch-in's max HP, exact on our side
    for (const std::vector<std::string>& lines : pending_) {
      for (const std::string& l : lines) {
        const std::vector<std::string_view> p = detail::fields(l);
        if ((p[1] == "switch" || p[1] == "drag") && p.size() > 4 && p[2].starts_with(ours)) {
          ins.emplace_back(p[2].substr(ours.size()));
          const std::string_view hp = p[4].substr(0, p[4].find(' '));
          const size_t slash = hp.find('/');
          max.push_back(slash == std::string_view::npos ? 0 : uint16_t(detail::number(hp.substr(slash + 1))));
        }
      }
    }
    for (size_t k = ins.size(); k-- > 1;) {
      size_t j = 1;
      while (j < pokemon.size() && order[j] != ins[k - 1]) j++;
      if (order[0] != ins[k] || j == pokemon.size()) detail::bad_request("switches don't match the side");
      std::swap(order[0], order[j]);
    }
    // A Pokémon fainted before a rejoin's first request shows "0 fnt" there.
    for (size_t k = 0; k < ins.size(); k++) {
      for (size_t i = 0; i < pokemon.size(); i++) {
        if (order[i] == ins[k] && max[k]) max_hp_[i] = max[k];
      }
    }
  }

  std::string_view nickname(std::string_view ident) const {
    const size_t colon = ident.find(": ");
    if (colon == std::string_view::npos) detail::bad_request("bad ident \"" + std::string(ident) + "\"");
    return ident.substr(colon + 2);
  }

  // The other side's Pokémon `nick` gets the next number if it has none.
  void see(std::string_view nick) {
    std::array<std::string, 6>& names = names_.nickname[size_t(hoenn::foe(viewer_))];
    for (uint8_t i = 0; i < seen_; i++) {
      if (names[i] == nick) return;
    }
    if (seen_ == 6) throw ParseError("a seventh Pokémon \"" + std::string(nick) + "\"");
    names[seen_++] = std::string(nick);
  }

  // Numbers the other side's Pokémon in `line` as View does: every ident in
  // order, and Wish's wisher.
  void number(std::string_view line) {
    const std::vector<std::string_view> p = detail::fields(line);
    if (p[1] == "-sidestart" || p[1] == "-sideend" || p[1] == "win") return;
    const char other = hoenn::foe(viewer_) == hoenn::Player::P1 ? '1' : '2';
    bool ours = false; // whether the last ident was the other side's
    for (size_t i = 2; i < p.size(); i++) {
      std::string_view f = p[i];
      if (f.starts_with("[wisher] ")) {
        if (ours) see(f.substr(9));
        continue;
      }
      if (f.starts_with("[of] ")) f.remove_prefix(5);
      const size_t colon = f.find(": ");
      if (f.size() < 4 || f[0] != 'p' || (colon != 2 && colon != 3) || (f[1] != '1' && f[1] != '2')) {
        continue;
      }
      if (colon == 3 && f[2] != 'a') continue;
      ours = f[1] == other;
      if (ours) see(f.substr(colon + 2));
    }
  }

  void parse_pending() {
    for (const std::vector<std::string>& lines : pending_) {
      for (const std::string& l : lines) number(l);
      const std::vector<uint8_t> bytes = parser_.parse(lines);
      tokenize(bytes, viewer_, tokens);
      std::vector<Obs> obs = split(bytes);
      bk_.update(obs, history_);
      history_.push_back(std::move(obs));
      after_.push_back(bk_);
    }
    pending_.clear();
  }

  RequestData read(const json::Value& v) {

    RequestData r{};
    if (v["rqid"].type == json::Value::Number) r.rqid = detail::integer(v, "rqid");
    r.update = detail::flag(v, "update");
    if (detail::flag(v, "wait")) {
      r.kind = RequestData::Wait;
    } else if (v["forceSwitch"].type == json::Value::Array) {
      r.kind = RequestData::Switch;
    } else if (v["active"].type == json::Value::Array) {
      r.kind = RequestData::Move_;
    } else {
      detail::bad_request("not a move, switch or wait request");
    }

    const json::Value& pokemon = v["side"]["pokemon"];
    if (pokemon.type != json::Value::Array || pokemon.size() == 0 || pokemon.size() > 6) {
      detail::bad_request("bad side");
    }
    const std::array<std::string, 6>& ours = names_.nickname[size_t(viewer_)];
    for (size_t i = 0; i < pokemon.size(); i++) {
      const json::Value& x = pokemon[i];
      RequestData::Pokemon& q = r.side[r.size++];
      const std::string_view nick = nickname(detail::text(x, "ident"));
      size_t at = 0;
      while (at < 6 && ours[at] != nick) at++;
      if (at == 6) detail::bad_request("unknown Pokémon \"" + std::string(nick) + "\"");
      party_[i] = uint8_t(at);

      // DETAILS: species[, Llevel][, M|F][, shiny]
      const std::string& details = detail::text(x, "details");
      std::vector<std::string_view> d;
      for (size_t s = 0;;) {
        const size_t c = details.find(", ", s);
        d.push_back(std::string_view(details).substr(s, c == std::string::npos ? c : c - s));
        if (c == std::string::npos) break;
        s = c + 2;
      }
      q.species = detail::id_named<hoenn::Species>(hoenn::names::SPECIES_IDS, hoenn::showdown::to_id(d[0]), "species");
      q.level = 100;
      q.gender = hoenn::Gender::None;
      for (size_t k = 1; k < d.size(); k++) {
        if (d[k].starts_with("L")) q.level = uint8_t(detail::number(d[k].substr(1)));
        else if (d[k] == "M") q.gender = hoenn::Gender::Male;
        else if (d[k] == "F") q.gender = hoenn::Gender::Female;
      }

      uint16_t max = 0;
      detail::condition(detail::text(x, "condition"), q.hp, max, q.status);
      if (max) max_hp_[at] = max;
      q.max_hp = max_hp_[at];
      if (!q.max_hp) detail::bad_request("no max HP for \"" + std::string(nick) + "\"");
      q.active = detail::flag(x, "active");

      const json::Value& stats = x["stats"];
      q.stats.hp = q.max_hp;
      q.stats.atk = detail::integer(stats, "atk");
      q.stats.def = detail::integer(stats, "def");
      q.stats.spa = detail::integer(stats, "spa");
      q.stats.spd = detail::integer(stats, "spd");
      q.stats.spe = detail::integer(stats, "spe");

      const json::Value& moves = x["moves"];
      if (moves.type != json::Value::Array || moves.size() > 4) detail::bad_request("bad moves");
      for (size_t k = 0; k < moves.size(); k++) {
        if (moves[k].type != json::Value::String) detail::bad_request("bad moves");
        q.moves[k] = detail::move_id(moves[k].string, &q.power[k]);
      }
      q.base_ability = detail::id_named<hoenn::Ability>(hoenn::names::ABILITY_IDS, detail::text(x, "baseAbility"), "ability");
      q.item = detail::item_id(detail::text(x, "item"));
    }
    if (r.kind != RequestData::Move_) return r;

    const json::Value& a = v["active"][0];
    const json::Value& moves = a["moves"];
    if (moves.type != json::Value::Array || moves.size() == 0 || moves.size() > 4) {
      detail::bad_request("bad active moves");
    }
    RequestData::Active& act = r.active;
    act.trapped = detail::flag(a, "trapped");
    act.maybe_trapped = detail::flag(a, "maybeTrapped");
    act.maybe_disabled = detail::flag(a, "maybeDisabled");
    act.maybe_locked = detail::flag(a, "maybeLocked");
    if (moves.size() == 1 && moves[0]["pp"].is_null()) {
      act.locked = true;
      const std::string& id = detail::text(moves[0], "id");
      if (id == "recharge") act.recharge = true;
      else act.moves[0].id = detail::move_id(id);
      return r;
    }
    // The active Pokémon's moves name Hidden Power's type, which the
    // entries' IDs don't.
    const RequestData::Pokemon* self = nullptr;
    for (uint8_t s = 0; s < r.size; s++) {
      if (r.side[s].active) self = &r.side[s];
    }
    if (!self) detail::bad_request("no active Pokémon");
    for (size_t k = 0; k < moves.size(); k++) {
      const json::Value& m = moves[k];
      RequestData::ActiveMove& out = act.moves[k];
      out.id = detail::move_id(detail::text(m, "id"));
      if (out.id == hoenn::Move::HiddenPower && hoenn::is_hidden_power(self->moves[k])) out.id = self->moves[k];
      out.pp = uint8_t(detail::integer(m, "pp"));
      out.maxpp = uint8_t(detail::integer(m, "maxpp"));
      out.disabled = detail::flag(m, "disabled");
    }
    return r;
  }
};

} // namespace birch
