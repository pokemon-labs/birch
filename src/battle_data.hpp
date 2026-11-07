// One battle as a Showdown server runs it (draft, 2026-10-23): each player
// chooses on its own (`choose`, Showdown's side.choose), and the update runs
// once both have a valid choice. The requests are Showdown's
// (request_data.hpp), and `choices` is what they allow, so a choice can be
// hidden-illegal: a switch under a trap the player can't see, a move under
// the foe's Imprison. hoenn has no such choice, so `choose` answers it as
// Showdown does (side.ts:731-760, 985-1000): an error, and the player's
// request updated to rule it out, with no update and nothing for the foe.
// A move when no move is usable is Struggle, with no error (side.ts:699).
//
// Each player reads its own view of the log (view.hpp's View, Showdown's
// stream for that player): each update's bytes are rewritten per player and
// tokenized into `chunk[p]`, the tokens since p last chose. With `track`
// set (2026-10-26, off by default), each player's view also updates its
// Bookkeeping (bookkeeping.hpp), for the state input (state_tokens.hpp).
// With `keep_after` too, `after[p]` keeps that Bookkeeping after each update,
// for the history sampler (history_sampler.hpp). `resume` starts from a
// world mid-game, for the rollouts (rollouts.hpp).

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "chance.hpp"
#include "calc.hpp"
#include "log.hpp"
#include "mechanics.hpp"
#include "options.hpp"
#include "view.hpp"
#include "bookkeeping.hpp"
#include "obs.hpp"
#include "request_data.hpp"
#include "tokens.hpp"

namespace birch {

using Logged = hoenn::Options<hoenn::protocol::FixedLog, hoenn::NullChance, hoenn::NullCalc>;

// What the request allows: Showdown's legal choices, from the request alone,
// so training and the ladder (client.hpp) compute them alike. Request side
// slot s + 1 is hoenn's slot s + 1, and a choice of a one-entry list (a
// lock, Struggle, Recharge) is move(0).
inline uint8_t choices(const RequestData& q, std::span<hoenn::Choice, hoenn::MAX_CHOICES> out) {
  uint8_t n = 0;
  const auto switches = [&] {
    for (uint8_t s = 1; s < q.size; s++) {
      if (q.side[s].hp != 0) out[n++] = hoenn::Choice::swap(uint8_t(s + 1));
    }
  };
  switch (q.kind) {
  case RequestData::Wait: out[n++] = hoenn::Choice::pass(); break;
  case RequestData::Switch: switches(); break;
  case RequestData::Move_:
    if (q.active.locked) {
      out[n++] = hoenn::Choice::move(0);
    } else {
      for (uint8_t i = 0; i < 4; i++) {
        const RequestData::ActiveMove& m = q.active.moves[i];
        if (m.id != hoenn::Move::None && !m.disabled) out[n++] = hoenn::Choice::move(uint8_t(i + 1));
      }
    }
    if (!q.active.trapped) switches();
    break;
  }
  assert(n >= 1);
  return n;
}

struct BattleData {
  enum Chosen : uint8_t { Error, Held, Advanced, Ended };

  hoenn::Battle battle;
  std::array<uint8_t, hoenn::protocol::MAX_LOG_SIZE> buffer;
  hoenn::protocol::Writer writer;
  Logged options;
  hoenn::protocol::View view[2];
  hoenn::Result result;
  RequestData request[2];
  hoenn::Choice pending[2];
  bool chosen[2];
  // The server's: a request handed out and not yet answered.
  bool asked[2];
  std::vector<Token> chunk[2];
  bool track = false;
  Bookkeeping bk[2];
  std::vector<std::vector<Obs>> history[2];
  bool keep_after = false;
  std::vector<Bookkeeping> after[2];

  BattleData() = default;
  // `options` points at `writer`.
  BattleData(const BattleData&) = delete;
  BattleData& operator=(const BattleData&) = delete;

  // Starts `b` (turn 0): the leads come in and the first requests go out.
  void reset(const hoenn::Battle& b) {
    battle = b;
    writer = {buffer.data(), buffer.size(), 0};
    options = Logged{hoenn::protocol::fixed_log(writer), {}, {}};
    for (auto& c : chunk) c.clear();
    view[0] = {hoenn::Player::P1};
    view[1] = {hoenn::Player::P2};
    if (track) {
      std::array<uint8_t, 2> teamsize{};
      for (size_t s = 0; s < 2; s++) {
        for (const hoenn::Pokemon& p : b.sides[s].pokemon) teamsize[s] += p.species != hoenn::Species::None;
      }
      for (size_t p = 0; p < 2; p++) {
        bk[p] = Bookkeeping(teamsize);
        history[p].clear();
        after[p].clear();
      }
    }
    asked[0] = asked[1] = false;
    advance(hoenn::Choice::pass(), hoenn::Choice::pass());
  }

  // Starts from world `b` mid-game, its requests those of `r` (the battle's
  // Request set to match): `v` are the views, and with `track`, `bks` each
  // player's Bookkeeping and `tail` the updates its look-back rules read.
  void resume(const hoenn::Battle& b, hoenn::Result r, const hoenn::protocol::View (&v)[2], const Bookkeeping* bks,
              const std::vector<std::vector<Obs>>* tail) {
    battle = b;
    writer = {buffer.data(), buffer.size(), 0};
    options = Logged{hoenn::protocol::fixed_log(writer), {}, {}};
    for (auto& c : chunk) c.clear();
    result = r;
    for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
      const size_t i = size_t(p);
      view[i] = v[i];
      if (track) {
        bk[i] = bks[i];
        history[i] = *tail;
        after[i].clear();
      }
      request[i] = request_data(battle, p, result);
      chosen[i] = asked[i] = false;
    }
  }

  bool over() const { return result.over(); }

  // Whether `player` has a request to answer: not Wait, and no choice held.
  bool needs_choice(hoenn::Player p) const {
    const size_t i = size_t(p);
    return !over() && !chosen[i] && request[i].kind != RequestData::Wait;
  }

  // Showdown's side.choose: `c` must be one of choices().
  Chosen choose(hoenn::Player p, hoenn::Choice c) {
    const size_t i = size_t(p);
    assert(needs_choice(p));
    std::array<hoenn::Choice, hoenn::MAX_CHOICES> legal{};
    const uint8_t n = hoenn::choices(battle, p, result.request(p), legal);
    bool ok = false, struggle = false;
    for (uint8_t k = 0; k < n; k++) {
      ok |= legal[k] == c;
      struggle |= legal[k] == hoenn::Choice::move(0);
    }
    // With no move usable (every one under the foe's hidden Imprison), any
    // move is Struggle (side.ts:699, before the disabled check at :729).
    if (!ok && struggle && c.type() == hoenn::Choice::Move) {
      c = hoenn::Choice::move(0);
      ok = true;
    }
    if (!ok) {
      RequestData::Active& a = request[i].active;
      if (c.type() == hoenn::Choice::Switch) {
        assert(a.maybe_trapped);
        a.trapped = true;
        a.maybe_trapped = false;
      } else {
        assert(c.type() == hoenn::Choice::Move && c.data() >= 1 && a.maybe_disabled);
        a.moves[c.data() - 1].disabled = true;
      }
      request[i].update = true;
      return Error;
    }
    pending[i] = c;
    chosen[i] = true;
    const size_t j = 1 - i;
    if (request[j].kind == RequestData::Wait) {
      pending[j] = hoenn::Choice::pass();
      chosen[j] = true;
    }
    if (!chosen[j]) return Held;
    advance(pending[0], pending[1]);
    return over() ? Ended : Advanced;
  }

 private:
  void advance(hoenn::Choice c1, hoenn::Choice c2) {
    writer.reset();
    result = hoenn::update(battle, c1, c2, options);
    for (hoenn::Player p : {hoenn::Player::P1, hoenn::Player::P2}) {
      std::array<uint8_t, hoenn::protocol::MAX_LOG_SIZE> copy;
      std::memcpy(copy.data(), buffer.data(), writer.pos);
      const size_t n = view[size_t(p)].apply({copy.data(), writer.pos});
      tokenize({copy.data(), n}, p, chunk[size_t(p)]);
      if (track) {
        std::vector<Obs> obs = split({copy.data(), n});
        bk[size_t(p)].update(obs, history[size_t(p)]);
        history[size_t(p)].push_back(std::move(obs));
        if (keep_after) after[size_t(p)].push_back(bk[size_t(p)]);
      }
      request[size_t(p)] = over() ? RequestData{} : request_data(battle, p, result);
    }
    chosen[0] = chosen[1] = false;
  }
};

} // namespace birch
