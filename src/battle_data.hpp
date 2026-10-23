// One battle as a Showdown server runs it (draft, 2026-10-23): each player
// chooses on its own (`choose`, Showdown's side.choose), and the update runs
// once both have a valid choice. The requests are Showdown's
// (request_data.hpp), and `choices` is what they allow, so a choice can be
// hidden-illegal: a switch under a trap the player can't see, a move under
// the foe's Imprison. hoenn has no such choice, so `choose` answers it as
// Showdown does (side.ts:731-760, 985-1000): an error, and the player's
// request updated to rule it out, with no update and nothing for the foe.
//
// Each player reads its own view of the log (view.hpp's View, Showdown's
// stream for that player): each update's bytes are rewritten per player and
// tokenized into `chunk[p]`, the tokens since p last chose.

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
#include "request_data.hpp"
#include "tokens.hpp"

namespace birch {

using namespace hoenn;

using Logged = Options<protocol::FixedLog, NullChance, NullCalc>;

// What the request allows `player`: Showdown's legal choices.
inline uint8_t choices(const Battle& battle, const RequestData& q, Player player,
                       std::span<Choice, MAX_CHOICES> out) {
  uint8_t n = 0;
  const auto switches = [&] {
    const Side& side = battle.side(player);
    for (uint8_t s = 2; s <= 6; s++) {
      const Pokemon& p = side.get(s);
      if (p.species != Species::None && !p.fainted()) out[n++] = Choice::swap(s);
    }
  };
  switch (q.kind) {
  case RequestData::Wait: out[n++] = Choice::pass(); break;
  case RequestData::Switch: switches(); break;
  case RequestData::Move_:
    if (q.active.locked) {
      out[n++] = Choice::move(0);
      break;
    }
    for (uint8_t i = 0; i < 4; i++) {
      const RequestData::ActiveMove& m = q.active.moves[i];
      if (m.id != Move::None && !m.disabled) out[n++] = Choice::move(uint8_t(i + 1));
    }
    if (n == 0) out[n++] = Choice::move(0); // Struggle
    if (!q.active.trapped) switches();
    break;
  }
  assert(n >= 1);
  return n;
}

struct BattleData {
  enum Chosen : uint8_t { Error, Held, Advanced, Ended };

  Battle battle;
  std::array<uint8_t, protocol::MAX_LOG_SIZE> buffer;
  protocol::Writer writer;
  Logged options;
  protocol::View view[2];
  Result result;
  RequestData request[2];
  Choice pending[2];
  bool chosen[2];
  // The server's: a request handed out and not yet answered.
  bool asked[2];
  std::vector<Token> chunk[2];

  BattleData() = default;
  // `options` points at `writer`.
  BattleData(const BattleData&) = delete;
  BattleData& operator=(const BattleData&) = delete;

  // Starts `b` (turn 0): the leads come in and the first requests go out.
  void reset(const Battle& b) {
    battle = b;
    writer = {buffer.data(), buffer.size(), 0};
    options = Logged{protocol::fixed_log(writer), {}, {}};
    for (auto& c : chunk) c.clear();
    view[0] = {Player::P1};
    view[1] = {Player::P2};
    asked[0] = asked[1] = false;
    advance(Choice::pass(), Choice::pass());
  }

  bool over() const { return result.over(); }

  // Whether `player` has a request to answer: not Wait, and no choice held.
  bool needs_choice(Player p) const {
    const size_t i = size_t(p);
    return !over() && !chosen[i] && request[i].kind != RequestData::Wait;
  }

  // Showdown's side.choose: `c` must be one of choices().
  Chosen choose(Player p, Choice c) {
    const size_t i = size_t(p);
    assert(needs_choice(p));
    std::array<Choice, MAX_CHOICES> legal{};
    const uint8_t n = hoenn::choices(battle, p, result.request(p), legal);
    bool ok = false;
    for (uint8_t k = 0; k < n; k++) ok |= legal[k] == c;
    if (!ok) {
      RequestData::Active& a = request[i].active;
      if (c.type() == Choice::Switch) {
        assert(a.maybe_trapped);
        a.trapped = true;
        a.maybe_trapped = false;
      } else {
        assert(c.type() == Choice::Move && c.data() >= 1 && a.maybe_disabled);
        a.moves[c.data() - 1].disabled = true;
      }
      request[i].update = true;
      return Error;
    }
    pending[i] = c;
    chosen[i] = true;
    const size_t j = 1 - i;
    if (request[j].kind == RequestData::Wait) {
      pending[j] = Choice::pass();
      chosen[j] = true;
    }
    if (!chosen[j]) return Held;
    advance(pending[0], pending[1]);
    return over() ? Ended : Advanced;
  }

 private:
  void advance(Choice c1, Choice c2) {
    writer.reset();
    result = update(battle, c1, c2, options);
    for (Player p : {Player::P1, Player::P2}) {
      std::array<uint8_t, protocol::MAX_LOG_SIZE> copy;
      std::memcpy(copy.data(), buffer.data(), writer.pos);
      const size_t n = view[size_t(p)].apply({copy.data(), writer.pos});
      tokenize({copy.data(), n}, p, chunk[size_t(p)]);
      request[size_t(p)] = over() ? RequestData{} : request_data(battle, p, result);
    }
    chosen[0] = chosen[1] = false;
  }
};

} // namespace birch
