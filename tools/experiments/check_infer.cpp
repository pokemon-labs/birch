// src/infer/net.hpp against CausalActor (draft, 2026-11-09): reads the
// weights and a dump that tests/py/test_infer.py writes from self-play
// games, runs each decision through a Session per (battle, player, game),
// and compares the log-probabilities (logits less their log-sum-exp) and
// value logits with torch's.
//
//   check_infer WEIGHTS DUMP [TOLERANCE]
//
// DUMP: u32 decisions, then per decision u32 battle, u8 player, u32 game,
// u32 token count, the tokens (i16 COLUMNS each), the request (i16
// REQUEST_FIELDS), the state (i16 STATE_FIELDS), u8 n, the choices (u8
// CHOICES), torch's log-probabilities (f32 n) and value logits (f32 3). Prints the
// largest difference; exits 1 past TOLERANCE (1e-4 by default).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>

#include "infer/net.hpp"

using namespace birch;

static std::vector<uint8_t> slurp(const char* path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error(std::string("can't read ") + path);
  return {std::istreambuf_iterator<char>(f), {}};
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: check_infer WEIGHTS DUMP [TOLERANCE]\n");
    return 2;
  }
  const double tol = argc > 3 ? std::atof(argv[3]) : 1e-4;
  const std::vector<uint8_t> wb = slurp(argv[1]);
  const infer::Weights w = infer::Weights::parse(wb);
  const infer::Net net(w);
  const std::vector<uint8_t> db = slurp(argv[2]);
  size_t at = 0;
  auto take = [&](void* out, size_t k) {
    if (at + k > db.size()) throw std::runtime_error("dump truncated");
    std::memcpy(out, db.data() + at, k);
    at += k;
  };
  auto u32 = [&] {
    uint32_t v;
    take(&v, 4);
    return v;
  };
  const uint32_t D = u32();
  std::map<std::pair<uint32_t, uint8_t>, std::pair<uint32_t, std::unique_ptr<infer::Session>>> sessions;
  double worst = 0;
  size_t compared = 0;
  for (uint32_t i = 0; i < D; i++) {
    const uint32_t battle = u32();
    uint8_t player;
    take(&player, 1);
    const uint32_t game = u32();
    std::vector<Token> tokens(u32());
    take(tokens.data(), tokens.size() * sizeof(Token));
    int16_t request[REQUEST_FIELDS], state[STATE_FIELDS];
    take(request, sizeof(request));
    take(state, sizeof(state));
    uint8_t n, choices[infer::CHOICES];
    take(&n, 1);
    take(choices, sizeof(choices));
    float logits[infer::CHOICES], value[3];
    take(logits, 4 * size_t(n));
    take(value, sizeof(value));
    auto& s = sessions[{battle, player}];
    if (!s.second || s.first != game) s = {game, std::make_unique<infer::Session>(net)};
    const infer::Output o = s.second->decide(tokens, request, state, choices, n);
    float top = -INFINITY, sum = 0;
    for (int k = 0; k < n; k++) top = std::max(top, o.logits[size_t(k)]);
    for (int k = 0; k < n; k++) sum += std::exp(o.logits[size_t(k)] - top);
    for (int k = 0; k < n; k++) {
      const float lp = o.logits[size_t(k)] - top - std::log(sum);
      worst = std::max(worst, double(std::fabs(lp - logits[k])));
    }
    for (int k = 0; k < 3; k++) worst = std::max(worst, double(std::fabs(o.value[size_t(k)] - value[k])));
    compared++;
  }
  if (at != db.size()) throw std::runtime_error("dump: trailing bytes");
  std::printf("check_infer: %zu decisions, %zu sessions, max |difference| %.3g (tolerance %.3g)\n", compared,
              sessions.size(), worst, tol);
  return worst <= tol && compared > 0 ? 0 : 1;
}
