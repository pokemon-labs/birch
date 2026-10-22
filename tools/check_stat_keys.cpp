// The stat keys' ability and item lists (model/stats_fine.hpp, ability_class
// and item_class) against hoenn: a key folds an ability or item to None
// when it doesn't act on that stat, so swapping it for its class must never
// change what the stat's evidence reads. On random battle states:
//   - a hit's damage before the roll, from the attacker's Atk or SpA key and
//     the defender's Def or SpD key, every ability and every item on each
//     side (the other side's ability and item random, so effects across
//     sides show up);
//   - the two Speeds GetWhoStrikesFirst compares, from the Spe key.
// Hits that matchup() stops (an immunity, Wonder Guard) have no damage line
// and are skipped, as are variants whose hit reads the other stat. Each ability or item whose value differs from its
// class's is reported with a count and one example.
//
//   check_stat_keys [STATES] [SEED]
#include "model/stats_fine.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>

#include "data/display.hpp"
#include "mechanics.hpp"
#include "helpers.hpp"

using namespace birch;
using namespace hoenn;

namespace {

std::mt19937_64 rng;

template <typename T> T pick(int n, int lo = 0) { return T(lo + int(rng() % uint64_t(n - lo))); }

void switch_in(Side& side) {
  const Pokemon& p = side.get(1);
  ActivePokemon& a = side.active;
  a = ActivePokemon{};
  a.stats = p.stats;
  a.species = p.species;
  a.types[0] = p.types[0];
  a.types[1] = p.types[1];
  a.ability = p.ability;
  for (int i = 0; i < 4; i++) a.moves[i] = p.moves[i];
}

Status random_status() {
  switch (rng() % 6) {
  case 0: return Status::brn();
  case 1: return Status::par();
  case 2: return Status::psn();
  case 3: return Status::slp(2);
  default: return Status::none();
  }
}

// A random battle state at turn 1 with both actives in, or none.
std::optional<Battle> random_battle() {
  helpers::Pokemon p[2];
  for (helpers::Pokemon& x : p) {
    x.species = pick<Species>(SPECIES, 1);
    x.moves[0] = Move::Tackle;
    x.ability = get(x.species).abilities[0];
    x.level = rng() % 4 ? 100 : uint8_t(1 + rng() % 100);
    x.nature = pick<Nature>(NATURES);
    for (uint16_t* s : {&x.ivs.hp, &x.ivs.atk, &x.ivs.def, &x.ivs.spe, &x.ivs.spa, &x.ivs.spd}) *s = uint16_t(rng() % 32);
  }
  std::optional<Battle> b = helpers::init_battle(rng(), std::span(&p[0], 1), std::span(&p[1], 1));
  if (!b) return b;
  b->turn = 1;
  for (Side& s : b->sides) {
    switch_in(s);
    Pokemon& m = s.get(1);
    m.ability = s.active.ability = pick<Ability>(ABILITIES);
    m.item = pick<Item>(ITEMS);
    m.status = random_status();
    if (rng() % 2) m.hp = uint16_t(1 + rng() % m.stats.hp);
    s.active.boosts.atk = int8_t(int(rng() % 13) - 6);
    s.active.boosts.def = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spe = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spa = int8_t(int(rng() % 13) - 6);
    s.active.boosts.spd = int8_t(int(rng() % 13) - 6);
    if (rng() % 4 == 0) s.conditions.reflect = 5;
    if (rng() % 4 == 0) s.conditions.light_screen = 5;
    s.active.volatiles.charged_up = rng() % 8 == 0;
    s.active.volatiles.mud_sport = rng() % 8 == 0;
    s.active.volatiles.water_sport = rng() % 8 == 0;
  }
  b->field.weather = pick<Weather>(5);
  b->field.weather_turns = b->field.weather == Weather::None ? 0 : 5;
  if (!b->valid()) return std::nullopt;
  return b;
}

// A damaging move with its table power and type, no crit.
Hit random_hit() {
  for (;;) {
    const Move m = pick<Move>(CARTRIDGE_MOVES, 1);
    if (get(m).bp <= 1 || m == Move::BeatUp) continue;
    return Hit::of(m);
  }
}

struct Report {
  uint64_t count = 0;
  std::string example;
};
std::map<std::string, Report> reports;
uint64_t compared = 0;

void report(const std::string& what, const std::string& example) {
  Report& r = reports[what];
  if (r.count++ == 0) r.example = example;
}

std::string name(Ability a) { return a == Ability::None ? "None" : std::string(display::ABILITY_NAMES[uint8_t(a)]); }
std::string name(Item i) { return i == Item::None ? "None" : std::string(display::ITEM_NAMES[uint8_t(i)]); }
std::string name(Species s) { return std::string(display::SPECIES_NAMES[uint16_t(s)]); }
const char* stat_name(StatId s) {
  static const char* n[] = {"HP", "Atk", "Def", "Spe", "SpA", "SpD"};
  return n[uint8_t(s)];
}

// The hit the move makes in battle b: Weather Ball's type and power follow
// the effective weather, which an ability can change (hoenn's
// tools/check_damage.cpp, resolve).
Hit resolve(const Battle& b, Hit h) {
  if (get(h.move).effect != hoenn::Effect::WeatherBall) return h;
  switch (detail::effective_weather(b)) {
  case Weather::Rain: h.type = Type::Water; break;
  case Weather::Sun: h.type = Type::Fire; break;
  case Weather::Sandstorm: h.type = Type::Rock; break;
  case Weather::Hail: h.type = Type::Ice; break;
  case Weather::None: return h;
  }
  h.power = uint16_t(h.power * 2);
  return h;
}

// The hit's damage, or UINT32_MAX when it doesn't land.
uint32_t hit_damage(const Battle& b, Hit h) {
  h = resolve(b, h);
  if (matchup(b, Player::P1, h) & MoveResult::NO_EFFECT) return UINT32_MAX;
  return damage(b, Player::P1, h);
}

void set_ability(Battle& b, Player p, Ability a) { b.side(p).active.ability = b.side(p).get(1).ability = a; }

// Every ability and item on side p against its class for stat s, with
// value(b) what the stat's evidence reads.
template <typename F> void sweep(const Battle& base, Player p, StatId s, const char* role, F value) {
  const Species sp = base.side(p).get(1).species;
  for (uint8_t i = 0; i < ABILITIES; ++i) {
    const Ability a = Ability(i), c = ability_class(s, a);
    if (a == c) continue;
    Battle x = base, y = base;
    set_ability(x, p, a);
    set_ability(y, p, c);
    const uint32_t vx = value(x), vy = value(y);
    if (vx == UINT32_MAX || vy == UINT32_MAX) continue;
    ++compared;
    if (vx != vy)
      report(std::string(role) + " " + stat_name(s) + " ability " + name(a),
             name(sp) + ": " + std::to_string(vx) + " vs " + std::to_string(vy) + " as " + name(c));
  }
  for (uint8_t i = 0; i < ITEMS; ++i) {
    const Item it = Item(i), c = item_class(s, it, sp);
    if (it == c) continue;
    Battle x = base, y = base;
    x.side(p).get(1).item = it;
    y.side(p).get(1).item = c;
    const uint32_t vx = value(x), vy = value(y);
    if (vx == UINT32_MAX || vy == UINT32_MAX) continue;
    ++compared;
    if (vx != vy)
      report(std::string(role) + " " + stat_name(s) + " item " + name(it),
             name(sp) + ": " + std::to_string(vx) + " vs " + std::to_string(vy) + " as " + name(c));
  }
}

} // namespace

int main(int argc, char** argv) {
  const long states = argc > 1 ? std::atol(argv[1]) : 100000;
  rng.seed(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
  long built = 0;
  while (built < states) {
    const std::optional<Battle> b = random_battle();
    if (!b) continue;
    ++built;
    // Weather Ball half the time, since the weather is where abilities reach
    // across stats.
    Hit h = rng() % 2 ? random_hit() : Hit::of(Move::WeatherBall);
    h.crit = rng() % 4 == 0;
    const bool physical = resolve(*b, h).type < Type::Mystery;
    // A variant whose hit reads the other stat (Weather Ball once the weather
    // changes) is that stat's evidence, not this one's.
    const auto dmg = [&](const Battle& x) {
      return (resolve(x, h).type < Type::Mystery) == physical ? hit_damage(x, h) : UINT32_MAX;
    };
    sweep(*b, Player::P1, physical ? StatId::Atk : StatId::SpA, "attacker", dmg);
    sweep(*b, Player::P2, physical ? StatId::Def : StatId::SpD, "defender", dmg);
    // The order reads both Speeds, and one side's ability can change the
    // other's (Cloud Nine against Swift Swim).
    const auto order = [](const Battle& x) {
      return detail::speed(x, Player::P1) << 16 | detail::speed(x, Player::P2);
    };
    sweep(*b, Player::P1, StatId::Spe, "speed", order);
  }
  std::printf("%ld states, %llu comparisons\n", built, (unsigned long long)compared);
  for (const auto& [what, r] : reports)
    std::printf("  %-40s %8llu  e.g. %s\n", what.c_str(), (unsigned long long)r.count, r.example.c_str());
  std::printf(reports.empty() ? "ok\n" : "FAIL: %zu abilities or items act outside their class\n", reports.size());
  return reports.empty() ? 0 : 1;
}
