// What Showdown's teambuilder calls useful, for gen 3 singles. From the
// client (smogon/pokemon-showdown-client): items from the switch in
// build-tools/build-indexes, moves from moveIsNotUseless in
// play.pokemonshowdown.com/src/battle-dex-search.ts, both evaluated against
// the server hoenn pins (tools/criteria.toml). Hints about what players pick,
// not rules: nothing here is a format ban.

#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>

#include "data.hpp"
#include "model/move_obs.hpp"

namespace birch {

// The teambuilder's item headers, best first. Unlisted: not offered in gen 3
// (Showdown marks it nonstandard), and None and KnockedOff.
enum class ItemTier : uint8_t {
  Popular,
  Items,
  PokemonSpecific,
  UsuallyUseless,
  Useless,
  Unlisted,
};

// Hardcoded: the client's switch depends only on the generation and the
// format type (doubles, Metronome, National Dex), never on the set.
constexpr ItemTier item_tier(hoenn::Item item) {
  using hoenn::Item;
  switch (item) {
  case Item::ChoiceBand:
  case Item::Leftovers:
  case Item::LumBerry:
  case Item::SalacBerry:
    return ItemTier::Popular;

  case Item::DeepSeaScale:
  case Item::DeepSeaTooth:
  case Item::LightBall:
  case Item::LuckyPunch:
  case Item::MetalPowder:
  case Item::SoulDew:
  case Item::Stick:
  case Item::ThickClub:
    return ItemTier::PokemonSpecific;

  case Item::AguavBerry:
  case Item::AspearBerry:
  case Item::CheriBerry:
  case Item::FigyBerry:
  case Item::FocusBand:
  case Item::IapapaBerry:
  case Item::MachoBrace:
  case Item::MagoBerry:
  case Item::MentalHerb:
  case Item::OranBerry:
  case Item::PechaBerry:
  case Item::PersimBerry:
  case Item::RawstBerry:
  case Item::SitrusBerry:
  case Item::WikiBerry:
    return ItemTier::UsuallyUseless;

  case Item::DragonScale:
  case Item::UpGrade:
    return ItemTier::Useless;

  case Item::None:
  case Item::BerryJuice:
  case Item::EnigmaBerry:
  case Item::ExpShare:
  case Item::SootheBell:
  case Item::AmuletCoin:
  case Item::CleanseTag:
  case Item::SmokeBall:
  case Item::Everstone:
  case Item::LuckyEgg:
  case Item::KnockedOff:
    return ItemTier::Unlisted;

  // Other is mostly Useless (balls, stones, fossils, flavour berries), but
  // Grepa and Kelpsy Berry are Items: it takes the best of its members.
  case Item::Other:
  default:
    return ItemTier::Items;
  }
}

namespace detail {

constexpr bool has(const MoveObs& moves, hoenn::Move m) { return moves[m] != Knows::CantHave; }

template <size_t N> constexpr bool listed(const hoenn::Move (&list)[N], hoenn::Move m) {
  return std::find(std::begin(list), std::end(list), m) != std::end(list);
}

// The client's lists, cut to the moves gen 3 has.
using enum hoenn::Move;
inline constexpr hoenn::Move GOOD_STATUS_MOVES[] = {
    AcidArmor, Agility, Aromatherapy, BatonPass, BellyDrum, BulkUp, CalmMind, Curse, DestinyBond,
    Detect, Disable, DragonDance, Encore, Glare, Haze, HealBell, LeechSeed, LightScreen,
    LovelyKiss, MagicCoat, Memento, MilkDrink, Moonlight, MorningSun, PainSplit, PerishSong,
    Protect, Recover, Reflect, Rest, Roar, SlackOff, SleepPowder, SleepTalk, SoftBoiled, Spikes,
    Spore, Substitute, SwordsDance, Synthesis, TailGlow, Taunt, ThunderWave, Toxic, Transform,
    Trick, Whirlwind, WillOWisp, Wish, Yawn,
};
inline constexpr hoenn::Move GOOD_WEAK_MOVES[] = {
    Bonemerang, Endeavor, Facade, Frustration, GigaDrain, IcicleSpear, KnockOff, LowKick,
    MachPunch, NightShade, Pursuit, QuickAttack, RapidSpin, Return, RockBlast, SeismicToss,
    SuperFang, WeatherBall,
};
inline constexpr hoenn::Move BAD_STRONG_MOVES[] = {
    CrushClaw, DreamEater, EggBomb, HyperBeam, HyperFang, MegaKick, MegaPunch, MuddyWater,
    SelfDestruct, SkyUppercut, Slam, Strength, Submission, TakeDown, Thrash, Uproar,
};

} // namespace detail

// The client's moveIsNotUseless at gen 3 in singles, for a set of `species`
// with `ability`. `movepool` is every move the species can learn, as MightHave
// (the client passes the whole movepool, not the set's four moves). Item is
// left out: no gen 3 item changes the answer. Cases whose answer is fixed at
// gen 3 are resolved; the client's condition is noted where it isn't obvious.
//
// Only Solar Beam, Headbutt and Petal Dance read the ability. Without
// use_ability those three are always useful and `ability` is ignored, so the
// answer depends on the species alone (with use_ability it differs only for
// Seedot's line and Dunsparce).
template <bool use_ability = false>
constexpr bool move_not_useless(hoenn::Move move, hoenn::Species species,
                                const MoveObs& movepool,
                                hoenn::Ability ability = hoenn::Ability::None) {
  using hoenn::Ability;
  using hoenn::Type;
  using namespace detail;
  const auto& sp = hoenn::get(species);
  const auto& m = movepool;

  switch (move) {
  case FakeOut: return true; // not Sheer Force
  case SolarBeam:
    return !use_ability || ability == Ability::Drought || ability == Ability::Chlorophyll;
  case DynamicPunch:
  case GrassWhistle:
  case Sing: return false; // No Guard
  case AerialAce: return false; // Technician, Tough Claws
  case AncientPower: return true; // or no Power Gem
  case Barrier: return !has(m, AcidArmor);
  case BellyDrum: return has(m, ExtremeSpeed);
  case BulletSeed: return false; // Skill Link, Technician
  case Counter:
  case MirrorCoat: return sp.stats.hp >= 65;
  case FutureSight: return false; // gen > 5
  case Headbutt: return !use_ability || ability == Ability::SereneGrace;
  case HiddenPowerElectric: return !has(m, ThunderPunch) && !has(m, Thunderbolt);
  case HiddenPowerFighting: return !has(m, BrickBreak);
  case HiddenPowerFire: return !has(m, FirePunch) && !has(m, Flamethrower);
  case HiddenPowerGrass: return !has(m, LeafBlade);
  case HiddenPowerIce: return !has(m, IceBeam) && !has(m, IcePunch);
  case HiddenPowerFlying: return !has(m, DrillPeck);
  case HiddenPowerBug: return !has(m, Megahorn);
  case HiddenPowerPsychic: return species == hoenn::Species::Unown;
  case Hypnosis: return !has(m, SleepPowder);
  case IcePunch: return true; // no Ice Spinner
  case IcicleSpear: return false; // gen > 3
  case IcyWind: return false; // Keldeo, or doubles
  case IronDefense: return !has(m, AcidArmor) && !has(m, Barrier);
  case IronTail: return false; // gen > 5
  case JumpKick: return !has(m, HiJumpKick);
  case LeafBlade: return true;
  case LeechLife: return false; // gen > 6
  case MagicCoat: return false; // gen > 3
  case NaturePower: return false; // gen 5
  case NeedleArm: return true; // gen < 4
  case Outrage: return false; // gen > 3
  case PetalDance: return !use_ability || ability == Ability::OwnTempo;
  case PoisonFang: return sp.types[0] == Type::Poison || sp.types[1] == Type::Poison;
  case RainDance: return true; // gen < 4
  case Refresh: return !has(m, Aromatherapy) && !has(m, HealBell);
  case RockTomb: return false; // Technician
  case SelfDestruct: return !has(m, Explosion);
  case ShadowPunch: return false; // Iron Fist
  case SkyUppercut: return true; // gen < 4
  case SteelWing: return true; // no Iron Head
  case StunSpore: return !has(m, ThunderWave);
  case SunnyDay: return true; // gen < 4
  case Teleport: return false; // gen > 7
  case Thief: return false; // gen 2
  case TriAttack: return false; // gen > 3
  case WaterPulse: return false; // Mega Launcher, Technician
  case ZapCannon: return !has(m, ThunderWave); // or No Guard
  default: break;
  }

  // The client's tail: by category, then base power, then flags. Showdown's
  // Status moves are the ones with 0 power in hoenn; its charge moves are the
  // two-turn ones (Power Herb doesn't exist yet). Spit Up has 0 power in
  // Showdown, 100 in hoenn.
  const auto& d = hoenn::get(move);
  if (d.bp == 0) return listed(GOOD_STATUS_MOVES, move);
  if (d.bp < 75 || move == SpitUp) return listed(GOOD_WEAK_MOVES, move);
  using hoenn::Effect;
  switch (d.effect) {
  case Effect::RazorWind:
  case Effect::SkullBash:
  case Effect::SkyAttack:
  case Effect::SolarBeam:
  case Effect::SemiInvulnerable:
  case Effect::Recharge: return false;
  default: return !listed(BAD_STRONG_MOVES, move);
  }
}

} // namespace birch
