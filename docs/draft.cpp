#include <array>
#include <cassert>
#include <cstdint>
#include <span>
#include <utility>

using Log = char *;
using ___ = int;
using Battle = ___;
using Side = ___;
using Stats = ___;
using Durations = ___;
using Choices = ___;
using Result = ___;
using Item = int;
using Species = int;
using Ability = int;
using Move = int;
using Player = int;

// WLOG every trajectory has both sides pokemon[] ordered the same as they we
// switched in for the first time. At least the parts mons that were switched in
// are

// end Hoenn

struct Request {};

// end showdown

enum class View {
  omni = 0,
  p1 = 1,
  p2 = 2,
  spec = 3,
};

template <View view> struct Observation {};

template <View view> using History = std::span<Observation<view>>;

// Observation is a distillation of each log message.

struct Model {
  bool operator<=(const Model &) const;
  bool operator==(const Model &) const = default;
  // updates are order preserving and consistent
  // this is what allows for bootstrapping
  // where we call update over the whole history but starting from the most
  // recent model.
  template <View view>
  void update(Observation<view> latest, History<view> history);
  // we also assume bootstrapping will become stationary
};

// end Observation

// factories
template <View view> struct PlayerObs {
  using Obs = Observation<view>;
  struct UsChangeHP : Obs {
    int new_hp;
    // src etc w/e
  };

  struct FoeChangeHP : Obs {
    int new_percent;
  };
  // ...

  struct ServerObs {
    using Obs = Observation<View::omni>;
    struct ChangeHP {
      Player p1;
      int new_hp;
    };
    // ...
  };
  // we dont care about Spec obs
};

// now our coarse model information
using Handle = std::pair<uint8_t, uint8_t>;
// idk if we even need these
namespace Handles {
// hardcoded wrt hoenn sides. In showdown play we may be either p1 or p2.
// numbers correspond to index. TODO
constexpr Handle H_1_1{0, 0};
// ...
constexpr Handle H_2_6{1, 5};
} // namespace Handles

template <typename T> struct Known {
  T data = Unknown;
  static constexpr T Unknown = 255; // dummy
  bool operator<=(const Known &other) const {
    return data == Unknown || data == other.data;
  }
  bool operator==(const Known &) const = default;
};

struct CoarseStats {
  bool operator<=(const CoarseStats &) const {
    // returns true if left is looser than right
    // Your coarse stats just has min max t right? This just checks that lefts
    // bounds contain rights then.
    return false;
  }
  bool operator==(const CoarseStats &) const = default;
};

struct MoveSlot {
  // we agreed on this but idr it was something like:
  Known<Move> id;
  int start;
  int pp_used;
  // ...
};

struct MoveSet {
  std::array<MoveSlot, 4> data;

  bool operator<=(const MoveSet &other) const {
    // each ms in data is <= some ms in other
    return false;
  }
};

// This data does not change besides
struct Slot {
  Known<Species> species; // null is unrevealed and None is revealed to be
                          // missing (showdowns teamsize message)
  // just make the tail of the Source data None when teamsize < 6.
  Known<Item> item;
  Known<Ability> ability;
  std::array<MoveSet, 4> moves;
  CoarseStats stats;
};

// hoenn battle order
struct Source {
  std::array<std::array<Slot, 6>, 2> data;
};

struct Pokemon {
  Handle item_handle;
};

struct ActivePokemon {
  Handle ability_handle;
  Handle stats_handle;
  // cant use a handle for this because we can diverge from the stored we copied
  // them from. They are independent.
  std::array<MoveSet, 4> moves;
};

// bench pokemon can have field values who's truthiness comes from another
// pokemon e.g. trick, skill swap
struct Target {
  std::array<std::array<Handle, 6>, 2> data;
};

struct BattleModelData {
  Source source;
  std::array<std::array<Pokemon, 6>, 2> pokemon;
  std::array<ActivePokemon, 2> active;

  auto &item(auto player, auto index) {
    auto handle = pokemon[player][index].item_handle;
    return source.data[handle.first - 1][handle.second - 1].item;
  }
  auto &ability(auto player, auto index) {
    return source.data[player][index].ability;
  }
  auto &active_ability(auto player) {
    auto handle = active[player].ability_handle;
    return source.data[handle.first - 1][handle.second - 1].ability;
  }
};

// So sides[0].pokemon[1]'s ability data is stored at Source.data[0][1];
// but its item is stored at Source.data[h.first - 1][h.second - 1] where h =
// Target.data[0][1]

// network input necessarily drops showdown and hoenn's mirroring side
// convention
struct AuxInput {
  struct Player {};
  struct Foe {};
  Player player;
  Foe foe;
};

template <bool enabled> struct Public;

template <> struct Public<false> {};

template <> struct Public<true> {
  // dont write to say the pokemon's item fields because that info is gotten
  // from BattleModelData everything else goes here, and its mostly
  // maintainence: order bytes, percent also goes here since thats just
  // maintenance as well. The determinize function has to be sure not to just
  // copy it
  Battle battle;
  Durations durations;
  Result result;

  template <View view> void update(std::span<Observation<view>>);

  void update(Request request, int player);
};

// distillation of private info (public and private histories) that produces
// input and battle
template <bool stores_public = false>
struct Private : public Public<stores_public> {

  View player; // omni invalid. we can be p1 or p2 in showdown

  // This persists when we go back to turn 0 to re process logs and requests
  Source source;
  Target target;
  // Side side;
  // some things are unambiguous and a matter of bookeeping: boosts, status (not
  // sleep duration)

  Private() = delete;
  Private(View);

  // update from log

  void update(View view, char *log) {
    if (view == View::omni) [[likely]] { // RL is where the compute goes
                                         // self-play
                                         // dont update battle
    } else if (view == player) {
      // showdown
    } else {
      assert(false);
    }
  };

  // updates from request: showdown
  void update(Request);
  // update from 'request': self-play
  // maybe this doesn't even touch side member since it
  void update(Battle, Durations, Choices, Result);

  // unused by RL cus no search
  Battle determinize(auto &prng);
  AuxInput get_inputs();

  bool operator<=(const Private &) const { return false; }
};

char *parse(char *omniscient, View view);

// RL only
struct TwoPlayer {
  Private<> private_[2];
  Battle public_;

  // slow but proper, this is what would happen if this was on showdown and both
  // sides were the bot.
  void update(char *omniscient) {
    char *p1_log = parse(omniscient, View::p1);
    char *p2_log = parse(omniscient, View::p2);
    private_[0].update(View::p1, p1_log);
    private_[1].update(View::p2, p2_log);
  }

  // faster for RL but produces worst targets

  void update_fast(char *log) {
    private_[0].update(View::omni, log);
    private_[1].update(View::omni, log);
  }
};

// keep a no-op. This file is for interface and syntax correctness is all we
// need
int main() { return 0; }
