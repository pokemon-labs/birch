// Obs: one message of hoenn's binary log, as the Writer wrote it: its
// ArgType and its fields (protocol.hpp's encodings), zero-padded to the
// longest message. An update is a std::vector<Obs>, its messages in order
// with no terminating None; a log is a sequence of updates.
//
// Obs don't know whose view the bytes are (the user's, 2026-10-23). The
// views differ only in the other side's HP (hp/max becomes percent/100) and
// the other side's Pressure being dropped (view.hpp), so the same rules read
// every view, and a model takes whatever HP the message shows. The fixed size
// is what lets a rule look back through the history, which the variable-size
// bytes can't be walked in.

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "protocol.hpp"

namespace birch {

struct Obs {
  // The longest message after its ArgType: Switch and Drag.
  static constexpr size_t MAX_SIZE = 11;

  hoenn::protocol::ArgType type = hoenn::protocol::ArgType::None;
  uint8_t data[MAX_SIZE] = {};

  constexpr size_t size() const { return hoenn::protocol::message_size(type, data); }

  constexpr uint8_t u8(size_t at) const {
    assert(at < MAX_SIZE);
    return data[at];
  }
  constexpr uint16_t u16(size_t at) const {
    assert(at + 2 <= MAX_SIZE);
    return uint16_t(data[at] | data[at + 1] << 8);
  }
  constexpr hoenn::ID id(size_t at) const { return hoenn::ID{u8(at)}; }
  constexpr hoenn::Move move(size_t at) const { return hoenn::Move(u16(at)); }

  friend constexpr bool operator==(const Obs&, const Obs&) = default;
};

static_assert(sizeof(Obs) == 12);
static_assert(std::is_trivially_copyable_v<Obs>);

// Appends one update's messages, up to the terminating None (or the end of
// `bytes`).
inline void split(std::span<const uint8_t> bytes, std::vector<Obs>& out) {
  using hoenn::protocol::ArgType;
  size_t pos = 0;
  while (pos < bytes.size()) {
    Obs o;
    o.type = ArgType(bytes[pos++]);
    if (o.type == ArgType::None) return;
    const size_t n = hoenn::protocol::message_size(o.type, bytes.data() + pos);
    assert(n <= Obs::MAX_SIZE && pos + n <= bytes.size());
    std::memcpy(o.data, bytes.data() + pos, n);
    pos += n;
    out.push_back(o);
  }
}

inline std::vector<Obs> split(std::span<const uint8_t> bytes) {
  std::vector<Obs> out;
  split(bytes, out);
  return out;
}

} // namespace birch
