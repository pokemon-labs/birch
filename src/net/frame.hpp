// The byte-level pieces of the Showdown client's network layer (2026-11-09),
// with no I/O and no dependencies, so check_net_frames tests them offline:
//
//   - Url / parse_url: ws, wss, http, https URLs (host, port, path; no
//     userinfo, IPv6 literals or fragments);
//   - form_encode: application/x-www-form-urlencoded bodies (the login POST);
//   - base64 (the WebSocket handshake key and accept);
//   - HttpParser: an HTTP/1.1 response, fed bytes as they arrive: the status
//     line and headers, then a body by Content-Length, chunked transfer
//     coding, or up to the connection's close (`finish`); `head_only` stops
//     after the headers (the WebSocket upgrade, whose leftover bytes are
//     already frames);
//   - WebSocket frames (RFC 6455): encode_frame (a client's frames are
//     masked), FrameReader (fed bytes, yields frames; server frames are
//     unmasked, a masked one is unmasked too), Assembler (fragments into
//     messages; control frames pass through).
//
// Skipped: HTTP trailers' contents (read and dropped), chunk extensions
// (ignored), 1xx responses before the real one (an upgrade's 101 is the one
// wanted), WebSocket extensions (none are offered, so none may arrive: RSV
// bits are an error), UTF-8 validation of text messages.

#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace birch::net {

// ------------------------------------------------------------------ URLs

struct Url {
  bool tls = false;      // wss or https
  bool websocket = false;
  std::string host;
  uint16_t port = 0;
  std::string path = "/";  // with the query, if any
};

inline std::optional<Url> parse_url(std::string_view s) {
  Url u;
  auto scheme_end = s.find("://");
  if (scheme_end == std::string_view::npos) return std::nullopt;
  std::string scheme(s.substr(0, scheme_end));
  for (auto& c : scheme) c = char(std::tolower(uint8_t(c)));
  if (scheme == "ws") u.websocket = true;
  else if (scheme == "wss") u.websocket = u.tls = true;
  else if (scheme == "https") u.tls = true;
  else if (scheme != "http") return std::nullopt;
  s.remove_prefix(scheme_end + 3);
  auto path_at = s.find_first_of("/?#");
  std::string_view auth = s.substr(0, path_at);
  std::string_view rest = path_at == std::string_view::npos ? std::string_view{} : s.substr(path_at);
  if (auth.empty() || auth.find('@') != std::string_view::npos || auth.front() == '[') return std::nullopt;
  auto colon = auth.rfind(':');
  u.port = u.tls ? 443 : 80;
  if (colon != std::string_view::npos) {
    std::string_view p = auth.substr(colon + 1);
    if (p.empty() || p.size() > 5 || !std::all_of(p.begin(), p.end(), [](char c) { return c >= '0' && c <= '9'; }))
      return std::nullopt;
    unsigned long v = std::strtoul(std::string(p).c_str(), nullptr, 10);
    if (v == 0 || v > 65535) return std::nullopt;
    u.port = uint16_t(v);
    auth = auth.substr(0, colon);
  }
  if (auth.empty()) return std::nullopt;
  u.host = std::string(auth);
  if (auto hash = rest.find('#'); hash != std::string_view::npos) rest = rest.substr(0, hash);
  if (rest.empty()) u.path = "/";
  else if (rest.front() == '?') u.path = "/" + std::string(rest);
  else u.path = std::string(rest);
  return u;
}

// The Host header: the port only when it isn't the scheme's default.
inline std::string host_header(const Url& u) {
  return u.port == (u.tls ? 443 : 80) ? u.host : u.host + ":" + std::to_string(u.port);
}

// ------------------------------------------------------------------ forms

inline std::string form_encode(const std::vector<std::pair<std::string, std::string>>& fields) {
  static const char* hex = "0123456789ABCDEF";
  std::string out;
  auto enc = [&](std::string_view s) {
    for (unsigned char c : s) {
      if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '*') out += char(c);
      else if (c == ' ') out += '+';
      else { out += '%'; out += hex[c >> 4]; out += hex[c & 15]; }
    }
  };
  for (size_t i = 0; i < fields.size(); ++i) {
    if (i) out += '&';
    enc(fields[i].first);
    out += '=';
    enc(fields[i].second);
  }
  return out;
}

// ------------------------------------------------------------------ base64

inline std::string base64(std::span<const uint8_t> in) {
  static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((in.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 3 <= in.size(); i += 3) {
    uint32_t v = uint32_t(in[i]) << 16 | uint32_t(in[i + 1]) << 8 | in[i + 2];
    out += t[v >> 18]; out += t[v >> 12 & 63]; out += t[v >> 6 & 63]; out += t[v & 63];
  }
  if (size_t r = in.size() - i) {
    uint32_t v = uint32_t(in[i]) << 16 | (r == 2 ? uint32_t(in[i + 1]) << 8 : 0);
    out += t[v >> 18]; out += t[v >> 12 & 63];
    out += r == 2 ? t[v >> 6 & 63] : '=';
    out += '=';
  }
  return out;
}

// ------------------------------------------------------------------ HTTP

inline std::string lower(std::string_view s) {
  std::string o(s);
  for (auto& c : o) c = char(std::tolower(uint8_t(c)));
  return o;
}

inline std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
  return s;
}

class HttpParser {
 public:
  explicit HttpParser(bool head_only = false, size_t max_body = size_t(64) << 20)
      : head_only_(head_only), max_body_(max_body) {}

  // Feeds bytes; returns false on a malformed response (see error()).
  bool feed(std::string_view s) {
    if (!err_.empty()) return false;
    if (state_ == State::Done) { rest_.append(s); return true; }
    buf_.append(s);
    step();
    return err_.empty();
  }
  // The connection closed: a close-delimited body ends here; anything else
  // unfinished is an error.
  bool finish() {
    if (!err_.empty()) return false;
    if (state_ == State::Close) { body_ += buf_; buf_.clear(); state_ = State::Done; }
    if (state_ != State::Done) err_ = "connection closed mid-response";
    return err_.empty();
  }

  bool head_done() const { return state_ != State::Head; }
  bool done() const { return state_ == State::Done; }
  const std::string& error() const { return err_; }
  int status() const { return status_; }
  const std::string& reason() const { return reason_; }
  const std::string& body() const { return body_; }
  // A header's value (names compared case-insensitively; the first one).
  std::optional<std::string> header(std::string_view name) const {
    std::string n = lower(name);
    for (const auto& [k, v] : headers_)
      if (k == n) return v;
    return std::nullopt;
  }
  // head_only: the bytes after the headers (the start of the next protocol).
  const std::string& rest() const { return rest_; }

 private:
  enum class State { Head, Length, ChunkSize, ChunkData, ChunkCrlf, Trailer, Close, Done };

  void fail(std::string e) { err_ = std::move(e); }

  void step() {
    for (;;) {
      switch (state_) {
        case State::Head: {
          auto end = buf_.find("\r\n\r\n");
          if (end == std::string::npos) {
            if (buf_.size() > (64 << 10)) fail("headers over 64 KB");
            return;
          }
          if (!parse_head(std::string_view(buf_).substr(0, end))) return;
          buf_.erase(0, end + 4);
          if (head_only_) { rest_ = std::move(buf_); buf_.clear(); state_ = State::Done; return; }
          auto te = header("transfer-encoding");
          auto cl = header("content-length");
          if (status_ / 100 == 1 || status_ == 204 || status_ == 304) state_ = State::Done;
          else if (te && lower(*te).find("chunked") != std::string::npos) state_ = State::ChunkSize;
          else if (cl) {
            std::string_view v = trim(*cl);
            if (v.empty() || !std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; }) ||
                v.size() > 15)
              return fail("bad Content-Length");
            remaining_ = std::strtoull(std::string(v).c_str(), nullptr, 10);
            if (remaining_ > max_body_) return fail("body too large");
            state_ = remaining_ ? State::Length : State::Done;
          } else state_ = State::Close;
          break;
        }
        case State::Length: {
          size_t take = std::min<size_t>(remaining_, buf_.size());
          body_.append(buf_, 0, take);
          buf_.erase(0, take);
          remaining_ -= take;
          if (remaining_) return;
          state_ = State::Done;
          break;
        }
        case State::ChunkSize: {
          auto eol = buf_.find("\r\n");
          if (eol == std::string::npos) {
            if (buf_.size() > 1024) fail("chunk size line too long");
            return;
          }
          std::string_view line = std::string_view(buf_).substr(0, eol);
          if (auto semi = line.find(';'); semi != std::string_view::npos) line = line.substr(0, semi);
          line = trim(line);
          if (line.empty() || line.size() > 15 ||
              !std::all_of(line.begin(), line.end(), [](char c) { return std::isxdigit(uint8_t(c)); }))
            return fail("bad chunk size");
          remaining_ = std::strtoull(std::string(line).c_str(), nullptr, 16);
          buf_.erase(0, eol + 2);
          if (body_.size() + remaining_ > max_body_) return fail("body too large");
          state_ = remaining_ ? State::ChunkData : State::Trailer;
          break;
        }
        case State::ChunkData: {
          size_t take = std::min<size_t>(remaining_, buf_.size());
          body_.append(buf_, 0, take);
          buf_.erase(0, take);
          remaining_ -= take;
          if (remaining_) return;
          state_ = State::ChunkCrlf;
          break;
        }
        case State::ChunkCrlf: {
          if (buf_.size() < 2) return;
          if (buf_.compare(0, 2, "\r\n") != 0) return fail("chunk not followed by CRLF");
          buf_.erase(0, 2);
          state_ = State::ChunkSize;
          break;
        }
        case State::Trailer: {  // trailer lines, then an empty line
          auto eol = buf_.find("\r\n");
          if (eol == std::string::npos) return;
          bool empty = eol == 0;
          buf_.erase(0, eol + 2);
          if (empty) state_ = State::Done;
          break;
        }
        case State::Close:
          body_ += buf_;
          buf_.clear();
          if (body_.size() > max_body_) fail("body too large");
          return;
        case State::Done:
          rest_ += buf_;
          buf_.clear();
          return;
      }
    }
  }

  bool parse_head(std::string_view head) {
    auto eol = head.find("\r\n");
    std::string_view status_line = head.substr(0, eol);
    // HTTP/1.x SP 3DIGIT [SP reason]
    if (status_line.size() < 12 || status_line.substr(0, 7) != "HTTP/1." || status_line[8] != ' ') {
      fail("bad status line");
      return false;
    }
    std::string_view code = status_line.substr(9, 3);
    if (!std::all_of(code.begin(), code.end(), [](char c) { return c >= '0' && c <= '9'; })) {
      fail("bad status code");
      return false;
    }
    status_ = (code[0] - '0') * 100 + (code[1] - '0') * 10 + (code[2] - '0');
    reason_ = status_line.size() > 13 ? std::string(status_line.substr(13)) : "";
    head = eol == std::string_view::npos ? std::string_view{} : head.substr(eol + 2);
    while (!head.empty()) {
      auto e = head.find("\r\n");
      std::string_view line = head.substr(0, e);
      head = e == std::string_view::npos ? std::string_view{} : head.substr(e + 2);
      auto colon = line.find(':');
      if (colon == std::string_view::npos || colon == 0) {
        fail("bad header line");
        return false;
      }
      headers_.emplace_back(lower(trim(line.substr(0, colon))), std::string(trim(line.substr(colon + 1))));
    }
    return true;
  }

  bool head_only_;
  size_t max_body_;
  State state_ = State::Head;
  std::string buf_, body_, rest_, err_, reason_;
  int status_ = 0;
  uint64_t remaining_ = 0;
  std::vector<std::pair<std::string, std::string>> headers_;
};

// ------------------------------------------------------------------ WebSocket frames

enum class Op : uint8_t { Cont = 0, Text = 1, Binary = 2, Close = 8, Ping = 9, Pong = 10 };

inline bool is_control(Op op) { return uint8_t(op) & 8; }

// One frame; a client's are masked with `mask` (RFC 6455 5.3).
inline std::string encode_frame(Op op, std::string_view payload, std::array<uint8_t, 4> mask, bool masked = true,
                                bool fin = true) {
  std::string f;
  f.reserve(payload.size() + 14);
  f += char((fin ? 0x80 : 0) | uint8_t(op));
  uint8_t m = masked ? 0x80 : 0;
  size_t n = payload.size();
  if (n < 126) f += char(m | n);
  else if (n <= 0xFFFF) { f += char(m | 126); f += char(n >> 8); f += char(n & 0xFF); }
  else {
    f += char(m | 127);
    for (int i = 7; i >= 0; --i) f += char(uint64_t(n) >> (8 * i) & 0xFF);
  }
  if (masked) {
    for (uint8_t b : mask) f += char(b);
    for (size_t i = 0; i < n; ++i) f += char(uint8_t(payload[i]) ^ mask[i & 3]);
  } else f += payload;
  return f;
}

struct Frame {
  Op op = Op::Text;
  bool fin = true;
  std::string payload;
};

class FrameReader {
 public:
  explicit FrameReader(size_t max_frame = size_t(64) << 20) : max_(max_frame) {}

  void feed(std::string_view s) { buf_.append(s); }

  // The next whole frame, or nullopt (more bytes needed, or an error: see
  // error()).
  std::optional<Frame> next() {
    if (!err_.empty()) return std::nullopt;
    const size_t avail = buf_.size() - pos_;
    if (avail < 2) return std::nullopt;
    const auto* p = reinterpret_cast<const uint8_t*>(buf_.data() + pos_);
    if (p[0] & 0x70) return fail("reserved bits set (no extension was negotiated)");
    uint8_t opc = p[0] & 15;
    if (!(opc <= 2 || (opc >= 8 && opc <= 10))) return fail("unknown opcode");
    Op op = Op(opc);
    bool fin = p[0] & 0x80, masked = p[1] & 0x80;
    uint64_t n = p[1] & 0x7F;
    size_t at = 2;
    if (n == 126) {
      if (avail < 4) return std::nullopt;
      n = uint64_t(p[2]) << 8 | p[3];
      at = 4;
    } else if (n == 127) {
      if (avail < 10) return std::nullopt;
      n = 0;
      for (int i = 0; i < 8; ++i) n = n << 8 | p[2 + i];
      if (n >> 63) return fail("length's top bit set");
      at = 10;
    }
    if (is_control(op) && (!fin || n > 125)) return fail("fragmented or long control frame");
    if (n > max_) return fail("frame too large");
    std::array<uint8_t, 4> mask{};
    if (masked) {
      if (avail < at + 4) return std::nullopt;
      std::copy(p + at, p + at + 4, mask.begin());
      at += 4;
    }
    if (avail < at + n) return std::nullopt;
    Frame f{op, fin, std::string(buf_.data() + pos_ + at, size_t(n))};
    if (masked)
      for (size_t i = 0; i < f.payload.size(); ++i) f.payload[i] = char(uint8_t(f.payload[i]) ^ mask[i & 3]);
    pos_ += at + size_t(n);
    if (pos_ > (1 << 16) && pos_ * 2 > buf_.size()) { buf_.erase(0, pos_); pos_ = 0; }
    return f;
  }

  const std::string& error() const { return err_; }

 private:
  std::optional<Frame> fail(const char* e) {
    err_ = e;
    return std::nullopt;
  }
  std::string buf_, err_;
  size_t pos_ = 0, max_;
};

// Data frames into messages. add() returns a whole message (Text/Binary),
// a control frame as it came, or nullopt (a fragment kept, or an error: see
// error()).
class Assembler {
 public:
  explicit Assembler(size_t max_message = size_t(64) << 20) : max_(max_message) {}

  std::optional<Frame> add(Frame f) {
    if (!err_.empty()) return std::nullopt;
    if (is_control(f.op)) return f;
    if (f.op == Op::Cont) {
      if (!cur_) return fail("continuation with no message started");
      if (acc_.size() + f.payload.size() > max_) return fail("message too large");
      acc_ += f.payload;
      if (!f.fin) return std::nullopt;
      Frame m{*cur_, true, std::move(acc_)};
      acc_.clear();
      cur_.reset();
      return m;
    }
    if (cur_) return fail("new message inside a fragmented one");
    if (f.fin) return f;
    cur_ = f.op;
    acc_ = std::move(f.payload);
    return std::nullopt;
  }

  const std::string& error() const { return err_; }

 private:
  std::optional<Frame> fail(const char* e) {
    err_ = e;
    return std::nullopt;
  }
  std::optional<Op> cur_;
  std::string acc_, err_;
  size_t max_;
};

// A close frame's payload: the status code (1005 when absent) and reason.
inline std::pair<int, std::string> close_reason(std::string_view payload) {
  if (payload.size() < 2) return {1005, ""};
  return {uint8_t(payload[0]) << 8 | uint8_t(payload[1]), std::string(payload.substr(2))};
}

}  // namespace birch::net
