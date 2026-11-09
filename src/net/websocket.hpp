// A WebSocket client (RFC 6455) over conn.hpp (2026-11-09): what the
// Showdown client talks to the server over (wss://sim3.psim.us/showdown/websocket).
//
//   auto ws = WebSocket::connect("wss://...", "birch-bot/0.1", 15000);
//   ws.send("|/trn ...");                  // a text message
//   auto m = ws.recv(timeout_ms);         // a text message, or nullopt (timed out)
//   ws.closed(), ws.close_code()
//
// Pings are answered inside recv; a close from the server is echoed, then
// recv returns nullopt and closed() is true (as after the TCP connection
// drops). Binary messages are returned like text ones. Throws
// std::runtime_error on a failed handshake or a protocol error.
//
// Skipped: extensions (permessage-deflate is never offered), subprotocols,
// redirects on the upgrade, sending fragmented messages.

#pragma once

#include <array>
#include <chrono>
#include <optional>
#include <string>

#include <openssl/evp.h>

#include "net/conn.hpp"
#include "net/frame.hpp"

namespace birch::net {

inline constexpr const char* ws_guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

// The Sec-WebSocket-Accept for a key: base64(SHA-1(key + GUID)).
inline std::string ws_accept(const std::string& key) {
  std::string s = key + ws_guid;
  uint8_t md[EVP_MAX_MD_SIZE];
  unsigned len = 0;
  if (EVP_Digest(s.data(), s.size(), md, &len, EVP_sha1(), nullptr) != 1)
    throw std::runtime_error("SHA-1: " + ssl_errors());
  return base64(std::span<const uint8_t>(md, len));
}

class WebSocket {
 public:
  static WebSocket connect(const std::string& url, const std::string& user_agent, int timeout_ms) {
    auto u = parse_url(url);
    if (!u || !u->websocket) throw std::runtime_error("not a ws(s) URL: " + url);
    WebSocket ws;
    ws.conn_ = Conn::open(*u, timeout_ms);
    std::array<uint8_t, 16> k;
    random_bytes(k.data(), k.size());
    std::string key = base64(k);
    std::string req = "GET " + u->path + " HTTP/1.1\r\nHost: " + host_header(*u) +
                      "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key +
                      "\r\nSec-WebSocket-Version: 13\r\nUser-Agent: " + user_agent + "\r\n\r\n";
    ws.conn_.write(req, timeout_ms);
    HttpParser p(/*head_only=*/true);
    char buf[16384];
    auto deadline = Conn::clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!p.done()) {
      int left = int(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Conn::clock::now()).count());
      if (left <= 0) throw std::runtime_error("WebSocket handshake timed out: " + url);
      long n = ws.conn_.read(buf, sizeof buf, left);
      if (n < 0) throw std::runtime_error("connection closed during the WebSocket handshake: " + url);
      if (n > 0 && !p.feed(std::string_view(buf, size_t(n))))
        throw std::runtime_error("WebSocket handshake: " + p.error());
    }
    if (p.status() != 101) throw std::runtime_error("WebSocket handshake: HTTP " + std::to_string(p.status()) + " " + p.reason());
    auto up = p.header("upgrade");
    auto acc = p.header("sec-websocket-accept");
    if (!up || lower(*up) != "websocket") throw std::runtime_error("WebSocket handshake: no Upgrade: websocket");
    if (!acc || *acc != ws_accept(key)) throw std::runtime_error("WebSocket handshake: wrong Sec-WebSocket-Accept");
    if (p.header("sec-websocket-extensions")) throw std::runtime_error("WebSocket handshake: an extension we didn't offer");
    ws.reader_.feed(p.rest());
    return ws;
  }

  void send(std::string_view text) { send_frame(Op::Text, text); }

  // The next message, or nullopt: timed out, or closed (closed()).
  std::optional<std::string> recv(int timeout_ms) {
    auto deadline = Conn::clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[65536];
    for (;;) {
      if (closed_) return std::nullopt;
      while (auto f = reader_.next()) {
        auto m = asm_.add(std::move(*f));
        if (!asm_.error().empty()) throw std::runtime_error("WebSocket: " + asm_.error());
        if (!m) continue;
        switch (m->op) {
          case Op::Ping: send_frame(Op::Pong, m->payload); break;
          case Op::Pong: break;
          case Op::Close: {
            auto [code, why] = close_reason(m->payload);
            close_code_ = code;
            close_text_ = why;
            if (!sent_close_) {
              try { send_frame(Op::Close, m->payload.substr(0, 2)); } catch (const std::exception&) {}
            }
            closed_ = true;
            conn_.close();
            return std::nullopt;
          }
          default: return std::move(m->payload);
        }
      }
      if (!reader_.error().empty()) throw std::runtime_error("WebSocket: " + reader_.error());
      int left = int(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Conn::clock::now()).count());
      if (left <= 0) return std::nullopt;
      long n = conn_.read(buf, sizeof buf, left);
      if (n < 0) {
        closed_ = true;
        close_code_ = 1006;  // no close frame
        conn_.close();
        return std::nullopt;
      }
      if (n > 0) reader_.feed(std::string_view(buf, size_t(n)));
    }
  }

  // Sends a close (1000) and waits up to timeout_ms for the server's.
  void close(int timeout_ms = 2000) {
    if (closed_) return;
    try {
      send_frame(Op::Close, std::string("\x03\xe8", 2));
      sent_close_ = true;
      auto deadline = Conn::clock::now() + std::chrono::milliseconds(timeout_ms);
      while (!closed_) {
        int left = int(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Conn::clock::now()).count());
        if (left <= 0) break;
        recv(left);
      }
    } catch (const std::exception&) {}
    closed_ = true;
    conn_.close();
  }

  bool closed() const { return closed_; }
  int close_code() const { return close_code_; }
  const std::string& close_text() const { return close_text_; }

 private:
  void send_frame(Op op, std::string_view payload) {
    if (closed_) throw std::runtime_error("WebSocket closed");
    std::array<uint8_t, 4> mask;
    random_bytes(mask.data(), mask.size());
    conn_.write(encode_frame(op, payload, mask));
  }

  Conn conn_;
  FrameReader reader_;
  Assembler asm_;
  bool closed_ = false, sent_close_ = false;
  int close_code_ = 0;
  std::string close_text_;
};

}  // namespace birch::net
