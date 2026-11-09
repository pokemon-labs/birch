// src/net/frame.hpp offline (2026-11-09): URLs, form encoding, base64 (RFC
// 4648's vectors), HTTP responses fed whole and byte by byte (Content-Length,
// chunked with extensions and trailers, close-delimited, head_only's
// leftover), WebSocket frames (RFC 6455's examples, the 7/16/64-bit lengths,
// masking, fragments around a ping, the protocol errors), random frame
// streams split at random points. Skips the I/O (conn.hpp, websocket.hpp):
// tools/experiments/net_probe.cpp talks to a real server.
//
//   check_net_frames [streams] [seed]
#include "net/frame.hpp"

#include <cstdio>
#include <random>

using namespace birch::net;

static int f = 0;
#define CHECK(c, what) do { if (!(c)) { printf("FAIL %s (line %d)\n", what, __LINE__); ++f; } } while (0)

static std::string b64(std::string_view s) {
  return base64(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

// Feeds `s` whole (step 0) or in pieces of `step` bytes.
static HttpParser http(std::string_view s, size_t step, bool head_only = false, bool close = false) {
  HttpParser p(head_only);
  if (!step) p.feed(s);
  else
    for (size_t i = 0; i < s.size(); i += step) p.feed(s.substr(i, step));
  if (close) p.finish();
  return p;
}

static std::vector<Frame> read_all(FrameReader& r) {
  std::vector<Frame> out;
  while (auto fr = r.next()) out.push_back(std::move(*fr));
  return out;
}

int main(int argc, char** argv) {
  int streams = argc > 1 ? std::atoi(argv[1]) : 2000;
  uint32_t seed = argc > 2 ? uint32_t(std::atoi(argv[2])) : 1;

  // URLs
  {
    auto u = parse_url("wss://sim3.psim.us/showdown/websocket");
    CHECK(u && u->tls && u->websocket && u->host == "sim3.psim.us" && u->port == 443 &&
              u->path == "/showdown/websocket", "wss url");
    u = parse_url("ws://localhost:8000/showdown/websocket");
    CHECK(u && !u->tls && u->websocket && u->port == 8000 && host_header(*u) == "localhost:8000", "ws url with port");
    u = parse_url("https://play.pokemonshowdown.com/~~showdown/action.php");
    CHECK(u && u->tls && !u->websocket && u->path == "/~~showdown/action.php" &&
              host_header(*u) == "play.pokemonshowdown.com", "https url");
    u = parse_url("HTTP://a.b?x=1#frag");
    CHECK(u && u->port == 80 && u->path == "/?x=1", "query, no path, fragment dropped");
    u = parse_url("http://a.b");
    CHECK(u && u->path == "/", "no path");
    for (const char* bad : {"ftp://a", "a.b/x", "http://", "http://:80/", "http://a:0/", "http://a:65536/",
                            "http://a:8x/", "http://u@a/", "http://[::1]/"})
      CHECK(!parse_url(bad), bad);
  }

  // forms
  CHECK(form_encode({{"name", "birch's brew"}, {"pass", "a&b=c+d%"}, {"challstr", "4|ab/cd"}}) ==
            "name=birch%27s+brew&pass=a%26b%3Dc%2Bd%25&challstr=4%7Cab%2Fcd", "form_encode");
  CHECK(form_encode({}) == "" && form_encode({{"k", ""}}) == "k=", "form_encode empty");
  CHECK(form_encode({{"u", "\xc3\xa9-_.*~"}}) == "u=%C3%A9-_.*%7E", "form_encode utf-8 and unreserved");

  // base64, RFC 4648 section 10
  CHECK(b64("") == "" && b64("f") == "Zg==" && b64("fo") == "Zm8=" && b64("foo") == "Zm9v" &&
            b64("foob") == "Zm9vYg==" && b64("fooba") == "Zm9vYmE=" && b64("foobar") == "Zm9vYmFy", "base64");
  {  // RFC 6455's handshake key is base64 of "the sample nonce"
    CHECK(b64("the sample nonce") == "dGhlIHNhbXBsZSBub25jZQ==", "base64 nonce");
  }

  // HTTP
  for (size_t step : {size_t(0), size_t(1), size_t(3), size_t(7)}) {
    auto p = http("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\ncontent-length: 5\r\n\r\nhello", step);
    CHECK(p.done() && p.status() == 200 && p.reason() == "OK" && p.body() == "hello" &&
              p.header("Content-Type") == "text/plain", "content-length");
    p = http("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\n]{\"as\r\nB\r\nsertion\":1}\r\n0\r\n"
             "X-Trailer: y\r\n\r\n",
             step);
    CHECK(p.done() && p.body() == "]{\"assertion\":1}", "chunked with extension and trailer");
    p = http("HTTP/1.0 200 OK\r\nServer: x\r\n\r\nuntil close", step, false, true);
    CHECK(p.done() && p.body() == "until close", "close-delimited");
    p = http("HTTP/1.1 204 No Content\r\n\r\n", step);
    CHECK(p.done() && p.body().empty(), "204");
    p = http("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n\x81\x05hello",
             step, true);
    CHECK(p.done() && p.status() == 101 && p.rest() == "\x81\x05hello" &&
              p.header("sec-websocket-accept") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", "head_only leftover");
  }
  {
    auto p = http("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nshort", 0, false, true);
    CHECK(!p.done() && !p.error().empty(), "short body is an error at close");
    p = http("HTTP/1.1 200 OK\r\nContent-Length: 1x\r\n\r\n", 0);
    CHECK(!p.error().empty(), "bad content-length");
    p = http("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 0);
    CHECK(!p.error().empty(), "bad chunk size");
    p = http("SMTP 200 OK\r\n\r\n", 0);
    CHECK(!p.error().empty(), "bad status line");
    p = http("HTTP/1.1 200 OK\r\nno colon\r\n\r\n", 0);
    CHECK(!p.error().empty(), "bad header");
    p = http("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nabEXTRA", 0);
    CHECK(p.done() && p.body() == "ab", "bytes past the body aren't the body");
  }

  // WebSocket frames: RFC 6455 section 5.7's examples
  {
    FrameReader r;
    r.feed(std::string("\x81\x05\x48\x65\x6c\x6c\x6f", 7));  // unmasked "Hello"
    r.feed(std::string("\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58", 11));  // masked "Hello"
    r.feed(std::string("\x01\x03\x48\x65\x6c", 5));  // fragmented "Hel" ...
    r.feed(std::string("\x89\x05\x48\x65\x6c\x6c\x6f", 7));  // ... a ping between ...
    r.feed(std::string("\x80\x02\x6c\x6f", 4));  // ... "lo"
    auto fs = read_all(r);
    CHECK(r.error().empty() && fs.size() == 5, "rfc frames read");
    if (fs.size() == 5) {
      CHECK(fs[0].op == Op::Text && fs[0].payload == "Hello", "unmasked");
      CHECK(fs[1].op == Op::Text && fs[1].payload == "Hello", "masked");
      Assembler a;
      std::vector<Frame> out;
      for (auto& x : fs)
        if (auto m = a.add(x)) out.push_back(*m);
      CHECK(a.error().empty() && out.size() == 4 && out[2].op == Op::Ping && out[3].op == Op::Text &&
                out[3].payload == "Hello", "fragments around a ping");
    }
    CHECK(encode_frame(Op::Text, "Hello", {0x37, 0xfa, 0x21, 0x3d}) ==
              std::string("\x81\x85\x37\xfa\x21\x3d\x7f\x9f\x4d\x51\x58", 11), "encode masked Hello");
    std::string big(256, 'x'), huge(65536, 'y');
    CHECK(encode_frame(Op::Binary, big, {}, false).substr(0, 4) == std::string("\x82\x7e\x01\x00", 4), "16-bit length");
    CHECK(encode_frame(Op::Binary, huge, {}, false).substr(0, 10) ==
              std::string("\x82\x7f\x00\x00\x00\x00\x00\x01\x00\x00", 10), "64-bit length");
  }
  {  // close payloads
    auto [code, why] = close_reason(std::string("\x03\xe8" "bye", 5));
    CHECK(code == 1000 && why == "bye", "close reason");
    CHECK(close_reason("").first == 1005, "close without code");
  }
  {  // protocol errors
    auto bad = [](std::string s) { FrameReader r; r.feed(s); read_all(r); return !r.error().empty(); };
    CHECK(bad(std::string("\xc1\x00", 2)), "rsv1");
    CHECK(bad(std::string("\x83\x00", 2)), "opcode 3");
    CHECK(bad(std::string("\x09\x00", 2)), "fragmented ping");
    CHECK(bad(std::string("\x89\x7e\x00\x7e", 4) + std::string(126, 'p')), "long ping");
    CHECK(bad(std::string("\x82\x7f\x80\x00\x00\x00\x00\x00\x00\x00", 10)), "length top bit");
    Assembler a;
    a.add(Frame{Op::Cont, true, "x"});
    CHECK(!a.error().empty(), "orphan continuation");
    Assembler b;
    b.add(Frame{Op::Text, false, "a"});
    b.add(Frame{Op::Text, true, "b"});
    CHECK(!b.error().empty(), "message inside a fragmented one");
    FrameReader partial;
    partial.feed(std::string("\x81\x05He", 4));
    CHECK(!partial.next() && partial.error().empty(), "partial frame waits");
  }

  // random streams: messages of random sizes, fragmented at random, with
  // control frames between, masked or not, split at random points
  std::mt19937 rng(seed);
  for (int s = 0; s < streams; ++s) {
    std::vector<std::string> want;
    std::string wire;
    int pings = 0;
    int msgs = 1 + int(rng() % 6);
    for (int m = 0; m < msgs; ++m) {
      size_t n = rng() % 8 == 0 ? 60000 + rng() % 20000 : rng() % 300;
      std::string msg(n, '\0');
      for (auto& c : msg) c = char(rng());
      want.push_back(msg);
      int parts = 1 + int(rng() % 4);
      size_t at = 0;
      for (int k = 0; k < parts; ++k) {
        size_t len = k == parts - 1 ? n - at : std::min<size_t>(n - at, rng() % (n + 1));
        Op op = k == 0 ? Op::Text : Op::Cont;
        bool masked = rng() & 1;
        std::array<uint8_t, 4> mask{uint8_t(rng()), uint8_t(rng()), uint8_t(rng()), uint8_t(rng())};
        wire += encode_frame(op, std::string_view(msg).substr(at, len), mask, masked, k == parts - 1);
        at += len;
        if (rng() % 3 == 0) { wire += encode_frame(Op::Ping, "p", mask, masked); ++pings; }
      }
    }
    FrameReader r;
    Assembler a;
    std::vector<std::string> got;
    int got_pings = 0;
    size_t at = 0;
    while (at < wire.size()) {
      size_t len = 1 + rng() % 5000;
      r.feed(std::string_view(wire).substr(at, len));
      at += len;
      while (auto fr = r.next())
        if (auto m = a.add(std::move(*fr))) {
          if (m->op == Op::Ping) ++got_pings;
          else got.push_back(std::move(m->payload));
        }
    }
    if (!r.error().empty() || !a.error().empty() || got != want || got_pings != pings) {
      printf("FAIL stream %d (seed %u): %s %s, %zu/%zu messages, %d/%d pings\n", s, seed, r.error().c_str(),
             a.error().c_str(), got.size(), want.size(), got_pings, pings);
      ++f;
      break;
    }
  }

  printf("%d failures\n", f);
  return f;
}
