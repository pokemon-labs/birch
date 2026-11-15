// A client connection, plain TCP or TLS over OpenSSL (2026-11-09), for the
// Showdown client's WebSocket and its login POST (websocket.hpp, http.hpp).
// Link OpenSSL (libssl, libcrypto); POSIX sockets, Winsock on Windows.
//
//   auto c = Conn::open(url, 15000);    // resolve, connect, TLS handshake
//   c.write(bytes);                     // all of it, or throws
//   c.read(buf, n, timeout_ms);         // > 0 bytes, 0 timed out, -1 closed
//
// The socket is non-blocking; every wait is a poll with a deadline. TLS
// verifies the server's certificate chain and host name (SNI sent) against
// the default CA paths (SSL_CERT_FILE / SSL_CERT_DIR override them, as
// OpenSSL reads them), then a few common bundle files. Throws
// std::runtime_error on any failure, with what failed.
//
// On Windows the system's ROOT store (crypt32) is loaded too, as OpenSSL
// has no default bundle there.
//
// Skipped: proxies, IPv6 preference (getaddrinfo's order, first that
// connects).

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <wincrypt.h>
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "crypt32.lib")
#else
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <openssl/err.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#include "net/frame.hpp"

namespace birch::net {

#ifdef _WIN32
using sock_t = SOCKET;
constexpr sock_t no_sock = INVALID_SOCKET;
inline int last_err() { return WSAGetLastError(); }
inline void close_sock(sock_t s) { closesocket(s); }
inline int poll_fds(pollfd* f, unsigned n, int ms) { return WSAPoll(f, n, ms); }
inline bool would_block(int e) { return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
inline void net_init() {
  static bool done = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
  if (!done) throw std::runtime_error("WSAStartup failed");
}
inline void set_nonblocking(sock_t s) { u_long on = 1; ioctlsocket(s, FIONBIO, &on); }
#else
using sock_t = int;
constexpr sock_t no_sock = -1;
inline int last_err() { return errno; }
inline void close_sock(sock_t s) { ::close(s); }
inline int poll_fds(pollfd* f, unsigned n, int ms) { return ::poll(f, n, ms); }
inline bool would_block(int e) { return e == EAGAIN || e == EWOULDBLOCK || e == EINPROGRESS; }
inline void net_init() {}
inline void set_nonblocking(sock_t s) { fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK); }
#endif

inline std::string ssl_errors() {
  std::string s;
  while (unsigned long e = ERR_get_error()) {
    char buf[256];
    ERR_error_string_n(e, buf, sizeof buf);
    if (!s.empty()) s += "; ";
    s += buf;
  }
  return s.empty() ? "no OpenSSL error queued" : s;
}

// Cryptographically random bytes (WebSocket keys and masks).
inline void random_bytes(uint8_t* out, size_t n) {
  if (RAND_bytes(out, int(n)) != 1) throw std::runtime_error("RAND_bytes: " + ssl_errors());
}

class Conn {
 public:
  using clock = std::chrono::steady_clock;

  Conn() = default;
  Conn(const Conn&) = delete;
  Conn& operator=(const Conn&) = delete;
  Conn(Conn&& o) noexcept { *this = std::move(o); }
  Conn& operator=(Conn&& o) noexcept {
    if (this != &o) {
      close();
      fd_ = o.fd_; ssl_ = o.ssl_; ctx_ = o.ctx_;
      o.fd_ = no_sock; o.ssl_ = nullptr; o.ctx_ = nullptr;
    }
    return *this;
  }
  ~Conn() { close(); }

  static Conn open(const Url& u, int timeout_ms) {
    net_init();
    Conn c;
    auto deadline = clock::now() + std::chrono::milliseconds(timeout_ms);
    c.connect_tcp(u.host, u.port, deadline);
    if (u.tls) c.handshake(u.host, deadline);
    return c;
  }

  bool is_open() const { return fd_ != no_sock; }

  void write(std::string_view data, int timeout_ms = 30000) {
    auto deadline = clock::now() + std::chrono::milliseconds(timeout_ms);
    size_t off = 0;
    while (off < data.size()) {
      size_t n = data.size() - off;
      if (ssl_) {
        size_t w = 0;
        int r = SSL_write_ex(ssl_, data.data() + off, n, &w);
        if (r == 1) { off += w; continue; }
        int e = SSL_get_error(ssl_, r);
        if (e == SSL_ERROR_WANT_WRITE) wait(POLLOUT, deadline, "write");
        else if (e == SSL_ERROR_WANT_READ) wait(POLLIN, deadline, "write");
        else throw std::runtime_error("TLS write: " + ssl_errors());
      } else {
#ifdef _WIN32
        int w = ::send(fd_, data.data() + off, int(std::min<size_t>(n, 1 << 30)), 0);
#else
        ssize_t w = ::send(fd_, data.data() + off, n, MSG_NOSIGNAL);
#endif
        if (w > 0) { off += size_t(w); continue; }
        if (w < 0 && would_block(last_err())) wait(POLLOUT, deadline, "write");
        else throw std::runtime_error("send failed (" + std::to_string(last_err()) + ")");
      }
    }
  }

  // Up to n bytes: > 0 read, 0 timed out, -1 the peer closed.
  long read(char* buf, size_t n, int timeout_ms) {
    auto deadline = clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
      if (ssl_) {
        size_t got = 0;
        int r = SSL_read_ex(ssl_, buf, n, &got);
        if (r == 1) return long(got);
        int e = SSL_get_error(ssl_, r);
        if (e == SSL_ERROR_ZERO_RETURN) return -1;
        if (e == SSL_ERROR_SYSCALL && ERR_peek_error() == 0) return -1;  // closed without close_notify
        short ev;
        if (e == SSL_ERROR_WANT_READ) ev = POLLIN;
        else if (e == SSL_ERROR_WANT_WRITE) ev = POLLOUT;
        else throw std::runtime_error("TLS read: " + ssl_errors());
        if (!wait_until(ev, deadline)) return 0;
      } else {
#ifdef _WIN32
        int r = ::recv(fd_, buf, int(std::min<size_t>(n, 1 << 30)), 0);
#else
        ssize_t r = ::recv(fd_, buf, n, 0);
#endif
        if (r > 0) return long(r);
        if (r == 0) return -1;
        if (!would_block(last_err())) return -1;
        if (!wait_until(POLLIN, deadline)) return 0;
      }
    }
  }

  void close() {
    if (ssl_) {
      SSL_shutdown(ssl_);  // best effort, non-blocking: one close_notify
      SSL_free(ssl_);
      ssl_ = nullptr;
    }
    if (ctx_) { SSL_CTX_free(ctx_); ctx_ = nullptr; }
    if (fd_ != no_sock) { close_sock(fd_); fd_ = no_sock; }
  }

 private:
  static int ms_left(clock::time_point deadline) {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clock::now()).count();
    return ms < 0 ? 0 : int(std::min<long long>(ms, 1 << 30));
  }

  // Waits for ev on the socket; false at the deadline.
  bool wait_until(short ev, clock::time_point deadline) {
    for (;;) {
      pollfd p{};
      p.fd = fd_;
      p.events = ev;
      int left = ms_left(deadline);
      int r = poll_fds(&p, 1, left);
      if (r > 0) return true;  // readable, writable, or an error the next call reports
      if (r == 0) return false;
#ifndef _WIN32
      if (errno == EINTR) continue;
#endif
      throw std::runtime_error("poll failed (" + std::to_string(last_err()) + ")");
    }
  }
  void wait(short ev, clock::time_point deadline, const char* what) {
    if (!wait_until(ev, deadline)) throw std::runtime_error(std::string(what) + " timed out");
  }

  void connect_tcp(const std::string& host, uint16_t port, clock::time_point deadline) {
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    std::string p = std::to_string(port);
    if (int e = getaddrinfo(host.c_str(), p.c_str(), &hints, &res); e != 0)
      throw std::runtime_error("can't resolve " + host + ": " + gai_strerror(e));
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> hold(res, freeaddrinfo);
    std::string why = "no addresses";
    for (addrinfo* a = res; a; a = a->ai_next) {
      sock_t s = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
      if (s == no_sock) { why = "socket failed"; continue; }
      set_nonblocking(s);
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
      int r = ::connect(s, a->ai_addr, socklen_t(a->ai_addrlen));
      if (r != 0 && !would_block(last_err())) { why = "connect failed (" + std::to_string(last_err()) + ")"; close_sock(s); continue; }
      if (r != 0) {
        fd_ = s;
        if (!wait_until(POLLOUT, deadline)) { why = "connect timed out"; close_sock(s); fd_ = no_sock; continue; }
        int err = 0;
        socklen_t len = sizeof err;
        getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len);
        if (err) { why = "connect failed (" + std::to_string(err) + ")"; close_sock(s); fd_ = no_sock; continue; }
      }
      fd_ = s;
      return;
    }
    throw std::runtime_error("can't connect to " + host + ":" + p + ": " + why);
  }

  void handshake(const std::string& host, clock::time_point deadline) {
    ctx_ = SSL_CTX_new(TLS_client_method());
    if (!ctx_) throw std::runtime_error("SSL_CTX_new: " + ssl_errors());
    SSL_CTX_set_min_proto_version(ctx_, TLS1_2_VERSION);
    SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER, nullptr);
    SSL_CTX_set_default_verify_paths(ctx_);
    // OpenSSL's built-in paths are its build's; a static binary may run on
    // a system that keeps the bundle elsewhere
    for (const char* f : {"/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
                          "/etc/ssl/cert.pem", "/etc/ssl/ca-bundle.pem", "/usr/local/etc/openssl/cert.pem"})
      if (std::getenv("SSL_CERT_FILE") == nullptr) SSL_CTX_load_verify_locations(ctx_, f, nullptr);
#ifdef _WIN32
    if (HCERTSTORE store = CertOpenSystemStoreW(0, L"ROOT")) {
      X509_STORE* x = SSL_CTX_get_cert_store(ctx_);
      for (PCCERT_CONTEXT c = nullptr; (c = CertEnumCertificatesInStore(store, c)) != nullptr;) {
        const unsigned char* der = c->pbCertEncoded;
        if (X509* cert = d2i_X509(nullptr, &der, long(c->cbCertEncoded))) {
          X509_STORE_add_cert(x, cert);  // a duplicate's error is cleared below
          X509_free(cert);
        }
      }
      CertCloseStore(store, 0);
    }
#endif
    ERR_clear_error();  // the missing files' errors
    ssl_ = SSL_new(ctx_);
    if (!ssl_) throw std::runtime_error("SSL_new: " + ssl_errors());
    SSL_set_tlsext_host_name(ssl_, host.c_str());
    SSL_set1_host(ssl_, host.c_str());
    SSL_set_fd(ssl_, int(fd_));
    for (;;) {
      int r = SSL_connect(ssl_);
      if (r == 1) break;
      int e = SSL_get_error(ssl_, r);
      if (e == SSL_ERROR_WANT_READ) wait(POLLIN, deadline, "TLS handshake");
      else if (e == SSL_ERROR_WANT_WRITE) wait(POLLOUT, deadline, "TLS handshake");
      else {
        long v = SSL_get_verify_result(ssl_);
        std::string why = v != X509_V_OK ? std::string("certificate: ") + X509_verify_cert_error_string(v)
                                         : ssl_errors();
        throw std::runtime_error("TLS handshake with " + host + " failed: " + why);
      }
    }
  }

  sock_t fd_ = no_sock;
  SSL* ssl_ = nullptr;
  SSL_CTX* ctx_ = nullptr;
};

}  // namespace birch::net
