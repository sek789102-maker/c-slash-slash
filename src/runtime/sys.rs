//! Program arguments (always in the prelude) and TCP sockets (`NET`, added only to
//! programs that use them, so others need no socket headers or libraries). Socket
//! handles are indices into a table, reusing the lowest free one, as the interpreter does.

pub const SYS: &str = r#"
#include <string>
#include <vector>
namespace c2rt {
inline std::vector<std::string_view>& args_store() noexcept {
    static std::vector<std::string_view> a;
    return a;
}
inline void set_args(int argc, char** argv) noexcept {
    for (int i = 1; i < argc; ++i) args_store().emplace_back(argv[i]);
}
inline i64 arg_count() noexcept { return static_cast<i64>(args_store().size()); }
inline void flush() noexcept { std::fflush(stdout); }
inline void sleep_ms(i64 ms) noexcept { std::this_thread::sleep_for(std::chrono::milliseconds(ms > 0 ? ms : 0)); }
inline std::string_view arg(i64 i) noexcept {
    auto& a = args_store();
    return i >= 0 && i < static_cast<i64>(a.size()) ? a[static_cast<std::size_t>(i)] : std::string_view();
}
} // namespace c2rt
"#;

pub const NET: &str = r#"
// ---- net: TCP sockets ----
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
namespace c2rt {
#if defined(_WIN32)
using sock_t = SOCKET;
static const sock_t bad_sock = INVALID_SOCKET;
inline void sock_close(sock_t s) noexcept { closesocket(s); }
inline bool sock_wait(sock_t s, i64 ms) noexcept {
    WSAPOLLFD p{};
    p.fd = s;
    p.events = POLLRDNORM;
    return WSAPoll(&p, 1, static_cast<int>(ms)) > 0;
}
inline bool net_init() noexcept {
    static bool ok = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    return ok;
}
constexpr int send_flags = 0;
#else
using sock_t = int;
static const sock_t bad_sock = -1;
inline void sock_close(sock_t s) noexcept { ::close(s); }
inline bool sock_wait(sock_t s, i64 ms) noexcept {
    pollfd p{};
    p.fd = s;
    p.events = POLLIN;
    return ::poll(&p, 1, static_cast<int>(ms)) > 0;
}
inline bool net_init() noexcept {
    static bool ok = [] { std::signal(SIGPIPE, SIG_IGN); return true; }();
    return ok;
}
#if defined(MSG_NOSIGNAL)
constexpr int send_flags = MSG_NOSIGNAL;
#else
constexpr int send_flags = 0;
#endif
#endif
struct NetSlot {
    sock_t s;
    bool eof;
};
inline std::vector<NetSlot>& net_slots() noexcept {
    static std::vector<NetSlot> v;
    return v;
}
inline i64 net_add(sock_t s) noexcept {
    auto& v = net_slots();
    for (std::size_t i = 0; i < v.size(); ++i)
        if (v[i].s == bad_sock) {
            v[i] = {s, false};
            return static_cast<i64>(i);
        }
    v.push_back({s, false});
    return static_cast<i64>(v.size()) - 1;
}
inline NetSlot* net_get(i64 h) noexcept {
    auto& v = net_slots();
    if (h < 0 || h >= static_cast<i64>(v.size()) || v[static_cast<std::size_t>(h)].s == bad_sock) return nullptr;
    return &v[static_cast<std::size_t>(h)];
}
inline std::string net_host(std::string_view host) {
    return host == "localhost" ? std::string("127.0.0.1") : std::string(host);
}
inline i64 tcp_listen(std::string_view host, i64 port) noexcept {
    if (!net_init()) return -1;
    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == bad_sock) return -1;
    int one = 1;
    ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<unsigned short>(port));
    if (::inet_pton(AF_INET, net_host(host).c_str(), &a.sin_addr) != 1 ||
        ::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || ::listen(s, 64) != 0) {
        sock_close(s);
        return -1;
    }
    return net_add(s);
}
inline i64 tcp_port(i64 h) noexcept {
    NetSlot* n = net_get(h);
    sockaddr_in a{};
    socklen_t len = sizeof a;
    if (!n || ::getsockname(n->s, reinterpret_cast<sockaddr*>(&a), &len) != 0) return -1;
    return ntohs(a.sin_port);
}
inline void net_nodelay(sock_t s) noexcept {
    int one = 1;
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
}
inline i64 tcp_accept(i64 h, i64 ms) noexcept {
    NetSlot* n = net_get(h);
    if (!n || !sock_wait(n->s, ms)) return -1;
    sock_t c = ::accept(n->s, nullptr, nullptr);
    if (c == bad_sock) return -1;
    net_nodelay(c);
    return net_add(c);
}
inline i64 tcp_connect(std::string_view host, i64 port) noexcept {
    if (!net_init()) return -1;
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string p = std::to_string(port);
    if (::getaddrinfo(net_host(host).c_str(), p.c_str(), &hints, &res) != 0 || !res) return -1;
    sock_t s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    const bool ok = s != bad_sock && ::connect(s, res->ai_addr, static_cast<socklen_t>(res->ai_addrlen)) == 0;
    ::freeaddrinfo(res);
    if (!ok) {
        if (s != bad_sock) sock_close(s);
        return -1;
    }
    net_nodelay(s);
    return net_add(s);
}
inline Heap<std::uint8_t, 1> tcp_read(i64 h, i64 max, i64 ms) noexcept {
    NetSlot* n = net_get(h);
    if (!n || n->eof || max <= 0 || !sock_wait(n->s, ms)) return byte_heap(0);
    Heap<std::uint8_t, 1> buf = byte_heap(max);
    const auto got = ::recv(n->s, reinterpret_cast<char*>(buf.d), static_cast<int>(max), 0);
    if (got <= 0) {
        n->eof = true;
        return byte_heap(0);
    }
    Heap<std::uint8_t, 1> out = byte_heap(static_cast<i64>(got));
    for (i64 i = 0; i < static_cast<i64>(got); ++i) out.d[i] = buf.d[i];
    return out;
}
template <class X>
inline bool tcp_write(i64 h, const X& x) noexcept {
    NetSlot* n = net_get(h);
    if (!n) return false;
    auto b = to_heap(view(x));
    i64 at = 0;
    while (at < b.size()) {
        const auto put = ::send(n->s, reinterpret_cast<const char*>(b.d + at), static_cast<int>(b.size() - at), send_flags);
        if (put <= 0) return false;
        at += static_cast<i64>(put);
    }
    return true;
}
inline bool tcp_eof(i64 h) noexcept {
    NetSlot* n = net_get(h);
    return !n || n->eof;
}
inline void tcp_close(i64 h) noexcept {
    if (NetSlot* n = net_get(h)) {
        sock_close(n->s);
        n->s = bad_sock;
    }
}
} // namespace c2rt
"#;
