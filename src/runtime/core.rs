//! Core runtime: includes, printing, half-precision helpers, checks, timing, MMIO sim.

pub const CORE: &str = r#"
#include <cstdlib>
#include <algorithm>
#include <bit>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
// Byte-identical output on every platform: no "\n" -> "\r\n" translation.
inline const int c2_binary_stdout = (_setmode(_fileno(stdout), _O_BINARY), 0);
#endif
#if defined(__APPLE__)
#define C2_SYM(name) "_" name
#else
#define C2_SYM(name) name
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define C2_PAUSE() _mm_pause()
#else
#define C2_PAUSE() ((void)0)
#endif
// Scalar helpers that kernels call are compiled for the GPU too under CUDA / HIP.
#if defined(__CUDACC__) || defined(__HIP__)
#define C2_HD __host__ __device__
#else
#define C2_HD
#endif

namespace c2rt {
using f16 = _Float16;
using bf16 = __bf16;

/// float -> bf16, rounding to nearest even in integer arithmetic (subnormals kept, NaN
/// quieted): identical on every CPU and to the interpreter, and vectorizes safely.
[[gnu::always_inline]] inline bf16 to_bf16(float f) noexcept {
    std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    u = (u & 0x7fffffffu) > 0x7f800000u ? (u | 0x00400000u) : u + 0x7fffu + ((u >> 16) & 1u);
    return std::bit_cast<bf16>(static_cast<std::uint16_t>(u >> 16));
}
/// double -> bf16 with a single rounding: round to odd into float first.
[[gnu::always_inline]] inline bf16 to_bf16(double d) noexcept {
    float f = static_cast<float>(d);
    if (static_cast<double>(f) != d && d == d) {
        std::uint32_t u = std::bit_cast<std::uint32_t>(f);
        if (std::fabs(static_cast<double>(f)) > std::fabs(d)) --u;
        f = std::bit_cast<float>(u | 1u);
    }
    return to_bf16(f);
}
/// A temporary as an lvalue, for `&T` parameters (it lives to the end of the call).
template <class T>
[[gnu::always_inline]] inline T& lv(T&& x) noexcept {
    return x;
}
/// Numeric conversion (`static_cast`, except that conversions to bf16 use `to_bf16`).
template <class T, class F>
[[gnu::always_inline]] inline T cvt(F x) noexcept {
    if constexpr (std::is_same_v<T, bf16> && !std::is_same_v<F, bf16>) {
        if constexpr (std::is_same_v<F, double> || std::is_integral_v<F>) return to_bf16(static_cast<double>(x));
        else return to_bf16(static_cast<float>(x));
    } else {
        return static_cast<T>(x);
    }
}

[[gnu::always_inline]] inline void write(const char* s, std::size_t n) noexcept { std::fwrite(s, 1, n, stdout); }
[[gnu::always_inline]] inline void put_str(std::string_view s) noexcept { write(s.data(), s.size()); }
[[gnu::always_inline]] inline void put_bool(bool v) noexcept { v ? write("true", 4) : write("false", 5); }
inline void put_i(long long v) noexcept {
    char b[24];
    auto r = std::to_chars(b, b + sizeof b, v);
    write(b, static_cast<std::size_t>(r.ptr - b));
}
inline void put_u(unsigned long long v) noexcept {
    char b[24];
    auto r = std::to_chars(b, b + sizeof b, v);
    write(b, static_cast<std::size_t>(r.ptr - b));
}
template <class F>
inline void put_f(F v) noexcept {
    char b[64];
    auto r = std::to_chars(b, b + sizeof b, v);
    auto n = static_cast<std::size_t>(r.ptr - b);
    bool integral_looking = true;
    for (std::size_t i = 0; i < n; ++i)
        if (b[i] == '.' || b[i] == 'e' || b[i] == 'n' || b[i] == 'i') integral_looking = false;
    write(b, n);
    if (integral_looking) write(".0", 2);  // keep floats visibly floats: 3.0, not 3
}
inline void put_ptr(const volatile void* p) noexcept {
    char b[24] = {'0', 'x'};
    auto r = std::to_chars(b + 2, b + sizeof b, reinterpret_cast<std::uintptr_t>(p), 16);
    write(b, static_cast<std::size_t>(r.ptr - b));
}

/// Runtime errors: the message goes to `lib_error`; a library export (`--lib`) on this
/// thread catches it with `lib_trap`, a program prints it and exits with `code`.
thread_local inline char lib_error[512] = {};
thread_local inline std::jmp_buf* lib_trap = nullptr;
[[noreturn, gnu::cold]] inline void die(int code) noexcept {
    if (lib_trap) std::longjmp(*lib_trap, 1);
    std::fflush(stdout);
    std::fputs(lib_error, stderr);
    std::exit(code);
}
[[noreturn, gnu::cold]] inline void fail(const char* file, int line, const char* msg, long long a = 0, long long b = 0) noexcept {
    std::snprintf(lib_error, sizeof lib_error, "%s:%d: runtime error: %s (%lld vs %lld)\n", file, line, msg, a, b);
    die(101);
}
/// `--debug` bounds check: returns `i` or aborts with the .c2 location.
template <class I>
[[gnu::always_inline]] inline I check_index(I i, long long n, const char* file, int line) noexcept {
    if (static_cast<long long>(i) < 0 || static_cast<long long>(i) >= n) [[unlikely]] {
        std::snprintf(lib_error, sizeof lib_error, "%s:%d: runtime error: index %lld is out of bounds for size %lld\n", file, line, static_cast<long long>(i), n);
        die(101);
    }
    return i;
}

inline double now() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

/// Vectorizable exp(x) for f32: 2^n * p(f) with a degree-6 polynomial, max relative
/// error ~2e-7 (inputs clamped to [-87, 88]). Used by activations and softmax.
[[gnu::always_inline]] C2_HD inline float fast_exp(float x) noexcept {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    const float t = x * 1.4426950408889634f;
    const float fi = __builtin_floorf(t + 0.5f);
    const float f = t - fi;
    float p = 1.5403530e-4f;
    p = p * f + 1.3333558e-3f;
    p = p * f + 9.6181291e-3f;
    p = p * f + 5.5504109e-2f;
    p = p * f + 2.4022651e-1f;
    p = p * f + 6.9314718e-1f;
    p = p * f + 1.0f;
    const std::int32_t bits = (static_cast<std::int32_t>(fi) + 127) << 23;
    return p * __builtin_bit_cast(float, bits);
}
[[gnu::always_inline]] C2_HD inline float fast_tanh(float x) noexcept { return 1.0f - 2.0f / (fast_exp(2.0f * x) + 1.0f); }

// Scalar activations (halves are computed in f32).
template <class T> C2_HD inline T relu(T x) noexcept { return x > T(0) ? x : T(0); }
template <class T> C2_HD inline T sigmoid(T x) noexcept { return T(1.0f / (1.0f + fast_exp(-static_cast<float>(x)))); }
C2_HD inline double sigmoid(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
template <class T> C2_HD inline T gelu(T x) noexcept {
    const float v = static_cast<float>(x);
    return T(0.5f * v * (1.0f + fast_tanh(0.7978845608f * (v + 0.044715f * v * v * v))));
}
C2_HD inline double gelu(double v) noexcept { return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))); }

template <class T> C2_HD inline T abs_v(T x) noexcept {
    if constexpr (std::is_integral_v<T>) return x < T(0) ? T(-x) : x;
    else return std::signbit(static_cast<float>(x)) ? T(-x) : x;  // abs(-0.0) == 0.0
}
template <class T> C2_HD inline T min_v(T a, T b) noexcept { return b < a ? b : a; }
template <class T> C2_HD inline T max_v(T a, T b) noexcept { return a < b ? b : a; }
template <class T>
inline bool cas(std::atomic<T>& a, T expected, T desired) noexcept { return a.compare_exchange_strong(expected, desired); }

template <class T, int N>
struct VecT {
    typedef T type __attribute__((vector_size(sizeof(T) * N)));
};
/// `vec<T, N>`: a SIMD register value (GCC/Clang vector extension).
template <class T, int N>
using vec = typename VecT<T, N>::type;
template <class V, class T>
[[gnu::always_inline]] inline V vload(const T* p) noexcept {
    V v;
    std::memcpy(&v, p, sizeof(V));
    return v;
}
template <class V, class T>
[[gnu::always_inline]] inline void vstore(T* p, V v) noexcept { std::memcpy(p, &v, sizeof(V)); }
template <class T, class V>
[[gnu::always_inline]] inline T hsum(V v) noexcept {
    T s = 0;
    for (std::size_t i = 0; i < sizeof(V) / sizeof(T); ++i) s += v[i];
    return s;
}

/// Simulated memory-mapped I/O register file (for running hardware-control code on a
/// workstation). Real hardware code casts a physical address instead: `0x4000_0000 as *volatile u32`.
inline volatile std::uint32_t* mmio_sim(std::int64_t words) noexcept {
    static volatile std::uint32_t regs[4096];
    if (words < 0 || words > 4096) fail("<runtime>", 0, "mmio_sim supports up to 4096 registers", words, 4096);
    return regs;
}
}  // namespace c2rt
"#;
