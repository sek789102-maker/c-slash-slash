// bench/bench.cpp — C++20 side of the cross-language benchmark (see bench/README.md).
// Built with: g++ -O3 -march=native -pthread (same host compiler and flags c2c uses).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

// 64-byte aligned storage, like C// tensors (same memory conditions for every language;
// with the default std::allocator the matmul loops run ~1.6x slower on AVX-512 CPUs).
template <class T>
struct Aligned64 {
    using value_type = T;
    Aligned64() = default;
    template <class U>
    Aligned64(const Aligned64<U>&) {}
    T* allocate(std::size_t n) { return static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64)); }
    void deallocate(T* p, std::size_t) { std::free(p); }
    bool operator==(const Aligned64&) const { return true; }
};
using Buf = std::vector<float, Aligned64<float>>;

constexpr std::int64_t N = 512, V = 1000000, REPS = 10, ROWS = 1024, COLS = 1024;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::int64_t fib(std::int64_t n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

static Buf matrix(std::int64_t seed, std::int64_t m) {
    Buf t(N * N);
    for (std::int64_t i = 0; i < N; ++i)
        for (std::int64_t j = 0; j < N; ++j) t[i * N + j] = float((i * N + j + seed) % m) * 0.1f - 0.5f;
    return t;
}

static double checksum(const Buf& c) {
    double s = 0;
    for (float v : c) s += v;
    return s;
}

static void matmul_rows(const float* a, const float* b, float* c, std::int64_t lo, std::int64_t hi) {
    for (std::int64_t i = lo; i < hi; ++i)
        for (std::int64_t k = 0; k < N; ++k) {
            const float aik = a[i * N + k];
            for (std::int64_t j = 0; j < N; ++j) c[i * N + j] += aik * b[k * N + j];
        }
}

int main() {
    double t = now();
    const std::int64_t f = fib(32);
    std::printf("RESULT fib %.6f %lld\n", (now() - t) * 1000, (long long)f);

    Buf x(V), y(V, 0.0f);
    for (std::int64_t i = 0; i < V; ++i) x[i] = float(i % 17) * 0.25f - 2.0f;
    t = now();
    for (std::int64_t r = 0; r < REPS; ++r)
        for (std::int64_t i = 0; i < V; ++i) y[i] = std::max(0.5f * y[i] + 1.5f * x[i], 0.0f);
    const double t_saxpy = now() - t;
    double sy = 0;
    for (float v : y) sy += v;
    std::printf("RESULT saxpy_relu %.6f %.17g\n", t_saxpy * 1000, sy);

    const auto a = matrix(0, 13), b = matrix(5, 7);
    Buf c1(N * N, 0.0f), c2(N * N, 0.0f);
    t = now();
    matmul_rows(a.data(), b.data(), c1.data(), 0, N);
    std::printf("RESULT matmul_1t %.6f %.17g\n", (now() - t) * 1000, checksum(c1));

    const std::int64_t nt = std::max(1u, std::thread::hardware_concurrency());
    t = now();
    {
        std::vector<std::jthread> pool;
        for (std::int64_t w = 0; w < nt; ++w)
            pool.emplace_back(matmul_rows, a.data(), b.data(), c2.data(), N * w / nt, N * (w + 1) / nt);
    }
    std::printf("RESULT matmul_mt %.6f %.17g\n", (now() - t) * 1000, checksum(c2));

    Buf s(ROWS * COLS);
    for (std::int64_t i = 0; i < ROWS; ++i)
        for (std::int64_t j = 0; j < COLS; ++j) s[i * COLS + j] = float((i * 31 + j * 17) % 101) * 0.05f - 2.5f;
    t = now();
    for (std::int64_t i = 0; i < ROWS; ++i) {
        float* row = &s[i * COLS];
        float m = row[0];
        for (std::int64_t j = 0; j < COLS; ++j) m = std::max(m, row[j]);
        float z = 0;
        for (std::int64_t j = 0; j < COLS; ++j) {
            const float e = std::exp(row[j] - m);
            row[j] = e;
            z += e;
        }
        const float inv = 1.0f / z;
        for (std::int64_t j = 0; j < COLS; ++j) row[j] *= inv;
    }
    const double t_soft = now() - t;
    double ss = 0;
    for (std::int64_t i = 0; i < ROWS; ++i)
        for (std::int64_t j = 0; j < COLS; ++j) ss += double(s[i * COLS + j]) * double(j % 10);
    std::printf("RESULT softmax %.6f %.17g\n", t_soft * 1000, ss);
}
