//! Tensor memory: a caching allocator with size classes and per-thread free lists (see
//! `alloc_bytes`), used by every tensor, device buffer of the CPU emulation and GEMM
//! packing buffer.

pub const ALLOC: &str = r#"
namespace c2rt {
using i64 = std::int64_t;

inline void* sys_alloc(std::size_t sz) noexcept {
    sz = (sz + 63) & ~std::size_t(63);  // aligned_alloc needs a multiple of the alignment
#if defined(_WIN32)
    void* p = _aligned_malloc(sz, 64);  // Windows has no std::aligned_alloc
#else
    void* p = std::aligned_alloc(64, sz);
#endif
    if (!p) fail("<runtime>", 0, "out of memory", static_cast<i64>(sz), 0);
    return p;
}

inline void sys_free(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

/// Tensor memory. Blocks come in size classes (four per power of two from 64 bytes),
/// each with a 64-byte header holding its class. A freed block goes to the freeing
/// thread's cache and is handed out again for the next request of the same class, so a
/// training or decoding loop stops calling the system allocator after its first
/// iteration (with the compiler freeing tensors after their last use, this amounts to
/// a memory plan found at run time). No locks: each thread owns its cache, claimed once
/// through a trivial thread_local index (MinGW-safe). `C2_MEM=1` prints statistics.
inline constexpr int MEM_CLASSES = 4 * 40;
inline constexpr int MEM_SLOTS = 256;
inline constexpr i64 MEM_CACHE_CAP = i64(1) << 30;
struct MemHeader {
    int cls;
    MemHeader* next;
};
struct MemCache {
    MemHeader* head[MEM_CLASSES];
    i64 bytes;
};
inline MemCache mem_caches[MEM_SLOTS];
struct MemStats {
    std::atomic<i64> live{0}, peak{0}, sys{0}, reused{0};
};
inline MemStats mem_stats;

inline std::size_t mem_class_size(int c) noexcept { return (std::size_t(64) << (c / 4)) / 4 * static_cast<std::size_t>(4 + c % 4); }
inline int mem_class(std::size_t sz) noexcept {
    int c = 0;
    while (c + 4 < MEM_CLASSES && mem_class_size(c + 4) < sz) c += 4;
    while (c < MEM_CLASSES && mem_class_size(c) < sz) ++c;
    return c;
}
inline int mem_slot() noexcept {
    static std::atomic<int> next{0};
    thread_local int slot = -1;
    if (slot < 0) slot = next.fetch_add(1, std::memory_order_relaxed);
    return slot;
}
inline void mem_report() {
    const double mib = 1.0 / (1 << 20);
    const i64 sys = mem_stats.sys.load(), reused = mem_stats.reused.load();
    std::fprintf(stderr, "c2 memory: peak %.1f MiB of tensors; %lld blocks from the system, %lld reused (%.0f%%)\n",
                 static_cast<double>(mem_stats.peak.load()) * mib, static_cast<long long>(sys), static_cast<long long>(reused),
                 sys + reused > 0 ? 100.0 * static_cast<double>(reused) / static_cast<double>(sys + reused) : 0.0);
}
inline void mem_note(i64 bytes) noexcept {
    const i64 now = mem_stats.live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    i64 peak = mem_stats.peak.load(std::memory_order_relaxed);
    while (now > peak && !mem_stats.peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
    }
    static std::atomic<int> once{0};
    if (once.load(std::memory_order_relaxed) == 0 && once.exchange(1) == 0) {
        const char* e = std::getenv("C2_MEM");
        if (e && *e && *e != '0') std::atexit(mem_report);
    }
}

inline void* alloc_bytes(i64 bytes) noexcept {
    const std::size_t want = static_cast<std::size_t>(bytes > 0 ? bytes : 1);
    const int c = mem_class(want);
    MemHeader* h = nullptr;
    if (c < MEM_CLASSES) {
        const int slot = mem_slot();
        if (slot < MEM_SLOTS && mem_caches[slot].head[c]) {
            MemCache& m = mem_caches[slot];
            h = m.head[c];
            m.head[c] = h->next;
            m.bytes -= static_cast<i64>(mem_class_size(c));
            mem_stats.reused.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const std::size_t size = c < MEM_CLASSES ? mem_class_size(c) : (want + 63) & ~std::size_t(63);
    if (!h) {
        h = static_cast<MemHeader*>(sys_alloc(size + 64));
        mem_stats.sys.fetch_add(1, std::memory_order_relaxed);
    }
    h->cls = c;
    mem_note(static_cast<i64>(size));
    return reinterpret_cast<char*>(h) + 64;
}

inline void free_bytes(void* p) noexcept {
    if (!p) return;
    MemHeader* h = reinterpret_cast<MemHeader*>(static_cast<char*>(p) - 64);
    const int c = h->cls;
    const i64 size = c < MEM_CLASSES ? static_cast<i64>(mem_class_size(c)) : 0;
    mem_stats.live.fetch_sub(size, std::memory_order_relaxed);
    const int slot = mem_slot();
    if (c < MEM_CLASSES && slot < MEM_SLOTS && mem_caches[slot].bytes + size <= MEM_CACHE_CAP) {
        MemCache& m = mem_caches[slot];
        h->next = m.head[c];
        m.head[c] = h;
        m.bytes += size;
        return;
    }
    sys_free(h);
}
}  // namespace c2rt
"#;
