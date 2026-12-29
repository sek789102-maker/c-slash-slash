//! Tensor storage: inline `Fixed` (static shape), owned `Heap` (move-only RAII) and
//! non-owning strided `View`; slicing, broadcasting, copies, reductions and file I/O.

pub const TENSOR: &str = r#"
namespace c2rt {
using i64 = std::int64_t;

template <class T, int R>
struct View {
    T* d;
    i64 n[R];
    i64 s[R];
};

template <class T, i64... D>
struct Fixed {
    static constexpr int R = sizeof...(D);
    static constexpr i64 N = (D * ...);
    alignas(64) T d[N];
};

inline void* sys_alloc(std::size_t sz) noexcept {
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

/// Opens a file for save/load. Portable programs may write `/tmp/...`: on Windows that
/// prefix maps to the user's temp directory.
inline std::FILE* open_file(std::string_view path, const char* mode) noexcept {
    char name[4096];
#if defined(_WIN32)
    if (path.substr(0, 5) == "/tmp/") {
        const char* tmp = std::getenv("TEMP");
        std::snprintf(name, sizeof name, "%s\\%.*s", tmp ? tmp : ".", static_cast<int>(path.size() - 5), path.data() + 5);
        return std::fopen(name, mode);
    }
#endif
    std::snprintf(name, sizeof name, "%.*s", static_cast<int>(path.size()), path.data());
    return std::fopen(name, mode);
}

template <class T, int R>
struct Heap {
    T* d = nullptr;
    i64 n[R] = {};
    Heap() = default;
    explicit Heap(const i64 (&dims)[R]) noexcept {
        i64 total = 1;
        for (int k = 0; k < R; ++k) {
            if (dims[k] < 0) fail("<runtime>", 0, "negative tensor dimension", dims[k], 0);
            n[k] = dims[k];
            total *= dims[k];
        }
        d = static_cast<T*>(alloc_bytes(total * static_cast<i64>(sizeof(T))));
    }
    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    Heap(Heap&& o) noexcept : d(o.d) {
        for (int k = 0; k < R; ++k) n[k] = o.n[k], o.n[k] = 0;
        o.d = nullptr;
    }
    Heap& operator=(Heap&& o) noexcept {
        if (this != &o) {
            free_bytes(d);
            d = o.d;
            o.d = nullptr;
            for (int k = 0; k < R; ++k) n[k] = o.n[k], o.n[k] = 0;
        }
        return *this;
    }
    ~Heap() { free_bytes(d); }
    i64 size() const noexcept {
        i64 t = 1;
        for (int k = 0; k < R; ++k) t *= n[k];
        return t;
    }
};

template <class T, int R>
inline View<T, R> view(const View<T, R>& v) noexcept { return v; }
template <class T, int R>
inline View<T, R> view(const Heap<T, R>& h) noexcept {
    View<T, R> v;
    v.d = h.d;
    i64 st = 1;
    for (int k = R - 1; k >= 0; --k) v.n[k] = h.n[k], v.s[k] = st, st *= h.n[k];
    return v;
}
template <class T, i64... D>
inline View<T, sizeof...(D)> view(const Fixed<T, D...>& f) noexcept {
    constexpr int R = sizeof...(D);
    View<T, R> v;
    v.d = const_cast<T*>(f.d);
    const i64 dims[R] = {D...};
    i64 st = 1;
    for (int k = R - 1; k >= 0; --k) v.n[k] = dims[k], v.s[k] = st, st *= dims[k];
    return v;
}

template <class T, int R>
inline i64 numel(const View<T, R>& v) noexcept {
    i64 t = 1;
    for (int k = 0; k < R; ++k) t *= v.n[k];
    return t;
}
template <class T, int R>
inline bool contiguous(const View<T, R>& v) noexcept {
    i64 st = 1;
    for (int k = R - 1; k >= 0; --k) {
        if (v.n[k] != 1 && v.s[k] != st) return false;
        st *= v.n[k];
    }
    return true;
}
template <class X>
inline i64 dim(const X& x, int axis) noexcept { return view(x).n[axis]; }

/// Slice spec per input axis: {kind (0 = index, 1 = range), lo, hi (-1 = end)}.
template <int R>
struct Spec {
    i64 a[3 * R];
};
template <int RO, class T, int R>
inline View<T, RO> slice(View<T, R> v, const Spec<R>& sp, const char* file, int line) noexcept {
    View<T, RO> o;
    o.d = v.d;
    int k = 0;
    for (int ax = 0; ax < R; ++ax) {
        i64 kind = sp.a[3 * ax], lo = sp.a[3 * ax + 1], hi = sp.a[3 * ax + 2];
        if (kind == 0) {
            if (lo < 0 || lo >= v.n[ax]) fail(file, line, "index out of bounds", lo, v.n[ax]);
            o.d += lo * v.s[ax];
        } else {
            if (hi < 0) hi = v.n[ax];
            if (lo < 0 || hi > v.n[ax] || lo >= hi) fail(file, line, "slice out of range", lo, hi);
            o.d += lo * v.s[ax];
            o.n[k] = hi - lo;
            o.s[k] = v.s[ax];
            ++k;
        }
    }
    return o;
}
template <class T>
inline View<T, 2> transpose(View<T, 2> v) noexcept {
    std::swap(v.n[0], v.n[1]);
    std::swap(v.s[0], v.s[1]);
    return v;
}

/// Broadcasts `v` to the rank-RO shape `out` (stride 0 on stretched axes).
template <int RO, class T, int R>
inline View<T, RO> bcast(const View<T, R>& v, const i64 (&out)[RO], const char* file, int line) noexcept {
    View<T, RO> o;
    o.d = v.d;
    for (int k = 0; k < RO; ++k) {
        int src = k - (RO - R);
        if (src < 0) {
            o.n[k] = out[k], o.s[k] = 0;
        } else if (v.n[src] == out[k]) {
            o.n[k] = out[k], o.s[k] = v.s[src];
        } else if (v.n[src] == 1) {
            o.n[k] = out[k], o.s[k] = 0;
        } else {
            fail(file, line, "shape mismatch in tensor expression", v.n[src], out[k]);
        }
    }
    return o;
}
/// Folds operand shape `n` (rank R) into the broadcast result `out` (rank RO).
template <int RO, int R>
inline void bshape(i64 (&out)[RO], const i64 (&n)[R], const char* file, int line) noexcept {
    for (int k = 0; k < R; ++k) {
        i64& o = out[k + (RO - R)];
        if (o == 1 || o == -1) o = n[k];
        else if (n[k] != 1 && n[k] != o) fail(file, line, "shapes cannot be broadcast together", o, n[k]);
    }
}
template <int R>
inline void check_dims(const i64 (&n)[R], const i64 (&want)[R], const char* file, int line) noexcept {
    for (int k = 0; k < R; ++k)
        if (want[k] >= 0 && n[k] != want[k]) fail(file, line, "tensor shape does not match the declared type", n[k], want[k]);
}

/// Elementwise copy (with conversion) between views of equal shape.
template <class D, class S, int R>
inline void copy(View<D, R> dst, View<S, R> src) noexcept {
    if constexpr (R == 1) {
        for (i64 i = 0; i < dst.n[0]; ++i) dst.d[i * dst.s[0]] = cvt<D>(src.d[i * src.s[0]]);
    } else {
        for (i64 i = 0; i < dst.n[0]; ++i) {
            View<D, R - 1> a;
            View<S, R - 1> b;
            a.d = dst.d + i * dst.s[0];
            b.d = src.d + i * src.s[0];
            for (int k = 1; k < R; ++k) a.n[k - 1] = dst.n[k], a.s[k - 1] = dst.s[k], b.n[k - 1] = src.n[k], b.s[k - 1] = src.s[k];
            copy(a, b);
        }
    }
}

/// A view passed to a `&` / `&mut` tensor parameter: itself when contiguous, otherwise
/// a contiguous copy (written back at the end of the call for `&mut`).
template <class T, int R>
struct Dense {
    View<T, R> v;
    View<T, R> back;
    T* own = nullptr;
    bool write = false;
    Dense(View<T, R> src, bool w) noexcept : v(src), back(src), write(w) {
        if (contiguous(src)) return;
        i64 total = 1;
        for (int k = 0; k < R; ++k) total *= src.n[k];
        own = static_cast<T*>(alloc_bytes((total > 0 ? total : 1) * static_cast<i64>(sizeof(T))));
        v.d = own;
        i64 s = 1;
        for (int k = R - 1; k >= 0; --k) v.s[k] = s, s *= src.n[k];
        copy(v, src);
    }
    Dense(const Dense&) = delete;
    Dense& operator=(const Dense&) = delete;
    ~Dense() {
        if (!own) return;
        if (write) copy(back, v);
        free_bytes(own);
    }
    operator View<T, R>() const noexcept { return v; }
};

template <class T, int R>
inline Dense<T, R> dense(View<T, R> v, bool write) noexcept {
    return Dense<T, R>(v, write);
}
template <class T, int R>
inline Heap<T, R> to_heap(Heap<T, R>&& h) noexcept { return std::move(h); }
template <class X>
inline auto to_heap(const X& x) noexcept {
    auto v = view(x);
    using T = std::remove_pointer_t<decltype(v.d)>;
    constexpr int R = sizeof(v.n) / sizeof(i64);
    Heap<T, R> h(v.n);
    copy(view(h), v);
    return h;
}
template <class F, class X>
inline F to_fixed(const X& x, const char* file, int line) noexcept {
    F f;
    auto dst = view(f);
    auto src = view(x);
    check_dims(src.n, dst.n, file, line);
    copy(dst, src);
    return f;
}
template <class T, int R>
inline Heap<T, R> checked(Heap<T, R>&& h, const i64 (&want)[R], const char* file, int line) noexcept {
    check_dims(h.n, want, file, line);
    return std::move(h);
}
template <class T, int R>
inline void fill(View<T, R> v, T x) noexcept {
    if (contiguous(v)) {
        i64 n = numel(v);
        for (i64 i = 0; i < n; ++i) v.d[i] = x;
        return;
    }
    if constexpr (R == 1) {
        for (i64 i = 0; i < v.n[0]; ++i) v.d[i * v.s[0]] = x;
    } else {
        for (i64 i = 0; i < v.n[0]; ++i) {
            View<T, R - 1> a;
            a.d = v.d + i * v.s[0];
            for (int k = 1; k < R; ++k) a.n[k - 1] = v.n[k], a.s[k - 1] = v.s[k];
            fill(a, x);
        }
    }
}
template <class T, int R>
inline Heap<T, R> full(T x, const i64 (&dims)[R]) noexcept {
    Heap<T, R> h(dims);
    fill(view(h), x);
    return h;
}

/// Sum of all elements (halves accumulate in float, integers in i64).
template <class A, class T, int R>
inline A sum_all(View<T, R> v) noexcept {
    if constexpr (R == 1) {
        A acc = 0;
        if (v.s[0] == 1) {
            for (i64 i = 0; i < v.n[0]; ++i) acc += static_cast<A>(v.d[i]);
        } else {
            for (i64 i = 0; i < v.n[0]; ++i) acc += static_cast<A>(v.d[i * v.s[0]]);
        }
        return acc;
    } else {
        A acc = 0;
        for (i64 i = 0; i < v.n[0]; ++i) {
            View<T, R - 1> a;
            a.d = v.d + i * v.s[0];
            for (int k = 1; k < R; ++k) a.n[k - 1] = v.n[k], a.s[k - 1] = v.s[k];
            acc += sum_all<A>(a);
        }
        return acc;
    }
}

/// Binary tensor files: "C2T1", elem size, rank, dims, raw row-major data.
template <class X>
inline bool save(std::string_view path, const X& x) noexcept {
    auto v = view(x);
    using T = std::remove_pointer_t<decltype(v.d)>;
    constexpr int R = sizeof(v.n) / sizeof(i64);
    auto h = to_heap(v);
    std::FILE* f = open_file(path, "wb");
    if (!f) return false;
    const std::int32_t hdr[3] = {0x31543243, static_cast<std::int32_t>(sizeof(T)), R};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(h.n, sizeof(i64), R, f) == static_cast<std::size_t>(R);
    ok = ok && std::fwrite(h.d, sizeof(T), static_cast<std::size_t>(h.size()), f) == static_cast<std::size_t>(h.size());
    return std::fclose(f) == 0 && ok;
}
/// Loads into an existing tensor; the file's shape must match exactly.
template <class X>
inline bool load(std::string_view path, const X& x) noexcept {
    auto v = view(x);
    using T = std::remove_pointer_t<decltype(v.d)>;
    constexpr int R = sizeof(v.n) / sizeof(i64);
    std::FILE* f = open_file(path, "rb");
    if (!f) return false;
    std::int32_t hdr[3];
    i64 n[R];
    bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == 0x31543243 && hdr[1] == static_cast<std::int32_t>(sizeof(T)) && hdr[2] == R;
    ok = ok && std::fread(n, sizeof(i64), R, f) == static_cast<std::size_t>(R);
    for (int k = 0; ok && k < R; ++k) ok = n[k] == v.n[k];
    if (ok) {
        Heap<T, R> h(n);
        ok = std::fread(h.d, sizeof(T), static_cast<std::size_t>(h.size()), f) == static_cast<std::size_t>(h.size());
        if (ok) copy(v, view(h));
    }
    std::fclose(f);
    return ok;
}

/// Frees a local tensor after its last use (emitted by the compiler's memory planning).
template <class T, int R>
inline void release(Heap<T, R>& h) noexcept {
    Heap<T, R> gone(std::move(h));
}
}  // namespace c2rt
"#;
