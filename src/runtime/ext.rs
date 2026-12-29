//! v0.6 runtime: value utilities over scalars, tensors and structs (`zeros_like`, `clone`,
//! `flatten`, struct save/load, ...), reshape/resize, bytes and files, and the typed LIFO
//! tape used by generated autodiff code. Structs are visited through the `c2_zip`
//! function codegen emits after every struct definition (found by ADL).

pub const EXT: &str = r#"
#include <bit>
#include <vector>
namespace c2rt {
template <class X> struct kind_of { static constexpr int k = 0; };
template <class T, int R> struct kind_of<Heap<T, R>> { static constexpr int k = 1; };
template <class T, int R> struct kind_of<View<T, R>> { static constexpr int k = 2; };
template <class T, i64... D> struct kind_of<Fixed<T, D...>> { static constexpr int k = 3; };
template <class X> constexpr bool is_tensor_v = kind_of<std::remove_cvref_t<X>>::k != 0;
template <class X> concept Rec = requires(X& x) { c2_zip([](auto&...) {}, x); };
template <class T> constexpr bool is_float_v = std::is_floating_point_v<T> || std::is_same_v<T, f16> || std::is_same_v<T, bf16>;

// ---- zeros_like / clone / full_like ----------------------------------------------
template <class X> inline auto zeros_like(const X& x) noexcept;
template <class X> inline auto clone(const X& x) noexcept;
template <class X>
inline auto zeros_like(const X& x) noexcept {
    if constexpr (Rec<X>) {
        X o{};
        c2_zip([](auto& a, const auto& b) { a = zeros_like(b); }, o, x);
        return o;
    } else if constexpr (kind_of<X>::k == 1 || kind_of<X>::k == 2) {
        auto v = view(x);
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(v.d)>>;
        constexpr int R = sizeof(v.n) / sizeof(i64);
        Heap<T, R> h(v.n);
        std::memset(static_cast<void*>(h.d), 0, static_cast<std::size_t>(h.size()) * sizeof(T));
        return h;
    } else {
        return X{};
    }
}
template <class X>
inline auto clone(const X& x) noexcept {
    if constexpr (Rec<X>) {
        X o{};
        c2_zip([](auto& a, const auto& b) { a = clone(b); }, o, x);
        return o;
    } else if constexpr (kind_of<X>::k == 1 || kind_of<X>::k == 2) {
        return to_heap(view(x));
    } else {
        return x;
    }
}
template <class X, class V>
inline auto full_like(const X& x, V value) noexcept {
    auto h = zeros_like(x);
    if constexpr (kind_of<decltype(h)>::k == 3) {
        for (auto& e : h.d) e = value;
    } else {
        for (i64 i = 0, n = h.size(); i < n; ++i) h.d[i] = value;
    }
    return h;
}

// ---- reshape / resize --------------------------------------------------------------
template <int RO>
inline void reshape_dims(i64 (&out)[RO], const i64 (&req)[RO], i64 total, const char* file, int line) noexcept {
    i64 known = 1;
    int infer = -1;
    for (int k = 0; k < RO; ++k) {
        if (req[k] == -1 && infer < 0) infer = k;
        else if (req[k] <= 0) fail(file, line, "reshape dimensions must be > 0 (or one -1)", req[k], 0);
        else known *= req[k];
        out[k] = req[k];
    }
    if (infer >= 0) {
        if (known == 0 || total % known != 0) fail(file, line, "reshape cannot infer a dimension", total, known);
        out[infer] = total / known;
        known *= out[infer];
    }
    if (known != total) fail(file, line, "reshape changes the number of elements", known, total);
}
template <int RO, class T, int R>
inline View<T, RO> reshape_view(View<T, R> v, const i64 (&req)[RO], const char* file, int line) noexcept {
    if (!contiguous(v)) fail(file, line, "reshape needs a contiguous tensor (use clone first)", 0, 0);
    View<T, RO> o;
    o.d = v.d;
    reshape_dims(o.n, req, numel(v), file, line);
    i64 st = 1;
    for (int k = RO - 1; k >= 0; --k) o.s[k] = st, st *= o.n[k];
    return o;
}
template <int RO, class T, int R>
inline Heap<T, RO> reshape_heap(Heap<T, R>&& h, const i64 (&req)[RO], const char* file, int line) noexcept {
    Heap<T, RO> o;
    reshape_dims(o.n, req, h.size(), file, line);
    o.d = h.d;
    h.d = nullptr;
    return o;
}
template <class T, int R>
inline void resize(Heap<T, R>& h, const i64 (&dims)[R]) noexcept {
    Heap<T, R> o(dims);
    const i64 keep = std::min(o.size(), h.size());
    if (keep > 0) std::memcpy(static_cast<void*>(o.d), static_cast<const void*>(h.d), static_cast<std::size_t>(keep) * sizeof(T));
    if (o.size() > keep) std::memset(static_cast<void*>(o.d + keep), 0, static_cast<std::size_t>(o.size() - keep) * sizeof(T));
    h = std::move(o);
}

// ---- leaves: numel / flatten / unflatten (float leaves of structs) -------------------
template <class F, class X>
inline void each_float_leaf(F&& f, X& x) noexcept {
    if constexpr (Rec<std::remove_cv_t<X>>) {
        c2_zip([&](auto& a) { each_float_leaf(f, a); }, x);
    } else if constexpr (is_tensor_v<X>) {
        auto v = view(x);
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(v.d)>>;
        if constexpr (is_float_v<T>) f(v);
    } else if constexpr (is_float_v<std::remove_cv_t<X>>) {
        View<std::remove_cv_t<X>, 1> v{const_cast<std::remove_cv_t<X>*>(&x), {1}, {1}};
        f(v);
    }
}
template <class X>
inline i64 numel_all(const X& x) noexcept {
    if constexpr (is_tensor_v<X>) {
        return numel(view(x));
    } else {
        i64 n = 0;
        each_float_leaf([&](auto v) { n += numel(v); }, x);
        return n;
    }
}
template <class T, int R>
inline void for_each_elem(View<T, R> v, auto&& f) noexcept {
    i64 idx[R] = {};
    const i64 total = numel(v);
    for (i64 flat = 0; flat < total; ++flat) {
        T* p = v.d;
        for (int k = 0; k < R; ++k) p += idx[k] * v.s[k];
        f(*p);
        for (int k = R - 1; k >= 0; --k) {
            if (++idx[k] < v.n[k]) break;
            idx[k] = 0;
        }
    }
}
template <class X>
inline Heap<float, 1> flatten(const X& x) noexcept {
    const i64 n[1] = {numel_all(x)};
    Heap<float, 1> out(n);
    i64 pos = 0;
    auto take = [&](auto v) { for_each_elem(v, [&](auto& e) { out.d[pos++] = static_cast<float>(e); }); };
    if constexpr (is_tensor_v<X>) take(view(x));
    else each_float_leaf(take, x);
    return out;
}
template <class X>
inline void unflatten(X& x, View<float, 1> flat, const char* file, int line) noexcept {
    const i64 need = numel_all(x);
    if (flat.n[0] != need) fail(file, line, "unflatten size mismatch", flat.n[0], need);
    i64 pos = 0;
    auto put = [&](auto v) {
        for_each_elem(v, [&](auto& e) { e = static_cast<std::remove_reference_t<decltype(e)>>(flat.d[pos++ * flat.s[0]]); });
    };
    if constexpr (is_tensor_v<X>) put(view(x));
    else each_float_leaf(put, x);
}

// ---- struct checkpoints: every field in order, tensors as C2T1 records --------------
template <class X>
inline bool save_rec(std::FILE* f, const X& x) noexcept {
    if constexpr (Rec<X>) {
        bool ok = true;
        c2_zip([&](const auto& a) { ok = ok && save_rec(f, a); }, x);
        return ok;
    } else if constexpr (is_tensor_v<X>) {
        auto h = to_heap(view(x));
        using T = std::remove_pointer_t<decltype(h.d)>;
        constexpr int R = sizeof(h.n) / sizeof(i64);
        const std::int32_t hdr[3] = {0x31543243, static_cast<std::int32_t>(sizeof(T)), R};
        return std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(h.n, sizeof(i64), R, f) == static_cast<std::size_t>(R) &&
               std::fwrite(h.d, sizeof(T), static_cast<std::size_t>(h.size()), f) == static_cast<std::size_t>(h.size());
    } else {
        return std::fwrite(&x, sizeof x, 1, f) == 1;
    }
}
template <class X>
inline bool load_rec(std::FILE* f, X& x) noexcept {
    if constexpr (Rec<X>) {
        bool ok = true;
        c2_zip([&](auto& a) { ok = ok && load_rec(f, a); }, x);
        return ok;
    } else if constexpr (is_tensor_v<X>) {
        auto v = view(x);
        using T = std::remove_pointer_t<decltype(v.d)>;
        constexpr int R = sizeof(v.n) / sizeof(i64);
        std::int32_t hdr[3];
        i64 n[R];
        bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == 0x31543243 && hdr[1] == static_cast<std::int32_t>(sizeof(T)) && hdr[2] == R;
        ok = ok && std::fread(n, sizeof(i64), R, f) == static_cast<std::size_t>(R);
        if (!ok) return false;
        if constexpr (kind_of<X>::k == 1) {
            bool same = true;
            for (int k = 0; k < R; ++k) same = same && n[k] == v.n[k];
            if (!same) x = Heap<T, R>(n);  // dynamic tensors take the saved shape
            v = view(x);
        }
        for (int k = 0; k < R; ++k)
            if (n[k] != v.n[k]) return false;
        Heap<T, R> h(n);
        ok = std::fread(h.d, sizeof(T), static_cast<std::size_t>(h.size()), f) == static_cast<std::size_t>(h.size());
        if (ok) copy(v, view(h));
        return ok;
    } else {
        return std::fread(&x, sizeof x, 1, f) == 1;
    }
}
template <class X>
inline bool save_struct(std::string_view path, const X& x) noexcept {
    std::FILE* f = open_file(path, "wb");
    if (!f) return false;
    const std::int32_t magic = 0x31533243;  // "C2S1"
    bool ok = std::fwrite(&magic, sizeof magic, 1, f) == 1 && save_rec(f, x);
    return std::fclose(f) == 0 && ok;
}
template <class X>
inline bool load_struct(std::string_view path, X& x) noexcept {
    std::FILE* f = open_file(path, "rb");
    if (!f) return false;
    std::int32_t magic = 0;
    bool ok = std::fread(&magic, sizeof magic, 1, f) == 1 && magic == 0x31533243 && load_rec(f, x);
    std::fclose(f);
    return ok;
}

// ---- bytes and files -----------------------------------------------------------------
inline Heap<std::uint8_t, 1> byte_heap(i64 size) noexcept {
    const i64 n[1] = {size};
    return Heap<std::uint8_t, 1>(n);
}
inline Heap<std::uint8_t, 1> bytes_of(std::string_view s) noexcept {
    const i64 n[1] = {static_cast<i64>(s.size())};
    Heap<std::uint8_t, 1> h(n);
    if (!s.empty()) std::memcpy(h.d, s.data(), s.size());
    return h;
}
inline Heap<std::uint8_t, 1> read_file(std::string_view path) noexcept {
    std::FILE* f = open_file(path, "rb");
    if (!f) return byte_heap(0);
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    Heap<std::uint8_t, 1> h = byte_heap(size > 0 ? size : 0);
    const std::size_t got = size > 0 ? std::fread(h.d, 1, static_cast<std::size_t>(size), f) : 0;
    std::fclose(f);
    if (static_cast<long>(got) != size) return byte_heap(0);
    return h;
}
template <class X>
inline bool write_file(std::string_view path, const X& x) noexcept {
    auto h = to_heap(view(x));
    std::FILE* f = open_file(path, "wb");
    if (!f) return false;
    const std::size_t n = static_cast<std::size_t>(h.size());
    bool ok = n == 0 || std::fwrite(h.d, sizeof(*h.d), n, f) == n;
    return std::fclose(f) == 0 && ok;
}
template <class X>
inline void print_text(const X& x) noexcept {
    auto v = view(x);
    if (v.s[0] == 1) {
        write(reinterpret_cast<const char*>(v.d), static_cast<std::size_t>(v.n[0]));
    } else {
        for (i64 i = 0; i < v.n[0]; ++i) write(reinterpret_cast<const char*>(v.d + i * v.s[0]), 1);
    }
}

// ---- autodiff tape: one LIFO stack per value type ---------------------------------------
// Only trivial thread_locals: ones with destructors crash at thread exit with MinGW GCC 15
// (native Windows TLS). Each thread's stacks are owned by a process-wide list instead.
struct TapeHeap {
    std::mutex m;
    std::vector<std::pair<void*, void (*)(void*)>> items;
    ~TapeHeap() {
        for (auto& it : items) it.second(it.first);
    }
};
inline TapeHeap& tape_heap() {
    static TapeHeap h;
    return h;
}
template <class X>
inline X* tape_new() {
    X* x = new X();
    TapeHeap& h = tape_heap();
    std::lock_guard<std::mutex> lk(h.m);
    h.items.emplace_back(x, +[](void* p) { delete static_cast<X*>(p); });
    return x;
}
inline i64& tape_count() noexcept {
    static thread_local i64 n = 0;
    return n;
}
inline std::vector<void (*)()>& tape_clears() noexcept {
    static thread_local std::vector<void (*)()>* v = nullptr;
    if (!v) v = tape_new<std::vector<void (*)()>>();
    return *v;
}
template <class T>
inline std::vector<T>& tape() noexcept {
    static thread_local std::vector<T>* t = nullptr;
    if (!t) {
        t = tape_new<std::vector<T>>();
        tape_clears().push_back(+[] { tape<T>().clear(); });
    }
    return *t;
}
template <class T>
inline void tape_push(T v) noexcept {
    tape<T>().push_back(std::move(v));
    ++tape_count();
}
template <class T>
inline T tape_pop(const char* file, int line) noexcept {
    auto& t = tape<T>();
    if (t.empty()) fail(file, line, "autodiff tape underflow", 0, 0);
    T v = std::move(t.back());
    t.pop_back();
    --tape_count();
    return v;
}
inline void tape_clear() noexcept {
    for (auto f : tape_clears()) f();
    tape_count() = 0;
}

// ---- elementwise helpers used by gradients ----------------------------------------------
template <class T> C2_HD inline T step(T x) noexcept { return x > T(0) ? T(1) : T(0); }
template <class T> C2_HD inline T sign(T x) noexcept { return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0)); }
template <class T> C2_HD inline T gelu_grad(T x) noexcept {
    const float v = static_cast<float>(x);
    const float t = fast_tanh(0.7978845608f * (v + 0.044715f * v * v * v));
    return T(0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * 0.7978845608f * (1.0f + 0.134145f * v * v));
}
C2_HD inline double gelu_grad(double v) noexcept {
    const double t = std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v));
    return 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * v * v);
}

// ---- --nan-check: every stored float is checked where it is written ----
[[noreturn, gnu::cold]] inline void nan_fail(const char* file, int line, const char* what, i64 at, bool many) noexcept {
    if (many) std::snprintf(lib_error, sizeof lib_error, "%s:%d: runtime error: NaN or infinity in %s (element %lld)\n", file, line, what, static_cast<long long>(at));
    else std::snprintf(lib_error, sizeof lib_error, "%s:%d: runtime error: NaN or infinity in %s\n", file, line, what);
    die(101);
}
template <class X>
inline void nan_check(X&& x, const char* file, int line, const char* what) noexcept {
    using B = std::remove_cvref_t<X>;
    constexpr bool many = is_tensor_v<B> || Rec<B>;
    i64 k = 0;
    each_float_leaf([&](auto v) {
        for_each_elem(v, [&](auto& e) {
            if (!std::isfinite(static_cast<double>(e))) [[unlikely]] nan_fail(file, line, what, k, many);
            ++k;
        });
    }, x);
}
}  // namespace c2rt
"#;
