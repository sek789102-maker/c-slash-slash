//! Model-building kernels: `einsum` (pairwise contractions packed into GEMM calls),
//! `take` / `scatter_add` (row gather and its adjoint) and `unfold` / `fold`
//! (channels-last patch matrices for 1-D, 2-D and 3-D convolutions, and their adjoint).
//! Summation orders match the interpreter's (`src/interp/model.rs`).

pub const MODEL: &str = r#"
namespace c2rt {
template <class T>
using ein_acc = std::conditional_t<std::is_same_v<T, double>, double, float>;

/// Copies the strided tensor (dims n, strides s, rank r) at `src` into contiguous `dst`.
template <class D, class T>
inline void gather_strided(const T* src, int r, const i64* n, const i64* s, D* dst) noexcept {
    i64 total = 1;
    for (int k = 0; k < r; ++k) total *= n[k];
    if (total == 0) return;
    if (r == 0) {
        dst[0] = cvt<D>(src[0]);
        return;
    }
    const i64 inner = n[r - 1], is = s[r - 1];
    i64 idx[16] = {};
    const T* p = src;
    for (i64 done = 0; done < total; done += inner) {
        D* o = dst + done;
        if (is == 1) {
            for (i64 j = 0; j < inner; ++j) o[j] = cvt<D>(p[j]);
        } else {
            for (i64 j = 0; j < inner; ++j) o[j] = cvt<D>(p[j * is]);
        }
        for (int k = r - 2; k >= 0; --k) {
            p += s[k];
            if (++idx[k] < n[k]) break;
            p -= s[k] * n[k];
            idx[k] = 0;
        }
    }
}

/// One einsum operand: data, shape, strides and one label per axis.
struct EinOp {
    const void* d;
    int r;
    i64 n[16];
    i64 s[16];
    const char* lab;
};
template <class T, int R>
inline EinOp ein_op(const View<T, R>& v, const char* lab) noexcept {
    EinOp o{v.d, R, {}, {}, lab};
    for (int k = 0; k < R; ++k) o.n[k] = v.n[k], o.s[k] = v.s[k];
    return o;
}
inline bool ein_has(const char* s, char c) noexcept {
    for (; *s; ++s)
        if (*s == c) return true;
    return false;
}
/// Packs operand `o` contiguously with its axes in label order `order`.
template <class Acc, class T>
inline void ein_pack(const EinOp& o, const char* order, Acc* dst) noexcept {
    i64 n[16], s[16];
    int r = 0;
    for (const char* c = order; *c; ++c, ++r) {
        int ax = 0;
        while (o.lab[ax] != *c) ++ax;
        n[r] = o.n[ax], s[r] = o.s[ax];
    }
    gather_strided<Acc>(static_cast<const T*>(o.d), r, n, s, dst);
}
/// Sums the leading `lead` blocks of `rest` values in place (in order, from zero).
template <class Acc>
inline void ein_reduce(Acc* p, i64 lead, i64 rest) noexcept {
    for (i64 i = 0; i < rest; ++i) p[i] = Acc(0) + p[i];
    for (i64 b = 1; b < lead; ++b)
        for (i64 i = 0; i < rest; ++i) p[i] += p[b * rest + i];
}

/// One contraction step: `a` with `b` (or `a` alone when `b` is null) into labels `lo`.
template <class T, int RO>
inline Heap<T, RO> ein_core(const EinOp& a, const EinOp* b, const char* lo, const char* file, int line) {
    using Acc = ein_acc<T>;
    i64 sz[128];
    for (auto& v : sz) v = -1;
    auto note = [&](const EinOp& o) {
        for (int k = 0; k < o.r; ++k) {
            i64& v = sz[static_cast<unsigned char>(o.lab[k])];
            if (v >= 0 && v != o.n[k]) fail(file, line, "einsum axis sizes differ", v, o.n[k]);
            v = o.n[k];
        }
    };
    note(a);
    if (b) note(*b);
    const char* lb = b ? b->lab : "";
    char bt[17] = {}, m[17] = {}, nl[17] = {}, k[17] = {}, sa[17] = {}, sb[17] = {};
    int nbt = 0, nm = 0, nn = 0, nk = 0, nsa = 0, nsb = 0;
    for (const char* c = lo; *c; ++c) {
        const bool ia = ein_has(a.lab, *c), ib = ein_has(lb, *c);
        if (ia && ib) bt[nbt++] = *c;
        else if (ia) m[nm++] = *c;
        else nl[nn++] = *c;
    }
    for (const char* c = a.lab; *c; ++c) {
        if (ein_has(lo, *c)) continue;
        if (ein_has(lb, *c)) k[nk++] = *c;
        else sa[nsa++] = *c;
    }
    for (const char* c = lb; *c; ++c)
        if (!ein_has(a.lab, *c) && !ein_has(lo, *c)) sb[nsb++] = *c;
    auto prod = [&](const char* s) {
        i64 p = 1;
        for (; *s; ++s) p *= sz[static_cast<unsigned char>(*s)];
        return p;
    };
    auto join = [](char* out, std::initializer_list<const char*> parts) {
        for (const char* p : parts)
            for (; *p; ++p) *out++ = *p;
        *out = 0;
    };
    const i64 B = prod(bt), M = prod(m), N = prod(nl), K = prod(k), SA = prod(sa), SB = prod(sb);
    char oa[33], oc[33];
    join(oa, {sa, bt, m, k});
    join(oc, {bt, m, nl});
    Heap<Acc, 1> pa({SA * B * M * K});
    ein_pack<Acc, T>(a, oa, pa.d);
    ein_reduce(pa.d, SA, B * M * K);
    Heap<Acc, 1> pc;
    const Acc* c_data = pa.d;  // one operand: the packed, reduced `a` is the result
    if (b) {
        char ob[33];
        join(ob, {sb, bt, k, nl});
        Heap<Acc, 1> pb({SB * B * K * N});
        ein_pack<Acc, T>(*b, ob, pb.d);
        ein_reduce(pb.d, SB, B * K * N);
        pc = Heap<Acc, 1>({B * M * N});
        Acc* pcd = pc.d;
        const Acc *pad = pa.d, *pbd = pb.d;
        auto one = [&](unsigned bi) {
            const Acc* A = pad + bi * M * K;
            const Acc* Bm = pbd + bi * K * N;
            Acc* C = pcd + bi * M * N;
            if (K > 0 && M * N * K >= (1 << 15)) {
                View<Acc, 2> va, vb;
                va.d = const_cast<Acc*>(A), va.n[0] = M, va.n[1] = K, va.s[0] = K, va.s[1] = 1;
                vb.d = const_cast<Acc*>(Bm), vb.n[0] = K, vb.n[1] = N, vb.s[0] = N, vb.s[1] = 1;
                gemm<Acc>(va, vb, [&](i64 r, i64 c0, const Acc* v, i64 w) {
                    for (i64 j = 0; j < w; ++j) C[r * N + c0 + j] = v[j];
                }, file, line);
                return;
            }
            for (i64 i = 0; i < M; ++i) {
                Acc* c = C + i * N;
                for (i64 j = 0; j < N; ++j) c[j] = Acc(0);
                for (i64 p = 0; p < K; ++p) {
                    const Acc av = A[i * K + p];
                    const Acc* br = Bm + p * N;
                    for (i64 j = 0; j < N; ++j) c[j] += av * br[j];
                }
            }
        };
        if (B > 1 && B * M * N * K >= (1 << 16)) {
            Pool::get().run(static_cast<unsigned>(B), one);
        } else {
            for (i64 bi = 0; bi < B; ++bi) one(static_cast<unsigned>(bi));
        }
        c_data = pc.d;
    }
    // The result holds axes (batch, m, n); write them in output order.
    i64 dims[RO > 0 ? RO : 1], on[16], os[16];
    int r = 0;
    for (const char* c = lo; *c; ++c, ++r) {
        i64 st = 1;
        const char* at = oc;
        while (*at != *c) ++at;
        for (const char* q = at + 1; *q; ++q) st *= sz[static_cast<unsigned char>(*q)];
        on[r] = dims[r] = sz[static_cast<unsigned char>(*c)], os[r] = st;
    }
    Heap<T, RO> out(dims);
    gather_strided<T>(c_data, RO, on, os, out.d);
    return out;
}
template <int RO, class T, int RA, int RB>
inline Heap<T, RO> einsum2(View<T, RA> a, View<T, RB> b, const char* la, const char* lb, const char* lo,
                           const char* file, int line) {
    const EinOp oa = ein_op(a, la), ob = ein_op(b, lb);
    return ein_core<T, RO>(oa, &ob, lo, file, line);
}
template <int RO, class T, int RA>
inline Heap<T, RO> einsum1(View<T, RA> a, const char* la, const char* lo, const char* file, int line) {
    const EinOp oa = ein_op(a, la);
    return ein_core<T, RO>(oa, nullptr, lo, file, line);
}

/// Rows `ids` of `t` (along axis 0).
template <class T, int R, class I>
inline Heap<T, R> take(View<T, R> t, View<I, 1> ids, const char* file, int line) noexcept {
    i64 dims[R];
    dims[0] = ids.n[0];
    i64 row = 1;
    for (int k = 1; k < R; ++k) dims[k] = t.n[k], row *= t.n[k];
    Heap<T, R> out(dims);
    for (i64 i = 0; i < ids.n[0]; ++i) {
        const i64 id = static_cast<i64>(ids.d[i * ids.s[0]]);
        if (id < 0 || id >= t.n[0]) fail(file, line, "take index out of range", id, t.n[0]);
        gather_strided<T>(t.d + id * t.s[0], R - 1, t.n + 1, t.s + 1, out.d + i * row);
    }
    return out;
}

/// `n` rows of zeros with row `ids[i]` += `src[i]` (in order of i).
template <class T, int R, class I>
inline Heap<T, R> scatter_add(View<T, R> src, View<I, 1> ids, i64 n, const char* file, int line) noexcept {
    if (src.n[0] != ids.n[0]) fail(file, line, "scatter_add rows and indices differ", src.n[0], ids.n[0]);
    if (n < 0) fail(file, line, "scatter_add row count is negative", n, 0);
    i64 dims[R];
    dims[0] = n;
    i64 row = 1;
    for (int k = 1; k < R; ++k) dims[k] = src.n[k], row *= src.n[k];
    Heap<T, R> out(dims);
    for (i64 j = 0; j < n * row; ++j) out.d[j] = T(0);
    Heap<T, 1> tmp({row});
    for (i64 i = 0; i < ids.n[0]; ++i) {
        const i64 id = static_cast<i64>(ids.d[i * ids.s[0]]);
        if (id < 0 || id >= n) fail(file, line, "scatter_add index out of range", id, n);
        gather_strided<T>(src.d + i * src.s[0], R - 1, src.n + 1, src.s + 1, tmp.d);
        T* o = out.d + id * row;
        for (i64 j = 0; j < row; ++j) o[j] = cvt<T>(o[j] + tmp.d[j]);
    }
    return out;
}

/// Patch geometry of a channels-last batch [N, S..., C] for window k, stride, padding.
template <int R>
struct Patches {
    static constexpr int D = R - 2;
    i64 o[D > 0 ? D : 1], rows = 1, kk = 1, C = 0;
    template <class V>
    Patches(const V& x, i64 k, i64 st, i64 pad, const char* file, int line) noexcept {
        if (k < 1 || st < 1 || pad < 0) fail(file, line, "unfold needs k >= 1, stride >= 1, padding >= 0", k, st);
        rows = x.n[0];
        for (int d = 0; d < D; ++d) {
            const i64 span = x.n[1 + d] + 2 * pad;
            if (span < k) fail(file, line, "unfold window is larger than the padded input", k, span);
            o[d] = (span - k) / st + 1;
            rows *= o[d];
            kk *= k;
        }
        C = x.n[R - 1];
    }
    /// Calls f(row, column offset of channel 0, input offset of channel 0) for each
    /// in-bounds window position, in row-major order.
    template <class V, class F>
    void each(const V& x, i64 k, i64 st, i64 pad, F&& f) const noexcept {
        for (i64 p = 0; p < rows; ++p) {
            i64 rem = p, op[D > 0 ? D : 1];
            for (int d = D - 1; d >= 0; --d) op[d] = rem % o[d], rem /= o[d];
            const i64 base = rem * x.s[0];
            for (i64 q = 0; q < kk; ++q) {
                i64 qr = q, off = base;
                bool in = true;
                for (int d = D - 1; d >= 0; --d) {
                    const i64 kd = qr % k;
                    qr /= k;
                    const i64 i = op[d] * st - pad + kd;
                    if (i < 0 || i >= x.n[1 + d]) in = false;
                    off += i * x.s[1 + d];
                }
                if (in) f(p, q * C, off);
            }
        }
    }
};

/// [N * windows, k^d * C] matrix of windows (columns ordered by kernel offset, then channel).
template <class T, int R>
inline Heap<T, 2> unfold(View<T, R> x, i64 k, i64 st, i64 pad, const char* file, int line) noexcept {
    const Patches<R> g(x, k, st, pad, file, line);
    const i64 cols = g.kk * g.C, cs = x.s[R - 1];
    Heap<T, 2> out({g.rows, cols});
    for (i64 j = 0; j < g.rows * cols; ++j) out.d[j] = T(0);
    g.each(x, k, st, pad, [&](i64 p, i64 col, i64 off) {
        T* o = out.d + p * cols + col;
        for (i64 c = 0; c < g.C; ++c) o[c] = x.d[off + c * cs];
    });
    return out;
}

/// Adjoint of `unfold`: adds each window back into a tensor shaped like `like`.
template <class T, int R>
inline Heap<T, R> fold(View<T, 2> cols, View<T, R> like, i64 k, i64 st, i64 pad, const char* file, int line) noexcept {
    const Patches<R> g(like, k, st, pad, file, line);
    if (cols.n[0] != g.rows || cols.n[1] != g.kk * g.C) fail(file, line, "fold patch matrix does not match unfold of this shape", cols.n[0], g.rows);
    i64 dims[R];
    for (int a = 0; a < R; ++a) dims[a] = like.n[a];
    Heap<T, R> out(dims);
    const View<T, R> ov = view(out);
    for (i64 j = 0; j < out.size(); ++j) out.d[j] = T(0);
    g.each(ov, k, st, pad, [&](i64 p, i64 col, i64 off) {
        for (i64 c = 0; c < g.C; ++c) {
            T& o = out.d[off + c * ov.s[R - 1]];
            o = cvt<T>(o + cols.d[p * cols.s[0] + (col + c) * cols.s[1]]);
        }
    });
    return out;
}
}  // namespace c2rt
"#;
