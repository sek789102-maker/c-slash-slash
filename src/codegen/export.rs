//! `c2c build --lib`: an `extern "C"` wrapper for every `@export fn` (see
//! `crate::bindings` for the ABI). Runtime errors inside an export longjmp back to its
//! wrapper, which returns 1; tensors the failed call had made are not freed.

use super::types::cpp_type;
use super::{fn_name, Gen};
use crate::ast::Program;
use crate::bindings::{exports, Arg, Mode, Ret};
use crate::types::Dim;

const RUNTIME: &str = r#"
// ---- library exports ----
#if defined(_WIN32)
#define C2_EXPORT __declspec(dllexport)
#else
#define C2_EXPORT __attribute__((visibility("default")))
#endif
namespace c2rt {
struct ExportBox {
    virtual ~ExportBox() = default;
};
template <class H>
struct ExportOf final : ExportBox {
    H h;
    explicit ExportOf(H&& x) : h(std::move(x)) {}
};
/// Checks an argument's sizes against the declared ones (-1: any).
inline bool export_sizes(const char* fn, const char* arg, const i64* n, const i64* want, int rank) noexcept {
    for (int k = 0; k < rank; ++k) {
        if (n[k] < 0 || (want[k] >= 0 && n[k] != want[k])) {
            std::snprintf(lib_error, sizeof lib_error, "%s: argument `%s` has size %lld in dimension %d, expected %lld\n", fn, arg,
                          static_cast<long long>(n[k]), k, static_cast<long long>(want[k]));
            return false;
        }
    }
    return true;
}
/// Copies a strided argument into contiguous memory.
template <class T, int R>
inline void export_gather(const View<T, R>& v, T* out) noexcept {
    i64 idx[R] = {}, total = 1;
    for (int k = 0; k < R; ++k) total *= v.n[k];
    for (i64 i = 0; i < total; ++i) {
        i64 off = 0;
        for (int k = 0; k < R; ++k) off += idx[k] * v.s[k];
        out[i] = v.d[off];
        for (int k = R - 1; k >= 0; --k) {
            if (++idx[k] < v.n[k]) break;
            idx[k] = 0;
        }
    }
}
}  // namespace c2rt
extern "C" C2_EXPORT const char* c2_error() { return c2rt::lib_error; }
extern "C" C2_EXPORT void c2_release(void* box) { delete static_cast<c2rt::ExportBox*>(box); }
"#;

impl Gen<'_> {
    pub(super) fn exports(&mut self, p: &Program) {
        self.out.push_str(RUNTIME);
        for (f, args, ret) in exports(p) {
            let (mut params, mut prep, mut call) = (Vec::new(), Vec::new(), Vec::new());
            for (i, (q, a)) in f.params.iter().zip(&args).enumerate() {
                let a_i = format!("a{i}");
                match a {
                    Arg::Scalar(t) => {
                        params.push(format!("{} {a_i}", cpp_type(*t)));
                        call.push(a_i);
                    }
                    Arg::Str => {
                        params.push(format!("const char* {a_i}"));
                        call.push(format!("std::string_view({a_i})"));
                    }
                    Arg::Tensor { elem, dims, mode, inline } => {
                        let (e, r) = (cpp_type(*elem), dims.len());
                        params.push(format!("void* {a_i}, const std::int64_t* {a_i}_n, const std::int64_t* {a_i}_s"));
                        let want: Vec<String> = dims.iter().map(|d| if let Dim::Fixed(n) = d { n.to_string() } else { "-1".into() }).collect();
                        prep.push(format!("const c2rt::i64 {a_i}_want[] = {{{}}};", want.join(", ")));
                        prep.push(format!("if (!c2rt::export_sizes({:?}, {:?}, {a_i}_n, {a_i}_want, {r})) return 1;", f.name, q.name));
                        let idx = |arr: &str| (0..r).map(|k| format!("{a_i}_{arr}[{k}]")).collect::<Vec<_>>().join(", ");
                        prep.push(format!("c2rt::View<{e}, {r}> {a_i}_v{{static_cast<{e}*>({a_i}), {{{}}}, {{{}}}}};", idx("n"), idx("s")));
                        match (mode, inline) {
                            // Functions index `&tensor`s as contiguous: like every call site,
                            // pass a dense copy of a strided argument (written back for `&mut`).
                            (Mode::Read | Mode::Write, _) => call.push(format!("c2rt::dense({a_i}_v, {})", *mode == Mode::Write)),
                            (Mode::Owned, false) => {
                                prep.push(format!("c2rt::Heap<{e}, {r}> {a_i}_t({{{}}});", idx("n")));
                                prep.push(format!("c2rt::export_gather({a_i}_v, {a_i}_t.d);"));
                                call.push(format!("std::move({a_i}_t)"));
                            }
                            (Mode::Owned, true) => {
                                prep.push(format!("{} {a_i}_t;", cpp_type(q.resolved.unwrap())));
                                prep.push(format!("c2rt::export_gather({a_i}_v, {a_i}_t.d);"));
                                call.push(format!("{a_i}_t"));
                            }
                        }
                    }
                }
            }
            let invoke = format!("{}({})", fn_name(&f.name), call.join(", "));
            let finish = match &ret {
                Ret::Void => format!("{invoke};"),
                Ret::Scalar(t) => {
                    params.push(format!("{}* out", cpp_type(*t)));
                    format!("*out = {invoke};")
                }
                Ret::Tensor { dims, .. } => {
                    params.push("void** out_box, void** out_data, std::int64_t* out_n".into());
                    let rt = cpp_type(f.ret_resolved.unwrap());
                    let sizes: Vec<String> = match ret {
                        Ret::Tensor { inline: true, .. } => dims.iter().enumerate().map(|(k, d)| format!("out_n[{k}] = {};", super::types::fixed(*d))).collect(),
                        _ => (0..dims.len()).map(|k| format!("out_n[{k}] = box->h.n[{k}];")).collect(),
                    };
                    format!(
                        "auto* box = new c2rt::ExportOf<{rt}>({invoke});\n    *out_box = box;\n    *out_data = static_cast<void*>(box->h.d);\n    {}",
                        sizes.join(" ")
                    )
                }
            };
            self.line(&format!("extern \"C\" C2_EXPORT int c2_{}({}) {{", f.name, params.join(", ")));
            self.indent += 1;
            self.line("std::jmp_buf c2_trap;");
            self.line("if (setjmp(c2_trap)) {");
            self.line("    c2rt::lib_trap = nullptr;");
            self.line("    return 1;");
            self.line("}");
            for l in prep {
                self.line(&l);
            }
            self.line("c2rt::lib_trap = &c2_trap;");
            for l in finish.lines() {
                self.line(l.trim_start());
            }
            self.line("c2rt::lib_trap = nullptr;");
            self.line("return 0;");
            self.indent -= 1;
            self.line("}");
        }
    }
}
