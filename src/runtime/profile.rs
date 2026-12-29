//! `--profile`: wall time per function and per tensor statement, reported to stderr at
//! exit; `C2_TRACE=file.json` also writes a Chrome trace (chrome://tracing, Perfetto)
//! of the first million timed regions. Self time excludes nested timed regions.
//! Per-thread stacks use trivial thread_locals (MinGW-safe); totals are atomics.
pub const PROFILE: &str = r#"
namespace c2rt {
struct ProfStat {
    std::atomic<i64> self{0}, total{0}, calls{0};
};
inline constexpr int PROF_MAX = 8192;
inline ProfStat prof_stats[PROF_MAX];
inline const char* const* prof_names = nullptr;
inline int prof_count = 0;
struct ProfFrame {
    int id;
    i64 start, child;
};
thread_local inline ProfFrame prof_frames[256];
thread_local inline int prof_depth = 0;
thread_local inline int prof_tid = -1;
inline std::atomic<int> prof_threads{0};
struct TraceEvent {
    int id, tid;
    i64 ts, dur;
};
inline TraceEvent* trace_events = nullptr;
inline std::atomic<i64> trace_count{0};
inline constexpr i64 TRACE_MAX = i64(1) << 20;
inline i64 prof_t0 = 0;

inline i64 prof_now() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void prof_enter(int id) noexcept {
    if (prof_depth < 256) prof_frames[prof_depth] = {id, prof_now(), 0};
    ++prof_depth;
}
inline void prof_leave() noexcept {
    if (--prof_depth >= 256 || prof_depth < 0) return;
    const ProfFrame& f = prof_frames[prof_depth];
    const i64 el = prof_now() - f.start;
    ProfStat& s = prof_stats[f.id];
    s.total.fetch_add(el, std::memory_order_relaxed);
    s.self.fetch_add(el - f.child, std::memory_order_relaxed);
    s.calls.fetch_add(1, std::memory_order_relaxed);
    if (prof_depth > 0) prof_frames[prof_depth - 1].child += el;
    if (trace_events) {
        const i64 k = trace_count.fetch_add(1, std::memory_order_relaxed);
        if (k < TRACE_MAX) {
            if (prof_tid < 0) prof_tid = prof_threads.fetch_add(1);
            trace_events[k] = {f.id, prof_tid, f.start - prof_t0, el};
        }
    }
}
struct ProfScope {
    explicit ProfScope(int id) noexcept { prof_enter(id); }
    ~ProfScope() { prof_leave(); }
    ProfScope(const ProfScope&) = delete;
    ProfScope& operator=(const ProfScope&) = delete;
};
inline void prof_json(std::FILE* f, const char* s) {
    for (; *s; ++s) {
        if (*s == '"' || *s == '\\') std::fputc('\\', f);
        std::fputc(*s, f);
    }
}
inline void prof_report() {
    int order[PROF_MAX];
    int n = 0;
    for (int i = 0; i < prof_count && i < PROF_MAX; ++i)
        if (prof_stats[i].calls.load() > 0) order[n++] = i;
    std::sort(order, order + n, [](int a, int b) { return prof_stats[a].self.load() > prof_stats[b].self.load(); });
    i64 all = 0;
    for (int k = 0; k < n; ++k) all += prof_stats[order[k]].self.load();
    std::fprintf(stderr, "\nc2 profile (wall time; self excludes the timed regions inside):\n");
    std::fprintf(stderr, "%10s %10s %6s %10s  %s\n", "self ms", "total ms", "self%", "calls", "where");
    for (int k = 0; k < n && k < 40; ++k) {
        const ProfStat& s = prof_stats[order[k]];
        std::fprintf(stderr, "%10.2f %10.2f %5.1f%% %10lld  %s\n", s.self.load() / 1e6, s.total.load() / 1e6,
                     all > 0 ? 100.0 * static_cast<double>(s.self.load()) / static_cast<double>(all) : 0.0,
                     static_cast<long long>(s.calls.load()), prof_names[order[k]]);
    }
    if (!trace_events) return;
    const char* path = std::getenv("C2_TRACE");
    std::FILE* f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "c2 profile: cannot write %s\n", path);
        return;
    }
    const i64 m = trace_count.load() < TRACE_MAX ? trace_count.load() : TRACE_MAX;
    std::fprintf(f, "{\"traceEvents\":[\n");
    for (i64 k = 0; k < m; ++k) {
        const TraceEvent& e = trace_events[k];
        std::fprintf(f, "%s{\"name\":\"", k ? ",\n" : "");
        prof_json(f, prof_names[e.id]);
        std::fprintf(f, "\",\"ph\":\"X\",\"pid\":1,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f}", e.tid, e.ts / 1e3, e.dur / 1e3);
    }
    std::fprintf(f, "\n]}\n");
    std::fclose(f);
    std::fprintf(stderr, "c2 profile: wrote %lld events to %s\n", static_cast<long long>(m), path);
}
inline void prof_init(const char* const* names, int count) {
    prof_names = names;
    prof_count = count;
    prof_t0 = prof_now();
    const char* t = std::getenv("C2_TRACE");
    if (t && *t) trace_events = static_cast<TraceEvent*>(std::calloc(static_cast<std::size_t>(TRACE_MAX), sizeof(TraceEvent)));
    std::atexit(prof_report);
}
}  // namespace c2rt
"#;
