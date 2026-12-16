#!/usr/bin/env python3
"""Cross-language benchmark runner: C// vs C++ vs Rust vs Python (see bench/README.md).

Builds bench.c2 / bench.cpp / bench.rs, runs every program --runs times (median),
checks that all languages computed the same checksums, prints a table and writes
bench/RESULTS.md.

    cargo build --release && python3 bench/run.py [--runs 5] [--cxx clang++]
"""
import argparse
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORKLOADS = [
    ("fib", "fib(32), recursive calls"),
    ("saxpy_relu", "y = max(0.5y + 1.5x, 0), 1M f32 x 10"),
    ("matmul_1t", "512x512 f32 matmul, i-k-j loops, 1 thread"),
    ("matmul_mt", "same loops, rows split over all cores"),
    ("matmul_best", "512x512 matmul, best tool of the language"),
    ("softmax", "row softmax 1024x1024 f32, 1 thread"),
]
LANGS = ["C//", "C++", "Rust", "Python", "Python+NumPy"]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw).stdout


def version(cmd):
    try:
        return sh(cmd).splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError):
        return "not found"


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def parse(out):
    res = {}
    for line in out.splitlines():
        if line.startswith("RESULT "):
            _, name, ms, check = line.split(maxsplit=3)
            res[name] = (float(ms), float(check))
    return res


def run_many(cmd, runs):
    samples = [parse(sh(cmd)) for _ in range(runs)]
    return {k: (statistics.median(s[k][0] for s in samples), samples[0][k][1]) for k in samples[0]}


def build(tmp, cxx):
    exe = ".exe" if os.name == "nt" else ""
    c2c = os.path.join(ROOT, "target", "release", "c2c" + exe)
    if not os.path.exists(c2c):
        c2c = os.path.join(ROOT, "target", "debug", "c2c" + exe)
    progs = {}
    sh([c2c, "build", os.path.join(HERE, "bench.c2"), "-o", os.path.join(tmp, "c2" + exe), "--cxx", cxx])
    progs["C//"] = [os.path.join(tmp, "c2" + exe)]
    # The same compiler and optimization flags c2c passes to it.
    flags = ["-std=c++20", "-O3", "-DNDEBUG", "-march=native", "-pthread", "-ffp-contract=fast", "-fno-exceptions", "-fno-rtti"]
    sh([cxx, *flags, os.path.join(HERE, "bench.cpp"), "-o", os.path.join(tmp, "cpp" + exe)])
    progs["C++"] = [os.path.join(tmp, "cpp" + exe)]
    if shutil.which("rustc"):
        sh(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", os.path.join(HERE, "bench.rs"), "-o", os.path.join(tmp, "rs" + exe)])
        progs["Rust"] = [os.path.join(tmp, "rs" + exe)]
    progs["Python"] = [sys.executable, os.path.join(HERE, "bench.py")]
    try:
        import numpy  # noqa: F401
        progs["Python+NumPy"] = [sys.executable, os.path.join(HERE, "bench.py"), "numpy"]
    except ImportError:
        pass
    return progs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--cxx", default=os.environ.get("CXX") or ("clang++" if shutil.which("clang++") else "g++"))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        progs = build(tmp, args.cxx)
        results = {}
        for lang, cmd in progs.items():
            print(f"running {lang} ...", file=sys.stderr, flush=True)
            results[lang] = run_many(cmd, args.runs)

    # Same answers everywhere (Python computes in f64 and Rust does not fuse
    # multiply-adds, hence a relative tolerance).
    problems = []
    for w, _ in WORKLOADS:
        checks = {l: r[w][1] for l, r in results.items() if w in r}
        ref = checks.get("C++", next(iter(checks.values()), 0.0))
        for lang, v in checks.items():
            if abs(v - ref) > 1e-5 * max(1.0, abs(ref)):
                problems.append(f"{w}: {lang} checksum {v} != {ref}")

    def cell(lang, w):
        if w not in results.get(lang, {}):
            return "—"
        ms = results[lang][w][0]
        base = results.get("C++", {}).get(w, (None,))[0]
        rel = f" ({ms / base:.2f}x)" if base else ""
        return f"{ms:.2f}{rel}"

    lines = [
        "| workload | " + " | ".join(LANGS) + " |",
        "|---|" + "---:|" * len(LANGS),
    ]
    for w, desc in WORKLOADS:
        lines.append(f"| `{w}` — {desc} | " + " | ".join(cell(l, w) for l in LANGS) + " |")
    table = "\n".join(lines)
    env = "\n".join([
        f"- CPU: {cpu_name()}, {os.cpu_count()} logical cores, {platform.system()} {platform.machine()}",
        f"- C// and C++: `{version([args.cxx, '--version'])}` (C// = c2c → this compiler)",
        f"- Rust: `{version(['rustc', '--version'])}`",
        f"- Python: `{platform.python_version()}`" + (f", NumPy `{__import__('numpy').__version__}`" if "Python+NumPy" in results else ""),
        f"- Median of {args.runs} runs per program; times in milliseconds (lower is better), ratio vs C++ in parentheses.",
    ])
    status = "all checksums agree" if not problems else "CHECKSUM MISMATCH:\n" + "\n".join(problems)
    print(table)
    print(status)
    if not args.no_write:
        with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
            f.write(f"# Benchmark results\n\nGenerated by `python3 bench/run.py`. Methodology: see [README.md](README.md).\n\n{env}\n- Correctness: {status}\n\n{table}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
