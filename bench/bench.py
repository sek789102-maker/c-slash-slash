"""Python side of the cross-language benchmark (see bench/README.md).

`python3 bench.py`        pure Python: the same loops as the other languages
`python3 bench.py numpy`  Python + NumPy: the same workloads, vectorized (fib has no
                          vectorized form and is skipped; matmul uses BLAS via `@`)
Output: RESULT <workload> <milliseconds> <checksum>
"""
import math
import sys
import time

N, V, REPS, ROWS, COLS = 512, 1_000_000, 10, 1024, 1024


def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)


def report(name, t0, checksum):
    print(f"RESULT {name} {(time.perf_counter() - t0) * 1000:.6f} {checksum!r}", flush=True)


def pure():
    t = time.perf_counter()
    f = fib(32)
    report("fib", t, f)

    x = [(i % 17) * 0.25 - 2.0 for i in range(V)]
    y = [0.0] * V
    t = time.perf_counter()
    for _ in range(REPS):
        y = [max(0.5 * yi + 1.5 * xi, 0.0) for yi, xi in zip(y, x)]
    report("saxpy_relu", t, sum(y))

    a = [[((i * N + j) % 13) * 0.1 - 0.5 for j in range(N)] for i in range(N)]
    b = [[((i * N + j + 5) % 7) * 0.1 - 0.5 for j in range(N)] for i in range(N)]
    c = [[0.0] * N for _ in range(N)]
    t = time.perf_counter()
    for i in range(N):
        ci = c[i]
        for k, aik in enumerate(a[i]):
            bk = b[k]
            for j in range(N):
                ci[j] += aik * bk[j]
    report("matmul_1t", t, sum(map(sum, c)))
    # matmul_mt: CPython threads cannot run Python bytecode in parallel (GIL): skipped.

    s = [[((i * 31 + j * 17) % 101) * 0.05 - 2.5 for j in range(COLS)] for i in range(ROWS)]
    t = time.perf_counter()
    for row in s:
        m = max(row)
        e = [math.exp(v - m) for v in row]
        inv = 1.0 / sum(e)
        row[:] = [v * inv for v in e]
    report("softmax", t, sum(v * (j % 10) for row in s for j, v in enumerate(row)))


def vectorized():
    import numpy as np

    x = (np.arange(V) % 17).astype(np.float32) * np.float32(0.25) - np.float32(2.0)
    y = np.zeros(V, dtype=np.float32)
    t = time.perf_counter()
    for _ in range(REPS):
        y = np.maximum(np.float32(0.5) * y + np.float32(1.5) * x, np.float32(0.0))
    report("saxpy_relu", t, float(y.sum(dtype=np.float64)))

    k = np.arange(N * N).reshape(N, N)
    a = ((k % 13).astype(np.float32) * np.float32(0.1) - np.float32(0.5))
    b = (((k + 5) % 7).astype(np.float32) * np.float32(0.1) - np.float32(0.5))
    c = a @ b  # warm-up, like the C// built-in
    t = time.perf_counter()
    c = a @ b
    report("matmul_best", t, float(c.sum(dtype=np.float64)))

    i, j = np.meshgrid(np.arange(ROWS), np.arange(COLS), indexing="ij")
    s = ((i * 31 + j * 17) % 101).astype(np.float32) * np.float32(0.05) - np.float32(2.5)
    t = time.perf_counter()
    e = np.exp(s - s.max(axis=1, keepdims=True))
    s = e / e.sum(axis=1, keepdims=True)
    report("softmax", t, float((s.astype(np.float64) * (j % 10)).sum()))


if __name__ == "__main__":
    vectorized() if sys.argv[1:] == ["numpy"] else pure()
