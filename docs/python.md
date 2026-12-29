# Calling C// from Python and C

Mark the functions other languages may call with `@export`, then build a shared library:

```c2
/// A two-layer perceptron: gelu(x @ w1 + b1) @ w2 + b2.
@export fn mlp(x: &tensor<f32, [?, ?]>, w1: &tensor<f32, [?, ?]>, b1: &tensor<f32, [?]>, w2: &tensor<f32, [?, ?]>, b2: &tensor<f32, [?]>) -> tensor<f32, [?, ?]> {
    return gelu(x @ w1 + b1) @ w2 + b2;
}

/// How many primes are below `n`.
@export fn count_primes(n: i64) -> i64 {
    var composite: tensor<u8, [?]> = zeros(max(n, 2));
    var count: i64 = 0;
    for i in 2..n {
        if composite[i] == 0 {
            count += 1;
            var j = i * i;
            while j < n {
                composite[j] = 1;
                j += i;
            }
        }
    }
    return count;
}

print(count_primes(100));
```

```text
$ c2c build --python fast.c2
c2c: built libfast.so (parallel backend: thread pool)
c2c: wrote fast.h
c2c: wrote fast.py
```

```python
import numpy as np
import fast

x = np.random.rand(64, 32).astype(np.float32)
y = fast.mlp(x, w1, b1, w2, b2)        # numpy arrays in, a numpy array out
print(fast.count_primes(10_000_000))   # 664579 in 0.06 s; the same loop in Python takes 1.4 s
```

`--python` writes the library (`lib<name>.so`, `lib<name>.dylib` on macOS,
`<name>.dll` on Windows), a C header `<name>.h` and the module `<name>.py` next to
each other; `--lib` writes only the library and the header. The module needs numpy and
loads the library from its own folder, so the three files move together. Statements
outside functions are left out of the library: run the file with `c2c run` to try the
functions, as [examples/python_ext.c2](../examples/python_ext.c2) does.

## What can cross

| C// parameter | Python | C |
|---|---|---|
| numbers, `bool` | `int`, `float`, `bool` | `int64_t`, `float`, `bool`, ... |
| `str` | `str` | `const char*` |
| `&tensor<T, ...>` | anything `np.asarray` accepts | data, sizes, strides |
| `&mut tensor<T, ...>` | a numpy array of exactly `T`, changed in place | data, sizes, strides |
| `tensor<T, ...>` | anything `np.asarray` accepts (copied) | data, sizes, strides |

Results may be numbers, `bool` or tensors; a tensor comes back as a new numpy array.
Tensor elements may be any integer or float type except `bf16` (`f16` is
`numpy.float16`). Structs, pointers and atomics cannot cross; `c2c` says so at the
function. The Python module checks ranks and fixed sizes (`tensor<f32, [?, 3]>` needs 3
columns) before calling. Strided arrays (`a.T`, `a[:, ::2]`) are passed without
copying when the function reads them, and written back when it changes them.

## Errors

A runtime error in an exported function (a shape mismatch, an index out of bounds in
a `--debug` build) raises `RuntimeError` with the C// file and line:

```text
RuntimeError: fast.c2:3: runtime error: shape mismatch in tensor expression (8 vs 5)
```

The library stays usable afterwards, but the tensors that call had allocated are not
freed, and an error inside a `parallel for`, `exit()` or a GPU error still ends the
process.

## From C

Every export `f` is `int c2_f(arguments..., results...)`: it returns 0, or 1 after a
runtime error, whose message `c2_error()` returns. A tensor argument is its data
pointer, its sizes and its strides in elements (`int64_t*` each); a scalar result is
written through a pointer; a tensor result fills `void** box, T** data, int64_t*
sizes`, and `c2_release(box)` frees it when you are done with the data:

```c
#include "fast.h"

int64_t n;
if (c2_count_primes(100, &n) != 0) fprintf(stderr, "%s", c2_error());
```

Link with `-L. -lfast` (and an rpath, or `LD_LIBRARY_PATH`, to find it at run time).
Exported functions may be called from several threads at once; each call has its own
error message.
