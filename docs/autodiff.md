# Automatic differentiation

C// differentiates ordinary C// functions: loops, branches, early returns, structs,
calls into other functions, `&mut` parameters. There is no tracing and no runtime graph.
The compiler writes the derivative functions as C// source, type-checks them and
compiles them like the rest of the program, so they get the same fused, zero-overhead
C++ (or run in the interpreter). `c2c emit --grad file.c2` prints the generated code.

```c2
fn loss(w: &tensor<f32, [?]>, x: &tensor<f32, [?]>) -> f32 {
    var s: f32 = 0.0;
    for i in 0..shape(w, 0) {
        s = s + tanh(w[i] * x[i]);
    }
    return s * s;
}

var w: tensor<f32, [?]> = full(0.5, 3);
let x: tensor<f32, [?]> = full(2.0, 3);
let g = grad(loss, w, x);                 // d loss / d w, same type as w
print(g[0], gradcheck(loss, w, x) < 0.01);
w -= 0.1 * g;                             // one step of gradient descent
```

## Builtins

| Call | Result |
|---|---|
| `grad(f, x, args...)` | Gradient of `f(x, args...)` with respect to `x` (the first parameter). `f` must return `f32` or `f64`. The result has the type of `x`: a scalar, a tensor, or a struct holding the gradient of every float field. |
| `value_and_grad(f, x, args..., out)` | Returns `f(x, args...)` and writes the gradient into `out` (`&mut`, same shape as `x`). One forward and one backward pass. |
| `hvp(f, x, v, args...)` | Hessian-vector product `∇²f(x) · v` (forward-over-reverse; no Hessian is formed). |
| `jvp(f, x, v, args...)` | Directional derivative of `f`'s result along `v`: forward mode, works for any float result type. |
| `gradcheck(f, x, args...)` | Largest relative error (`f64`) between `grad` and central differences over every element of `x`; use it in tests (`< 0.01` for `f32`). |

The arguments are borrowed, never moved. Values changed through `&mut` parameters during
the forward pass are restored by the backward pass, so after `grad` they hold their old
values again.

Differentiable operations: `+ - * / @` (with broadcasting), unary `-`, `as` casts,
indexing and slicing, struct and array literals, `exp log sqrt tanh sigmoid sin cos relu
gelu abs min max fma sum sum(x, axis) transpose reshape softmax log_softmax layernorm clone full
full_like flatten einsum take scatter_add unfold fold`. `step sign round floor ceil zeros
zeros_like detach` have zero derivative: `detach(x)` marks a value as a constant (routing
decisions, max-shifts for stable softmax, targets).
Control flow is replayed exactly: `if` records the branch taken, `while` its trip count,
`for` its bounds.

Not supported inside differentiated functions (each is an error at your code):
`break`/`continue`, `return` inside a loop, pointers, atomics, `launch`, writes through
view variables, and the in-place builtins `resize`, `unflatten`, `load`.

## Mapping a function over a batch: `vmap`

`vmap(f, xs, ...)` calls `f` on every slice `xs[i, ...]` along the leading axis (a
number when `xs` is a vector) and stacks the results, which may be numbers or tensors.
Arguments after `xs` are passed to every call unchanged. `f` may not take `&mut`
parameters. The compiler generates the loop as C// source (`__ad_vmap_f`, shown by
`c2c emit --grad`), so `vmap` composes with `grad`, `hvp` and the interpreter. The calls
run one after another: `vmap` saves writing the loop, it does not batch the arithmetic
(for that, write `f` over the batch axis, e.g. `xs @ w`).

```c2
fn norm(x: &tensor<f32, [?]>) -> f32 { return sqrt(sum(x * x)); }
fn loss(w: tensor<f32, [?, ?]>, xs: &tensor<f32, [?, ?]>) -> f32 {
    return sum(vmap(norm, xs @ w));
}
let xs: tensor<f32, [?, ?]> = full(1.0, 5, 3);
let w: tensor<f32, [?, ?]> = full(0.5, 3, 2);
print(vmap(norm, xs)[0], grad(loss, w, xs)[0, 0]);
```

## Custom derivative rules: `@grad(rule)`

For a function the compiler should not differentiate itself (a non-differentiable
operation, a faster formula, a numerically stable one), write the backward rule. The
rule takes the function's parameters, then `g` (the adjoint of the result: by value for
scalars, `&` for tensors and structs), then one `&mut` adjoint per float parameter, and
adds its contribution to them:

```c2
// Straight-through estimator for quantization-aware training.
fn ste(x: &tensor<f32, [?]>, g: &tensor<f32, [?]>, dx: &mut tensor<f32, [?]>) {
    dx += g;
}
@grad(ste) fn quantize(x: &tensor<f32, [?]>) -> tensor<f32, [?]> {
    return round(x * 4.0) / 4.0;
}
fn loss(x: &tensor<f32, [?]>) -> f32 { return sum(quantize(x) * x); }
let x: tensor<f32, [?]> = full(0.3, 4);
print(grad(loss, x)[0]);
```

## Memory-saving checkpointing: `@checkpoint`

The backward pass needs values from the forward pass; by default they are kept on a tape.
A `@checkpoint fn` stores only its arguments and runs again during the backward pass,
trading compute for memory (use it on transformer blocks or other large layers):

```c2
@checkpoint fn block(x: &tensor<f32, [?]>) -> tensor<f32, [?]> {
    return tanh(x) * x;
}
fn deep(x: tensor<f32, [?]>) -> f32 { return sum(block(block(block(x)))); }
let x: tensor<f32, [?]> = full(0.5, 8);
print(grad(deep, x)[0]);
```

Checkpointed functions (and `@grad` functions) cannot take `&mut` parameters.

## Finding NaNs: `--nan-check`

`c2c run --nan-check` (or `c2c interp --nan-check`) checks every float that a
declaration or assignment stores, including those in generated derivative code, and stops
at the first NaN or infinity with the `.c2` line that produced it:

```
model.c2:14: runtime error: NaN or infinity in `logits` (element 37)
model.c2:9: runtime error: NaN or infinity in the gradient of `h` (element 2)
```

## How it works

For `grad(f, ...)` the compiler generates, for `f` and every function it calls:

- `__fwd_f`: `f`'s body, also pushing onto a typed LIFO tape what the backward pass needs:
  the old value before each assignment, the branch of each `if`, the trip count of each
  `while`, the bounds of each `for`, and the locals of each block when it ends.
- `__rev_f_<mask>`: the backward pass. It pops the tape in reverse order, restores
  overwritten values, and accumulates adjoints into `&mut` adjoint parameters, only for
  the active arguments (`mask`) and only for active variables (activity analysis).
- `__jvp_f_<mask>` (for `jvp` and `hvp`): forward mode, a tangent beside every value.
  Applied to the generated gradient function, it gives Hessian-vector products. Tape
  traffic carries tangents too.

Generated code is ordinary C//: it is type-checked, fused into kernels and compiled.
Errors in it are mapped back to the user statement it came from.
