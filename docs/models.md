# Building models

C// builds models out of a handful of tensor builtins and five standard-library modules.
Every layer is ordinary C// code, so `grad` differentiates through all of it, the
interpreter runs it with identical results, and you can read or change any layer.

| Example | Shows |
|---|---|
| [`transformer_lm.c2`](../examples/transformer_lm.c2) | A decoder-only transformer (RoPE, causal multi-head attention, RMSNorm, SwiGLU) learning a copy task from scratch |
| [`transformer_moe.c2`](../examples/transformer_moe.c2) | The same with a top-2 mixture of 4 experts and the load-balancing loss |
| [`vision_graph.c2`](../examples/vision_graph.c2) | 2-D and 3-D CNNs, and semi-supervised GCN and GAT node classification |
| [`mamba_diffusion.c2`](../examples/mamba_diffusion.c2) | A Mamba block remembering a token across a sequence; a diffusion model sampled with DDIM |

## The primitives

```c2
import "std/random.c2";

var r = rng_new(1);
let a = randn(r, 4, 3, 1.0);
let b = randn(r, 3, 5, 1.0);
let y = einsum("ij,jk->ik", a, b);           // matmul; "bij,bjk->bik" is batched
let table = randn(r, 10, 8, 1.0);
let ids: tensor<i64, [3]> = [4, 0, 4];
let rows = take(table, ids);                 // embedding lookup / gather: [3, 8]
let sums = scatter_add(rows, ids, 10);       // rows summed into 10 buckets
var img: tensor<f32, [?, ?, ?, ?]> = zeros(2, 6, 6, 3);
let cols = unfold(img, 3, 1, 1);             // [2*6*6, 9*3] patches
let back = fold(cols, img, 3, 1, 1);         // the adjoint: patches summed back
let c = detach(a);                           // a constant to grad
print(shape(y, 1), shape(rows, 0), sums[4, 0] == 2.0 * table[4, 0], shape(cols, 1), shape(back, 3), numel(c));
```

`einsum` is checked at compile time: the number of operands, every operand's rank, the
labels, and the sizes of fixed axes (`einsum axis `j` has size 4 and 3`). The compiler
plans it as pairwise contractions from left to right, each a batched GEMM (the blocked
micro-kernel when the problem is large, a direct loop otherwise, batches on the thread
pool). Its derivative with respect to each operand is another `einsum`.

`take` and `scatter_add` are each other's derivatives, as are `unfold` and `fold`. Index
errors are caught at run time with the source line: `take index out of range (3 vs 3)`.

## FlashAttention and sparse matrices

`std/flash.c2` computes exact attention in blocks of 64 queries x 64 keys with an
online softmax (Dao et al.), so the `[heads, t, s]` score matrix is never stored; keys and
values may have fewer heads than queries (grouped-query attention). Its backward rule
recomputes the scores block by block. At 2048 tokens, 8 heads of 64 it took 86 ms against
2.9 s for `attention` (4 cores), with outputs equal to 4e-7; `std/llm.c2` uses it.

```c2
import "std/flash.c2";
import "std/random.c2";
import "std/sparse.c2";

var r = rng_new(1);
let q: tensor<f32, [?, ?, ?]> = reshape(randn(r, 128 * 4, 16, 1.0), 128, 4, 16);
let kv: tensor<f32, [?, ?, ?]> = reshape(randn(r, 128 * 2, 16, 1.0), 128, 2, 16);
let o = flash_attention(q, kv, kv, true);    // causal, 4 query heads over 2 kv heads
let w = randn(r, 64, 64, 1.0);
let s = prune(w, 0.9);                       // keep the largest 10% as CSR
let y = spmm(s, randn(r, 64, 8, 1.0));       // differentiable in both operands
print(shape(o, 1), csr_nnz(s), shape(y, 1));
```

## Layers: `std/layers.c2`

| Function | |
|---|---|
| `linear(x, w, b)` | `x @ w + b` |
| `rms_norm(x, g, eps)` | `x / sqrt(mean(x^2) + eps) * g`, per row |
| `silu(x)`, `swiglu(x, w1, w3, w2)` | `(silu(x @ w1) * (x @ w3)) @ w2` |
| `embedding(table, ids)` | rows of the table |
| `rope_new(t, d, base)`, `rope(x, r)` | rotary position embeddings for `[t, heads, d]` |
| `causal_mask(t)`, `attention(q, k, v, mask)` | scaled dot-product attention over `[t, heads, d]` |
| `attn_new`, `self_attention(a, x, heads, r, mask)` | multi-head self-attention with RoPE |
| `block_new`, `block(b, x, heads, r, mask)` | a pre-norm transformer block: `x + attn(norm(x))`, then `+ swiglu(norm(.))` |
| `conv1d`, `conv2d`, `conv3d(x, w, b, k, stride, pad)` | channels-last convolution, `w` is `[k^d * C_in, C_out]` |
| `causal_conv1d(x, w)` | depthwise causal convolution over `[t, c]` |
| `avg_pool2d`, `max_pool2d(x, k)`, `global_avg_pool(x)` | pooling |

A transformer language model is a few lines:

```c2
import "std/layers.c2";

struct Lm {
    emb: tensor<f32, [?, ?]>,
    blk: Block,
    norm: tensor<f32, [?]>,
    out: tensor<f32, [?, ?]>,
}

fn logits(m: &Lm, toks: &tensor<i64, [?]>, r: &Rope, mask: &tensor<f32, [?, ?]>) -> tensor<f32, [?, ?]> {
    let h = block(m.blk, embedding(m.emb, toks), 2, r, mask);
    return rms_norm(h, m.norm, 0.00001) @ m.out;
}

/// Mean cross-entropy of predicting each next token.
fn loss(m: &Lm, toks: &tensor<i64, [?]>, r: &Rope, mask: &tensor<f32, [?, ?]>) -> f32 {
    let lp = log_softmax(logits(m, toks, r, mask));
    var s: f32 = 0.0;
    for t in 0..shape(toks, 0) - 1 {
        s = s - lp[t, toks[t + 1]];
    }
    return s / (shape(toks, 0) - 1) as f32;
}

var rng = rng_new(3);
let m = Lm { emb: randn(rng, 10, 16, 1.0), blk: block_new(rng, 16, 32), norm: full(1.0, 16), out: randn(rng, 16, 10, 0.25) };
let toks: tensor<i64, [6]> = [1, 2, 3, 1, 2, 3];
let r = rope_new(6, 8, 10000.0);
let mask = causal_mask(6);
let g = grad(loss, m, toks, r, mask);   // a Lm holding every parameter's gradient
print(numel(g) == numel(m), loss(m, toks, r, mask) > 0.0);
```

## Mixture of experts: `std/moe.c2`

`moe(m, x, k)` sends each token to the `k` experts with the highest router probability
and mixes their SwiGLU outputs by the renormalized probabilities. Only the chosen experts
run: tokens are gathered per expert with `take` and scattered back with `scatter_add`.
The routing decision itself is `detach`ed (a hard choice), while the gate weights stay
differentiable, so the router learns. Add `moe_balance_loss(m, x, k)` (the Switch
Transformer auxiliary loss) to keep the load even; `moe_load` reports it.

## State-space models: `std/ssm.c2`

`selective_scan(u, dt, a, b, c, d)` runs the diagonal recurrence of Mamba
(`h = exp(dt * A) * h + dt * B * u`, `y = C . h + D * u`) once over the sequence, in time
linear in its length. `mamba(m, x)` is the full block: input projection, causal depthwise
convolution, SiLU, input-dependent step sizes and projections, the scan, and a SiLU gate.
The scan is an ordinary loop; reverse mode replays it backwards.

## Diffusion: `std/diffusion.c2`

`diffusion_linear(steps, b0, b1)` and `diffusion_cosine(steps)` build a schedule.
Training mixes data and noise with `q_sample(s, x0, noise, t)` (a step per row) and
minimizes `diffusion_loss(model(x_t, t), noise)`; `timestep_embedding(t, dim)` gives the
network its step. Sampling starts from `gaussian(r, n, d)` and applies `ddpm_step` (every
step, with fresh noise) or `ddim_step(s, x, eps, t, t_prev)` (deterministic, any
subsequence of steps). With few DDIM steps prefer schedules whose last `alpha_bar` is not
tiny: errors in the predicted noise are scaled by `1 / sqrt(alpha_bar)`.

## Graphs: `std/gnn.c2`

A `Graph` is an edge list; `graph_undirected(a, b, n)` adds both directions, self-loops
and the symmetric GCN normalization. Layers cost time proportional to the number of
edges:

- `gcn_layer(g, h, w, b)`: `D^-1/2 (A + I) D^-1/2 (h @ w) + b`;
- `mean_neighbors(g, h)`: the GraphSAGE mean aggregator;
- `gat_layer(g, h, w, a_src, a_dst)`: graph attention, a softmax over each node's
  incoming edges.
