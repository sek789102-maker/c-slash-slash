# Speed and scale

How the compiler makes tensor code fast, and how to spread work over processes and
machines. The model-level building blocks (FlashAttention, sparse matrices) are in
[models.md](models.md); `vmap` is in [autodiff.md](autodiff.md).

## Whole-block graphs

Every tensor expression becomes a dataflow graph that is fused into as few loops as
possible: at most one matmul per kernel, with every elementwise operation around it
folded into the GEMM's epilogue. The compiler also builds that graph across statements:
a tensor `let` used exactly once, as an operand of a tensor expression later in the same
block, is substituted into it. So the two statements

```c2
fn layer(x: &tensor<f32, [?, ?]>, w: &tensor<f32, [?, ?]>, b: &tensor<f32, [?]>) -> tensor<f32, [?, ?]> {
    let h = x @ w;
    return relu(h + b);
}
```

compile to one GEMM whose epilogue adds the bias and applies ReLU while the output tile
is still in registers; `h` is never stored. `c2c emit --ir file.c2` shows the plan:

```text
file.c2:3: tensor<f32, [?, ?]>
  kernel 0: gemm+epilogue -> %5: tensor<f32, [?, ?]>  [relu(((in0 @ in1) + in2))]
```

The folding is conservative. A `let` stays if it is used twice, used inside a loop it
was declared outside of, passed to a function, indexed, or if a statement in between
could change its inputs; nothing is folded in a function that takes an address (`&x`)
or declares a view-typed local. `--no-plan` turns it off.

## Memory planning

Two parts work together:

* **Early frees.** Each heap tensor local is freed right after the statement that uses
  it last, instead of at the end of its scope. In a function that computes `a`, then
  `b` from `a`, then `c` from `b`, at most two of the three are alive at once.
* **A caching allocator.** Freed blocks go to a per-thread cache (size classes, four per
  power of two) and are handed out again for the next tensor of that size class. A
  training or decoding loop allocates the same shapes every iteration, so after the
  first one it stops calling the system allocator: the program finds its memory plan
  at run time and replays it.

`C2_MEM=1` prints a report when the program exits:

```text
c2 memory: peak 4.0 MiB of tensors; 9 blocks from the system, 98 reused (92%)
```

`--no-plan` keeps every tensor alive to the end of its scope (the allocator still
caches).

## Self-tuning

The GEMM's cache blocking (how many rows and columns of the output each task computes)
comes from a heuristic per shape. With `C2_TUNE=1`, the first large matmul of each shape
class (M, N and K rounded up to powers of two) times the candidate block sizes on its
real operands and keeps the fastest for the rest of the run. Results are bit-identical
with and without tuning: block sizes change which thread computes an output, never the
order of its sum.

| Variable | Effect |
|---|---|
| `C2_TUNE=1` | Tune each matmul shape class once per run |
| `C2_TUNE=verbose` | Also print the chosen block sizes to stderr |
| `C2_TUNE_FILE=path` | Load tuned sizes from `path` at start and save them at exit, so later runs skip the timing |

On a 4-core x86 machine, tuning took a 512 x 512 x 512 matmul from 174 to 203 GFLOP/s,
and a 33 x 1000 x 777 one from 100 to 129 GFLOP/s.

## Many processes and machines

[`std/dist`](stdlib.md#stddist) links processes in a ring over TCP, on one machine or
across many. `dist_sum` is a ring all-reduce: each rank sends and receives about twice
the size of the tensor, whatever the number of ranks, and every rank ends with
bit-identical results. Data-parallel training averages the gradients:

```c2
import "std/dist.c2";
import "std/optim.c2";

struct Net {
    w: tensor<f32, [?, ?]>,
}

fn loss(n: &Net, x: &tensor<f32, [?, ?]>) -> f32 {
    return sum((x @ n.w) * (x @ n.w));
}

// Arguments: rank, world, port, address of the next rank.
let g = dist_init("127.0.0.1", 29500, 0, 1);
var net = Net { w: full(0.1, 4, 4) };
var w = flatten(net);
dist_broadcast(g, w);              // rank 0's initial weights everywhere
unflatten(net, w);
var opt = adamw(numel(net), 0.01, 0.0);
let x: tensor<f32, [?, ?]> = full(1.0, 8, 4);
let shard = x[dist_lo(g, 8)..dist_hi(g, 8), ..];
for step in 0..10 {
    var gr = flatten(grad(loss, net, shard));
    dist_mean(g, gr);              // average over ranks
    var p = flatten(net);
    adamw_step(opt, p, gr);
    unflatten(net, p);
}
dist_close(g);
```

Rank `r` listens on `port + r` and connects to rank `r + 1` at the address it is given.
`examples/data_parallel.c2` trains a network on 1 to N processes and checks that the
weights equal single-process training:

```sh
c2c build examples/data_parallel.c2 -o dp
./dp 1 3 29500 & ./dp 2 3 29500 & ./dp 0 3 29500    # ranks 1, 2 and 0 of 3
```

On several machines, give each process the address of the machine running the next
rank as the fourth argument. Compiled and interpreted ranks can be mixed (the wire
format is the same), though then the weights can differ in the last bit, because the
two engines round some math functions differently.
