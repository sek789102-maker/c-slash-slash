# Training models

The standard library has what a training loop needs, written in C// on top of
[`grad`](autodiff.md): optimizers, learning-rate schedules, gradient clipping and
accumulation, low-precision training, checkpoints, parameter-efficient fine-tuning and
alignment losses. Full programs: [`examples/train_toolkit.c2`](../examples/train_toolkit.c2)
and [`examples/finetune_align.c2`](../examples/finetune_align.c2). Every function is
listed in [stdlib.md](stdlib.md).

| Module | Contents |
|---|---|
| `std/optim.c2` | `AdamW`, `Lion`, `Sgd` (momentum, Nesterov), `Muon` (+ `newton_schulz`) |
| `std/schedule.c2` | `lr_warmup`, `lr_cosine`, `lr_warmup_cosine`, `lr_linear`, `lr_step_decay`, `lr_exponential`, `lr_inverse_sqrt`, `lr_wsd`, `lr_one_cycle` |
| `std/train.c2` | `clip_grad_norm`, `clip_grad_value`, `GradAccum`, `LossScaler`, `all_finite`, `ema_update` |
| `std/fp8.c2` | E4M3 / E5M2 encode and decode, `Fp8` matrices, `fp8_e4m3` for FP8 training |
| `std/lora.c2` | `Lora` adapters, `Nf4` 4-bit weights, `lora_apply`, `qlora_apply`, `lora_merge` |
| `std/align.c2` | `softmax_cross_entropy`, `token_logprobs`, `seq_logprob`, `distill_loss`, `dpo_loss`, `group_advantages`, `grpo_loss` |

## A training step

A model is a struct. `grad` returns a struct of the same shape; `flatten` turns either
into one `f32` vector, which is what the optimizers update:

```c2
import "std/random.c2";
import "std/optim.c2";
import "std/schedule.c2";
import "std/train.c2";

struct Model {
    w: tensor<f32, [?, ?]>,
    b: tensor<f32, [?]>,
}

fn loss(m: &Model, x: &tensor<f32, [?, ?]>, y: &tensor<f32, [?, ?]>) -> f32 {
    let d = x @ m.w + m.b - y;
    return sum(d * d) / shape(x, 0) as f32;
}

var r = rng_new(1);
let x = randn(r, 64, 4, 1.0);
let y = x @ randn(r, 4, 2, 1.0);
var m = Model { w: zeros(4, 2), b: zeros(2) };
var opt = adamw(numel(m), 0.05, 0.01);
for step in 0..200 {
    opt.lr = lr_warmup_cosine(step, 10, 200, 0.05, 0.001);
    var g = flatten(grad(loss, m, x, y));
    clip_grad_norm(g, 1.0);
    var p = flatten(m);
    adamw_step(opt, p, g);
    unflatten(m, p);
}
print("loss", loss(m, x, y) < 0.01);
```

Each optimizer step is a few fused elementwise kernels over the parameter vector.

**Optimizers.**

- `adamw(n, lr, weight_decay)`: decoupled weight decay, bias-corrected moments.
- `lion(n, lr, weight_decay)`: sign updates, one state vector. Use a learning rate
  3–10× smaller than for AdamW.
- `sgd(n, lr, momentum)`: set `.nesterov` and `.weight_decay` as needed.
- `muon(rows, cols, lr, weight_decay)`: for one weight matrix. Its update is
  orthogonalized by five Newton-Schulz iterations (`muon_step(opt, m.w, g.w)`). Use
  AdamW for biases, norms and embeddings.

The formulas follow the papers and match PyTorch's update rules (checked in
`tests/features/std_optim.c2`).

**Schedules** are pure functions of the step: assign one to `opt.lr` every step. A
resumed run then continues the schedule exactly.

## Data

[`std/data`](stdlib.md#stddata) reads token files in the format nanoGPT and llm.c write
(little-endian `uint16` or `uint32`, as `numpy.ndarray.tofile` produces) and serves
batches of next-token windows. The windows are shuffled per epoch from a seed, so a
run is reproducible; with data-parallel ranks ([performance.md](performance.md)) each
rank gets its own share of every step; rows are copied by a parallel loop.

```c2
import "std/data.c2";

var t: tensor<i64, [?]> = zeros(10000);
for i in 0..10000 {
    t[i] = i % 500;
}
let ok = tokens_save(tokens_from(t, 2), "/tmp/train.bin");
let data = tokens_open("/tmp/train.bin", 2);   // 2 bytes per token
var loader = loader_new(data, 8, 64, 1234, 0, 1); // batch 8, context 64, seed, rank 0 of 1
for step in 0..3 {
    let b = loader_next(loader, data);           // b.x, b.y: tensor<i64, [8, 64]>
    print(step, b.x[0, 0], b.y[0, 0]);
}
// To resume, save loader.epoch and loader.step; then loader_seek(loader, epoch, step).
```

For other datasets, `permutation(n, seed, epoch)` gives a reproducible order of `n`
examples; `take(x, ids)` gathers their rows.

## Gradient accumulation and clipping

To train with a batch larger than memory allows, average the gradients of several
micro-batches before one optimizer step:

```c2
import "std/train.c2";

fn loss(w: &tensor<f32, [?]>, x: &tensor<f32, [?]>) -> f32 { return sum(w * x * x); }

let w: tensor<f32, [?]> = full(1.0, 8);
let data: tensor<f32, [?]> = full(0.5, 32);
var acc = grad_accum(8);
for k in 0..4 {
    accum_add(acc, grad(loss, w, data[k * 8..k * 8 + 8]));
}
var g = accum_take(acc);              // mean of 4 micro-batches; empties `acc`
let norm = clip_grad_norm(g, 0.5);    // returns the norm before clipping
print(norm, grad_norm(g));            // 0.707, then 0.5 (PyTorch adds 1e-6 to the norm)
```

`clip_grad_value(g, limit)` clamps each element instead.

## bf16, f16 and FP8

**bf16.** Keep f32 master weights and cast to bf16 for the matrix products. They
accumulate in f32. Gradients flow through the casts:

```c2
fn loss(w: &tensor<f32, [?, ?]>, x: &tensor<f32, [?, ?]>) -> f32 {
    let h = ((x as bf16) @ (w as bf16)) as f32;
    return sum(tanh(h));
}
let w: tensor<f32, [?, ?]> = full(0.1, 16, 8);
let x: tensor<f32, [?, ?]> = full(1.0, 4, 16);
print(grad(loss, w, x)[0, 0]);
```

**f16.** f16 has a narrow range, so scale the loss and unscale the gradients with a
`LossScaler`. `scaler_unscale(s, g)` returns false (skip the step) and halves the scale
when a gradient overflowed. It doubles the scale after 2000 good steps.

**FP8.** No CPU has FP8 arithmetic, but FP8 training is about numerics:
- FP8 inputs to matrix products, with f32 accumulation;
- E4M3 for weights and activations, E5M2 for gradients;
- per-tensor scales.

`fp8_e4m3(x)` rounds `x` through E4M3 in the forward pass, and its gradient through E5M2
in the backward pass (straight-through). That gives exactly those numerics:

```c2
import "std/fp8.c2";

fn loss(w: &tensor<f32, [?, ?]>, x: &tensor<f32, [?, ?]>) -> f32 {
    return sum(tanh(fp8_e4m3(x) @ fp8_e4m3(w)));
}
let w: tensor<f32, [?, ?]> = full(0.1, 16, 8);
let x: tensor<f32, [?, ?]> = full(1.0, 4, 16);
let q = fp8_quantize(w, false);       // real FP8 storage: one byte per weight
print(grad(loss, w, x)[0, 0], shape(q.bits, 0), e4m3_decode(e4m3_encode(0.3)));
```

In `train_toolkit.c2` the same classifier reaches the same accuracy in f32, bf16 and FP8.

## Saving and resuming

`save(path, s)` and `load(path, s)` write and read a whole struct. Put the model, the
optimizer state, the step and the random generator in one struct:

```c2
import "std/random.c2";
import "std/optim.c2";

struct Run {
    w: tensor<f32, [?]>,
    opt: AdamW,
    step: i64,
    rng: Rng,
}

var run = Run { w: zeros(4), opt: adamw(4, 0.01, 0.0), step: 0, rng: rng_new(7) };
// ... train ...
if !save("/tmp/run.ckpt", run) { print("cannot write the checkpoint"); }
var resumed = Run { w: zeros(4), opt: adamw(4, 0.01, 0.0), step: 0, rng: rng_new(0) };
if load("/tmp/run.ckpt", resumed) { print("resuming at step", resumed.step); }
```

Training is deterministic, so a resumed run is bit-for-bit identical to an uninterrupted
one. The example checks this.

## LoRA and QLoRA

`lora_new(rng, d_in, d_out, rank)` creates an adapter. `lora_apply(x, w, l, scale)`
computes `x @ w + scale * (x @ a) @ b` without forming the full update. Make the `Lora`
the loss function's first parameter: then only the adapter is trained.

```c2
import "std/random.c2";
import "std/lora.c2";
import "std/align.c2";

fn loss(l: &Lora, w: &tensor<f32, [?, ?]>, x: &tensor<f32, [?, ?]>, y: &tensor<i64, [?]>) -> f32 {
    return softmax_cross_entropy(lora_apply(x, w, l, 2.0), y);
}
var r = rng_new(3);
let w = randn(r, 16, 8, 0.5);          // frozen base weight
let x = randn(r, 4, 16, 1.0);
var y: tensor<i64, [?]> = zeros(4);
var ad = lora_new(r, 16, 8, 2);
for step in 0..50 {
    let g = grad(loss, ad, w, x, y);
    ad.a -= 0.5 * g.a;
    ad.b -= 0.5 * g.b;
}
let q = nf4_quantize(w, 64);           // QLoRA: 4-bit base weight
print(loss(ad, w, x, y) < 0.1, nf4_bytes(q), "bytes instead of", 4 * 16 * 8);
```

`qlora_apply(x, q, l, scale)` uses an `Nf4` base weight: 4-bit NormalFloat with one
absmax per block, about 0.56 bytes per weight. `lora_merge(w, l, scale)` folds a trained
adapter into the weight for inference.

## Distillation, DPO and GRPO

**Distillation.** `distill_loss(student, teacher, T)` is `T² · KL(teacher ‖ student)`
over softened distributions. `distill_mix` adds the hard-label cross-entropy.

**DPO.** `dpo_loss(pc, pr, rc, rr, beta)` takes the sequence log-probabilities of the
chosen and rejected answers under the policy and under the frozen reference model. Get
them with `seq_logprob` or `token_logprobs`. No reward model is needed.

**GRPO.** Sample a group of answers per prompt and score them. `group_advantages`
normalizes the rewards within the group. `grpo_loss` is the clipped policy objective plus
a KL penalty to the reference. No value network is needed.

`finetune_align.c2` runs all of these on a tiny language model. It pretrains, then
applies LoRA, QLoRA, distillation into a 4× smaller student, DPO, and GRPO. GRPO raises
the reward from about 2 to 4 out of 4.
