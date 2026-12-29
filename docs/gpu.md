# GPUs

`@kernel` functions run on GPUs from every major vendor. The same C// source builds for
each target; only `--target` changes.

| Target | GPUs | Built with | How it is tested |
|---|---|---|---|
| `cpu` (default) | none: blocks run on the CPU thread pool | the host C++ compiler | every test, compiled and interpreted |
| `cuda` | NVIDIA | `nvcc`, or `clang++` with a CUDA toolkit (`$CUDA_PATH`) | CI compiles every kernel to sm_80 machine code (PTX → `ptxas`) and the host side; not run on a GPU |
| `hip` | AMD (ROCm) | `hipcc`, or `clang++` with the HIP headers | CI builds and links the programs for gfx90a; not run on a GPU |
| `vulkan` | any Vulkan 1.1 GPU: NVIDIA, AMD, Intel, Qualcomm / ARM (Android), Apple (MoltenVK) | `glslangValidator` + the Vulkan loader | CI runs the programs on Mesa's software Vulkan driver (lavapipe) and compares the output with the CPU |
| `metal` | Apple | `c2c emit --target metal` prints the kernels | not compiled (needs macOS) |

```sh
c2c build --target vulkan examples/gpu_saxpy.c2 -o saxpy   # any vendor
c2c build --target cuda --gpu-arch sm_90 file.c2           # NVIDIA H100
c2c build --target hip --gpu-arch gfx1100 file.c2          # AMD RX 7900
c2c emit --target vulkan file.c2                           # the GLSL compute shaders
c2c emit --target metal file.c2                            # Metal Shading Language
c2c emit --target cuda file.c2                             # CUDA C++
```

## Writing kernels

A kernel is scalar code run by every thread of a grid of blocks. `global_id()` is the
thread's index in the whole grid; `thread_id()`, `block_id()`, `block_dim()` and
`grid_dim()` give the parts. Parameters are numbers or device buffers; kernels can
use `let` / `var`, `if`, loops and the math builtins, but not call other functions.

```c2
@kernel fn scale(x: device<f32>, a: f32, n: i64) {
    let i = global_id();
    if i < n {
        x[i] = a * x[i];
    }
}

let n = 1000;
let h: tensor<f32, [?]> = full(2.0, n);
let d: device<f32> = device_alloc(n);
to_device(d, h);
launch scale[(n + 255) / 256, 256](d, 3.0, n);
var back: tensor<f32, [?]> = zeros(n);
to_host(back, d);
print(back[0], back[999]);   // 6.0 6.0
```

## `std/gpu`: model operations

[`std/gpu`](stdlib.md#stdgpu) has the operations of a transformer as kernels on row-major
`f32` device buffers: `gpu_matmul`, `gpu_add`, `gpu_mul`, `gpu_silu_mul` (SwiGLU),
`gpu_relu`, `gpu_gelu`, `gpu_add_rows` (bias), `gpu_rmsnorm`, `gpu_softmax`, `gpu_rope`
and `gpu_embed`. Keep activations on the device between them:

```c2
import "std/gpu.c2";
import "std/random.c2";

var r = rng_new(1);
let x = randn(r, 4, 64, 1.0);
let w = randn(r, 64, 64, 0.1);
let dx: device<f32> = device_alloc(4 * 64);
let dw: device<f32> = device_alloc(64 * 64);
let dh: device<f32> = device_alloc(4 * 64);
to_device(dx, x);
to_device(dw, w);
gpu_matmul(dx, dw, dh, 4, 64, 64);
gpu_softmax(dh, 4, 64);
var p: tensor<f32, [?, ?]> = zeros(4, 64);
to_host(p, dh);
print(round(sum(p)));   // 4.0: each row sums to 1
```

`tests/features/gpu_ops.c2` checks every one against the tensor library; CI runs it on
the CPU, on Vulkan, and compiles it for CUDA and HIP.

## How each target works

* **CUDA / HIP.** Kernels become `__global__` functions and launches
  `kernel<<<grid, block>>>(...)`; HIP uses the same code with the HIP runtime.
  Device buffers are `cudaMalloc` / `hipMalloc` memory. Without `nvcc`, `c2c` uses
  clang (`--cuda-path`), which needs the toolkit's `fatbinary` to link;
  `scripts/cuda_for_clang.py` assembles enough of a toolkit from NVIDIA's pip wheels
  to compile and check kernels, as CI does.
* **Vulkan.** Each kernel is translated to a GLSL compute shader (`c2c emit --target
  vulkan` shows them), compiled to SPIR-V at build time and embedded in the program.
  Device buffers are storage buffers in host-visible memory; buffers bind in parameter
  order and scalars travel as push constants. Grids of more than 65 535 blocks are
  dispatched in two dimensions. `C2_VK_DEVICE=n` picks the n-th device (default: the
  first discrete GPU).
* **Metal.** Kernels are translated to Metal Shading Language with the same layout
  (buffers `[[buffer(0)]]`, ...; scalars in one argument struct after them). There is
  no Metal host runtime yet; use the Vulkan target on Apple machines through MoltenVK.

## Limits

* No shared memory or barriers: threads of a block cannot cooperate, so `gpu_matmul`
  computes one output per thread from global memory. It is correct everywhere and far
  from the peak of a tuned GEMM.
* Each `launch` waits for the kernel to finish, and the Vulkan target keeps buffers in
  host-visible memory. Both are simple and correct; neither is the fastest choice on a
  discrete GPU.
* Shaders (Vulkan, Metal) support `f32`, `i32`, `u32`, `i64`, `u64` and `bool` values
  (Metal has no `f64`; Vulkan's `f64` has no `exp`, `log`, `tanh`, `sin` or `cos`);
  `f16`, `bf16` and 8-/16-bit buffers are compile errors. A Vulkan buffer is indexed
  with 32-bit integers. `%` of a negative integer is undefined in GLSL.
* None of the GPU targets has been run on real GPU hardware by the C// test suite: the
  CUDA and HIP code is compiled (to machine code) but not executed, and Vulkan runs
  on a software driver.
