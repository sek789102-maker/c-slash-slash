# ONNX export and phone NPUs

`std/onnx.c2` writes [ONNX](https://onnx.ai) models (opset 17), the format that ONNX
Runtime, TensorRT, OpenVINO and the runtimes of phone and laptop NPUs load.
`std/onnx_llm.c2` exports a whole `std/llm.c2` model, so a model trained or loaded
(from GGUF) in C// can run anywhere ONNX does.

## A language model

```c2
import "std/onnx_llm.c2";
import "std/random.c2";

var r = rng_new(7);
let m = llm_random(r, 96, 32, 2, 4, 2, 64);   // or llm_from_gguf(...)
var g = onnx_new();
llm_to_onnx(g, m, false);                     // true: int8 weights
print(onnx_save(g, "/tmp/llm.onnx"));
```

The graph takes `ids` (int64, any length) and gives `logits` (`[length, vocab]`), the
same as `llm_logits`: embedding, RMSNorm, rotary positions, grouped-query attention with
a causal mask, SwiGLU and the output head. It recomputes the whole sequence on each run
(no key / value cache). [examples/onnx_export.c2](../examples/onnx_export.c2) writes the
model both ways plus C//'s own logits, and `tests/onnx.rs` checks the files with the
ONNX checker and runs them with ONNX Runtime: the f32 logits match C//'s to about 1e-6
and the int8 model predicts the same next tokens.

```python
import numpy as np, onnxruntime as ort
logits = ort.InferenceSession("/tmp/llm.onnx").run(["logits"], {"ids": np.array([1, 5, 9])})[0]
```

## Any graph

Build a graph value by value: every function returns the id of the value it makes.

```c2
import "std/onnx.c2";

let w: tensor<f32, [?, ?]> = full(0.5, 4, 3);
let b: tensor<f32, [?]> = full(0.1, 3);
var g = onnx_new();
let dims: tensor<i64, [2]> = [-1, 4];                 // -1: any size
let x = onnx_input(g, "x", ONNX_FLOAT, dims);
let h = onnx_op2(g, "Add", onnx_linear(g, x, w, false), onnx_vector(g, b));
let p = onnx_op1(g, "Relu", h);
let y = onnx_softmax(g, p, -1);                      // sets `axis`, then makes the node
let out: tensor<i64, [2]> = [-1, 3];
onnx_output(g, "y", y, ONNX_FLOAT, out);
print(onnx_save(g, "/tmp/mlp.onnx"));
```

- Inputs and outputs: `onnx_input`, `onnx_output` (sizes `-1` are named `<name>_<axis>`).
- Constants: `onnx_matrix`, `onnx_vector`, `onnx_scalar`, `onnx_floats` (any shape),
  `onnx_ints`, `onnx_int`, `onnx_qmatrix` (int8 with a scale per column).
- Nodes: `onnx_op1`, `onnx_op2`, `onnx_op3`, `onnx_op` (any number of inputs; `-1`
  leaves an optional one out) with any operator name. Attributes set with
  `onnx_attr_int`, `onnx_attr_float` and `onnx_attr_ints` go on the next node made, so
  make its inputs first.
- Layers: `onnx_linear`, `onnx_reshape`, `onnx_transpose`, `onnx_slice`,
  `onnx_unsqueeze`, `onnx_softmax`, `onnx_rms_norm`, `onnx_silu`, `onnx_swiglu`.
- `onnx_bytes` gives the file's bytes, `onnx_save` writes it.

## On an NPU

Phone and laptop NPUs are reached through ONNX Runtime's execution providers, which take
an ONNX file and run the parts of the graph the NPU supports:

| Device | Execution provider |
|---|---|
| Qualcomm Snapdragon (Android, Windows on Arm) | `QNNExecutionProvider` (Hexagon NPU) |
| Apple (iPhone, Mac) | `CoreMLExecutionProvider` (Neural Engine, GPU or CPU, chosen by Core ML) |
| Android, other vendors | `NnapiExecutionProvider` (NNAPI, which Google deprecated in Android 15) |
| Intel Core Ultra | OpenVINO execution provider (NPU device) |

```python
session = ort.InferenceSession("llm_q8.onnx", providers=["QNNExecutionProvider", "CPUExecutionProvider"])
```

NPUs run integer arithmetic best; `llm_to_onnx(g, m, true)` stores the matrices as int8
in the QDQ form (`DequantizeLinear` on int8 weights) these providers look for.
Activations stay f32, so a provider that only runs fully quantized graphs keeps those
parts on the CPU; ONNX Runtime's quantization tools can add activation quantization to
the exported file. None of this has been run on NPU hardware here: the files are checked
with the ONNX checker and ONNX Runtime on the CPU.
