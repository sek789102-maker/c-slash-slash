# C// documentation

| Document | For |
|---|---|
| [guide.md](guide.md) | Learning C//: a tour from `hello` to tensors, parallel loops, GPU kernels and hardware registers |
| [reference.md](reference.md) | The language: types, operators, statements, ownership, builtins |
| [autodiff.md](autodiff.md) | Automatic differentiation: `grad`, `value_and_grad`, `hvp`, `jvp`, `gradcheck`, `@grad`, `@checkpoint`, `--nan-check` |
| [training.md](training.md) | Training models: optimizers, schedules, clipping, accumulation, bf16 / FP8, checkpoints, LoRA / QLoRA, distillation, DPO, GRPO |
| [models.md](models.md) | Model building blocks: einsum, attention, RoPE, RMSNorm, SwiGLU, convolution, embeddings, MoE, Mamba, diffusion, GNNs |
| [gpu.md](gpu.md) | GPU kernels on NVIDIA (CUDA), AMD (HIP), any vendor (Vulkan) and Apple (Metal); `std/gpu` model operations |
| [onnx.md](onnx.md) | ONNX export (`std/onnx`, `std/onnx_llm`): any graph or a whole LLM, int8 weights, phone / laptop NPUs through ONNX Runtime |
| [python.md](python.md) | `@export fn` and `c2c build --python` / `--lib`: call C// from Python (numpy) and C |
| [performance.md](performance.md) | Speed and scale: whole-block fusion, memory planning, self-tuning, multi-process / multi-node training |
| [inference.md](inference.md) | Running LLMs: GGUF / safetensors, BPE tokenizers, KV cache, int8 / int4 / 1.58-bit, speculative decoding, continuous batching, JSON mode, the OpenAI-compatible server |
| [stdlib.md](stdlib.md) | The standard library (`std/math`, `random`, `stats`, `bits`, `time`, `optim`, `schedule`, `train`, `fp8`, `lora`, `align`, `layers`, `moe`, `ssm`, `diffusion`, `gnn`, `binary`, `json`, `safetensors`, `ggml`, `gguf`, `quant`, `bpe`, `kvcache`, `llm`, `sample`, `batch`, `constrain`, `http`, `openai`, `flash`, `sparse`, `dist`, `gpu`, ...) |
| [cli.md](cli.md) | Every `c2c` command and flag |
| [packages.md](packages.md) | `c2.toml`, dependencies, `c2.lock`, imports |
| [editors.md](editors.md) | Syntax highlighting and editor setup (VS Code, Vim/Neovim, others) |
| [android.md](android.md) | The C// Playground Android app: install, limits, building the APK |
| [testing.md](testing.md) | The test suites (unit, integration, regression, fuzz, cross-platform) and benchmarks |

Architecture and design decisions for contributors: [`CLAUDE.md`](../CLAUDE.md).
