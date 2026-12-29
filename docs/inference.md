# Running language models

C// loads, quantizes, tokenizes and serves Llama-architecture language models with
standard-library code only: every step below is plain C// you can read in
[`src/stdlib/`](../src/stdlib/), compiled like the rest of your program and run with
identical results by the interpreter (and so by the Android app).

| Example | Shows |
|---|---|
| [`tiny_llm.c2`](../examples/tiny_llm.c2) | Train a BPE tokenizer and a small Llama on a text, save both as one GGUF file, load it back, generate |
| [`llm_server.c2`](../examples/llm_server.c2) | An OpenAI-compatible HTTP server for a GGUF model: streaming, JSON mode, continuous batching |

```text
c2c run examples/tiny_llm.c2                         # writes /tmp/c2-tiny-llm.gguf
c2c run examples/llm_server.c2 -- /tmp/c2-tiny-llm.gguf 8080
curl localhost:8080/v1/completions -d '{"prompt": "the dog", "max_tokens": 6, "temperature": 0}'
```

## Load a model and generate

```c2
import "std/bpe_gguf.c2";
import "std/sample.c2";

let g = gguf_open("model.gguf");
let m = llm_from_gguf(g);         // vocab 0 if this is not a Llama-architecture file
let tok = bpe_from_gguf(g);       // the tokenizer stored in the same file
if m.vocab > 0 && bpe_vocab(tok) == m.vocab {
    let prompt = bpe_encode(tok, bytes("The capital of France is"));
    var cache = llm_cache(m, 1, 512, false, 0);     // 1 sequence, 512 positions, f32
    var r = rng_new(1);
    let s = Sampler { temp: 0.7, top_k: 40, top_p: 0.9 };
    print_text(bpe_decode(tok, generate(m, cache, prompt, 32, s, r)));
    print("");
}
```

`std/llm.c2` is the Llama architecture: RMSNorm, rotary embeddings, grouped-query
attention (fewer key/value heads than query heads), SwiGLU feed-forward, optional tied
output embedding. `llm_from_gguf` reads the `llama.*` keys and the `token_embd`,
`blk.N.attn_q` ... tensor names that llama.cpp uses; weights in any encoding of
`std/ggml.c2` are decoded to f32 at load time (so a model needs 4 bytes per weight of
memory). `llm_to_gguf(writer, m, kind)` saves one in any of those encodings.

`llm_step(m, cache, ids, slots)` is the forward pass: any number of new tokens, each for
a sequence (slot) of the cache, in one batched pass, returning a logits row per token.
`llm_logits(m, ids)` runs a sequence without a cache.

## Files: GGUF, safetensors, ggml encodings

```c2
import "std/gguf.c2";
import "std/safetensors.c2";

let f = st_open("model.safetensors");
for k in 0..st_count(f) {
    print_text(st_name(f, k));
    print(" rank", st_rank(f, "lm_head.weight"));
}
let head = st_matrix(f, "lm_head.weight");         // F32, F16, BF16, F64, I8, ... -> f32
let g = gguf_open("model.gguf");
print(gguf_int(g, "llama.block_count", 0), "layers,", gguf_tensor_count(g), "tensors");
let down = gguf_qmatrix(g, "blk.0.ffn_down.weight"); // kept in its encoding (Q4_K, ...)
let x: tensor<f32, [?, ?]> = zeros(2, down.cols);
let y = qmatmul(x, down);                           // x @ W^T, decoding 64 rows at a time
print(shape(y, 1), shape(head, 0));
```

The ggml encodings F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K,
TQ1_0 and TQ2_0 decode and encode bit-exactly as in ggml (checked against the `gguf`
Python package on files it wrote: `scripts/gen_reference_files.py`). Safetensors files
are checked against the `safetensors` package the same way. Both formats can also be
written (`gguf_writer`, `st_writer`).

## Tokenizers

```c2
import "std/bpe.c2";

let tok = bpe_train(bytes("the cat sat on the mat. the dog sat on the log. "), 280);
let ids = bpe_encode(tok, bytes("the cat sat"));
print(bpe_vocab(tok), shape(ids, 0));
print_text(bpe_decode(tok, ids));
print("");
```

`std/bpe.c2` is byte-level BPE: training (most frequent pair first, ties to the
smallest), encoding (lowest merge rank first, exactly like Hugging Face `tokenizers`)
and decoding. Text is first split by a pre-tokenizer: GPT-2's or Llama 3's regular
expression, matched exactly with Unicode letter / number / space tables
(`std/pretok.c2`, `std/unicode.c2`). `bpe_from_gguf` / `bpe_to_gguf` read and write
the `tokenizer.ggml.*` keys (the `gpt2` model with its byte-to-character map); on the
reference files, encodings of English, Thai, Japanese, emoji and odd white space are
token-for-token those of `tokenizers`. SentencePiece-model tokenizers (`llama` in
`tokenizer.ggml.model`) are not supported yet.

## KV cache

`llm_cache(m, slots, cap, q8, sink)` holds keys and values of `slots` sequences of up
to `cap` positions each:

- `q8 = true` stores them as int8 with a scale per position and head (about 30% of the
  f32 size; attention outputs stay within 1%).
- When a sequence is full, the oldest entries are dropped, except the first `sink`
  ("attention sinks"), so generation can run past `cap` with a sliding window.
- `kv_truncate(c, slot, n)` rewinds a sequence (speculative decoding uses it).

## Quantized weights: int8, int4, 1.58-bit

```c2
import "std/quant.c2";
import "std/random.c2";

var r = rng_new(3);
let w = randn(r, 64, 32, 0.1);
let x = randn(r, 4, 64, 1.0);
let w8 = int8_weight(w);              // per-column int8, int8 x int8 -> i32 GEMM
let t = ternary(w);                   // BitNet b1.58: {-1, 0, 1} times one scale
let q4 = qmatrix(transpose(w), GGML_Q4_0);   // any ggml encoding, int4 included
print(shape(int8_matmul(x, w8), 1), shape(ternary_matmul(x, t), 1), shape(qmatmul(x, q4), 1));
let y = bitlinear(x, w);              // quantization-aware training (straight-through)
print(shape(y, 0));
```

## Speculative decoding

`speculate(target, tc, draft, dc, prompt, n, k, s, r)` lets a small `draft` model
propose `k` tokens that the target checks in one batched pass. With a greedy sampler
the output is exactly the target's greedy output; with sampling it uses rejection
sampling, so tokens follow the target's distribution. The result counts drafted and
accepted tokens and target passes.

## Continuous batching

```c2
import "std/batch.c2";

var r = rng_new(1);
let m = llm_random(r, 64, 32, 2, 4, 2, 64);
var c = llm_cache(m, 4, 128, false, 0);       // 4 sequences at once
var b = batch_new(4, 16, 32, -1);              // prefill chunks of 16, <= 32 new tokens
for i in 0..10 {
    var prompt: tensor<i64, [?]> = zeros(3 + i);
    prompt[0] = i;
    batch_add(b, prompt, 8 + i, greedy());
}
print("steps:", batch_run(m, c, b, r), "tokens of request 9:", shape(batch_tokens(b, 9), 0));
```

Requests wait until a slot is free; each step runs the prompts' next chunks and one
decoding token of every other running request in a single `llm_step`, and a request's
slot is reused as soon as it finishes. Greedy results are the same as running each
request alone (tests/features/decoding.c2 checks it).

## JSON-constrained output

`generate_json(m, c, tok, prompt, max_tokens, object, s, r)` only samples tokens whose
bytes keep the output a prefix of valid JSON (RFC 8259, strict UTF-8) that can still be
closed within the remaining tokens, so the result always parses. `std/constrain.c2`
exposes the automaton (`json_state`, `json_feed`, `json_mask`) for other decoders.

## The OpenAI-compatible server

```c2
import "std/openai.c2";

var r = rng_new(7);
let tok = bpe_train(bytes("hello world, hello C//"), 270);
let m = llm_random(r, bpe_vocab(tok), 32, 2, 4, 2, 64);
// 4 sequences in the batch, 256 positions each, answer forever (-1).
openai_serve(m, tok, "127.0.0.1", 8080, "my-model", 4, 256, -1);
```

| Endpoint | |
|---|---|
| `GET /v1/models`, `GET /health` | the model list; a liveness check |
| `POST /v1/completions` | `prompt`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stream` |
| `POST /v1/chat/completions` | `messages` (joined as `role: content` lines, then `assistant:`), the same options, `response_format: {"type": "json_object"}` |

Streaming responses are server-sent events (`data: {...}` chunks, then `data: [DONE]`),
split only at whole UTF-8 characters. All connections share one continuous batch. The
server is single-threaded, listens on the given address only, closes each connection
after its response, and has no TLS or authentication: put it behind a proxy to expose it.
It runs the same in the interpreter, so the Android app can serve a model to other apps
on the phone. Official OpenAI client libraries work with `base_url` set to
`http://127.0.0.1:8080/v1`.

## What is verified

- Logits of a 2-layer grouped-query Llama in GGUF (Q8_0, F16 and F32 tensors) match a
  float64 numpy implementation to 4e-7, compiled and interpreted.
- Cached decoding equals the full forward pass; int8 caches and sliding windows were
  compared with exact recomputation.
- Tokenizers equal Hugging Face `tokenizers` on the reference strings; trained
  tokenizers equal a Python reference.
- The server is driven over real sockets by `tests/server.rs`, compiled and
  interpreted, with byte-identical answers.

A model can also leave C//: `llm_to_onnx` (std/onnx_llm.c2) writes it as an ONNX file
for ONNX Runtime, TensorRT or a phone NPU ([onnx.md](onnx.md)).

Not yet: SentencePiece tokenizers (so Llama 3-style GGUF files load, Llama 2 and
Mistral files do not), architectures other than Llama (Qwen, Gemma, Phi), matrix
products directly on quantized weights inside `llm_step`, and tests against downloaded
checkpoints (the reference files are generated by `scripts/gen_reference_files.py`).
