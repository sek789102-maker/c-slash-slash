#!/usr/bin/env python3
"""Writes tests/data/reference.{gguf,safetensors} and tests/data/bf16.safetensors with
the reference libraries (pip install numpy gguf safetensors), for
tests/features/formats.c2, which checks std/gguf, std/ggml and std/safetensors against
them; and tests/data/tiny_llama.gguf, a small random model in llama.cpp's layout whose
logits for a prompt, computed here in float64 numpy, tests/features/llm.c2 checks
std/llm against; and tests/data/tok_{gpt2,llama}.gguf, tokenizers trained with Hugging
Face `tokenizers` (pip install tokenizers), with strings and their ids for
tests/features/tokenizer.c2. The files are committed; rerun this only to change them."""

import json
import struct
from pathlib import Path

import gguf
import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import quants
from safetensors.numpy import save_file

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
N = 512  # two 256-element super-blocks per encoding


def f16_bytes(v):
    return np.array([v], dtype=np.float16).view(np.uint8)


# Byte offsets of f16 scale fields in each block (kept finite and small).
SCALES = {T.Q4_0: [0], T.Q4_1: [0, 2], T.Q5_0: [0], T.Q5_1: [0, 2], T.Q8_0: [0],
          T.Q4_K: [0, 2], T.Q5_K: [0, 2], T.Q6_K: [208], T.TQ2_0: [64]}

w = gguf.GGUFWriter(str(OUT / "reference.gguf"), "c2test")
w.add_uint32("c2.u32", 7)
w.add_int64("c2.i64", -5000000000)
w.add_float32("c2.f32", 0.5)
w.add_float64("c2.f64", 0.125)
w.add_bool("c2.flag", True)
w.add_int8("c2.i8", -3)
w.add_uint16("c2.u16", 65000)
w.add_string("c2.text", 'tiny "test"')
w.add_array("tokenizer.ggml.tokens", ["<s>", "he", "llo", "\u00e9"])
w.add_array("tokenizer.ggml.scores", [0.0, -1.5, -2.25, 3.0])
for t in [T.F16, T.BF16, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1, T.Q8_0, T.Q4_K, T.Q5_K, T.Q6_K, T.TQ1_0, T.TQ2_0]:
    block, size = gguf.GGML_QUANT_SIZES[t]
    raw = rng.integers(0, 256, (N // block, size), dtype=np.uint8)
    if t == T.F16:
        raw = rng.standard_normal(N).astype(np.float16).view(np.uint8).reshape(N, 2)
    if t == T.BF16:
        raw = (rng.standard_normal(N).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(N, 2)
    for off in SCALES.get(t, []):
        for b in range(raw.shape[0]):
            raw[b, off:off + 2] = f16_bytes(rng.uniform(-0.05, 0.05) if off == 2 else rng.uniform(0.001, 0.05))
    if t == T.TQ1_0:  # random bytes are not valid base-3 packings: encode ternary data
        raw = quants.quantize((rng.integers(-1, 2, N) * 0.25).astype(np.float32), t).reshape(N // block, size)
    w.add_tensor(f"q.{int(t)}", raw.reshape(1, -1), raw_dtype=t)
    w.add_tensor(f"f.{int(t)}", quants.dequantize(raw.reshape(-1), t).astype(np.float32).reshape(1, N))
x = (rng.standard_normal(N) * 0.7).astype(np.float32)
x[::97] *= 6
ternary = (np.round(np.clip(x / np.abs(x).mean(), -1, 1)) * np.abs(x).mean()).astype(np.float32)
for t in [T.Q8_0, T.Q4_0, T.TQ1_0, T.TQ2_0, T.F16, T.BF16]:
    src = ternary if t in (T.TQ1_0, T.TQ2_0) else x
    w.add_tensor(f"src.{int(t)}", src.reshape(1, N))
    w.add_tensor(f"enc.{int(t)}", quants.quantize(src, t).reshape(1, -1), raw_dtype=t)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

st = {
    "w": rng.standard_normal((3, 4)).astype(np.float32),
    "h": np.array([0.5, -2.25, 1 / 3], dtype=np.float16),
    "i8": np.array([-128, 5, 127], dtype=np.int8),
    "i64": np.array([[7, -9]], dtype=np.int64),
    "d": np.array([1e-3], dtype=np.float64),
}
save_file(st, str(OUT / "reference.safetensors"), metadata={"format": "pt", "note": "hi"})
# numpy has no bfloat16: write this one by hand (the top 16 bits of each f32).
bf = (np.array([1.0, -0.1, 3e38], dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
head = json.dumps({"b": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}}).encode()
(OUT / "bf16.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bf.tobytes())
def llama_reference():
    """A 2-layer grouped-query Llama (4 query heads, 2 key/value heads) with Q8_0, F16
    and F32 weights; stores the prompt and float64 logits as metadata."""
    r = np.random.default_rng(11)
    vocab, dim, layers, heads, kvh, hidden, base, eps = 40, 64, 2, 4, 2, 96, 10000.0, 1e-5
    hd = dim // heads
    g = gguf.GGUFWriter(str(OUT / "tiny_llama.gguf"), "llama")
    g.add_context_length(256)
    g.add_embedding_length(dim)
    g.add_block_count(layers)
    g.add_feed_forward_length(hidden)
    g.add_head_count(heads)
    g.add_head_count_kv(kvh)
    g.add_rope_dimension_count(hd)
    g.add_rope_freq_base(base)
    g.add_layer_norm_rms_eps(eps)

    def weight(name, rows, cols, t):
        """A ggml matrix [rows=out, cols=in]; returns the values the file holds."""
        m = (r.standard_normal((rows, cols)) / np.sqrt(cols)).astype(np.float32)
        if t == T.F32:
            g.add_tensor(name, m)
            return m.astype(np.float64)
        q = quants.quantize(m, t)
        g.add_tensor(name, q, raw_dtype=t)
        return quants.dequantize(q, t).astype(np.float64).reshape(rows, cols)

    def vector(name, n):
        v = (1 + 0.1 * r.standard_normal(n)).astype(np.float32)
        g.add_tensor(name, v)
        return v.astype(np.float64)

    emb = weight("token_embd.weight", vocab, dim, T.F32)
    blocks = []
    for l in range(layers):
        blocks.append(dict(
            an=vector(f"blk.{l}.attn_norm.weight", dim),
            q=weight(f"blk.{l}.attn_q.weight", heads * hd, dim, T.Q8_0),
            k=weight(f"blk.{l}.attn_k.weight", kvh * hd, dim, T.Q8_0),
            v=weight(f"blk.{l}.attn_v.weight", kvh * hd, dim, T.F16),
            o=weight(f"blk.{l}.attn_output.weight", dim, heads * hd, T.Q8_0),
            fn=vector(f"blk.{l}.ffn_norm.weight", dim),
            gate=weight(f"blk.{l}.ffn_gate.weight", hidden, dim, T.Q8_0),
            up=weight(f"blk.{l}.ffn_up.weight", hidden, dim, T.F16),
            down=weight(f"blk.{l}.ffn_down.weight", dim, hidden, T.Q8_0)))
    norm = vector("output_norm.weight", dim)
    out = weight("output.weight", vocab, dim, T.F16)
    prompt = [3, 17, 17, 0, 39, 8, 21]
    n = len(prompt)

    def rms(x, gain):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * gain

    def rope(x):  # x [n, h, hd]: rotate adjacent pairs (llama.cpp's LLAMA_ROPE_TYPE_NORM)
        ang = np.arange(n)[:, None] * base ** (-np.arange(0, hd, 2) / hd)[None, :]
        c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        a, b = x[..., 0::2], x[..., 1::2]
        y = np.empty_like(x)
        y[..., 0::2], y[..., 1::2] = a * c - b * s, a * s + b * c
        return y

    x = emb[prompt]
    causal = np.triu(np.full((n, n), -np.inf), 1)
    for b in blocks:
        h = rms(x, b["an"])
        q = rope((h @ b["q"].T).reshape(n, heads, hd))
        k = rope((h @ b["k"].T).reshape(n, kvh, hd))
        v = (h @ b["v"].T).reshape(n, kvh, hd)
        k, v = np.repeat(k, heads // kvh, 1), np.repeat(v, heads // kvh, 1)
        sc = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd) + causal
        p = np.exp(sc - sc.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        x = x + np.einsum("hts,shd->thd", p, v).reshape(n, dim) @ b["o"].T
        h = rms(x, b["fn"])
        a = h @ b["gate"].T
        x = x + ((a / (1 + np.exp(-a))) * (h @ b["up"].T)) @ b["down"].T
    logits = rms(x, norm) @ out.T
    g.add_array("test.prompt", [float(t) for t in prompt])
    g.add_array("test.logits", [float(v) for v in logits.astype(np.float32).ravel()])
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print("tiny_llama logits[0, :3]", logits[0, :3].tolist(), "argmax", logits.argmax(-1).tolist())


llama_reference()


def tokenizer_reference():
    """Byte-level BPE tokenizers trained by Hugging Face `tokenizers` with GPT-2's and
    Llama 3's pre-tokenizers, in llama.cpp's GGUF form, with test strings and their ids."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    root = OUT.parent.parent
    corpus = [line for p in ["README.md", "docs/reference.md", "docs/autodiff.md"]
              for line in (root / p).read_text(encoding="utf-8").splitlines(keepends=True)]
    tests = ["Hello world! It's 2026, isn't it?", "  spaces\tand\ttabs\n\nnew  lines  \n",
             "x = foo(bar, 12345678) + 3.14159;", "We'll see; they've READ'S it -- ok?!",
             "caf\u00e9 na\u00efve r\u00e9sum\u00e9", "a\r\n\r\nb   \n  c", "1000000 rows, 42 cols",
             "\u0e20\u0e32\u0e29\u0e32 C// \u0e04\u0e37\u0e2d\u0e20\u0e32\u0e29\u0e32\u0e42\u0e1b\u0e23\u0e41\u0e01\u0e23\u0e21 \u0e51\u0e52\u0e53 \u0e1a\u0e32\u0e17",
             "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3002 emoji \U0001f389 ok", "no\u00a0break\u3000wide  \u00a0x"]
    llama3 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
              r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    for name, pre in [("gpt2", pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)),
                      ("llama-bpe", pre_tokenizers.Sequence([
                          pre_tokenizers.Split(Regex(llama3), behavior="isolated"),
                          pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]))]:
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=600, show_progress=False,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      special_tokens=["<|endoftext|>"])
        tk.train_from_iterator(corpus, trainer)
        spec = json.loads(tk.to_str())
        vocab = sorted(spec["model"]["vocab"].items(), key=lambda kv: kv[1])
        merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
        g = gguf.GGUFWriter(str(OUT / f"tok_{name.split('-')[0]}.gguf"), "llama")
        g.add_tokenizer_model("gpt2")
        g.add_tokenizer_pre(name)
        g.add_token_list([t for t, _ in vocab])
        g.add_token_merges(merges)
        ids = [tk.encode(t).ids for t in tests]
        assert all(tk.decode(i) == t for i, t in zip(ids, tests))
        g.add_array("test.text", tests)
        g.add_array("test.lens", [float(len(i)) for i in ids])
        g.add_array("test.ids", [float(x) for i in ids for x in i])
        g.write_header_to_file()
        g.write_kv_data_to_file()
        g.close()
        print(name, len(vocab), "tokens", len(merges), "merges;", [len(i) for i in ids])


tokenizer_reference()


print("wrote", sorted(p.name for p in OUT.iterdir()))
print("w", st["w"].ravel()[[0, 1, 11]].tolist())
