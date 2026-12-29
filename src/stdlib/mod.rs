//! The C// standard library: `.c2` modules embedded in the compiler and imported with
//! `import "std/<name>.c2";`. They are ordinary C// declarations (see `src/stdlib/*.c2`).

/// `(name, source)` of every module.
pub const MODULES: &[(&str, &str)] = &[
    ("math", include_str!("math.c2")),
    ("random", include_str!("random.c2")),
    ("stats", include_str!("stats.c2")),
    ("bits", include_str!("bits.c2")),
    ("time", include_str!("time.c2")),
    ("optim", include_str!("optim.c2")),
    ("schedule", include_str!("schedule.c2")),
    ("train", include_str!("train.c2")),
    ("fp8", include_str!("fp8.c2")),
    ("lora", include_str!("lora.c2")),
    ("align", include_str!("align.c2")),
    ("layers", include_str!("layers.c2")),
    ("moe", include_str!("moe.c2")),
    ("ssm", include_str!("ssm.c2")),
    ("diffusion", include_str!("diffusion.c2")),
    ("gnn", include_str!("gnn.c2")),
    ("binary", include_str!("binary.c2")),
    ("json", include_str!("json.c2")),
    ("json_scan", include_str!("json_scan.c2")),
    ("safetensors", include_str!("safetensors.c2")),
    ("ggml", include_str!("ggml.c2")),
    ("gguf", include_str!("gguf.c2")),
    ("gguf_writer", include_str!("gguf_writer.c2")),
    ("quant", include_str!("quant.c2")),
    ("bpe", include_str!("bpe.c2")),
    ("pretok", include_str!("pretok.c2")),
    ("unicode", include_str!("unicode.c2")),
    ("bpe_gguf", include_str!("bpe_gguf.c2")),
    ("kvcache", include_str!("kvcache.c2")),
    ("llm", include_str!("llm.c2")),
    ("sample", include_str!("sample.c2")),
    ("batch", include_str!("batch.c2")),
    ("constrain", include_str!("constrain.c2")),
    ("http", include_str!("http.c2")),
    ("openai", include_str!("openai.c2")),
    ("flash", include_str!("flash.c2")),
    ("sparse", include_str!("sparse.c2")),
    ("dist", include_str!("dist.c2")),
    ("gpu", include_str!("gpu.c2")),
    ("data", include_str!("data.c2")),
    ("onnx", include_str!("onnx.c2")),
    ("onnx_llm", include_str!("onnx_llm.c2")),
];

/// Source of module `name` (without `std/` and `.c2`).
pub fn get(name: &str) -> Option<&'static str> {
    MODULES.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

/// The `'static` spelling of a module name (for source maps).
pub fn name_of(name: &str) -> &'static str {
    MODULES.iter().find(|(n, _)| *n == name).map_or("?", |(n, _)| *n)
}
