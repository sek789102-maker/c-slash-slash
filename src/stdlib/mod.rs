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
];

/// Source of module `name` (without `std/` and `.c2`).
pub fn get(name: &str) -> Option<&'static str> {
    MODULES.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

/// The `'static` spelling of a module name (for source maps).
pub fn name_of(name: &str) -> &'static str {
    MODULES.iter().find(|(n, _)| *n == name).map_or("?", |(n, _)| *n)
}
