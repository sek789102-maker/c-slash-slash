//! The C// standard library: `.c2` modules embedded in the compiler and imported with
//! `import "std/<name>.c2";`. They are ordinary C// declarations (see `src/stdlib/*.c2`).

/// `(name, source)` of every module.
pub const MODULES: &[(&str, &str)] = &[
    ("math", include_str!("math.c2")),
    ("random", include_str!("random.c2")),
    ("stats", include_str!("stats.c2")),
    ("bits", include_str!("bits.c2")),
    ("time", include_str!("time.c2")),
];

/// Source of module `name` (without `std/` and `.c2`).
pub fn get(name: &str) -> Option<&'static str> {
    MODULES.iter().find(|(n, _)| *n == name).map(|(_, s)| *s)
}

/// The `'static` spelling of a module name (for source maps).
pub fn name_of(name: &str) -> &'static str {
    MODULES.iter().find(|(n, _)| *n == name).map_or("?", |(n, _)| *n)
}
