//! The C// package manager: `c2.toml` manifests, dependencies (local paths and git
//! repositories), `c2.lock`, and import resolution.
//!
//! ```toml
//! [package]
//! name = "app"
//! version = "0.1.0"
//! entry = "src/main.c2"      # program built by `c2c build` / `c2c run` (default)
//! lib = "src/lib.c2"         # what `import "app"` loads in dependents (default)
//!
//! [build]
//! libs = ["m"]               # extra -l libraries
//! portable = false
//!
//! [dependencies]
//! geom = { path = "../geom" }
//! nn = { git = "https://github.com/someone/c2-nn", rev = "v0.2.0" }
//! ```
//!
//! Imports: `import "std/math.c2"` (standard library), `import "geom"` (the
//! dependency's `lib` file), `import "geom/shapes.c2"` (a file next to that lib), and
//! anything else is a path relative to the importing file.

mod fetch;
pub mod toml;

pub use fetch::{fetch, new_project};

use std::path::{Path, PathBuf};
use toml::Value;

pub const MANIFEST: &str = "c2.toml";
pub const LOCKFILE: &str = "c2.lock";

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Path(PathBuf),
    Git { url: String, rev: Option<String> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dependency {
    pub name: String,
    pub source: Source,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    /// Directory holding `c2.toml`.
    pub root: PathBuf,
    pub name: String,
    pub version: String,
    pub entry: PathBuf,
    pub lib: PathBuf,
    pub libs: Vec<String>,
    pub portable: bool,
    pub deps: Vec<Dependency>,
}

impl Manifest {
    pub fn load(root: &Path) -> Result<Manifest, String> {
        let path = root.join(MANIFEST);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("error: cannot read `{}`: {e}", path.display()))?;
        Self::parse(root, &text).map_err(|e| format!("error: {}: {e}", path.display()))
    }

    pub fn parse(root: &Path, text: &str) -> Result<Manifest, String> {
        let doc = toml::parse(text)?;
        let empty = Default::default();
        let pkg = doc.get("package").ok_or("missing [package] table")?;
        let build = doc.get("build").unwrap_or(&empty);
        let string = |key: &str, default: &str| -> Result<String, String> {
            match pkg.get(key) {
                None => Ok(default.to_string()),
                Some(Value::Str(s)) => Ok(s.clone()),
                Some(_) => Err(format!("`package.{key}` must be a string")),
            }
        };
        let name = string("name", "")?;
        if !valid_name(&name) {
            return Err(format!("invalid package name `{name}` (use letters, digits, `_` and `-`)"));
        }
        let libs = match build.get("libs") {
            None => Vec::new(),
            Some(Value::Array(items)) => items.iter().map(|v| v.as_str().map(str::to_string)).collect::<Option<_>>().ok_or("`build.libs` must hold strings")?,
            Some(_) => return Err("`build.libs` must be an array of strings".into()),
        };
        let portable = match build.get("portable") {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err("`build.portable` must be true or false".into()),
        };
        let mut deps = Vec::new();
        for (dep, spec) in doc.get("dependencies").unwrap_or(&empty) {
            deps.push(Dependency { name: dep.clone(), source: dependency_source(root, dep, spec)? });
        }
        Ok(Manifest {
            root: root.to_path_buf(),
            version: string("version", "0.1.0")?,
            entry: root.join(string("entry", "src/main.c2")?),
            lib: root.join(string("lib", "src/lib.c2")?),
            name,
            libs,
            portable,
            deps,
        })
    }

    /// Where a dependency's files live (git checkouts go to `.c2/deps/<name>`).
    pub fn dep_dir(&self, dep: &Dependency) -> PathBuf {
        match &dep.source {
            Source::Path(p) => p.clone(),
            Source::Git { .. } => self.root.join(".c2").join("deps").join(&dep.name),
        }
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name != "std" && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn dependency_source(root: &Path, name: &str, spec: &Value) -> Result<Source, String> {
    if !valid_name(name) {
        return Err(format!("invalid dependency name `{name}`"));
    }
    let Value::Table(t) = spec else {
        return Err(format!("dependency `{name}` must be a table like {{ path = \"..\" }} or {{ git = \"..\" }}"));
    };
    let get = |k: &str| t.get(k).and_then(Value::as_str).map(str::to_string);
    match (get("path"), get("git")) {
        (Some(p), None) => Ok(Source::Path(root.join(p))),
        (None, Some(url)) => Ok(Source::Git { url, rev: get("rev").or_else(|| get("tag")).or_else(|| get("branch")) }),
        _ => Err(format!("dependency `{name}` needs exactly one of `path` or `git`")),
    }
}

/// The directory of the nearest `c2.toml` at or above `start`.
pub fn find_root(start: &Path) -> Option<PathBuf> {
    let start = std::fs::canonicalize(start).unwrap_or_else(|_| start.to_path_buf());
    start.ancestors().find(|d| d.join(MANIFEST).is_file()).map(Path::to_path_buf)
}

/// A file the compiler loads: on disk, embedded in the compiler (standard library), or
/// in memory (`name`, `text`, and the other in-memory files it may import).
#[derive(Debug, Clone, PartialEq)]
pub enum Unit {
    File(PathBuf),
    Std(&'static str, &'static str),
    Virtual(String, String, std::rc::Rc<Vec<(String, String)>>),
}

impl Unit {
    /// Identity used to load each unit once.
    pub fn key(&self) -> String {
        match self {
            Unit::File(p) => std::fs::canonicalize(p).unwrap_or_else(|_| p.clone()).display().to_string(),
            Unit::Std(name, _) => format!("<std>/{name}"),
            Unit::Virtual(name, ..) => format!("<mem>/{name}"),
        }
    }

    pub fn display(&self) -> String {
        match self {
            Unit::File(p) => p.display().to_string(),
            Unit::Std(name, _) => format!("<std>/{name}"),
            Unit::Virtual(name, ..) => name.clone(),
        }
    }

    pub fn read(&self) -> std::io::Result<String> {
        match self {
            Unit::File(p) => std::fs::read_to_string(p),
            Unit::Std(_, text) => Ok(text.to_string()),
            Unit::Virtual(_, text, _) => Ok(text.clone()),
        }
    }
}

/// Resolves the string of an `import` written in `from` (see the module docs).
pub fn resolve_import(from: &Unit, spec: &str) -> Result<Unit, String> {
    if let Some(name) = spec.strip_prefix("std/") {
        let name = name.strip_suffix(".c2").unwrap_or(name);
        return crate::stdlib::get(name).map(|text| Unit::Std(crate::stdlib::name_of(name), text)).ok_or_else(|| {
            let known = crate::stdlib::MODULES.iter().map(|(n, _)| format!("std/{n}.c2")).collect::<Vec<_>>().join(", ");
            format!("no standard library module `{spec}` (available: {known})")
        });
    }
    if let Unit::Virtual(name, _, files) = from {
        let dir = name.rsplit_once('/').map(|(d, _)| format!("{d}/")).unwrap_or_default();
        let want = format!("{dir}{spec}");
        return files
            .iter()
            .find(|(n, _)| *n == want)
            .map(|(n, t)| Unit::Virtual(n.clone(), t.clone(), files.clone()))
            .ok_or_else(|| format!("cannot find `{spec}` (only `std/...` and the bundled files can be imported here)"));
    }
    let Unit::File(path) = from else {
        return Err(format!("standard library files can only import `std/...`, not `{spec}`"));
    };
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let (first, rest) = spec.split_once('/').map_or((spec, None), |(a, b)| (a, Some(b)));
    if let Some(root) = find_root(&dir) {
        let manifest = Manifest::load(&root)?;
        if let Some(dep) = manifest.deps.iter().find(|d| d.name == first) {
            let dep_root = manifest.dep_dir(dep);
            if !dep_root.join(MANIFEST).is_file() {
                return Err(match dep.source {
                    Source::Git { .. } => format!("dependency `{first}` is not fetched yet: run `c2c fetch`"),
                    Source::Path(_) => format!("dependency `{first}`: no {MANIFEST} in `{}`", dep_root.display()),
                });
            }
            let lib = Manifest::load(&dep_root)?.lib;
            return Ok(Unit::File(match rest {
                None => lib,
                Some(r) => lib.parent().unwrap_or(&dep_root).join(r),
            }));
        }
    }
    Ok(Unit::File(dir.join(spec)))
}

#[cfg(test)]
mod tests;
