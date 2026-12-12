//! `MACBOX_SHADER_SOURCE_HASH`: what the translator is built from (this
//! crate's sources but its test-only modules, its manifest and build
//! script, the workspace's lock file and the compiler's version), for
//! caches of translations (`gdk_shader::SOURCE_HASH`).

use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = std::process::Command::new(rustc).arg("-vV").output();
    let hash = source_hash(&dir, &version.map(|o| o.stdout).unwrap_or_default());
    for watched in ["src", "Cargo.toml", "build.rs", "../../Cargo.lock"] {
        println!("cargo:rerun-if-changed={watched}");
    }
    println!("cargo:rustc-env=MACBOX_SHADER_SOURCE_HASH={hash:016x}");
}

/// The hash of the crate at `dir` built by the compiler whose `rustc -vV`
/// is `version`: SipHash with fixed keys (stable for one compiler, whose
/// version is hashed too) over each file's name and contents, each
/// length-prefixed, in name order.
pub fn source_hash(dir: &Path, version: &[u8]) -> u64 {
    let mut files = vec![
        dir.join("Cargo.toml"),
        dir.join("build.rs"),
        dir.join("../../Cargo.lock"),
    ];
    files.extend(hashed_sources(&dir.join("src")));
    files.sort();
    let mut h = DefaultHasher::new();
    h.write_usize(version.len());
    h.write(version);
    for f in &files {
        let name = f
            .strip_prefix(dir)
            .unwrap_or(f)
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = std::fs::read(f).unwrap_or_default();
        h.write_usize(name.len());
        h.write(name.as_bytes());
        h.write_usize(bytes.len());
        h.write(&bytes);
    }
    h.finish()
}

/// The files under `src` that the translator is built from: every one but
/// the test-only modules ([`test_only`]). Every one if a source names its
/// own files (`#[path]`, `include!` and the like), which the rule below does
/// not follow.
pub fn hashed_sources(src: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    sources(src, &mut all);
    let names_files = all.iter().any(|f| {
        std::fs::read_to_string(f).is_ok_and(|text| {
            text.lines().any(|line| {
                let line = line.trim_start();
                line.starts_with("#[") && line.contains("path")
                    || ["include!", "include_str!", "include_bytes!"]
                        .iter()
                        .any(|m| line.contains(m))
            })
        })
    });
    if names_files {
        return all;
    }
    all.into_iter().filter(|f| !test_only(src, f)).collect()
}

pub fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Whether `file` (under `src`) is a module that only tests compile: it is
/// declared in its parent module's file (`dir/mod.rs`, `dir.rs`, `lib.rs`
/// at the top), and every declaration has, in the attributes right before
/// it, a `cfg` that requires `test` (`#[cfg(test)]`, or `#[cfg(all(..))]`
/// with `test` among its terms), or its parent module is such a module.
/// Anything else (no declaration found, a file that is not a module, another
/// predicate such as `any(test, ..)`) is not, so it stays in the hash.
pub fn test_only(src: &Path, file: &Path) -> bool {
    let Ok(rel) = file.strip_prefix(src) else {
        return false;
    };
    if file.extension().is_none_or(|e| e != "rs") {
        return false;
    }
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let Some((last, dirs)) = parts.split_last() else {
        return false;
    };
    let stem = last.strip_suffix(".rs").unwrap_or(last);
    // The module's name and the folder of its parent's files.
    let (name, parent_dirs) = match (stem, dirs.split_last()) {
        ("lib", _) if dirs.is_empty() => return false,
        ("mod", Some((name, up))) => (name.as_str(), up),
        ("mod", None) => return false,
        (name, _) => (name, dirs),
    };
    let parent_dir = parent_dirs.iter().fold(src.to_path_buf(), |p, d| p.join(d));
    // The parent's file: `lib.rs` at the top, else its `mod.rs` or the
    // file named after it next to its folder.
    let parent = match parent_dirs.split_last() {
        None => src.join("lib.rs"),
        Some((own, up)) => {
            let beside = up
                .iter()
                .fold(src.to_path_buf(), |p, d| p.join(d))
                .join(format!("{own}.rs"));
            if parent_dir.join("mod.rs").is_file() {
                parent_dir.join("mod.rs")
            } else {
                beside
            }
        }
    };
    let Ok(text) = std::fs::read_to_string(&parent) else {
        return false;
    };
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    // Declarations found, and whether every one requires `test`.
    let (mut declared, mut gated) = (false, true);
    for (i, line) in lines.iter().enumerate() {
        // `#[cfg(test)] mod x;` on one line, or the attributes above it.
        let (attrs_here, decl) = match line.rfind(']') {
            Some(end) if line.starts_with("#[") => (&line[..=end], line[end + 1..].trim()),
            _ => ("", *line),
        };
        if !declares(decl, name) {
            continue;
        }
        declared = true;
        let above = lines[..i]
            .iter()
            .rev()
            .take_while(|l| l.starts_with("#[") || l.starts_with("///"));
        gated &= std::iter::once(attrs_here)
            .chain(above.copied())
            .any(requires_test);
    }
    declared && (gated || test_only(src, &parent))
}

/// Whether `line` is `[pub[(..)]] mod <name>;`.
pub fn declares(line: &str, name: &str) -> bool {
    let line = match line.strip_prefix("pub") {
        Some(rest) if rest.starts_with('(') => match rest.find(')') {
            Some(end) => rest[end + 1..].trim_start(),
            None => return false,
        },
        Some(rest) if rest.starts_with(' ') => rest.trim_start(),
        _ => line,
    };
    line.strip_prefix("mod ")
        .and_then(|rest| rest.trim().strip_suffix(';'))
        .is_some_and(|n| n.trim() == name)
}

/// Whether the attribute `attr` is a `cfg` that requires `test`.
pub fn requires_test(attr: &str) -> bool {
    let Some(pred) = attr
        .strip_prefix("#[cfg(")
        .and_then(|rest| rest.strip_suffix(")]"))
    else {
        return false;
    };
    let pred = pred.trim();
    if pred == "test" {
        return true;
    }
    let Some(terms) = pred.strip_prefix("all(").and_then(|t| t.strip_suffix(')')) else {
        return false;
    };
    // The terms at the top level of `all(..)`.
    let (mut depth, mut start) = (0, 0);
    let mut found = false;
    for (i, c) in terms.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                found |= terms[start..i].trim() == "test";
                start = i + 1;
            }
            _ => {}
        }
    }
    found || terms[start..].trim() == "test"
}
