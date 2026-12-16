//! `MACBOX_SHADER_SOURCE_HASH`: what the translator is built from (this
//! crate's sources but its test-only modules, its manifest and build
//! script, what the workspace's lock file and manifest say of the packages
//! it depends on, and the compiler's version), for caches of translations
//! (`gdk_shader::SOURCE_HASH`). An input that cannot be read fails the
//! build: left out, it would keep translations that an edit made stale.

use std::hash::{DefaultHasher, Hasher};
use std::path::{Path, PathBuf};

fn main() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let hash = source_hash(&dir, &compiler(&rustc));
    for watched in [
        "src",
        "Cargo.toml",
        "build.rs",
        "../../Cargo.lock",
        "../../Cargo.toml",
    ] {
        println!("cargo:rerun-if-changed={watched}");
    }
    println!("cargo:rustc-env=MACBOX_SHADER_SOURCE_HASH={hash:016x}");
}

/// What `rustc -vV` prints.
pub fn compiler(rustc: &std::ffi::OsStr) -> Vec<u8> {
    let out = std::process::Command::new(rustc)
        .arg("-vV")
        .output()
        .unwrap_or_else(|e| panic!("{} -vV: {e}", rustc.display()));
    assert!(
        out.status.success() && !out.stdout.is_empty(),
        "{} -vV: {}, no version",
        rustc.display(),
        out.status
    );
    out.stdout
}

/// The bytes of `file`, which the hash cannot do without.
fn read(file: &Path) -> Vec<u8> {
    std::fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

/// The hash of the crate at `dir` built by the compiler whose `rustc -vV`
/// is `version`: SipHash with fixed keys (stable for one compiler, whose
/// version is hashed too) over each file's name and contents, each
/// length-prefixed, in name order. Of the workspace's lock file and
/// manifest only this crate's part ([`locked`], [`declared`]), so that
/// another crate's dependencies do not empty the caches; all of either
/// where it does not read as expected.
pub fn source_hash(dir: &Path, version: &[u8]) -> u64 {
    let (lock, root) = (dir.join("../../Cargo.lock"), dir.join("../../Cargo.toml"));
    let (locked, declared) = {
        let (lock, root) = (read(&lock), read(&root));
        let text = |bytes| std::str::from_utf8(bytes).ok();
        let part = text(&lock).and_then(|t| locked(t, "gdk-shader"));
        let of_root = part
            .as_ref()
            .and_then(|(_, direct)| declared(text(&root)?, direct));
        (
            part.map_or(lock, |(part, _)| part.into_bytes()),
            of_root.map_or(root, String::into_bytes),
        )
    };
    let mut files = vec![
        dir.join("Cargo.toml"),
        dir.join("build.rs"),
        lock.clone(),
        root.clone(),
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
        let bytes = match f {
            f if *f == lock => locked.clone(),
            f if *f == root => declared.clone(),
            f => read(f),
        };
        h.write_usize(name.len());
        h.write(name.as_bytes());
        h.write_usize(bytes.len());
        h.write(&bytes);
    }
    h.finish()
}

/// The entries of the lock file `lock` for `package` and all it depends on,
/// in the file's order, and the names of the packages it depends on itself.
/// The version of `package` is left out: it is the workspace's, and its
/// sources are hashed. `None` where the file does not read as expected.
pub fn locked(lock: &str, package: &str) -> Option<(String, Vec<String>)> {
    struct Entry<'a> {
        lines: Vec<&'a str>,
        name: &'a str,
        version: &'a str,
        dependencies: Vec<&'a str>,
    }
    let mut parts = lock.split("[[package]]");
    // `version = 4`, the file's own format, under its comments.
    let head: Vec<&str> = parts
        .next()?
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if !head.iter().all(|l| l.starts_with("version = ")) {
        return None;
    }
    let mut entries = Vec::new();
    for part in parts {
        let lines: Vec<&str> = part.lines().filter(|l| !l.is_empty()).collect();
        let (mut name, mut version, mut dependencies) = (None, None, Vec::new());
        let mut listing = false;
        for &line in &lines {
            let quoted = |l: &'_ str| l.len() >= 2 && l.starts_with('"') && l.ends_with('"');
            if listing {
                listing = line != "]";
                if listing {
                    let d = line.trim().strip_suffix(',').filter(|d| quoted(d))?;
                    dependencies.push(&d[1..d.len() - 1]);
                }
                continue;
            }
            match line.split_once(" = ")? {
                ("dependencies", "[") => listing = true,
                (key, v) if quoted(v) => match key {
                    "name" => name = Some(&v[1..v.len() - 1]),
                    "version" => version = Some(&v[1..v.len() - 1]),
                    "source" | "checksum" => {}
                    _ => return None,
                },
                _ => return None,
            }
        }
        if listing {
            return None;
        }
        entries.push(Entry {
            lines,
            name: name?,
            version: version?,
            dependencies,
        });
    }
    // `name`, or `name version` (and its source) where several share it.
    let find = |dependency: &str| {
        let mut words = dependency.split(' ');
        let (name, version) = (words.next()?, words.next());
        let mut found = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.name == name && version.is_none_or(|v| v == e.version));
        let (at, _) = found.next()?;
        found.next().is_none().then_some(at)
    };
    let own = find(package)?;
    let (mut needed, mut stack) = (vec![false; entries.len()], vec![own]);
    while let Some(at) = stack.pop() {
        if !std::mem::replace(&mut needed[at], true) {
            for d in &entries[at].dependencies {
                stack.push(find(d)?);
            }
        }
    }
    let mut out = head.join("\n");
    for (at, e) in entries.iter().enumerate().filter(|&(at, _)| needed[at]) {
        for line in &e.lines {
            if at != own || !line.starts_with("version = ") {
                out.extend(["\n", line]);
            }
        }
    }
    let direct = entries[own].dependencies.iter();
    let direct = direct
        .map(|d| d.split(' ').next().unwrap_or(d).to_string())
        .collect();
    Some((out, direct))
}

/// What the workspace's manifest `root` says of `packages` (the versions
/// and features this crate takes with `workspace = true`) and of every
/// package (the edition, say, but not the version). `None` where one of
/// them has no line of its own there, or where an entry's brackets are still
/// open when the next one seems to start (a list written without indents).
pub fn declared(root: &str, packages: &[String]) -> Option<String> {
    let mut out = String::new();
    let mut found = Vec::new();
    let (mut section, mut kept, mut open) = ("", false, 0);
    for line in root.lines() {
        let starts = line.starts_with(|c: char| c.is_alphanumeric() || "\"_[".contains(c));
        if starts && open != 0 {
            return None;
        }
        if line.starts_with('[') {
            section = line.trim_end();
            kept = false;
            continue;
        }
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        // A line that starts with a key starts an entry; others go on
        // with the one before.
        if starts {
            let key = line.split(['=', '.', ' ']).next()?.trim_matches('"');
            kept = match section {
                "[workspace]" => key == "resolver",
                "[workspace.package]" => key != "version",
                "[workspace.dependencies]" => packages.iter().any(|p| p == key),
                _ => false,
            };
            if kept && section == "[workspace.dependencies]" {
                found.push(key);
            }
        }
        if kept {
            out.extend([section, " ", line.trim_end(), "\n"]);
            open += line.matches(['[', '{']).count() as i32;
            open -= line.matches([']', '}']).count() as i32;
        }
    }
    packages
        .iter()
        .all(|p| found.contains(&p.as_str()))
        .then_some(out)
}

/// The files under `src` that the translator is built from: every one but
/// the test-only modules ([`test_only`]). Every one if a source names its
/// own files (`#[path]`, `include!` and the like), which the rule below does
/// not follow.
pub fn hashed_sources(src: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    sources(src, &mut all);
    let names_files = all.iter().any(|f| {
        String::from_utf8_lossy(&read(f)).lines().any(|line| {
            let line = line.trim_start();
            line.starts_with("#[") && line.contains("path")
                || ["include!", "include_str!", "include_bytes!"]
                    .iter()
                    .any(|m| line.contains(m))
        })
    });
    if names_files {
        return all;
    }
    all.into_iter().filter(|f| !test_only(src, f)).collect()
}

pub fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let failed = |e| -> ! { panic!("{}: {e}", dir.display()) };
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| failed(e)) {
        let path = entry.unwrap_or_else(|e| failed(e)).path();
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
