//! What the translator's cache key hashes (`build.rs`, `SOURCE_HASH`):
//! every source but the test-only modules. Outside `src`, so that it is not
//! part of the key itself.

#[allow(dead_code)]
#[path = "../build.rs"]
mod build;

use std::path::{Path, PathBuf};

fn src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

/// Under `src`, with `/` between folders.
fn names(files: &[PathBuf]) -> Vec<String> {
    let src = src();
    let mut names: Vec<String> = files
        .iter()
        .map(|f| {
            f.strip_prefix(&src)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    names.sort();
    names
}

fn all_sources() -> Vec<PathBuf> {
    let mut all = Vec::new();
    build::sources(&src(), &mut all);
    all
}

/// The modules left out are those declared `#[cfg(test)]` or
/// `#[cfg(all(test, ..))]` and the modules inside them; the translator's
/// own files, and modules other configurations compile (the host checks'
/// `any(test, feature = "host")`, `windows`), stay in.
#[test]
fn only_modules_declared_for_tests_are_left_out() {
    let all = names(&all_sources());
    let hashed = names(&build::hashed_sources(&src()));
    let left: Vec<&String> = all.iter().filter(|f| !hashed.contains(f)).collect();
    for kept in [
        "lib.rs",
        "structure.rs",
        "emit/mod.rs",
        "emit/lower.rs",
        "emit/lower/barriers.rs",
        "emit/bitcode/opt.rs",
        "emit/host.rs",
        "emit/validator.rs",
        "emit/rect.rs",
    ] {
        assert!(all.iter().any(|f| f == kept), "{kept} moved");
        assert!(hashed.iter().any(|f| f == kept), "{kept} left out");
    }
    for out in [
        "emit/walk_tests.rs",
        "emit/bvh_tests.rs",
        "emit/lower/tests.rs",
        "emit/bitcode/opt/check.rs",
    ] {
        assert!(all.iter().any(|f| f == out), "{out} moved");
        assert!(left.iter().any(|f| *f == out), "{out} hashed");
    }
    // Each one left out is declared for tests where its parent declares
    // it: checked here from the text again, by hand.
    for f in &left {
        let stem = Path::new(f.as_str()).file_stem().unwrap().to_string_lossy();
        let dir = Path::new(f.as_str()).parent().unwrap();
        let parent = if dir.as_os_str().is_empty() {
            src().join("lib.rs")
        } else if src().join(dir).join("mod.rs").is_file() {
            src().join(dir).join("mod.rs")
        } else {
            src().join(format!("{}.rs", dir.to_string_lossy()))
        };
        let text = std::fs::read_to_string(&parent).unwrap();
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let at = lines
            .iter()
            .position(|l| l.ends_with(&format!("mod {stem};")))
            .unwrap_or_else(|| panic!("{f}: no declaration in {}", parent.display()));
        let attr = if lines[at].starts_with("#[") {
            lines[at]
        } else {
            lines[at - 1]
        };
        assert!(
            attr.starts_with("#[cfg(test)]") || attr.starts_with("#[cfg(all(test,"),
            "{f}: {attr}"
        );
    }
    // Every test-only declaration's file is left out.
    assert!(left.len() >= 40, "{} left out", left.len());
}

/// Copies `from` into `to`.
fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// In a copy of the crate, an edit of a test-only module leaves the hash
/// as it was; an edit of the translator, of a module other configurations
/// compile, or of the lock file changes it.
#[test]
fn edits_of_test_only_modules_keep_the_hash() {
    let tmp = std::env::temp_dir().join(format!("source-hash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let crate_dir = tmp.join("crates/gdk-shader");
    copy(&src(), &crate_dir.join("src"));
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for f in ["Cargo.toml", "build.rs"] {
        std::fs::copy(manifest.join(f), crate_dir.join(f)).unwrap();
    }
    std::fs::copy(manifest.join("../../Cargo.lock"), tmp.join("Cargo.lock")).unwrap();
    let hash = || build::source_hash(&crate_dir, b"rustc 1.0");
    let before = hash();
    assert_eq!(build::source_hash(&crate_dir, b"rustc 1.0"), before);
    assert_ne!(build::source_hash(&crate_dir, b"rustc 1.1"), before);
    let append = |rel: &str| {
        let path = tmp.join(rel);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str("\n// edited\n");
        std::fs::write(&path, text).unwrap();
    };
    for test_only in [
        "crates/gdk-shader/src/emit/walk_tests.rs",
        "crates/gdk-shader/src/emit/bvh_tests.rs",
        "crates/gdk-shader/src/emit/bitcode/opt/check.rs",
    ] {
        append(test_only);
        assert_eq!(hash(), before, "{test_only}");
    }
    let mut last = before;
    for compiled in [
        "crates/gdk-shader/src/emit/lower.rs",
        "crates/gdk-shader/src/emit/host.rs",
        "crates/gdk-shader/src/emit/validator.rs",
        "Cargo.lock",
    ] {
        append(compiled);
        let now = hash();
        assert_ne!(now, last, "{compiled}");
        last = now;
    }
    // A source that names its own files: every file is hashed again.
    let all = build::hashed_sources(&crate_dir.join("src")).len();
    let lib = crate_dir.join("src/lib.rs");
    let text = std::fs::read_to_string(&lib).unwrap();
    std::fs::write(&lib, format!("{text}\n#[path = \"x.rs\"]\nmod x;\n")).unwrap();
    let mut every = Vec::new();
    build::sources(&crate_dir.join("src"), &mut every);
    assert!(all < every.len());
    assert_eq!(
        build::hashed_sources(&crate_dir.join("src")).len(),
        every.len()
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

/// The rule's pieces.
#[test]
fn declarations_and_predicates() {
    assert!(build::declares("mod x;", "x"));
    assert!(build::declares("pub(crate) mod x;", "x"));
    assert!(build::declares("pub mod x;", "x"));
    assert!(!build::declares("mod xy;", "x"));
    assert!(!build::declares("mod x {", "x"));
    assert!(build::requires_test("#[cfg(test)]"));
    assert!(build::requires_test("#[cfg(all(test, windows))]"));
    assert!(build::requires_test("#[cfg(all(windows, test))]"));
    assert!(!build::requires_test(
        "#[cfg(any(test, feature = \"host\"))]"
    ));
    assert!(!build::requires_test(
        "#[cfg(all(windows, any(test, feature = \"host\")))]"
    ));
    assert!(!build::requires_test("#[cfg(not(test))]"));
    assert!(!build::requires_test("#[cfg(windows)]"));
    assert!(!build::requires_test("#[allow(dead_code)]"));
}
