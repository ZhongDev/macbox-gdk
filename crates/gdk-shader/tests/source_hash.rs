//! What the translator's cache key hashes (`build.rs`, `SOURCE_HASH`):
//! every source but the test-only modules, and of the workspace's lock file
//! and manifest what this crate depends on. Outside `src`, so that it is
//! not part of the key itself.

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

/// A copy of what the hash reads, in a new folder `name`: the folder, and
/// the crate in it.
fn copied(name: &str) -> (PathBuf, PathBuf) {
    let tmp = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let crate_dir = tmp.join("crates/gdk-shader");
    copy(&src(), &crate_dir.join("src"));
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for f in ["Cargo.toml", "build.rs"] {
        std::fs::copy(manifest.join(f), crate_dir.join(f)).unwrap();
    }
    for f in ["Cargo.lock", "Cargo.toml"] {
        std::fs::copy(manifest.join("../..").join(f), tmp.join(f)).unwrap();
    }
    (tmp, crate_dir)
}

/// In a copy of the crate, an edit of a test-only module leaves the hash
/// as it was; an edit of the translator, of a module other configurations
/// compile, or of the lock file where it no longer reads as one changes it.
#[test]
fn edits_of_test_only_modules_keep_the_hash() {
    let (tmp, crate_dir) = copied("source-hash");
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

/// Of the workspace's lock file and manifest, only what this crate depends
/// on counts: not another crate's packages, nor the workspace's version.
#[test]
fn only_this_crates_dependencies_count() {
    let (tmp, crate_dir) = copied("source-hash-lock");
    let hash = || build::source_hash(&crate_dir, b"rustc 1.0");
    let before = hash();
    // The hash with `from` (there once) replaced in a file, which then is
    // as it was.
    let with = |file: &str, from: &str, to: &str| {
        let path = tmp.join(file);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.matches(from).count(), 1, "{from:?} in {file}");
        std::fs::write(&path, text.replace(from, to)).unwrap();
        let now = hash();
        std::fs::write(&path, text).unwrap();
        now
    };
    // The entry of `name` up to its version.
    let lock = std::fs::read_to_string(tmp.join("Cargo.lock")).unwrap();
    let entry = |name: &str| {
        let at = lock.find(&format!("name = \"{name}\"\n")).unwrap();
        let version = lock[at..].find("version = \"").unwrap() + at;
        let end = lock[version..].find('\n').unwrap() + version;
        lock[at..end].to_string()
    };
    let version = |name: &str| format!("name = \"{name}\"\nversion = \"99.0.0\"");
    for other in ["blake3", "gdk-gpu", "gdk-shader"] {
        let now = with("Cargo.lock", &entry(other), &version(other));
        assert_eq!(now, before, "{other}");
    }
    let new =
        "[[package]]\nname = \"aaa\"\nversion = \"1.0.0\"\ndependencies = [\n \"memchr\",\n]\n\n";
    let first = "[[package]]\nname = \"adler2\"";
    assert_eq!(
        with("Cargo.lock", first, &format!("{new}{first}")),
        before,
        "a new package"
    );
    // One it takes itself, and one that one takes.
    for own in ["miniz_oxide", "adler2"] {
        let now = with("Cargo.lock", &entry(own), &version(own));
        assert_ne!(now, before, "{own}");
        let checksum = lock[lock.find(&entry(own)).unwrap()..]
            .split('\n')
            .nth(3)
            .unwrap();
        assert!(checksum.starts_with("checksum = "), "{checksum}");
        assert_ne!(
            with("Cargo.lock", checksum, "checksum = \"0\""),
            before,
            "{own}"
        );
    }
    // The manifest: versions, features and the edition it takes from it.
    for (from, to, same) in [
        ("\nversion = \"0.1.0\"", "\nversion = \"0.2.0\"", true),
        ("\nblake3 = ", "\nblake4 = \"1\"\nblake3 = ", true),
        ("debug = \"line-tables-only\"", "debug = true", true),
        ("\nminiz_oxide = ", "\n# a comment\nminiz_oxide = ", true),
        (
            "\nminiz_oxide = ",
            "\nminiz_oxide = { features = [\n  \"simd\",\n] }\n#",
            false,
        ),
        ("edition = \"2024\"", "edition = \"2027\"", false),
        ("resolver = \"3\"", "resolver = \"2\"", false),
        // Not found: all of the manifest counts.
        ("\nminiz_oxide = ", "\nminiz = ", false),
    ] {
        assert_eq!(
            with("Cargo.toml", from, to) == before,
            same,
            "{from:?} -> {to:?}"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

/// The entries of a small lock file: two versions of one package told
/// apart, and nothing where it does not read as expected.
#[test]
fn locked_takes_a_package_and_all_it_depends_on() {
    let lock = "# made by hand\nversion = 4\n
[[package]]\nname = \"a\"\nversion = \"1.0.0\"\nchecksum = \"aa\"\n
[[package]]\nname = \"a\"\nversion = \"2.0.0\"\nchecksum = \"ab\"\n
[[package]]\nname = \"b\"\nversion = \"1.0.0\"\ndependencies = [\n \"a 2.0.0\",\n]\n
[[package]]\nname = \"c\"\nversion = \"1.0.0\"\ndependencies = [\n \"a 1.0.0\",\n]\n
[[package]]\nname = \"own\"\nversion = \"0.1.0\"\ndependencies = [\n \"b\",\n]\n";
    let want = "version = 4
name = \"a\"\nversion = \"2.0.0\"\nchecksum = \"ab\"
name = \"b\"\nversion = \"1.0.0\"\ndependencies = [\n \"a 2.0.0\",\n]
name = \"own\"\ndependencies = [\n \"b\",\n]";
    let got = build::locked(lock, "own");
    assert_eq!(got, Some((want.to_string(), vec!["b".to_string()])));
    assert_eq!(build::locked(&lock.replace('\n', "\r\n"), "own"), got);
    for (what, from, to) in [
        ("a package that is not there", "\"a 2.0.0\"", "\"a 3.0.0\""),
        ("one of two versions, not which", "\"a 2.0.0\"", "\"a\""),
        ("an unknown key", "checksum = \"ab\"", "hash = \"ab\""),
        ("a list that does not end", "\"b\",\n]", "\"b\","),
        ("another section", "# made by hand", "[metadata]"),
    ] {
        assert!(lock.contains(from), "{what}");
        assert_eq!(
            build::locked(&lock.replace(from, to), "own"),
            None,
            "{what}"
        );
    }
    assert_eq!(build::locked(lock, "other"), None);
}

/// An input that cannot be read fails the build, naming it.
#[test]
fn an_unreadable_input_fails_by_name() {
    let panicked = |f: &dyn Fn()| {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        *caught.expect_err("no panic").downcast::<String>().unwrap()
    };
    let (tmp, crate_dir) = copied("source-hash-missing");
    for (file, name) in [
        (tmp.join("Cargo.lock"), "Cargo.lock"),
        (tmp.join("Cargo.toml"), "Cargo.toml"),
        (crate_dir.join("build.rs"), "build.rs"),
        (crate_dir.join("src"), "src"),
    ] {
        let away = tmp.join("away");
        std::fs::rename(&file, &away).unwrap();
        let why = panicked(&|| {
            build::source_hash(&crate_dir, b"rustc 1.0");
        });
        assert!(why.contains(name), "{why}");
        std::fs::rename(&away, &file).unwrap();
    }
    let _ = std::fs::remove_dir_all(&tmp);
    let why = panicked(&|| {
        build::compiler("no-such-compiler".as_ref());
    });
    assert!(why.contains("no-such-compiler"), "{why}");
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

/// A list written without indents reads as new entries: the manifest is then
/// hashed whole, and a change in the list is seen.
#[test]
fn a_dependency_over_several_lines_counts_whole() {
    let own = ["miniz_oxide".to_string()];
    let list = |indent: &str, feature: &str| {
        let text = format!(
            "[workspace.dependencies]\nminiz_oxide = {{ version = \"1\", features = [\n{indent}\"{feature}\",\n] }}\nother = \"1\"\n"
        );
        build::declared(&text, &own)
    };
    assert_eq!(list("", "a"), None);
    let (a, b) = (list("    ", "a").unwrap(), list("    ", "b").unwrap());
    assert_ne!(a, b);
    assert!(!a.contains("other"), "{a}");
}
