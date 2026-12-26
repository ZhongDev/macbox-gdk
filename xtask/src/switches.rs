//! The guides name no switch that nothing reads.

use std::collections::BTreeSet;
use std::path::Path;

/// The whole `MACBOX_` names in `text`. One that ends in `_` is the start of
/// several (`MACBOX_NMT_*`), and left out.
fn names(text: &str) -> BTreeSet<&str> {
    text.match_indices("MACBOX_")
        .filter(|&(at, _)| !text[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
        .map(|(at, _)| {
            let rest = &text[at..];
            let end =
                rest.find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'));
            &rest[..end.unwrap_or(rest.len())]
        })
        .filter(|name| !name.ends_with('_'))
        .collect()
}

/// The files at and below `paths`, as text.
fn read(root: &Path, paths: &[&str]) -> Vec<(String, String)> {
    paths
        .iter()
        .flat_map(|path| walkdir::WalkDir::new(root.join(path)))
        .map(|entry| entry.expect("a file of the repository"))
        .filter(|entry| entry.file_type().is_file())
        .map(|entry| {
            let bytes = std::fs::read(entry.path()).expect("readable");
            (
                entry.path().display().to_string(),
                String::from_utf8_lossy(&bytes).into_owned(),
            )
        })
        .collect()
}

#[test]
fn guides_name_only_switches_the_code_has() {
    let root = crate::workspace_root();
    let code = read(&root, &["crates", "apps", "tools", "xtask", "setup.sh"]);
    let known: BTreeSet<&str> = code.iter().flat_map(|(_, text)| names(text)).collect();
    let guides = read(&root, &["docs", "README.md", "DEVELOPING.md"]);
    let unknown: Vec<(&str, &str)> = guides
        .iter()
        .flat_map(|(path, text)| {
            names(text)
                .into_iter()
                .map(move |name| (path.as_str(), name))
        })
        .filter(|(_, name)| !known.contains(name))
        .collect();
    assert!(
        unknown.is_empty(),
        "named in a guide and nowhere in the code: {unknown:#?}"
    );
}

#[test]
fn names_are_whole() {
    let text = "`MACBOX_ONE=1`, MACBOX_TWO_2; MACBOX_PART_*, NOT_MACBOX_THREE $MACBOX_FOUR";
    assert_eq!(
        names(text),
        BTreeSet::from(["MACBOX_ONE", "MACBOX_TWO_2", "MACBOX_FOUR"])
    );
}
