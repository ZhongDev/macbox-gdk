//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`MACBOX_CONFIG`, else `./macbox.toml`), then the default.
//! See `macbox.example.toml` at the repository root.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of a console title.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The user's copy of AMD FidelityFX for PC (the folder with its
    /// upscaler DLL), which replaces a title's console build.
    pub fidelityfx_dir: Option<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
    /// Where data lived before `MACBOX_DEFAULT_DATA_DIR` chose `data_dir`
    /// (`%LOCALAPPDATA%/macbox/data`): set only when that default chose it.
    /// [`Config::adopt_earlier_data`] copies it over once.
    pub earlier_data_dir: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
    fidelityfx_dir: Option<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = explicit_config_path(|k| std::env::var_os(k));
        let path = explicit
            .clone()
            .unwrap_or_else(|| PathBuf::from("macbox.toml"));
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "MACBOX_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        Self::resolve(parsed.paths, source, |k| std::env::var_os(k))
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env("MACBOX_TEST_TITLES") {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.test_titles,
        };
        let cache_dir = env_path("MACBOX_CACHE_DIR")
            .or(file.cache_dir)
            .map_or_else(|| default_dir("cache"), Ok)?;
        // `MACBOX_DEFAULT_DATA_DIR` (set by tools/macos/run.sh) comes after
        // both the environment and the config file, so it only replaces the
        // built-in default.
        let mut earlier_data_dir = None;
        let data_dir = match env_path("MACBOX_DATA_DIR").or(file.data_dir) {
            Some(dir) => dir,
            None => match env_path("MACBOX_DEFAULT_DATA_DIR") {
                Some(dir) => {
                    earlier_data_dir = default_dir("data").ok();
                    dir
                }
                None => default_dir("data")?,
            },
        };
        Ok(Config {
            game_dir: env_path("MACBOX_GAME_DIR").or(file.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            fidelityfx_dir: env_path("MACBOX_FIDELITYFX_DIR").or(file.fidelityfx_dir),
            source,
            earlier_data_dir,
        })
    }

    /// When `data_dir` is `MACBOX_DEFAULT_DATA_DIR`'s and does not exist
    /// yet (or is empty), copies what the earlier default held into it, so
    /// saves and storage are not left behind. The earlier folder is never
    /// changed. The copy goes to a sibling folder first and is renamed into
    /// place, so an interrupted copy is redone on the next run instead of
    /// leaving a partial folder that would stop it. Returns the folder
    /// copied from, if any. A failed copy is an error: a title must not
    /// start on an empty folder while its data sits in the other one.
    pub fn adopt_earlier_data(&self) -> Result<Option<PathBuf>> {
        let Some(earlier) = &self.earlier_data_dir else {
            return Ok(None);
        };
        if !has_entries(earlier) || has_entries(&self.data_dir) || *earlier == self.data_dir {
            return Ok(None);
        }
        ensure_outside_repo(&self.data_dir)?;
        let mut name = self.data_dir.file_name().unwrap_or_default().to_os_string();
        name.push(".partial");
        let partial = self.data_dir.with_file_name(name);
        let copy = || -> Result<()> {
            if partial.exists() {
                std::fs::remove_dir_all(&partial)?;
            }
            copy_tree(earlier, &partial)?;
            if self.data_dir.exists() {
                // Empty (checked above); rename does not replace a folder.
                std::fs::remove_dir(&self.data_dir)?;
            }
            std::fs::rename(&partial, &self.data_dir)?;
            Ok(())
        };
        copy().with_context(|| {
            format!(
                "copying earlier data from {} to {} (set MACBOX_DATA_DIR to either to choose one)",
                earlier.display(),
                self.data_dir.display()
            )
        })?;
        Ok(Some(earlier.clone()))
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

/// The config file explicitly named by the environment, if any. An empty
/// `MACBOX_CONFIG` means unset, like the other path variables.
fn explicit_config_path(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    env("MACBOX_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// Whether `dir` is a folder with anything in it.
fn has_entries(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_some())
}

/// Copies the folder `from` to `to` (which must not exist), keeping each
/// file's modification time: save containers report theirs to the title.
/// Hard-linked files become separate copies.
fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to.parent().unwrap_or(Path::new(".")))?;
    std::fs::create_dir(to).with_context(|| format!("creating {}", to.display()))?;
    for entry in std::fs::read_dir(from)? {
        let src = entry?.path();
        let dst = to.join(src.file_name().unwrap_or_default());
        let meta = std::fs::metadata(&src)?;
        if meta.is_dir() {
            copy_tree(&src, &dst)?;
        } else {
            std::fs::copy(&src, &dst).with_context(|| format!("copying {}", src.display()))?;
            if let Ok(modified) = meta.modified() {
                std::fs::File::options()
                    .write(true)
                    .open(&dst)?
                    .set_modified(modified)?;
            }
        }
    }
    Ok(())
}

/// `%LOCALAPPDATA%/macbox/<name>` (elsewhere the XDG or home cache).
fn default_dir(name: &str) -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .context("cannot determine a user directory; set MACBOX_CACHE_DIR and MACBOX_DATA_DIR")?;
    Ok(base.join("macbox").join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn environment_overrides_file() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "MACBOX_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "MACBOX_GAME_DIR").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| (k == "MACBOX_TEST_TITLES").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FilePaths::default();
        let env = |k: &str| (k == "MACBOX_TEST_TITLES").then(|| value.clone());
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn empty_config_env_is_ignored() {
        let empty = |k: &str| (k == "MACBOX_CONFIG").then(OsString::new);
        assert_eq!(explicit_config_path(empty), None);
        let set = |k: &str| (k == "MACBOX_CONFIG").then(|| OsString::from("custom.toml"));
        assert_eq!(
            explicit_config_path(set),
            Some(PathBuf::from("custom.toml"))
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../macbox.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    /// `MACBOX_DEFAULT_DATA_DIR` comes after the environment and the
    /// config file, and only it sets where earlier data lived.
    #[test]
    fn the_default_data_dir_comes_last() {
        let env = |k: &str| match k {
            "MACBOX_DEFAULT_DATA_DIR" => Some(OsString::from("run-default")),
            _ => None,
        };
        let cfg = Config::resolve(FilePaths::default(), None, env).unwrap();
        assert_eq!(cfg.data_dir, PathBuf::from("run-default"));
        assert_eq!(cfg.earlier_data_dir, default_dir("data").ok());
        assert!(cfg.earlier_data_dir.is_some());

        let file = FilePaths {
            data_dir: Some("from-file".into()),
            ..Default::default()
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.data_dir, PathBuf::from("from-file"));
        assert_eq!(cfg.earlier_data_dir, None);

        let both = |k: &str| match k {
            "MACBOX_DATA_DIR" => Some(OsString::from("from-env")),
            _ => env(k),
        };
        let cfg = Config::resolve(FilePaths::default(), None, both).unwrap();
        assert_eq!(cfg.data_dir, PathBuf::from("from-env"));
        assert_eq!(cfg.earlier_data_dir, None);

        // Empty is unset: the built-in default, as before.
        let empty = |k: &str| (k == "MACBOX_DEFAULT_DATA_DIR").then(OsString::new);
        let cfg = Config::resolve(FilePaths::default(), None, empty).unwrap();
        assert_eq!(cfg.data_dir, default_dir("data").unwrap());
        assert_eq!(cfg.earlier_data_dir, None);
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// The earlier folder is copied once, file times kept, and left as it
    /// was; a later run neither copies again nor overwrites a change.
    #[test]
    fn earlier_data_is_copied_once_and_kept() {
        let root = tempfile::tempdir().unwrap();
        let earlier = root.path().join("old/macbox/data");
        let save = Path::new("0000ABCD/saves/slot/manifest");
        write(&earlier.join(save), "first");
        write(&earlier.join("0000ABCD/storage/settings"), "s");
        let old_time =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
        std::fs::File::options()
            .write(true)
            .open(earlier.join(save))
            .unwrap()
            .set_modified(old_time)
            .unwrap();
        let cfg = Config {
            data_dir: root.path().join("new/macbox-gdk/data"),
            earlier_data_dir: Some(earlier.clone()),
            ..Default::default()
        };

        assert_eq!(cfg.adopt_earlier_data().unwrap(), Some(earlier.clone()));
        let copied = cfg.data_dir.join(save);
        assert_eq!(std::fs::read_to_string(&copied).unwrap(), "first");
        assert_eq!(
            std::fs::read_to_string(cfg.data_dir.join("0000ABCD/storage/settings")).unwrap(),
            "s"
        );
        assert_eq!(
            std::fs::metadata(&copied).unwrap().modified().unwrap(),
            old_time
        );
        assert_eq!(
            std::fs::read_to_string(earlier.join(save)).unwrap(),
            "first",
            "the earlier copy stays"
        );
        assert!(!root.path().join("new/macbox-gdk/data.partial").exists());

        std::fs::write(&copied, "changed").unwrap();
        assert_eq!(cfg.adopt_earlier_data().unwrap(), None);
        assert_eq!(std::fs::read_to_string(&copied).unwrap(), "changed");
    }

    /// A leftover partial copy is redone, an empty new folder is filled,
    /// and nothing happens without earlier data or without the default.
    #[test]
    fn earlier_data_copy_redoes_a_partial_copy() {
        let root = tempfile::tempdir().unwrap();
        let earlier = root.path().join("old");
        let data_dir = root.path().join("new/data");
        let cfg = Config {
            data_dir: data_dir.clone(),
            earlier_data_dir: Some(earlier.clone()),
            ..Default::default()
        };
        assert_eq!(cfg.adopt_earlier_data().unwrap(), None, "nothing earlier");
        assert!(!data_dir.exists());

        write(&earlier.join("a/b"), "b");
        write(&root.path().join("new/data.partial/stale"), "x");
        std::fs::create_dir_all(&data_dir).unwrap();
        assert_eq!(cfg.adopt_earlier_data().unwrap(), Some(earlier.clone()));
        assert_eq!(std::fs::read_to_string(data_dir.join("a/b")).unwrap(), "b");
        assert!(!data_dir.join("stale").exists());

        let not_default = Config {
            earlier_data_dir: None,
            data_dir: root.path().join("other"),
            ..Default::default()
        };
        assert_eq!(not_default.adopt_earlier_data().unwrap(), None);
        assert!(!root.path().join("other").exists());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }
}
