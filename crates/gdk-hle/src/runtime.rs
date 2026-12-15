//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The manifest spells the id in a way that was read as 0 until we
    /// learned it, so the title's data may be under that ([`Title::folder`]).
    pub read_as_zero: bool,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// The languages the manifest declares (`Resources`), in its order.
    pub languages: Vec<String>,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let elements = elements(text);
        let get = |path: &str| {
            elements
                .iter()
                .find(|e| e.path == path)
                .map(|e| e.text.as_str())
        };
        let id = get("Game/TitleId").unwrap_or_default();
        let bare = u32::from_str_radix(id, 16).ok();
        let id = bare.or_else(|| spelled_hex(id)).unwrap_or(0);
        let storage_mb: Option<u64> =
            get("Game/PersistentLocalStorage/SizeMB").and_then(|v| v.parse().ok());
        Title {
            id,
            read_as_zero: id != 0 && bare.is_none(),
            store_id: get("Game/StoreId").unwrap_or_default().to_owned(),
            languages: elements
                .iter()
                .filter(|e| e.path == "Game/Resources/Resource")
                .filter_map(|e| attribute(e.tag, "Language"))
                .map(|language| language.trim().to_owned())
                .filter(|language| !language.is_empty())
                .collect(),
            storage: PathBuf::new(),
            // Too many bytes to count are as many whole MB as can be.
            storage_bytes: storage_mb.unwrap_or(0).min(u64::MAX >> 20) << 20,
        }
    }

    /// The folder in the data directory `data` for what the title keeps
    /// (storage, saves, temporary files): its id in hex. A title whose id
    /// was read as 0 before kept its data under `00000000`, maybe beside
    /// other such titles', so nothing says what there is whose. While that
    /// folder holds storage or saves and the title's own holds none, all is
    /// as before: nothing is moved, copied or removed, and the title's id
    /// stays 0. A title makes the name its saves are under (the service
    /// configuration id) and maybe file names from its id, so with another
    /// id it would not find them in the same folder.
    pub fn folder(&mut self, data: &Path) -> String {
        let own = format!("{:08X}", self.id);
        if !self.read_as_zero {
            return own;
        }
        let holds = |folder: &str| {
            ["storage", "saves"]
                .iter()
                .any(|part| holds_anything(&data.join(folder).join(part)))
        };
        let shared = format!("{:08X}", 0);
        if !holds(&shared) {
            return own;
        }
        let (zero, named) = (data.join(&shared), data.join(&own));
        if holds(&own) {
            tracing::warn!(
                used = %named.display(),
                other = %zero.display(),
                "this title's id was read as 0 before; both folders hold data, and the one with the title's id is used (saves missing here may be in the other)"
            );
            return own;
        }
        tracing::warn!(
            used = %zero.display(),
            "this title's id was read as 0 before, and there is data under that: the title goes on with it and with id 0, so that it finds its saves"
        );
        self.id = 0;
        shared
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }
}

/// A hex number as manifests also spell it: `0x` in front, or with spaces.
fn spelled_hex(text: &str) -> Option<u32> {
    let digits: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let digits = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
        .unwrap_or(&digits);
    u32::from_str_radix(digits, 16).ok()
}

/// Whether the folder `dir` has anything in it but what Finder leaves in
/// folders it showed. One that cannot be read may have.
fn holds_anything(dir: &Path) -> bool {
    match std::fs::read_dir(dir) {
        Ok(mut entries) => {
            entries.any(|entry| entry.map_or(true, |entry| entry.file_name() != ".DS_Store"))
        }
        Err(error) => error.kind() != std::io::ErrorKind::NotFound,
    }
}

/// The trimmed text of one element: comments inside it are skipped, not
/// treated as the end of its value. A manifest generator can write
/// `<TitleId><!-- generated -->639AA8DD</TitleId>`, which must still give
/// the title's id rather than an empty field.
fn field_text(rest: &str) -> String {
    let mut out = String::new();
    let mut rest = rest;
    loop {
        let Some(open) = rest.find('<') else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open]);
        if rest[open..].starts_with("<!--") {
            let Some(end) = rest[open..].find("-->") else {
                break;
            };
            rest = &rest[open + end + 3..];
        } else {
            // A child element, a closing tag or anything else ends the text.
            break;
        }
    }
    out.trim().to_owned()
}

/// An element of an XML text: its path from the root (`Game/TitleId`), what
/// its tag says between the angle brackets, and its trimmed text up to the
/// first child, the predefined entities decoded.
struct Element<'a> {
    path: String,
    tag: &'a str,
    text: String,
}

/// The value of a tag's attribute `name`, as written (a language's name has
/// nothing an entity stands for).
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = tag.split_once(char::is_whitespace)?.1;
    loop {
        let (key, value) = rest.split_once('=')?;
        let value = value.trim_start();
        let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''))?;
        let (value, after) = value[1..].split_once(quote)?;
        if key.trim() == name {
            return Some(value);
        }
        rest = after;
    }
}

/// The elements of an XML text; comments, CDATA sections and declarations
/// are skipped.
fn elements(text: &str) -> Vec<Element<'_>> {
    let mut out = Vec::new();
    let mut path: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|e| e + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|e| e + 3)
        } else {
            tag_end(rest)
        };
        let Some(end) = end else { break };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|n| *n == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let closed = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        path.push(name);
        let body = field_text(rest);
        let body = [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
            .iter()
            .fold(body, |b, (entity, c)| b.replace(entity, c));
        out.push(Element {
            path: path.join("/"),
            tag,
            text: body,
        });
        if closed {
            path.pop();
        }
    }
    out
}

/// Where the tag that starts `text` ends, past its `>`; a `>` in a quoted
/// attribute value is part of the value (XML allows it there unescaped).
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (at, c) in text.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(open), _) if c == open => quote = None,
            (None, '>') => return Some(at + 1),
            _ => {}
        }
    }
    None
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

pub fn set_title(title: Title) {
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

/// Gives the process the console's millisecond timers. Titles pace
/// themselves with short waits (a console title's audio mixer sleeps
/// about 4 ms per 5.3 ms block) and cannot tune the timer on the console;
/// a desktop process waits in 15.6 ms ticks unless it asks for finer ones,
/// and Windows 11 drops that request while the window is hidden unless the
/// process opts out. Process-wide, for the whole run.
#[cfg(windows)]
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    let keep = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    // SAFETY: plain process settings; `keep` outlives the call.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const keep).cast(),
            size_of_val(&keep) as u32,
        );
        timeBeginPeriod(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quoted_angle_bracket_does_not_end_its_tag() {
        let text = "<Game><ShellVisuals DefaultDisplayName=\"A > B\" Description='x>y'/>\
                    <TitleId>639AA8DD</TitleId>\
                    <PersistentLocalStorage><SizeMB>64</SizeMB></PersistentLocalStorage></Game>";
        let t = Title::from_manifest(text);
        assert_eq!((t.id, t.storage_bytes), (0x639A_A8DD, 64 << 20));
    }

    #[test]
    fn reads_title_id_store_id_and_storage_quota() {
        let text = "\u{feff}<?xml version=\"1.0\"?>\n<Game configVersion=\"1\">\
                    <!-- <TitleId>00000000</TitleId> -->\
                    <Identity Name=\"x\"/>\n  <TitleId>639AA8DD</TitleId>\n\
                    <![CDATA[ <TitleId>1</TitleId> ]]>                    <StoreId>9&amp;C</StoreId><Other><SizeMB>7</SizeMB></Other>\
                    <PersistentLocalStorage>\n  <SizeMB>1024</SizeMB> <!-- c -->\n\
                    </PersistentLocalStorage></Game>";
        let t = Title::from_manifest(text);
        assert_eq!((t.id, t.storage_bytes), (0x639A_A8DD, 1024 << 20));
        assert_eq!(t.store_id, "9&C");
        assert_eq!(Title::from_manifest("").storage_bytes, 0);
    }

    #[test]
    fn reads_the_declared_languages_in_order() {
        let text = "<Game><Resource Language=\"xx\"/><Resources>\
            <!-- <Resource Language=\"it-IT\"/> -->\
            <Resource Language=\"en-US\"/><Resource  Note='a=\"b\"' Language = 'fr-FR' />\
            <Resource/><Resource Language=\"\"/><Resource Language=\"de-DE\"></Resource>\
            </Resources></Game>";
        assert_eq!(Title::from_manifest(text).languages, ["en-US", "fr-FR", "de-DE"]);
        assert!(Title::from_manifest("<Game/>").languages.is_empty());
    }

    #[test]
    fn a_title_id_may_have_a_prefix_or_spaces() {
        let title = |id: &str| Title::from_manifest(&format!("<Game><TitleId>{id}</TitleId></Game>"));
        for spelled in ["0x00001234", "0X00001234", "0x0000 1234", "0000 1234"] {
            let t = title(spelled);
            assert_eq!((t.id, t.read_as_zero), (0x1234, true), "{spelled}");
        }
        assert_eq!((title("00001234").id, title("00001234").read_as_zero), (0x1234, false));
        for none in ["", "0x", "not hex", "0x123456789", "0x0"] {
            assert_eq!((title(none).id, title(none).read_as_zero), (0, false), "{none}");
        }
    }

    #[test]
    fn a_storage_quota_too_large_to_count_does_not_wrap() {
        let quota = |mb: u64| {
            let text = format!(
                "<Game><PersistentLocalStorage><SizeMB>{mb}</SizeMB></PersistentLocalStorage></Game>"
            );
            Title::from_manifest(&text).storage_bytes
        };
        assert_eq!(quota(64), 64 << 20);
        assert_eq!(quota((1 << 44) - 1), !0xF_FFFF);
        assert_eq!(quota(1 << 44), !0xF_FFFF);
        assert_eq!(quota((1 << 44) + 1), !0xF_FFFF);
    }

    /// A title whose id was read as 0 still finds its data, and none of it
    /// is touched; one with nothing there gets a folder of its own.
    #[test]
    fn data_kept_under_id_zero_is_still_found() {
        let title = Title {
            id: 0x1234,
            read_as_zero: true,
            ..Title::default()
        };
        // The folder, and the id the title is then given: 0 with the old
        // folder, as the names its saves are under come from it.
        let kept_in = |title: &Title, data: &Path| {
            let mut title = title.clone();
            let folder = title.folder(data);
            assert_eq!(folder, format!("{:08X}", title.id));
            folder
        };
        for part in ["storage", "saves"] {
            let dir = tempfile::tempdir().unwrap();
            let data = dir.path();
            assert_eq!(kept_in(&title, data), "00001234", "nothing anywhere");
            // Every start made these, with nothing in them; Finder adds its own.
            std::fs::create_dir_all(data.join("00000000/storage")).unwrap();
            std::fs::create_dir_all(data.join("00000000/temp/x")).unwrap();
            std::fs::write(data.join("00000000/storage/.DS_Store"), b"").unwrap();
            assert_eq!(kept_in(&title, data), "00001234", "nothing kept");

            let kept = data.join("00000000").join(part).join("a");
            std::fs::create_dir_all(kept.parent().unwrap()).unwrap();
            std::fs::write(&kept, b"kept").unwrap();
            assert_eq!(kept_in(&title, data), "00000000", "{part}");
            // Empty folders of its own do not hide it, at any later start.
            std::fs::create_dir_all(data.join("00001234/storage")).unwrap();
            std::fs::create_dir_all(data.join("00001234/saves")).unwrap();
            assert_eq!(kept_in(&title, data), "00000000", "{part}");
            assert_eq!(std::fs::read(&kept).unwrap(), b"kept");

            // Titles whose id was always read do not look there.
            let always = Title { read_as_zero: false, ..title.clone() };
            assert_eq!(kept_in(&always, data), "00001234");
            // Data in its own folder goes first, and the other stays.
            std::fs::write(data.join("00001234/saves/b"), b"own").unwrap();
            assert_eq!(kept_in(&title, data), "00001234");
            assert_eq!(std::fs::read(&kept).unwrap(), b"kept");
        }
    }

    #[test]
    fn inline_comments_do_not_truncate_a_field() {
        let text = "<Game>\
            <TitleId><!-- generated -->639AA8DD</TitleId>\
            <StoreId>9&amp;<!-- keep -->C</StoreId>\
            <PersistentLocalStorage><SizeMB><!-- n -->1024</SizeMB></PersistentLocalStorage>\
            </Game>";
        let t = Title::from_manifest(text);
        assert_eq!(t.id, 0x639A_A8DD);
        assert_eq!(t.store_id, "9&C");
        assert_eq!(t.storage_bytes, 1024 << 20);
    }
}
