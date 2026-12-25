//! Virtual drives over host folders: on the console, title storage is a
//! drive of its own, and titles build paths on that assumption.
//!
//! The title imports that take a path are bound here (of those that are
//! not, [`note_unwrapped`] tells). A path on a virtual
//! drive (`X:\..`, `X:/..`, `X:`, `\\?\X:\..`) is rewritten to the host
//! folder behind it and handed to the host's own function; any other path
//! goes to the host unchanged. A rewritten narrow path goes to the host's
//! wide twin, so host folders outside the ANSI code page work; never to our
//! wide wrapper, which would rewrite the host path a second time when its
//! drive letter is mounted too. Letters are chosen among those the host
//! does not use, so no host drive is hidden.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar, WideCharToMultiByte};
use windows_sys::Win32::Storage::FileSystem::{GetLogicalDrives, WIN32_FIND_DATAA, WIN32_FIND_DATAW};

use crate::{HleExport, HleModule, hle_export};

/// The host's own function: what the import would have been bound to.
macro_rules! host {
    ($dll:literal, $name:literal: $ty:ty) => {{
        static ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let address = *ADDRESS.get_or_init(|| {
            crate::host::function($dll, $name)
                .unwrap_or_else(|| panic!("the host lacks {}!{}", $dll, $name))
        });
        // SAFETY: the host exports this function with this signature.
        unsafe { std::mem::transmute::<usize, $ty>(address) }
    }};
}
pub(crate) use host;

/// Mounted drives: upper-case letter and host root (UTF-16, no trailing
/// separator, no NUL).
static DRIVES: Mutex<Vec<(u16, Vec<u16>)>> = Mutex::new(Vec::new());

fn drives() -> MutexGuard<'static, Vec<(u16, Vec<u16>)>> {
    DRIVES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Gives the host folder `root` a drive letter (the same one if it already
/// has one): the highest letter neither the host nor another mount uses.
pub fn mount(root: &Path) -> Option<char> {
    let wide = root_wide(root);
    let mut drives = drives();
    if let Some(&(letter, _)) = drives.iter().find(|(_, r)| *r == wide) {
        return char::from_u32(letter.into());
    }
    // SAFETY: no arguments.
    let host = unsafe { GetLogicalDrives() };
    let letter = (b'D'..=b'Z').rev().find(|&l| {
        host >> (l - b'A') & 1 == 0 && !drives.iter().any(|(m, _)| *m == u16::from(l))
    })?;
    tracing::info!(drive = %char::from(letter), root = %root.display(), "virtual drive");
    drives.push((letter.into(), wide));
    Some(letter.into())
}

/// Gives the host folder `root` a drive letter the console fixes (titles
/// open their package as `G:\..` and temporary files as `T:\..`). A host
/// drive of that letter is hidden from the title.
pub fn mount_at(letter: char, root: &Path) {
    let letter = letter.to_ascii_uppercase();
    let Some(index) = u32::from(letter)
        .checked_sub(u32::from('A'))
        .filter(|i| *i < 26)
    else {
        return;
    };
    // SAFETY: no arguments.
    let hides_host_drive = unsafe { GetLogicalDrives() } >> index & 1 != 0;
    tracing::info!(drive = %letter, root = %root.display(), hides_host_drive, "virtual drive");
    let mut drives = drives();
    drives.retain(|(l, _)| u32::from(*l) != u32::from(letter));
    drives.push((letter as u16, root_wide(root)));
}

/// `root` as UTF-16, absolute, without trailing separators (a drive root
/// keeps its own). An empty root is the current directory, as it is to a
/// path joined to it: it is the title's folder when the title is run by its
/// file name alone (`macbox run title.exe`).
fn root_wide(root: &Path) -> Vec<u16> {
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    let mut wide: Vec<u16> = root.as_os_str().encode_wide().collect();
    while wide.len() > 3 && wide.last().is_some_and(|c| SEPARATORS.contains(c)) {
        wide.pop();
    }
    wide
}

const SEPARATORS: [u16; 2] = [b'\\' as u16, b'/' as u16];
const VERBATIM: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];

/// Host paths from this length on take the `\\?\` form, which lifts the
/// host's MAX_PATH limit (248 characters for a directory, 260 for a file).
const LONG: usize = 248;

/// `root` and the title's `tail` as a `\\?\` path. That form turns off the
/// host's own clean-up, so `/` becomes `\` and `.` and `..` are resolved
/// here (`..` stops at the root).
fn verbatim(root: &[u16], tail: &[u16]) -> Vec<u16> {
    let backslash = u16::from(b'\\');
    let mut out = if root.starts_with(&VERBATIM) {
        root.to_vec()
    } else if let Some(unc) = root.strip_prefix(&[backslash; 2][..]) {
        let mut out = VERBATIM.to_vec();
        out.extend("UNC\\".encode_utf16());
        out.extend_from_slice(unc);
        out
    } else {
        [&VERBATIM[..], root].concat()
    };
    while out.last() == Some(&backslash) {
        out.pop();
    }
    out.extend(resolved(tail).0);
    out
}

/// The title's `tail` as `\part\part` with `.` and `..` resolved, `..`
/// stopping at the root (nothing when the root is all that is left), and
/// whether a `..` had to stop there.
fn resolved(tail: &[u16]) -> (Vec<u16>, bool) {
    let dot = u16::from(b'.');
    let mut climbs = false;
    let mut parts: Vec<&[u16]> = Vec::new();
    for part in tail.split(|c| SEPARATORS.contains(c)) {
        match part {
            [] => {}
            [d] if *d == dot => {}
            [d, e] if [*d, *e] == [dot; 2] => climbs |= parts.pop().is_none(),
            _ => parts.push(part),
        }
    }
    let mut out = Vec::with_capacity(tail.len() + 1);
    for part in parts {
        out.push(b'\\'.into());
        out.extend_from_slice(part);
    }
    (out, climbs)
}

/// The tail of a title path whose `..` goes past its drive's root, resolved
/// here: on the console the root's parent is the root, but the host, given
/// the joined path, would go on into the folders above ours. `None` for any
/// other path, which stays on its drive and goes on as the title wrote it:
/// the host resolves its `..`, except in the `\\?\` form, which is literal.
fn kept_on_drive(tail: &[u16]) -> Option<Vec<u16>> {
    let (mut out, climbs) = resolved(tail);
    if !climbs {
        return None;
    }
    // A folder asked for as one stays one; the root is `X:\`.
    if out.is_empty() || tail.last().is_some_and(|c| SEPARATORS.contains(c)) {
        out.push(b'\\'.into());
    }
    Some(out)
}

/// `MACBOX_DRIVE_DOTDOT=0`: `..` past a virtual drive's root reaches the
/// host folders above it, as before.
fn dotdot_stops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_DRIVE_DOTDOT").map_or(true, |v| v.trim() != "0"))
}

/// The host path, NUL-terminated, for `path` (without its NUL) if it is on
/// a virtual drive.
pub(crate) fn translate(path: &[u16]) -> Option<Vec<u16>> {
    let (prefix, rest) = match path.strip_prefix(&VERBATIM[..]) {
        Some(rest) => (&VERBATIM[..], rest),
        None => (&[][..], path),
    };
    let &[letter, colon, ..] = rest else {
        return None;
    };
    if colon != u16::from(b':') {
        return None;
    }
    let letter = u8::try_from(letter).ok().filter(u8::is_ascii_alphabetic)?;
    let letter = u16::from(letter.to_ascii_uppercase());
    let drives = drives();
    let (_, root) = drives.iter().find(|(l, _)| *l == letter)?;
    let tail = &rest[2..];
    let kept = dotdot_stops().then(|| kept_on_drive(tail)).flatten();
    if kept.is_some() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                path = %String::from_utf16_lossy(path),
                "a title path goes past its drive's root, where `..` stops (MACBOX_DRIVE_DOTDOT=0: it does not)"
            );
        });
    }
    let tail = kept.as_deref().unwrap_or(tail);
    if prefix.is_empty() && root.len() + tail.len() >= LONG {
        let mut out = verbatim(root, tail);
        out.push(0);
        return Some(out);
    }
    let mut out = prefix.to_vec();
    out.extend_from_slice(root);
    // `X:` and `X:name` are relative to the root.
    if !tail.first().is_some_and(|c| SEPARATORS.contains(c)) {
        out.push(b'\\'.into());
    }
    let verbatim = !prefix.is_empty();
    out.extend(tail.iter().map(|&c| {
        if verbatim && c == u16::from(b'/') {
            b'\\'.into()
        } else {
            c
        }
    }));
    out.push(0);
    Some(out)
}

/// A title's wide path: the host path when it is on a virtual drive, else
/// the title's own pointer.
struct Wide(*const u16, Option<Vec<u16>>);

impl Wide {
    fn ptr(&self) -> *const u16 {
        self.1.as_ref().map_or(self.0, |p| p.as_ptr())
    }
}

fn wide(path: *const u16) -> Wide {
    if path.is_null() {
        return Wide(path, None);
    }
    // SAFETY: the title passes a NUL-terminated path.
    let path_slice = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        std::slice::from_raw_parts(path, len)
    };
    let host = translate(path_slice);
    trace(path_slice, host.as_deref());
    Wide(path, host)
}

/// Every title path at debug level, with the host path if rewritten.
fn trace(path: &[u16], host: Option<&[u16]>) {
    tracing::debug!(
        path = %String::from_utf16_lossy(path),
        host = host.map(|h| String::from_utf16_lossy(&h[..h.len() - 1])),
        "title path"
    );
}

/// A narrow path (ANSI code page, as the host decodes it) on a virtual
/// drive, as a wide host path.
fn narrow(path: *const c_char) -> Option<Vec<u16>> {
    if path.is_null() {
        return None;
    }
    // SAFETY: the title passes a NUL-terminated path.
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    // The drive part is ASCII in every code page; decode only candidates.
    match bytes.strip_prefix(br"\\?\").unwrap_or(bytes) {
        [letter, b':', ..] if letter.is_ascii_alphabetic() => {}
        _ => {
            tracing::debug!(path = %String::from_utf8_lossy(bytes), "title path");
            return None;
        }
    }
    let wide = decode(bytes)?;
    let host = translate(&wide);
    trace(&wide, host.as_deref());
    host
}

/// Narrow text (ANSI code page) as UTF-16.
fn decode(bytes: &[u8]) -> Option<Vec<u16>> {
    let len = i32::try_from(bytes.len()).ok()?;
    // SAFETY: sizing call, then a call with room for `n` units.
    unsafe {
        let n = MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, std::ptr::null_mut(), 0);
        let mut wide = vec![0u16; usize::try_from(n).ok()?];
        MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), n);
        Some(wide)
    }
}

/// Both narrow paths as wide host paths, if either is on a virtual drive.
fn narrow_pair(from: *const c_char, to: *const c_char) -> Option<[Vec<u16>; 2]> {
    let hosts = [narrow(from), narrow(to)];
    if hosts.iter().all(Option::is_none) || from.is_null() || to.is_null() {
        return None;
    }
    let [from_host, to_host] = hosts;
    let plain = |path| {
        // SAFETY: the title passes a NUL-terminated path; checked non-null.
        decode(unsafe { CStr::from_ptr(path) }.to_bytes_with_nul())
    };
    Some([from_host.or_else(|| plain(from))?, to_host.or_else(|| plain(to))?])
}

/// An ASCII mode string (`"rb"`, `"w, ccs=UTF-8"`) for a wide CRT call.
fn widen(mode: *const c_char) -> Vec<u16> {
    if mode.is_null() {
        return vec![0];
    }
    // SAFETY: a NUL-terminated mode string.
    let bytes = unsafe { CStr::from_ptr(mode) }.to_bytes();
    bytes.iter().map(|&b| u16::from(b)).chain([0]).collect()
}

type Handle = *mut c_void;
type File = *mut c_void;

/// Wrappers of host functions that take one path, first.
macro_rules! path_first {
    ($($abi:literal $dll:literal {
        $(wide $wide:ident $wide_name:literal ($($w:ident: $wt:ty),*) -> $wr:ty;)*
        $(narrow $narrow:ident $narrow_name:literal, $twin:literal ($($n:ident: $nt:ty),*) -> $nr:ty;)*
    })*) => {$(
        $(pub extern $abi fn $wide(path: *const u16, $($w: $wt),*) -> $wr {
            let p = wide(path);
            host!($dll, $wide_name: extern $abi fn(*const u16, $($wt),*) -> $wr)(p.ptr(), $($w),*)
        })*
        $(pub extern $abi fn $narrow(path: *const c_char, $($n: $nt),*) -> $nr {
            match narrow(path) {
                Some(p) => host!($dll, $twin: extern $abi fn(*const u16, $($nt),*) -> $nr)(p.as_ptr(), $($n),*),
                None => host!($dll, $narrow_name: extern $abi fn(*const c_char, $($nt),*) -> $nr)(path, $($n),*),
            }
        })*
    )*};
}

path_first! {
    "system" "kernel32.dll" {
        wide SetCurrentDirectoryW "SetCurrentDirectoryW" () -> i32;
        narrow CreateDirectoryA "CreateDirectoryA", "CreateDirectoryW" (security: *const c_void) -> i32;
        narrow RemoveDirectoryA "RemoveDirectoryA", "RemoveDirectoryW" () -> i32;
        narrow SetFileAttributesA "SetFileAttributesA", "SetFileAttributesW" (attributes: u32) -> i32;
        narrow GetFileAttributesExA "GetFileAttributesExA", "GetFileAttributesExW" (level: i32, info: *mut c_void) -> i32;
    }
    "C" "ucrtbase.dll" {
        wide _wremove "_wremove" () -> i32;
        wide _wunlink "_wunlink" () -> i32;
        wide _wmkdir "_wmkdir" () -> i32;
        wide _wrmdir "_wrmdir" () -> i32;
        wide _wchdir "_wchdir" () -> i32;
        wide _waccess "_waccess" (mode: i32) -> i32;
        wide _waccess_s "_waccess_s" (mode: i32) -> i32;
        wide _wstat64i32 "_wstat64i32" (stat: *mut c_void) -> i32;
        wide _wfindfirst64 "_wfindfirst64" (data: *mut c_void) -> isize;
        wide _wfindfirst64i32 "_wfindfirst64i32" (data: *mut c_void) -> isize;
        narrow _unlink "_unlink", "_wunlink" () -> i32;
        narrow _mkdir "_mkdir", "_wmkdir" () -> i32;
        narrow _rmdir "_rmdir", "_wrmdir" () -> i32;
        narrow _chdir "_chdir", "_wchdir" () -> i32;
        narrow _access "_access", "_waccess" (mode: i32) -> i32;
        narrow _access_s "_access_s", "_waccess_s" (mode: i32) -> i32;
        narrow _stat64 "_stat64", "_wstat64" (stat: *mut c_void) -> i32;
        narrow _chmod "_chmod", "_wchmod" (mode: i32) -> i32;
        narrow _utime64 "_utime64", "_wutime64" (times: *mut c_void) -> i32;
    }
}

/// Path functions of the host that are left as they are, rare in titles.
const UNWRAPPED: &[&str] = &[
    "CopyFileExA", "CreateHardLinkA", "CreateHardLinkW", "CreateSymbolicLinkA", "CreateSymbolicLinkW",
    "FindFirstFileExA", "GetCompressedFileSizeA", "GetCompressedFileSizeW", "GetDiskFreeSpaceA",
    "GetDiskFreeSpaceExA", "GetDriveTypeA", "GetDriveTypeW", "GetLongPathNameA", "GetLongPathNameW",
    "GetShortPathNameA", "GetShortPathNameW", "GetTempFileNameA", "GetTempFileNameW",
    "GetVolumeInformationA", "GetVolumeInformationW", "MoveFileWithProgressA", "MoveFileWithProgressW",
    "ReplaceFileA", "SearchPathA", "SearchPathW", "_creat", "_wcreat", "freopen", "freopen_s",
    "_wfreopen", "_wfreopen_s", "_findfirst32", "_findfirst64", "_findfirst64i32", "_wfindfirst32",
    "_sopen", "_wsopen", "_sopen_dispatch", "_wsopen_dispatch", "_stat32", "_wstat32", "_stat32i64",
    "_wstat32i64", "_utime32", "_wutime32",
];

/// Says so when a title is bound to a host function that knows no virtual
/// drive.
pub(crate) fn note_unwrapped(name: &str) {
    if UNWRAPPED.contains(&name) {
        tracing::warn!(name, "the title imports a path function that does not see the virtual drives");
    }
}

// kernel32 and its file API sets.

pub extern "system" fn CreateFileW(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "CreateFileW": extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
        p.ptr(),
        access,
        share,
        security,
        disposition,
        flags,
        template,
    )
}

pub extern "system" fn CreateFileA(
    path: *const c_char,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "CreateFileW": extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                p.as_ptr(),
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
        None => {
            host!("kernel32.dll", "CreateFileA": extern "system" fn(*const c_char, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                path,
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
    }
}

/// Used by Bink.
pub extern "system" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    params: *const c_void,
) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "CreateFile2": extern "system" fn(*const u16, u32, u32, u32, *const c_void) -> Handle)(
        p.ptr(),
        access,
        share,
        disposition,
        params,
    )
}

pub extern "system" fn DeleteFileA(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "DeleteFileW": extern "system" fn(*const u16) -> i32)(p.as_ptr())
        }
        None => {
            host!("kernel32.dll", "DeleteFileA": extern "system" fn(*const c_char) -> i32)(path)
        }
    }
}

pub extern "system" fn DeleteFileW(path: *const u16) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "DeleteFileW": extern "system" fn(*const u16) -> i32)(p.ptr())
}

pub extern "system" fn RemoveDirectoryW(path: *const u16) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "RemoveDirectoryW": extern "system" fn(*const u16) -> i32)(p.ptr())
}

pub extern "system" fn SetFileAttributesW(path: *const u16, attributes: u32) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "SetFileAttributesW": extern "system" fn(*const u16, u32) -> i32)(
        p.ptr(),
        attributes,
    )
}

pub extern "system" fn GetFileAttributesA(path: *const c_char) -> u32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "GetFileAttributesW": extern "system" fn(*const u16) -> u32)(
                p.as_ptr(),
            )
        }
        None => {
            host!("kernel32.dll", "GetFileAttributesA": extern "system" fn(*const c_char) -> u32)(
                path,
            )
        }
    }
}

pub extern "system" fn CreateDirectoryW(path: *const u16, security: *const c_void) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "CreateDirectoryW": extern "system" fn(*const u16, *const c_void) -> i32)(
        p.ptr(),
        security,
    )
}

pub extern "system" fn GetFileAttributesExW(
    path: *const u16,
    level: i32,
    info: *mut c_void,
) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "GetFileAttributesExW": extern "system" fn(*const u16, i32, *mut c_void) -> i32)(
        p.ptr(),
        level,
        info,
    )
}

pub extern "system" fn GetFileAttributesW(path: *const u16) -> u32 {
    let p = wide(path);
    host!("kernel32.dll", "GetFileAttributesW": extern "system" fn(*const u16) -> u32)(p.ptr())
}

pub extern "system" fn GetDiskFreeSpaceExW(
    path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "GetDiskFreeSpaceExW": extern "system" fn(*const u16, *mut u64, *mut u64, *mut u64) -> i32)(
        p.ptr(),
        available,
        total,
        free,
    )
}

/// Wants a volume root: a virtual drive answers for the host volume its
/// folder is on.
pub extern "system" fn GetDiskFreeSpaceW(
    root: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    clusters: *mut u32,
) -> i32 {
    let mut p = wide(root);
    if let Some(host) = &mut p.1
        && let [letter, colon, sep, ..] = host[..]
        && colon == u16::from(b':')
        && SEPARATORS.contains(&sep)
    {
        *host = vec![letter, colon, sep, 0];
    }
    host!("kernel32.dll", "GetDiskFreeSpaceW": extern "system" fn(*const u16, *mut u32, *mut u32, *mut u32, *mut u32) -> i32)(
        p.ptr(),
        sectors_per_cluster,
        bytes_per_sector,
        free_clusters,
        clusters,
    )
}

pub extern "system" fn FindFirstFileW(path: *const u16, data: *mut c_void) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "FindFirstFileW": extern "system" fn(*const u16, *mut c_void) -> Handle)(
        p.ptr(),
        data,
    )
}

pub extern "system" fn FindFirstFileExW(
    path: *const u16,
    level: i32,
    data: *mut c_void,
    search: i32,
    filter: *mut c_void,
    flags: u32,
) -> Handle {
    let p = wide(path);
    host!("kernel32.dll", "FindFirstFileExW": extern "system" fn(*const u16, i32, *mut c_void, i32, *mut c_void, u32) -> Handle)(
        p.ptr(),
        level,
        data,
        search,
        filter,
        flags,
    )
}

pub extern "system" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("kernel32.dll", "MoveFileExW": extern "system" fn(*const u16, *const u16, u32) -> i32)(
        from.ptr(),
        to.ptr(),
        flags,
    )
}

pub extern "system" fn MoveFileExA(from: *const c_char, to: *const c_char, flags: u32) -> i32 {
    match narrow_pair(from, to) {
        Some([from, to]) => {
            host!("kernel32.dll", "MoveFileExW": extern "system" fn(*const u16, *const u16, u32) -> i32)(
                from.as_ptr(),
                to.as_ptr(),
                flags,
            )
        }
        None => {
            host!("kernel32.dll", "MoveFileExA": extern "system" fn(*const c_char, *const c_char, u32) -> i32)(
                from, to, flags,
            )
        }
    }
}

/// `MOVEFILE_COPY_ALLOWED`: what `MoveFile` passes to `MoveFileEx`.
const COPY_ALLOWED: u32 = 2;

pub extern "system" fn MoveFileW(from: *const u16, to: *const u16) -> i32 {
    MoveFileExW(from, to, COPY_ALLOWED)
}

pub extern "system" fn MoveFileA(from: *const c_char, to: *const c_char) -> i32 {
    MoveFileExA(from, to, COPY_ALLOWED)
}

pub extern "system" fn CopyFileW(from: *const u16, to: *const u16, keep: i32) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("kernel32.dll", "CopyFileW": extern "system" fn(*const u16, *const u16, i32) -> i32)(
        from.ptr(),
        to.ptr(),
        keep,
    )
}

pub extern "system" fn CopyFileA(from: *const c_char, to: *const c_char, keep: i32) -> i32 {
    match narrow_pair(from, to) {
        Some([from, to]) => {
            host!("kernel32.dll", "CopyFileW": extern "system" fn(*const u16, *const u16, i32) -> i32)(
                from.as_ptr(),
                to.as_ptr(),
                keep,
            )
        }
        None => {
            host!("kernel32.dll", "CopyFileA": extern "system" fn(*const c_char, *const c_char, i32) -> i32)(
                from, to, keep,
            )
        }
    }
}

pub extern "system" fn CopyFileExW(
    from: *const u16,
    to: *const u16,
    progress: *const c_void,
    context: *const c_void,
    cancel: *mut i32,
    flags: u32,
) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("kernel32.dll", "CopyFileExW": extern "system" fn(*const u16, *const u16, *const c_void, *const c_void, *mut i32, u32) -> i32)(
        from.ptr(),
        to.ptr(),
        progress,
        context,
        cancel,
        flags,
    )
}

pub extern "system" fn CopyFile2(from: *const u16, to: *const u16, params: *const c_void) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("kernel32.dll", "CopyFile2": extern "system" fn(*const u16, *const u16, *const c_void) -> i32)(
        from.ptr(),
        to.ptr(),
        params,
    )
}

pub extern "system" fn ReplaceFileW(
    replaced: *const u16,
    replacement: *const u16,
    backup: *const u16,
    flags: u32,
    exclude: *mut c_void,
    reserved: *mut c_void,
) -> i32 {
    let (replaced, replacement, backup) = (wide(replaced), wide(replacement), wide(backup));
    host!("kernel32.dll", "ReplaceFileW": extern "system" fn(*const u16, *const u16, *const u16, u32, *mut c_void, *mut c_void) -> i32)(
        replaced.ptr(),
        replacement.ptr(),
        backup.ptr(),
        flags,
        exclude,
        reserved,
    )
}

/// The wide search's first result as the narrow one's; `FindNextFileA`
/// takes the handle of either.
pub extern "system" fn FindFirstFileA(path: *const c_char, data: *mut WIN32_FIND_DATAA) -> Handle {
    let Some(p) = narrow(path) else {
        return host!("kernel32.dll", "FindFirstFileA": extern "system" fn(*const c_char, *mut WIN32_FIND_DATAA) -> Handle)(
            path, data,
        );
    };
    // SAFETY: plain data, filled in by the search.
    let mut found: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
    let search = host!("kernel32.dll", "FindFirstFileW": extern "system" fn(*const u16, *mut WIN32_FIND_DATAW) -> Handle)(
        p.as_ptr(),
        &mut found,
    );
    if search as isize != -1 {
        // SAFETY: the title passes room for the result.
        let out = unsafe { &mut *data };
        out.dwFileAttributes = found.dwFileAttributes;
        out.ftCreationTime = found.ftCreationTime;
        out.ftLastAccessTime = found.ftLastAccessTime;
        out.ftLastWriteTime = found.ftLastWriteTime;
        out.nFileSizeHigh = found.nFileSizeHigh;
        out.nFileSizeLow = found.nFileSizeLow;
        out.dwReserved0 = found.dwReserved0;
        out.dwReserved1 = found.dwReserved1;
        encode(&found.cFileName, &mut out.cFileName);
        encode(&found.cAlternateFileName, &mut out.cAlternateFileName);
    }
    search
}

/// NUL-terminated UTF-16 as narrow text (ANSI code page); empty if `out` is
/// too small.
fn encode(text: &[u16], out: &mut [i8]) {
    // SAFETY: both buffers with their lengths; the text ends in its NUL.
    let n = unsafe {
        WideCharToMultiByte(
            CP_ACP,
            0,
            text.as_ptr(),
            -1,
            out.as_mut_ptr().cast(),
            out.len() as i32,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    if n == 0 {
        out[0] = 0;
    }
}

pub extern "system" fn SetCurrentDirectoryA(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("kernel32.dll", "SetCurrentDirectoryW": extern "system" fn(*const u16) -> i32)(
                p.as_ptr(),
            )
        }
        None => {
            host!("kernel32.dll", "SetCurrentDirectoryA": extern "system" fn(*const c_char) -> i32)(
                path,
            )
        }
    }
}

// The C runtime (ucrtbase, which the title's CRT imports bind to).

pub extern "C" fn _wfopen(path: *const u16, mode: *const u16) -> File {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(p.ptr(), mode)
}

pub extern "C" fn _wfopen_s(out: *mut File, path: *const u16, mode: *const u16) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
        out,
        p.ptr(),
        mode,
    )
}

pub extern "C" fn _wfsopen(path: *const u16, mode: *const u16, share: i32) -> File {
    let p = wide(path);
    host!("ucrtbase.dll", "_wfsopen": extern "C" fn(*const u16, *const u16, i32) -> File)(
        p.ptr(),
        mode,
        share,
    )
}

// Kernel reads into title memory. The GPU side leaves blocks of title GPU
// buffers read-only to see the title's next write, and the kernel's writes
// fail there instead of faulting into its handler; a console title's
// synchronous reads read straight into 4 KiB-aligned
// destinations and retry a failed `ReadFile` forever. So the destination
// is opened first.

pub extern "system" fn ReadFile(
    file: *mut c_void,
    buffer: *mut u8,
    len: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError, SetLastError};
    let writing = gdk_gpu::kernel_will_write(buffer as usize, len as usize);
    let done = host!("kernel32.dll", "ReadFile": extern "system" fn(*mut c_void, *mut u8, u32, *mut u32, *mut c_void) -> i32)(
        file, buffer, len, read, overlapped,
    );
    // The title reads the host's last error (ERROR_IO_PENDING for an
    // overlapped read in flight); what runs after the call here must not
    // change it (it was 203, a variable not found, from our own setup).
    // SAFETY: a plain query of the thread's last error.
    let error = unsafe { GetLastError() };
    // An overlapped read can still be writing the destination after the
    // call returns, when the blocks are guarded again, and a kernel write
    // into a guarded block under Wine on Rosetta stops the process for
    // good . With tracking on, the read is waited for before the
    // destination is guarded again; the title still sees the pending
    // result, and its event or completion port is signalled as before.
    if done == 0 && error == ERROR_IO_PENDING && !overlapped.is_null() && gdk_gpu::fault_tracking() {
        let mut n = 0u32;
        host!("kernel32.dll", "GetOverlappedResult": extern "system" fn(*mut c_void, *mut c_void, *mut u32, i32) -> i32)(
            file, overlapped, &mut n, 1,
        );
    }
    drop(writing);
    if done == 0 && error != ERROR_IO_PENDING {
        failed_read(buffer, len, error);
    }
    if super::read_stats::on() {
        super::read_stats::add_handle(file, u64::from(len));
    }
    // SAFETY: sets the thread's last error.
    unsafe { SetLastError(error) };
    done
}

/// A `ReadFile` the host failed (not one still in flight): logged the first
/// few times and then at each power of two, with what the destination's
/// pages are, since the title retries some reads forever and a read that
/// cannot complete otherwise shows only as a load that never ends.
fn failed_read(buffer: *mut u8, len: u32, error: u32) {
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static FAILED: AtomicU64 = AtomicU64::new(0);
    let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 8 && !n.is_power_of_two() {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size; the address is only queried.
    let queried = unsafe { VirtualQuery(buffer as *const _, &mut info, size_of_val(&info)) } != 0;
    tracing::warn!(
        n,
        error,
        buffer = format_args!("{:#x}", buffer as usize),
        len,
        protect = format_args!("{:#x}", if queried { info.Protect } else { 0 }),
        state = format_args!("{:#x}", if queried { info.State } else { 0 }),
        "ReadFile failed (the title retries some reads for good)"
    );
}

/// The host CRT reads large requests straight into the caller's buffer.
pub extern "C" fn fread(buffer: *mut u8, size: usize, count: usize, stream: File) -> usize {
    let _writing = gdk_gpu::kernel_will_write(buffer as usize, size.saturating_mul(count));
    host!("ucrtbase.dll", "fread": extern "C" fn(*mut u8, usize, usize, File) -> usize)(
        buffer, size, count, stream,
    )
}

pub extern "C" fn fopen(path: *const c_char, mode: *const c_char) -> File {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(
            p.as_ptr(),
            widen(mode).as_ptr(),
        ),
        None => {
            host!("ucrtbase.dll", "fopen": extern "C" fn(*const c_char, *const c_char) -> File)(
                path, mode,
            )
        }
    }
}

pub extern "C" fn fopen_s(out: *mut File, path: *const c_char, mode: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
                out,
                p.as_ptr(),
                widen(mode).as_ptr(),
            )
        }
        None => {
            host!("ucrtbase.dll", "fopen_s": extern "C" fn(*mut File, *const c_char, *const c_char) -> i32)(
                out, path, mode,
            )
        }
    }
}

/// `_open(path, flags[, mode])` is variadic; on x64 the optional integer
/// travels in the same register either way, so it is passed on as is.
pub extern "C" fn _open(path: *const c_char, flags: i32, mode: i32) -> i32 {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
            p.as_ptr(),
            flags,
            mode,
        ),
        None => host!("ucrtbase.dll", "_open": extern "C" fn(*const c_char, i32, i32) -> i32)(
            path, flags, mode,
        ),
    }
}

/// See [`_open`]; used by libHttpClient.
pub extern "C" fn _wopen(path: *const u16, flags: i32, mode: i32) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
        p.ptr(),
        flags,
        mode,
    )
}

pub extern "C" fn _wstat64(path: *const u16, stat: *mut c_void) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wstat64": extern "C" fn(*const u16, *mut c_void) -> i32)(p.ptr(), stat)
}

pub extern "C" fn _stat64i32(path: *const c_char, stat: *mut c_void) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wstat64i32": extern "C" fn(*const u16, *mut c_void) -> i32)(
                p.as_ptr(),
                stat,
            )
        }
        None => {
            host!("ucrtbase.dll", "_stat64i32": extern "C" fn(*const c_char, *mut c_void) -> i32)(
                path, stat,
            )
        }
    }
}

pub extern "C" fn remove(path: *const c_char) -> i32 {
    match narrow(path) {
        Some(p) => host!("ucrtbase.dll", "_wremove": extern "C" fn(*const u16) -> i32)(p.as_ptr()),
        None => host!("ucrtbase.dll", "remove": extern "C" fn(*const c_char) -> i32)(path),
    }
}

pub extern "C" fn _wrename(from: *const u16, to: *const u16) -> i32 {
    let (from, to) = (wide(from), wide(to));
    host!("ucrtbase.dll", "_wrename": extern "C" fn(*const u16, *const u16) -> i32)(
        from.ptr(),
        to.ptr(),
    )
}

pub extern "C" fn rename(from: *const c_char, to: *const c_char) -> i32 {
    match narrow_pair(from, to) {
        Some([from, to]) => {
            host!("ucrtbase.dll", "_wrename": extern "C" fn(*const u16, *const u16) -> i32)(
                from.as_ptr(),
                to.as_ptr(),
            )
        }
        None => {
            host!("ucrtbase.dll", "rename": extern "C" fn(*const c_char, *const c_char) -> i32)(
                from, to,
            )
        }
    }
}

pub extern "C" fn _fsopen(path: *const c_char, mode: *const c_char, share: i32) -> File {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wfsopen": extern "C" fn(*const u16, *const u16, i32) -> File)(
                p.as_ptr(),
                widen(mode).as_ptr(),
                share,
            )
        }
        None => {
            host!("ucrtbase.dll", "_fsopen": extern "C" fn(*const c_char, *const c_char, i32) -> File)(
                path, mode, share,
            )
        }
    }
}

pub extern "C" fn _wsopen_s(out: *mut i32, path: *const u16, flags: i32, share: i32, mode: i32) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wsopen_s": extern "C" fn(*mut i32, *const u16, i32, i32, i32) -> i32)(
        out,
        p.ptr(),
        flags,
        share,
        mode,
    )
}

pub extern "C" fn _sopen_s(out: *mut i32, path: *const c_char, flags: i32, share: i32, mode: i32) -> i32 {
    match narrow(path) {
        Some(p) => {
            host!("ucrtbase.dll", "_wsopen_s": extern "C" fn(*mut i32, *const u16, i32, i32, i32) -> i32)(
                out,
                p.as_ptr(),
                flags,
                share,
                mode,
            )
        }
        None => {
            host!("ucrtbase.dll", "_sopen_s": extern "C" fn(*mut i32, *const c_char, i32, i32, i32) -> i32)(
                out, path, flags, share, mode,
            )
        }
    }
}

pub extern "C" fn _wchmod(path: *const u16, mode: i32) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wchmod": extern "C" fn(*const u16, i32) -> i32)(p.ptr(), mode)
}

pub extern "C" fn _wutime64(path: *const u16, times: *mut c_void) -> i32 {
    let p = wide(path);
    host!("ucrtbase.dll", "_wutime64": extern "C" fn(*const u16, *mut c_void) -> i32)(
        p.ptr(),
        times,
    )
}

// The C++ library: `std::basic_filebuf::open` goes through `_Fiopen`.

const FIOPEN: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z";
const FIOPEN_WIDE: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z";

/// `_Fiopen(const wchar_t* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen_wide(path: *const u16, mode: i32, protection: i32) -> File {
    let p = wide(path);
    host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
        p.ptr(),
        mode,
        protection,
    )
}

/// `_Fiopen(const char* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen(path: *const c_char, mode: i32, protection: i32) -> File {
    match narrow(path) {
        Some(p) => {
            host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
                p.as_ptr(),
                mode,
                protection,
            )
        }
        None => {
            host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z": extern "C" fn(*const c_char, i32, i32) -> File)(
                path, mode, protection,
            )
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "files",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-file-*",
            "api-ms-win-core-processenvironment-*",
            "ucrtbase.dll",
            "api-ms-win-crt-stdio-*",
            "api-ms-win-crt-filesystem-*",
            "api-ms-win-crt-time-*",
            "msvcp140.dll",
        ],
        exports: vec![
            hle_export!(ReadFile),
            hle_export!(fread),
            hle_export!(CreateFileW),
            hle_export!(CreateFileA),
            hle_export!(CreateFile2),
            hle_export!(DeleteFileA),
            hle_export!(DeleteFileW),
            hle_export!(RemoveDirectoryW),
            hle_export!(SetFileAttributesW),
            hle_export!(GetFileAttributesA),
            hle_export!(CreateDirectoryW),
            hle_export!(GetFileAttributesW),
            hle_export!(GetFileAttributesExW),
            hle_export!(GetDiskFreeSpaceExW),
            hle_export!(GetDiskFreeSpaceW),
            hle_export!(FindFirstFileW),
            hle_export!(FindFirstFileExW),
            hle_export!(MoveFileExW),
            hle_export!(SetCurrentDirectoryA),
            hle_export!(_wfopen),
            hle_export!(_wfopen_s),
            hle_export!(_wfsopen),
            hle_export!(fopen),
            hle_export!(fopen_s),
            hle_export!(_open),
            hle_export!(_wopen),
            hle_export!(_wstat64),
            hle_export!(_stat64i32),
            hle_export!(remove),
            hle_export!(_wchmod),
            hle_export!(_wutime64),
            hle_export!(SetCurrentDirectoryW),
            hle_export!(CreateDirectoryA),
            hle_export!(RemoveDirectoryA),
            hle_export!(SetFileAttributesA),
            hle_export!(GetFileAttributesExA),
            hle_export!(MoveFileExA),
            hle_export!(MoveFileW),
            hle_export!(MoveFileA),
            hle_export!(CopyFileW),
            hle_export!(CopyFileA),
            hle_export!(CopyFileExW),
            hle_export!(CopyFile2),
            hle_export!(ReplaceFileW),
            hle_export!(FindFirstFileA),
            hle_export!(rename),
            hle_export!(_wrename),
            hle_export!(_fsopen),
            hle_export!(_wsopen_s),
            hle_export!(_sopen_s),
            hle_export!(_wremove),
            hle_export!(_wunlink),
            hle_export!(_wmkdir),
            hle_export!(_wrmdir),
            hle_export!(_wchdir),
            hle_export!(_waccess),
            hle_export!(_waccess_s),
            hle_export!(_wstat64i32),
            hle_export!(_wfindfirst64),
            hle_export!(_wfindfirst64i32),
            hle_export!(_unlink),
            hle_export!(_mkdir),
            hle_export!(_rmdir),
            hle_export!(_chdir),
            hle_export!(_access),
            hle_export!(_access_s),
            hle_export!(_stat64),
            hle_export!(_chmod),
            hle_export!(_utime64),
            HleExport {
                name: FIOPEN,
                address: fiopen as *const () as usize,
            },
            HleExport {
                name: FIOPEN_WIDE,
                address: fiopen_wide as *const () as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn kernel_reads_reach_the_buffer() {
        use std::os::windows::io::AsRawHandle;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, b"0123456789").unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let (mut out, mut n) = ([0u8; 10], 0);
        let handle = file.as_raw_handle().cast();
        assert_ne!(
            ReadFile(handle, out.as_mut_ptr(), 10, &mut n, std::ptr::null_mut()),
            0
        );
        assert_eq!((&out, n), (b"0123456789", 10));
    }

    /// An overlapped read of a file opened for overlapped I/O: the data
    /// arrives and the title still sees a pending or finished result as
    /// the host gave it.
    #[test]
    fn overlapped_reads_reach_the_buffer() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError};
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        let data: Vec<u8> = (0..1u32 << 20).map(|i| i as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OVERLAPPED)
            .open(&path)
            .unwrap();
        let handle = file.as_raw_handle().cast();
        let mut out = vec![0u8; data.len()];
        // An OVERLAPPED (32 bytes), zeroed: a read at offset 0, no event.
        let mut ov = [0u64; 4];
        let ok = ReadFile(handle, out.as_mut_ptr(), out.len() as u32, std::ptr::null_mut(), (&raw mut ov).cast());
        // SAFETY: a plain query of the thread's last error.
        let error = unsafe { GetLastError() };
        assert!(ok != 0 || error == ERROR_IO_PENDING, "ReadFile gave {ok}, last error {error}");
        let mut n = 0;
        let waited = host!("kernel32.dll", "GetOverlappedResult": extern "system" fn(*mut c_void, *mut c_void, *mut u32, i32) -> i32)(
            handle, (&raw mut ov).cast(), &mut n, 1,
        );
        assert_ne!(waited, 0);
        assert_eq!(n as usize, data.len());
        assert!(out == data);
    }

    fn text(v: &[u16]) -> String {
        String::from_utf16_lossy(&v[..v.len() - 1])
    }

    #[test]
    fn rewrites_only_paths_on_mounted_drives() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        let letter = mount(dir.path()).unwrap();
        assert_eq!(
            mount(dir.path()),
            Some(letter),
            "mounting twice reuses the letter"
        );
        let tr = |s: String| translate(&w(&s)[..s.encode_utf16().count()]).map(|v| text(&v));
        assert_eq!(
            tr(format!("{letter}:/a/b.txt")),
            Some(format!("{root}/a/b.txt"))
        );
        let lower = letter.to_ascii_lowercase();
        assert_eq!(tr(format!("{lower}:\\a")), Some(format!("{root}\\a")));
        assert_eq!(tr(format!("{letter}:")), Some(format!("{root}\\")));
        assert_eq!(
            tr(format!(r"\\?\{letter}:/a/b")),
            Some(format!(r"\\?\{root}\a\b"))
        );
        assert_eq!(tr(r"C:\Windows".into()), None);
        assert_eq!(tr("relative/path".into()), None);
        assert_eq!(tr(String::new()), None);

        // Fixed letters, as the console's package drive; a later mount of
        // the same letter replaces the earlier one.
        let package = tempfile::tempdir().unwrap();
        mount_at('g', dir.path());
        mount_at('G', package.path());
        assert_eq!(
            tr(r"G:\data0.pak".into()),
            Some(format!(r"{}\data0.pak", package.path().display()))
        );
        assert_ne!(mount(dir.path()), Some('G'), "free letters skip fixed ones");

        // Long ones take the `\\?\` form, cleaned up as the host would.
        let long = "d".repeat(250);
        assert_eq!(
            tr(format!(r"G:/a/./b/../{long}//f")),
            Some(format!(r"\\?\{}\a\{long}\f", package.path().display()))
        );
        assert_eq!(
            verbatim(&w(r"\\server\share\")[..15], &w("/x/../../y")[..10]),
            w(r"\\?\UNC\server\share\y")[..22].to_vec()
        );
    }

    /// `..` stops at a virtual drive's root, as on the console, in every
    /// form of a path; paths that stay on the drive are left to the host.
    #[test]
    fn dot_dot_stays_on_the_drive() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_string_lossy().into_owned();
        let letter = mount(dir.path()).unwrap();
        let tr = |tail: &str| {
            let path = format!("{letter}:{tail}");
            let host = text(&translate(&w(&path)[..path.len()]).unwrap());
            host.strip_prefix(&root).expect(tail).to_owned()
        };
        for (tail, want) in [
            (r"\..\..\x", r"\x"),
            ("/../../x", r"\x"),
            (r"a\..\..\x", r"\x"),
            (r"..\x", r"\x"),
            (r"\a\..\..\b\.\c\..\d", r"\b\d"),
            // The root, and a folder asked for as one.
            ("..", r"\"),
            (r"\..", r"\"),
            (r"\..\dir\", r"\dir\"),
            (r"\../dir/", r"\dir\"),
            // On the drive all along: as the title wrote them.
            (r"\a\..\b", r"\a\..\b"),
            ("/a/b/../", "/a/b/../"),
            (r"\..a\...\x", r"\..a\...\x"),
        ] {
            assert_eq!(tr(tail), want, "{tail}");
        }
        let long = "d".repeat(250);
        let path = format!(r"{letter}:\..\{long}\");
        let host = text(&translate(&w(&path)[..path.len()]).unwrap());
        assert_eq!(host, format!(r"\\?\{root}\{long}"));
        let path = format!(r"\\?\{letter}:\a\..\..\b\");
        let host = text(&translate(&w(&path)[..path.len()]).unwrap());
        assert_eq!(host, format!(r"\\?\{root}\b\"));
    }

    /// The host takes no other component of dots and spaces for a parent
    /// either, so none of them leaves the drive.
    #[test]
    fn dots_and_spaces_stay_on_the_drive() {
        use windows_sys::Win32::Storage::FileSystem::GetFullPathNameW;
        let dir = tempfile::tempdir().unwrap();
        let root = std::path::absolute(dir.path()).unwrap().display().to_string();
        let letter = mount(dir.path()).unwrap();
        for tail in [
            r"\.. \x", r"\.. .\x", r"\...\x", r"\. \x", r"\.. ", r"\.. .", r"\...", r"\a\.. \..\..\x",
            r"\..\.. \..\x", r"\..\.. ",
        ] {
            let path = format!("{letter}:{tail}");
            let host = translate(&w(&path)[..path.len()]).unwrap();
            let mut full = [0u16; 1024];
            // SAFETY: a NUL-terminated path, and the buffer with its length.
            let n = unsafe {
                GetFullPathNameW(host.as_ptr(), full.len() as u32, full.as_mut_ptr(), std::ptr::null_mut())
            };
            let full = String::from_utf16_lossy(&full[..n as usize]);
            let rest = full.strip_prefix(&root).expect(tail);
            assert!(rest.is_empty() || rest.starts_with('\\'), "{tail} became {full}");
        }
    }

    /// Wide and narrow calls: a file beside the drive's folder cannot be
    /// reached through the drive, and one on it can, `..` or not.
    #[test]
    fn files_above_the_drive_are_out_of_reach() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("inner");
        std::fs::create_dir_all(folder.join("sub")).unwrap();
        std::fs::write(dir.path().join("outside.txt"), b"").unwrap();
        std::fs::write(folder.join("inside.txt"), b"").unwrap();
        let letter = mount(&folder).unwrap();
        let there = |path: String| {
            let wide = GetFileAttributesW(w(&path).as_ptr());
            let narrow = GetFileAttributesA(format!("{path}\0").as_ptr().cast());
            assert_eq!(wide, narrow, "{path}");
            wide != u32::MAX
        };
        for prefix in ["", r"\\?\"] {
            assert!(!there(format!(r"{prefix}{letter}:\..\outside.txt")));
            assert!(there(format!(r"{prefix}{letter}:\..\inside.txt")));
            assert!(there(format!(r"{prefix}{letter}:\..\sub\")));
        }
        assert!(!there(format!("{letter}:../outside.txt")));
        assert!(there(format!("{letter}:/sub/../inside.txt")));

        // A folder made and listed past the root is made and listed on it.
        let null = std::ptr::null_mut();
        assert_ne!(CreateDirectoryW(w(&format!(r"{letter}:\..\made\")).as_ptr(), null), 0);
        assert!(folder.join("made").is_dir() && !dir.path().join("made").exists());
        let mut data = [0u64; 80];
        let found = FindFirstFileW(
            w(&format!(r"{letter}:\..\ins*")).as_ptr(),
            data.as_mut_ptr().cast(),
        );
        assert_ne!(found as isize, -1);
        host!("kernel32.dll", "FindClose": extern "system" fn(Handle) -> i32)(found);
        assert_eq!(
            FindFirstFileW(w(&format!(r"{letter}:\..\outs*")).as_ptr(), data.as_mut_ptr().cast()) as isize,
            -1
        );
    }

    /// A title run by its file name alone has an empty folder: the drive
    /// over it is the current directory, not the current drive's root.
    #[test]
    fn an_empty_root_is_the_current_directory() {
        let letter = mount(Path::new("")).unwrap();
        let path = format!(r"{letter}:\a.bin");
        let host = translate(&w(&path)[..path.len()]).map(|v| text(&v));
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(host, Some(cwd.join("a.bin").display().to_string()));
    }

    #[test]
    fn long_title_paths_work_on_the_host() {
        let dir = tempfile::tempdir().unwrap();
        let letter = mount(dir.path()).unwrap();
        let deep = format!("{letter}:/{}/{}", "a".repeat(200), "b".repeat(100));
        let null = std::ptr::null_mut();
        let first = w(&deep[..203]);
        assert_ne!(CreateDirectoryW(first.as_ptr(), null), 0);
        assert_ne!(CreateDirectoryW(w(&deep).as_ptr(), null), 0);
        let file = format!("{deep}/../{}/f.txt", "b".repeat(100));
        let f = _wfopen(w(&file).as_ptr(), w("wb").as_ptr());
        assert!(!f.is_null(), "{file}");
        host!("ucrtbase.dll", "fclose": extern "C" fn(File) -> i32)(f);
        assert_ne!(DeleteFileW(w(&format!("{deep}/f.txt")).as_ptr()), 0);
        assert_ne!(RemoveDirectoryW(w(&deep).as_ptr()), 0);
    }

    #[test]
    fn title_file_calls_land_in_the_host_folder() {
        let dir = tempfile::tempdir().unwrap();
        let letter = mount(dir.path()).unwrap();
        const GENERIC_WRITE: u32 = 0x4000_0000;
        const CREATE_ALWAYS: u32 = 2;
        let close = host!("kernel32.dll", "CloseHandle": extern "system" fn(Handle) -> i32);
        let fclose = host!("ucrtbase.dll", "fclose": extern "C" fn(File) -> i32);

        let path = w(&format!(r"{letter}:\created.bin"));
        let null = std::ptr::null_mut();
        let h = CreateFileW(
            path.as_ptr(),
            GENERIC_WRITE,
            0,
            null,
            CREATE_ALWAYS,
            0,
            null,
        );
        assert_ne!(h as isize, -1);
        close(h);
        assert!(dir.path().join("created.bin").is_file());

        let path = format!("{letter}:/opened.txt\0");
        let f = fopen(path.as_ptr().cast(), c"wb".as_ptr());
        assert!(!f.is_null());
        fclose(f);
        assert!(dir.path().join("opened.txt").is_file());

        let path = format!("{letter}:/stream.txt\0");
        const OUT: i32 = 2;
        let f = fiopen(path.as_ptr().cast(), OUT, 0x40);
        assert!(!f.is_null());
        fclose(f);
        assert!(dir.path().join("stream.txt").is_file());

        assert_eq!(remove(path.as_ptr().cast()), 0);
        assert!(!dir.path().join("stream.txt").exists());
        let f = fiopen_wide(w(&format!("{letter}:/wide.txt")).as_ptr(), OUT, 0x40);
        assert!(!f.is_null());
        fclose(f);
        assert!(dir.path().join("wide.txt").is_file());

        const OPEN_EXISTING: u32 = 3;
        let path = w(&format!(r"{letter}:\created.bin"));
        let h = CreateFile2(path.as_ptr(), GENERIC_WRITE, 0, OPEN_EXISTING, null);
        assert_ne!(h as isize, -1);
        close(h);
        const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
        assert_ne!(GetFileAttributesW(path.as_ptr()), INVALID_FILE_ATTRIBUTES);

        const O_WRONLY: i32 = 1;
        const O_CREAT: i32 = 0x100;
        const S_IWRITE: i32 = 0x80;
        let path = format!("{letter}:/low.bin\0");
        let fd = _open(path.as_ptr().cast(), O_WRONLY | O_CREAT, S_IWRITE);
        assert!(fd >= 0);
        host!("ucrtbase.dll", "_close": extern "C" fn(i32) -> i32)(fd);
        assert!(dir.path().join("low.bin").is_file());

        // Other paths pass through untouched.
        let host_path = format!("{}\0", dir.path().join("plain.txt").display());
        let f = fopen(host_path.as_ptr().cast(), c"wb".as_ptr());
        assert!(!f.is_null());
        fclose(f);
        assert!(dir.path().join("plain.txt").is_file());
    }

    /// What a title import of `$dll!$name` is bound to.
    macro_rules! import {
        ($dll:literal, $name:literal: $ty:ty) => {{
            use crate::ImportResolver as _;
            let name = gdk_pe::ImportSymbol::Name { hint: 0, name: $name.into() };
            let gdk_loader::Resolution::Found { address, .. } = crate::HleResolver::default().resolve($dll, &name) else {
                panic!("{} is not bound", $name);
            };
            // SAFETY: the function has this signature.
            unsafe { std::mem::transmute::<usize, $ty>(address) }
        }};
    }

    /// The calls a save is written with: a file made on a virtual drive is
    /// moved, copied, replaced, looked up and removed there, by wide and
    /// narrow names.
    #[test]
    fn saves_are_replaced_on_the_drive() {
        type Wide2 = extern "system" fn(*const u16, *const u16) -> i32;
        type Narrow2 = extern "system" fn(*const u8, *const u8) -> i32;
        let dir = tempfile::tempdir().unwrap();
        let letter = mount(dir.path()).unwrap();
        let on_host = |name: &str| dir.path().join(name);
        let put = |name: &str, text: &str| std::fs::write(on_host(name), text).unwrap();
        let text = |name: &str| std::fs::read_to_string(on_host(name)).ok();
        let wide = |name: &str| w(&format!(r"{letter}:\{name}"));
        let narrow = |name: &str| format!("{letter}:/{name}\0");
        let null = std::ptr::null_mut();

        put("a", "one");
        assert_eq!(import!("api-ms-win-crt-filesystem-l1-1-0.dll", "rename": Narrow2)(narrow("a").as_ptr(), narrow("b").as_ptr()), 0);
        assert_eq!((text("a"), text("b").as_deref()), (None, Some("one")));
        assert_eq!(import!("ucrtbase.dll", "_wrename": Wide2)(wide("b").as_ptr(), wide("c").as_ptr()), 0);
        assert_ne!(import!("kernel32.dll", "MoveFileW": Wide2)(wide("c").as_ptr(), wide("d").as_ptr()), 0);
        assert_ne!(import!("kernel32.dll", "MoveFileA": Narrow2)(narrow("d").as_ptr(), narrow("e").as_ptr()), 0);
        assert_eq!(text("e").as_deref(), Some("one"));
        // Not over a file that is there, unless asked to.
        put("f", "old");
        assert_eq!(import!("kernel32.dll", "MoveFileA": Narrow2)(narrow("e").as_ptr(), narrow("f").as_ptr()), 0);
        type MoveEx = extern "system" fn(*const u8, *const u8, u32) -> i32;
        const REPLACE_EXISTING: u32 = 1;
        assert_ne!(import!("kernel32.dll", "MoveFileExA": MoveEx)(narrow("e").as_ptr(), narrow("f").as_ptr(), REPLACE_EXISTING), 0);
        assert_eq!((text("e"), text("f").as_deref()), (None, Some("one")));

        // From a host path to the drive.
        let plain = format!("{}\0", on_host("f").display());
        type CopyA = extern "system" fn(*const u8, *const u8, i32) -> i32;
        type CopyW = extern "system" fn(*const u16, *const u16, i32) -> i32;
        assert_ne!(import!("kernel32.dll", "CopyFileA": CopyA)(plain.as_ptr(), narrow("g").as_ptr(), 1), 0);
        assert_ne!(import!("kernel32.dll", "CopyFileW": CopyW)(wide("g").as_ptr(), wide("h").as_ptr(), 1), 0);
        type Copy2 = extern "system" fn(*const u16, *const u16, *const c_void) -> i32;
        assert_eq!(import!("kernel32.dll", "CopyFile2": Copy2)(wide("h").as_ptr(), wide("i").as_ptr(), null), 0);
        type CopyEx = extern "system" fn(*const u16, *const u16, *const c_void, *const c_void, *mut i32, u32) -> i32;
        assert_ne!(import!("kernel32.dll", "CopyFileExW": CopyEx)(wide("i").as_ptr(), wide("j").as_ptr(), null, null, null.cast(), 0), 0);
        assert_eq!(text("j").as_deref(), Some("one"));
        put("new", "two");
        type Replace = extern "system" fn(*const u16, *const u16, *const u16, u32, *mut c_void, *mut c_void) -> i32;
        assert_ne!(
            import!("kernel32.dll", "ReplaceFileW": Replace)(wide("j").as_ptr(), wide("new").as_ptr(), wide("backup").as_ptr(), 0, null, null),
            0
        );
        assert_eq!((text("new"), text("j").as_deref(), text("backup").as_deref()), (None, Some("two"), Some("one")));

        // Folders, by both names; each call has an effect the next needs.
        type MakeA = extern "system" fn(*const u8, *const c_void) -> i32;
        assert_ne!(import!("kernel32.dll", "CreateDirectoryA": MakeA)(narrow("k").as_ptr(), null), 0);
        assert!(on_host("k").is_dir());
        type Narrow1 = extern "system" fn(*const u8) -> i32;
        type Wide1 = extern "system" fn(*const u16) -> i32;
        assert_ne!(import!("kernel32.dll", "RemoveDirectoryA": Narrow1)(narrow("k").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_mkdir": Narrow1)(narrow("k").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_wrmdir": Wide1)(wide("k").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_wmkdir": Wide1)(wide("k").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_rmdir": Narrow1)(narrow("k").as_ptr()), 0);

        // Looked up.
        type AccessA = extern "system" fn(*const u8, i32) -> i32;
        type AccessW = extern "system" fn(*const u16, i32) -> i32;
        for (name, there) in [("j", true), ("k", false)] {
            let (n, w) = (narrow(name), wide(name));
            let mut stat = [0u64; 16];
            let stat = (&raw mut stat).cast::<c_void>();
            type StatA = extern "system" fn(*const u8, *mut c_void) -> i32;
            type StatW = extern "system" fn(*const u16, *mut c_void) -> i32;
            assert_eq!(import!("ucrtbase.dll", "_access": AccessA)(n.as_ptr(), 0) == 0, there);
            assert_eq!(import!("ucrtbase.dll", "_access_s": AccessA)(n.as_ptr(), 0) == 0, there);
            assert_eq!(import!("ucrtbase.dll", "_waccess": AccessW)(w.as_ptr(), 0) == 0, there);
            assert_eq!(import!("ucrtbase.dll", "_waccess_s": AccessW)(w.as_ptr(), 0) == 0, there);
            assert_eq!(import!("ucrtbase.dll", "_stat64": StatA)(n.as_ptr(), stat) == 0, there);
            assert_eq!(import!("ucrtbase.dll", "_wstat64i32": StatW)(w.as_ptr(), stat) == 0, there);
            type Info = extern "system" fn(*const u8, i32, *mut c_void) -> i32;
            assert_eq!(import!("kernel32.dll", "GetFileAttributesExA": Info)(n.as_ptr(), 0, stat) != 0, there);
            type Find = extern "system" fn(*const u16, *mut c_void) -> isize;
            let mut data = [0u64; 80];
            for find in [import!("ucrtbase.dll", "_wfindfirst64": Find), import!("ucrtbase.dll", "_wfindfirst64i32": Find)] {
                let found = find(w.as_ptr(), data.as_mut_ptr().cast());
                assert_eq!(found != -1, there);
                if there {
                    host!("ucrtbase.dll", "_findclose": extern "C" fn(isize) -> i32)(found);
                }
            }
        }
        // SAFETY: plain data, filled in by the search.
        let mut data: WIN32_FIND_DATAA = unsafe { std::mem::zeroed() };
        type FindA = extern "system" fn(*const u8, *mut WIN32_FIND_DATAA) -> Handle;
        let found = import!("kernel32.dll", "FindFirstFileA": FindA)(narrow("bac*").as_ptr(), &mut data);
        assert_ne!(found as isize, -1);
        // SAFETY: the search ends the name with a NUL.
        assert_eq!(unsafe { CStr::from_ptr(data.cFileName.as_ptr().cast()) }, c"backup");
        assert_eq!((data.nFileSizeLow, data.nFileSizeHigh), (3, 0));
        host!("kernel32.dll", "FindClose": extern "system" fn(Handle) -> i32)(found);

        // Opened, and read-only for a while.
        type SopenA = extern "system" fn(*mut i32, *const u8, i32, i32, i32) -> i32;
        type SopenW = extern "system" fn(*mut i32, *const u16, i32, i32, i32) -> i32;
        const DENY_NONE: i32 = 0x40;
        let close = host!("ucrtbase.dll", "_close": extern "C" fn(i32) -> i32);
        let mut fd = -1;
        assert_eq!(import!("ucrtbase.dll", "_sopen_s": SopenA)(&mut fd, narrow("j").as_ptr(), 0, DENY_NONE, 0), 0);
        close(fd);
        assert_eq!(import!("ucrtbase.dll", "_wsopen_s": SopenW)(&mut fd, wide("j").as_ptr(), 0, DENY_NONE, 0), 0);
        close(fd);
        type Fsopen = extern "system" fn(*const u8, *const c_char, i32) -> File;
        let f = import!("ucrtbase.dll", "_fsopen": Fsopen)(narrow("j").as_ptr(), c"rb".as_ptr(), DENY_NONE);
        assert!(!f.is_null());
        host!("ucrtbase.dll", "fclose": extern "C" fn(File) -> i32)(f);
        let read_only = |name: &str| std::fs::metadata(on_host(name)).unwrap().permissions().readonly();
        type Attributes = extern "system" fn(*const u8, u32) -> i32;
        const READONLY: u32 = 1;
        assert_ne!(import!("kernel32.dll", "SetFileAttributesA": Attributes)(narrow("j").as_ptr(), READONLY), 0);
        assert!(read_only("j"));
        const READ_WRITE: i32 = 0x180;
        assert_eq!(import!("ucrtbase.dll", "_chmod": AccessA)(narrow("j").as_ptr(), READ_WRITE), 0);
        assert!(!read_only("j"));
        type Utime = extern "system" fn(*const u8, *const [i64; 2]) -> i32;
        assert_eq!(import!("ucrtbase.dll", "_utime64": Utime)(narrow("j").as_ptr(), &[1_000_000_000; 2]), 0);
        let modified = std::fs::metadata(on_host("j")).unwrap().modified().unwrap();
        assert_eq!(modified.duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(), 1_000_000_000);

        assert_eq!(import!("ucrtbase.dll", "_unlink": Narrow1)(narrow("j").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_wunlink": Wide1)(wide("i").as_ptr()), 0);
        assert_eq!(import!("ucrtbase.dll", "_wremove": Wide1)(wide("h").as_ptr()), 0);
        assert_eq!((text("j"), text("i"), text("h")), (None, None, None));
    }

    /// The path functions said to be left to the host are the host's own
    /// and none of ours.
    #[test]
    fn unwrapped_path_functions_are_the_hosts() {
        for name in UNWRAPPED {
            let dll = if name.starts_with(char::is_uppercase) { "kernel32.dll" } else { "ucrtbase.dll" };
            assert!(crate::registry::lookup(dll, name).is_none(), "{name} is wrapped");
        }
    }

    /// A narrow path is rewritten once, as its wide twin is. The inner
    /// drive's folder lies on the outer virtual drive, as the title folder
    /// does when it sits on a host `G:` drive and is mounted as `G:`. The
    /// outer letter is no host drive, so the host finds nothing there; a
    /// narrow call that reaches the outer folder rewrote the path twice.
    #[test]
    fn narrow_paths_are_rewritten_once() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("inner");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("present.txt"), b"").unwrap();
        let outer = mount(dir.path()).unwrap();
        let inner = mount(Path::new(&format!(r"{outer}:\inner"))).unwrap();
        let path = |name: &str| format!("{inner}:/{name}\0");

        const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
        let wide = GetFileAttributesW(w(&format!("{inner}:/present.txt")).as_ptr());
        assert_eq!(wide, INVALID_FILE_ATTRIBUTES);
        let narrow = GetFileAttributesA(path("present.txt").as_ptr().cast());
        assert_eq!(narrow, wide, "GetFileAttributesA agrees with its wide twin");

        const GENERIC_WRITE: u32 = 0x4000_0000;
        const CREATE_ALWAYS: u32 = 2;
        let null = std::ptr::null_mut();
        let h = CreateFileA(
            path("a.bin").as_ptr().cast(),
            GENERIC_WRITE,
            0,
            null,
            CREATE_ALWAYS,
            0,
            null,
        );
        assert_eq!(h as isize, -1);
        assert!(fopen(path("b.txt").as_ptr().cast(), c"wb".as_ptr()).is_null());
        let mut f: File = std::ptr::null_mut();
        let error = fopen_s(&mut f, path("c.txt").as_ptr().cast(), c"wb".as_ptr());
        assert_ne!(error, 0);
        const OUT: i32 = 2;
        assert!(fiopen(path("d.txt").as_ptr().cast(), OUT, 0x40).is_null());

        // Nothing was made behind a path rewritten twice.
        let names: Vec<_> = std::fs::read_dir(&folder)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["present.txt"]);
    }
}
