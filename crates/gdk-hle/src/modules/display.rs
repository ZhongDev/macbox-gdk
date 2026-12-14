//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

#[cfg(windows)]
use super::xgameruntime::put;
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, S_OK, add_ref, missing, text,
};

/// HDR mode; asked for with this interface id since 2020.
pub const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// As a console title  asks for it; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// `XDisplayTryEnableHdrMode`: 1 enabled when HDR10 output is on
/// (`MACBOX_HDR`, off by default; `gdk_gpu::hdr::active`, the decision the
/// Metal presenter shares), with the luminance of `gdk_gpu::hdr::nits` in
/// `info`; else 2 disabled: we present in SDR, so the title renders SDR.
extern "system" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    let on = gdk_gpu::hdr::active();
    let nits = gdk_gpu::hdr::nits();
    let reply = hdr_reply(on, nits, info);
    if on {
        tracing::info!(preference, ?nits, "HDR mode: enabled (MACBOX_HDR; PQ planes are presented as HDR10)");
    } else {
        tracing::info!(preference, "HDR mode: disabled (SDR presentation)");
    }
    reply
}

/// The answer to `XDisplayTryEnableHdrMode`: 1 (enabled) with `nits` written
/// to `info` (an `XDisplayHdrModeInfo` of three floats: least, most and
/// whole-frame luminance; skipped when null) when `on`, else 2 (disabled)
/// with `info` left alone.
fn hdr_reply(on: bool, nits: [f32; 3], info: *mut c_void) -> u32 {
    if !on {
        return 2;
    }
    if !info.is_null() {
        // SAFETY: the title's `XDisplayHdrModeInfo`, three floats, maybe
        // unaligned.
        unsafe { info.cast::<[f32; 3]>().write_unaligned(nits) };
    }
    1
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "system" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

/// A deferral keeps the host display on, as on the console, through a
/// power request; the handle is that request.
#[cfg(windows)]
extern "system" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Power::{
        PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
    };
    use windows_sys::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
    };
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    let mut reason: Vec<u16> = "Title display deferral\0".encode_utf16().collect();
    let mut context = REASON_CONTEXT {
        Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
        ..Default::default()
    };
    context.Reason.SimpleReasonString = reason.as_mut_ptr();
    // SAFETY: a valid context; the string is copied by the call.
    let request = unsafe { PowerCreateRequest(&context) };
    if request as isize == -1 {
        return last_error();
    }
    // SAFETY: the request we just created.
    if unsafe { PowerSetRequest(request, PowerRequestDisplayRequired) } == 0 {
        let hr = last_error();
        // SAFETY: as above; not handed out.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(request) };
        return hr;
    }
    put(out, request)
}

#[cfg(windows)]
extern "system" fn close_deferral(_: This, handle: *mut c_void) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};
    if !handle.is_null() {
        // SAFETY: a request from `acquire_deferral`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

#[cfg(windows)]
fn last_error() -> HRESULT {
    // SAFETY: no preconditions.
    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    (0x8007_0000 | (code & 0xffff)) as i32
}

/// `XAppCaptureTakeScreenshot`: on the Metal backend the picture the
/// title presents next, with its UI plane over it as the screen shows it,
/// is saved as a PNG in [`photo_folder`] (`gdk_gpu::photo_request`); a
/// title's photo mode takes its photos this way and, refused, says it
/// could not save them. One at a time: while an earlier photo is still to
/// be saved this fails with [`PHOTO_BUSY`] and takes nothing, so one
/// request never overwrites another. `S_OK` does not promise the file:
/// no picture within the wait, a format the copy does not decode or a
/// failed write only logs a warning. The result names it
/// ([`fill_result`], SDR). The title's own gallery does not see it:
/// nothing here reads a screenshot back. `MACBOX_PHOTO=0`, another
/// backend, or no folder: `NOT_SUPPORTED`, as before.
extern "system" fn take_screenshot(_: This, _user: *const c_void, result: *mut c_void) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    static TAKEN: AtomicU32 = AtomicU32::new(0);
    if !photo_on() {
        tracing::info!("screenshot not taken (MACBOX_PHOTO=0)");
        return NOT_SUPPORTED;
    }
    if !gdk_gpu::photos_possible() {
        tracing::info!("screenshot not taken: no Metal presenter");
        return NOT_SUPPORTED;
    }
    let Some(folder) = photo_folder() else {
        tracing::info!("screenshot not taken: no folder for photos");
        return NOT_SUPPORTED;
    };
    match gdk_gpu::photo_request(folder.clone()) {
        gdk_gpu::PhotoRequest::Taken => {
            let n = TAKEN.fetch_add(1, Ordering::Relaxed) + 1;
            fill_result(result, &format!("macbox-photo-{n}"));
            tracing::info!(n, folder = %folder.display(), "screenshot: the next picture presented is saved as a photo");
            S_OK
        }
        gdk_gpu::PhotoRequest::Busy => {
            tracing::warn!("screenshot not taken: an earlier one is still being saved");
            PHOTO_BUSY
        }
        gdk_gpu::PhotoRequest::Unavailable => {
            tracing::info!("screenshot not taken: no Metal presenter");
            NOT_SUPPORTED
        }
    }
}

/// A screenshot asked for while an earlier one is still to be saved
/// (`HRESULT_FROM_WIN32(ERROR_BUSY)`).
const PHOTO_BUSY: HRESULT = 0x8007_00aa_u32 as i32;

/// The local id's room in `XAppCaptureTakeScreenshotResult`, its NUL
/// included.
const LOCAL_ID: usize = 250;
/// Where the result's formats (a `u32`) are.
const FORMATS: usize = 252;
/// The formats flag of an SDR picture.
const SDR: u32 = 1;

/// Writes `XAppCaptureTakeScreenshotResult` at `result` (skipped when
/// null): `id` as the local id, cut to leave room for its NUL, which is
/// always written, then SDR at byte 252. Nothing else is written.
fn fill_result(result: *mut c_void, id: &str) {
    if result.is_null() {
        return;
    }
    let len = id.len().min(LOCAL_ID - 1);
    // SAFETY: the title's result structure: the id's `LOCAL_ID` bytes,
    // then the formats at `FORMATS`, maybe unaligned.
    unsafe {
        let out = result.cast::<u8>();
        out.copy_from_nonoverlapping(id.as_ptr(), len);
        out.add(len).write(0);
        out.add(FORMATS).cast::<u32>().write_unaligned(SDR);
    }
}

/// `MACBOX_PHOTO=0`: screenshots fail with `NOT_SUPPORTED`, as before.
fn photo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| photo_switch(std::env::var("MACBOX_PHOTO").ok().as_deref()))
}

fn photo_switch(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Where photos go: `MACBOX_PHOTO_DIR`, else `photos` in the data folder;
/// refused inside the source tree (the pictures come from the title).
fn photo_folder() -> Option<std::path::PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| {
            let folder = match std::env::var_os("MACBOX_PHOTO_DIR").filter(|d| !d.is_empty()) {
                Some(dir) => {
                    let dir = std::path::PathBuf::from(dir);
                    match gdk_core::ensure_outside_repo(&dir) {
                        Ok(()) => std::fs::create_dir_all(&dir)
                            .map(|()| dir)
                            .map_err(|e| e.to_string()),
                        Err(e) => Err(e.to_string()),
                    }
                }
                None => gdk_core::Config::load()
                    .and_then(|c| c.data_subdir("photos"))
                    .map_err(|e| e.to_string()),
            };
            folder
                .inspect_err(|error| tracing::warn!(%error, "photos off: no folder"))
                .ok()
        })
        .clone()
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

#[cfg(windows)]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);
#[cfg(not(windows))]
static SHELL_VTABLE: Methods<4> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),
]);

// The slots after 0x28 (a title that took a screenshot may go on to open
// and read it, or record) are logged `E_NOTIMPL`s rather than whatever
// follows the table.
static CAPTURE_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
    missing::<6> as *const (),
    missing::<7> as *const (),
    missing::<8> as *const (),
    missing::<9> as *const (),
    missing::<10> as *const (),
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

#[cfg(test)]
mod hdr_tests {
    use super::{FORMATS, fill_result, hdr_reply, photo_switch};

    #[test]
    fn a_screenshot_result_is_an_id_and_its_formats_and_nothing_else() {
        let mut buffer = [0xaau8; 300];
        fill_result(buffer.as_mut_ptr().cast(), "macbox-photo-3");
        assert_eq!(&buffer[..15], b"macbox-photo-3\0");
        assert!(
            buffer[15..FORMATS].iter().all(|&b| b == 0xaa),
            "only the id and its NUL"
        );
        assert_eq!(
            u32::from_le_bytes(buffer[252..256].try_into().unwrap()),
            1,
            "SDR"
        );
        assert!(buffer[256..].iter().all(|&b| b == 0xaa));
        // A long id is cut, its NUL inside the 250 bytes.
        let mut buffer = [0xaau8; 300];
        fill_result(buffer.as_mut_ptr().cast(), &"x".repeat(260));
        assert!(buffer[..249].iter().all(|&b| b == b'x'));
        assert_eq!(buffer[249], 0);
        assert_eq!(&buffer[250..252], [0xaa, 0xaa]);
        assert!(buffer[256..].iter().all(|&b| b == 0xaa));
        // Unaligned, and null.
        let mut buffer = [0xaau8; 1 + 256];
        fill_result(buffer[1..].as_mut_ptr().cast(), "a");
        assert_eq!(u32::from_le_bytes(buffer[253..257].try_into().unwrap()), 1);
        fill_result(std::ptr::null_mut(), "a");
        assert!(photo_switch(None) && photo_switch(Some("1")));
        assert!(!photo_switch(Some("0")));
    }

    #[test]
    fn hdr_enabled_writes_three_floats_and_nothing_else() {
        let nits = [0.005f32, 800.0, 600.0];
        // Sentinels around an unaligned `XDisplayHdrModeInfo`.
        let mut buffer = [0xa5u8; 1 + 12 + 3];
        assert_eq!(hdr_reply(true, nits, buffer[1..].as_mut_ptr().cast()), 1);
        assert_eq!(buffer[0], 0xa5);
        assert!(buffer[13..].iter().all(|&b| b == 0xa5), "{buffer:?}");
        let written: Vec<f32> = buffer[1..13].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(written, nits);
    }

    #[test]
    fn hdr_disabled_leaves_the_info_alone_and_null_info_is_taken() {
        let mut buffer = [0xa5u8; 12];
        assert_eq!(hdr_reply(false, [0.0, 1000.0, 1000.0], buffer.as_mut_ptr().cast()), 2);
        assert!(buffer.iter().all(|&b| b == 0xa5));
        assert_eq!(hdr_reply(true, [0.0, 1000.0, 1000.0], std::ptr::null_mut()), 1);
        assert_eq!(hdr_reply(false, [0.0, 1000.0, 1000.0], std::ptr::null_mut()), 2);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn capture_slots_past_the_screenshot_answer_not_implemented() {
        type Slot = extern "system" fn(This) -> HRESULT;
        for slot in (0x30..=0x78).step_by(8) {
            assert_eq!(
                method::<Slot>(&CAPTURE_OBJECT, slot)(&CAPTURE_OBJECT),
                super::super::xasync::E_NOTIMPL,
                "slot {slot:#x}"
            );
        }
        // No Metal presenter in these tests (MACBOX_GPU unset): not
        // supported, nothing written.
        if gdk_gpu::photos_possible() {
            return;
        }
        type Take = extern "system" fn(This, *const c_void, *mut c_void) -> HRESULT;
        let mut result = [0xaau8; 256];
        let hr = method::<Take>(&CAPTURE_OBJECT, 0x28)(
            &CAPTURE_OBJECT,
            std::ptr::null(),
            result.as_mut_ptr().cast(),
        );
        assert_eq!(hr, NOT_SUPPORTED);
        assert!(result.iter().all(|&b| b == 0xaa));
    }

    #[test]
    fn sdr_and_display_deferrals() {
        type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            2
        );
        type Acquire = extern "system" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "system" fn(This, *mut c_void);
        let mut handle = std::ptr::null_mut();
        match method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle) {
            S_OK => {
                assert!(!handle.is_null());
                method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
            }
            // Windows can reject display power requests on some hosts.
            NOT_SUPPORTED => assert!(handle.is_null()),
            hr => panic!("unexpected display deferral HRESULT {:#010x}", hr as u32),
        }
    }
}
