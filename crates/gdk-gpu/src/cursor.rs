//! macOS port: no arrow over the picture. Our windows' class cursor is the
//! arrow, and Wine shows a window's class cursor whenever the pointer moves
//! over its client area (`DefWindowProc` on `WM_SETCURSOR`). The title cannot
//! hide it: its own window is message-only, and Wine sets the cursor only for
//! the thread that owns the window under the pointer. So the windows the
//! player sees (the stand-in for a title's window, and ours when a title makes
//! none) hide it themselves while they are in front, over their client area
//! only: Cocoa draws the title bar and borders, where the arrow stays, and
//! another app or a dialog in front gets it back. Nothing of ours uses the
//! pointer there. `MACBOX_HIDE_CURSOR=0` keeps the arrow, as before.

/// `WM_SETCURSOR`, and its hit test for the client area.
const WM_SETCURSOR: u32 = 0x0020;
const HTCLIENT: u16 = 1;

/// `MACBOX_HIDE_CURSOR` (its value): only `0` or `off` keeps the arrow.
fn hide_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim(), "0" | "off"))
}

#[cfg(windows)]
fn switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = hide_on(std::env::var("MACBOX_HIDE_CURSOR").ok().as_deref());
        if !on {
            tracing::info!("cursor: the arrow shows over the picture (MACBOX_HIDE_CURSOR=0)");
        }
        on
    })
}

/// Whether a window proc's `message` asks for a cursor over the client area
/// (`lparam`'s low word is the hit test).
fn asks_over_client(message: u32, lparam: isize) -> bool {
    message == WM_SETCURSOR && (lparam & 0xFFFF) as u16 == HTCLIENT
}

/// Whether the arrow is hidden for `message`: the switch is on, it asks for
/// a cursor over the client area, and the window is in front.
fn hides(on: bool, message: u32, lparam: isize, foreground: impl FnOnce() -> bool) -> bool {
    on && asks_over_client(message, lparam) && foreground()
}

/// For a window proc of ours, before `DefWindowProc`: hides the cursor and
/// returns the message's result when it asks for a cursor over `hwnd`'s
/// client area while `hwnd` is in front; `None` for everything else.
#[cfg(windows)]
pub fn hide_over_client(hwnd: *mut std::ffi::c_void, message: u32, lparam: isize) -> Option<isize> {
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, SetCursor};
    // SAFETY: plain queries.
    let foreground = || unsafe { GetForegroundWindow() }.0 == hwnd;
    if !hides(switch(), message, lparam, foreground) {
        return None;
    }
    // SAFETY: on the window's own thread, which owns its input.
    unsafe { SetCursor(None) };
    // Handled: no parent is asked.
    Some(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hidden only over the client area of a window in front, with the
    /// switch on.
    #[test]
    fn the_arrow_hides_only_over_the_client_area_in_front() {
        const HTCAPTION: isize = 2;
        const HTLEFT: isize = 10;
        const WM_MOUSEMOVE: u32 = 0x0200;
        // A mouse message in the high word, as Wine sends it.
        let client = (WM_MOUSEMOVE as isize) << 16 | 1;
        assert!(hides(true, WM_SETCURSOR, client, || true));
        assert!(!hides(true, WM_SETCURSOR, client, || false));
        assert!(!hides(true, WM_SETCURSOR, HTCAPTION, || true));
        assert!(!hides(true, WM_SETCURSOR, HTLEFT, || true));
        assert!(!hides(true, WM_MOUSEMOVE, client, || true));
        assert!(!hides(false, WM_SETCURSOR, client, || true));
        // The foreground is not asked for other messages.
        assert!(!hides(true, WM_MOUSEMOVE, client, || unreachable!()));
    }

    #[test]
    fn the_switch_keeps_the_arrow_only_when_asked() {
        assert!(hide_on(None) && hide_on(Some("1")) && hide_on(Some("")));
        assert!(!hide_on(Some("0")) && !hide_on(Some(" off ")));
    }
}
