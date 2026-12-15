//! Translating a shader does not wait for the process's loader lock, which a
//! thread that starts or loads a DLL holds.

use std::sync::mpsc::channel;
use std::time::Duration;

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

type Lock = unsafe extern "system" fn(u32, *mut u32, *mut usize) -> i32;
type Unlock = unsafe extern "system" fn(u32, usize) -> i32;

/// ntdll's calls that take the loader lock and give it back.
fn loader_lock() -> (Lock, Unlock) {
    // SAFETY: ntdll is always loaded, the names end with a NUL, and the types
    // are the calls' documented ones.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        let lock = GetProcAddress(ntdll, c"LdrLockLoaderLock".as_ptr().cast());
        let unlock = GetProcAddress(ntdll, c"LdrUnlockLoaderLock".as_ptr().cast());
        (
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Lock>(lock.expect("LdrLockLoaderLock")),
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Unlock>(unlock.expect("LdrUnlockLoaderLock")),
        )
    }
}

/// While another thread holds the lock, the options are there and a shader
/// goes through its translation (this one is refused, for it is none). The
/// cached options are the ones worked out anew.
#[test]
fn a_translation_does_not_wait_for_the_loader_lock() {
    let translate = || super::translate(b"no container", None).0.is_err();
    assert!(translate(), "switches and caches are read once first");
    assert_eq!(crate::runtime_options(), crate::shader_cache::runtime_options());
    let (lock, unlock) = loader_lock();
    let ((held_tx, held), (release, released)) = (channel(), channel::<()>());
    let ((up_tx, up), (go, gone), (done_tx, done)) = (channel(), channel::<()>(), channel());
    let in_time = std::thread::scope(|s| {
        s.spawn(move || {
            up_tx.send(()).unwrap();
            gone.recv().unwrap();
            let refused = (0..100).all(|_| translate());
            let _ = done_tx.send(refused);
        });
        // It runs before the lock is held: starting takes it.
        up.recv().unwrap();
        s.spawn(move || {
            let (mut state, mut cookie) = (0, 0);
            // SAFETY: both point at live variables; given back below by the
            // same thread.
            assert_eq!(unsafe { lock(0, &mut state, &mut cookie) }, 0);
            held_tx.send(()).unwrap();
            let _ = released.recv();
            // SAFETY: the cookie is this thread's.
            assert_eq!(unsafe { unlock(0, cookie) }, 0);
        });
        held.recv().unwrap();
        go.send(()).unwrap();
        let in_time = done.recv_timeout(Duration::from_secs(5));
        release.send(()).unwrap();
        in_time
    });
    assert_eq!(in_time, Ok(true), "the translation waited for the loader lock");
}
