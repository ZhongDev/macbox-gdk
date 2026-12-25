//! The title's main thread, which Rust's std starts, counts as the title's.
#![cfg(windows)]

use std::os::windows::io::AsRawHandle;

#[test]
fn the_main_thread_starts_in_the_title() {
    use windows_sys::Wdk::System::Threading::{
        NtQueryInformationThread, ThreadQuerySetWin32StartAddress,
    };
    // A program every host has stands in for the title; its entry point
    // returns at once.
    let system = std::path::PathBuf::from(std::env::var_os("SystemRoot").unwrap());
    let exe = std::fs::read(system.join(r"System32\cmd.exe")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let image = gdk_loader::load(&gdk_loader::prepare(&exe).unwrap(), dir.path()).unwrap();
    let (base, rva) = (image.base(), image.info().entry_rva);
    let ret = [0x31, 0xC0, 0xC3]; // xor eax, eax; ret
    // SAFETY: the mapped image's own code.
    let original = unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, 3) }.to_vec();
    assert!(gdk_loader::patch_code(base as u64, rva, &original, &ret));

    // SAFETY: its code imports nothing and has no other DLLs.
    let main = unsafe { std::sync::Arc::new(image).spawn_main(Vec::new()) }.unwrap();
    while !main.is_finished() {
        std::thread::yield_now();
    }
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    let status = unsafe {
        NtQueryInformationThread(
            main.as_raw_handle().cast(),
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    assert_eq!((status, start), (0, base + rva as usize));
    assert!(gdk_loader::in_title_image(start));
    assert_eq!(main.join().unwrap().unwrap(), 0);
}
