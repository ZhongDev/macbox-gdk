//! A title DLL's AMD-only loops are prepared as it is mapped, as the
//! executable's are: a synthetic DLL with a `clzero` clearing loop.
#![cfg(windows)]

/// A minimal PE32+ DLL: no imports or relocations, one code section at
/// RVA 0x1000 holding `code`, preferred at `base`.
fn dll(code: &[u8], base: u64) -> Vec<u8> {
    let mut d = vec![0u8; 0x200];
    d[0..2].copy_from_slice(b"MZ");
    d[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    d[0x40..0x44].copy_from_slice(b"PE\0\0");
    d[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
    d[0x46..0x48].copy_from_slice(&1u16.to_le_bytes()); // one section
    d[0x54..0x56].copy_from_slice(&240u16.to_le_bytes()); // optional header
    d[0x56..0x58].copy_from_slice(&0x2022u16.to_le_bytes()); // DLL, executable, large addresses
    let opt = 0x58;
    d[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
    d[opt + 4..opt + 8].copy_from_slice(&0x200u32.to_le_bytes()); // size of code
    d[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes()); // base of code
    d[opt + 24..opt + 32].copy_from_slice(&base.to_le_bytes());
    d[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // section alignment
    d[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // file alignment
    d[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes()); // OS 6.0
    d[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes()); // subsystem 6.0
    d[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes()); // size of image
    d[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // size of headers
    d[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes()); // GUI
    d[opt + 72..opt + 80].copy_from_slice(&0x10_0000u64.to_le_bytes());
    d[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes());
    d[opt + 88..opt + 96].copy_from_slice(&0x10_0000u64.to_le_bytes());
    d[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes());
    d[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    let sec = opt + 240;
    d[sec..sec + 5].copy_from_slice(b".text");
    d[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes()); // virtual size
    d[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
    d[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // raw size
    d[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // raw offset
    d[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // code, RX
    let mut body = code.to_vec();
    body.resize(0x200, 0xcc);
    d.extend_from_slice(&body);
    d
}

#[test]
fn a_title_dlls_clzero_loops_are_translated_where_the_host_lacks_clzero() {
    // clzero; add rax, 0x40; cmp rax, r10; jb; ret
    let code = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4, 0xc3,
    ];
    let title = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    std::fs::write(title.path().join("loops.dll"), dll(&code, 0x7_7340_0000)).unwrap();
    let wanted = |_: &str| true;
    let loaded = gdk_loader::load_title_dll("loops.dll", title.path(), cache.path(), &wanted)
        .expect("loading the synthetic DLL");
    let [(name, image)] = &loaded[..] else {
        panic!("{} images", loaded.len());
    };
    assert_eq!(name, "loops.dll");
    let at = (image.base() + 0x1000) as *const u8;
    // SAFETY: the DLL's mapped code section.
    let first = unsafe { at.read() };
    if gdk_loader::host_supports_clzero() {
        assert_eq!(first, 0x0f, "a host with clzero keeps it");
        return;
    }
    assert_eq!(first, 0xe9, "the loop jumps to its translation");
    // Run it: from 3 bytes into a line, three lines cleared.
    #[repr(align(64))]
    struct Lines([u8; 256]);
    let mut lines = Lines([0xff; 256]);
    let start = lines.0.as_mut_ptr() as u64 + 3;
    let end: u64;
    // SAFETY: the translated loop clears the lines from `start` up to
    // `start + 130`, ours, and touches rax and the flags only.
    unsafe {
        std::arch::asm!("call {f}", f = in(reg) at, inout("rax") start => end,
            in("r10") start + 130, clobber_abi("system"))
    };
    assert_eq!(end, start + 192);
    assert!(lines.0[..192].iter().all(|&b| b == 0));
    assert!(lines.0[192..].iter().all(|&b| b == 0xff));
}
