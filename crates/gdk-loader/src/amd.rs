//! The load-time passes over AMD-only instructions, for every title image:
//! the executable (`apps/gdk-run`) and each title DLL as [`crate::load`]
//! maps it, before any of its code runs.
//!
//! * `clwb` write-back loops: the `clwb` becomes a NOP
//!   ([`crate::nop_clwb_loops`]) where the host lacks `clwb`
//!   (`CPUID.(EAX=7,ECX=0):EBX[24]`; Rosetta and Intel CPUs before Ice Lake),
//!   or as `MACBOX_NOP_CLWB=0|1` says.
//! * `clzero` clearing loops become ordinary store loops
//!   ([`crate::translate_clear_loops_in_image`]) where the host lacks
//!   `clzero`, or as `MACBOX_TRANSLATE_CLZERO=0|1` says.
//!
//! Each loop pass left to the emulation costs an exception, tens of
//! microseconds under Wine on Rosetta. `MACBOX_AMD_DLLS=0` leaves the
//! title's DLLs to their traps, as before they were prepared too.

use gdk_pe::ImageInfo;

/// What [`prepare`] did to one image; `None` for a pass not run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Prepared {
    /// `clwb` loops made NOPs, and those refused (not vouched for by
    /// `.pdata`).
    pub clwb: Option<(usize, usize)>,
    /// `clzero` loops translated.
    pub clzero: Option<usize>,
}

/// Whether the host CPU has `clwb` (`CPUID.(EAX=7,ECX=0):EBX[24]`).
pub fn host_has_clwb() -> bool {
    let max = std::arch::x86_64::__cpuid(0).eax;
    max >= 7 && std::arch::x86_64::__cpuid_count(7, 0).ebx >> 24 & 1 != 0
}

/// A switch's value: `0` off, `1` on, anything else `default`.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

fn nop_clwb() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        decide(
            std::env::var("MACBOX_NOP_CLWB").ok().as_deref(),
            !host_has_clwb(),
        )
    })
}

fn translate_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        decide(
            std::env::var("MACBOX_TRANSLATE_CLZERO").ok().as_deref(),
            !crate::host_supports_clzero(),
        )
    })
}

/// Whether title DLLs get [`prepare`] too (`MACBOX_AMD_DLLS`, default on).
pub(crate) fn dlls() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| decide(std::env::var("MACBOX_AMD_DLLS").ok().as_deref(), true))
}

/// Runs the passes the switches and the host call for on the image mapped
/// at `base`. Before any of its code runs.
pub fn prepare(base: usize, info: &ImageInfo) -> Prepared {
    prepare_with(base, info, nop_clwb(), translate_clzero())
}

fn prepare_with(base: usize, info: &ImageInfo, clwb: bool, clzero: bool) -> Prepared {
    Prepared {
        clwb: clwb.then(|| crate::nop_clwb_loops(base as u64, info)),
        clzero: clzero.then(|| crate::translate_clear_loops_in_image(base, info)),
    }
}

impl Prepared {
    /// The start-up report's lines for it.
    pub fn lines(&self) -> [String; 2] {
        [
            match self.clwb {
                Some((patched, refused)) => format!(
                    "clwb loops     {patched} made NOPs ({refused} refused: not in a .pdata or padded leaf function)"
                ),
                None => "clwb loops     left as they are".to_owned(),
            },
            match self.clzero {
                Some(n) => format!("clzero loops   {n} translated"),
                None => "clzero loops   left as they are".to_owned(),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_override_the_host() {
        assert!(!decide(Some("0"), true));
        assert!(decide(Some("1"), false));
        assert!(decide(None, true) && !decide(Some(""), false));
    }

    #[test]
    fn the_host_says_whether_it_has_clwb() {
        // Under Rosetta it has not; on other CPUs either answer is right.
        println!("clwb: {}", host_has_clwb());
    }

    #[test]
    fn a_dlls_clzero_and_clwb_loops_are_prepared() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // A DLL's code: a clzero loop (clzero; add rax, 0x40; cmp rax, r10;
        // jb), then ret.
        let code = [
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4, 0xc3,
        ];
        // SAFETY: a fresh page of ours, filled before it is made executable.
        let page = unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            std::ptr::write_bytes(page, 0xcc, 0x1000);
            page.copy_from_nonoverlapping(code.as_ptr(), code.len());
            assert_ne!(
                VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut 0),
                0
            );
            page
        };
        let info = ImageInfo {
            machine: 0x8664,
            characteristics: 0x2000, // IMAGE_FILE_DLL
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: page as u64,
            size_of_image: 0x1000,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![gdk_pe::SectionInfo {
                name: ".text".to_owned(),
                rva: 0,
                virtual_size: 0x40,
                file_offset: 0,
                file_size: 0x40,
                characteristics: gdk_pe::layout::section_flags::MEM_EXECUTE,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            exception_table: None,
            has_load_config: false,
            codeview: None,
        };
        assert!(info.is_dll());
        let done = prepare_with(page as usize, &info, true, true);
        assert_eq!(
            done,
            Prepared {
                clwb: Some((0, 0)),
                clzero: Some(1)
            }
        );
        // The loop now jumps to its translation.
        // SAFETY: inside the page.
        assert_eq!(unsafe { page.read() }, 0xe9);
        // Run it: three lines cleared from an unaligned start.
        #[repr(align(64))]
        struct Lines([u8; 256]);
        let mut lines = Lines([0xff; 256]);
        let start = lines.0.as_mut_ptr() as u64 + 3;
        let end: u64;
        // SAFETY: the translated loop clears the lines from `start` below
        // `start + 130`, ours; it touches rax and the flags only.
        unsafe {
            std::arch::asm!("call {f}", f = in(reg) page, inout("rax") start => end,
                in("r10") start + 130, clobber_abi("system"))
        };
        assert_eq!(end, start + 192);
        assert!(lines.0[..192].iter().all(|&b| b == 0));
        assert!(lines.0[192..].iter().all(|&b| b == 0xff));
        assert_eq!(
            prepare_with(page as usize, &info, false, false),
            Prepared::default()
        );
        // SAFETY: ours; the translation's pool stays (it is the image's).
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    }
}
