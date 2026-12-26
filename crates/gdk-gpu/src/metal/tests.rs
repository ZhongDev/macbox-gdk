//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (MACBOX_METAL_DLL, WINEDLLPATH, MACBOX_MSC_LIB; the Wine test runner sets
//! them via tools/macos/test-metal.sh). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

// Conservative rasterization's stand-in against an exact answer.
#[cfg(macbox_dxc_metal)]
mod conservative;
#[cfg(macbox_dxc_metal)]
mod gpu_produced_indirect;
// mac: HDR10 output's present pass (`crate::hdr`).
mod hdr;
#[cfg(macbox_dxc_metal)]
pub(crate) mod helper_lanes;
#[cfg(macbox_dxc_metal)]
mod image_atomics;
#[cfg(macbox_dxc_metal)]
mod quad_mask;
#[cfg(macbox_dxc_metal)]
mod paired_waves;
#[cfg(macbox_dxc_metal)]
mod split_wave_lds;
#[cfg(macbox_dxc_metal)]
mod valu_lanes;
#[cfg(macbox_dxc_metal)]
mod float_exact;
#[cfg(macbox_dxc_metal)]
mod float_atomics;
// Wide title-memory loads that wrap (`Options::bvh_wide_shift`).
mod wide_wrap;
#[cfg(macbox_dxc_metal)]
mod wide_atomics;

pub(super) fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
pub(super) struct Memory {
    pub(super) at: *mut u8,
    pub(super) len: usize,
}

impl Memory {
    pub(super) fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

/// A title's `VirtualFree` of a whole allocation unwraps every wrap in it,
/// not only one starting at its base: pieces committed and wrapped apart,
/// and a window `cover_committed` placed inside. Wine gives freed addresses
/// fresh pages while a wrap keeps the old ones for the GPU, so a wrap left
/// behind would take the GPU's writes to the same addresses committed
/// again, and the CPU would read zeros there.
#[test]
fn a_title_free_unwraps_its_whole_allocation_and_memory_there_again_sees_the_gpu() {
    let Some(m) = bridge("a_title_free_unwraps_its_whole_allocation_and_memory_there_again_sees_the_gpu") else {
        return;
    };
    const P: usize = 1 << 16;
    let commit = |at: usize, len: usize| {
        // SAFETY: inside our reservation.
        assert_eq!(unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize, at);
    };
    // SAFETY: a fresh reservation, freed below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 8 * P, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    let before = memory::counts().1;
    commit(base + P, 2 * P);
    memory::wrap(base + P, 2 * P);
    commit(base + 4 * P, 2 * P);
    memory::wrap(base + 4 * P, 2 * P);
    commit(base + 7 * P, P);
    assert!(memory::cover_committed((base + 7 * P + 16) as u64, 256));
    assert_eq!(memory::counts().1, before + 3);
    assert_eq!(crate::title_memory_freed(base, 0), Some((base, 8 * P)));
    assert!(memory::range_unwrapped(base, base + 8 * P), "a wrap outlived the free");
    assert_eq!(memory::counts().1, before);
    // SAFETY: ours, no longer used.
    assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);

    // The same addresses reserved and committed again, as the title does.
    // SAFETY: a fresh reservation at addresses just freed, freed below.
    let again = unsafe { VirtualAlloc(base as *const _, 8 * P, MEM_RESERVE, PAGE_READWRITE) } as usize;
    if again != base {
        println!("the addresses were taken meanwhile; the second half did not run");
        return;
    }
    commit(base + P, 2 * P);
    memory::wrap(base + P, 2 * P);
    let place = memory::translate((base + P) as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, place.offset, 4096, 0xcd);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    // SAFETY: committed, and the GPU is done.
    let b = unsafe { std::slice::from_raw_parts((base + P) as *const u8, 4096) };
    assert!(b.iter().all(|&x| x == 0xcd), "the GPU wrote other pages: {:x?}", &b[..8]);
    memory::unwrap(base + P, 2 * P);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

/// A fresh reservation drops a wrap still over its addresses (memory freed
/// without the runtime seeing), so a commit there wraps the new pages
/// instead of keeping the old wrap of the same start and length.
#[test]
fn a_fresh_reservation_drops_wraps_of_freed_memory() {
    if bridge("a_fresh_reservation_drops_wraps_of_freed_memory").is_none() {
        return;
    }
    const P: usize = 1 << 16;
    // SAFETY: a fresh allocation, freed below behind the wrap's back.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    memory::wrap(base, 2 * P);
    let old = memory::translate(base as u64, 16).expect("wrapped").wrap_id;
    // SAFETY: ours; freed as the C heap frees, with no hook.
    assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    // SAFETY: the same addresses, free now.
    let again = unsafe { VirtualAlloc(base as *const _, 2 * P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if again != base {
        memory::unwrap(base, 2 * P);
        println!("the addresses were taken meanwhile; the test did not run");
        return;
    }
    crate::title_memory_reserved(base, 2 * P);
    assert!(memory::range_unwrapped(base, base + 2 * P), "the stale wrap stayed");
    memory::wrap(base, 2 * P);
    let new = memory::translate(base as u64, 16).expect("wrapped again").wrap_id;
    assert_ne!(new, old, "the old wrap was kept");
    memory::unwrap(base, 2 * P);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

/// A wait for a serial ends with the completion word there too, not only the
/// GPU's event: the completion thread pays by the word, and would ask again
/// and again until it moved. A wait for a serial that never comes still ends
/// at its time limit.
#[test]
fn a_wait_ends_with_the_completion_word_at_its_serial() {
    let Some(m) = bridge("a_wait_ends_with_the_completion_word_at_its_serial") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut serial = 0;
    let mut behind = 0;
    for i in 0..200u8 {
        let mut s = Stream::default();
        s.fill(w.handle, 0, 4096, i);
        serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        behind += u32::from(m.completed() < serial);
    }
    assert_eq!(behind, 0, "waits that ended before the completion word moved");
    let start = Instant::now();
    assert!(m.wait(serial + 1000, Duration::from_millis(50)) < serial + 1000);
    let took = start.elapsed();
    assert!(took >= Duration::from_millis(40) && took < Duration::from_secs(2), "waited {took:?}");
    m.release(w.handle);
}

/// The converter's compatibility flags by GPU family and
/// `MACBOX_METAL_FAST_IR` level, and `MACBOX_METAL_IR_FLAGS`, a whole mask
/// that replaces them when it is a number (so bounds checks, bit 1, can be
/// turned on alone), and is ignored otherwise.
#[test]
fn converter_flags_follow_the_family_and_level_unless_a_whole_mask_is_set() {
    let Some(m) = bridge("converter_flags_follow_the_family_and_level_unless_a_whole_mask_is_set") else { return };
    let flags = |family, fast, whole| m.ir_flags(family, fast, whole).flags;
    // Bounds checks 1 go at level 1; at level 2, positions inf to NaN 2,
    // position invariance 16, sample NaN to zero 32 and 0x100 too. LOD
    // bias 8 and sample NaN to zero below Apple 10, 0x100 below Apple 8.
    let expected = [
        (1010, [0x697, 0x696, 0x684]),
        (1009, [0x6bf, 0x6be, 0x68c]),
        (1008, [0x6bf, 0x6be, 0x68c]),
        (1007, [0x7bf, 0x7be, 0x68c]),
    ];
    for (family, masks) in expected {
        for (fast, mask) in masks.into_iter().enumerate() {
            assert_eq!(flags(family, fast as i32, None), mask, "Apple {} at level {fast}", family - 1000);
            assert_eq!(flags(family, fast as i32, Some("")), mask, "empty is unset");
        }
        // The whole mask, at any level, in any base strtoull reads.
        for fast in 0..3 {
            assert_eq!(flags(family, fast, Some("0x697")), 0x697);
            assert_eq!(flags(family, fast, Some("1687")), 0x697);
            assert_eq!(flags(family, fast, Some("0")), 0);
        }
        for junk in ["bounds", "-1", "0x69z", " 0x697", "0x697 ", "99999999999999999999999"] {
            assert_eq!(flags(family, 1, Some(junk)), masks[1], "{junk:?} is not a mask");
        }
    }
    // This process converts with what its environment gives.
    let a = m.ir_flags(0, 0, None);
    assert!((1001..=1010).contains(&a.device_family), "family {}", a.device_family);
    // A later GPU has all of the last known family, and is told apart.
    assert!(a.later == 0 || a.later == 1 && a.device_family == 1010, "{a:?}");
    assert_eq!((m.gpu_family(), m.later_family()), (a.device_family, a.later == 1));
    let whole = std::env::var("MACBOX_METAL_IR_FLAGS").ok();
    let fast = std::env::var("MACBOX_METAL_FAST_IR").ok().filter(|v| !v.is_empty()).map_or(1, |v| {
        // atoi: leading digits, else 0.
        let digits: String = v.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().unwrap_or(0)
    });
    assert_eq!(a.live, flags(a.device_family as u32, fast, whole.as_deref()), "this process's flags");
}

/// A submit whose command buffer fails is counted and raises the event to
/// its serial, as a failed or ignored one may never signal it: a wait for
/// that serial ends signalled, and an earlier failure settled late does not
/// lower the event.
#[test]
fn a_failed_submit_raises_the_event_to_its_serial() {
    let Some(m) = bridge("a_failed_submit_raises_the_event_to_its_serial") else { return };
    let start = Instant::now();
    let a = m.fail_serials(7, 3);
    assert_eq!(a.after_first, 7, "the event after the failed serial 7");
    assert_eq!(a.after_second, 7, "serial 3 settled late lowered the event");
    assert_eq!(a.woke, 1, "the wait for serial 7 ran out");
    assert!(start.elapsed() < Duration::from_secs(4), "the wait took {:?}", start.elapsed());
    assert_eq!(a.counted, 2);
    // The bridge's own event and error count are not touched.
    assert_eq!(m.errors(), 0);
}

/// binding-test.hlsl: MacBox's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(macbox_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The pipeline archive across processes: an empty cache gets a shard; a
/// fresh process on that cache finds the pipeline in it; new pipelines of a
/// later process go to new shards, which leave the earlier shard as it was,
/// and the next process finds every pipeline; a save refused as a whole is
/// split, and every pipeline of it is found by the next process; a cache
/// where the shard cannot be put in place reports that and still runs the
/// pipeline.
/// Each phase is this test again in a child process, as the bridge reads its
/// cache once per process.
#[cfg(macbox_dxc_metal)]
#[test]
fn pipeline_archive_shards_are_written_then_hit_and_their_failures_reported() {
    const NAME: &str = "pipeline_archive_shards_are_written_then_hit_and_their_failures_reported";
    if let Ok(phase) = std::env::var(ARCHIVE_PHASE) {
        archive_phase(&phase);
        return;
    }
    let Some(m) = bridge(NAME) else { return };
    match m.compute_pipeline(BINDING, false) {
        Ok(p) => m.release(p.handle),
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {NAME}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    }
    // Outside the source tree (and the Wine prefix inside it), unique per run.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = format!(r"Z:\tmp\macbox-archive-test-{}-{nanos}", std::process::id());
    let (good, blocked) = (format!(r"{root}\good"), format!(r"{root}\blocked"));
    for dir in [&good, &blocked] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let exe = std::env::current_exe().unwrap();
    let mut outcome = Ok(());
    let (split, end) = (format!(r"{root}\split"), format!(r"{root}\end"));
    std::fs::create_dir_all(&split).unwrap();
    std::fs::create_dir_all(&end).unwrap();
    // The bridge's test hook: the split phase's first save of two or more
    // pipelines is refused once.
    let refuse = format!(r"{split}\macbox-test-archive-refuse-once");
    std::fs::write(&refuse, b"").unwrap();
    let mut last = "";
    for (phase, cache) in [
        ("write", &good),
        ("hit", &good),
        ("grow", &good),
        ("hit-all", &good),
        // The folder under the name it had before it carried the converter:
        // it is renamed, and its shards serve as they did.
        ("hit-all", &good),
        ("split", &split),
        ("split-hit", &split),
        ("blocked", &blocked),
        ("end", &end),
    ] {
        let renamed = (phase == last).then(|| {
            let folder = cache_folder(cache);
            let name = folder.file_name().unwrap().to_string_lossy().into_owned();
            let (old, _) = name.rsplit_once("-m").expect("the name carries the converter");
            let old = folder.with_file_name(old);
            std::fs::rename(&folder, &old).unwrap();
            (folder, old)
        });
        last = phase;
        let out = std::process::Command::new(&exe)
            .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
            .env(ARCHIVE_PHASE, phase)
            .env("MACBOX_METAL_CACHE", cache)
            .output()
            .unwrap();
        if phase == "split" {
            std::fs::remove_file(&refuse).unwrap();
        }
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if !out.status.success() || !text.contains("1 passed") {
            outcome = Err(format!("phase {phase} failed:\n{text}"));
            break;
        }
        if let Some((folder, old)) = renamed
            && (!folder.exists() || old.exists())
        {
            outcome = Err(format!("{old:?} was not taken over as {folder:?}:\n{text}"));
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    outcome.unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(macbox_dxc_metal)]
const ARCHIVE_PHASE: &str = "MACBOX_TEST_ARCHIVE_PHASE";

/// The bridge's own folder in the cache (named for the GPU family, the
/// converter's flags and the converter).
#[cfg(macbox_dxc_metal)]
fn cache_folder(cache: &str) -> std::path::PathBuf {
    std::fs::read_dir(cache)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("metal-cache-")))
        .expect("the bridge made its cache folder")
}

/// One phase of the archive test, in a child process with its own cache.
#[cfg(macbox_dxc_metal)]
fn archive_phase(phase: &str) {
    let draw = || draw_triangle("archive phase", false, None, format::mtl::RGBA8_UNORM);
    let m = metal().expect("the child has the bridge");
    let cache = std::env::var("MACBOX_METAL_CACHE").unwrap();
    let folder = cache_folder(&cache);
    let shard = folder.join("pipelines.metallib");
    let before = m.archive_stats(false);
    assert_eq!(before.enabled, 1, "{before:?}");
    match phase {
        "write" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            let after = m.archive_stats(true);
            assert!(after.shards_written >= 1, "no shard was written: {after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            assert!(std::fs::metadata(&shard).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {shard:?}");
        }
        "hit" => {
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            draw();
            let after = m.archive_stats(false);
            assert!(after.hits > before.hits, "the pipeline was not found in the shard: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "grow" => {
            // Two saves in one process, the first of a pipeline of the loaded
            // shard's kind: each writes a new shard, and the loaded one is
            // left as it was (it used to be reopened and packed again).
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            let first = std::fs::read(&shard).unwrap();
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            let after = m.archive_stats(true);
            assert!(after.hits > before.hits, "the loaded shard's pipeline was missed: {after:?}");
            assert_eq!(after.shards_written, 1, "{after:?}");
            draw_triangle("archive phase", true, None, format::mtl::RGBA8_UNORM);
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 2, "{after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            // Nothing new: no shard.
            assert_eq!(m.archive_stats(true).shards_written, 2);
            assert!(std::fs::read(&shard).unwrap() == first, "the loaded shard was written again");
            for name in ["pipelines-01.metallib", "pipelines-m-00.metallib"] {
                let path = folder.join(name);
                assert!(std::fs::metadata(&path).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {path:?}");
            }
        }
        "hit-all" => {
            assert_eq!(before.shards_loaded, 3, "{before:?}");
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            draw_triangle("archive phase", true, None, format::mtl::RGBA8_UNORM);
            let after = m.archive_stats(false);
            assert!(after.hits >= before.hits + 3, "a pipeline was not found in the shards: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "split" => {
            // Two pipelines in one save, refused together once (the test
            // hook, as gpuarchiver refuses a batch for one pipeline): split,
            // each is kept in a shard of its own.
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            let after = m.archive_stats(true);
            assert_eq!(after.save_failures, 1, "{after:?}");
            assert_eq!(after.shards_written, 2, "{after:?}");
            for name in ["pipelines.metallib", "pipelines-01.metallib"] {
                let path = folder.join(name);
                assert!(std::fs::metadata(&path).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {path:?}");
            }
        }
        "split-hit" => {
            assert_eq!(before.shards_loaded, 2, "{before:?}");
            draw();
            draw_triangle("archive phase", false, None, format::mtl::RGB10A2_UNORM);
            let after = m.archive_stats(false);
            assert!(after.hits >= before.hits + 2, "a pipeline of the split save was lost: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "blocked" => {
            // A folder where the shard goes: writing it fails at the rename.
            std::fs::create_dir(&shard).unwrap();
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(after.rename_failures + after.save_failures > 0, "the failed write went unreported: {after:?}");
            // Rendering goes on after the failure.
            draw();
        }
        "end" => {
            // The save at the end of a run: nothing without new pipelines
            // or for a few, and the shard without its usual 30 s for more.
            let save = |written| {
                let since = std::time::Instant::now();
                crate::pipeline::save_pipeline_cache();
                assert!(since.elapsed() < Duration::from_secs(4), "it took {:?}", since.elapsed());
                let after = m.archive_stats(false);
                assert_eq!((after.shards_written, shard.exists()), (written, written > 0), "{after:?}");
            };
            save(0);
            draw();
            save(0);
            (0..7).for_each(|_| draw());
            save(1);
        }
        _ => panic!("unknown phase {phase}"),
    }
}

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[cfg(macbox_dxc_metal)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

#[cfg(macbox_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

/// The same shader built with no root signature, given one by
/// `gdk_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let linear = gdk_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![RootSampler { sampler: linear, filter: 0x15, register: 0, space: 0, visibility: Visibility::All }],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

#[cfg(macbox_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(macbox_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // A 4x4 texture of 1.5 everywhere: any filter gives 1.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, each root view's GPU address, then the static
    // samplers' table (`descriptor::metal::static_sampler_table`), here the
    // sampler heap's one entry. A shader that takes its static sampler from
    // the table read a null pointer without it; whether one does is the
    // converter's choice.
    let mut arguments = [0u8; 128];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    arguments[112..120].copy_from_slice(&(ws.gpu + 3 * std::mem::size_of::<Entry>() as u64).to_le_bytes());
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 7 * i + 10 + 100 + 1000, "output {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(macbox_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 target, from its vertex
/// program or (with `mesh`) its mesh program, with each stage given its
/// root signature as the backend gives it, and checks every pixel took the
/// pixel program's colour from its user data. With `record` the mesh
/// program runs from one indirect mesh record of those groups. `declared`
/// is the pipeline's colour format: RGBA8 draws into an RGBA8 target;
/// RGB10A2 draws, with the same pipeline, into RG11B10 float, RGBA8,
/// RGB10A2 and RG11B10 float targets in turn, as console hardware converts
/// the export to the target's format, and checks each target's bits.
#[cfg(macbox_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool, record: Option<[u32; 3]>, declared: u64) {
    use format::mtl::{RG11B10_FLOAT, RGB10A2_UNORM, RGBA8_UNORM};
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = declared;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Away from the pipeline's format and back, with the same pipeline.
    let formats: &[u64] = if declared == RGB10A2_UNORM { &[RG11B10_FLOAT, RGBA8_UNORM, RGB10A2_UNORM, RG11B10_FLOAT] } else { &[declared] };
    // Exact in every format: 1 and 0.
    let colour = if declared == RGB10A2_UNORM { [1.0f32, 0.0, 1.0, 1.0] } else { [0.25, 0.5, 0.75, 1.0] };
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let record_memory = Memory::new(1 << 16);
    let mut record_wrap = None;
    for &format in formats {
        // Shader read, render target; shared, so the CPU reads it back.
        let target = m
            .texture(TextureArgs { kind: 2, format, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        match (mesh, record) {
            (true, None) => s.draw_mesh([1, 1, 1], pipeline.threads),
            (true, Some(groups)) => {
                record_memory.words()[..3].copy_from_slice(&groups);
                let w = *record_wrap.get_or_insert_with(|| m.wrap(record_memory.at, record_memory.len).expect("wrap"));
                s.indirect(stream::Indirect::Mesh { threads: pipeline.threads }, (w.handle, 0), 12, 1, None, 1 << 20);
            }
            (false, _) => s.draw(TRIANGLE, 0, 3, 1, 0),
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        if declared == RGB10A2_UNORM {
            let want: u32 = match format {
                // 1.0 as 11- and 10-bit floats in red and blue, 0 in green
                RG11B10_FLOAT => 0x1e0 << 22 | 0x3c0,
                RGB10A2_UNORM => 3 << 30 | 1023 << 20 | 1023,
                _ => u32::from_le_bytes([255, 0, 255, 255]),
            };
            let wrong = pixels.chunks(4).filter(|p| *p != want.to_le_bytes()).count();
            assert_eq!(wrong, 0, "Metal format {format}: {wrong} of 4096 pixels are not {want:#010x}; the first is {:02x?}", &pixels[..4]);
        } else {
            let want = [64u8, 128, 191, 255];
            let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
            assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        }
        m.release(target.handle);
    }
    for h in [pipeline.handle].into_iter().chain(record_wrap.map(|w| w.handle)) {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    for declared in [format::mtl::RGBA8_UNORM, format::mtl::RGB10A2_UNORM] {
        draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false, None, declared);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    for declared in [format::mtl::RGBA8_UNORM, format::mtl::RGB10A2_UNORM] {
        draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true, None, declared);
    }
}

/// An indirect mesh record of one group in x and none in y or z draws the
/// triangle: a console's mesh dispatch is one-dimensional, so y and z are
/// not counts and the record runs its x groups.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_mesh_record_with_no_y_or_z_groups_still_runs_its_x_groups() {
    draw_triangle("a_mesh_record_with_no_y_or_z_groups_still_runs_its_x_groups", true, Some([1, 0, 0]), format::mtl::RGBA8_UNORM);
}

/// Mesh records of 65,535 x groups and no y or z groups each cost their
/// groups times 128 of the budget (2^27): sixteen fit, and the seventeenth
/// takes what is left of it and runs none. Each group adds the triangle
/// once to a 1x1 float target, so the pixel is the groups that ran:
/// 16 x 65,535, where a record charged nothing would give 17 x 65,535.
#[cfg(macbox_dxc_metal)]
#[test]
fn mesh_records_with_no_y_or_z_groups_are_charged_their_x_groups() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "mesh_records_with_no_y_or_z_groups_are_charged_their_x_groups";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first = with_root_signature(DRAW_MS, &layout.for_stage(Visibility::Mesh).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA32_FLOAT: u64 = 125;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA32_FLOAT;
    // One, one, add: each group adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Mesh(&first), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [1, 1, 1]);
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 1, height: 1, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    const RECORDS: u32 = 17;
    for i in 0..RECORDS as usize {
        memory.words()[i * 3..i * 3 + 3].copy_from_slice(&[65_535, 0, 0]);
    }
    let colour = [1.0f32; 4];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (1, 1), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 1, 1]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.indirect(stream::Indirect::Mesh { threads: pipeline.threads }, (w.handle, 0), 12, RECORDS, None, 1 << 20);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixel_bytes = [0u8; 16];
    m.texture_region(target.handle, false, (1, 1), pixel_bytes.as_mut_ptr(), 16);
    let ran = f32::from_le_bytes(pixel_bytes[..4].try_into().unwrap());
    assert_eq!(ran, (16 * 65_535) as f32, "the groups that ran");
    for h in [target.handle, pipeline.handle, w.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer in title memory
/// with a stride of 12 (the stride comes with the draw's buffers); two
/// triangles cover the target's left half, every pixel checked.
#[cfg(macbox_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.vertex_buffers(&[(0, w.handle, 0, 12)]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// What a constant depth bias adds in 32-bit float depth on this GPU:
/// 2^(e-23) a step, e the exponent of the primitive's depth. So 256 times a
/// 16-bit depth's bias is the same distance at depths in 0.5..1 and less
/// nearer, which `GraphicsState::host_rasterizer` counts on.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_depth_bias_counts_in_float_steps_of_the_depth() {
    use gdk_shader::emit::root::{RootLayout, Visibility, with_root_signature};
    let name = "a_depth_bias_counts_in_float_steps_of_the_depth";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout { params: Vec::new(), samplers: Vec::new(), flags: RootLayout::flags_for(false) };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let depth_format = format::mtl::DEPTH32_FLOAT;
    let targets = RenderTargets { samples: 1, topology: 3, depth: depth_format, ..Default::default() };
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), None, &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let always = m.depth_state(DepthArgs { compare: 7, write: 1, ..Default::default() }).expect("depth state");
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    const STEP_16: f32 = 1.0 / 65536.0;
    for (z, bias, added) in [
        (0.75f32, 0.0f32, 0.0f32),
        (0.75, 10.0, 10.0 * STEP_16 / 256.0),
        (0.75, 2560.0, 10.0 * STEP_16),
        (0.75, -2560.0, -10.0 * STEP_16),
        (0.375, 2560.0, 5.0 * STEP_16),
        (0.1875, 2560.0, 2.5 * STEP_16),
    ] {
        let target = m
            .texture(TextureArgs { kind: 2, format: depth_format, width: 64, height: 64, usage: 1 | 4, storage: 2, ..Default::default() })
            .expect("depth");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[], Some((attachment, 0.0)), None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, always);
        s.raster(0, 0, 0, [bias, 0.0, 0.0], 0);
        // The program's depth is 0: the viewport's nearest.
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, z, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.draw(3, 0, 3, 1, 0);
        s.end_pass();
        s.barrier();
        s.download(target.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = f32::from_bits(memory.words()[32 * 64 + 32]);
        println!("depth {z}, bias {bias}: {:e} added, {added:e} expected", got - z);
        assert!((got - z - added).abs() <= 2.0 * f32::EPSILON * z, "depth {z}, bias {bias}: {got} is not {z} + {added}");
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(macbox_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(macbox_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = gdk_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped.
#[cfg(macbox_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(1 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

/// Title memory as the title's GPU heaps map it: 64 KiB views of one
/// section's pages out of physical order, each its own wrap
/// (`memory::wrap_slice`), so a page's physically next page holds other
/// memory. A translated program (`gdk_shader::emit`, through the page
/// table) loads sixteen dwords (`s_load_dwordx16`) from 24 bytes and four
/// (`global_load_dwordx4`) from 8 bytes before the end of such a view, and
/// stores four (`global_store_dwordx4`) 8 bytes before the end of another.
/// Split (`lower::pages`, the default), each dword reaches its own page:
/// the loads read the next view's first dwords, the store writes them, and
/// the pages physically after the first views stay as they were; also
/// with the loads read four dwords a call (`Options::wide_loads`). Left
/// whole (`Options::no_page_split`), what the dwords past the first view
/// reach is printed: 0 and dropped where the converter checks a raw
/// view's bounds, the physically next page where it does not.
#[test]
fn title_memory_accesses_across_views_mapped_apart_reach_each_page() {
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::emit::{self, Options};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, RootParam, RootType};
    const PAGE: usize = 64 << 10;
    const END: usize = PAGE / 4;
    let name = "title_memory_accesses_across_views_mapped_apart_reach_each_page";
    let Some(m) = bridge(name) else { return };
    if !crate::watch::rosetta() {
        println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
        return;
    }

    // GFX10: loads at s[2:3], stores at s[0:1], the loaded dwords out at s[4:5].
    let s_load = |op: u32, sdata: u32, sbase: u32| [0xF400_0000 | op << 18 | sdata << 6 | sbase >> 1, 0xFA00_0000];
    let global = |op: u32, vdst: u32, data: u32, saddr: u32, offset: u32| {
        [0xDC00_0000 | op << 18 | 2 << 14 | offset, data << 8 | saddr << 16 | vdst << 24]
    };
    let v_mov = |vdst: u32, src: u32| 0x7E00_0000 | vdst << 17 | 1 << 9 | src;
    let mut words = Vec::new();
    words.extend(s_load(4, 16, 2)); // s_load_dwordx16 s[16:31], s[2:3], 0
    words.push(v_mov(0, 128)); // v0 = 0
    words.extend(global(14, 5, 0, 2, 16)); // global_load_dwordx4 v[5:8], v0, s[2:3] offset:16
    for k in 0..4 {
        words.extend([v_mov(1 + k, 255), 0xC0DE_0001 + k]);
    }
    words.push(0xBF8C_0000); // s_waitcnt
    words.extend(global(30, 0, 1, 0, 0)); // global_store_dwordx4 v0, v[1:4], s[0:1]
    for k in 0..20 {
        let v = if k < 16 {
            words.push(v_mov(9, 16 + k));
            9
        } else {
            5 + k - 16
        };
        words.extend(global(28, 0, v, 4, 4 * k)); // global_store_dword v0, v, s[4:5] offset:4k
    }
    words.push(0xBF81_0000); // s_endpgm
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 10,
        layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 6, base_register: 0, user_data: 0, slot: 0 }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 6 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container = Container::parse(&empty_dxbc).expect("empty dxbc");
    let ir = gdk_shader::ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    // Section slices: the loads' views are 2 then 0, the store's 6 then 4;
    // 3 and 7 follow the first views physically.
    let section = crate::alias::MetalPhysicalHeap::new(8 * PAGE).expect("a physical section");
    let slices = section.cpu_address() as *mut u32;
    let (src, dst) = (Memory::new(2 * PAGE), Memory::new(2 * PAGE));
    for (mem, at) in [(&src, [2, 0]), (&dst, [6, 4])] {
        pages::name_buffer(mem.at as u64, mem.len as u64);
        for (k, slice) in at.into_iter().enumerate() {
            let view = mem.at as usize + k * PAGE;
            // SAFETY: our committed view; `section` outlives it (unwrapped below).
            assert!(unsafe { section.alias_view(view, slice * PAGE, PAGE) }, "alias view {k}");
            let (handle, offset, gpu) = section.slice(slice * PAGE);
            memory::wrap_slice(view, PAGE, handle, offset, gpu);
        }
    }
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    let bitmap = pages::bitmap().expect("the written-pages bitmap");
    let out = Memory::new(PAGE);
    memory::wrap(out.at as usize, out.len);
    pages::name_buffer(out.at as u64, out.len as u64);

    // SAFETY: the section's slice `k`, 64 KiB of our shared buffer.
    let slice = |k: usize| unsafe { std::slice::from_raw_parts_mut(slices.add(k * END), END) };
    let run_with = |no_page_split: bool, wide_loads: bool, bvh_record_lookup: bool| -> Vec<u32> {
        for (k, w) in src.words().iter_mut().enumerate() {
            *w = 0x5000_0000 + k as u32;
        }
        dst.words().fill(0);
        out.words().fill(0xdead);
        for (k, w) in slice(3).iter_mut().enumerate() {
            *w = 0x3333_0000 + k as u32;
        }
        slice(7).fill(0x7777_7777);
        let options = Options { no_page_split, wide_loads, bvh_record_lookup, ..Default::default() };
        let sh = emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("emit");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let program = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
        let pipeline = m.compute_pipeline(&program, false).expect("pipeline");
        let mut ud = vec![0u32; sh.user_data_dwords() as usize];
        let pointers = [dst.at as u64 + PAGE as u64 - 8, src.at as u64 + PAGE as u64 - 24, out.at as u64];
        for u in sh.user_data.iter().filter(|u| u.root == RootType::Constants) {
            let p = pointers[u.dword as usize / 2];
            ud[u.index as usize] = (p >> (32 * (u.dword % 2))) as u32;
        }
        let stage = &built.stages[0];
        let mut arguments = Vec::new();
        for i in 0..built.root.params.len() as u32 {
            if stage.user_data.is_some_and(|(p, _)| p == i) {
                arguments.extend(ud.iter().flat_map(|w| w.to_le_bytes()));
                continue;
            }
            let gpu = if stage.memory == Some(i) {
                table
            } else if stage.memory_dirty == Some(i) {
                bitmap
            } else {
                panic!("parameter {i} of {:?}", built.root.params);
            };
            arguments.resize(arguments.len().next_multiple_of(8), 0);
            arguments.extend(gpu.to_le_bytes());
        }
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        m.release(pipeline.handle);
        out.words()[..20].to_vec()
    };
    let run = |no_page_split: bool, wide_loads: bool| run_with(no_page_split, wide_loads, false);

    let want: Vec<u32> = (END - 6..END + 10).chain(END - 2..END + 2).map(|k| 0x5000_0000 + k as u32).collect();
    let loaded = run(false, false);
    assert_eq!(loaded, want, "split: the loads read each view's own page");
    // Four dwords a call (`Options::wide_loads`): the same dwords.
    assert_eq!(run(false, true), want, "split, wide: the loads read each view's own page");
    // Mac (`Options::bvh_record_lookup`, `lower::record`): the vector load
    // lies in the scalar load's page, the record's, with its last bytes on
    // the next page, a view mapped apart: they come through the split, not
    // past the record's view (where the section's slice 3 lies).
    for wide in [false, true] {
        assert_eq!(run_with(false, wide, true), want, "split, wide {wide}, record lookup: the loads read each view's own page");
    }
    let stored = &dst.words()[END - 2..END + 2];
    assert_eq!(stored, [0xC0DE_0001, 0xC0DE_0002, 0xC0DE_0003, 0xC0DE_0004], "split: the store");
    assert!(dst.words()[END + 2..].iter().all(|&w| w == 0), "split: the next view past the store");
    assert!(slice(7).iter().all(|&w| w == 0x7777_7777), "split: no write past the store's first view");

    let loaded = run(true, false);
    let next = |w: &[u32]| w.iter().map(|w| format!("{w:#x}")).collect::<Vec<_>>().join(" ");
    println!(
        "{name}: left whole, the load's dwords past its first view read [{}] (that view's next page {:#x}..), \
         the store's [{}] reached its next view and [{}] the page physically after its first",
        next(&loaded[6..16]),
        0x5000_0000 + END,
        next(&dst.words()[END..END + 2]),
        next(&slice(7)[..2]),
    );

    for mem in [&src, &dst] {
        for k in 0..2 {
            memory::unwrap(mem.at as usize + k * PAGE, PAGE);
        }
        pages::buffer_released(mem.at as u64, mem.len as u64);
    }
    memory::unwrap(out.at as usize, 0);
    pages::buffer_released(out.at as u64, out.len as u64);
    drop(heap);
    drop(section);
}

/// Mac (`Options::bvh_record_lookup`, `MACBOX_BVH_RECORD_LOOKUP=1`;
/// `gdk_shader`'s `lower::record`): title-memory reads that take the lookup
/// of the page last looked up in their block read the words they read
/// without it, bounds-checked or not, four dwords a call or one, read
/// misses marked or not. A translated program reads a table of address
/// pairs (one lane each), then `s_load_dwordx4` at s[4:5] and
/// `s_load_dwordx8` at it plus s6, then `global_load_dwordx4` at each
/// lane's first address and at its second, and stores what it read. The
/// pairs, lanes of each kind in one wave: the second in the first's page
/// after it or before it, or at the same address; reaching the next page
/// (another copy); the first in a page's last 16 bytes and the second in
/// the next page; the same low dword with the high dword one more (no copy
/// there); before its copy's start, in a page whose copy starts 16 KiB in
/// (checked only: those offsets pass 4 GiB); past its copy's end; in
/// another buffer; in a page no copy holds; at the end of a page; in the
/// page before. The scalar pairs: in one page; at a page's last 32 bytes;
/// across into the next page; a carry into the high dword; the next page.
/// The table, read first, is the lookup the later reads try: in a buffer
/// of its own, in page 0, or in page 2's copy, where those pairs' reads
/// take it. With `Options::bvh_wide_shift` as well, the same words.
#[test]
fn title_memory_reads_through_the_last_lookup_of_their_page_read_the_same() {
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::emit::{self, Options};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, RootParam, RootType};
    const PAGE: u64 = 1 << 16;
    const LANES: usize = 32;
    let name = "title_memory_reads_through_the_last_lookup_of_their_page_read_the_same";
    let Some(m) = bridge(name) else { return };

    // Assembled with `llvm-mc -mcpu=gfx1030`.
    #[rustfmt::skip]
    let words: &[u32] = &[
        0x34020084, // v_lshlrev_b32_e32 v1, 4, v0
        0xDC388000, 0x02000001, // global_load_dwordx4 v[2:5], v1, s[0:1]
        0xF4080402, 0xFA000000, // s_load_dwordx4 s[16:19], s[4:5], 0x0
        0xF40C0502, 0x0C000000, // s_load_dwordx8 s[20:27], s[4:5], s6
        0xBF8C0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xDC388000, 0x067D0002, // global_load_dwordx4 v[6:9], v[2:3], off
        0xDC388000, 0x0A7D0004, // global_load_dwordx4 v[10:13], v[4:5], off
        0xBF8C3F70, // s_waitcnt vmcnt(0)
        0x341C0087, // v_lshlrev_b32_e32 v14, 7, v0
        0xDC788000, 0x0002060E, // global_store_dwordx4 v14, v[6:9], s[2:3]
        0xDC788010, 0x00020A0E, // global_store_dwordx4 v14, v[10:13], s[2:3] offset:16
        0x7E0C0210, 0x7E0E0211, 0x7E100212, 0x7E120213, // v_mov_b32_e32 v[6:9], s[16:19]
        0xDC788020, 0x0002060E, // global_store_dwordx4 v14, v[6:9], s[2:3] offset:32
        0x7E0C0214, 0x7E0E0215, 0x7E100216, 0x7E120217, // v_mov_b32_e32 v[6:9], s[20:23]
        0xDC788030, 0x0002060E, // global_store_dwordx4 v14, v[6:9], s[2:3] offset:48
        0x7E0C0218, 0x7E0E0219, 0x7E10021A, 0x7E12021B, // v_mov_b32_e32 v[6:9], s[24:27]
        0xDC788040, 0x0002060E, // global_store_dwordx4 v14, v[6:9], s[2:3] offset:64
        0xBF810000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 7, base_register: 0, user_data: 0, slot: 0 }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [LANES as u32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut empty = b"DXBC".to_vec();
    empty.extend([0; 16]);
    for w in [1u32, 32, 0] {
        empty.extend(w.to_le_bytes());
    }
    let container = Container::parse(&empty).expect("an empty container");
    let ir = gdk_shader::ir::build(&native.code, false, native.vgprs).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");

    // Pages 0 and 1 copies of their own; page 2's copy 32 KiB from 16 KiB
    // in (the rest of that page held by none); page 3 a copy of its own.
    let mem = Memory::new(4 * PAGE as usize);
    for (k, w) in mem.words().iter_mut().enumerate() {
        *w = 0xA000_0000 + k as u32;
    }
    let b = mem.at as u64;
    let w2 = b + 2 * PAGE + 0x4000;
    let wraps = [(b, PAGE), (b + PAGE, PAGE), (w2, 0x8000), (b + 3 * PAGE, PAGE)];
    pages::name_buffer(b, 4 * PAGE);
    for (at, len) in wraps {
        memory::wrap(at as usize, len as usize);
    }
    let (table, out) = (Memory::new(PAGE as usize), Memory::new(PAGE as usize));
    for t in [&table, &out] {
        memory::wrap(t.at as usize, t.len);
        pages::name_buffer(t.at as u64, t.len as u64);
    }
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (page_table, _) = heap.memory().expect("the twin's page table");
    let bitmap = pages::bitmap().expect("the written-pages bitmap");

    let (t, far) = (table.at as u64, 0x7F_0000_0000u64);
    let cases: [(u64, u64); 17] = [
        (b + 0x100, b + 0x1F0),
        (b + 0x800, b + 0x400),
        (b + 0x10, b + PAGE - 8),
        (b + PAGE - 16, b + PAGE + 0x20),
        (b + 0x40, b + 0x40 + (1 << 32)),
        (w2 + 0x10, w2 - 0x10),
        (w2 + 0x100, w2 + 0x8000 - 8),
        (b + 0x40, t + 0x40),
        (b + 0x300, b + 0x300),
        (far + 0x100, far + 0x120),
        (b + 3 * PAGE + 0x20, b + 3 * PAGE + 0x7FF0),
        (b + 3 * PAGE + 0xFFE0, b + 3 * PAGE + 0xFFF0),
        (b + PAGE + 0x10, b + 0x10),
        (b + 0x1004, b + 0x2008),
        // Partly before the copy's start (checked only), partly past its end.
        (w2 + 0x10, w2 - 8),
        (w2 + 0x10, w2 - 4),
        (w2 + 0x10, w2 + 0x8000 - 4),
    ];
    // The table the program reads first, whose lookup every later read
    // then tries (`lower::record`): in a buffer of its own, in page 0 (the
    // first addresses' page), in page 2's copy.
    let placements = [("its own buffer", t), ("page 0", b + 0x8000), ("page 2's copy", w2 + 0x6000)];
    let scalars = [(b + 0x200, 0x40), (b + PAGE - 0x40, 0x20), (b + PAGE - 0x40, 0x30), (w2 + 0x10, 0xFFFF_FFE0), (b + 0x200, 0x1_0000)];
    let program = |options: Options, bounds: bool| {
        let sh = emit::emit_with(&container, &native, &ir, &st, &io, &res, options).expect("emit");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let dxil = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
        (sh, built, m.compute_pipeline(&dxil, bounds).expect("pipeline"))
    };
    let mut ran = 0;
    for (place, tab) in placements {
        for bounds in [true, false] {
            // Unchecked, no lane reads before its copy's start.
            let unchecked_skips = [5, 14, 15];
            let lanes: Vec<(u64, u64)> =
                (0..LANES).map(|n| if !bounds && unchecked_skips.contains(&(n % cases.len())) { cases[0] } else { cases[n % cases.len()] }).collect();
            for (n, &(x, y)) in lanes.iter().enumerate() {
                let words = if tab == t { &mut table.words()[4 * n..][..4] } else { &mut mem.words()[(tab - b) as usize / 4 + 4 * n..][..4] };
                words.copy_from_slice(&[x as u32, (x >> 32) as u32, y as u32, (y >> 32) as u32]);
            }
            for (wide_loads, drop_read_miss_marks) in [(false, false), (true, true), (true, false), (false, true)] {
                let base = Options { wide_loads, drop_read_miss_marks, ..Default::default() };
                // And both kept switches at once (`Options::bvh_wide_shift`
                // too: the record's fallback reads its own way).
                let record = Options { bvh_record_lookup: true, ..base };
                let both = [base, record, Options { bvh_wide_shift: true, ..record }].map(|o| program(o, bounds));
                assert!(both[0].0.dxil != both[1].0.dxil, "the switch changes the translation");
                for &(at, plus) in &scalars {
                    let got = both.each_ref().map(|(sh, built, pipeline)| {
                        let values = [tab as u32, (tab >> 32) as u32, out.at as u32, (out.at as u64 >> 32) as u32, at as u32, (at >> 32) as u32, plus];
                        let mut ud = vec![0u32; sh.user_data_dwords() as usize];
                        for u in sh.user_data.iter().filter(|u| u.root == RootType::Constants) {
                            ud[u.index as usize] = values[u.dword as usize];
                        }
                        let stage = &built.stages[0];
                        let mut arguments = Vec::new();
                        for i in 0..built.root.params.len() as u32 {
                            if stage.user_data.is_some_and(|(p, _)| p == i) {
                                arguments.extend(ud.iter().flat_map(|w| w.to_le_bytes()));
                                continue;
                            }
                            let gpu = if stage.memory == Some(i) {
                                page_table
                            } else if stage.memory_dirty == Some(i) {
                                bitmap
                            } else {
                                panic!("parameter {i} of {:?}", built.root.params);
                            };
                            arguments.resize(arguments.len().next_multiple_of(8), 0);
                            arguments.extend(gpu.to_le_bytes());
                        }
                        out.words().fill(0xdead);
                        let mut s = Stream::default();
                        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
                        let serial = m.submit(&mut s).expect("submit");
                        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
                        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
                        out.words()[..32 * LANES].to_vec()
                    });
                    let label = format!("table in {place}, bounds {bounds}, wide loads {wide_loads}, read misses dropped {drop_read_miss_marks}, scalar at {at:#x} + {plus:#x}");
                    let [off, on, shifted] = &got;
                    for (n, &(x, y)) in lanes.iter().enumerate() {
                        let at = 32 * n..32 * n + 20;
                        assert_eq!(on[at.clone()], off[at.clone()], "{label}: lane {n}, {x:#x} then {y:#x}");
                        assert_eq!(shifted[at.clone()], off[at], "{label}, MACBOX_BVH_WIDE_SHIFT=1 too: lane {n}, {x:#x} then {y:#x}");
                    }
                    // Lane 0 read its two addresses in the first copy, and the
                    // scalar reads read theirs.
                    let word = |a: u64| 0xA000_0000 + ((a - b) / 4) as u32;
                    let want: Vec<u32> = (0..4).map(|k| word(b + 0x100 + 4 * k)).chain((0..4).map(|k| word(b + 0x1F0 + 4 * k))).collect();
                    assert_eq!(off[..8], want[..], "{label}: lane 0");
                    if plus == 0x40 {
                        let want: Vec<u32> = (0..4).map(|k| word(at + 4 * k)).chain((0..8).map(|k| word(at + 0x40 + 4 * k))).collect();
                        assert_eq!(off[8..20], want[..], "{label}: scalar");
                    }
                    ran += 1;
                }
                for (_, _, pipeline) in both {
                    m.release(pipeline.handle);
                }
            }
        }
    }
    println!("{name}: {ran} dispatches, each the same with and without");

    for (at, _) in wraps {
        memory::unwrap(at as usize, 0);
    }
    pages::buffer_released(b, 4 * PAGE);
    for t in [&table, &out] {
        memory::unwrap(t.at as usize, 0);
        pages::buffer_released(t.at as u64, t.len as u64);
    }
    drop(heap);
}

#[cfg(macbox_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. A separate pass checks the wide-dispatch limit.
/// count-test.hlsl counts the groups that ran.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    let run = |count: Option<u32>, widest: u32| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), widest);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    const WIDE: u32 = 1 << 20;
    const NARROW: u32 = 65_535;
    assert_eq!(run(Some(3), WIDE), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None, WIDE), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0), WIDE), 0, "a count of 0 runs none");

    memory.words()[0] = NARROW + 1;
    assert_eq!(run(Some(1), WIDE), NARROW + 1, "wide mode runs every group");
    assert_eq!(run(Some(1), NARROW), NARROW, "narrow mode clamps the same record");
    memory.words()[0] = WIDE + 1;
    assert_eq!(run(Some(1), WIDE), NARROW, "a record past the wide limit falls back to the narrow cap");
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(macbox_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Draws of fewer vertices than one primitive do not run, direct or
/// indirect, whatever their instances: they draw nothing, and they use up
/// none of the budget of vertex instances the records after them run on.
#[cfg(macbox_dxc_metal)]
#[test]
fn draws_of_less_than_one_primitive_do_not_run() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "draws_of_less_than_one_primitive_do_not_run";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = format::mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let arguments: Vec<u8> = [1.0f32; 4].iter().flat_map(|c| c.to_le_bytes()).collect();
    const TRIANGLE: u64 = 3;
    // Three records of two vertices and 2^25 instances would take 1.5 times
    // the budget (2^27); the last record is a whole triangle, or not.
    for (indexed, last, drawn) in [(false, 3, true), (true, 3, true), (false, 2, false), (true, 2, false)] {
        let words = memory.words();
        for i in 0..4usize {
            let (count, instances) = if i < 3 { (2, 1 << 25) } else { (last, 1) };
            words[i * 5..i * 5 + 5].copy_from_slice(&[count, instances, 0, 0, 0]);
        }
        let target = m
            .texture(TextureArgs { kind: 2, format: format::mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        // Directly too; these are skipped as they are encoded.
        s.draw(TRIANGLE, 0, 2, 1 << 25, 0);
        let what = if indexed {
            stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) }
        } else {
            stream::Indirect::Draw { primitive: TRIANGLE }
        };
        s.indirect(what, (w.handle, 0), 20, 4, None, 1 << 20);
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = if drawn { 255 } else { 0 };
        assert!(pixels.iter().all(|&b| b == want), "indexed {indexed}, the last record of {last}: {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The stream the recorder makes for an indirect draw after a barrier in
/// its render pass: a draw, the barrier, the pass ended, then the pass
/// reopened (loading what the first drew) for the indirect draw, whose
/// records the reopened pass clamps. draw-test.hlsl's triangle blended
/// additively: once directly and twice by the record's instances, so the
/// target holds three times the colour.
#[cfg(macbox_dxc_metal)]
#[test]
fn an_indirect_draw_after_a_barrier_runs_in_the_reopened_pass() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "an_indirect_draw_after_a_barrier_runs_in_the_reopened_pass";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // One record: 3 vertices, 2 instances.
    memory.words()[0..4].copy_from_slice(&[3, 2, 0, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    const TRIANGLE: u64 = 3;
    let mut s = Stream::default();
    let state = |s: &mut Stream| {
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    };
    let clear = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(clear, [0.0; 4])], None, None, (64, 64), 1, 1);
    state(&mut s);
    s.draw(TRIANGLE, 0, 3, 1, 0);
    s.barrier();
    s.end_pass();
    let load = stream::Attachment { texture: target.handle, load: 0, ..Default::default() };
    s.pass(&[(load, [0.0; 4])], None, None, (64, 64), 1, 1);
    state(&mut s);
    s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 1, None, 1 << 20);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [96u8, 191, 48, 191];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// A clear of rectangles between two indirect draws into one target keeps
/// its place: draw-test.hlsl's triangle blended additively before and after
/// it gives twice the colour outside the rectangles, and the cleared value
/// and once the colour inside. Both draws run, whichever pass their records
/// are clamped before.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_clear_of_rectangles_runs_between_the_draws_around_it() {
    use super::stream::RectClear;
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_clear_of_rectangles_runs_between_the_draws_around_it";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = format::mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    memory.words()[0..4].copy_from_slice(&[3, 1, 0, 0]);
    // 51, 0 and 102 of 255.
    let arguments: Vec<u8> = [0.2f32, 0.0, 0.4, 0.2].iter().flat_map(|c| c.to_le_bytes()).collect();
    let target = m
        .texture(TextureArgs {
            kind: 2,
            format: format::mtl::RGBA8_UNORM,
            width: 64,
            height: 64,
            usage: 1 | 4,
            storage: 0,
            ..Default::default()
        })
        .expect("target");
    let mut s = Stream::default();
    let draw = |s: &mut Stream, load: u8| {
        let a = stream::Attachment { texture: target.handle, load, ..Default::default() };
        s.pass(&[(a, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        s.indirect(stream::Indirect::Draw { primitive: 3 }, (w.handle, 0), 16, 1, None, 1 << 20);
        s.end_pass();
    };
    draw(&mut s, 1);
    let at = stream::Attachment { texture: target.handle, ..Default::default() };
    let green = RectClear::Color { kind: 0, words: [0.0, 1.0, 0.0, 0.0].map(f32::to_bits) };
    s.clear_rects(at, 1, green, &[[3, 5, 20, 9], [40, 33, 24, 31]]);
    draw(&mut s, 0);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    for (i, p) in pixels.chunks(4).enumerate() {
        let (x, y) = (i % 64, i / 64);
        let cleared = ((3..23).contains(&x) && (5..14).contains(&y)) || (x >= 40 && y >= 33);
        let want = if cleared { [51, 255, 102, 51] } else { [102, 0, 204, 102] };
        assert_eq!(p, want, "pixel {x}, {y}");
    }
    for h in [target.handle, w.handle, pipeline.handle] {
        m.release(h);
    }
}

/// A clear of rectangles of some depth planes of one level of a 3D texture
/// leaves its other planes and its other level alone; planes past the last
/// are left out.
#[test]
fn a_clear_of_rectangles_of_a_3d_texture_reaches_only_its_planes() {
    use super::stream::RectClear;
    let Some(m) = bridge("a_clear_of_rectangles_of_a_3d_texture_reaches_only_its_planes") else { return };
    let texture = m
        .texture(TextureArgs {
            kind: texture::kind::THREE,
            format: format::mtl::RGBA8_UNORM_SRGB,
            width: 16,
            height: 16,
            depth: 8,
            levels: 2,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("texture");
    let out = m.new_buffer(1 << 16).expect("buffer");
    let mut s = Stream::default();
    let fill = |red: f32| RectClear::Color { kind: 0, words: [red, 0.0, 0.0, 1.0].map(f32::to_bits) };
    for level in 0..2u16 {
        let side = 16 >> level;
        let at = stream::Attachment { texture: texture.handle, level, ..Default::default() };
        s.clear_rects(at, 8 >> level, fill(0.0), &[[0, 0, side, side]]);
    }
    // Level 1 has four planes: 2 and 3, not the third asked for.
    let at = stream::Attachment { texture: texture.handle, level: 1, slice: 2, ..Default::default() };
    s.clear_rects(at, 3, fill(1.0), &[[1, 2, 3, 4]]);
    s.barrier();
    for level in 0..2u32 {
        let side = 16 >> level;
        let image = u64::from(side) * 256;
        let offset = u64::from(level) * 0x8000;
        s.download(texture.handle, level, 0, [0; 3], [side, side, 8 >> level], out.handle, offset, 256, image);
    }
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    // SAFETY: the GPU is done with the buffer.
    let bytes = unsafe { std::slice::from_raw_parts(out.cpu as *const u8, 1 << 16) };
    for level in 0..2usize {
        let side = 16 >> level;
        for (z, y, x) in (0..8 >> level).flat_map(|z| (0..side * side).map(move |i| (z, i / side, i % side))) {
            let cleared = level == 1 && z >= 2 && (1..4).contains(&x) && (2..6).contains(&y);
            let at = level * 0x8000 + z * side * 256 + y * 256 + x * 4;
            assert_eq!(bytes[at..at + 4], [if cleared { 255 } else { 0 }, 0, 0, 255], "level {level}, texel {x}, {y}, {z}");
        }
    }
    m.release(texture.handle);
    m.release(out.handle);
}

/// `MACBOX_METAL_ERROR_INFO`: the report of a failed command buffer, here
/// of made-up encoders (one completed, one affected, then one faulted with
/// 30 signposts), as the bridge prints and keeps it. At level 1 the faulted
/// encoder comes first with its last 24 signposts, then the affected one;
/// the completed one is left out. At 0, the default, only the command
/// buffer's line.
#[test]
fn error_info_reports_the_faulted_encoder_first_with_its_last_signposts() {
    let Some(m) = bridge("error_info_reports_the_faulted_encoder_first_with_its_last_signposts") else { return };
    let (previous, _) = m.error_info(None, false);
    let (_, one) = m.error_info(Some(1), true);
    let (_, off) = m.error_info(Some(0), true);
    m.error_info(Some(previous), false);
    let lines: Vec<&str> = one.lines().collect();
    assert_eq!(lines.len(), 3, "level 1:\n{one}");
    assert!(lines[0].contains("command buffer 0 (made up) failed: code "), "{one}");
    let last: Vec<String> = (6..30).map(|i| format!("disp:{i}")).collect();
    let want = format!("encoder[2/3] state=faulted label=\"compute#3\" signposts(30)=[..., {}]", last.join(", "));
    assert!(lines[1].ends_with(&want), "{one}");
    assert!(lines[2].ends_with("encoder[1/3] state=affected label=\"render#2(64x64)\""), "{one}");
    assert_eq!(off.lines().count(), 1, "level 0:\n{off}");
}

/// `MACBOX_METAL_ERROR_INFO` changes only how work is encoded: labels and
/// signposts at 1, a compute encoder per pipeline and helper at 2. The same
/// stream (a buffer UAV clear, a direct dispatch and two clamped indirect
/// ones of count-test.hlsl, which counts the groups that ran) counts the
/// same at 0, 1 and 2, with no command buffer failing.
#[cfg(macbox_dxc_metal)]
#[test]
fn error_info_levels_run_the_same_work() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "error_info_levels_run_the_same_work";
    let Some(m) = bridge(name) else { return };
    let (previous, _) = m.error_info(Some(1), false);
    // Made at level 1, so the bridge notes its DXIL for the signposts.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            m.error_info(Some(previous), false);
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    memory.words()[0..3].copy_from_slice(&[2, 1, 1]);
    memory.words()[4..7].copy_from_slice(&[4, 1, 1]);
    let counter = (w.gpu + 0x200).to_le_bytes();
    let groups = |level: u64| -> u32 {
        m.error_info(Some(level), false);
        memory.words()[0x200 / 4] = 99;
        let mut s = Stream::default();
        // Mode 0: one dword of the buffer at 0x200, one channel.
        s.clear_uav(0, w.handle, 0x200, 1 | (1 << 32), 0, [0; 4]);
        s.barrier();
        s.dispatch(pipeline.handle, pipeline.threads, (0, 0), &counter, [3, 1, 1]);
        s.barrier();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 2, None, 1 << 20);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        memory.words()[0x200 / 4]
    };
    let counted = [0, 1, 2].map(groups);
    m.error_info(Some(previous), false);
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    assert_eq!(counted, [3 + 2 + 4; 3], "groups counted at levels 0, 1 and 2");
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// `MACBOX_SNAP_DIR`: nothing is saved until `go` is in the folder (looked
/// for at most every 500 ms); then the presented texture's texels reach
/// `frame-<n>-present.png` and `summary.txt` (with their BLAKE3), `go` is
/// removed and `done` lists the files.
#[test]
fn a_snapshot_saves_the_presented_texture_once_go_is_there() {
    let Some(m) = bridge("a_snapshot_saves_the_presented_texture_once_go_is_there") else { return };
    let _guard = snap::test_guard();
    const RGBA8_UNORM: u32 = 28;
    let (w, h) = (64u32, 20u32);
    let resource = crate::resource::test_texture(u64::from(w), h, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    let len = (w * h * 4) as usize;
    // SAFETY: the texture's w x h x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), len) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 13 % 253) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    let mut s = Stream::default();
    let staging = t.refresh(1, &mut s);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    drop(staging);

    let dir = std::env::temp_dir().join(format!("macbox-snap-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("folder");
    let snaps: &'static snap::Snaps = Box::leak(Box::new(snap::Snaps::new(dir.clone())));
    let t0 = Instant::now();
    let ms = Duration::from_millis;
    assert!(snaps.at_present(m, 7, Some(&t), None, t0).is_none(), "no go, no snapshot");
    std::fs::write(dir.join("go"), b"").expect("go");
    assert!(snaps.at_present(m, 8, Some(&t), None, t0 + ms(100)).is_none(), "not looked for again so soon");
    let writer = snaps.at_present(m, 9, Some(&t), None, t0 + ms(600)).expect("a snapshot");
    let files = writer.join().expect("writer");
    assert_eq!(files, [dir.join("frame-9-present.png"), dir.join("summary.txt")]);

    let png = std::fs::read(dir.join("frame-9-present.png")).expect("png");
    assert_eq!(&png[16..24], &[0, 0, 0, 64, 0, 0, 0, 20], "full size");
    let idat = u32::from_be_bytes(png[33..37].try_into().unwrap()) as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&png[41..41 + idat]).expect("zlib");
    let rgb: Vec<u8> = raw.chunks_exact(1 + 3 * w as usize).flat_map(|r| r[1..].to_vec()).collect();
    let want: Vec<u8> = texels.as_chunks::<4>().0.iter().flat_map(|p| p[..3].to_vec()).collect();
    assert_eq!(rgb, want, "the texture's texels");
    let summary = std::fs::read_to_string(dir.join("summary.txt")).expect("summary");
    let hash = blake3::hash(texels).to_hex();
    assert!(summary.starts_with(&format!("frame 9 present 64x20 rgba8 blake3={hash} ")), "{summary}");
    assert!(std::fs::File::open(dir.join("go")).is_err(), "go removed");
    let done = std::fs::read_to_string(dir.join("done")).expect("done");
    assert_eq!(done.lines().count(), 2, "{done}");
    assert!(snaps.at_present(m, 10, Some(&t), None, t0 + ms(1200)).is_none(), "idle again without go");
    assert_eq!(m.errors(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `XAppCaptureTakeScreenshot`'s photos: a request is taken at the next
/// present whose frame it names, the picture and its UI plane are copied
/// on the GPU and written, the UI mixed over the picture by its alpha and
/// scaled up, as `photo_<date>_<time>_<frame>.png`; then the slot takes a
/// request again.
#[test]
fn a_photo_saves_the_picture_with_its_ui_over_it() {
    let Some(m) = bridge("a_photo_saves_the_picture_with_its_ui_over_it") else { return };
    let _guard = snap::test_guard();
    const RGBA8_UNORM: u32 = 28;
    // Each texture's texels from `fill`, uploaded to Metal.
    let texture = |w: u32, h: u32, fill: &dyn Fn(usize) -> u8| {
        let resource = crate::resource::test_texture(u64::from(w), h, RGBA8_UNORM, 1);
        let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
        // SAFETY: the texture's w x h x 4 bytes, linear.
        let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), (w * h * 4) as usize) };
        for (i, b) in texels.iter_mut().enumerate() {
            *b = fill(i);
        }
        let t = texture::texture(resource).expect("Metal texture");
        let mut s = Stream::default();
        let staging = t.refresh(1, &mut s);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        (t, texels.to_vec())
    };
    // Rows of 256 bytes and more, so the texels are packed in memory.
    let (picture, picture_texels) = texture(128, 64, &|i| if i % 4 == 3 { 255 } else { (i * 7 % 251) as u8 });
    // The UI at half size: opaque red on its left half, alpha 0 on its
    // right, half alpha in its top rows.
    let (ui, ui_texels) = texture(64, 32, &|i| {
        let (x, y) = (i / 4 % 64, i / 4 / 64);
        match (i % 4, x < 32, y < 4) {
            (3, _, true) => 128,
            (3, true, false) => 255,
            (3, false, false) => 0,
            (0, _, _) => 255,
            _ => 0,
        }
    });

    let dir = std::env::temp_dir().join(format!("macbox-photo-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let slot: &'static crate::snap_image::PhotoSlot = Box::leak(Box::new(crate::snap_image::PhotoSlot::new()));
    assert!(snap::photo_at_present(slot, m, 3, Some(&picture), Some(&ui)).is_none(), "none asked for");
    assert!(slot.request(5, dir.clone()));
    assert!(snap::photo_at_present(slot, m, 4, Some(&picture), Some(&ui)).is_none(), "not its frame yet");
    assert!(!slot.request(6, dir.clone()), "one at a time");
    let writer = snap::photo_at_present(slot, m, 5, Some(&picture), Some(&ui)).expect("a photo");
    let path = writer.join().expect("writer").expect("saved");
    assert_eq!(path.parent(), Some(dir.as_path()));
    let name = path.file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with("photo_") && name.ends_with("_5.png"), "{name}");
    assert!(slot.request(9, dir.clone()), "free again once written");
    slot.done();

    let png = std::fs::read(&path).expect("png");
    assert_eq!(&png[16..24], &[0, 0, 0, 128, 0, 0, 0, 64], "the picture's size");
    let idat = u32::from_be_bytes(png[33..37].try_into().unwrap()) as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&png[41..41 + idat]).expect("zlib");
    let width = 128;
    let rgb: Vec<u8> = raw.chunks_exact(1 + 3 * width).flat_map(|r| r[1..].to_vec()).collect();
    let plane = |width: u32, height, bytes| crate::snap_image::Plane {
        format: crate::snap_image::fmt::RGBA8_UNORM,
        width,
        height,
        row: width as usize * 4,
        bytes,
    };
    let want = crate::snap_image::photo(&plane(128, 64, &picture_texels), Some(&plane(64, 32, &ui_texels))).unwrap();
    assert_eq!(rgb, want, "the picture with the UI mixed over it");
    // Spot checks: red where the UI is opaque, the picture where it is clear.
    let px = |x: usize, y: usize| &rgb[(y * 128 + x) * 3..][..3];
    assert_eq!(px(0, 20), [255, 0, 0]);
    assert_eq!(px(100, 20), &picture_texels[(20 * 128 + 100) * 4..][..3]);
    assert_eq!(m.errors(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `MACBOX_SNAP_PASSES` dumps: unordered-access textures a pass wrote
/// (here filled with `K_CLEAR_UAV`: an RGBA16 float one, three slices of
/// an R32 uint array and an RGB9E5 one kept as R32 uint) are copied on the
/// GPU after it and saved with their statistics, a PNG per slice, as the
/// frame's pass; its copies are known to have run.
#[test]
fn a_pass_dump_saves_the_unordered_textures_and_slices_it_copied() {
    use crate::resource::test_texture_flagged;
    let Some(m) = bridge("a_pass_dump_saves_the_unordered_textures_and_slices_it_copied") else { return };
    let _guard = snap::test_guard();
    const UNORDERED: u32 = 4;
    let (rgba16f, r32u, rgb9e5) = (10, 42, 67);
    let a = texture::texture(test_texture_flagged(32, 8, rgba16f, 1, 1, 1, UNORDERED)).expect("rgba16f");
    let b = texture::texture(test_texture_flagged(16, 16, r32u, 1, 3, 1, UNORDERED)).expect("r32u array");
    let c = texture::texture(test_texture_flagged(8, 8, rgb9e5, 1, 1, 1, UNORDERED)).expect("rgb9e5");
    assert_eq!(c.format, format::mtl::R32_UINT, "RGB9E5 kept as R32 uint");
    let mut s = Stream::default();
    let half = [0.5f32, 1.0, 0.25, 2.0].map(f32::to_bits);
    s.clear_uav(1, a.handle, 0, 32 | (8 << 32), 1, half);
    for slice in 0..3u32 {
        let v = b.view((b.format, texture::kind::TWO_ARRAY, 0, 1, slice, 1, 0)).expect("slice view");
        s.clear_uav(5, v.handle, 0, 16 | (16 << 32), 1, [10 * (slice + 1), 0, 0, 0]);
    }
    // 1.0, 0.5, 0: mantissas 256, 128, 0 at exponent 16.
    let one_half_zero = 256u32 | (128 << 9) | (16 << 27);
    s.clear_uav(2, c.handle, 0, 8 | (8 << 32), 1, [one_half_zero, 0, 0, 0]);
    let parts = vec![
        ("u0".to_owned(), snap::Source::Texture { decode: snap::decode_format(&a), level: 0, first: 0, count: 1, texture: a.clone() }),
        ("u1".to_owned(), snap::Source::Texture { decode: snap::decode_format(&b), level: 0, first: 0, count: u32::MAX, texture: b.clone() }),
        ("u2".to_owned(), snap::Source::Texture { decode: snap::decode_format(&c), level: 0, first: 0, count: 1, texture: c.clone() }),
    ];
    let dump = snap::record(m, &mut s, 3, "dispatch 0123456789abcdef".into(), parts, Vec::new()).expect("a dump");
    assert!(!dump.ran(), "not run before it is submitted");
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    assert!(dump.ran());
    let texel: Vec<u8> = [0x3800u16, 0x3c00, 0x3400, 0x4000].iter().flat_map(|h| h.to_le_bytes()).collect();
    assert!(dump.item(0).chunks(256).all(|row| row[..32 * 8].chunks(8).all(|t| t == texel)), "RGBA16 float texels");
    for slice in 0..3usize {
        let want = (10 * (slice as u32 + 1)).to_le_bytes();
        assert!(dump.item(1 + slice).chunks(256).all(|row| row[..64].chunks(4).all(|t| t == want)), "slice {slice}");
    }

    let dir = std::env::temp_dir().join(format!("macbox-snap-pass-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("folder");
    let writer = snap::take(m, &dir, 5, Vec::new(), vec![dump], |_| {}).expect("a writer");
    let files = writer.join().expect("writer");
    let names: Vec<String> = files.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(
        names,
        [
            "frame-5-pass003-u0.raw",
            "frame-5-pass003-u0.png",
            "frame-5-pass003-u1-s0.raw",
            "frame-5-pass003-u1-s0.png",
            "frame-5-pass003-u1-s1.raw",
            "frame-5-pass003-u1-s1.png",
            "frame-5-pass003-u1-s2.raw",
            "frame-5-pass003-u1-s2.png",
            "frame-5-pass003-u2.raw",
            "frame-5-pass003-u2.png",
            "summary.txt"
        ]
    );
    let summary = std::fs::read_to_string(dir.join("summary.txt")).expect("summary");
    let lines: Vec<&str> = summary.lines().collect();
    assert_eq!(lines[0], "frame 5 pass 003 dispatch 0123456789abcdef", "{summary}");
    assert!(lines[1].starts_with("  u0 32x8 rgba16f blake3="), "{summary}");
    assert!(lines[1].contains(" r=[0.5000..0.5000 mean 0.5000 nz 100.0%] g=[1.0000..1.0000"), "{summary}");
    assert!(lines[1].contains(" a=[2.0000..2.0000"), "{summary}");
    assert!(lines[3].starts_with("  u1-s1 16x16 r32u ") && lines[3].contains(" r=[20.0000..20.0000"), "{summary}");
    assert!(lines[5].starts_with("  u2 8x8 rgb9e5 ") && lines[5].contains(" r=[1.0000..1.0000") && lines[5].contains(" g=[0.5000..0.5000"), "{summary}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Pass dumps of depth targets (D16, D32 and D32 with stencil) take the
/// side holding the latest depth: the depth texture after a pass cleared
/// it to 0.75, then its writable twin once that is newer (filled with 0.25
/// as unordered views would, not synced back).
#[test]
fn a_pass_dump_takes_depth_from_the_newer_side() {
    let Some(m) = bridge("a_pass_dump_takes_depth_from_the_newer_side") else { return };
    let _guard = snap::test_guard();
    let (d16, d32, d32s8) = (55, 40, 20);
    for dxgi in [d16, d32, d32s8] {
        let t = texture::texture(crate::resource::test_target(16, 16, dxgi, 2)).expect("depth texture");
        let twin = t.depth_twin().expect("a twin");
        let newer = t.twin_newer().expect("a twin");
        let dump = |s: &mut Stream, side: u8| {
            let (texture, decode) = snap::depth_source(&t, side);
            let part = snap::Source::Texture { texture, decode, level: 0, first: 0, count: 1 };
            snap::record(m, s, 0, "draw".into(), vec![("depth".into(), part)], Vec::new()).expect("a dump")
        };
        let mut s = Stream::default();
        let clear = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
        let stencil = format::has_stencil(t.format).then_some((clear, 0));
        s.pass(&[], Some((clear, 0.75)), stencil, (16, 16), 1, 1);
        s.end_pass();
        assert_eq!(newer.load(std::sync::atomic::Ordering::Acquire), texture::DEPTH);
        let from_depth = dump(&mut s, newer.load(std::sync::atomic::Ordering::Acquire));
        let plane = &twin.planes[0];
        let v = plane.view((plane.format, texture::kind::TWO, 0, 1, 0, 1, 0)).expect("twin view");
        let quarter = if twin.is_u16 { 0x4000 } else { 0.25f32.to_bits() };
        s.clear_uav(2, v.handle, 0, 16 | (16 << 32), 1, [quarter, 0, 0, 0]);
        newer.store(texture::TWIN, std::sync::atomic::Ordering::Release);
        let from_twin = dump(&mut s, newer.load(std::sync::atomic::Ordering::Acquire));
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "DXGI {dxgi}");
        newer.store(texture::DEPTH, std::sync::atomic::Ordering::Release);
        let range = |d: &snap::PassDump, format: u64| {
            let image = crate::snap_image::convert(format, 16, 16, 256, d.item(0)).expect("decoded");
            (image.stats.min[0], image.stats.max[0])
        };
        let (depth_format, twin_format) = (snap::depth_source(&t, texture::DEPTH).1, snap::depth_source(&t, texture::TWIN).1);
        let (lo, hi) = range(&from_depth, depth_format);
        assert!((lo - 0.75).abs() < 1e-4 && (hi - 0.75).abs() < 1e-4, "DXGI {dxgi}: depth side {lo}..{hi}");
        let (lo, hi) = range(&from_twin, twin_format);
        assert!((lo - 0.25).abs() < 1e-4 && (hi - 0.25).abs() < 1e-4, "DXGI {dxgi}: twin side {lo}..{hi}");
    }
}

/// A pass dump ends the render pass after a draw and copies its target:
/// two blended draws with the pass split between them (the target loaded
/// again) leave the same bits as in one pass, and the dump holds what the
/// first draw alone left.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_pass_split_for_a_dump_draws_the_same_bits() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_pass_split_for_a_dump_draws_the_same_bits";
    let Some(m) = bridge(name) else { return };
    let _guard = snap::test_guard();
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = format::mtl::RGBA8_UNORM;
    // Added to what the target holds: the order of the draws and the
    // load between them show in the bits.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    const RGBA8: u32 = 28;
    let first = [0.125f32, 0.25, 0.0625, 0.25];
    let second = [0.25f32, 0.0625, 0.375, 0.125];
    let draw = |s: &mut Stream, colour: [f32; 4]| {
        let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        s.draw(3, 0, 3, 1, 0);
    };
    let run = |split: bool| {
        let t = texture::texture(crate::resource::test_target(64, 64, RGBA8, 1)).expect("target");
        let mut s = Stream::default();
        let clear = stream::Attachment { texture: t.handle, load: 1, ..Default::default() };
        s.pass(&[(clear, [0.0; 4])], None, None, (64, 64), 1, 1);
        draw(&mut s, first);
        let mut dump = None;
        if split {
            s.end_pass();
            let rt0 = snap::Source::Texture { decode: t.format, level: 0, first: 0, count: 1, texture: t.clone() };
            dump = snap::record(m, &mut s, 0, "draw".into(), vec![("rt0".into(), rt0)], Vec::new());
            let load = stream::Attachment { texture: t.handle, load: 0, ..Default::default() };
            s.pass(&[(load, [0.0; 4])], None, None, (64, 64), 1, 1);
        }
        draw(&mut s, second);
        s.end_pass();
        // The target is private to the GPU: read back through a buffer.
        let back = m.new_buffer(1 << 16).expect("readback");
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], back.handle, 0, 256, 1 << 14);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        // SAFETY: the 64 rows of 256 bytes the GPU wrote; it is done.
        let pixels = unsafe { std::slice::from_raw_parts(back.cpu as *const u8, 1 << 14) }.to_vec();
        m.release(back.handle);
        (pixels, dump)
    };
    let (whole, none) = run(false);
    assert!(none.is_none());
    let (split, dump) = run(true);
    let want = |c: [f32; 4]| c.map(|v| (v * 255.0).round() as u8);
    let sum: [f32; 4] = std::array::from_fn(|i| first[i] + second[i]);
    let near = |p: &[u8], w: [u8; 4]| p.iter().zip(w).all(|(&a, b)| a.abs_diff(b) <= 1);
    assert!(whole.chunks(4).all(|p| near(p, want(sum))), "both draws: {:?}", &whole[..4]);
    assert_eq!(split, whole, "the split pass leaves the same bits");
    let dump = dump.expect("a dump");
    assert!(dump.ran());
    let rows = dump.item(0);
    assert!(rows.chunks(256).all(|r| r.chunks(4).all(|p| near(p, want(first)))), "the dump holds the first draw: {:?}", &rows[..4]);
    m.release(pipeline.handle);
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

#[test]
fn spatial_upscale_interpolates_the_active_input_region() {
    let Some(m) = bridge("spatial_upscale_interpolates_the_active_input_region") else { return };
    // The third source pixel is padding. It must never reach the output.
    let texture = |width, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width, height: 1, usage, storage: 0,
        ..Default::default()
    }).expect("RGBA8 texture");
    let src = texture(3, 1);
    let dst = texture(4, 2);
    let mut pixels = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
    m.texture_region(src.handle, true, (3, 1), pixels.as_mut_ptr(), 12);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut output = [0; 16];
    m.texture_region(dst.handle, false, (4, 1), output.as_mut_ptr(), 16);
    for (p, red) in output.as_chunks::<4>().0.iter().zip([0u8, 64, 191, 255]) {
        assert!(p[0].abs_diff(red) <= 1 && p[1..] == [0, 0, 255], "{p:?}");
    }
}

#[test]
fn spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint() {
    let Some(m) = bridge("spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint") else { return };
    let src = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: 2, height: 1, usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F texture");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 4, height: 1, usage: 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT texture");
    // Half-precision (0.0, 0.0, 0.0, 1.0) and (2.0, 1.0, 0.5, 1.0).
    let mut pixels: [u16; 8] = [0x0000, 0x0000, 0x0000, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00];
    m.texture_region(src.handle, true, (2, 1), pixels.as_mut_ptr().cast(), 16);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit rgb9e5 spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut packed = [0u32; 4];
    m.texture_region(dst.handle, false, (4, 1), packed.as_mut_ptr().cast(), 16);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let expected = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.125], [1.5, 0.75, 0.375], [2.0, 1.0, 0.5]];
    for (w, want) in packed.into_iter().zip(expected) {
        let got = unpack(w);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 0.02, "got {got:?} want {want:?} raw={w:#x}");
        }
    }
}

#[test]
fn temporal_upscale_runs_metalfx_and_packs_rgb9e5() {
    let Some(m) = bridge("temporal_upscale_runs_metalfx_and_packs_rgb9e5") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR color (1.0, 0.5, 0.25, 1.0), constant depth 0.5, zero motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]);
    }
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for (frame, jitter) in [(0usize, [0.0f32, 0.0]), (1, [0.25, -0.1667])] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(frame == 0) << 16);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            jitter,
            [1.0, 1.0],
            1.0,
            0.0,
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

/// `MACBOX_METALFX_EXPOSURE` (upscale flag bits 32 to 63): a gray 0.5 frame
/// with one +Inf texel keeps its gray through MetalFX with the exposure held,
/// at 1 or another number. Without them (auto exposure, which the frame's +Inf
/// can black out) only completion without GPU errors is checked: what auto
/// exposure makes of it is MetalFX's and can change between macOS releases.
#[test]
fn temporal_upscale_held_exposure_survives_inf_texel() {
    let Some(m) = bridge("temporal_upscale_held_exposure_survives_inf_texel") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Gray 0.5 everywhere but one +Inf texel at (5, 5); depth 0.5, no motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[0x3800, 0x3800, 0x3800, 0x3c00]);
    }
    let inf = ((5 * in_w + 5) * 4) as usize;
    color_px[inf..inf + 3].copy_from_slice(&[0x7c00; 3]);
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    // HDR, inverted depth, auto exposure asked for, reset; then held or not.
    for held in [1.0f32, 0.03, 100.0, 0.0] {
        let errors_before = m.errors();
        let mut commands = Stream::default();
        let flags = 0x01u64 | 0x08 | 0x20 | (1 << 16) | (u64::from(held.to_bits()) << 32);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            [0.0, 0.0],
            [1.0, 1.0],
            1.0,
            0.0,
            flags,
        );
        let serial = m.submit(&mut commands).expect("submit +Inf temporal upscale");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "+Inf temporal upscale timed out (held at {held})");
        assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale of a +Inf frame made GPU errors (held at {held})");
        if held > 0.0 {
            let mut packed = vec![0u32; (out_w * out_h) as usize];
            m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
            let center = unpack(packed[(64 * out_w + 64) as usize]);
            for c in center {
                assert!((c - 0.5).abs() < 0.1, "exposure held at {held}: the +Inf texel blacked out the frame, center={center:?}");
            }
        }
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

/// `MACBOX_METALFX_CLAMP=1` (upscale flag bit 20): a gray 0.5 frame with a
/// block of texels far below 0, a +Inf and a NaN one comes out of MetalFX's
/// auto exposure as gray everywhere else, with nothing below 0 or not finite.
#[test]
fn temporal_upscale_clamps_what_is_no_colour() {
    let Some(m) = bridge("temporal_upscale_clamps_what_is_no_colour") else { return };
    let (size, out) = (64u32, 128u32);
    let texture = |format, size: u32, usage| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO, format, width: u64::from(size), height: u64::from(size), usage, storage: 0,
            ..Default::default()
        }).expect("texture").handle
    };
    let color = texture(format::mtl::RGBA16_FLOAT, size, 1);
    let depth = texture(format::mtl::R32_FLOAT, size, 1);
    let motion = texture(format::mtl::RG16_FLOAT, size, 1);
    let dst = texture(format::mtl::RGBA16_FLOAT, out, 1 | 2);
    let mut color_px: Vec<u16> = [0x3800, 0x3800, 0x3800, 0x3c00].repeat((size * size) as usize);
    let mut put = |x: u32, y: u32, half: u16| {
        let at = ((y * size + x) * 4) as usize;
        color_px[at..at + 3].fill(half);
    };
    for (x, y) in (8..12).flat_map(|y| (8..12).map(move |x| (x, y))) {
        put(x, y, 0xe400); // -1024
    }
    put(20, 8, 0x7c00);
    put(8, 20, 0x7e00);
    m.texture_region(color, true, (size, size), color_px.as_mut_ptr().cast(), (size * 8) as usize);
    let mut depth_px = vec![0.5f32; (size * size) as usize];
    m.texture_region(depth, true, (size, size), depth_px.as_mut_ptr().cast(), (size * 4) as usize);
    let mut motion_px = vec![0u16; (size * size * 2) as usize];
    m.texture_region(motion, true, (size, size), motion_px.as_mut_ptr().cast(), (size * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for reset in [1u64, 0] {
        let flags = 0x01u64 | 0x08 | 0x20 | (reset << 16) | (1 << 20);
        commands.temporal_upscale(
            color, depth, motion, 0, 0, dst, [size; 2], [out; 2], [size; 2], [0.0; 2], [1.0; 2], 1.0, 0.0, flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale made GPU errors");
    let mut got = vec![0u16; (out * out * 4) as usize];
    m.texture_region(dst, false, (out, out), got.as_mut_ptr().cast(), (out * 8) as usize);
    for (i, texel) in got.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i as u32 % out, i as u32 / out);
        for &half in &texel[..3] {
            assert!(half < 0x7c00 || half == 0x8000, "{half:#06x} at ({x}, {y})");
            // 0.45 to 0.55, away from the texels that were none.
            assert!(x.max(y) < 64 || (0x3733..=0x3866).contains(&half), "{half:#06x} at ({x}, {y}), not gray");
        }
    }
    for h in [color, depth, motion, dst] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_after_render_pass_with_depth32_stencil8() {
    let Some(m) = bridge("temporal_upscale_after_render_pass_with_depth32_stencil8") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::DEPTH32_FLOAT_STENCIL8, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private Depth32Float_Stencil8 depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h),
        usage: 1 | 2 | 16, storage: 0, ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    let errors_before = m.errors();
    let mut commands = Stream::default();
    // Clear color + motion + depth/stencil in a render pass so `rfence_armed` is
    // active right before `K_TEMPORAL_UPSCALE` splits into a dedicated retained CB.
    let clear = |tex| stream::Attachment { texture: tex, load: 1, store: 0, ..Default::default() };
    commands.pass(
        &[
            (clear(color.handle), [1.0, 0.5, 0.25, 1.0]),
            (clear(motion.handle), [0.0, 0.0, 0.0, 0.0]),
        ],
        Some((clear(depth.handle), 0.5)),
        Some((clear(depth.handle), 0)),
        (in_w, in_h),
        1,
        1,
    );
    commands.end_pass();
    // First temporal pass (mode 0, flags HDR | depthReversed | autoExposure | reset),
    // then a second temporal pass (reset=0), then a spatial pass (mode 1).
    for (i, mode) in [(0usize, 0u64), (1, 0), (2, 1)] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(i == 0) << 16) | (mode << 18);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            if i == 1 { [0.25, -0.1667] } else { [0.0, 0.0] },
            [1.0, 1.0],
            1.0,
            0.0,
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit render + temporal/spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "render + temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "render + temporal/spatial upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn f16_host_packed_fma_matches_software_within_ulp_bound() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "f16_host_packed_fma_matches_software_within_ulp_bound";
    let Some(m) = bridge(name) else { return };

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | u16::from(frac != 0);
        }
        let unbiased = exp - 127 + 15;
        if unbiased >= 31 {
            return sign | 0x7c00;
        }
        if unbiased <= 0 {
            if unbiased < -10 {
                return sign;
            }
            let mant = (frac | 0x80_0000) >> (1 - unbiased);
            return sign | ((mant + 0x1000) >> 13) as u16;
        }
        sign | ((unbiased as u16) << 10) | ((frac + 0x1000) >> 13) as u16
    }

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_lshl_b32 = |sdst: u8, src0: u32, src1: u32| 0x8F00_0000 | (sdst as u32) << 16 | src1 << 8 | src0;
    let vop1 = |op: u32, vdst: u8, src0: u32| 0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3p = |op: u16, vdst: u8, src: [u16; 3]| -> [u32; 2] {
        [
            0xCC00_0000 | (op as u32) << 16 | (1 << 14) | u32::from(vdst),
            (3 << 27)
                | ((u32::from(src[2]) & 0x1FF) << 18)
                | ((u32::from(src[1]) & 0x1FF) << 9)
                | (u32::from(src[0]) & 0x1FF),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    // 32x chained v_pk_fma_f16(acc, 0.5, orig_x) -> converges to distinct 2*x per input
    // (avoiding collapse to a single constant while bounding per-step ULP error).
    let mut fp16_words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        s_lshl_b32(20, 7, 128 + 5),
        vop2(0x25, 1, 0, 20),
        vop2(0x1A, 2, 1, 130),
        mubuf(0x0c, 2, 3, 8)[0],
        mubuf(0x0c, 2, 3, 8)[1],
        vop1(0x001, 4, 255),
        0x3800_3800u32,         // v4 = (0.5, 0.5)
        vop1(0x001, 5, 256 + 3), // v5 = orig_x (packed f16 pair)
    ];
    for _ in 0..32 {
        fp16_words.extend(vop3p(0x0E, 3, [256 + 3, 256 + 4, 256 + 5]));
    }
    fp16_words.extend(mubuf(0x1c, 2, 3, 12));
    fp16_words.push(0xBF81_0000);

    let fp16_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: fp16_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let f_ir = gdk_shader::ir::build(&fp16_native.code, false, 16).expect("fp16 ir");
    let f_st = gdk_shader::structure::structure(&f_ir).expect("fp16 st");
    let f_res = gdk_shader::resource::track(&f_ir, &fp16_native.layout, HwStage::Cs, Some(&f_st)).expect("fp16 res");
    let f_io = gdk_shader::io::raise(&f_ir, &fp16_native).expect("fp16 io");

    let build_dxil_fp16 = |f16_host: bool| -> Option<(ComputePipeline, usize)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            f16_host,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &fp16_native, &f_ir, &f_st, &f_io, &f_res, opts).expect("emit fp16");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont, false) {
            Ok(p) => p,
            Err(e) if e.contains("MACBOX_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("fp16 DXIL pipeline failed (f16_host={f16_host}): {e}"),
        };
        Some((pipe, sh.dxil.len()))
    };
    let Some((p_soft, soft_bytes)) = build_dxil_fp16(false) else { return };
    let Some((p_host, host_bytes)) = build_dxil_fp16(true) else { return };

    const PAIRS: usize = 65_536;
    const PBYTES: usize = PAIRS * 4;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let fp_in = m.new_buffer(PBYTES).expect("fp_in");
    let fp_soft = m.new_buffer(PBYTES).expect("fp_soft");
    let fp_host = m.new_buffer(PBYTES).expect("fp_host");
    // SAFETY: newly allocated shared buffer.
    let in_u16 = unsafe { std::slice::from_raw_parts_mut(fp_in.cpu as *mut u16, PAIRS * 2) };
    for (i, slot) in in_u16.iter_mut().enumerate() {
        *slot = f32_to_f16_bits(((i % 1024) as f32) * 0.005 - 2.0);
    }

    let ud_zeros = [0u8; 64];
    let run_fp16 = |pipe: ComputePipeline, out_gpu: u64| {
        // SAFETY: `heap` holds well over 2 Entries.
        unsafe {
            let e = heap.at.cast::<Entry>();
            e.add(0).write(Entry { gpu: fp_in.gpu, view: 0, metadata: PBYTES as u64 });
            e.add(1).write(Entry { gpu: out_gpu, view: 0, metadata: PBYTES as u64 });
        }
        let mut bs = Stream::default();
        bs.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &ud_zeros, [(PAIRS / 32) as u32, 1, 1]);
        bs.barrier();
        let ser = m.submit(&mut bs).expect("submit fp16");
        assert!(m.wait(ser, Duration::from_secs(10)) >= ser);
    };
    run_fp16(p_soft, fp_soft.gpu);
    run_fp16(p_host, fp_host.gpu);

    // SAFETY: GPU finished both runs.
    let s_u16 = unsafe { std::slice::from_raw_parts(fp_soft.cpu as *const u16, PAIRS * 2) };
    let h_u16 = unsafe { std::slice::from_raw_parts(fp_host.cpu as *const u16, PAIRS * 2) };
    let distinct: std::collections::HashSet<u16> = h_u16[..1024].iter().copied().collect();
    assert!(distinct.len() > 256, "expected varied FP16 outputs, got only {} distinct values", distinct.len());
    let max_ulp_host = s_u16.iter().zip(h_u16.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    println!("packed FP16 (32x v_pk_fma_f16): soft={soft_bytes}B host={host_bytes}B distinct={} max_ulp={max_ulp_host}", distinct.len());
    assert!(max_ulp_host <= 2, "f16_host ULP delta too high: {max_ulp_host}");
    assert!(host_bytes < soft_bytes, "host FP16 DXIL ({host_bytes}B) should be smaller than soft ({soft_bytes}B)");

    for h in [p_soft.handle, p_host.handle, fp_in.handle, fp_soft.handle, fp_host.handle, wh.handle] {
        m.release(h);
    }
}

/// `image_gather4_l`, which DXIL lacks, is lowered to four texel loads;
/// through the console's culling sampler (a transparent black border) a
/// texel of the footprint outside the level reads 0. Metal does not define
/// a read outside a texture, and the bridge's default drops the
/// converter's bounds checks, so the translation checks the bounds itself.
/// Over a 4x4 texture whose texel (x, y) holds 1 + x + 4y, lane i gathers
/// at ((i - 8) / 16, (24 - i) / 16), footprints from 3 texels outside on
/// one side to past the other.
#[cfg(macbox_dxc_metal)]
#[test]
fn a_gather_at_a_level_reads_0_outside_the_level() {
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::emit::{self, Options};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "a_gather_at_a_level_reads_0_outside_the_level";
    let Some(m) = bridge(name) else { return };
    let words: [u32; 28] = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF40C_0302,
        0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0x0
        0xF408_0502,
        0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 0x20
        // The culling sampler: a transparent black border, no mip filter.
        0xB008_01B6, // s_movk_i32 s8, 0x1b6
        0xBE89_03FF,
        0x00C0_0000, // s_mov_b32 s9, 0xc00000
        0xBE8A_03FF,
        0x1050_0000, // s_mov_b32 s10, 0x10500000
        0xBE8B_0380, // s_mov_b32 s11, 0
        0x4A02_00C8, // v_add_nc_u32 v1, -8, v0
        0x7E02_0B01, // v_cvt_f32_i32 v1, v1
        0x1002_02FF,
        0x3D80_0000, // v_mul_f32 v1, 1/16, v1
        0x4C04_0098, // v_sub_nc_u32 v2, 24, v0
        0x7E04_0B02, // v_cvt_f32_i32 v2, v2
        0x1004_04FF,
        0x3D80_0000, // v_mul_f32 v2, 1/16, v2
        0x7E06_0280, // v_mov_b32 v3, 0
        0x3428_0084, // v_lshlrev_b32 v20, 4, v0
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xF110_0108,
        0x0043_0401, // image_gather4_l v[4:7], v[1:3], s[12:19], s[8:11]
        0xBF8C_3F70, // s_waitcnt vmcnt(0)
        0xE078_1000,
        0x8005_0414, // buffer_store_dwordx4 v[4:7], v20, s[20:23], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut empty = b"DXBC".to_vec();
    empty.extend([0u8; 16]);
    for w in [1u32, 32, 0] {
        empty.extend(w.to_le_bytes());
    }
    let container = Container::parse(&empty).expect("an empty container");
    let ir = gdk_shader::ir::build(&native.code, false, 24).expect("ir");
    let st = gdk_shader::structure::structure(&ir).expect("structure");
    let res = gdk_shader::resource::track(&ir, &native.layout, HwStage::Cs, Some(&st)).expect("resources");
    let io = gdk_shader::io::raise(&ir, &native).expect("io");
    let sh = emit::emit_with(&container, &native, &ir, &st, &io, &res, Options::default()).expect("emit");
    let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
    let program = with_root_signature(&sh.dxil, &built.root.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&program, false) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let texel = |x: i32, y: i32| if (0..4).contains(&x) && (0..4).contains(&y) { (1 + x + 4 * y) as f32 } else { 0.0 };
    let mut texels: Vec<f32> = (0..16).flat_map(|i| [texel(i % 4, i / 4), 0.0, 0.0, 1.0]).collect();
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    const BYTES: usize = 32 * 16;
    let out = m.new_buffer(BYTES).expect("out");
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    // SAFETY: `heap` holds well over 2 entries; `out` is ours, BYTES long.
    let got = unsafe {
        let e = heap.at.cast::<Entry>();
        e.add(0).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        e.add(1).write(Entry { gpu: out.gpu, view: 0, metadata: BYTES as u64 });
        std::ptr::write_bytes(out.cpu as *mut u8, 0xEE, BYTES);
        std::slice::from_raw_parts(out.cpu as *const f32, 32 * 4)
    };
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, 0), &[0u8; 64], [1, 1, 1]);
    s.barrier();
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let mut outside = 0;
    for i in 0..32i32 {
        // floor(u × 4 − 0.5), exact for sixteenths.
        let first = |c: i32| (c * 4 - 8).div_euclid(16);
        let (x, y) = (first(i - 8), first(24 - i));
        let want = [texel(x, y + 1), texel(x + 1, y + 1), texel(x + 1, y), texel(x, y)];
        outside += want.iter().filter(|&&t| t == 0.0).count();
        assert_eq!(got[4 * i as usize..][..4], want, "lane {i}");
    }
    assert!(outside > 32, "{outside} texels outside");
    for h in [pipeline.handle, texture.handle, out.handle, wh.handle] {
        m.release(h);
    }
}

#[cfg(macbox_dxc_metal)]
#[test]
fn msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Constants { dwords: 4 },
            register: 0,
            space: 0,
            visibility: Visibility::Pixel,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 4, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("MACBOX_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("msaa pipeline: {e}"),
    };
    // 4x MSAA private render target (MTLTextureType2DMultisample = 4).
    let msaa = m
        .texture(TextureArgs {
            kind: 4,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 4,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("4x MSAA texture");
    // Case A: direct RenderTarget resolve destination.
    let dst_rt = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("direct resolve dst");
    // Case B: non-RenderTarget resolve destination (tests temp RT + blit fallback,
    // and also confirms the first resolve preserved the MSAA source).
    let dst_srv = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1,
            storage: 2,
            ..Default::default()
        })
        .expect("non-RT resolve dst");
    let out_a = Memory::new(1 << 16);
    let out_b = Memory::new(1 << 16);
    let wa = m.wrap(out_a.at, out_a.len).unwrap();
    let wb = m.wrap(out_b.at, out_b.len).unwrap();
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let att = stream::Attachment { texture: msaa.handle, load: 1, ..Default::default() };
    s.pass(&[(att, [0.0; 4])], None, None, (32, 32), 4, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 32, 32]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    s.barrier();
    s.resolve(msaa.handle, 0, 0, dst_rt.handle, 0, 0, RGBA8_UNORM, false);
    s.resolve(msaa.handle, 0, 0, dst_srv.handle, 0, 0, RGBA8_UNORM, false);
    s.barrier();
    s.download(dst_rt.handle, 0, 0, [0; 3], [32, 32, 1], wa.handle, 0, 256, 256 * 32);
    s.download(dst_srv.handle, 0, 0, [0; 3], [32, 32, 1], wb.handle, 0, 256, 256 * 32);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
    assert_eq!(m.errors(), 0, "MSAA resolve caused a Metal error");
    for (label, mem) in [("direct RT", &out_a), ("non-RT fallback", &out_b)] {
        let px = &mem.bytes()[0..4];
        assert!(
            px[0].abs_diff(64) <= 1 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(191) <= 1 && px[3] == 255,
            "{label} resolved pixel mismatch: {px:?}"
        );
    }
    for h in [wa.handle, wb.handle, msaa.handle, dst_rt.handle, dst_srv.handle, pipeline.handle] {
        m.release(h);
    }
}

fn fg_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn fg_f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
    }
}

#[test]
fn metalfx_frame_interpolator_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_works") else { return };
    const W: u32 = 640;
    const H: u32 = 360;

    let make_tex = |format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(W),
            height: u64::from(H),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG test texture")
    };

    let prev_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let curr_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let out_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 2 | 4);
    let depth_t = make_tex(format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(format::mtl::RG16_FLOAT, 1);
    let ui_t = make_tex(format::mtl::RGBA8_UNORM, 1);

    let c_row = u64::from(W) * 8;
    let c_img = c_row * u64::from(H);
    let d_row = u64::from(W) * 4;
    let d_img = d_row * u64::from(H);
    let m_row = u64::from(W) * 4;
    let m_img = m_row * u64::from(H);
    let u_row = u64::from(W) * 4;
    let u_img = u_row * u64::from(H);

    let up_prev = m.new_buffer(c_img as usize).expect("up_prev");
    let up_curr = m.new_buffer(c_img as usize).expect("up_curr");
    let up_d = m.new_buffer(d_img as usize).expect("up_d");
    let up_m = m.new_buffer(m_img as usize).expect("up_m");
    let up_u = m.new_buffer(u_img as usize).expect("up_u");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    // Static crisp UI marker at [512..528) x [52..68) (magenta).
    // SAFETY: `up_u` is a fresh shared Metal buffer of `u_img` bytes.
    let u_s = unsafe { std::slice::from_raw_parts_mut(up_u.cpu as *mut u8, u_img as usize) };
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            if (512..528).contains(&x) && (52..68).contains(&y) {
                u_s[i..i + 4].copy_from_slice(&[255, 0, 255, 255]);
            } else {
                u_s[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let mut init_s = Stream::default();
    init_s.upload(up_u.handle, 0, u_row, u_img, ui_t.handle, 0, 0, [0; 3], [W, H, 1]);
    let s0 = m.submit(&mut init_s).expect("upload ui");
    assert!(m.wait(s0, Duration::from_secs(5)) >= s0);

    let errors_before = m.errors();
    let bg_h = fg_f32_to_f16(0.05);
    let fg_h = fg_f32_to_f16(0.95);
    let one_h = fg_f32_to_f16(1.0);
    let zero_h = fg_f32_to_f16(0.0);
    let mv_dx = fg_f32_to_f16(-24.0);

    // 4 continuous frames: x0 = 120, 144, 168, 192 (step +24 px/frame).
    // On frame 3: prev=[168..248) center 207.5, curr=[192..272) center 231.5, midpoint=219.5.
    for frame in 0u32..4 {
        let prev_x0 = if frame == 0 { 120 } else { 120 + (frame - 1) * 24 };
        let curr_x0 = 120 + frame * 24;
        // SAFETY: previous submit completed via `m.wait`.
        let prev_s = unsafe { std::slice::from_raw_parts_mut(up_prev.cpu as *mut u16, (c_img / 2) as usize) };
        // SAFETY: as above.
        let curr_s = unsafe { std::slice::from_raw_parts_mut(up_curr.cpu as *mut u16, (c_img / 2) as usize) };
        // SAFETY: as above.
        let d_s = unsafe { std::slice::from_raw_parts_mut(up_d.cpu as *mut f32, (d_img / 4) as usize) };
        // SAFETY: as above.
        let m_s = unsafe { std::slice::from_raw_parts_mut(up_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let in_prev = x >= prev_x0 && x < prev_x0 + 80 && (120..240).contains(&y);
                let in_curr = x >= curr_x0 && x < curr_x0 + 80 && (120..240).contains(&y);
                if in_prev {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                } else {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                }
                if in_curr {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                    d_s[i] = 0.8;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                    d_s[i] = 0.1;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(up_prev.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_curr.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: ui_t.handle,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 1000.0,
            fov_deg: 60.0,
            aspect_ratio: W as f32 / H as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [W, H, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during MTLFXFrameInterpolator");

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u16, (c_img / 2) as usize) };
    let sample = |x: u32, y: u32| -> [f32; 3] {
        let i = (y * W + x) as usize * 4;
        [fg_f16_to_f32(out[i]), fg_f16_to_f32(out[i + 1]), fg_f16_to_f32(out[i + 2])]
    };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 150..290 {
        let c = sample(x, 180);
        assert!(c.iter().all(|v| v.is_finite()), "NaN/Inf in interpolated row at x={x}: {c:?}");
        let w = (f64::from(c[0]) + f64::from(c[1])) * 0.5 - 0.1;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "interpolated bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    // On macOS 26+ (MTLFXFrameInterpolator active), centroid sits at ~219.5;
    // on older macOS (blit copy fallback), curr_t sits at ~231.5.
    assert!(
        (213.0..=233.0).contains(&centroid),
        "unexpected interpolated/fallback centroid: {centroid:.2}"
    );
    let bg_px = sample(40, 40);
    assert!(bg_px[0] < 0.2 && bg_px[1] < 0.2 && bg_px[2] < 0.2, "bg_px={bg_px:?}");
    // When MetalFX FG ran (centroid near 219.5), the static UI marker is composited crisp.
    if centroid < 226.0 {
        let ui_px = sample(520, 60);
        assert!(
            ui_px[0] > 0.8 && ui_px[1] < 0.2 && ui_px[2] > 0.8,
            "UI overlay pixel expected crisp magenta, got {ui_px:?}"
        );
    }

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle, ui_t.handle,
        up_prev.handle, up_curr.handle, up_d.handle, up_m.handle, up_u.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_temporal_to_interpolator_chain_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_temporal_to_interpolator_chain_works") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 640;
    const OH: u32 = 360;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("chain test texture")
    };

    let color_in = make_tex(IW, IH, format::mtl::RGBA8_UNORM, 1 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);
    let up_prev = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let up_curr = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let fg_out = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);

    let c_row = u64::from(IW) * 4;
    let c_img = c_row * u64::from(IH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);
    let o_row = u64::from(OW) * 4;
    let o_img = o_row * u64::from(OH);

    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(o_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let zero_h = fg_f32_to_f16(0.0);
    // Box moves +12 px/frame at 320x180 (+24 px at 640x360).
    let mv_dx = fg_f32_to_f16(-12.0);
    let mut prev_h = up_prev.handle;
    let mut curr_h = up_curr.handle;

    for frame in 0..4u32 {
        let bx0 = 60 + frame * 12;
        let bx1 = bx0 + 40;
        // SAFETY: previous submit completed via `m.wait`.
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        // SAFETY: as above.
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        // SAFETY: as above.
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                let inside = x >= bx0 && x < bx1 && (60..120).contains(&y);
                if inside {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[240, 240, 20, 255]);
                    d_s[i] = 0.85;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[12, 12, 12, 255]);
                    d_s[i] = 0.10;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(stg_c.handle, 0, c_row, c_img, color_in.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        // Stage 1: MTLFXTemporalScaler upscales 320x180 -> 640x360 into `curr_h` (scale=1.0 in input px).
        let tflags = 0x08u64 | 0x20 | (u64::from(frame == 0) << 16);
        s.temporal_upscale(
            color_in.handle,
            depth_t.handle,
            motion_t.handle,
            0,
            0,
            curr_h,
            [IW, IH],
            [OW, OH],
            [IW, IH],
            [0.0, 0.0],
            [1.0, 1.0],
            1.0,
            0.0,
            tflags,
        );
        // Stage 2: MTLFXFrameInterpolator interpolates prev_h -> curr_h at 640x360 using 320x180 depth+MV
        // with input-pixel motion_scale = [1.0, 1.0] (NOT [2.0, 2.0]).
        if frame >= 1 {
            s.metalfx_interpolate(&MetalfxInterpolate {
                color: curr_h,
                prev_color: prev_h,
                depth: depth_t.handle,
                motion: motion_t.handle,
                ui: 0,
                output: fg_out.handle,
                motion_scale: [1.0, 1.0],
                jitter: [0.0, 0.0],
                delta_time: 1.0 / 60.0,
                near_plane: 0.1,
                far_plane: 1000.0,
                fov_deg: 60.0,
                aspect_ratio: OW as f32 / OH as f32,
                reset_history: frame == 1,
                depth_reversed: true,
                ui_composited: false,
            });
        }
        if frame == 3 {
            s.download(fg_out.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, o_row, o_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("chain frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "chain frame {frame} timed out");
        std::mem::swap(&mut prev_h, &mut curr_h);
    }
    assert_eq!(m.errors(), errors_before, "Metal error during temporal->interpolator chain");

    // Frame 2 box at 640x360: [168..248) center 207.5; frame 3: [192..272) center 231.5 -> midpoint 219.5.
    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, o_img as usize) };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 140..300u32 {
        let i = (180 * OW + x) as usize * 4;
        let r = f64::from(out[i]) / 255.0;
        let g = f64::from(out[i + 1]) / 255.0;
        let w = (r + g) * 0.5 - 0.15;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "chained temporal->FG bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    println!("MTLFXTemporalScaler->MTLFXFrameInterpolator chain centroid={centroid:.2} (expected ~219.5)");
    assert!(
        (218.0..=233.0).contains(&centroid),
        "chained temporal->FG midpoint expected near 219.5 (or ~231.5 on pre-macOS 26 fallback), got {centroid:.2}"
    );

    for h in [
        color_in.handle, depth_t.handle, motion_t.handle, up_prev.handle, up_curr.handle, fg_out.handle,
        stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

fn held_segment(waits: Vec<crate::hold::ValueWait>, done: u64, value: u64) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion thread.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The title's thread gives a submission 12 ms late, reading textures: the
/// GPU's gap before it is that stage's (`crate::gpu_gaps`), and work let go
/// late by a thread of ours was held. Where a test beside this one gave the
/// GPU work in between, it is done again, and at last skipped.
#[test]
fn a_gap_before_a_late_submission_is_its_stages() {
    use crate::gpu_gaps::{self, Stage};
    let name = "a_gap_before_a_late_submission_is_its_stages";
    let Some(m) = bridge(name) else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let queue = memory.at as usize + 0x100;
    let done = memory.at as u64;
    // Work of our own, 12 ms late, given and waited for: its serial, if it is
    // the only one done since the serial `before` was.
    let mut value = 0;
    let mut give = |before: u64, late: Option<Stage>, in_execute: bool| {
        value += 1;
        if in_execute {
            gpu_gaps::enter(Instant::now(), 0);
        }
        if let Some(stage) = late {
            let since = Instant::now();
            std::thread::sleep(Duration::from_millis(12));
            gpu_gaps::note(stage, since);
        }
        let mut segment = crate::list::metal::Segment::default();
        segment.stream.fill(w.handle, 4096, 1 << 16, 0);
        segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
        queue::hold(queue, std::sync::Arc::new(segment));
        if in_execute {
            gpu_gaps::leave(0);
        }
        wait_for_word(done, value);
        // Ours came after `before` and is done, so a single step is ours.
        (m.completed() == before + 1).then_some(before + 1)
    };
    let noting = gpu_gaps::seam::note_all();
    let found = (0..40).find_map(|_| {
        // The gaps of other work, 64 a call: only what comes now is looked at.
        (0..8).for_each(|_| m.note_gaps());
        gpu_gaps::take_lines(1.0, false);
        give(0, None, true);
        let first = m.completed();
        let late = give(first, Some(Stage::Detile), true)?;
        let held = give(late, Some(Stage::Detile), false)?;
        m.note_gaps();
        m.note_gaps();
        Some([(late, Stage::Detile, gpu_gaps::seam::before(late)?), (held, Stage::Held, gpu_gaps::seam::before(held)?)])
    });
    drop(noting);
    let Some(found) = found else {
        println!("SKIPPED {name}: other tests kept the GPU at work");
        m.release(w.handle);
        return;
    };
    for (serial, stage, (long, parts)) in found {
        println!("{:.2} ms before serial {serial}: {parts:?}", long as f64 / 1e6);
        let its = parts.iter().find(|p| p.0 == stage).map_or(0, |p| p.1);
        assert!(its >= 11_000_000 && its <= long, "{stage:?} had {its} ns of {long}: {parts:?}");
    }
    for line in gpu_gaps::take_lines(1.0, true) {
        println!("{line}");
    }
    m.release(w.handle);
}

/// A thread's CPU time is told in ns, also under Rosetta, whose
/// CLOCK_THREAD_CPUTIME_ID has 24 of them in a microsecond.
#[test]
fn a_threads_cpu_time_is_in_ns() {
    let Some(m) = bridge("a_threads_cpu_time_is_in_ns") else { return };
    let (since, had) = (Instant::now(), m.thread_cpu_ns());
    while since.elapsed() < Duration::from_millis(40) {}
    let ran = m.thread_cpu_ns() - had;
    assert!((4_000_000..=since.elapsed().as_nanos() as u64 + 1_000_000).contains(&ran), "{ran} ns of 40 ms");
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x100;
    queue::wait(queue as This, fence, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 7));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!queue::holds(queue), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

/// The title frees memory a list's write is still owed to: the write is
/// dropped, and those after it land, also in a page the write watch guards.
#[test]
fn a_write_owed_to_freed_memory_is_dropped_and_later_ones_land() {
    use crate::object::{HRESULT, S_OK, This, slot};
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
    let Some(_m) = bridge("a_write_owed_to_freed_memory_is_dropped_and_later_ones_land") else { return };
    const PAGE: usize = crate::watch::PAGE;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    // SAFETY: a fresh write-watched allocation of ours, as the runtime's pools are.
    let pages = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
    assert_ne!(pages, 0);
    let (freed, guarded) = (pages, pages + PAGE);
    let watched = crate::watch::track(guarded, PAGE, true).expect("tracked");
    watched.take(guarded, guarded + PAGE);
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x700;
    queue::wait(queue as This, fence, 1);
    let mut segment = crate::list::metal::Segment::default();
    let value = crate::queue::Written::Value;
    segment.after = vec![
        (freed as u64, value(1), 4),
        (freed as u64 + 8, value(1), 8),
        (guarded as u64, value(2), 4),
        (guarded as u64 + 8, value(3), 8),
        (done, value(4), 8),
    ];
    queue::hold(queue, std::sync::Arc::new(segment));
    let extent = crate::title_memory_freed(freed, PAGE);
    assert_eq!(extent, Some((freed, PAGE)));
    // SAFETY: ours; nothing reads it any more.
    assert_ne!(unsafe { VirtualFree(freed as *mut _, PAGE, MEM_DECOMMIT) }, 0);
    assert!(!watched.changed(guarded / PAGE));
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    wait_for_word(done, 4);
    // SAFETY: committed memory of ours, written by the completion thread before `done`.
    let landed = unsafe { ((guarded as *const u64).read_volatile(), (guarded as *const u64).add(1).read_volatile()) };
    assert_eq!(landed, (2, 3));
    assert!(watched.changed(guarded / PAGE), "the write watch sees it");
    drop(watched);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(pages as *mut _, 0, MEM_RELEASE) };
}

/// A queue Signal holds a reference to its fence until the value is set,
/// then lets it go, whether it is paid at once (an idle GPU) or held behind
/// a fence wait: the title may release the fence right after Signal, and
/// a Signal held behind work no longer leaks its reference.
#[test]
fn a_queue_signal_keeps_its_fence_until_its_value_is_set() {
    use crate::object::{HRESULT, S_OK, This, refs, slot};
    let Some(_m) = bridge("a_queue_signal_keeps_its_fence_until_its_value_is_set") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let make = || {
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        fence
    };
    let settled = |fence: This, value: u64| {
        let start = Instant::now();
        while crate::fence::value(fence) != value || refs(fence) != 1 {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "value {} with {} references",
                crate::fence::value(fence),
                refs(fence)
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let (fence, gate) = (make(), make());
    let queue = memory.at as usize + 0x300;
    queue::signal(queue as This, fence, 1);
    settled(fence, 1);
    queue::wait(queue as This, gate, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 9));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    queue::signal(queue as This, fence, 2);
    assert_eq!(refs(fence), 2, "a held Signal keeps its fence");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(gate, 0x50)(gate, 1), S_OK);
    wait_for_word(done, 9);
    settled(fence, 2);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(gate, 0x10)(gate), 0);
}

/// A queue's fence Wait keeps its fence until it is passed: the pump reads
/// the fence until then, and the title may release it first. A fence the
/// title released while a queue Signal and a queue Wait still had it is
/// freed by the last of them, and counted.
#[test]
fn a_queue_wait_keeps_its_fence_until_it_is_passed() {
    use crate::object::{HRESULT, S_OK, This, refs, slot};
    let Some(_m) = bridge("a_queue_wait_keeps_its_fence_until_it_is_passed") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let make = || {
        let mut fence = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
        fence
    };
    let cpu_signal = |fence: This, value: u64| {
        slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, value)
    };
    let release = |fence: This| slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence);
    let (gate, target) = (make(), make());
    let (a, b) = (memory.at as usize + 0x400, memory.at as usize + 0x500);
    queue::wait(a as This, gate, 1);
    queue::hold(a, held_segment(Vec::new(), done, 3));
    assert_eq!(refs(gate), 2, "a held Wait keeps its fence");
    assert_eq!(cpu_signal(gate, 1), S_OK);
    assert!(!queue::holds(a), "the CPU Signal left the work held");
    assert_eq!(refs(gate), 1, "the passed Wait let its fence go");
    wait_for_word(done, 3);
    // Queue b holds a Signal of `target` behind the gate; queue a waits
    // for it; the title lets `target` go.
    crate::fence::take_outlived();
    queue::wait(b as This, gate, 2);
    queue::signal(b as This, target, 1);
    queue::wait(a as This, target, 1);
    queue::hold(a, held_segment(Vec::new(), done, 4));
    assert_eq!(refs(target), 3, "the held Signal and the held Wait keep it");
    assert_eq!(release(target), 2, "the title's last Release");
    assert_eq!(cpu_signal(gate, 2), S_OK);
    wait_for_word(done, 4);
    let start = Instant::now();
    let mut outlived = 0;
    while outlived == 0 {
        assert!(start.elapsed() < Duration::from_secs(5), "the queue never let go of the fence");
        std::thread::sleep(Duration::from_millis(1));
        outlived += crate::fence::take_outlived();
    }
    assert_eq!(outlived, 1);
    assert_eq!(release(gate), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait { address: flag, bytes: 8, comparison: 7, reference: round, mask: u64::MAX };
        queue::hold(queue, held_segment(vec![wait], done, round));
        assert!(queue::holds(queue), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while queue::holds(queue) {
            assert!(start.elapsed() < Duration::from_millis(20), "round {round}: held {:?} after the store", start.elapsed());
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}

/// The depth plane of a combined depth-stencil texture moves to and from a
/// buffer, as a copy between D32_FLOAT_S8X24 and D32_FLOAT bounces it
/// (`list::metal`, `copy_region_inner`): a cleared depth comes back out of a
/// depth texture it was copied into.
#[test]
fn a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer() {
    let Some(m) = bridge("a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer") else {
        return;
    };
    let (w, h) = (64u32, 32u32);
    let depth_texture = |format| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
    };
    let ds = depth_texture(format::mtl::DEPTH32_FLOAT_STENCIL8).expect("Depth32Float_Stencil8");
    let d = depth_texture(format::mtl::DEPTH32_FLOAT).expect("Depth32Float");
    let memory = Memory::new(1 << 20);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    const BACK: u64 = 0x8_0000;

    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[], Some((clear(ds.handle), 0.75)), Some((clear(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(ds.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, image);
    s.barrier();
    s.upload(wrapped.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, BACK, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "the depth-plane copies made GPU errors");

    let words = memory.words();
    let texels = (w * h) as usize;
    let want = 0.75f32.to_bits();
    assert!(words[..texels].iter().all(|&x| x == want), "the depth plane read out of the depth-stencil texture");
    let back = (BACK / 4) as usize;
    assert!(words[back..back + texels].iter().all(|&x| x == want), "the depth texture it was copied into");
    for handle in [ds.handle, d.handle, wrapped.handle] {
        m.release(handle);
    }
}

/// D3D11.3 functional spec 5.2.3.1: a render target of a UINT or SINT format
/// cleared with floating point values takes "the closest value" (round to
/// nearest even, as 3.2.2 says for integer targets, clamped to the format's
/// range); NaN clears to 0, as 5.2.3.3 states for `ClearView`. This covers the
/// full-target clear, which the bridge makes with the pass's load action.
#[test]
fn integer_render_targets_clear_to_the_closest_value() {
    let Some(m) = bridge("integer_render_targets_clear_to_the_closest_value") else { return };
    let cases: [(u64, [f32; 4], [u32; 4]); 6] = [
        (format::mtl::RGBA32_UINT, [f32::INFINITY, f32::NAN, -1.0, 2.5], [u32::MAX, 0, 0, 2]),
        (
            format::mtl::RGBA32_SINT,
            [f32::NEG_INFINITY, f32::INFINITY, -2.5, f32::NAN],
            [i32::MIN as u32, i32::MAX as u32, -2i32 as u32, 0],
        ),
        (format::mtl::RGBA8_UINT, [300.0, 1.5, 0.5, 254.5], [255, 2, 0, 254]),
        (format::mtl::RGBA8_SINT, [-1.0, 200.0, -200.0, 1.5], [-1i32 as u32, 127, -128i32 as u32, 2]),
        (format::mtl::RGBA16_SINT, [-40000.0, 40000.0, -1.5, f32::NAN], [-32768i32 as u32, 32767, -2i32 as u32, 0]),
        (format::mtl::RGB10A2_UINT, [2000.0, 0.5, 2.5, 7.0], [1023, 0, 2, 3]),
    ];
    let mut wrong = Vec::new();
    for (fmt, colour, want) in cases {
        let target = m
            .texture(TextureArgs { kind: 2, format: fmt, width: 1, height: 1, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("integer target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, colour)], None, None, (1, 1), 1, 1);
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        // Each channel as a 32-bit word, signed channels sign-extended.
        let got: [u32; 4] = match fmt {
            format::mtl::RGBA8_UINT | format::mtl::RGBA8_SINT => {
                let mut b = [0u8; 4];
                m.texture_region(target.handle, false, (1, 1), b.as_mut_ptr(), 4);
                if fmt == format::mtl::RGBA8_SINT { b.map(|x| i32::from(x as i8) as u32) } else { b.map(u32::from) }
            }
            format::mtl::RGBA16_SINT => {
                let mut h = [0i16; 4];
                m.texture_region(target.handle, false, (1, 1), h.as_mut_ptr().cast(), 8);
                h.map(|x| i32::from(x) as u32)
            }
            format::mtl::RGB10A2_UINT => {
                let mut w = [0u32; 1];
                m.texture_region(target.handle, false, (1, 1), w.as_mut_ptr().cast(), 4);
                [w[0] & 0x3ff, w[0] >> 10 & 0x3ff, w[0] >> 20 & 0x3ff, w[0] >> 30]
            }
            _ => {
                let mut w = [0u32; 4];
                m.texture_region(target.handle, false, (1, 1), w.as_mut_ptr().cast(), 16);
                w
            }
        };
        m.release(target.handle);
        if got != want {
            wrong.push(format!("format {fmt} cleared with {colour:?}: got {got:x?}, want {want:x?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("; "));
}
