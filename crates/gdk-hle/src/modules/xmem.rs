//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, RwLock};

use gdk_core::memory_trace::{self, Kind};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, ERROR_INVALID_ADDRESS, HANDLE, INVALID_HANDLE_VALUE,
    SetLastError,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile3, MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE,
    SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Direct-mapped Metal physical reservations (`start -> end`): single committed
/// Wine regions where `XMemMapPhysicalPages` remaps `MetalPhysicalHeap` slices
/// directly via `mach_vm_remap` / `metal_detach_view` with zero wineserver
/// `MapViewOfFile3` / `UnmapViewOfFile2` churn.
static DIRECT_RESERVATIONS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());

fn in_direct_reservation(base: usize, len: usize) -> bool {
    let Some(end) = base.checked_add(len) else { return false };
    let map = DIRECT_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=base).next_back().is_some_and(|(_, &r_end)| end <= r_end)
}

fn take_direct_reservation(base: usize) -> Option<usize> {
    DIRECT_RESERVATIONS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&base)
        .map(|end| end.saturating_sub(base))
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// The title's own memory, as `XMemGetWorkingSetStatistics` can tell it
// (`MACBOX_XMEM_TITLE_USED=1`): physical pages, what XMem committed, and
// `XMemAllocDefault`'s heap blocks. Kept whatever the switch says, for the
// log.

/// Physical pages held (updated under the physical lock).
static TITLE_PAGES: AtomicUsize = AtomicUsize::new(0);
/// Bytes of live [`XMemAllocDefault`] heap blocks, as the title asked.
static TITLE_HEAP: AtomicUsize = AtomicUsize::new(0);

fn add_saturating(counter: &AtomicUsize, n: usize) {
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
        Some(v.saturating_add(n))
    });
}

fn sub_saturating(counter: &AtomicUsize, n: usize) {
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
        Some(v.saturating_sub(n))
    });
}

/// Distinct ranges `[start, end)` (host pages) and their bytes.
#[derive(Debug, Default)]
struct LiveRanges {
    ranges: BTreeMap<usize, usize>,
    bytes: usize,
}

impl LiveRanges {
    const fn new() -> LiveRanges {
        LiveRanges {
            ranges: BTreeMap::new(),
            bytes: 0,
        }
    }

    /// `[start, end)` is committed (again, maybe in part).
    fn add(&mut self, start: usize, end: usize) {
        if end <= start {
            return;
        }
        let touching: Vec<(usize, usize)> = self
            .ranges
            .range(..=end)
            .rev()
            .take_while(|&(_, &b)| b >= start)
            .map(|(&a, &b)| (a, b))
            .collect();
        let (mut s, mut e) = (start, end);
        for (a, b) in touching {
            self.ranges.remove(&a);
            self.bytes -= b - a;
            s = s.min(a);
            e = e.max(b);
        }
        self.ranges.insert(s, e);
        self.bytes += e - s;
    }

    /// `[start, end)` is decommitted or released.
    fn remove(&mut self, start: usize, end: usize) {
        if end <= start {
            return;
        }
        let overlapping: Vec<(usize, usize)> = self
            .ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &b)| b > start)
            .map(|(&a, &b)| (a, b))
            .collect();
        for (a, b) in overlapping {
            self.ranges.remove(&a);
            self.bytes -= b.min(end) - a.max(start);
            if a < start {
                self.ranges.insert(a, start);
            }
            if b > end {
                self.ranges.insert(end, b);
            }
        }
    }

    /// Bytes of `[start, end)` held.
    #[cfg(test)]
    fn covered(&self, start: usize, end: usize) -> usize {
        self.ranges
            .range(..end)
            .rev()
            .take_while(|&(_, &b)| b > start)
            .map(|(&a, &b)| b.min(end).saturating_sub(a.max(start)))
            .sum()
    }

    /// Whether a range holds `at`.
    fn holds(&self, at: usize) -> bool {
        self.ranges
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &b)| b > at)
    }
}

/// What XMem committed ([`LiveRanges`]), and the reservations
/// [`XMemVirtualAlloc`] made at addresses of its choice (`base -> len`),
/// so a release of one (size 0) knows its extent without asking the host.
struct Own {
    live: LiveRanges,
    reserved: BTreeMap<usize, usize>,
}

static OWN: Mutex<Own> = Mutex::new(Own {
    live: LiveRanges::new(),
    reserved: BTreeMap::new(),
});
/// [`Own::live`]'s bytes, read without the lock.
static OWN_LIVE: AtomicUsize = AtomicUsize::new(0);

fn own() -> MutexGuard<'static, Own> {
    OWN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The host pages `[at, at + size)` touches.
fn host_pages(at: usize, size: usize) -> (usize, usize) {
    const HOST_PAGE: usize = 4096;
    let end = at.saturating_add(size).saturating_add(HOST_PAGE - 1) & !(HOST_PAGE - 1);
    (at & !(HOST_PAGE - 1), end)
}

/// [`XMemVirtualAlloc`] made a reservation at `at` (of its choice) and
/// committed `committed` of it.
fn own_allocated(at: usize, size: usize, reserved: bool, committed: bool) {
    if !reserved && !committed {
        return;
    }
    let mut own = own();
    if reserved {
        own.reserved.insert(at, size);
    }
    if committed {
        let (start, end) = host_pages(at, size);
        own.live.add(start, end);
        OWN_LIVE.store(own.live.bytes, Ordering::Relaxed);
    }
}

/// The host's `VirtualFree(address, size, kind)`, with what it decommits
/// or releases taken out of [`OWN`]. The lock is held across the call
/// when it may free tracked memory, so a commit of the same addresses on
/// another thread right after it is counted after the free. A release
/// (size 0) of a reservation [`XMemVirtualAlloc`] did not make, of which
/// a range is held at its base, asks the host for the allocation's
/// extent; held ranges any other free leaves behind stay counted.
fn free_tracked(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    let frees = kind & (MEM_DECOMMIT | MEM_RELEASE) != 0
        && kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0;
    let at = address as usize;
    let mut held = frees.then(own);
    let span = held.as_deref().and_then(|own| match size {
        0 => own
            .reserved
            .get(&at)
            .map(|&len| (at, at.saturating_add(len)))
            .or_else(|| own.live.holds(at).then(|| allocation_span(at)).flatten()),
        _ => Some(host_pages(at, size)),
    });
    // SAFETY: the caller's arguments, as the title or XMem passed them.
    let ok = unsafe { VirtualFree(address, size, kind) };
    if ok != 0
        && let Some(own) = held.as_deref_mut()
    {
        if let Some((start, end)) = span {
            own.live.remove(start, end);
            OWN_LIVE.store(own.live.bytes, Ordering::Relaxed);
        }
        if kind & MEM_RELEASE != 0 && size == 0 {
            own.reserved.remove(&at);
        }
    }
    ok
}

/// The extent of the allocation whose base is `base`, from the host.
fn allocation_span(base: usize) -> Option<(usize, usize)> {
    let mut at = base;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size; our own process.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &mut m,
                size_of_val(&m),
            )
        };
        if got == 0 || m.AllocationBase as usize != base || m.RegionSize == 0 {
            break;
        }
        at = (m.BaseAddress as usize).saturating_add(m.RegionSize);
    }
    (at > base).then_some((base, at))
}

/// The title's own memory: `pages` physical pages, `live` bytes XMem
/// committed and `heap` bytes of heap blocks.
fn own_bytes(pages: usize, live: usize, heap: usize) -> usize {
    pages
        .saturating_mul(PAGE)
        .saturating_add(live)
        .saturating_add(heap)
}

/// What `XMemGetWorkingSetStatistics` tells as used: the title's own
/// memory with `MACBOX_XMEM_TITLE_USED=1`, else the process figure.
fn told(own: usize, process: usize, on: bool) -> usize {
    if on { own } else { process }
}

/// `MACBOX_XMEM_TITLE_USED=1`: tell the title its own memory as used.
fn title_used_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| title_used_switch(std::env::var("MACBOX_XMEM_TITLE_USED").ok().as_deref()))
}

fn title_used_switch(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// `VirtualFree`'s joining of placeholders side by side (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 1;

/// The placeholder reservations `XMemVirtualAlloc` made of 64 KiB-page
/// reservations (`start -> (end, split by the title)`): the title sees each
/// as one reservation, which mapping pieces of it splits into placeholders
/// of their own, and [`join_placeholders`] may join those again. Never
/// across two reservations (a later release at the second one's base would
/// fail), nor in one the title split or joined itself (its pieces are its
/// own then).
static PLACEHOLDER_RESERVATIONS: Mutex<BTreeMap<usize, (usize, bool)>> =
    Mutex::new(BTreeMap::new());

fn placeholder_reservations() -> MutexGuard<'static, BTreeMap<usize, (usize, bool)>> {
    PLACEHOLDER_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Records the placeholder reservation `[at, at + len)`, in place of any
/// record it overlaps (gone without our seeing its release).
fn placeholder_reserved(at: usize, len: usize) {
    let end = at.saturating_add(len);
    let mut map = placeholder_reservations();
    let stale: Vec<usize> = map
        .range(..end)
        .filter(|&(&start, &(e, _))| start < end && e > at)
        .map(|(&start, _)| start)
        .collect();
    for start in stale {
        map.remove(&start);
    }
    map.insert(at, (end, false));
}

/// Whether `[base, base + len)` lies in one recorded placeholder
/// reservation the title has not split or joined itself.
fn joinable(base: usize, len: usize) -> bool {
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    let map = placeholder_reservations();
    map.range(..=base)
        .next_back()
        .is_some_and(|(_, &(r_end, split))| !split && end <= r_end)
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (a console
/// title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field).
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    virtual_alloc(base, size, kind, flags, protect, 0)
}

/// [`XMemVirtualAlloc`], and a reservation at an address of our choice
/// aligned to `align` too (a power of two above 64 KiB; 0 or less: the
/// host's 64 KiB, or 2 MiB for 2 MiB pages).
fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    align: usize,
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    // mac: the protection as the title asked, before the console bits go.
    let asked = protect;
    let pages = if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        2 * MIB
    } else {
        0
    };
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: pages.max(if align > PAGE { align } else { 0 }),
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (a console title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    // A placeholder the title did not ask for: ours to split and join.
    let ours = placeholder && kind & MEM_RESERVE_PLACEHOLDER == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    let mut direct_metal = false;
    if placeholder {
        if base.is_null() && gdk_gpu::metal_physical_heaps() {
            // Direct-mapped Metal physical reservation: one committed region in
            // Wine, remapped per slice via `mach_vm_remap` with no wineserver views.
            kind |= MEM_RESERVE | MEM_COMMIT;
            protect = PAGE_READWRITE;
            direct_metal = true;
        } else {
            kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
        }
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy; placeholders cannot be
        // watched (their physical-page views are copied whole). Nor is
        // anything under Rosetta, where Wine's watch faults on first writes
        // Rosetta cannot resume (`gdk_gpu::fault_tracking`), nor with
        // `MACBOX_XMEM_WRITE_WATCH=0` (`gdk_gpu::pool_write_watch`).
        if !placeholder && kind & MEM_RESERVE_PLACEHOLDER == 0 && gdk_gpu::pool_write_watch() {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER, k: u32, p: u32| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            k,
            p,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    // Zero-copy buffers (`MACBOX_ALIAS_BUFFERS`): what of a commit at a
    // given address was not committed before it.
    let aliasing = gdk_gpu::alias_buffers();
    let before = (aliasing && !base.is_null() && kind & MEM_COMMIT != 0)
        .then(|| gdk_gpu::alias_uncommitted(base as usize, size));
    let mut at = allocate(&mut parameter, kind, protect);
    // If Wine refused a direct committed reservation (e.g. commit limit), fall
    // back seamlessly to a regular placeholder reservation.
    if at.is_null() && direct_metal {
        let error = std::io::Error::last_os_error();
        direct_metal = false;
        kind = (kind & !MEM_COMMIT) | MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
        protect = PAGE_NOACCESS;
        at = allocate(&mut parameter, kind, protect);
        tracing::info!(
            size,
            %error,
            placeholder = !at.is_null(),
            "XMemVirtualAlloc: a direct Metal reservation was refused; placeholders instead"
        );
    }
    // A 32-bit request that found no room below 4 GiB: the guards there
    // make way for it. A guard fits a request aligned above 64 KiB only
    // with room to align it in.
    if at.is_null() && constrained && highest < FOUR_GIB {
        let fits = size.saturating_add(align.saturating_sub(PAGE));
        at = low_guards::retry(fits, || allocate(&mut parameter, kind, protect));
    }
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "XMemVirtualAlloc refused"
            );
        }
    }
    if !at.is_null() {
        memory_trace::record(
            Kind::VirtualAllocated,
            at as usize,
            size,
            [kind.into(), flags, protect.into()],
        );
    }
    if !at.is_null() && ours && !direct_metal {
        placeholder_reserved(at as usize, size);
    }
    if !at.is_null() && direct_metal {
        DIRECT_RESERVATIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(at as usize, (at as usize).saturating_add(size));
        gdk_gpu::metal_physical_reserved(at as usize, size);
    }
    // A fresh reservation: no wrap of ours can rightly be over it.
    if !at.is_null() && base.is_null() {
        gdk_gpu::title_memory_reserved(at as usize, size);
    }
    // Committed title memory: never a placeholder, which the direct-Metal
    // path above commits on the host.
    let committed = !at.is_null()
        && !placeholder
        && kind & MEM_COMMIT != 0
        && kind & MEM_RESERVE_PLACEHOLDER == 0;
    if committed {
        gdk_gpu::title_memory_committed(at as usize, size);
    }
    if !at.is_null() {
        own_allocated(at as usize, size, base.is_null(), committed);
    }
    if !at.is_null() && aliasing {
        let eligible = kind & MEM_COMMIT != 0
            && kind & MEM_RESERVE_PLACEHOLDER == 0
            && protect == PAGE_READWRITE
            && (at as usize).is_multiple_of(PAGE)
            && size >= PAGE
            && size.is_multiple_of(PAGE);
        gdk_gpu::alias_committed(at as usize, size, base.is_null(), eligible, before.as_deref());
    }
    // mac: stage 2's counts (`internal notes`, I0;
    // `MACBOX_ALIAS_PHYSICAL` set): the reservations physical pages are
    // mapped into, and their sizes.
    if placeholder && !at.is_null() && gdk_gpu::physical_counts() {
        gdk_gpu::physical_reserved(at as usize, size);
        // mac: stage 2's GPU side (`=gpu`): the reservation's pieces.
        if gdk_gpu::physical_gpu_mode() {
            gdk_gpu::alias_physical_reserved(at as usize, size);
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    // mac: `MACBOX_MEMORY_KINDS` (one load without it).
    if !at.is_null() && gdk_gpu::memory_kinds() {
        gdk_gpu::memory_kind_region(at as usize, size, asked, flags);
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (a console title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        if in_direct_reservation(address as usize, 1)
            && key_at(&physical(), address as usize).is_none()
        {
            info.host.State = MEM_RESERVE;
            info.host.Protect = PAGE_NOACCESS;
        }
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out. The title can write it (an underrun), so a free
/// trusts the layout recorded in [`BLOCKS`] instead; a header that no
/// longer matches it is reported.
const HEADER: usize = 2 * size_of::<usize>();

/// What [`XMemAllocDefault`] handed out at an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    /// A block of the host heap, allocated with this layout.
    Heap(Layout),
    /// A whole reservation (`ALLOC_32BIT`).
    Reserved,
}

/// A hash for keys that are addresses: one multiply, folded so the low
/// bits the map's buckets use depend on every bit (blocks are 16-aligned).
#[derive(Default, Clone, Copy)]
struct AddressHasher(u64);

impl std::hash::Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn write_usize(&mut self, n: usize) {
        let h = (self.0 ^ n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 32);
    }
}

type BlockMap = HashMap<usize, Block, std::hash::BuildHasherDefault<AddressHasher>>;

/// Shards of [`BLOCKS`], so that threads allocating at once seldom wait.
const BLOCK_SHARDS: usize = 64;

/// Every live [`XMemAllocDefault`] block and reservation by the address
/// handed out: a free is served only for an address found here, and by
/// what was recorded. A double free, an interior or foreign pointer, or
/// attributes that differ from the allocation's then free nothing or the
/// right thing, where a header read from title memory freed whatever it
/// named in the heap the title's own objects live in. A stale free of an
/// address handed out again since is not told apart.
static BLOCKS: LazyLock<[Mutex<BlockMap>; BLOCK_SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::new(BlockMap::default())));

fn blocks(user: usize) -> MutexGuard<'static, BlockMap> {
    let shard = ((user >> 4) ^ (user >> 10)) % BLOCK_SHARDS;
    BLOCKS[shard].lock().unwrap_or_else(|e| e.into_inner())
}

/// Records `block` at `user`; false, with nothing recorded, if the map
/// cannot grow (no panic may cross the title's call).
fn register(user: usize, block: Block) -> bool {
    #[cfg(test)]
    if tests::REFUSE_REGISTER.with(std::cell::Cell::get) {
        return false;
    }
    let mut blocks = blocks(user);
    if blocks.try_reserve(1).is_err() {
        return false;
    }
    blocks.insert(user, block);
    true
}

/// Takes the record of the block at `user`, if it is live.
fn unregister(user: usize) -> Option<Block> {
    blocks(user).remove(&user)
}

/// Frees nothing that is not live: the first ten such frees are logged,
/// then every 1024th.
fn refused_free(address: usize, attributes: u64) {
    static REFUSED: AtomicUsize = AtomicUsize::new(0);
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 10 || n.is_multiple_of(1024) {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            attributes = format_args!("{attributes:#x}"),
            times = n,
            "XMemFreeDefault: no live block there (a double, interior or foreign free); nothing freed"
        );
    }
}

/// Header words below a block that differ from its recorded layout at
/// its free (the title wrote below its block), for tests.
static HEADER_MISMATCHES: AtomicUsize = AtomicUsize::new(0);

/// Reports a block whose header the title overwrote: the first ten, then
/// every 1024th.
fn header_mismatch(address: usize, attributes: u64, layout: Layout, header: [usize; 2]) {
    let n = HEADER_MISMATCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 10 || n.is_multiple_of(1024) {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            attributes = format_args!("{attributes:#x}"),
            size = layout.size(),
            align = layout.align(),
            header = format_args!("[{:#x}, {:#x}]", header[0], header[1]),
            times = n,
            "XMemFreeDefault: the title wrote below its block; freed by the recorded layout"
        );
    }
}

/// The alignment a 32-bit [`XMemAllocDefault`] reservation is given: the
/// attributes' alignment field when it asks for more than the host's
/// 64 KiB and `on` (`MACBOX_XMEM_ALIGN32` is not `0`); else 0, the 64 KiB
/// a reservation always has. The page-size field is not read: what its
/// values mean is not checked against the platform's header.
fn align32(attributes: u64, on: bool) -> usize {
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f);
    if on && align > PAGE { align } else { 0 }
}

/// `MACBOX_XMEM_ALIGN32=0`: 32-bit [`XMemAllocDefault`] reservations get
/// the host's 64 KiB alignment whatever the attributes ask, as before.
fn align32_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| align32_switch(std::env::var("MACBOX_XMEM_ALIGN32").ok().as_deref()))
}

fn align32_switch(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The routines the title set with [`XMemSetAllocationHooks`] (each 0 for
/// the default); [`RUNTIME_SET`] says they are set, stored last.
static RUNTIME_ALLOC: AtomicUsize = AtomicUsize::new(0);
static RUNTIME_FREE: AtomicUsize = AtomicUsize::new(0);
static RUNTIME_SET: AtomicBool = AtomicBool::new(false);

/// Sets the routines [`XMemAlloc`] and [`XMemFree`] call from now on, in
/// place of the exe's `__XMemAllocationHooks__`; a null routine is the
/// default allocator's, and two nulls go back to the exe's export (or the
/// default without one). Atomics, not a lock: `XMemAlloc` and `XMemFree`
/// stay lock-free. Returns 1 (if the platform's routine returns nothing,
/// the caller ignores it).
pub extern "system" fn XMemSetAllocationHooks(alloc: usize, free: usize) -> BOOL {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            alloc = format_args!("{alloc:#x}"),
            free = format_args!("{free:#x}"),
            "XMemSetAllocationHooks: the title sets its allocator"
        );
    });
    if alloc == 0 && free == 0 {
        RUNTIME_SET.store(false, Ordering::Release);
        RUNTIME_ALLOC.store(0, Ordering::Relaxed);
        RUNTIME_FREE.store(0, Ordering::Relaxed);
        return 1;
    }
    RUNTIME_ALLOC.store(alloc, Ordering::Relaxed);
    RUNTIME_FREE.store(free, Ordering::Relaxed);
    RUNTIME_SET.store(true, Ordering::Release);
    1
}

/// The allocation and free routines: those the title set with
/// [`XMemSetAllocationHooks`], else those its exe exports as
/// `__XMemAllocationHooks__` (a console title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    if RUNTIME_SET.load(Ordering::Acquire) {
        return [
            RUNTIME_ALLOC.load(Ordering::Relaxed),
            RUNTIME_FREE.load(Ordering::Relaxed),
        ];
    }
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        let at = virtual_alloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
            align32(attributes, align32_on()),
        );
        if !at.is_null() && !register(at as usize, Block::Reserved) {
            release_reservation(at);
            return std::ptr::null_mut();
        }
        return at;
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (a console title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    let user = unsafe { block.add(layout.align()) };
    if !register(user as usize, Block::Heap(layout)) {
        // SAFETY: just allocated with `layout`, and handed to no one.
        unsafe { dealloc(block, layout) };
        return std::ptr::null_mut();
    }
    // SAFETY: as above.
    unsafe {
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
    }
    memory_trace::record(Kind::HeapAllocated, user as usize, size, [attributes, 0, 0]);
    add_saturating(&TITLE_HEAP, size);
    user.cast()
}

/// Frees what [`XMemAllocDefault`] returned: what it recorded there,
/// whatever the attributes say.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    match unregister(address as usize) {
        Some(Block::Heap(layout)) => {
            let user = address.cast::<u8>();
            // SAFETY: a live block of `layout` with the header below `user`.
            unsafe {
                let header = user.sub(HEADER).cast::<[usize; 2]>().read();
                if header != [layout.size(), layout.align()] {
                    header_mismatch(address as usize, attributes, layout, header);
                }
                memory_trace::record(
                    Kind::HeapFreed,
                    address as usize,
                    layout.size() - layout.align(),
                    [attributes, 0, 0],
                );
                sub_saturating(&TITLE_HEAP, layout.size() - layout.align());
                let block = user.sub(layout.align());
                let size = layout.size() - layout.align();
                if !quarantine_block(user, size, block, layout, attributes) {
                    dealloc(block, layout);
                }
            }
        }
        Some(Block::Reserved) => release_reservation(address),
        // A 32-bit reservation made some other way: the host checks
        // `address`, as it did before every free was recorded.
        None if attributes & ALLOC_32BIT != 0 => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    address = format_args!("{address:p}"),
                    "XMemFreeDefault: a 32-bit free of no XMemAllocDefault block; released as a reservation"
                );
            });
            release_reservation(address);
        }
        None => refused_free(address as usize, attributes),
    }
}

/// Releases the whole reservation at `address`, unwrapping Metal's views of
/// it and the write guards' notes first.
fn release_reservation(address: *mut c_void) {
    if gdk_gpu::alias_buffers() {
        gdk_gpu::unalias_region(address as usize);
    }
    memory_trace::record(
        Kind::VirtualFreeRequested,
        address as usize,
        0,
        [MEM_RELEASE.into(), 0, 0],
    );
    let freed = gdk_gpu::title_memory_freed(address as usize, 0);
    // The host checks that `address` is a reservation's base.
    if free_tracked(address, 0, MEM_RELEASE) != 0 {
        let (at, len) = freed.unwrap_or((address as usize, 0));
        memory_trace::record(Kind::VirtualFreed, at, len, [MEM_RELEASE.into(), 0, 0]);
        if freed.is_some() {
            gdk_gpu::title_memory_remapped(at, len);
        }
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    /// Pagefile section handle (`0` if creation failed), initialized lazily on
    /// Metal so direct-mapped reservations never allocate unused Wine sections.
    handle: OnceLock<usize>,
    size: usize,
    /// Optional shared CPU/GPU backing. The file still supplies Wine's
    /// placeholder-view metadata.
    ///
    /// mac: in every build, with `MACBOX_ALIAS_PHYSICAL=cpu`
    /// (`gdk_gpu::physical_heap`); every title view of the section's
    /// pages is remapped onto it ([`map`]), and [`Section::whole`] is it.
    shared: Option<gdk_gpu::PhysicalHeap>,
    /// Optional shared Metal backing (`MACBOX_GPU=metal`).
    metal: Option<gdk_gpu::MetalPhysicalHeap>,
    /// Our own view of the whole section, mapped the first time a
    /// DirectStorage request writes its pages and kept while the section
    /// lives (0: it could not be mapped). A view per request cost a map
    /// and an unmap, and under Wine each holds the process's one
    /// virtual-memory lock across a wineserver request: every page fault
    /// and protection change on other threads waits for it .
    whole: OnceLock<usize>,
}

// SAFETY: a section handle may be used from any thread, and the view is
// plain memory.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    /// Returns the OS section handle, creating it lazily when a Metal section
    /// actually falls back to a non-direct placeholder view.
    fn handle(&self) -> Option<HANDLE> {
        let raw = *self.handle.get_or_init(|| {
            // SAFETY: plain section creation; file supplies Wine's placeholder metadata.
            let h = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                    (self.size as u64 >> 32) as u32,
                    self.size as u32,
                    std::ptr::null(),
                )
            };
            h as usize
        });
        (raw != 0).then_some(raw as HANDLE)
    }

    /// The address of our view of the whole section, mapped the first time;
    /// `None` if the host would not map it.
    fn whole(&self) -> Option<usize> {
        if let Some(shared) = &self.shared {
            return Some(shared.cpu_address());
        }
        if let Some(metal) = &self.metal {
            return Some(metal.cpu_address());
        }
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let handle = self.handle()?;
        let at = *self.whole.get_or_init(|| {
            // SAFETY: our section; the view is ours until the section drops.
            unsafe { MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, self.size) }.Value as usize
        });
        (at != 0).then_some(at)
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // mac: stage 2's counts.
        if gdk_gpu::physical_counts() {
            gdk_gpu::physical_section(self.size, -1);
        }
        if let Some(&at) = self.whole.get()
            && at != 0
        {
            // SAFETY: our view of the section; nothing borrows it any more
            // (views of it hold the section).
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                })
            };
        }
        if let Some(&raw) = self.handle.get()
            && raw != 0
        {
            // SAFETY: our handle; views keep the section alive on their own.
            unsafe { CloseHandle(raw as HANDLE) };
        }
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each slice (section, page index) is mapped: the addresses of
    /// its page in every view showing it (the GPU side's change tracking
    /// follows writes through one view to the others,
    /// `gdk_gpu::title_memory_aliased`).
    shown: HashMap<(usize, usize), Vec<usize>>,
    /// Once numbers are given again: the free ones from [`FIRST_PAGE`] to
    /// [`PAGE_LIMIT`], as runs (start to end, apart and not touching),
    /// kept up as pages are given and freed so that giving one never sorts
    /// every live number under this lock. `None` until then; from then on
    /// they hold [`Physical::next_page`]'s numbers too, so it gives none.
    free: Option<BTreeMap<usize, usize>>,
    /// Metal submission token that must complete before an unmapped
    /// physical slice `(section_ptr, page_index)` is remapped or overwritten
    /// by DirectStorage. An entry stays until a caller has waited past it
    /// ([`Physical::pending_unmap`]): callers wait outside this lock, and
    /// another caller reusing the slice meanwhile must wait too.
    unmapped_until: HashMap<(usize, usize), u64>,
}

/// The first page number given out; 0 stays unused.
const FIRST_PAGE: usize = 0x10_0000;
/// Numbers from here on do not survive the title's 21-bit `number >> 4`
/// ([`FRAMES`]).
const PAGE_LIMIT: usize = 1 << 25;

impl Physical {
    /// The first of `n` numbers, [`FRAMES`] apart, for new pages: after the
    /// last one given while they fit the title's 21 bits (as before), then
    /// the lowest run of `n` freed ones. `None` if there is no such run.
    fn take(&mut self, n: usize) -> Option<usize> {
        let len = n.checked_mul(FRAMES)?;
        let end = self.next_page.checked_add(len);
        if let Some(end) = end.filter(|&end| end <= PAGE_LIMIT) {
            let first = self.next_page;
            self.next_page = end;
            return Some(first);
        }
        if self.free.is_none() {
            tracing::info!("page numbers reach the title's 21 bits: freed ones are given again");
            // Once: the live numbers sorted, for the runs between them.
            let mut used: Vec<usize> = self.pages.keys().copied().collect();
            used.sort_unstable();
            self.free = Some(free_runs(used));
            // The runs hold every number now, the top ones too: giving any
            // out here as well gave the same numbers twice.
            self.next_page = PAGE_LIMIT;
        }
        take_run(self.free.as_mut()?, len)
    }

    /// The token to wait for before slice `key` is reused: 0 when there is
    /// none, or it is at most `completed` (a token this caller has waited
    /// for already), which then goes. A pending one stays, for every caller
    /// to wait for until one has waited past it.
    fn pending_unmap(&mut self, key: (usize, usize), completed: u64) -> u64 {
        use std::collections::hash_map::Entry;
        match self.unmapped_until.entry(key) {
            Entry::Occupied(entry) if *entry.get() <= completed => {
                entry.remove();
                0
            }
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(_) => 0,
        }
    }

    /// The slices of `pages` as runs (see [`runs`]), and the latest token a
    /// write to them must wait for (0: none; `completed` as in
    /// [`Physical::pending_unmap`]). `None` if a page is unknown, with every
    /// token left in place.
    fn write_runs(&mut self, pages: &[usize], completed: u64) -> Option<(Vec<(Slice, usize)>, u64)> {
        let slices: Vec<Slice> = pages.iter().map(|page| self.pages.get(page).cloned()).collect::<Option<_>>()?;
        let mut wait = 0;
        let mut runs: Vec<(Slice, usize)> = Vec::new();
        for slice in slices {
            wait = wait.max(self.pending_unmap(slice.key(0), completed));
            match runs.last_mut() {
                Some((first, n))
                    if Arc::ptr_eq(&first.section, &slice.section) && slice.index == first.index + *n =>
                {
                    *n += 1;
                }
                _ => runs.push((slice, 1)),
            }
        }
        Some((runs, wait))
    }

    /// Forgets page `number`; once numbers are given again, it is free.
    /// Whether it was live.
    fn free(&mut self, number: usize) -> bool {
        if let Some(slice) = self.pages.remove(&number) {
            memory_trace::record(
                Kind::PhysicalFreed,
                number,
                0,
                [
                    Arc::as_ptr(&slice.section) as u64,
                    (slice.index * PAGE) as u64,
                    0,
                ],
            );
            self.unmapped_until.remove(&slice.key(0));
            if let Some(free) = &mut self.free {
                free_number(free, number);
            }
            return true;
        }
        false
    }
}

/// The runs (start to end) from [`FIRST_PAGE`] to [`PAGE_LIMIT`] with no
/// number in `used` (sorted, multiples of [`FRAMES`] apart).
fn free_runs(used: impl IntoIterator<Item = usize>) -> BTreeMap<usize, usize> {
    let mut runs = BTreeMap::new();
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at > start {
            runs.insert(start, at);
        }
        start = start.max(at.saturating_add(FRAMES));
    }
    runs
}

/// The lowest run of `len` (a multiple of [`FRAMES`]) free numbers, taken
/// out of `free`: the start of the first run that long.
fn take_run(free: &mut BTreeMap<usize, usize>, len: usize) -> Option<usize> {
    let (&start, &end) = free.iter().find(|(start, end)| *end - *start >= len)?;
    free.remove(&start);
    if end - start > len {
        free.insert(start + len, end);
    }
    Some(start)
}

/// Puts `number` back into `free`, joined with the runs it touches.
fn free_number(free: &mut BTreeMap<usize, usize>, number: usize) {
    let (mut start, mut end) = (number, number + FRAMES);
    if let Some((&s, &e)) = free.range(..=number).next_back()
        && e >= number
    {
        if e >= end {
            return; // already free
        }
        free.remove(&s);
        start = s;
    }
    if let Some(e) = free.remove(&end) {
        end = e;
    }
    free.insert(start, end);
}

/// The lowest `start` from [`FIRST_PAGE`] where `len` (a multiple of
/// [`FRAMES`]) numbers up to [`PAGE_LIMIT`] are all outside `used`
/// (sorted): what [`Physical::take`] did before keeping [`Physical::free`],
/// the tests' reference.
#[cfg(test)]
fn free_run(used: impl IntoIterator<Item = usize>, len: usize) -> Option<usize> {
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at.checked_sub(start).is_some_and(|gap| gap >= len) {
            return Some(start);
        }
        start = start.max(at.checked_add(FRAMES)?);
    }
    None
}

impl Slice {
    /// The key of page `k` of the slices from this one on in `shown`.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }
}

/// Every address of a title view showing a page that title memory at
/// `[at, at + len)` shows, except the page's own address: pushed to `out`
/// as (page address, other address). Tests read `shown` back with it; the
/// GPU side's change tracking (`gdk_gpu::watch`) marks writes there too.
#[cfg(test)]
fn aliases(at: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    let physical = physical();
    let end = at.saturating_add(len);
    let first = physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| *base + size > at)
        .map(|(base, _)| *base);
    let starts = first.into_iter().chain(physical.views.range(at.saturating_add(1)..end).map(|(b, _)| *b));
    for base in starts.collect::<Vec<_>>() {
        let (size, slice) = &physical.views[&base];
        let (from, to) = (at.max(base), end.min(base + size));
        for page in (from / PAGE..to.div_ceil(PAGE)).map(|p| p * PAGE) {
            let k = (page - base) / PAGE;
            if let Some(addresses) = physical.shown.get(&slice.key(k)) {
                out.extend(addresses.iter().filter(|&&a| a != page).map(|&a| (page, a)));
            }
        }
    }
}

/// The addresses of title views showing `pages` (page numbers): writes into
/// them through our own views must be reported there.
fn shown_at(pages: &[usize]) -> Vec<usize> {
    let physical = physical();
    pages
        .iter()
        .filter_map(|p| physical.pages.get(p))
        .filter_map(|slice| physical.shown.get(&slice.key(0)))
        .flatten()
        .copied()
        .collect()
}

/// Reports writes into physical pages through our own views at every title
/// view showing them (DirectStorage's page destinations).
fn report_written(shown: &[usize]) {
    #[cfg(test)]
    for &page in shown {
        REPORTED.with(|r| r.borrow_mut().push(page));
    }
    gdk_gpu::title_memory_written_pages(shown);
}

#[cfg(test)]
thread_local! {
    /// The title addresses this thread's writes into physical pages reported.
    static REPORTED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: FIRST_PAGE,
        ..Default::default()
    })
});

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    if gdk_gpu::metal_physical_heaps() {
        let Some(sections) = allocate_sections(n, |pages| {
            let size = pages * PAGE;
            let metal_heap = gdk_gpu::MetalPhysicalHeap::new(size)?;
            Some(Arc::new(Section {
                handle: OnceLock::new(),
                size,
                shared: None,
                metal: Some(metal_heap),
                whole: OnceLock::new(),
            }))
        }) else {
            tracing::warn!(n, "XMemAllocatePhysicalPages could not allocate Metal backing");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        };
        tracing::debug!(
            n,
            flags = format_args!("{flags:#x}"),
            "XMemAllocatePhysicalPages"
        );
        let mut physical = physical();
        let Some(first) = physical.take(n) else {
            drop(physical);
            tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        };
        let mut page = 0;
        for (length, section) in sections {
            memory_trace::record(
                Kind::PhysicalAllocated,
                first + page * FRAMES,
                length * PAGE,
                [Arc::as_ptr(&section) as u64, 0, 0],
            );
            for index in 0..length {
                let slice = Slice {
                    section: section.clone(),
                    index,
                };
                let number = first + page * FRAMES;
                physical.pages.insert(number, slice);
                // SAFETY: the title passes room for all `n` page numbers.
                unsafe { pages.add(page).write(number) };
                page += 1;
            }
        }
        add_saturating(&TITLE_PAGES, n);
        return 1;
    }
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): a console title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    let section = Arc::new(Section {
        handle: OnceLock::from(handle as usize),
        size,
        shared: gdk_gpu::physical_heap(size),
        metal: None,
        whole: OnceLock::new(),
    });
    // mac: stage 2's counts.
    if gdk_gpu::physical_counts() {
        gdk_gpu::physical_section(size, 1);
    }
    let mut physical = physical();
    let Some(first) = physical.take(n) else {
        drop(physical);
        // The title keeps 21 bits of a number (`FRAMES`).
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
        // SAFETY: checked non-null. The section goes with `section`.
        unsafe { count.write(0) };
        return 0;
    };
    memory_trace::record(
        Kind::PhysicalAllocated,
        first,
        size,
        [Arc::as_ptr(&section) as u64, 0, 0],
    );
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        let number = first + index * FRAMES;
        physical.pages.insert(number, slice);
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    add_saturating(&TITLE_PAGES, n);
    1
}

/// Splits a physical-page allocation across multiple Metal heaps if a single
/// allocation exceeds Metal's maximum buffer length.
fn allocate_sections<T>(n: usize, mut make: impl FnMut(usize) -> Option<T>) -> Option<Vec<(usize, T)>> {
    let mut left = n;
    let mut limit = n;
    let mut sections = Vec::new();
    while left != 0 {
        let size = left.min(limit);
        if let Some(section) = make(size) {
            sections.push((size, section));
            left -= size;
        } else if size > 1 {
            limit = size.div_ceil(2);
        } else {
            return None;
        }
    }
    Some(sections)
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: a console title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// How many of `pages` are no allocated page (diagnostics: a DirectStorage
/// destination that could not be written).
pub(crate) fn unknown_pages(pages: &[usize]) -> usize {
    let physical = physical();
    pages.iter().filter(|p| !physical.pages.contains_key(p)).count()
}

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    let mut freed = 0;
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        freed += usize::from(physical.free(unsafe { *pages.add(i) }));
    }
    // Under the lock, so the count follows the pages' order.
    sub_saturating(&TITLE_PAGES, freed);
    1
}

/// Consecutive slices of one section, committed and writable: through our
/// view of the whole section, or through a view of their own if the host
/// would not map all of it, unmapped when dropped.
struct View {
    at: usize,
    len: usize,
    /// The view this maps for itself, if any.
    own: Option<MEMORY_MAPPED_VIEW_ADDRESS>,
    /// Keeps the section, and with it the whole view, while this lives.
    _section: Arc<Section>,
}

impl View {
    /// `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        let section = slice.section.clone();
        if let Some(whole) = section.whole() {
            let at = whole + offset as usize;
            return commit(at, len).then_some(View {
                at,
                len,
                own: None,
                _section: section,
            });
        }
        let handle = section.handle()?;
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let own = unsafe {
            MapViewOfFile(
                handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if own.Value.is_null() {
            return None;
        }
        let view = View {
            at: own.Value as usize,
            len,
            own: Some(own),
            _section: section,
        };
        commit(view.at, len).then_some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at as *mut u8, self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(own) = self.own {
            // SAFETY: the view this mapped.
            unsafe { UnmapViewOfFile(own) };
        }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    // Wait outside the lock, then look again: the tokens stay meanwhile for
    // other writers and mappers of these pages, and a new unmap may have
    // given one a later token.
    let mut completed = 0;
    loop {
        let (runs, wait) = physical().write_runs(pages, completed)?;
        if wait == 0 {
            return Some(runs);
        }
        gdk_gpu::metal_wait_serial(wait);
        completed = wait;
    }
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// Through each section's whole view ([`View`]), one run of consecutive
/// pages at a time. False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let Some(mut view) = View::map(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        memory_trace::record(
            Kind::StoragePhysicalWrite,
            0,
            k,
            [
                Arc::as_ptr(&slice.section) as u64,
                (slice.index * PAGE + within) as u64,
                0,
            ],
        );
        view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        (within, done) = (0, done + k);
    }
    // Where the pages show once written (see `PageWindow`).
    report_written(&shown_at(pages.get(offset / PAGE..(offset + data.len()).div_ceil(PAGE)).unwrap_or(&[])));
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: View,
    within: usize,
    len: usize,
    /// The pages (page numbers) the bytes reach: the title views showing
    /// them when the window is done are told. Looked up then, not when the
    /// window opens: a decode takes milliseconds, and the title may map a
    /// page at another address meanwhile (its GPU heap); a copy that took
    /// the page there before the bytes landed would never hear of them. An
    /// address that stops showing a page meanwhile was told by the unmap.
    pages: Vec<usize>,
}

impl Drop for PageWindow {
    fn drop(&mut self) {
        report_written(&shown_at(&self.pages));
    }
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        &mut self.view.bytes()[within..within + len]
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = View::map(slice, *n)?;
    // The bytes land while the window is open, after this event.
    memory_trace::record(
        Kind::StoragePhysicalWrite,
        0,
        len,
        [
            Arc::as_ptr(&slice.section) as u64,
            (slice.index * PAGE + offset % PAGE) as u64,
            0,
        ],
    );
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
        pages: pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or(&[]).to_vec(),
    })
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails:
/// with an unknown page number nothing changes.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    // A range past the end of the address space wraps to a wrong one.
    if n.checked_mul(PAGE).and_then(|len| base.checked_add(len)).is_none() {
        return std::ptr::null_mut();
    }
    // mac: stage 2's counts (`MACBOX_ALIAS_PHYSICAL` set), else nothing.
    let counting = gdk_gpu::physical_counts();
    // The last token waited for: the ones up to it go on the next look.
    let mut completed = 0;
    let mut physical = loop {
        let mut physical = physical();
        if !pages.is_null() {
            // SAFETY: the title passes `n` page numbers.
            let pages = unsafe { std::slice::from_raw_parts(pages, n) };
            if pages.iter().zip((base..).step_by(PAGE)).all(|(page, at)| {
                physical
                    .pages
                    .get(page)
                    .is_some_and(|slice| shows(&physical, at, slice))
            }) {
                if counting {
                    gdk_gpu::physical_pages_changed([0, 0, 0, n]);
                }
                return address;
            }
            // Wait outside the `PHYSICAL` lock if any target slice was recently
            // unmapped from an in-flight Metal submission.
            let mut wait_serial = 0u64;
            for page in pages {
                if let Some(key) = physical.pages.get(page).map(|slice| slice.key(0)) {
                    wait_serial = wait_serial.max(physical.pending_unmap(key, completed));
                }
            }
            if wait_serial != 0 {
                drop(physical);
                gdk_gpu::metal_wait_serial(wait_serial);
                completed = wait_serial;
                continue;
            }
        }
        break physical;
    };
    // Every page is looked up before the destination is touched, under the
    // lock held to the end: a call that names a page number we do not know
    // (one the title freed, or garbage) fails and changes nothing. Unmapping
    // first left the range unmapped, which on a direct Metal reservation
    // reads as zeros, not a fault.
    let slices: Option<Vec<Slice>> = if pages.is_null() {
        None
    } else {
        // SAFETY: the title passes `n` page numbers.
        let pages = unsafe { std::slice::from_raw_parts(pages, n) };
        let mut slices = Vec::with_capacity(n);
        for (i, page) in pages.iter().enumerate() {
            let Some(slice) = physical.pages.get(page) else {
                memory_trace::record(
                    Kind::PhysicalMapFailed,
                    base + i * PAGE,
                    PAGE,
                    [0, 0, *page as u64],
                );
                unknown_page(base, i, *page);
                return std::ptr::null_mut();
            };
            slices.push(slice.clone());
        }
        Some(slices)
    };
    // mac: what the call changes, read before it does (added once it has).
    let tally = counting.then(|| {
        let Some(slices) = &slices else {
            return [
                0,
                0,
                gdk_gpu::physical_mapped_in(&physical.views, base, n),
                0,
            ];
        };
        let to = |k: usize| Some(slices[k].key(0));
        gdk_gpu::physical_tally_call(&physical.views, Slice::key, base, n, to)
    });
    let direct_overwrite = slices.as_ref().is_some_and(|slices| {
        in_direct_reservation(base, n * PAGE) && slices.iter().all(|s| s.section.metal.is_some())
    });
    unmap(&mut physical, base, n * PAGE, !direct_overwrite, !direct_overwrite);
    let Some(slices) = slices else {
        if let Some(tally) = tally {
            gdk_gpu::physical_pages_changed(tally);
        }
        return address;
    };
    let mut batched_aliased: Option<Vec<(usize, Vec<usize>)>> = direct_overwrite.then(Vec::new);
    let mut i = 0;
    while i < n {
        let first = slices[i].clone();
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, k)| {
                Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
            })
            .count();
        let backing = [
            Arc::as_ptr(&first.section) as u64,
            (first.index * PAGE) as u64,
            0,
        ];
        if !map_with_batch(
            &mut physical,
            base + i * PAGE,
            run * PAGE,
            first,
            batched_aliased.as_mut(),
        ) {
            memory_trace::record(
                Kind::PhysicalMapFailed,
                base + i * PAGE,
                run * PAGE,
                backing,
            );
            if direct_overwrite {
                // SAFETY: caller owns direct reservation `[base + i*PAGE, base + n*PAGE)`.
                unsafe { gdk_gpu::metal_detach_view(base + i * PAGE, (n - i) * PAGE) };
                gdk_gpu::title_memory_remapped(base, n * PAGE);
                if let Some(aliased) = batched_aliased.as_deref()
                    && !aliased.is_empty()
                {
                    gdk_gpu::title_memory_aliased_many(aliased);
                }
            }
            return std::ptr::null_mut();
        }
        i += run;
    }
    if let Some(aliased) = batched_aliased {
        gdk_gpu::title_memory_remapped(base, n * PAGE);
        if !aliased.is_empty() {
            gdk_gpu::title_memory_aliased_many(&aliased);
        }
    }
    if let Some(tally) = tally {
        gdk_gpu::physical_pages_changed(tally);
    }
    address
}

/// Logs an `XMemMapPhysicalPages` call that named page number `page`
/// (the `index`th, for `base`) that is not the title's: the first ten
/// calls, and the first in `crashes.log` too, since a title that ignores
/// the null goes on to read the old pages as the new.
fn unknown_page(base: usize, index: usize, page: usize) {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    if n < 10 {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            index,
            page = format_args!("{page:#x}"),
            "XMemMapPhysicalPages: unknown page, nothing changed"
        );
    }
    if n == 0 {
        gdk_loader::log_crash(&format!(
            "MacBox: XMemMapPhysicalPages at {base:#x} named page number {page:#x} (index {index}), which is \
             not a live physical page; the call failed and left the range as it was."
        ));
    }
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (a console title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`gdk_gpu`, queue `CopyPageMappingsBatchX`): a console
/// title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    // mac: stage 2's counts (`MACBOX_ALIAS_PHYSICAL` set), else nothing.
    let counting = gdk_gpu::physical_counts();
    // As in `XMemMapPhysicalPages`.
    let mut completed = 0;
    let mut physical = loop {
        let mut physical = physical();
        if from != 0
            && (0..len).step_by(PAGE).all(|k| {
                slice_at(&physical, from + k).is_some_and(|slice| shows(&physical, to + k, &slice))
            })
        {
            if counting {
                gdk_gpu::physical_pages_changed([0, 0, 0, len.div_ceil(PAGE)]);
            }
            return true;
        }
        if from != 0 {
            // Wait outside the `PHYSICAL` lock if any source slice was recently
            // unmapped from an in-flight Metal submission.
            let mut wait_serial = 0u64;
            for k in (0..len).step_by(PAGE) {
                if let Some(key) = key_at(&physical, from + k) {
                    wait_serial = wait_serial.max(physical.pending_unmap(key, completed));
                }
            }
            if wait_serial != 0 {
                drop(physical);
                gdk_gpu::metal_wait_serial(wait_serial);
                completed = wait_serial;
                continue;
            }
        }
        break physical;
    };
    // mac: what the call changes, read before it does (added once it has).
    let tally = counting.then(|| {
        let n = len.div_ceil(PAGE);
        if from == 0 {
            return [
                0,
                0,
                gdk_gpu::physical_mapped_in(&physical.views, to, n),
                0,
            ];
        }
        let source = |k: usize| key_at(&physical, from + k * PAGE);
        gdk_gpu::physical_tally_call(&physical.views, Slice::key, to, n, source)
    });
    let mut source_runs: Vec<(usize, Slice)> = Vec::new();
    let mut direct_overwrite = false;
    if from != 0 {
        let mut all_valid = true;
        let mut all_metal = in_direct_reservation(to, len);
        for k in (0..len).step_by(PAGE) {
            let Some(slice) = slice_at(&physical, from + k) else {
                all_valid = false;
                all_metal = false;
                break;
            };
            if slice.section.metal.is_none() {
                all_metal = false;
            }
            if all_metal {
                match source_runs.last_mut() {
                    Some((run_len, first))
                        if Arc::ptr_eq(&first.section, &slice.section)
                            && slice.index == first.index + (*run_len / PAGE) =>
                    {
                        *run_len += PAGE;
                    }
                    _ => source_runs.push((PAGE, slice)),
                }
            } else {
                source_runs.push((PAGE, slice));
            }
        }
        direct_overwrite = all_valid && all_metal;
    }
    unmap(&mut physical, to, len, !direct_overwrite, !direct_overwrite);
    if from != 0 {
        let mut batched_aliased: Option<Vec<(usize, Vec<usize>)>> = direct_overwrite.then(Vec::new);
        let mut off = 0;
        for (run_len, slice) in source_runs {
            let backing = [
                Arc::as_ptr(&slice.section) as u64,
                (slice.index * PAGE) as u64,
                0,
            ];
            if !map_with_batch(
                &mut physical,
                to + off,
                run_len,
                slice,
                batched_aliased.as_mut(),
            ) {
                memory_trace::record(Kind::PhysicalMapFailed, to + off, run_len, backing);
                if direct_overwrite {
                    // SAFETY: caller owns direct reservation `[to + off, to + len)`.
                    unsafe { gdk_gpu::metal_detach_view(to + off, len - off) };
                    gdk_gpu::title_memory_remapped(to, len);
                    if let Some(aliased) = batched_aliased.as_deref()
                        && !aliased.is_empty()
                    {
                        gdk_gpu::title_memory_aliased_many(aliased);
                    }
                }
                return false;
            }
            off += run_len;
        }
        if let Some(aliased) = batched_aliased {
            gdk_gpu::title_memory_remapped(to, len);
            if !aliased.is_empty() {
                gdk_gpu::title_memory_aliased_many(&aliased);
            }
        }
        if off < len {
            return false;
        }
    }
    if let Some(tally) = tally {
        gdk_gpu::physical_pages_changed(tally);
    }
    true
}

/// mac: the key in `shown` of the page a title view shows at `at`, if any
/// (stage 2's counts: [`slice_at`] without its clone).
fn key_at(physical: &Physical, at: usize) -> Option<(usize, usize)> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| s.key((at - base) / PAGE))
}

/// The page a title view shows at `at`, if any.
fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| Slice {
            index: s.index + (at - base) / PAGE,
            section: s.section.clone(),
        })
}

/// Whether a title view shows `slice` at `at` already. Mapping it there
/// again would change nothing, and would cost an unmap and a map, which
/// under Wine each hold the process's one virtual-memory lock across a
/// wineserver request: every page fault and protection change on other
/// threads waits for them .
fn shows(physical: &Physical, at: usize, slice: &Slice) -> bool {
    slice_at(physical, at).is_some_and(|s| s.key(0) == slice.key(0))
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_with_batch(physical, base, len, slice, None)
}

/// Maps `slice` over `[base, base + len)`. When `batched_aliased` is `Some`,
/// defers `title_memory_remapped` and `title_memory_aliased_many` to the
/// caller so a contiguous multi-run mapping issues one coalesced watch update.
fn map_with_batch(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    mut batched_aliased: Option<&mut Vec<(usize, Vec<usize>)>>,
) -> bool {
    #[cfg(test)]
    tests::MAPS.with(|m| m.set(m.get() + 1));
    // Wait only if any of these exact physical pages was unmapped from a Metal
    // view whose GPU work has not yet finished.
    let mut wait_serial = 0u64;
    for k in 0..len / PAGE {
        if let Some(s) = physical.unmapped_until.remove(&slice.key(k)) {
            wait_serial = wait_serial.max(s);
        }
    }
    if wait_serial != 0 {
        gdk_gpu::metal_wait_serial(wait_serial);
    }
    // Direct-mapped Metal physical reservation: remap the shared MTLBuffer
    // slice directly into the committed VA range with zero wineserver IPC.
    if let Some(metal) = &slice.section.metal
        && in_direct_reservation(base, len)
    {
        // SAFETY: `[base, base + len)` lies inside a direct Metal reservation
        // owned by the title; `slice` keeps `metal` alive until unmapped.
        if !unsafe { metal.alias_view(base, slice.index * PAGE, len) } {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                "direct Metal remap of XMem physical view failed"
            );
            return false;
        }
    } else {
        let Some(handle) = slice.section.handle() else {
            return false;
        };
        // SAFETY: maps the section in place of the placeholder that is
        // exactly the range; changes nothing where there is none.
        let replace = || unsafe {
            MapViewOfFile3(
                handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        // SAFETY: splits the placeholder around the range (failing harmlessly
        // when the range is the whole placeholder or lies over several);
        // acts only on placeholders.
        unsafe {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            )
        };
        let mut view = replace();
        // A run over several placeholders (views unmapped since leave one
        // each, and the split above works only inside one): joined into
        // one, which the view replaces; else page by page, each page inside
        // the placeholder holding it.
        if view.Value as usize != base && len > PAGE {
            let error = std::io::Error::last_os_error();
            let joined = join_placeholders(base, len);
            if joined {
                view = replace();
            }
            if view.Value as usize != base {
                placeholder_fallback(Fallback::PageByPage, base, len, &error);
                let mut batch = batched_aliased;
                return (0..len / PAGE).all(|k| {
                    let slice = Slice {
                        index: slice.index + k,
                        section: slice.section.clone(),
                    };
                    map_with_batch(physical, base + k * PAGE, PAGE, slice, batch.as_deref_mut())
                });
            }
            placeholder_fallback(Fallback::Joined, base, len, &error);
        }
        if view.Value as usize != base {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
            return false;
        }
        let mapped = commit(base, len);
        let mapped = mapped
            && slice
                .section
                .shared
                .as_ref()
                .is_none_or(|shared| view_on_heap(shared, base, slice.index, len))
            && slice.section.metal.as_ref().is_none_or(|metal| {
                // SAFETY: this live view is ours. The slice holds the section
                // (and its backing MetalPhysicalHeap) until the view is unmapped.
                let aliased = unsafe { metal.alias_view(base, slice.index * PAGE, len) };
                if !aliased {
                    tracing::warn!(
                        address = format_args!("{base:#x}"),
                        len,
                        "sharing the mapped XMem view with the Metal heap failed"
                    );
                }
                aliased
            });
        if !mapped {
            // SAFETY: the view just mapped, back to a placeholder.
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
            return false;
        }
    }
    memory_trace::record(
        Kind::PhysicalMapped,
        base,
        len,
        [
            Arc::as_ptr(&slice.section) as u64,
            (slice.index * PAGE) as u64,
            0,
        ],
    );
    // Register Metal wraps before `title_memory_remapped` notifies write-watch
    // trackers, so concurrent texture refreshes never treat newly mapped pages
    // as detached/unwrapped zeros.
    if let Some(metal) = &slice.section.metal {
        let (handle, offset, gpu) = metal.slice(slice.index * PAGE);
        gdk_gpu::physical_mapped_metal(
            base,
            len,
            handle,
            offset,
            gpu,
            Arc::as_ptr(&slice.section) as usize,
            slice.index,
        );
    } else {
        gdk_gpu::physical_mapped(base, len, Arc::as_ptr(&slice.section) as usize, slice.index);
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    if batched_aliased.is_none() {
        gdk_gpu::title_memory_remapped(base, len);
    }
    // mac: stage 2's counts of pages at two or more addresses, if kept.
    let (counting, mut twice) = (gdk_gpu::physical_counts(), [0; 2]);
    let mut local_aliased: Vec<(usize, Vec<usize>)> = Vec::new();
    for k in 0..len / PAGE {
        let shown = physical.shown.entry(slice.key(k)).or_default();
        if !shown.is_empty() {
            let entry = (base + k * PAGE, shown.clone());
            if let Some(batch) = batched_aliased.as_deref_mut() {
                batch.push(entry);
            } else {
                local_aliased.push(entry);
            }
        }
        shown.push(base + k * PAGE);
        if counting {
            let [d, e] = gdk_gpu::physical_shown_delta(shown.len() - 1, shown.len());
            twice = [twice[0] + d, twice[1] + e];
        }
    }
    // Pages shown elsewhere already: guarded here too if they are there (batched).
    if batched_aliased.is_none() && !local_aliased.is_empty() {
        gdk_gpu::title_memory_aliased_many(&local_aliased);
    }
    if counting {
        gdk_gpu::physical_shown_changed(twice);
    }
    // mac: stage 2's GPU side (`=gpu`): the tiles the view's pages are.
    if gdk_gpu::physical_gpu_mode() {
        let heap = slice
            .section
            .shared
            .as_ref()
            .and_then(gdk_gpu::PhysicalHeap::id);
        gdk_gpu::alias_physical_mapped(base, len, heap, slice.index as u32);
    }
    physical.views.insert(base, (len, slice));
    true
}

/// Joins the placeholders that lie side by side over exactly
/// `[base, base + len)` into one, splitting its first and last page out of
/// placeholders reaching past it first (a split fails harmlessly where the
/// page is a whole placeholder or one's end already). Only inside one
/// reservation of ours ([`joinable`]). Splits made before a join that fails
/// stay: placeholders are only cut finer.
fn join_placeholders(base: usize, len: usize) -> bool {
    #[cfg(test)]
    if tests::REFUSE_JOINS.with(std::cell::Cell::get) {
        return false;
    }
    if len <= PAGE || !joinable(base, len) {
        return false;
    }
    // SAFETY: these flags only split and join placeholders, and the range
    // lies in a reservation of ours.
    unsafe {
        for edge in [base, base + len - PAGE] {
            VirtualFree(
                edge as *mut c_void,
                PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
        }
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        ) != 0
    }
}

/// How a run of physical pages over several placeholders was mapped.
#[derive(Clone, Copy)]
enum Fallback {
    /// Its placeholders joined into one.
    Joined,
    /// A view per page.
    PageByPage,
}

/// Counts and logs [`Fallback`]s: the first of each kind, then every
/// 1024th, with the error of the map that could not take the whole run.
fn placeholder_fallback(kind: Fallback, base: usize, len: usize, error: &std::io::Error) {
    static COUNTS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
    let n = COUNTS[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1024) {
        let how = match kind {
            Fallback::Joined => "its placeholders joined",
            Fallback::PageByPage => "page by page",
        };
        tracing::info!(
            address = format_args!("{base:#x}"),
            len,
            %error,
            times = n,
            "a run of physical pages over several placeholders: mapped {how}"
        );
    }
}

/// mac: points the title view `[base, base + len)`, just mapped from page
/// `index` of a heap-backed section, at the heap's pages
/// (`MACBOX_ALIAS_PHYSICAL=cpu`, macOS port), with one retry.
/// There is no safe fallback when both fail: the view left on the section's
/// file would show other bytes than the heap does at the pages' other
/// addresses and to DirectStorage. So the title's map fails, as's
/// does; the first failure also goes to `crashes.log`.
fn view_on_heap(shared: &gdk_gpu::PhysicalHeap, base: usize, index: usize, len: usize) -> bool {
    #[cfg(test)]
    let refused = || tests::REFUSE_REMAPS.with(|n| n.replace(n.get().saturating_sub(1)) > 0);
    #[cfg(not(test))]
    let refused = || false;
    // SAFETY: this live view is ours. The slice will hold the backing heap
    // until the view is unmapped.
    let remap = || !refused() && unsafe { shared.alias_view(base, index * PAGE, len) };
    if remap() {
        return true;
    }
    let again = remap();
    gdk_gpu::physical_view_remap_retried(!again);
    if !again {
        static FAILED: AtomicUsize = AtomicUsize::new(0);
        let text = format!(
            "MacBox: MACBOX_ALIAS_PHYSICAL: remapping a title view of physical pages onto its section's heap failed \
             twice (at {base:#x}, {len} bytes from page {index}); the title's XMemMapPhysicalPages or page-mapping \
             copy fails there, since a view left on the section's file would hold other bytes than the heap at the \
             pages' other addresses."
        );
        // The first ten in the log, the first in `crashes.log` too; all are
        // counted in the physical pages line.
        let n = FAILED.fetch_add(1, Ordering::Relaxed);
        if n < 10 {
            tracing::error!("{text}");
        }
        if n == 0 {
            gdk_loader::log_crash(&text);
        }
    }
    again
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        gdk_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            system_commit().as_ref(),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

/// Reports to `crashes.log` that the host allocator refused `len_bytes` of
/// APU heap memory. There is no Windows error code to give: `std::alloc`
/// allocates with `HeapAlloc`, which does not set one when it fails.
pub(crate) fn report_allocator_refusal(len_bytes: usize) {
    gdk_loader::log_crash(&allocator_refusal_message(
        len_bytes,
        system_commit().as_ref(),
    ));
}

/// The system commit, if Windows reports it.
fn system_commit() -> Option<PERFORMANCE_INFORMATION> {
    let mut info = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
    (unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0).then_some(info)
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    refusal_message(
        format_args!(
            "Windows commit limit reached while committing {len} bytes of {what}: {error}"
        ),
        info,
    )
}

fn allocator_refusal_message(len_bytes: usize, info: Option<&PERFORMANCE_INFORMATION>) -> String {
    refusal_message(
        format_args!("the host allocator refused {len_bytes} bytes of APU heap memory"),
        info,
    )
}

/// What the host refused, then the system commit and what the user can do.
fn refusal_message(
    refusal: std::fmt::Arguments<'_>,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!("MacBox: {refusal}.\n");
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it. Returns the highest Metal GPU serial still
/// referencing an unmapped physical view (or 0 if none). When `notify_remap`
/// is false on direct Metal overwrites, the caller issues one coalesced
/// `title_memory_remapped` covering `[base, base + len)` after remapping.
fn unmap(physical: &mut Physical, base: usize, len: usize, detach: bool, notify_remap: bool) -> u64 {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return 0;
    }
    let mut max_wait_serial = 0u64;
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    let mut views: Vec<(usize, usize, Slice)> = Vec::with_capacity(hit.len());
    let mut metal_ranges: Vec<(usize, usize)> = Vec::new();
    for at in hit {
        if let Some((size, slice)) = physical.views.remove(&at) {
            if slice.section.metal.is_some() {
                metal_ranges.push((at, size));
            }
            views.push((at, size, slice));
        }
    }
    let batch_wait_serial = gdk_gpu::metal_memory_unmapping_physical_batch(&metal_ranges);
    if let Some(serial) = batch_wait_serial {
        max_wait_serial = max_wait_serial.max(serial);
    }
    let mut direct_remapped: Vec<(usize, usize)> = Vec::new();
    for (at, size, slice) in views {
        if let Some(metal) = &slice.section.metal
            && in_direct_reservation(at, size)
        {
            let lo = at.max(base);
            let hi = (at + size).min(end);
            let wait_serial = batch_wait_serial;
            memory_trace::record(
                Kind::PhysicalUnmapping,
                lo,
                hi - lo,
                [
                    Arc::as_ptr(&slice.section) as u64,
                    (slice.index * PAGE + (lo - at)) as u64,
                    wait_serial.unwrap_or(0),
                ],
            );
            gdk_gpu::physical_unmapped(at);
            let (counting, mut twice) = (gdk_gpu::physical_counts(), [0; 2]);
            for page in (lo..hi).step_by(PAGE) {
                let k = (page - at) / PAGE;
                let key = slice.key(k);
                if let Some(serial) = wait_serial {
                    physical
                        .unmapped_until
                        .entry(key)
                        .and_modify(|s| *s = (*s).max(serial))
                        .or_insert(serial);
                }
                if let Some(addresses) = physical.shown.get_mut(&key) {
                    let before = addresses.len();
                    addresses.retain(|&a| a != page);
                    if counting {
                        let [d, e] = gdk_gpu::physical_shown_delta(before, addresses.len());
                        twice = [twice[0] + d, twice[1] + e];
                    }
                    if addresses.is_empty() {
                        physical.shown.remove(&key);
                    }
                }
            }
            if counting {
                gdk_gpu::physical_shown_changed(twice);
            }
            if detach {
                // Detach back to PROT_RW anon pages BEFORE `title_memory_remapped` so
                // Wine's page-protection table stays in sync with XNU.
                // SAFETY: `[lo, hi)` is inside a direct Metal reservation owned by the title.
                unsafe { gdk_gpu::metal_detach_view(lo, hi - lo) };
            }
            if notify_remap && hi > lo {
                match direct_remapped.last_mut() {
                    Some((_, last_hi)) if *last_hi == lo => *last_hi = hi,
                    _ => direct_remapped.push((lo, hi)),
                }
            }
            // Untouched remnants stay mapped in hardware; restore their metadata only.
            if at < lo {
                let left_len = lo - at;
                let (handle, offset, gpu) = metal.slice(slice.index * PAGE);
                gdk_gpu::physical_remnant_metal(
                    at,
                    left_len,
                    handle,
                    offset,
                    gpu,
                    Arc::as_ptr(&slice.section) as usize,
                    slice.index,
                );
                physical.views.insert(at, (left_len, slice.clone()));
            }
            if hi < at + size {
                let right_len = at + size - hi;
                let right_index = slice.index + (hi - at) / PAGE;
                let (handle, offset, gpu) = metal.slice(right_index * PAGE);
                gdk_gpu::physical_remnant_metal(
                    hi,
                    right_len,
                    handle,
                    offset,
                    gpu,
                    Arc::as_ptr(&slice.section) as usize,
                    right_index,
                );
                physical.views.insert(
                    hi,
                    (
                        right_len,
                        Slice {
                            index: right_index,
                            section: slice.section.clone(),
                        },
                    ),
                );
            }
            continue;
        }
        let wait_serial = if slice.section.metal.is_some() {
            batch_wait_serial
        } else {
            gdk_gpu::metal_memory_unmapping(at, size);
            None
        };
        if let Some(serial) = wait_serial {
            max_wait_serial = max_wait_serial.max(serial);
        }
        // The whole view goes; what of it lies outside the range is mapped
        // again below (physical-mapped events of their own).
        memory_trace::record(
            Kind::PhysicalUnmapping,
            at,
            size,
            [
                Arc::as_ptr(&slice.section) as u64,
                (slice.index * PAGE) as u64,
                wait_serial.unwrap_or(0),
            ],
        );
        gdk_gpu::physical_unmapped(at);
        // mac: stage 2's GPU side (`=gpu`); the remnants are mapped again below.
        if gdk_gpu::physical_gpu_mode() {
            gdk_gpu::alias_physical_unmapped(at, size);
        }
        // mac: stage 2's counts of pages at two or more addresses, if kept.
        let (counting, mut twice) = (gdk_gpu::physical_counts(), [0; 2]);
        for k in 0..size / PAGE {
            let key = slice.key(k);
            let page = at + k * PAGE;
            if let Some(serial) = wait_serial
                && page >= base
                && page < end
            {
                physical
                    .unmapped_until
                    .entry(key)
                    .and_modify(|s| *s = (*s).max(serial))
                    .or_insert(serial);
            }
            if let Some(addresses) = physical.shown.get_mut(&key) {
                let before = addresses.len();
                addresses.retain(|&a| a != page);
                if counting {
                    let [d, e] = gdk_gpu::physical_shown_delta(before, addresses.len());
                    twice = [twice[0] + d, twice[1] + e];
                }
                if addresses.is_empty() {
                    physical.shown.remove(&key);
                }
            }
        }
        if counting {
            gdk_gpu::physical_shown_changed(twice);
        }
        gdk_gpu::title_memory_remapped(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
    for (lo, hi) in direct_remapped {
        gdk_gpu::title_memory_remapped(lo, hi - lo);
    }
    max_wait_serial
}

/// The oldest layout we know; newer titles pass other values of `which`
/// (0x2000_0001 is seen) and read the same leading fields. Only these 0x50
/// bytes are written whatever `which` asks for: the other versions' sizes
/// are not checked against the platform's header, and writing more than a
/// caller's structure holds would overrun it.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget, and as what it uses our process's commit, or with
/// `MACBOX_XMEM_TITLE_USED=1` its own memory: physical pages, what XMem
/// committed and `XMemAllocDefault`'s heap blocks (not what it takes from
/// the host outside XMem: its image, CRT heap, `VirtualAlloc`). Under Wine
/// on macOS the process figure is the whole task's address space, far
/// above a console's budget. No tools memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(which: u32, out: *mut WorkingSet) -> BOOL {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let log = call.is_multiple_of(1024);
    if out.is_null() {
        return 0;
    }
    let on = title_used_on();
    let pages = TITLE_PAGES.load(Ordering::Relaxed);
    let live = OWN_LIVE.load(Ordering::Relaxed);
    let heap = TITLE_HEAP.load(Ordering::Relaxed);
    let own = own_bytes(pages, live, heap);
    let process = if !on || log {
        let mut counters = PROCESS_MEMORY_COUNTERS {
            cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ..Default::default()
        };
        // SAFETY: our own process and a sized structure.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
        counters.PagefileUsage
    } else {
        0
    };
    let (gpu_optimal, standard) = gdk_gpu::console::current().title_memory();
    let title_limit = gpu_optimal
        .saturating_add(standard)
        .saturating_sub(TRANSFERRED.load(Ordering::Relaxed));
    let title_used = told(own, process, on);
    if log {
        tracing::info!(
            which = format_args!("{which:#x}"),
            calls = call + 1,
            limit_mb = title_limit / MIB,
            told_mb = title_used / MIB,
            process_mb = process / MIB,
            pages_mb = pages.saturating_mul(PAGE) / MIB,
            live_mb = live / MIB,
            heap_mb = heap / MIB,
            own_told = on,
            "XMemGetWorkingSetStatistics: the title asked how much memory it uses (0x50 bytes written)"
        );
    }
    let stats = WorkingSet {
        title_limit,
        title_used,
        // Only with the switch, which changes what the title is told.
        physical_pages: if on {
            u32::try_from(pages).unwrap_or(u32::MAX)
        } else {
            0
        },
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = gdk_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// Hooks the title's `VirtualFree` so Metal unwraps every GPU buffer over
/// the memory it frees (the whole allocation for a release), and the write
/// guards forget what they noted of it, before the OS frees or recycles the
/// address range (`gdk_gpu::title_memory_freed`).
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    memory_trace::record(
        Kind::VirtualFreeRequested,
        address as usize,
        size,
        [kind.into(), 0, 0],
    );
    let mut freed = None;
    // A whole allocation released that is neither a direct reservation
    // nor a placeholder reservation of ours: `MACBOX_FREE_QUARANTINE` may
    // hold it.
    let mut whole = false;
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) != 0 {
        if in_direct_reservation(address as usize, size.max(1)) {
            return 1;
        }
        // The title cuts or joins placeholders of a reservation of ours: its
        // pieces are its own from now on (`join_placeholders`).
        let at = address as usize;
        if let Some((_, (end, split))) = placeholder_reservations().range_mut(..=at).next_back()
            && at < *end
        {
            *split = true;
        }
    } else if kind & MEM_DECOMMIT != 0 {
        let addr = address as usize;
        let range = if size == 0 {
            DIRECT_RESERVATIONS
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&addr)
                .map(|&end| (addr, end.saturating_sub(addr)))
        } else if in_direct_reservation(addr, size) {
            let lo = addr & !(PAGE - 1);
            let hi = addr.saturating_add(size).next_multiple_of(PAGE);
            Some((lo, hi.saturating_sub(lo)))
        } else {
            None
        };
        if let Some((lo, len)) = range {
            let wait_serial = unmap(&mut physical(), lo, len, true, true);
            if wait_serial != 0 {
                gdk_gpu::metal_wait_serial(wait_serial);
            }
            memory_trace::record(Kind::VirtualFreed, lo, len, [kind.into(), 0, 0]);
            return 1;
        }
        freed = gdk_gpu::title_memory_freed(addr, size);
    } else {
        if kind & MEM_RELEASE != 0 && size == 0 {
            let res_len = DIRECT_RESERVATIONS
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&(address as usize))
                .map(|&end| end.saturating_sub(address as usize));
            whole = kind == MEM_RELEASE && res_len.is_none();
            if let Some(res_len) = res_len {
                let wait_serial = unmap(&mut physical(), address as usize, res_len, false, true);
                let _ = take_direct_reservation(address as usize);
                gdk_gpu::metal_physical_released(address as usize);
                if wait_serial != 0 {
                    gdk_gpu::metal_wait_serial(wait_serial);
                }
            }
        }
        if kind & MEM_RELEASE != 0 {
            freed = gdk_gpu::title_memory_freed(address as usize, size);
            if size == 0
                && placeholder_reservations()
                    .remove(&(address as usize))
                    .is_some()
            {
                whole = false;
            }
        }
    }
    let ok = match whole.then(|| quarantine(address as usize)).flatten() {
        Some(ok) => ok,
        // The title's own arguments.
        None => free_tracked(address, size, kind),
    };
    if ok != 0 {
        let (at, len) = freed.unwrap_or((address as usize, size));
        memory_trace::record(Kind::VirtualFreed, at, len, [kind.into(), 0, 0]);
    }
    // A guard another thread took between the cleanup and the free would
    // hold the new memory as the old: forget once more.
    if ok != 0
        && let Some((at, len)) = freed
    {
        gdk_gpu::title_memory_remapped(at, len);
    }
    ok
}

// `MACBOX_FREE_QUARANTINE=<MiB>` (off unless set): a diagnostic that
// tells a title's use-after-free from a write of ours. A whole allocation
// the title releases is decommitted and held reserved, so a stale access
// faults where it happens (the crash report names the address, and the
// memory trace the release), until more than the budget is held, when the
// oldest goes back to the host. `XMemFreeDefault`'s heap blocks are filled
// with 0xfeeefeee and held the same way. 32-bit memory (scarce below
// 4 GiB), direct and placeholder reservations, and decommits are freed as
// before.

/// What a held heap block is filled with (the host heap's freed fill).
const POISON: [u8; 4] = 0xfeee_feee_u32.to_le_bytes();

/// Releases and heap blocks held, oldest first, and their bytes.
#[derive(Default)]
struct Quarantine {
    releases: std::collections::VecDeque<(usize, usize)>,
    released_bytes: usize,
    blocks: std::collections::VecDeque<(usize, Layout)>,
    block_bytes: usize,
}

static QUARANTINE: Mutex<Quarantine> = Mutex::new(Quarantine {
    releases: std::collections::VecDeque::new(),
    released_bytes: 0,
    blocks: std::collections::VecDeque::new(),
    block_bytes: 0,
});

fn quarantined() -> MutexGuard<'static, Quarantine> {
    QUARANTINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes held of each kind (0: off), from `MACBOX_FREE_QUARANTINE`.
fn quarantine_budget() -> usize {
    #[cfg(test)]
    if let Some(budget) = tests::QUARANTINE_BUDGET.with(std::cell::Cell::get) {
        return budget;
    }
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let budget =
            quarantine_switch(std::env::var("MACBOX_FREE_QUARANTINE").ok().as_deref());
        if budget != 0 {
            tracing::info!(
                mb = budget / MIB,
                "MACBOX_FREE_QUARANTINE: released title memory and XMem heap blocks are held, a stale access faults"
            );
        }
        budget
    })
}

fn quarantine_switch(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(0, |mb| mb.saturating_mul(MIB))
}

/// The extent of the allocation at `base` if all of it is private memory
/// (no view, no placeholder: those the host frees otherwise).
fn private_allocation(base: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_PRIVATE};
    let mut at = base;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size; our own process.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &mut m,
                size_of_val(&m),
            )
        };
        if got == 0 || m.State == MEM_FREE || m.AllocationBase as usize != base || m.RegionSize == 0
        {
            break;
        }
        if m.Type != MEM_PRIVATE {
            return None;
        }
        at = (m.BaseAddress as usize).saturating_add(m.RegionSize);
    }
    (at > base).then_some(at - base)
}

/// Holds the title's release of the allocation at `base` instead of
/// releasing it, if the quarantine is on and it fits: `Some` with the
/// title's result when it took the release (1 held; 0 for a range it
/// already holds, which the title released before), `None` to free it.
fn quarantine(base: usize) -> Option<BOOL> {
    let budget = quarantine_budget();
    // 32-bit memory is scarce: held, it would refuse later requests below
    // 4 GiB. A private allocation starting above lies wholly above.
    if budget == 0 || base < FOUR_GIB {
        return None;
    }
    let mut q = quarantined();
    // A second release of what is held: natively the range is free by
    // now and the call fails. Taking it would hide the double free, and
    // the duplicate entry would later release whatever reused the range.
    if q.releases.iter().any(|&(at, _)| at == base) {
        tracing::warn!(
            base = format_args!("{base:#x}"),
            "MACBOX_FREE_QUARANTINE: the title released memory it had already released (a double free); refused"
        );
        // SAFETY: sets this thread's last error, as the host's refusal would.
        unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
        return Some(0);
    }
    let len = private_allocation(base).filter(|&len| len <= budget)?;
    if free_tracked(base as *mut c_void, len, MEM_DECOMMIT) == 0 {
        return None;
    }
    q.releases.push_back((base, len));
    q.released_bytes += len;
    memory_trace::record(
        Kind::VirtualQuarantined,
        base,
        len,
        [q.released_bytes as u64, 0, 0],
    );
    while q.released_bytes > budget
        && let Some((old, old_len)) = q.releases.pop_front()
    {
        q.released_bytes -= old_len;
        free_tracked(old as *mut c_void, 0, MEM_RELEASE);
        memory_trace::record(Kind::VirtualQuarantineReleased, old, old_len, [0; 3]);
    }
    Some(1)
}

/// Fills a heap block freed by [`XMemFreeDefault`] (`size` bytes at
/// `user`, allocated as `block` with `layout`) and holds it, if the
/// quarantine is on: whether it is held (else the caller frees it).
fn quarantine_block(
    user: *mut u8,
    size: usize,
    block: *mut u8,
    layout: Layout,
    attributes: u64,
) -> bool {
    let budget = quarantine_budget();
    if budget == 0 || layout.size() > budget {
        return false;
    }
    // SAFETY: the block's `size` user bytes, ours until freed below.
    let bytes = unsafe { std::slice::from_raw_parts_mut(user, size) };
    for (b, &p) in bytes.iter_mut().zip(POISON.iter().cycle()) {
        *b = p;
    }
    memory_trace::record(
        Kind::HeapQuarantined,
        user as usize,
        size,
        [attributes, 0, 0],
    );
    let mut q = quarantined();
    q.blocks.push_back((block as usize, layout));
    q.block_bytes += layout.size();
    while q.block_bytes > budget
        && let Some((old, old_layout)) = q.blocks.pop_front()
    {
        q.block_bytes -= old_layout.size();
        // SAFETY: a block of ours held since its free, allocated so.
        unsafe { dealloc(old as *mut u8, old_layout) };
    }
    true
}

/// [`title_virtual_free`] for the title's imports of `VirtualFree`.
pub(crate) fn virtual_free_module() -> HleModule {
    HleModule {
        name: "xmem-virtual-free",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![crate::HleExport {
            name: "VirtualFree",
            address: title_virtual_free as *const () as usize,
        }],
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemSetAllocationHooks),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// The quarantine's budget on this thread, in place of
        /// `MACBOX_FREE_QUARANTINE`.
        pub(super) static QUARANTINE_BUDGET: std::cell::Cell<Option<usize>> =
            const { std::cell::Cell::new(None) };
    }

    #[test]
    fn page_numbers_freed_are_given_again_past_the_title_s_21_bits() {
        let mut table = Physical {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            ..Default::default()
        };
        // The last numbers that fit, as before.
        assert_eq!(table.take(2), Some(PAGE_LIMIT - 2 * FRAMES));
        assert_eq!(table.next_page, PAGE_LIMIT);
        // Then the lowest free run, still packed into 21 bits.
        assert_eq!(table.take(3), Some(FIRST_PAGE));
        assert_eq!(table.take(usize::MAX), None);
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        assert_eq!(free_run([f(0), f(1), f(3)], FRAMES), Some(f(2)));
        assert_eq!(free_run([f(0), f(1), f(3)], 2 * FRAMES), Some(f(4)));
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE), Some(FIRST_PAGE));
        assert_eq!(free_run([f(0)], PAGE_LIMIT - FIRST_PAGE), None);
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE + FRAMES), None);
        let p = free_run([PAGE_LIMIT - FRAMES], FRAMES).unwrap();
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }

    /// The free runs kept as pages are given and freed give the same
    /// numbers as sorting every live one each time (`free_run`).
    #[test]
    fn kept_free_runs_give_what_sorting_the_live_numbers_gave() {
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        let mut runs = free_runs([f(0), f(1), f(3)]);
        assert_eq!(runs.iter().next(), Some((&f(2), &f(3))));
        assert_eq!(take_run(&mut runs.clone(), FRAMES), Some(f(2)));
        assert_eq!(take_run(&mut runs, 2 * FRAMES), Some(f(4)));
        free_number(&mut runs, f(3));
        free_number(&mut runs, f(3)); // twice: no change
        free_number(&mut runs, f(1));
        assert_eq!(runs.iter().next(), Some((&f(1), &f(4))));
        assert_eq!(
            free_runs([]).into_iter().collect::<Vec<_>>(),
            [(FIRST_PAGE, PAGE_LIMIT)]
        );

        // Numbers given and freed at random once they are given again.
        let mut table = Physical {
            next_page: PAGE_LIMIT,
            ..Default::default()
        };
        let mut live: Vec<usize> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % m) as usize
        };
        // The low numbers mostly in use, so runs there are short and
        // scattered; one long run after them.
        for k in 0..20_000 {
            if k % 7 != 3 {
                table.pages.insert(f(k), dummy_slice());
                live.push(f(k));
            }
        }
        for round in 0..4000 {
            if round % 3 != 2 && !live.is_empty() {
                let number = live.swap_remove(next(live.len() as u64));
                table.free(number);
                // An unknown number freed changes nothing.
                table.free(PAGE_LIMIT + FRAMES);
            } else {
                let n = 1 + next(12);
                let mut used: Vec<usize> = table.pages.keys().copied().collect();
                used.sort_unstable();
                let want = free_run(used, n * FRAMES);
                assert_eq!(table.take(n), want, "round {round}, {n} pages");
                for k in 0..want.map_or(0, |_| n) {
                    let number = want.unwrap() + k * FRAMES;
                    table.pages.insert(number, dummy_slice());
                    live.push(number);
                }
            }
        }
    }

    /// Once the free runs are built they hold the top too: the bump and the
    /// runs once named the same numbers near [`PAGE_LIMIT`] twice.
    #[test]
    fn the_top_is_given_once_when_the_free_runs_hold_it() {
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        let total = (PAGE_LIMIT - FIRST_PAGE) / FRAMES;
        let mut table = Physical {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            ..Default::default()
        };
        // Pages in use at the bottom; the runs are what is left of the rest.
        let mut given = vec![false; total];
        for (k, given) in given.iter_mut().enumerate().take(1024) {
            table.pages.insert(f(k), dummy_slice());
            *given = true;
        }
        // Every number given, marked: none may come out twice.
        let mut give = |table: &mut Physical, n: usize| {
            let Some(first) = table.take(n) else { return };
            for k in 0..n {
                let number = first + k * FRAMES;
                let index = (number - FIRST_PAGE) / FRAMES;
                assert!(!given[index], "page number {number:#x} given twice");
                given[index] = true;
            }
        };
        give(&mut table, 3); // builds the runs
        give(&mut table, 2); // the last two that fit the title's 21 bits
        give(&mut table, total - 1024 - 5); // the rest of the runs
        give(&mut table, 2); // at the top, where the old code gave them again
        assert!(given.iter().all(|&given| given));
    }

    /// A slice of no section, for tests that only count page numbers.
    fn dummy_slice() -> Slice {
        // Never dropped: no handle is closed.
        static NONE: LazyLock<Arc<Section>> = LazyLock::new(|| {
            Arc::new(Section {
                handle: OnceLock::new(),
                size: 0,
                shared: None,
                metal: None,
                whole: OnceLock::new(),
            })
        });
        Slice {
            section: Arc::clone(&NONE),
            index: 0,
        }
    }

    /// A slice's unmap token stays in the table until a caller has waited
    /// past it: a second writer or mapper arriving while the first waits
    /// sees it, a request naming an unknown page leaves it, and a newer
    /// unmap's token is waited for in turn.
    #[test]
    fn unmap_tokens_stay_until_a_caller_has_waited_past_them() {
        let mut table = Physical::default();
        let page = FIRST_PAGE;
        let slice = dummy_slice();
        let key = slice.key(0);
        table.pages.insert(page, slice);
        table.unmapped_until.insert(key, 5);
        assert!(table.write_runs(&[page, 0], 0).is_none(), "an unknown page");
        assert_eq!(table.write_runs(&[page], 0).map(|(_, wait)| wait), Some(5), "the token stayed");
        // A mapper or another writer during the first one's wait.
        assert_eq!(table.pending_unmap(key, 0), 5);
        assert_eq!(table.write_runs(&[page], 0).map(|(runs, wait)| (runs.len(), wait)), Some((1, 5)));
        // A newer unmap while the first caller waited for 5.
        table.unmapped_until.insert(key, 7);
        assert_eq!(table.write_runs(&[page], 5).map(|(_, wait)| wait), Some(7));
        assert_eq!(table.write_runs(&[page], 7).map(|(_, wait)| wait), Some(0));
        assert!(!table.unmapped_until.contains_key(&key), "gone once waited past");
        assert_eq!(table.pending_unmap(key, 0), 0);
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        let _one = default_blocks();
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn the_32_bit_alignment_field_is_honoured_above_64_kib() {
        assert_eq!(align32(0x11 << ALIGNMENT_SHIFT, true), 128 << 10);
        assert_eq!(align32(0x15 << ALIGNMENT_SHIFT, true), 2 * MIB);
        assert_eq!(
            align32(0x10 << ALIGNMENT_SHIFT, true),
            0,
            "64 KiB: the host's own"
        );
        assert_eq!(align32(0x4 << ALIGNMENT_SHIFT, true), 0);
        assert_eq!(align32(0x15 << ALIGNMENT_SHIFT, false), 0, "switched off");
        assert!(align32_switch(None) && align32_switch(Some("1")));
        assert!(!align32_switch(Some("0")) && !align32_switch(Some(" 0 ")));
        let _one = default_blocks();
        // Four of each, so a result 64 KiB-aligned only cannot pass by
        // chance.
        for field in [0x11u64, 0x12, 0x15] {
            let align = 1usize << field;
            for _ in 0..4 {
                let attributes = ALLOC_32BIT | field << ALIGNMENT_SHIFT;
                let p = XMemAllocDefault(3 * PAGE, attributes);
                assert!(!p.is_null(), "field {field:#x}");
                assert!((p as usize) < FOUR_GIB, "{p:p}");
                assert_eq!(p as usize % align, 0, "field {field:#x}: {p:p}");
                // SAFETY: 3 pages were committed read-write.
                unsafe { p.cast::<u8>().write_bytes(0x5a, 3 * PAGE) };
                XMemFreeDefault(p, attributes);
                assert_eq!(recorded(p), None);
            }
        }
    }

    /// An object type (the attributes' low bits) only the hook test
    /// passes: other tests' `XMemAlloc` calls reach the counting hooks
    /// while they are set, and are not counted.
    const HOOK_TEST_TYPE: u64 = 0x2a5;
    static HOOK_ALLOCS: AtomicUsize = AtomicUsize::new(0);
    static HOOK_FREES: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn counting_alloc(size: usize, attributes: u64) -> *mut c_void {
        if attributes & 0x3fff == HOOK_TEST_TYPE {
            HOOK_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        XMemAllocDefault(size, attributes)
    }

    extern "system" fn counting_free(address: *mut c_void, attributes: u64) {
        if attributes & 0x3fff == HOOK_TEST_TYPE {
            HOOK_FREES.fetch_add(1, Ordering::Relaxed);
        }
        XMemFreeDefault(address, attributes)
    }

    /// Clears the routines set, a failed test's too.
    struct HooksCleared;

    impl Drop for HooksCleared {
        fn drop(&mut self) {
            XMemSetAllocationHooks(0, 0);
        }
    }

    #[test]
    fn allocation_hooks_set_at_run_time_are_called() {
        let _one = default_blocks();
        let _cleared = HooksCleared;
        let before = hooks();
        assert_eq!(
            XMemSetAllocationHooks(
                counting_alloc as *const () as usize,
                counting_free as *const () as usize
            ),
            1
        );
        let p = XMemAlloc(64, HOOK_TEST_TYPE);
        assert!(!p.is_null());
        assert_eq!(recorded(p).map(|b| matches!(b, Block::Heap(_))), Some(true));
        XMemFree(p, HOOK_TEST_TYPE);
        assert_eq!(HOOK_ALLOCS.load(Ordering::Relaxed), 1);
        assert_eq!(HOOK_FREES.load(Ordering::Relaxed), 1);
        // Null and null: back to what was there before.
        assert_eq!(XMemSetAllocationHooks(0, 0), 1);
        assert_eq!(hooks(), before);
        let p = XMemAlloc(64, HOOK_TEST_TYPE);
        XMemFree(p, HOOK_TEST_TYPE);
        assert_eq!(
            HOOK_ALLOCS.load(Ordering::Relaxed),
            1,
            "not called once cleared"
        );
        assert_eq!(HOOK_FREES.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn statistics_write_80_bytes_whatever_the_version() {
        #[repr(C, align(8))]
        struct Room([u8; 128]);
        for which in [0, 1, 0x2000_0001, 0xf000_0000] {
            let mut room = Room([0xa5; 128]);
            assert_eq!(
                XMemGetWorkingSetStatistics(which, room.0.as_mut_ptr().cast()),
                1
            );
            assert!(
                room.0[0x50..].iter().all(|&b| b == 0xa5),
                "which {which:#x}"
            );
            assert_ne!(room.0[..8], [0xa5; 8], "the limit is written");
        }
    }

    /// Tests that hand out `XMemAllocDefault` blocks, one at a time: a
    /// block freed by one may be handed out again to another at once, and
    /// a free of it twice is what the record cannot tell apart.
    static DEFAULT_BLOCKS: Mutex<()> = Mutex::new(());

    fn default_blocks() -> MutexGuard<'static, ()> {
        DEFAULT_BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What is recorded at `user`, left in place.
    fn recorded(user: *mut c_void) -> Option<Block> {
        blocks(user as usize).get(&(user as usize)).copied()
    }

    /// Whether the process heap (the title's and ours) is sound.
    fn heap_valid() -> bool {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapValidate};
        // SAFETY: the process heap, checked whole.
        unsafe { HeapValidate(GetProcessHeap(), 0, std::ptr::null()) != 0 }
    }

    /// A block freed twice, or a pointer that is no block (inside one, on
    /// the stack, from the heap directly), frees nothing; the heap stays
    /// sound and allocates as before.
    #[test]
    fn frees_of_no_live_block_free_nothing() {
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapAlloc, HeapFree};
        let _one = default_blocks();
        let attributes = 1 << 29;
        let p = XMemAllocDefault(200, attributes);
        assert!(!p.is_null());
        assert!(matches!(recorded(p), Some(Block::Heap(_))));
        XMemFreeDefault(p, attributes);
        assert_eq!(recorded(p), None);
        XMemFreeDefault(p, attributes);
        XMemFreeDefault(p, attributes | ALLOC_32BIT);
        let q = XMemAllocDefault(200, attributes);
        assert!(!q.is_null());
        XMemFreeDefault(q.wrapping_byte_add(16), attributes);
        let mut local = [0u64; 4];
        XMemFreeDefault(local.as_mut_ptr().cast(), attributes);
        // SAFETY: a block of the process heap, freed below.
        let foreign = unsafe { HeapAlloc(GetProcessHeap(), 0, 64) };
        assert!(!foreign.is_null());
        XMemFreeDefault(foreign, attributes);
        assert!(heap_valid());
        // SAFETY: still ours: nothing freed it.
        assert_ne!(unsafe { HeapFree(GetProcessHeap(), 0, foreign) }, 0);
        // SAFETY: 200 bytes, still live.
        unsafe { q.cast::<u8>().write_bytes(0x5a, 200) };
        XMemFreeDefault(q, attributes);
        assert_eq!(recorded(q), None);
        assert!(heap_valid());
    }

    /// A header the title overwrote is reported, and the block freed by
    /// the layout recorded when it was handed out.
    #[test]
    fn a_forged_header_frees_by_the_recorded_layout() {
        let _one = default_blocks();
        let attributes = 0xc << ALIGNMENT_SHIFT; // 4 KiB alignment
        let p = XMemAllocDefault(100, attributes);
        assert!(!p.is_null());
        let before = HEADER_MISMATCHES.load(Ordering::Relaxed);
        // SAFETY: the header below the block, as an underrun writes it.
        unsafe { p.byte_sub(HEADER).cast::<[usize; 2]>().write([2048, 32]) };
        XMemFreeDefault(p, attributes);
        assert!(HEADER_MISMATCHES.load(Ordering::Relaxed) > before);
        assert_eq!(recorded(p), None);
        assert!(heap_valid());
    }

    /// The record, not the attributes, picks how a block goes: a 32-bit
    /// block freed without the bit is released as the reservation it is,
    /// and a heap block freed with it goes back to the heap.
    #[test]
    fn frees_go_by_what_was_handed_out() {
        let _one = default_blocks();
        let p = XMemAllocDefault(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        assert_eq!(recorded(p), Some(Block::Reserved));
        assert_eq!(query(p).host.State, MEM_COMMIT);
        XMemFreeDefault(p, 0);
        assert_eq!(recorded(p), None);
        assert_ne!(query(p).host.State, MEM_COMMIT, "released");
        let q = XMemAllocDefault(64, 0);
        assert!(!q.is_null());
        XMemFreeDefault(q, ALLOC_32BIT);
        assert_eq!(recorded(q), None);
        assert!(heap_valid());
    }

    /// A block that cannot be recorded is not handed out.
    #[test]
    fn an_unrecorded_block_is_not_handed_out() {
        let _one = default_blocks();
        REFUSE_REGISTER.with(|r| r.set(true));
        let p = XMemAllocDefault(100, 0);
        let q = XMemAllocDefault(4096, ALLOC_32BIT);
        REFUSE_REGISTER.with(|r| r.set(false));
        assert!(p.is_null() && q.is_null());
        assert!(heap_valid());
    }

    /// Threads allocating and freeing at once leave every block unrecorded
    /// once freed, and the heap sound.
    #[test]
    fn blocks_are_recorded_across_threads() {
        let _one = default_blocks();
        // A live block of this thread's is recorded until it is freed.
        fn free(p: usize, attributes: u64) {
            let p = p as *mut c_void;
            assert!(matches!(recorded(p), Some(Block::Heap(_))));
            XMemFreeDefault(p, attributes);
        }
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut live = Vec::new();
                    for k in 0..5000u64 {
                        let attributes = ((k + t) % 9) << ALIGNMENT_SHIFT;
                        let p = XMemAllocDefault(16 + (k as usize % 300), attributes);
                        assert!(!p.is_null());
                        live.push((p as usize, attributes));
                        if k % 3 != 0 {
                            let (p, attributes) = live.swap_remove((k as usize * 7) % live.len());
                            free(p, attributes);
                        }
                    }
                    for (p, attributes) in live {
                        free(p, attributes);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(heap_valid());
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        // Not under Rosetta (`gdk_gpu::fault_tracking`), nor with
        // `MACBOX_XMEM_WRITE_WATCH=0`.
        assert_eq!(watched == 0, gdk_gpu::pool_write_watch());
        // The title's free, so the count of its own memory forgets it.
        assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = gdk_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn live_ranges_count_distinct_committed_bytes() {
        let mut live = LiveRanges::default();
        live.add(0x1000, 0x5000);
        live.add(0x3000, 0x8000); // overlaps
        live.add(0x8000, 0x9000); // touches
        assert_eq!(live.bytes, 0x8000);
        assert_eq!(live.ranges.len(), 1);
        live.add(0x2000, 0x4000); // inside: nothing new
        assert_eq!(live.bytes, 0x8000);
        live.remove(0x4000, 0x6000); // splits
        assert_eq!(live.bytes, 0x6000);
        assert_eq!(live.ranges.len(), 2);
        assert_eq!(live.covered(0, 0x10000), 0x6000);
        assert_eq!(live.covered(0x3000, 0x7000), 0x2000);
        assert!(live.holds(0x1000) && !live.holds(0x4000) && !live.holds(0x9000));
        live.remove(0, 0x20000);
        assert_eq!((live.bytes, live.ranges.len()), (0, 0));
        live.remove(0x1000, 0x2000); // nothing there
        live.add(0x5000, 0x5000); // empty
        assert_eq!(live.bytes, 0);
    }

    #[test]
    fn the_told_figure_is_the_process_s_unless_switched() {
        assert_eq!(told(5, 9, false), 9);
        assert_eq!(told(5, 9, true), 5);
        assert!(!title_used_switch(None) && !title_used_switch(Some("0")));
        assert!(title_used_switch(Some("1")));
        assert_eq!(own_bytes(2, 3, 4), 2 * PAGE + 7);
        assert_eq!(own_bytes(usize::MAX, 1, 1), usize::MAX);
        let counter = AtomicUsize::new(1);
        sub_saturating(&counter, 2);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        add_saturating(&counter, usize::MAX);
        add_saturating(&counter, 1);
        assert_eq!(counter.load(Ordering::Relaxed), usize::MAX);
        assert_eq!(host_pages(0x1001, 0x1000), (0x1000, 0x3000));
    }

    fn tracked(at: *mut c_void, len: usize) -> usize {
        own().live.covered(at as usize, at as usize + len)
    }

    #[test]
    fn the_title_s_own_memory_follows_commits_frees_heap_and_pages() {
        let _one = default_blocks();
        // 16 MiB committed through XMem, then a part decommitted by the
        // title, then the whole released.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 * MIB,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS,
            PAGE_READWRITE,
        );
        assert!(!p.is_null());
        assert_eq!(tracked(p, 16 * MIB), 16 * MIB);
        // SAFETY: inside our reservation.
        let middle = unsafe { p.cast::<u8>().add(4 * MIB) }.cast();
        assert_ne!(title_virtual_free(middle, 4 * MIB, MEM_DECOMMIT), 0);
        assert_eq!(tracked(p, 16 * MIB), 12 * MIB);
        // A release with a size fails on the host and changes nothing.
        assert_eq!(title_virtual_free(p, 4 * MIB, MEM_RELEASE), 0);
        assert_eq!(tracked(p, 16 * MIB), 12 * MIB);
        assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        assert_eq!(tracked(p, 16 * MIB), 0);
        assert!(!own().reserved.contains_key(&(p as usize)));
        // A reservation committed later, at an address the title gives.
        let r = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!r.is_null());
        assert_eq!(tracked(r, 4 * MIB), 0, "reserved only");
        assert_eq!(
            XMemVirtualAlloc(r, MIB, MEM_COMMIT, GRAPHICS, PAGE_READWRITE),
            r
        );
        assert_eq!(tracked(r, 4 * MIB), MIB);
        assert_ne!(title_virtual_free(r, 0, MEM_RELEASE), 0);
        assert_eq!(tracked(r, 4 * MIB), 0);
        // A 64 KiB-page reservation takes physical pages later: nothing.
        let placeholder = XMemVirtualAlloc(
            std::ptr::null_mut(),
            8 * MIB,
            MEM_RESERVE | PAGES_64K,
            GRAPHICS,
            PAGE_READWRITE,
        );
        assert!(!placeholder.is_null());
        assert_eq!(tracked(placeholder, 8 * MIB), 0);
        assert_ne!(title_virtual_free(placeholder, 0, MEM_RELEASE), 0);
        // 32-bit memory goes through XMemVirtualAlloc.
        let low = XMemAllocDefault(2 * MIB, ALLOC_32BIT);
        assert!(!low.is_null());
        assert_eq!(tracked(low, 2 * MIB), 2 * MIB);
        XMemFreeDefault(low, ALLOC_32BIT);
        assert_eq!(tracked(low, 2 * MIB), 0);
        // Heap blocks (the tests that make them run one at a time).
        let heap = TITLE_HEAP.load(Ordering::Relaxed);
        let block = XMemAllocDefault(4 * MIB, 0);
        assert!(!block.is_null());
        assert_eq!(TITLE_HEAP.load(Ordering::Relaxed), heap + 4 * MIB);
        XMemFreeDefault(block, 0);
        XMemFreeDefault(block, 0); // refused: counted once
        assert_eq!(TITLE_HEAP.load(Ordering::Relaxed), heap);
    }

    #[test]
    fn physical_pages_are_counted_once_each() {
        let mut count = 32usize;
        let mut pages = vec![0usize; 32];
        // The count moves under the physical lock: holding it, the count
        // is the live pages', whatever other tests allocate.
        {
            let held = physical();
            assert_eq!(TITLE_PAGES.load(Ordering::Relaxed), held.pages.len());
        }
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        {
            let held = physical();
            assert_eq!(TITLE_PAGES.load(Ordering::Relaxed), held.pages.len());
            assert!(pages.iter().all(|p| held.pages.contains_key(p)));
        }
        assert_eq!(XMemFreePhysicalPages(32, pages.as_ptr()), 1);
        // A second free of the same pages frees nothing.
        assert_eq!(XMemFreePhysicalPages(32, pages.as_ptr()), 1);
        let held = physical();
        assert_eq!(TITLE_PAGES.load(Ordering::Relaxed), held.pages.len());
    }

    /// Releases what the quarantine holds and turns it off on this
    /// thread, a failed test's too.
    struct QuarantineOff;

    impl Drop for QuarantineOff {
        fn drop(&mut self) {
            QUARANTINE_BUDGET.with(|b| b.set(None));
            let mut q = quarantined();
            for (at, _) in std::mem::take(&mut q.releases) {
                free_tracked(at as *mut c_void, 0, MEM_RELEASE);
            }
            for (at, layout) in std::mem::take(&mut q.blocks) {
                // SAFETY: a held block of ours.
                unsafe { dealloc(at as *mut u8, layout) };
            }
            (q.released_bytes, q.block_bytes) = (0, 0);
        }
    }

    fn host_query(at: *const c_void) -> MEMORY_BASIC_INFORMATION {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer; our own process.
        let got = unsafe { VirtualQueryEx(GetCurrentProcess(), at, &mut m, size_of_val(&m)) };
        assert_ne!(got, 0);
        m
    }

    /// Whether the quarantine holds a release at `p`. What the host shows
    /// at a released range is not asked: tests running alongside may have
    /// been given it already (Wine hands out the lowest free range next).
    fn held(p: *const c_void) -> bool {
        quarantined()
            .releases
            .iter()
            .any(|&(at, _)| at == p as usize)
    }

    fn committed_mib() -> *mut c_void {
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            MIB,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS,
            PAGE_READWRITE,
        );
        assert!(!p.is_null());
        // SAFETY: a fresh committed MiB.
        unsafe { p.cast::<u8>().write_bytes(0x77, MIB) };
        p
    }

    #[test]
    fn the_free_quarantine_holds_released_memory_reserved() {
        use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE as RESERVED};
        assert_eq!(quarantine_switch(None), 0);
        assert_eq!(quarantine_switch(Some("0")), 0);
        assert_eq!(quarantine_switch(Some(" 64 ")), 64 * MIB);
        assert_eq!(quarantine_switch(Some("lots")), 0);
        let _one = default_blocks();
        let _off = QuarantineOff;
        // Off: a release frees the range.
        QUARANTINE_BUDGET.with(|b| b.set(Some(0)));
        let p = committed_mib();
        assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        assert!(quarantined().releases.is_empty());
        // On, 4 MiB: held reserved, nothing committed, so a stale access
        // faults; not counted as the title's.
        QUARANTINE_BUDGET.with(|b| b.set(Some(4 * MIB)));
        let first = committed_mib();
        assert_ne!(title_virtual_free(first, 0, MEM_RELEASE), 0);
        let m = host_query(first);
        assert_eq!((m.State, m.AllocationBase), (RESERVED, first));
        assert_eq!(m.RegionSize, MIB);
        assert_eq!(tracked(first, MIB), 0);
        // Past the budget the oldest goes back to the host.
        let later: Vec<_> = (0..4).map(|_| committed_mib()).collect();
        for &p in &later {
            assert_ne!(title_virtual_free(p, 0, MEM_RELEASE), 0);
        }
        let m = host_query(first);
        assert!(
            m.State == MEM_FREE || m.AllocationBase != first,
            "{:#x}",
            m.State
        );
        assert!(later.iter().all(|&p| host_query(p).State == RESERVED));
        assert_eq!(quarantined().released_bytes, 4 * MIB);
        // A second release of a held range fails, as it does natively,
        // and is not held twice.
        // SAFETY: plain thread state.
        unsafe { SetLastError(0) };
        assert_eq!(title_virtual_free(later[3], 0, MEM_RELEASE), 0);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(ERROR_INVALID_ADDRESS as i32)
        );
        assert_eq!(quarantined().released_bytes, 4 * MIB);
        assert_eq!(quarantined().releases.len(), 4);
        assert_eq!(host_query(later[3]).State, RESERVED);
        // The title's release of 32-bit memory is not held.
        let low = XMemVirtualAlloc(
            std::ptr::null_mut(),
            MIB,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
        assert!(!low.is_null() && (low as usize) < FOUR_GIB, "{low:p}");
        assert_ne!(title_virtual_free(low, 0, MEM_RELEASE), 0);
        assert!(!held(low));
        assert_eq!(quarantined().releases.len(), 4);
        // 32-bit memory is released at once.
        let low = XMemAllocDefault(PAGE, ALLOC_32BIT);
        assert!(!low.is_null());
        XMemFreeDefault(low, ALLOC_32BIT);
        assert!(!held(low));
        assert_eq!(quarantined().releases.len(), 4);
        // A heap block is filled and held; a second free is refused.
        let block = XMemAllocDefault(64, 0).cast::<u8>();
        assert!(!block.is_null());
        XMemFreeDefault(block.cast(), 0);
        // SAFETY: held by the quarantine, not freed.
        let bytes = unsafe { std::slice::from_raw_parts(block, 64) };
        assert!(bytes.chunks(4).all(|w| w == POISON), "{bytes:x?}");
        assert_eq!(quarantined().blocks.len(), 1);
        XMemFreeDefault(block.cast(), 0);
        assert_eq!(quarantined().blocks.len(), 1);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    thread_local! {
        /// Views this thread mapped for the title (`map`).
        pub(super) static MAPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// mac: how many of this thread's next remaps of a view onto its
        /// section's heap fail (`view_on_heap`).
        pub(super) static REFUSE_REMAPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Whether this thread's records of `XMemAllocDefault` blocks fail
        /// (`register`).
        pub(super) static REFUSE_REGISTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Whether this thread's joins of placeholders fail
        /// (`join_placeholders`).
        pub(super) static REFUSE_JOINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// mac: whether this test process runs with `MACBOX_ALIAS_PHYSICAL=cpu`
    /// (with `MACBOX_ALIAS_BUFFERS=1` and `MACBOX_COPY_ORDER=split`, which
    /// it needs): then its sections must be heap-backed, or the switch did
    /// not take. The values whose sections get heaps (gdk-gpu's
    /// `AliasPhysical::heaps`).
    fn forced_heap() -> bool {
        std::env::var("MACBOX_ALIAS_PHYSICAL").is_ok_and(|v| {
            matches!(
                v.trim(),
                "cpu" | "gpu" | "gpu-tiles" | "gpu-single" | "verify" | "verify-tiles"
                    | "gpu-sections" | "verify-sections" | "gpu-ranges-old" | "verify-ranges-old"
            )
        })
            || cfg!(feature = "diagnostics")
                && std::env::var("MACBOX_PHYSICAL_TILES").as_deref() == Ok("1")
    }

    /// The heap behind `page`, if its section has one: its CPU address and
    /// the page's offset in it.
    fn heap_of(page: usize) -> Option<(usize, usize)> {
        let physical = physical();
        let slice = &physical.pages[&page];
        let heap = slice.section.shared.as_ref()?;
        Some((heap.cpu_address(), slice.index * PAGE))
    }

    /// mac: with `MACBOX_ALIAS_PHYSICAL=cpu` a page is one RAM at every
    /// title address and in its heap: written at one, through DirectStorage's
    /// writes or the heap, it reads the same everywhere, also after a view is
    /// unmapped and mapped again elsewhere. (Without the switch the file's
    /// pages are shared the same way; the heap checks are skipped.)
    #[test]
    fn heap_backed_pages_are_one_ram_at_every_address() {
        let pages = allocate(2);
        let heap = heap_of(pages[1]);
        assert_eq!(
            heap.is_some(),
            forced_heap(),
            "heap-backed exactly when the switch is on"
        );
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                2 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let second = a.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // The GPU's page-mapping copy: page 1 at `b` too.
        assert!(map_alias(b as u64, second as u64, PAGE as u64));
        // Wine sees committed read-write views, as before.
        assert_eq!(query(second).host.State, MEM_COMMIT);
        assert_eq!(query(b).host.Protect, PAGE_READWRITE);
        let read = |p: *mut c_void, at: usize| {
            // SAFETY: mapped read-write.
            unsafe { p.cast::<u8>().add(at).read_volatile() }
        };
        // SAFETY: mapped read-write.
        unsafe { second.cast::<u8>().add(10).write_volatile(0x41) };
        assert_eq!(read(b, 10), 0x41);
        // DirectStorage: through our view of the whole section (the heap).
        assert!(write_physical(&pages[1..], 20, &[0x42]));
        assert_eq!((read(second, 20), read(b, 20)), (0x42, 0x42));
        if let Some((cpu, offset)) = heap {
            assert_eq!(
                physical().pages[&pages[1]].section.whole(),
                Some(cpu),
                "whole() is the heap"
            );
            // SAFETY: the heap's page, mapped while the section lives.
            unsafe {
                assert_eq!(
                    ((cpu + offset + 10) as *const u8).read_volatile(),
                    0x41,
                    "title writes land in the heap"
                );
                ((cpu + offset + 30) as *mut u8).write_volatile(0x43);
            }
            assert_eq!(
                (read(second, 30), read(b, 30)),
                (0x43, 0x43),
                "heap writes show at both addresses"
            );
        }
        // Unmapped at `a`: `b` still shows it. Mapped again at `a`, page 1
        // first: the same bytes there.
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(query(a).host.State, MEM_RESERVE);
        assert_eq!(read(b, 20), 0x42);
        let swapped = [pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 2, swapped.as_ptr()), a);
        assert_eq!((read(a, 10), read(a, 20)), (0x41, 0x42));
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().add(40).write_volatile(0x44) };
        assert_eq!(read(b, 40), 0x44);
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// mac: a view the heap's remap refuses once is remapped at the second
    /// try; refused twice, the title's map fails and leaves a placeholder,
    /// with no view of the file there (`MACBOX_ALIAS_PHYSICAL=cpu` only).
    #[test]
    fn a_view_the_heap_cannot_take_fails_the_map() {
        let pages = allocate(2);
        if heap_of(pages[0]).is_none() {
            eprintln!("not heap-backed (MACBOX_ALIAS_PHYSICAL unset): nothing to check");
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            return;
        }
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert!(write_physical(&pages, 0, &[0x51]));
        // Refused once: the retry takes it.
        REFUSE_REMAPS.with(|n| n.set(1));
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        let first = unsafe { a.cast::<u8>().read_volatile() };
        assert_eq!(first, 0x51, "the heap's page");
        // Refused twice: the map fails, the address is a placeholder again.
        let second = a.wrapping_byte_add(PAGE);
        REFUSE_REMAPS.with(|n| n.set(2));
        assert!(XMemMapPhysicalPages(second, 1, pages[1..].as_ptr()).is_null());
        assert_eq!(REFUSE_REMAPS.with(std::cell::Cell::get), 0);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert!(
            !physical().views.contains_key(&(second as usize)),
            "no view registered"
        );
        assert_eq!(
            shown_at(&pages[1..]),
            Vec::<usize>::new(),
            "page 1 is shown nowhere"
        );
        // The first page is untouched; the second maps once the heap takes it.
        assert_eq!(XMemMapPhysicalPages(second, 1, pages[1..].as_ptr()), second);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A page count whose bytes pass the end of the address space fails and
    /// changes nothing; it wrapped to a range that ended before it began,
    /// and the search for its views stopped the process.
    #[test]
    fn a_page_count_past_the_address_space_fails() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // The last one's bytes are 2^64, which wraps to none.
        for n in [usize::MAX, usize::MAX / PAGE, usize::MAX / PAGE + 1] {
            assert!(XMemMapPhysicalPages(a, n, std::ptr::null()).is_null(), "{n:#x}");
        }
        for page in [a, a.wrapping_byte_add(PAGE)] {
            assert_eq!(query(page).host.State, MEM_COMMIT);
        }
        assert_eq!(XMemMapPhysicalPages(a, 2, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_what_shows_already_maps_nothing() {
        let pages = allocate(2);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                2 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let maps = || MAPS.with(std::cell::Cell::get);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let before = maps();
        // The same pages at the same address: nothing to do.
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let scattered = [a, a.wrapping_byte_add(PAGE)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(scattered.as_ptr(), 2, pages.as_ptr()),
            1
        );
        assert_eq!(maps(), before);
        // The GPU's page-mapping copy, made twice: the second maps nothing.
        // Direct Metal reservations coalesce consecutive slices into one map call.
        let alias_maps = if gdk_gpu::metal_physical_heaps() { 1 } else { 2 };
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert_eq!(maps(), before + alias_maps);
        assert!(map_alias(b as u64, a as u64, 2 * PAGE as u64));
        assert!(map_alias(
            b.wrapping_byte_add(PAGE) as u64,
            a.wrapping_byte_add(PAGE) as u64,
            PAGE as u64
        ));
        assert_eq!(maps(), before + alias_maps);
        // Another page, or one page of the range changed, maps again.
        assert!(map_alias(
            b as u64,
            a.wrapping_byte_add(PAGE) as u64,
            PAGE as u64
        ));
        assert_eq!(maps(), before + alias_maps + 1);
        // SAFETY: both mapped read-write, showing the second page.
        unsafe {
            a.wrapping_byte_add(PAGE).cast::<u8>().write(6);
            assert_eq!(b.cast::<u8>().read(), 6);
        }
        // Pages swapped at `a`: both differ, so both map again.
        let swapped = [pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 2, swapped.as_ptr()), a);
        assert_eq!(maps(), before + alias_maps + 3);
        // SAFETY: mapped read-write; `a` shows the second page now.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 6);
        for at in [a, b] {
            assert_eq!(XMemMapPhysicalPages(at, 2, std::ptr::null()), at);
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A remap naming a page number that is not the title's (one it freed,
    /// or garbage) fails and changes nothing: the range goes on showing its
    /// pages, readable, with their bytes. A page-mapping copy of a range
    /// onto itself, shifted, keeps the source's pages.
    #[test]
    fn a_remap_that_cannot_be_served_changes_nothing() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe {
            a.cast::<u8>().write(11);
            at(a, 1).cast::<u8>().write(22);
        }
        let mut shown = shown_at(&pages[..2]);
        shown.sort_unstable();
        // The second number is unknown: null, and `a` shows what it showed.
        let bad = [pages[2], 0x7ff_fff0];
        assert!(XMemMapPhysicalPages(a, 2, bad.as_ptr()).is_null());
        assert!(physical().views.contains_key(&(a as usize)));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 1)).host.State, MEM_COMMIT);
        // SAFETY: still mapped, as before the call.
        let bytes = unsafe { (a.cast::<u8>().read(), at(a, 1).cast::<u8>().read()) };
        assert_eq!(bytes, (11, 22));
        let mut after = shown_at(&pages[..2]);
        after.sort_unstable();
        assert_eq!(after, shown);
        assert!(
            shown_at(&pages[2..]).is_empty(),
            "the known page was not mapped either"
        );
        // A copy onto itself, two pages shifted by one: the source's second
        // page lies in the destination and survives its unmapping.
        assert!(map_alias(at(a, 1) as u64, a as u64, 2 * PAGE as u64));
        // SAFETY: all three pages are mapped read-write.
        let bytes = unsafe {
            (
                a.cast::<u8>().read(),
                at(a, 1).cast::<u8>().read(),
                at(a, 2).cast::<u8>().read(),
            )
        };
        assert_eq!(bytes, (11, 11, 22));
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn allocator_refusal_report_names_apu_heap_and_system_commit() {
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = allocator_refusal_message(4 * MIB, Some(&info));
        assert!(report.contains("host allocator refused 4194304 bytes of APU heap memory"));
        assert!(report.contains("System commit: 2 MiB of 3 MiB in use"));
        assert!(report.contains("Windows paging file size"));
        let fallback = allocator_refusal_message(4 * MIB, None);
        assert!(fallback.contains("4194304 bytes of APU heap memory"));
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // mac: forced on (`MACBOX_ALIAS_PHYSICAL=cpu`), the test runs on a
        // heap-backed section.
        if forced_heap() {
            let physical = physical();
            assert!(
                physical.pages[&pages[0]].section.shared.is_some(),
                "the test must use heap-backed physical pages (MACBOX_ALIAS_PHYSICAL=cpu needs \
                 MACBOX_ALIAS_BUFFERS=1 and MACBOX_COPY_ORDER=split, under Rosetta)"
            );
        }
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Each mapping knows the other (the GPU side's change tracking).
        let others = |p: *mut c_void| {
            let mut out = Vec::new();
            aliases(p as usize, PAGE, &mut out);
            out.into_iter().map(|(_, a)| a).collect::<Vec<_>>()
        };
        assert_eq!(others(at(a, 2)), [at(b, 1) as usize]);
        assert_eq!(others(at(b, 1)), [at(a, 2) as usize]);
        assert!(others(a).is_empty());
        // Writes into pages (DirectStorage's) show through their views: at
        // both addresses of the page (mac: through the heap with
        // `MACBOX_ALIAS_PHYSICAL=cpu`, whose `whole` it is).
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        let mut both = others(at(a, 2));
        both.sort_unstable();
        assert_eq!(both, [b as usize, at(b, 1) as usize]);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(others(at(a, 2)), [at(b, 1) as usize], "unmapped views are forgotten");
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// mac: with `MACBOX_ALIAS_PHYSICAL=gpu` (and its prerequisites, under
    /// Wine on Rosetta), xmem's reservations, maps, page-mapping copies and
    /// unmaps reach the reservations' pieces: after a flush each title
    /// address's tile shows its page's heap tile, an unmapped one the sink,
    /// and an unmap's remnants keep theirs.
    #[test]
    fn maps_reach_the_reservations_pieces() {
        if !gdk_gpu::physical_gpu_mode() {
            eprintln!("MACBOX_ALIAS_PHYSICAL=gpu unset: nothing to check");
            return;
        }
        let pages = allocate(3);
        let id = physical().pages[&pages[0]]
            .section
            .shared
            .as_ref()
            .and_then(gdk_gpu::PhysicalHeap::id);
        let id = id.expect("a heap of the pieces' (the GPU side on)");
        let index = |p: usize| physical().pages[&p].index as u32;
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, k: usize| p as usize + k * PAGE;
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // The GPU's page-mapping copy: page 2 at `b` too.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        assert!(gdk_gpu::alias_physical_flush_now());
        for (k, &page) in pages.iter().enumerate() {
            assert_eq!(
                gdk_gpu::alias_physical_tile_at(at(a, k)),
                Some((id, index(page))),
                "page {k}"
            );
        }
        assert_eq!(
            gdk_gpu::alias_physical_tile_at(at(b, 0)),
            Some((id, index(pages[2])))
        );
        assert_eq!(
            gdk_gpu::alias_physical_tile_at(at(b, 1)),
            None,
            "never mapped"
        );
        // The middle page unmapped: its tile goes to the sink; the view's
        // remnants, mapped again, keep theirs.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1) as *mut c_void, 1, std::ptr::null()),
            at(a, 1) as *mut c_void
        );
        assert!(gdk_gpu::alias_physical_flush_now());
        assert_eq!(gdk_gpu::alias_physical_tile_at(at(a, 1)), None);
        assert_eq!(
            gdk_gpu::alias_physical_tile_at(at(a, 0)),
            Some((id, index(pages[0])))
        );
        assert_eq!(
            gdk_gpu::alias_physical_tile_at(at(a, 2)),
            Some((id, index(pages[2])))
        );
        // Swapped pages over mapped ones: nulled, then mapped (unmap then map).
        let swapped = [pages[2], pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 3, swapped.as_ptr()), a);
        assert!(gdk_gpu::alias_physical_flush_now());
        for (k, &page) in swapped.iter().enumerate() {
            assert_eq!(
                gdk_gpu::alias_physical_tile_at(at(a, k)),
                Some((id, index(page))),
                "swapped {k}"
            );
        }
        for p in [a, b] {
            assert_eq!(XMemMapPhysicalPages(p, 3, std::ptr::null()), p);
        }
        assert!(gdk_gpu::alias_physical_flush_now());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// mac: stage 2's counts read what each address shows in xmem's own
    /// views, across views and holes, before a call changes them.
    #[test]
    fn stage2_counts_read_what_each_address_shows() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            5 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        let k: Vec<_> = pages.iter().map(|p| physical().pages[p].key(0)).collect();
        assert_eq!(XMemMapPhysicalPages(at(1), 2, pages.as_ptr()), at(1));
        assert_eq!(XMemMapPhysicalPages(at(4), 1, pages[2..].as_ptr()), at(4));
        // Page 2 at the first address, page 1 over page 0, page 0 over
        // page 1; then an unmap of all five.
        let to = [k[2], k[1], k[0]];
        let tally = |from: usize, n: usize, to: &[(usize, usize)]| {
            let physical = physical();
            gdk_gpu::physical_tally_call(&physical.views, Slice::key, from, n, |i| {
                to.get(i).copied()
            })
        };
        assert_eq!(tally(a as usize, 3, &to), [1, 2, 0, 0]);
        assert_eq!(
            tally(at(2) as usize, 1, &[k[1]]),
            [0, 0, 0, 1],
            "inside a view"
        );
        assert_eq!(tally(a as usize, 5, &[]), [0, 0, 3, 0]);
        let mapped =
            |from: usize, n: usize| gdk_gpu::physical_mapped_in(&physical().views, from, n);
        assert_eq!(mapped(a as usize, 5), 3);
        assert_eq!(mapped(at(3) as usize, 1), 0, "the hole");
        assert_eq!(mapped(a as usize, 0), 0);
        let swapped = [pages[2], pages[1], pages[0]];
        assert_eq!(XMemMapPhysicalPages(a, 3, swapped.as_ptr()), a);
        assert_eq!(mapped(a as usize, 5), 4);
        assert_eq!(XMemMapPhysicalPages(a, 5, std::ptr::null()), a);
        assert_eq!(mapped(a as usize, 5), 0);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A reservation of 64 KiB pages that is host placeholders (not a
    /// direct Metal one), `n` pages long.
    fn placeholder_reservation(n: usize) -> Option<*mut c_void> {
        if gdk_gpu::metal_physical_heaps() {
            eprintln!("direct Metal reservations: no placeholders to check");
            return None;
        }
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            n * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        Some(at)
    }

    /// A run of pages over placeholders that views unmapped since left
    /// apart is mapped as one view, the placeholders joined: neighbours
    /// stay reserved and pages keep their bytes. The reservation can then be
    /// joined and released whole.
    #[test]
    fn physical_runs_can_rejoin_fragmented_placeholders() {
        let Some(base) = placeholder_reservation(5) else {
            return;
        };
        let pages = allocate(5);
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        // SAFETY: mapped read-write once mapped.
        let read = |i: usize| unsafe { at(i).cast::<u8>().read() };
        // The middle page alone: the reservation is three placeholders.
        assert_eq!(XMemMapPhysicalPages(at(2), 1, &pages[2]), at(2));
        // SAFETY: mapped read-write.
        unsafe { at(2).cast::<u8>().write(0x62) };
        // Both ends of this run fall inside other placeholders.
        assert_eq!(XMemMapPhysicalPages(at(1), 3, pages[1..].as_ptr()), at(1));
        assert_eq!(physical().views[&(at(1) as usize)].0, 3 * PAGE);
        assert_eq!(query(at(0)).host.State, MEM_RESERVE);
        assert_eq!(query(at(4)).host.State, MEM_RESERVE);
        assert_eq!(read(2), 0x62);
        // SAFETY: mapped read-write.
        unsafe { at(1).cast::<u8>().write(0x51) };
        // The run cut in three by a page-mapping copy into its middle, then
        // mapped as one again over the three placeholders that leaves.
        assert!(map_alias(at(2) as u64, at(1) as u64, PAGE as u64));
        assert_eq!(read(2), 0x51);
        assert_eq!(XMemMapPhysicalPages(at(1), 3, pages[1..].as_ptr()), at(1));
        assert_eq!((read(1), read(2)), (0x51, 0x62));
        assert_eq!(physical().views[&(at(1) as usize)].0, 3 * PAGE);
        assert_eq!(XMemMapPhysicalPages(at(1), 3, std::ptr::null()), at(1));
        assert!(join_placeholders(base as usize, 5 * PAGE));
        assert_ne!(title_virtual_free(base, 0, MEM_RELEASE), 0);
        assert!(!placeholder_reservations().contains_key(&(base as usize)));
        assert_eq!(XMemFreePhysicalPages(5, pages.as_ptr()), 1);
    }

    /// A run over the ends of two views: what is left of each stays mapped,
    /// and the run between them is one view.
    #[test]
    fn a_run_over_two_views_ends_is_one_view() {
        let Some(base) = placeholder_reservation(4) else {
            return;
        };
        let pages = allocate(4);
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(at(0), 2, pages.as_ptr()), at(0));
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages[2..].as_ptr()), at(2));
        for i in 0..4 {
            // SAFETY: mapped read-write.
            unsafe { at(i).cast::<u8>().write(0x70 + i as u8) };
        }
        let run = [pages[2], pages[3]];
        assert_eq!(XMemMapPhysicalPages(at(1), 2, run.as_ptr()), at(1));
        let views: Vec<(usize, usize)> = physical()
            .views
            .range(base as usize..at(4) as usize)
            .map(|(&a, (len, _))| (a, *len))
            .collect();
        assert_eq!(
            views,
            [
                (at(0) as usize, PAGE),
                (at(1) as usize, 2 * PAGE),
                (at(3) as usize, PAGE)
            ]
        );
        // SAFETY: all four mapped read-write.
        let bytes: Vec<u8> = (0..4)
            .map(|i| unsafe { at(i).cast::<u8>().read() })
            .collect();
        assert_eq!(bytes, [0x70, 0x72, 0x73, 0x73]);
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// A run whose placeholders cannot be joined is mapped a page at a time.
    #[test]
    fn a_run_that_cannot_be_joined_maps_page_by_page() {
        let Some(base) = placeholder_reservation(3) else {
            return;
        };
        let pages = allocate(3);
        let at = |i: usize| base.wrapping_byte_add(i * PAGE);
        assert_eq!(XMemMapPhysicalPages(at(1), 1, &pages[1]), at(1));
        // SAFETY: mapped read-write.
        unsafe { at(1).cast::<u8>().write(0x31) };
        REFUSE_JOINS.with(|r| r.set(true));
        let mapped = XMemMapPhysicalPages(at(0), 3, pages.as_ptr());
        REFUSE_JOINS.with(|r| r.set(false));
        assert_eq!(mapped, at(0));
        let views: Vec<usize> = physical()
            .views
            .range(base as usize..at(3) as usize)
            .map(|(_, (len, _))| *len)
            .collect();
        assert_eq!(views, [PAGE; 3]);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(1).cast::<u8>().read() }, 0x31);
        assert_eq!(XMemMapPhysicalPages(at(0), 3, std::ptr::null()), at(0));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// Placeholders are joined only inside one reservation of ours that the
    /// title has not cut or joined itself.
    #[test]
    fn joins_stay_inside_one_reservation_the_title_left_whole() {
        // Addresses no reservation of this process uses.
        let a = 0x7ff0_0000_0000usize;
        let b = a + 2 * PAGE;
        placeholder_reserved(a, 2 * PAGE);
        placeholder_reserved(b, 2 * PAGE);
        assert!(joinable(a, 2 * PAGE));
        assert!(joinable(b + PAGE, PAGE));
        assert!(!joinable(a + PAGE, 2 * PAGE), "across two reservations");
        assert!(!joinable(a - PAGE, 2 * PAGE));
        assert!(!join_placeholders(a + PAGE, 2 * PAGE));
        // The title splits `b` itself (the host refuses: nothing is there).
        title_virtual_free(
            (b + PAGE) as *mut c_void,
            PAGE,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        );
        assert!(!joinable(b, 2 * PAGE));
        assert!(joinable(a, 2 * PAGE));
        // A record over them both replaces theirs.
        placeholder_reserved(a, 4 * PAGE);
        assert!(joinable(a + PAGE, 2 * PAGE));
        assert!(!placeholder_reservations().contains_key(&b));
        title_virtual_free(a as *mut c_void, 0, MEM_RELEASE);
        assert!(!joinable(a, 2 * PAGE));
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through our view of its section.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = physical().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// A page mapped at a second address while a window writes it is
    /// reported there too when the window is done (the title maps streamed
    /// pages into its GPU heap while their reads decode); an address that
    /// stopped showing it meanwhile is not.
    #[test]
    fn page_windows_report_where_the_pages_show_when_done() {
        let pages = allocate(1);
        let reserve = || XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 1, pages.as_ptr()), a);
        REPORTED.with(|r| r.borrow_mut().clear());
        let mut window = page_window(&pages, 0, 16).expect("one run");
        // Mapped at `b`, unmapped from `a`, while the bytes are written.
        assert_eq!(XMemMapPhysicalPages(b, 1, pages.as_ptr()), b);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        window.bytes().fill(3);
        drop(window);
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 3);
        // `write_physical` the same way.
        REPORTED.with(|r| r.borrow_mut().clear());
        assert!(write_physical(&pages, 0, &[4]));
        assert_eq!(REPORTED.with(|r| r.borrow().clone()), [b as usize]);
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn page_writes_share_one_view_of_their_section() {
        let a = allocate(3);
        let slice = |p| physical().pages.get(&p).cloned().expect("known page");
        let section = Arc::downgrade(&slice(a[0]).section);
        // Every request on the section goes through the same view, each
        // page at its place in it, with no view of its own to map and unmap.
        let (first, third) = (
            View::map(&slice(a[0]), 1).expect("mapped"),
            View::map(&slice(a[2]), 1).expect("mapped"),
        );
        assert_eq!(third.at - first.at, 2 * PAGE);
        assert!(first.own.is_none() && third.own.is_none());
        let at = first.at;
        drop((first, third));
        assert_eq!(View::map(&slice(a[1]), 2).expect("mapped").at, at + PAGE);
        assert!(write_physical(&a, 2 * PAGE + 3, &[4, 5]));
        assert_eq!(page_bytes(a[2])[3..5], [4, 5]);
        // The view lives as long as the section: until its pages are freed.
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert!(section.upgrade().is_none());
    }
}

/// The space below 4 GiB, which the title's 32-bit memory (`XMemVirtualAlloc`
/// with the 32-bit address flag) has to fit in.
const FOUR_GIB: usize = 1 << 32;

/// Guards over the space below 4 GiB. Windows places allocations bottom up,
/// so the host's own memory (the driver's, heaps, the shader and pipeline
/// caches read at startup) filled it first: with a large pipeline cache only
/// 22 MB was left, in pieces, when a console title asked for a 185 MB
/// 32-bit placeholder at startup, the request was refused
/// (`ERROR_NOT_ENOUGH_MEMORY`) and the title stopped at an assertion. The
/// debug layer's memory did the same. So the free space below 4 GiB is
/// reserved at startup, past [`low_guards::SLACK`] left for the host, and a
/// 32-bit request that finds no room releases guards and tries again.
pub mod low_guards {
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    use super::FOUR_GIB;

    /// Free space left to the host below 4 GiB (the lowest free space).
    pub(crate) const SLACK: usize = 256 << 20;
    /// The allocation granularity of Windows.
    const GRANULE: usize = 64 << 10;

    /// The guards, `(base, bytes)`.
    static GUARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn guards() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        GUARDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The free runs in `[from, to)`, granule-aligned.
    fn free_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut at = from.max(GRANULE);
        while at < to {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let base = m.BaseAddress as usize;
            let end = (base + m.RegionSize).min(to);
            if m.State == MEM_FREE {
                let (start, end) = (
                    base.max(from).next_multiple_of(GRANULE),
                    end & !(GRANULE - 1),
                );
                if end > start {
                    runs.push((start, end - start));
                }
            }
            at = base + m.RegionSize;
        }
        runs
    }

    /// Reserves `[base, base + bytes)` as a guard; false if something took it.
    fn guard(base: usize, bytes: usize) -> bool {
        // SAFETY: a reservation of free address space; nothing refers to it.
        let at = unsafe { VirtualAlloc(base as *const _, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        at as usize == base
    }

    /// Reserves the free space below 4 GiB but the lowest [`SLACK`]. Call
    /// once, before the host allocates much (the GPU device, the caches).
    pub fn install() {
        let mut guards = guards();
        let mut slack = SLACK;
        for (mut base, mut bytes) in free_runs(0, FOUR_GIB) {
            let left = slack.min(bytes);
            (base, bytes, slack) = (base + left, bytes - left, slack - left);
            if bytes > 0 && guard(base, bytes) {
                guards.push((base, bytes));
            }
        }
        let total: usize = guards.iter().map(|g| g.1).sum();
        tracing::info!(
            guards = guards.len(),
            mb = total >> 20,
            "space below 4 GiB kept for the title"
        );
    }

    /// Try the smallest fitting guards first, then try smaller guards in
    /// descending size order. A replacement guard cannot be retried here.
    pub(crate) fn retry(
        bytes: usize,
        mut allocate: impl FnMut() -> *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

        // Preserve the allocation error across address queries and reservations.
        // SAFETY: reads this thread's last-error value.
        let mut error = unsafe { GetLastError() };
        let mut guards = guards();
        let mut candidates = guards.clone();
        candidates.sort_unstable_by_key(|&(_, size)| {
            let fits = size >= bytes;
            (!fits, if fits { size } else { usize::MAX - size })
        });
        for (base, size) in candidates {
            // SAFETY: our own reservation, with no allocations inside it.
            if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } == 0 {
                continue;
            }
            guards.retain(|&(b, _)| b != base);
            let at = allocate();
            // SAFETY: reads this thread's last-error value.
            error = unsafe { GetLastError() };
            for (start, len) in free_runs(base, base + size) {
                if guard(start, len) {
                    guards.push((start, len));
                }
            }
            if !at.is_null() {
                return at;
            }
        }
        // SAFETY: sets this thread's last-error value.
        unsafe { SetLastError(error) };
        std::ptr::null_mut()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static TEST: Mutex<()> = Mutex::new(());

        /// Gives back the guards this test made in `[base, base + bytes)`.
        fn unguard(base: usize, bytes: usize) {
            let mut guards = guards();
            for &(at, _) in guards
                .iter()
                .filter(|g| (base..base + bytes).contains(&g.0))
            {
                // SAFETY: a guard of ours, with nothing inside it.
                unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
            }
            guards.retain(|g| !(base..base + bytes).contains(&g.0));
        }

        /// Up to `tries` runs of `run`, until one is not upset by other
        /// tests' threads: they take address space too (their stacks, the
        /// heap growing), and may take a hole while a retry has its guard
        /// released.
        fn untroubled(tries: usize, mut run: impl FnMut() -> bool) {
            assert!(
                (0..tries).any(|_| run()),
                "other threads took the hole every time"
            );
        }

        /// A free hole of `bytes`, guarded; `None` if another thread took it.
        fn guarded_hole(bytes: usize) -> Option<usize> {
            // SAFETY: a fresh reservation, released at once.
            let hole = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!hole.is_null());
            // SAFETY: ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
            let hole = hole as usize;
            guard(hole, bytes).then(|| {
                guards().push((hole, bytes));
                hole
            })
        }

        #[test]
        fn a_refused_retry_leaves_the_guards_in_place() {
            let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
            untroubled(20, || {
                let Some(first) = guarded_hole(4 * GRANULE) else {
                    return false;
                };
                let mut attempts = 0;
                let result = retry(4 * GRANULE, || {
                    attempts += 1;
                    std::ptr::null_mut()
                });
                assert!(result.is_null());
                assert_eq!(attempts, 1);
                let kept = guards().contains(&(first, 4 * GRANULE));
                unguard(first, 4 * GRANULE);
                kept
            });
        }

        /// A released guard is guarded again around what took part of it.
        #[test]
        fn a_released_guard_is_guarded_again_around_what_took_it() {
            let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
            untroubled(20, || {
                // A known hole of four granules, guarded.
                let Some(hole) = guarded_hole(4 * GRANULE) else {
                    return false;
                };
                let taken = retry(GRANULE, || {
                    // SAFETY: a reservation of the first granule at a known address.
                    unsafe { VirtualAlloc(hole as *const _, GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
                }) as usize;
                let rest = guards().contains(&(hole + GRANULE, 3 * GRANULE));
                unguard(hole, 4 * GRANULE);
                if taken != 0 {
                    // SAFETY: ours.
                    unsafe { VirtualFree(taken as *mut _, 0, MEM_RELEASE) };
                }
                taken == hole && rest
            });
        }
    }
}
