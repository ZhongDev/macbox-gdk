//! `MACBOX_MEMORY_TRACE=1`: a history of what happened to title memory,
//! kept in the process and written next to the crash log when an exception
//! nobody handles ends the run.
//!
//! A crash in title code that reads zeros or garbage names an address; the
//! history says what last allocated, freed, mapped, unmapped or wrote it,
//! and in what order: the title's XMem reservations and `VirtualFree`s,
//! XMem's heap blocks, physical pages allocated, freed, mapped and
//! unmapped (with the GPU token an unmap waits for), DirectStorage writes,
//! failures and status entries, and what the GPU side writes into title
//! memory once the GPU is done (buffer downloads, shader writes, texture
//! copy-backs, bottom-of-pipe writes), with each GPU token completed and
//! each wait that gave up on the GPU.
//!
//! Recording takes no lock and allocates nothing: each event is a slot in
//! a ring, written under a per-slot sequence lock, so a thread that faults
//! mid-record costs that one event. Busy kinds have rings of their own, so
//! a load's storage writes cannot push the startup reservations out. Every
//! event takes a number from one counter, which orders the rings' events
//! when they are written out together. Off (unset), a record is one load
//! of a `OnceLock`; on, the rings hold about 36 MiB.

use std::io::{self, Write};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

static TRACE: OnceLock<Trace> = OnceLock::new();

/// What happened. The fields an event fills are named in the output, by
/// kind ([`SHAPES`]).
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `XMemVirtualAlloc` gave `address`, `length`; type, XMem flags,
    /// protection.
    VirtualAllocated,
    /// The title calls `VirtualFree(address, length, type)`.
    VirtualFreeRequested,
    /// That free went through; the extent the GPU side let go of, when
    /// known (a release has no length of its own).
    VirtualFreed,
    /// `XMemAllocDefault` handed out a heap block: attributes.
    HeapAllocated,
    /// `XMemFreeDefault` freed one: attributes.
    HeapFreed,
    /// Physical pages from page number `address` (16 apart), `length`
    /// bytes of a section (its identity) from an offset in it.
    PhysicalAllocated,
    /// Page number `address`, of a section at an offset, was freed.
    PhysicalFreed,
    /// A view of a section, from an offset, now shows at `address`.
    PhysicalMapped,
    /// The view at `address` is going; the GPU token it waits for (0: none).
    PhysicalUnmapping,
    /// A map at `address` failed: the section and offset, or with no
    /// section the page number that was not live.
    PhysicalMapFailed,
    /// DirectStorage writes `length` bytes at `address`: request options and
    /// the file offset.
    StorageVirtualWrite,
    /// DirectStorage writes physical pages: a section at an offset (the
    /// physical-mapped events say where it shows).
    StoragePhysicalWrite,
    /// A DirectStorage read failed: its destination, options and HRESULT.
    StorageFailed,
    /// A status entry at `address` was written with an HRESULT.
    StorageStatus,
    /// The GPU finished every submission up to a token (Metal serial).
    GpuCompleted,
    /// A wait for a token gave up: the GPU failed work and finished nothing
    /// since. Unmaps and frees go ahead while it may still run.
    GpuWaitGaveUp,
    /// A buffer the GPU wrote was copied back into title memory.
    GpuDownload,
    /// The GPU wrote title memory in place (a shader or copy through a wrap).
    GpuWrote,
    /// A texture the GPU wrote was copied back over its title memory, the
    /// whole footprint: the owner of its ticket.
    TextureBack,
    /// A bottom-of-pipe write landed once its submission finished.
    OwedWrite,
    /// `MACBOX_FREE_QUARANTINE`: a title release of `address`, `length`
    /// was decommitted and held reserved, so a stale access faults; the
    /// bytes then held in all.
    VirtualQuarantined,
    /// The oldest held release went back to the host (past the budget).
    VirtualQuarantineReleased,
    /// `MACBOX_FREE_QUARANTINE`: a heap block freed by `XMemFreeDefault`
    /// was filled with 0xfeeefeee and held: attributes.
    HeapQuarantined,
}

/// A kind's name, ring and field names (empty: not written out) for the
/// address, the length and the three details.
struct Shape {
    name: &'static str,
    history: usize,
    labels: [&'static str; 5],
}

const fn shape(name: &'static str, history: usize, labels: [&'static str; 5]) -> Shape {
    Shape {
        name,
        history,
        labels,
    }
}

const VIRTUAL: usize = 0;
const HEAP: usize = 1;
const PHYSICAL: usize = 2;
const STORAGE: usize = 3;
const GPU: usize = 4;
const HISTORIES: usize = 5;

/// Ring names and sizes (powers of two).
const NAMES: [&str; HISTORIES] = ["virtual", "heap", "physical", "storage", "gpu"];
const CAPACITIES: [usize; HISTORIES] = [1 << 16, 1 << 16, 1 << 18, 1 << 16, 1 << 17];

/// By [`Kind`], in order.
#[rustfmt::skip]
const SHAPES: [Shape; 23] = [
    shape("virtual-allocated", VIRTUAL, ["address", "length", "type", "flags", "protect"]),
    shape("virtual-free-requested", VIRTUAL, ["address", "length", "type", "", ""]),
    shape("virtual-freed", VIRTUAL, ["address", "length", "type", "", ""]),
    shape("heap-allocated", HEAP, ["address", "length", "attributes", "", ""]),
    shape("heap-freed", HEAP, ["address", "length", "attributes", "", ""]),
    shape("physical-allocated", PHYSICAL, ["page", "length", "section", "offset", ""]),
    shape("physical-freed", PHYSICAL, ["page", "", "section", "offset", ""]),
    shape("physical-mapped", PHYSICAL, ["address", "length", "section", "offset", ""]),
    shape("physical-unmapping", PHYSICAL, ["address", "length", "section", "offset", "token"]),
    shape("physical-map-failed", PHYSICAL, ["address", "length", "section", "offset", "page"]),
    shape("storage-virtual-write", STORAGE, ["address", "length", "options", "file-offset", ""]),
    shape("storage-physical-write", STORAGE, ["", "length", "section", "offset", ""]),
    shape("storage-failed", STORAGE, ["destination", "length", "options", "hresult", ""]),
    shape("storage-status", STORAGE, ["address", "", "hresult", "", ""]),
    shape("gpu-completed", GPU, ["", "", "token", "serial", ""]),
    shape("gpu-wait-gave-up", GPU, ["", "", "token", "serial", "completed"]),
    shape("gpu-download", GPU, ["address", "length", "", "", ""]),
    shape("gpu-wrote", GPU, ["address", "length", "", "", ""]),
    shape("texture-back", GPU, ["address", "length", "owner", "", ""]),
    shape("owed-write", GPU, ["address", "length", "serial", "", ""]),
    shape("virtual-quarantined", VIRTUAL, ["address", "length", "held", "", ""]),
    shape("virtual-quarantine-released", VIRTUAL, ["address", "length", "", "", ""]),
    shape("heap-quarantined", HEAP, ["address", "length", "attributes", "", ""]),
];

impl Kind {
    fn shape(self) -> &'static Shape {
        &SHAPES[self as usize]
    }
}

/// Allocates the history if `MACBOX_MEMORY_TRACE` is `1`; call before the
/// title's threads start.
pub fn init() {
    if std::env::var("MACBOX_MEMORY_TRACE").is_ok_and(|value| value.trim() == "1") {
        TRACE.get_or_init(|| Trace::new(CAPACITIES));
    }
}

/// Whether events are being kept: for a caller whose event costs more than
/// the call to make.
pub fn on() -> bool {
    TRACE.get().is_some()
}

/// Keeps an event, if the history is on: no lock, no allocation, no wait.
/// `extra` are the kind's three details ([`Kind`]).
pub fn record(kind: Kind, address: usize, length: usize, extra: [u64; 3]) {
    if let Some(trace) = TRACE.get() {
        trace.record(kind, address, length, extra);
    }
}

/// Stops keeping events and gives the one snapshot there is, for the
/// crash report; None when the history is off or was taken already.
pub fn finish() -> Option<Snapshot<'static>> {
    TRACE.get()?.finish()
}

/// Number, kind, address, length, three details.
type Fields = [u64; 7];

/// One event, a cache line.
#[derive(Default)]
#[repr(align(64))]
struct Slot {
    /// Twice the position written last, plus 1 while a writer is in it.
    state: AtomicU64,
    fields: [AtomicU64; 7],
}

impl Slot {
    /// Writes the event at ring position `position`, unless a writer is in
    /// the slot or it holds a later position already (a writer that lapped
    /// this one): either way this event is lost, never torn.
    fn write(&self, position: u64, fields: Fields) {
        let previous = self.state.load(Ordering::Relaxed);
        if previous & 1 != 0 || previous / 2 >= position {
            return;
        }
        let committed = position * 2;
        if self
            .state
            .compare_exchange(
                previous,
                committed | 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return;
        }
        // A reader that sees any new field sees the busy state when it
        // checks again after reading them.
        fence(Ordering::Release);
        for (field, value) in self.fields.iter().zip(fields) {
            field.store(value, Ordering::Relaxed);
        }
        self.state.store(committed, Ordering::Release);
    }

    /// The event at `position`, if the slot holds it whole.
    fn read(&self, position: u64) -> Option<Fields> {
        let committed = position * 2;
        if self.state.load(Ordering::Acquire) != committed {
            return None;
        }
        let fields = std::array::from_fn(|i| self.fields[i].load(Ordering::Relaxed));
        fence(Ordering::Acquire);
        (self.state.load(Ordering::Relaxed) == committed).then_some(fields)
    }
}

struct History {
    slots: Box<[Slot]>,
    /// The last position given out (positions start at 1).
    next: AtomicU64,
}

impl History {
    fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two());
        // Zeroed by the allocator: the system gives the pages as they are
        // first written, not all at the start.
        let layout = std::alloc::Layout::array::<Slot>(capacity).expect("a ring's size");
        // SAFETY: a layout of non-zero size (a capacity is at least 1).
        let at = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Slot>();
        if at.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            // SAFETY: `capacity` slots allocated by the global allocator with
            // the layout a boxed slice of them has; a slot is atomics only,
            // for which zero is a value.
            slots: unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at, capacity)) },
            next: AtomicU64::new(0),
        }
    }

    fn slot(&self, position: u64) -> &Slot {
        &self.slots[(position as usize - 1) & (self.slots.len() - 1)]
    }

    /// The first position the ring can still hold, up to `end`.
    fn first(&self, end: u64) -> u64 {
        end.saturating_sub(self.slots.len() as u64) + 1
    }
}

struct Trace {
    histories: [History; HISTORIES],
    number: AtomicU64,
    finished: AtomicBool,
}

impl Trace {
    fn new(capacities: [usize; HISTORIES]) -> Self {
        Self {
            histories: capacities.map(History::new),
            number: AtomicU64::new(0),
            finished: AtomicBool::new(false),
        }
    }

    fn record(&self, kind: Kind, address: usize, length: usize, extra: [u64; 3]) {
        if self.finished.load(Ordering::Relaxed) {
            return;
        }
        let history = &self.histories[kind.shape().history];
        let position = history.next.fetch_add(1, Ordering::Relaxed) + 1;
        let number = self.number.fetch_add(1, Ordering::Relaxed) + 1;
        let [a, b, c] = extra;
        history.slot(position).write(
            position,
            [number, kind as u64, address as u64, length as u64, a, b, c],
        );
    }

    fn finish(&self) -> Option<Snapshot<'_>> {
        if self.finished.swap(true, Ordering::Relaxed) {
            return None;
        }
        Some(Snapshot {
            trace: self,
            ends: self
                .histories
                .each_ref()
                .map(|h| h.next.load(Ordering::Relaxed)),
        })
    }
}

/// The events kept when the history stopped, read without a lock.
pub struct Snapshot<'a> {
    trace: &'a Trace,
    ends: [u64; HISTORIES],
}

impl Snapshot<'_> {
    /// Writes the events oldest first, the rings merged by event number
    /// (give or take events recorded at the same moment on two threads),
    /// one line each: the number, the kind, then its fields in hex. Each
    /// ring keeps its own span of time; the last lines say how far back
    /// each reaches and how many events in it were lost (a writer was in
    /// the slot, or overtaken). Allocates nothing but what `out` does.
    pub fn write_to(&self, mut out: impl Write) -> io::Result<()> {
        let histories = &self.trace.histories;
        let mut next: [u64; HISTORIES] = std::array::from_fn(|h| histories[h].first(self.ends[h]));
        let mut heads: [Option<Fields>; HISTORIES] = [None; HISTORIES];
        let mut missing = [0u64; HISTORIES];
        let mut oldest = [0u64; HISTORIES];
        loop {
            for h in 0..HISTORIES {
                while heads[h].is_none() && next[h] <= self.ends[h] {
                    let position = next[h];
                    next[h] += 1;
                    heads[h] = histories[h].slot(position).read(position);
                    match heads[h] {
                        Some(fields) if oldest[h] == 0 => oldest[h] = fields[0],
                        Some(_) => {}
                        None => missing[h] += 1,
                    }
                }
            }
            let Some(h) = (0..HISTORIES)
                .filter_map(|h| Some((heads[h]?[0], h)))
                .min()
                .map(|(_, h)| h)
            else {
                break;
            };
            if let Some(fields) = heads[h].take() {
                write_event(&mut out, fields)?;
            }
        }
        for h in 0..HISTORIES {
            let end = self.ends[h];
            writeln!(
                out,
                "memory trace {}: {} events kept of {end}, from event {}, {} lost",
                NAMES[h],
                end + 1 - histories[h].first(end) - missing[h],
                oldest[h],
                missing[h],
            )?;
        }
        Ok(())
    }
}

fn write_event(out: &mut impl Write, fields: Fields) -> io::Result<()> {
    let [number, kind, values @ ..] = fields;
    let Some(shape) = SHAPES.get(kind as usize) else {
        return writeln!(out, "{number} kind-{kind}");
    };
    write!(out, "{number} {}", shape.name)?;
    for (label, value) in shape.labels.iter().zip(values) {
        if !label.is_empty() {
            write!(out, " {label}={value:#x}")?;
        }
    }
    writeln!(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(snapshot: &Snapshot<'_>) -> String {
        let mut out = Vec::new();
        snapshot.write_to(&mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    /// Storage writes and GPU work fill their own rings: the startup
    /// reservation stays, and the rings come out merged by event number.
    #[test]
    fn busy_rings_cannot_overwrite_startup_reservations() {
        let trace = Trace::new([2; HISTORIES]);
        trace.record(Kind::VirtualAllocated, 0x8, 0x10, [0x3000, 0, 4]);
        for address in [0x10, 0x20, 0x30] {
            trace.record(Kind::PhysicalMapped, address, 0x10, [0xab, 0x20000, 0]);
            trace.record(Kind::StorageVirtualWrite, address, 0x10, [0, 0x400, 0]);
        }
        trace.record(Kind::GpuCompleted, 0, 0, [9, 12, 0]);
        let snapshot = trace.finish().unwrap();
        trace.record(Kind::VirtualFreed, 0x8, 0x10, [0x8000, 0, 0]);
        assert!(trace.finish().is_none(), "one snapshot");
        assert_eq!(
            written(&snapshot),
            concat!(
                "1 virtual-allocated address=0x8 length=0x10 type=0x3000 flags=0x0 protect=0x4\n",
                "4 physical-mapped address=0x20 length=0x10 section=0xab offset=0x20000\n",
                "5 storage-virtual-write address=0x20 length=0x10 options=0x0 file-offset=0x400\n",
                "6 physical-mapped address=0x30 length=0x10 section=0xab offset=0x20000\n",
                "7 storage-virtual-write address=0x30 length=0x10 options=0x0 file-offset=0x400\n",
                "8 gpu-completed token=0x9 serial=0xc\n",
                "memory trace virtual: 1 events kept of 1, from event 1, 0 lost\n",
                "memory trace heap: 0 events kept of 0, from event 0, 0 lost\n",
                "memory trace physical: 2 events kept of 3, from event 4, 0 lost\n",
                "memory trace storage: 2 events kept of 3, from event 5, 0 lost\n",
                "memory trace gpu: 1 events kept of 1, from event 8, 0 lost\n",
            )
        );
    }

    /// A slot a writer is in reads as lost, and a writer that was lapped
    /// cannot put its older event over a newer one.
    #[test]
    fn busy_writers_cannot_block_a_snapshot_or_publish_an_old_event() {
        let slot = Slot::default();
        slot.state.store(3, Ordering::Relaxed);
        slot.write(2, [7; 7]);
        assert_eq!(slot.read(1), None);
        assert_eq!(slot.read(2), None);
        slot.state.store(2, Ordering::Relaxed);
        slot.write(2, [7; 7]);
        slot.write(1, [9; 7]);
        assert_eq!(slot.read(1), None);
        assert_eq!(slot.read(2), Some([7; 7]));
    }

    /// An event a writer had not finished is counted lost; the others
    /// still come out.
    #[test]
    fn a_slot_left_mid_write_is_counted_lost() {
        let trace = Trace::new([4; HISTORIES]);
        trace.record(Kind::HeapAllocated, 0x100, 0x40, [0, 0, 0]);
        trace.record(Kind::HeapFreed, 0x100, 0x40, [0, 0, 0]);
        // A writer that faulted inside the second slot.
        trace.histories[HEAP]
            .slot(2)
            .state
            .store(5, Ordering::Relaxed);
        let text = written(&trace.finish().unwrap());
        assert!(
            text.starts_with("1 heap-allocated address=0x100 length=0x40 attributes=0x0\n"),
            "{text}"
        );
        assert!(!text.contains("heap-freed"), "{text}");
        assert!(
            text.contains("memory trace heap: 1 events kept of 2, from event 1, 1 lost\n"),
            "{text}"
        );
    }

    /// Threads recording at once: every event comes out once, with nothing
    /// lost while the rings have room.
    #[test]
    fn concurrent_events_come_out_in_number_order() {
        let trace = Trace::new([1 << 12; HISTORIES]);
        std::thread::scope(|scope| {
            for thread in 0..4usize {
                let trace = &trace;
                scope.spawn(move || {
                    for i in 0..500 {
                        let kind = [Kind::PhysicalMapped, Kind::GpuWrote][i % 2];
                        trace.record(kind, thread << 32 | i, 0x10000, [0; 3]);
                    }
                });
            }
        });
        let text = written(&trace.finish().unwrap());
        let mut numbers: Vec<u64> = text
            .lines()
            .filter(|l| !l.starts_with("memory trace"))
            .map(|l| l.split(' ').next().unwrap().parse().unwrap())
            .collect();
        // Two threads can take positions and numbers in opposite orders:
        // the order is the numbers', give or take such a pair.
        numbers.sort_unstable();
        assert_eq!(numbers, (1..=2000).collect::<Vec<_>>());
        assert!(
            text.contains("memory trace physical: 1000 events kept of 1000, "),
            "{text}"
        );
    }

    /// Unset, nothing is kept and there is no snapshot: a record is one
    /// load.
    #[test]
    fn nothing_is_kept_until_init() {
        if std::env::var("MACBOX_MEMORY_TRACE").is_ok_and(|v| v.trim() == "1") {
            return;
        }
        record(Kind::VirtualAllocated, 0x1000, 0x1000, [0; 3]);
        assert!(!on());
        assert!(finish().is_none());
    }

    #[test]
    fn every_kind_has_its_shape() {
        assert_eq!(Kind::HeapQuarantined as usize + 1, SHAPES.len());
        assert_eq!(Kind::VirtualQuarantined.shape().name, "virtual-quarantined");
        assert_eq!(Kind::PhysicalUnmapping.shape().name, "physical-unmapping");
        assert_eq!(size_of::<Slot>(), 64);
        assert!(CAPACITIES.iter().all(|c| c.is_power_of_two()));
    }
}
