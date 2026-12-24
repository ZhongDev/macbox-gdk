//! mac: how often a program may read, at one GPU address, what another may
//! have written at another address of the same memory just before
//! (`MACBOX_METAL_STATS=2` and up; only counted). Of these reads only the
//! arguments of indirect calls are put right, by [`Order`], at any level; the
//! count does not know of its waits.
//!
//! A range of title memory over two wraps gets a Metal buffer of its own (a
//! span, `super::memory`), beside the wraps', so its memory has two GPU
//! addresses. The GPU's caches go by address: what is written at one is not
//! seen at the other by work after a barrier, a fence or in another command
//! buffer, until the write's work is done or its lines have left the caches
//! (`tools/macos/tests/two-addresses.sh`).
//!
//! While a list records, each program's views of buffers, root views and
//! indirect arguments are noted with their GPU addresses ([`Notes`]), and at
//! submission, in the order the GPU runs them, each is looked up among the
//! writes in memory a span covers whose work is not known to be done
//! ([`Book`]). One counts if it lies over such a write, at another address,
//! with a barrier in between (without one the title does not ask to see it).
//! What several draws read between two barriers counts once. Looking takes a
//! recording thread about 1 us a draw, so only lists recorded in two frames
//! of 32 are looked at ([`looking`]), and the counts are for one such frame.
//!
//! What the count says: these reads could have found old data. Too many,
//! because a program may leave a view it could write through alone, or write
//! another part of it, or enough else may have gone through the caches since;
//! a view it may write counts as read too. A root view has no length, so its
//! buffer's end stands in, and what meets only that way is given apart.
//! Too few, because these are not seen:
//! - what programs reach through the page table or by an index of their own
//!   into the heap (their runs are counted, while such a write is pending);
//! - index and vertex buffers, and what copies and our own passes touch;
//! - a write through a wrap in memory that gets its first span only later;
//! - what the frame before the two wrote;
//! - a slot of a table written again between two draws of the same stretch,
//!   and addresses that moved between recording and submission.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use super::memory::OwnSpans;
use crate::parts::ShortHash;

/// Whether they are counted.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_STATS").is_ok_and(|v| v.trim().parse::<u32>().is_ok_and(|level| level >= 2)))
}

/// Whether what is recorded now is noted (always in tests, which have no
/// frames).
pub(crate) fn looking() -> bool {
    on() && (cfg!(test) || crate::frame::current() % 32 < 2)
}

#[cfg(test)]
thread_local! {
    /// What this thread records and submits is counted, whatever the switch
    /// says.
    pub(crate) static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How a program names memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    Root,
    View,
    Indirect,
    /// Not seen: through the page table, or by an index into the heap.
    Table,
    Heap,
}

/// A program's name (its hash), copied: a pipeline may go while what it did
/// is still looked at, and its shader with it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Name([u8; 16]);

impl Name {
    pub(crate) fn of(name: &str) -> Name {
        let mut bytes = [0; 16];
        let len = name.len().min(16);
        bytes[..len].copy_from_slice(&name.as_bytes()[..len]);
        Name(bytes)
    }

    /// For [`Notes::new_read`].
    pub(crate) fn key(self) -> u64 {
        u128::from_le_bytes(self.0) as u64
    }
}

impl std::fmt::Debug for Name {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(String::from_utf8_lossy(&self.0).trim_end_matches('\0'))
    }
}

/// What a program may read (and, `writes`, write).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Access {
    start: u64,
    end: u64,
    /// GPU address less title address: which buffer it goes through.
    delta: u64,
    by: By,
    writes: bool,
    /// Its length is the view's own, not a guess.
    sure: bool,
    /// The barriers recorded before it in its segment.
    step: u32,
    program: Name,
}

/// A segment's, in order.
#[derive(Default)]
pub(crate) struct Log {
    accesses: Vec<Access>,
    /// More than [`LOG`] of them.
    lost: u64,
}

/// The most kept of a segment (200 KiB).
const LOG: usize = 4096;
/// The most writes looked through.
const BOOK: usize = 512;
const SEEN: usize = 1024;

/// What a list notes while it records.
pub(crate) struct Notes {
    log: Log,
    /// Reads noted since the last barrier, by a hash: draws one after the
    /// other mostly read the same, and only a barrier can make one count.
    seen: Box<[u64; SEEN]>,
    /// Barriers recorded in the segment, and turns of `seen`.
    step: u32,
    turn: u64,
}

impl Default for Notes {
    fn default() -> Notes {
        Notes { log: Log::default(), seen: Box::new([0; SEEN]), step: 0, turn: 1 }
    }
}

impl Notes {
    /// `step` barriers are recorded in this segment by now.
    pub(crate) fn at(&mut self, step: u32) {
        if self.step != step {
            self.step = step;
            self.turn += 1;
        }
    }

    /// Whether the read `key` names is new since the last barrier.
    pub(crate) fn new_read(&mut self, key: u64) -> bool {
        let mark = (key ^ self.turn.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xff51_afd7_ed55_8ccd) | 1;
        let slot = &mut self.seen[(mark >> 54) as usize];
        std::mem::replace(slot, mark) != mark
    }

    /// Program `program` may touch the `len` bytes at `va`, `gpu` on the GPU.
    pub(crate) fn touch(&mut self, by: By, (va, len, gpu): (u64, u64, u64), writes: bool, sure: bool, program: Name) {
        if len == 0 || gpu == 0 {
            return;
        }
        let access = Access { start: va, end: va.saturating_add(len), delta: gpu.wrapping_sub(va), by, writes, sure, step: self.step, program };
        self.push(access);
    }

    /// `program` finds memory as `by` says, where it is not seen.
    pub(crate) fn unseen(&mut self, by: By, program: Name) {
        self.push(Access { start: 0, end: 0, delta: 0, by, writes: false, sure: false, step: self.step, program });
    }

    fn push(&mut self, access: Access) {
        if self.log.accesses.len() < LOG {
            self.log.accesses.push(access);
        } else {
            self.log.lost += 1;
        }
    }

    /// The segment is closed.
    pub(crate) fn take(&mut self) -> Log {
        self.step = 0;
        self.turn += 1;
        std::mem::take(&mut self.log)
    }
}

/// A write whose work may still be under way.
struct Write {
    access: Access,
    /// Its submission (`super::queue::pending_token`), [`UNSENT`] until then.
    token: u64,
    segment: u64,
}
const UNSENT: u64 = u64::MAX;

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    /// Frames looked at.
    frames: u64,
    writes: u64,
    /// By root view, descriptor and indirect arguments: both lengths known,
    /// or not.
    met: [[u64; 2]; 3],
    /// Runs of programs that read through the page table and by an index
    /// into the heap while a write was pending.
    unseen: [u64; 2],
    /// Not kept: a segment's accesses past [`LOG`], writes past [`BOOK`].
    lost: [u64; 2],
}

/// The writes whose work is not known to be done.
struct Book {
    writes: Vec<Write>,
    segment: u64,
    /// The last frame looked at.
    frame: u64,
    counts: Counts,
    /// Pairs of programs said, with how the second reads.
    said: Vec<(Name, Name, By)>,
}

impl Book {
    const fn new() -> Book {
        Book {
            writes: Vec::new(),
            segment: 0,
            frame: u64::MAX,
            counts: Counts { frames: 0, writes: 0, met: [[0; 2]; 3], unseen: [0; 2], lost: [0; 2] },
            said: Vec::new(),
        }
    }

    /// A segment's accesses, `doubled` telling memory that has two addresses.
    fn look(&mut self, log: &Log, doubled: &dyn Fn(u64, u64) -> bool) {
        self.segment += 1;
        self.counts.lost[0] += log.lost;
        for a in &log.accesses {
            let before = |w: &&Write| w.segment != self.segment || w.access.step < a.step;
            if let By::Table | By::Heap = a.by {
                self.counts.unseen[usize::from(a.by == By::Heap)] += u64::from(self.writes.iter().any(|w| before(&w)));
                continue;
            }
            let met = self
                .writes
                .iter()
                .filter(before)
                .filter(|w| w.access.start < a.end && a.start < w.access.end && w.access.delta != a.delta)
                .max_by_key(|w| w.access.sure);
            if let Some(w) = met {
                let sure = a.sure && w.access.sure;
                self.counts.met[a.by as usize][usize::from(!sure)] += 1;
                let pair = (w.access.program, a.program, a.by);
                if self.said.len() < 16 && !self.said.contains(&pair) {
                    self.said.push(pair);
                    tracing::info!(
                        writer = ?pair.0,
                        reader = ?pair.1,
                        by = ?a.by,
                        at = format_args!("{:#x}", a.start.max(w.access.start)),
                        bytes = a.end.min(w.access.end) - a.start.max(w.access.start),
                        sure,
                        "metal: memory a program may write is read at another GPU address before that work is done"
                    );
                }
            }
            if !a.writes || !doubled(a.start, a.end - a.start) {
                continue;
            }
            self.counts.writes += 1;
            let same = |w: &Write| (w.access.start, w.access.end, w.access.delta) == (a.start, a.end, a.delta);
            match self.writes.iter().position(same) {
                // Its place in the order stays the first one's: what follows
                // that one behind a barrier may run beside this one.
                Some(i) => (self.writes[i].token, self.writes[i].access.program) = (UNSENT, a.program),
                None if self.writes.len() < BOOK => self.writes.push(Write { access: *a, token: UNSENT, segment: self.segment }),
                None => self.counts.lost[1] += 1,
            }
        }
    }

    /// What was looked at since the last call is submitted under `token`.
    fn sent(&mut self, token: u64) {
        self.writes.iter_mut().filter(|w| w.token == UNSENT).for_each(|w| w.token = token);
    }

    /// Lets go of the writes whose work is done.
    fn done(&mut self, done: &dyn Fn(u64) -> bool) {
        self.writes.retain(|w| !done(w.token));
    }
}

/// A buffer a program may write, by its GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Written {
    pub(crate) gpu: u64,
    pub(crate) len: u64,
    /// The barriers recorded before it in its segment.
    pub(crate) step: u32,
}

/// What an indirect call reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Arguments {
    pub(crate) va: u64,
    pub(crate) len: u64,
    /// The word of its stream that names the buffer they are read in.
    pub(crate) buffer: usize,
    pub(crate) step: u32,
    /// The word a wait for them goes before.
    pub(crate) at: usize,
}

/// A segment and the barriers before a place in it.
type When = (u64, u32);

/// Writes of one range whose work is not known to be done.
struct Late {
    /// In title addresses for one through a span, else GPU addresses.
    start: u64,
    end: u64,
    /// The span's.
    handle: super::Handle,
    first: When,
    last: When,
    token: u64,
}

/// By GPU address and length.
type Lates = HashMap<(u64, u64), Late, ShortHash>;

/// Finds the indirect calls whose arguments unfinished work may have written
/// at another GPU address: a culling program's list over two pages goes
/// through a span while its thread group count, in one page, is read through
/// the wrap, so whether far scenery was drawn hung on where the list lay.
/// Each such call gets a wait for all work before it, on the GPU
/// (`Stream::BARRIER_ADDRESSES_WORD`), which costs 0.05 to 0.15 ms.
///
/// shortcut: a view counts as written whole, so calls that each may write
/// the next one's arguments each wait; if `waits=` in the statistics gets
/// high, see what is really written. Not ordered: other reads at another
/// address (views, root views, vertices), writes by root views, copies,
/// clears or an index into the heap, and a list run again after its memory
/// moved; order them too if a fault is traced to one.
#[derive(Default)]
pub(crate) struct Order {
    spans: OwnSpans,
    through_spans: Lates,
    through_wraps: Lates,
    segment: u64,
}

pub(crate) static ORDER: LazyLock<Mutex<Order>> = LazyLock::new(Mutex::default);

impl Order {
    /// Before the segments of a submission: lets go of the writes whose work
    /// is done.
    pub(crate) fn begin(&mut self, done: impl Fn(u64) -> bool) {
        self.spans.refresh();
        let mut last = (UNSENT, false);
        for lates in [&mut self.through_spans, &mut self.through_wraps] {
            lates.retain(|_, w| {
                if w.token != last.0 {
                    last = (w.token, done(w.token));
                }
                !last.1
            });
        }
    }

    /// A segment goes to the GPU next, as `words`: before which of them it
    /// has to wait, in order.
    pub(crate) fn waits(&mut self, stream: &super::Stream, words: &[u64]) -> Vec<usize> {
        self.segment += 1;
        for w in &stream.written {
            let after = self.spans.spans.partition_point(|s| s.gpu <= w.gpu);
            let span = after.checked_sub(1).map(|i| &self.spans.spans[i]).filter(|s| w.gpu < s.gpu + s.len);
            let (lates, start, handle) = match span {
                Some(s) => (&mut self.through_spans, s.va + (w.gpu - s.gpu), s.handle),
                None => (&mut self.through_wraps, w.gpu, 0),
            };
            let when = (self.segment, w.step);
            let new = Late { start, end: start + w.len, handle, first: when, last: when, token: UNSENT };
            let late = lates.entry((w.gpu, w.len)).or_insert(new);
            (late.last, late.token) = (when, UNSENT);
        }
        let mut waits = Vec::new();
        for a in &stream.arguments {
            let (now, buffer) = ((self.segment, a.step), words[a.buffer]);
            let over = |w: &Late, start: u64, len: u64| w.first < now && w.start < start + len && start < w.end;
            let old = self.through_spans.values().any(|w| w.handle != buffer && over(w, a.va, a.len))
                || self.spans.handles.contains(&buffer)
                    && super::memory::wrap_pieces(a.va, a.len)
                        .iter()
                        .any(|&(gpu, len)| self.through_wraps.values().any(|w| over(w, gpu, len)));
            if old {
                waits.push(a.at);
                for lates in [&mut self.through_spans, &mut self.through_wraps] {
                    lates.retain(|_, w| {
                        w.first = w.first.max(now);
                        w.last >= now
                    });
                }
            }
        }
        waits
    }

    /// What was looked at since the last call is submitted under `token`.
    pub(crate) fn sent(&mut self, token: u64) {
        let lates = self.through_spans.values_mut().chain(self.through_wraps.values_mut());
        lates.filter(|w| w.token == UNSENT).for_each(|w| w.token = token);
    }
}

/// Appends `words` to `to`, with a wait before each word `waits` names.
pub(crate) fn append(to: &mut Vec<u64>, words: &[u64], waits: &[usize]) {
    let mut from = 0;
    for &at in waits {
        to.extend_from_slice(&words[from..at]);
        to.push(super::Stream::BARRIER_ADDRESSES_WORD);
        from = at;
    }
    to.extend_from_slice(&words[from..]);
}

static NOW: Mutex<Book> = Mutex::new(Book::new());

/// `logs`' segments go to the GPU next, in order, under a submission
/// [`sent`] names.
pub(crate) fn submitting<'a>(logs: impl Iterator<Item = &'a Log>) {
    let mut book = NOW.lock().unwrap_or_else(|e| e.into_inner());
    if looking() && book.frame != crate::frame::current() {
        book.frame = crate::frame::current();
        book.counts.frames += 1;
    }
    if !book.writes.is_empty() {
        super::queue::advance_finished_tokens();
        book.done(&super::queue::token_finished);
    }
    for log in logs {
        book.look(log, &super::memory::doubled_in);
    }
}

pub(crate) fn sent(token: u64) {
    NOW.lock().unwrap_or_else(|e| e.into_inner()).sent(token);
}

/// Runs of programs that may write through the page table, and by an index
/// into the heap: where, is not known.
static UNSEEN_WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn unseen_write(by: By) {
    UNSEEN_WRITES[usize::from(by == By::Heap)].fetch_add(1, Ordering::Relaxed);
}

/// The counts since the last call, for a frame looked at.
pub(crate) fn take_line() -> String {
    let c = std::mem::take(&mut NOW.lock().unwrap_or_else(|e| e.into_inner()).counts);
    line(&c, UNSEEN_WRITES.each_ref().map(|n| n.swap(0, Ordering::Relaxed)))
}

fn line(c: &Counts, unseen_writes: [u64; 2]) -> String {
    let a = |n: u64| n as f64 / c.frames.max(1) as f64;
    let [root, view, indirect] = c.met.map(|[sure, may]| format!("{:.1}+{:.1}", a(sure), a(may)));
    format!(
        "two_addresses/frame: looked_at={} writes={:.1} read_elsewhere(sure+maybe)[root={root} view={view} indirect={indirect}] \
         unseen_readers[table={:.1} heap={:.1}] unseen_writers[table={:.1} heap={:.1}] lost={}+{}",
        c.frames,
        a(c.writes),
        a(c.unseen[0]),
        a(c.unseen[1]),
        a(unseen_writes[0]),
        a(unseen_writes[1]),
        c.lost[0],
        c.lost[1],
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What a list's closed segments would count if they were submitted now,
    /// alone: by root view, descriptor and indirect arguments, sure and not,
    /// then the writes and the unseen readers.
    #[cfg(macbox_dxc_metal)]
    pub(crate) fn counted(logs: &[&Log]) -> ([[u64; 2]; 3], u64, [u64; 2]) {
        let mut book = Book::new();
        logs.iter().for_each(|log| book.look(log, &super::super::memory::doubled_in));
        (book.counts.met, book.counts.writes, book.counts.unseen)
    }

    const WRAP: u64 = 0x1_0000_0000;
    const SPAN: u64 = 0x2_0000_0000;
    const AT: u64 = 0x50_0000;

    fn log(f: impl FnOnce(&mut Notes)) -> Log {
        let mut n = Notes::default();
        f(&mut n);
        n.take()
    }

    /// A made-up case counts: a write through a span, a barrier, reads at
    /// the wrap's address, by each way to name memory.
    #[test]
    fn a_read_elsewhere_after_a_barrier_counts() {
        let log = log(|n| {
            n.touch(By::View, (AT, 256, AT + SPAN), true, true, Name::of("writer"));
            n.touch(By::View, (AT, 256, AT + WRAP), false, true, Name::of("reader"));
            n.unseen(By::Table, Name::of("walker"));
            n.at(1);
            n.touch(By::View, (AT + 252, 64, AT + 252 + WRAP), false, true, Name::of("reader"));
            n.touch(By::Root, (AT - 64, 1 << 20, AT - 64 + WRAP), false, false, Name::of("reader"));
            n.touch(By::Indirect, (AT + 16, 12, AT + 16 + WRAP), false, true, Name::of("reader"));
            n.unseen(By::Table, Name::of("walker"));
            n.unseen(By::Heap, Name::of("walker"));
        });
        let mut book = Book::new();
        book.look(&log, &|_, _| true);
        assert_eq!(book.counts, Counts { writes: 1, met: [[0, 1], [1, 0], [1, 0]], unseen: [1, 1], ..Default::default() });
        // Run again before the first run is done, what stood before the
        // barrier meets the first run's write too.
        book.sent(7);
        book.look(&log, &|_, _| true);
        assert_eq!(book.counts, Counts { writes: 2, met: [[0, 2], [3, 0], [2, 0]], unseen: [3, 2], ..Default::default() });
        assert_eq!(book.said.len(), 3, "each pair is said once");
        book.counts.frames = 2;
        assert_eq!(
            line(&book.counts, [4, 0]),
            "two_addresses/frame: looked_at=2 writes=1.0 read_elsewhere(sure+maybe)[root=0.0+1.0 view=1.5+0.0 indirect=1.0+0.0] \
             unseen_readers[table=1.5 heap=1.0] unseen_writers[table=2.0 heap=0.0] lost=0+0"
        );
    }

    /// A draw's wait stands before its pass, so it leaves what the pass
    /// itself writes to be waited for later; a dispatch's own write after its
    /// arguments were read is waited for by the next.
    #[test]
    fn a_wait_covers_only_what_is_written_before_it() {
        use crate::metal::memory::OwnSpan;
        use crate::metal::stream::{Indirect, Stream};
        let (span, wrap) = (7, 8);
        let mut order = Order::default();
        order.spans.spans = vec![OwnSpan { gpu: SPAN, len: 1 << 20, va: AT, handle: span }];
        let write = |s: &mut Stream, at: u64| s.written.push(Written { gpu: SPAN + at, len: 64, step: s.barriers });
        let read = |s: &mut Stream, what: Indirect<'_>, at: u64| {
            s.indirect(what, (wrap, at), 12, 1, None, 1);
            s.reads_arguments(1, AT + at, 12);
        };
        let dispatch = || Indirect::Dispatch { pipeline: 1, threads: [1; 3], heaps: (0, 0), arguments: &[] };
        let mut s = Stream::default();
        write(&mut s, 0);
        s.barrier();
        let pass = s.words().len();
        s.pass(&[], None, None, (1, 1), 1, 1);
        write(&mut s, 256);
        s.barrier_no_indirect();
        read(&mut s, Indirect::Draw { primitive: 3 }, 0);
        s.end_pass();
        s.barrier();
        let first = s.words().len();
        read(&mut s, dispatch(), 256);
        write(&mut s, 0);
        read(&mut s, dispatch(), 0);
        s.barrier();
        let second = s.words().len();
        read(&mut s, dispatch(), 0);
        let words = s.words().to_vec();
        assert_eq!(order.waits(&s, &words), [pass, first, second]);
        // The next segment, with the last write still under way, then done.
        let mut next = Stream::default();
        write(&mut next, 512);
        next.barrier();
        read(&mut next, dispatch(), 0);
        let words = next.words().to_vec();
        assert_eq!(order.waits(&next, &words), [], "waited for in the segment before");
        order.sent(5);
        order.begin(|token| token == 5);
        assert!(order.through_spans.is_empty());
    }

    /// Clean ones do not: the same address, memory beside it, memory with
    /// one address only, no barrier, and a write whose work is done.
    #[test]
    fn a_clean_order_counts_nothing() {
        let write = |n: &mut Notes| {
            n.touch(By::View, (AT, 256, AT + SPAN), true, true, Name::of("writer"));
            n.at(1);
        };
        let read = |n: &mut Notes, va: u64, to: u64| n.touch(By::View, (va, 64, va + to), false, true, Name::of("reader"));
        let met = |log: &Log, doubled: bool| {
            let mut book = Book::new();
            book.look(log, &|_, _| doubled);
            book.counts.met
        };
        let none = [[0; 2]; 3];
        let same = log(|n| {
            write(n);
            read(n, AT, SPAN);
            read(n, AT + 256, WRAP);
            read(n, AT - 64, WRAP);
        });
        assert_eq!(met(&same, true), none);
        let other = log(|n| {
            write(n);
            read(n, AT, WRAP);
        });
        assert_eq!(met(&other, true)[1], [1, 0]);
        assert_eq!(met(&other, false), none, "no span is over it");
        let at_once = log(|n| {
            n.touch(By::View, (AT, 256, AT + SPAN), true, true, Name::of("writer"));
            read(n, AT, WRAP);
        });
        assert_eq!(met(&at_once, true), none);

        let (first, second) = (log(write), log(|n| read(n, AT, WRAP)));
        let mut book = Book::new();
        book.look(&first, &|_, _| true);
        book.sent(7);
        book.done(&|token| token <= 6);
        book.look(&second, &|_, _| true);
        assert_eq!(book.counts.met[1], [1, 0], "in a later command buffer");
        book.done(&|token| token <= 7);
        book.look(&second, &|_, _| true);
        assert_eq!(book.counts.met[1], [1, 0], "once its work is done");
        assert!(book.writes.is_empty());
    }

    /// A name is kept after its pipeline and shader are gone: nothing said
    /// is said again, or read from memory that is another's by then.
    #[test]
    fn a_reported_pair_outlives_its_programs() {
        let mut book = Book::new();
        for _ in 0..2 {
            let shader = String::from("0123456789abcdef");
            let log = log(|n| {
                n.touch(By::View, (AT, 256, AT + SPAN), true, true, Name::of(&shader));
                n.at(1);
                n.touch(By::View, (AT, 256, AT + WRAP), false, true, Name::of("reader"));
            });
            drop(shader);
            book.look(&log, &|_, _| true);
        }
        assert_eq!(format!("{:?}", book.said), "[(0123456789abcdef, reader, View)]");
    }

    /// Reads are noted once between two barriers, and no more is kept than
    /// there is room for.
    #[test]
    fn what_is_kept_is_bounded() {
        let mut n = Notes::default();
        assert!(n.new_read(0x1234) && !n.new_read(0x1234) && n.new_read(0x1235));
        n.at(1);
        assert!(n.new_read(0x1234) && !n.new_read(0x1234));
        n.take();
        assert!(n.new_read(0x1234), "in the next segment");

        let many = log(|n| (0..LOG as u64 + 5).for_each(|i| n.touch(By::View, (AT + i * 256, 256, AT + SPAN), true, true, Name::of("writer"))));
        assert_eq!((many.accesses.len(), many.lost), (LOG, 5));
        let mut book = Book::new();
        book.look(&many, &|_, _| true);
        assert_eq!((book.writes.len(), book.counts.lost), (BOOK, [5, (LOG - BOOK) as u64]));
    }
}
