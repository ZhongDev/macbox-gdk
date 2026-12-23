//! What threads that record at once share, in parts, so that they do not
//! pass the same few words from core to core with every call.
//!
//! `MACBOX_SPLIT_LOCKS=0` (`crate::mac_switches::split_locks`) puts every
//! thread and every key in the first part, and who changes something takes
//! that part alone: one lock for all, as before.

use std::cell::{Cell, UnsafeCell};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};
use std::time::{Duration, Instant};

/// Alone on its cache line (128 bytes on Apple's processors).
#[repr(align(128))]
pub(crate) struct Apart<T>(pub(crate) T);

/// A hash for keys that are addresses, handles or numbers of ours: one
/// multiplication, folded so that the low bits, which a map picks its place
/// by, depend on all of the key. Nobody chooses the keys, so the standard
/// hash's protection against chosen ones buys nothing.
#[derive(Default)]
pub(crate) struct Short(u64);

pub(crate) type ShortHash = BuildHasherDefault<Short>;

impl Hasher for Short {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = mixed(self.0 ^ n);
    }
}

fn mixed(n: u64) -> u64 {
    let h = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ h >> 32
}

/// Which of `parts` parts (a power of two) `key` is in.
pub(crate) fn of_key(key: u64, parts: usize) -> usize {
    debug_assert!(parts.is_power_of_two());
    if crate::mac_switches::split_locks() {
        part_of(key, parts)
    } else {
        0
    }
}

/// By bits a map in the part does not go by: it takes the lowest, which hold
/// bits 32 and up again, and the highest seven.
fn part_of(key: u64, parts: usize) -> usize {
    (mixed(key) >> 48) as usize & (parts - 1)
}

/// Parts of a [`PartLock`]: as many threads as this have one each.
const PARTS: usize = 32;

/// A lock for what many threads read at every call and few ever change. It
/// is a lock for each part: who reads shares its thread's part, who changes
/// the value holds them all.
///
/// Without the switch the first part is all there is, and no gate.
///
/// Who wants it alone closes the gate first, so that it waits for those who
/// read now and not for each part's next reader too: without that an
/// unmapping while eight threads copied views waited four times as long as
/// for one lock, and with it no longer.
///
/// What holds of one [`RwLock`] holds here. A thread that has it must not ask
/// for it again, not even to read: someone may wait for it alone in between,
/// and then both wait for ever. Debug builds, and so the tests, refuse it.
/// Threads that share a part, for want of more, only pay as they did with one
/// lock. A panic while it is held lets go of it, and the next one goes on.
pub(crate) struct PartLock<T> {
    /// Whether the gate is closed, and what those who come to it meanwhile
    /// wait for. Only the parts keep readers and writers apart: who has just
    /// seen it open may go in.
    gate: Apart<(AtomicBool, RwLock<()>)>,
    parts: [Apart<RwLock<()>>; PARTS],
    value: UnsafeCell<T>,
}

// SAFETY: as for `RwLock`. The value is read only while a part is held shared
// and changed only while all that readers use are held alone: without the
// switch the first, as `part` gives nobody another then.
unsafe impl<T: Send + Sync> Sync for PartLock<T> {}

/// A [`PartLock`] held shared.
pub(crate) struct Shared<'a, T> {
    lock: &'a PartLock<T>,
    _part: RwLockReadGuard<'a, ()>,
    _once: Once,
}

/// A [`PartLock`] held alone.
pub(crate) struct Alone<'a, T> {
    lock: &'a PartLock<T>,
    // Let go of in this order.
    _first: RwLockWriteGuard<'a, ()>,
    /// The other parts and the gate, with the switch.
    _others: Option<(
        [RwLockWriteGuard<'a, ()>; PARTS - 1],
        Open<'a>,
        RwLockWriteGuard<'a, ()>,
    )>,
    _once: Once,
}

/// Opens the gate.
struct Open<'a>(&'a AtomicBool);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.store(false, Relaxed);
    }
}

impl<T> PartLock<T> {
    pub(crate) const fn new(value: T) -> Self {
        Self {
            gate: Apart((AtomicBool::new(false), RwLock::new(()))),
            parts: [const { Apart(RwLock::new(())) }; PARTS],
            value: UnsafeCell::new(value),
        }
    }

    pub(crate) fn read(&self) -> Shared<'_, T> {
        let _once = Once::enter(self);
        let (closed, gate) = &self.gate.0;
        if closed.load(Relaxed) {
            drop(gate.read().unwrap_or_else(|e| e.into_inner()));
        }
        let _part = self.parts[part()]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner());
        Shared {
            lock: self,
            _part,
            _once,
        }
    }

    /// [`PartLock::read`] if nobody has it alone or waits to.
    pub(crate) fn try_read(&self) -> Option<Shared<'_, T>> {
        if self.gate.0.0.load(Relaxed) {
            return None;
        }
        let _part = match self.parts[part()].0.try_read() {
            Ok(part) => part,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some(Shared {
            lock: self,
            _part,
            _once: Once::enter(self),
        })
    }

    pub(crate) fn write(&self) -> Alone<'_, T> {
        let _once = Once::enter(self);
        if !crate::mac_switches::split_locks() {
            // Read once, so every reader there is or will be is in this part.
            let _first = self.parts[0].0.write().unwrap_or_else(|e| e.into_inner());
            return Alone {
                lock: self,
                _first,
                _others: None,
                _once,
            };
        }
        let (closed, gate) = &self.gate.0;
        // One at a time from here.
        let gate = gate.write().unwrap_or_else(|e| e.into_inner());
        closed.store(true, Relaxed);
        let open = Open(closed);
        let mut patience = Patience::default();
        let _first = patience.alone(&self.parts[0].0);
        let others = std::array::from_fn(|i| patience.alone(&self.parts[i + 1].0));
        Alone {
            lock: self,
            _first,
            _others: Some((others, open, gate)),
            _once,
        }
    }
}

impl<T> Deref for Shared<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: our part is held shared, so nobody has them all alone.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> Deref for Alone<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: we hold every part that readers use alone.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> DerefMut for Alone<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: we hold every part that readers use alone.
        unsafe { &mut *self.lock.value.get() }
    }
}

/// How long one [`PartLock::write`] has tried again instead of sleeping. Who
/// reads is mostly done within a microsecond or two, and a thread that sleeps
/// needs six or more to wake, which it would pay at each part.
#[derive(Default)]
struct Patience(Option<Instant>);

impl Patience {
    /// In all, not for each part: a reader may have its part for longer (a
    /// submission does) or have lost its core.
    const MOST: Duration = Duration::from_micros(20);

    fn alone<'a>(&mut self, part: &'a RwLock<()>) -> RwLockWriteGuard<'a, ()> {
        loop {
            match part.try_write() {
                Ok(part) => return part,
                Err(TryLockError::Poisoned(e)) => return e.into_inner(),
                Err(TryLockError::WouldBlock) => {}
            }
            if self.0.get_or_insert_with(Instant::now).elapsed() > Self::MOST {
                return part.write().unwrap_or_else(|e| e.into_inner());
            }
            // Not at every moment: a try takes the reader's cache line from it.
            (0..32).for_each(|_| std::hint::spin_loop());
        }
    }
}

/// Refuses, in debug builds, a [`PartLock`] to a thread that has it.
struct Once(#[cfg(debug_assertions)] usize);

#[cfg(debug_assertions)]
thread_local! {
    /// The locks this thread has.
    static HELD: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Once {
    #[cfg(debug_assertions)]
    fn enter<T>(lock: &PartLock<T>) -> Self {
        let at = std::ptr::from_ref(lock) as usize;
        HELD.with_borrow_mut(|held| {
            assert!(
                !held.contains(&at),
                "a lock in parts taken again by a thread that has it"
            );
            held.push(at);
        });
        Self(at)
    }

    #[cfg(not(debug_assertions))]
    fn enter<T>(_: &PartLock<T>) -> Self {
        Self()
    }
}

#[cfg(debug_assertions)]
impl Drop for Once {
    fn drop(&mut self) {
        HELD.with_borrow_mut(|held| held.retain(|&at| at != self.0));
    }
}

/// `N` counts that threads add to at every call, each in its own part.
pub(crate) struct Counts<const N: usize>([Apart<[AtomicU64; N]>; PARTS]);

impl<const N: usize> Counts<N> {
    pub(crate) const fn new() -> Self {
        Self([const { Apart([const { AtomicU64::new(0) }; N]) }; PARTS])
    }

    pub(crate) fn add(&self, which: usize, n: u64) {
        self.0[part()].0[which].fetch_add(n, Relaxed);
    }

    /// What was added since the last call.
    pub(crate) fn take(&self) -> [u64; N] {
        std::array::from_fn(|which| self.0.iter().map(|p| p.0[which].swap(0, Relaxed)).sum())
    }
}

/// How many threads have each part.
struct Seats(Mutex<[u32; PARTS]>);

static SEATS: Seats = Seats(Mutex::new([0; PARTS]));

/// A part a thread has until it ends.
struct Seat<'a>(&'a Seats, usize);

impl Seats {
    /// The first part of those the fewest threads have.
    fn take(&self) -> Seat<'_> {
        let mut taken = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let part = (0..PARTS).min_by_key(|&part| taken[part]).unwrap_or(0);
        taken[part] += 1;
        Seat(self, part)
    }
}

impl Drop for Seat<'_> {
    fn drop(&mut self) {
        self.0.0.lock().unwrap_or_else(|e| e.into_inner())[self.1] -= 1;
    }
}

thread_local! {
    /// The calling thread's part, `PARTS` before it has one. Apart from what
    /// gives it back, so that asking for it costs one read, and works while
    /// the thread ends: by then it may be another's too, which does no harm.
    static PART: Cell<usize> = const { Cell::new(PARTS) };
    static SEAT: Cell<Option<Seat<'static>>> = const { Cell::new(None) };
}

fn part() -> usize {
    let part = PART.get();
    if part < PARTS { part } else { first_part() }
}

#[cold]
fn first_part() -> usize {
    let mut part = 0;
    if crate::mac_switches::split_locks() {
        let seat = SEATS.take();
        part = seat.1;
        // Given back at once if the thread is ending already.
        let _ = SEAT.try_with(|s| s.set(Some(seat)));
    }
    PART.set(part);
    part
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    /// Handles lie at even distances. They must fill the parts evenly, and
    /// those of one part must not all want one place in its map.
    #[test]
    fn handles_at_even_distances_spread_over_the_parts_and_in_them() {
        for step in [1u64, 0x10, 0x40, 0x140, 0x1000, 0x1_0000] {
            let mut in_part = vec![Vec::new(); 64];
            for n in 0..4096 {
                let key = 0x6000_0123_4000 + n * step;
                in_part[part_of(key, 64)].push(mixed(key));
            }
            for (part, hashes) in in_part.iter().enumerate() {
                assert!(
                    (32..=128).contains(&hashes.len()),
                    "step {step:#x}: {} of 4096 in part {part}",
                    hashes.len()
                );
                let places: std::collections::HashSet<_> = hashes.iter().map(|h| h & 63).collect();
                assert!(
                    places.len() >= 16,
                    "step {step:#x}: part {part} uses {} places of 64",
                    places.len()
                );
            }
        }
    }

    /// Who changes the two halves of a value finds nobody reading and nobody
    /// else changing it; who reads finds them equal. With more threads than
    /// parts as well.
    #[test]
    fn nobody_reads_what_another_changes() {
        for readers in [8, PARTS + 8] {
            let lock = PartLock::new([0u64; 2]);
            let (reading, changing) = (AtomicU32::new(0), AtomicU32::new(0));
            let start = Barrier::new(readers + 2);
            std::thread::scope(|s| {
                for _ in 0..readers {
                    s.spawn(|| {
                        start.wait();
                        for _ in 0..2000 {
                            let value = lock.read();
                            reading.fetch_add(1, SeqCst);
                            assert_eq!(changing.load(SeqCst), 0);
                            assert_eq!(value[0], value[1]);
                            reading.fetch_sub(1, SeqCst);
                        }
                    });
                }
                for _ in 0..2 {
                    s.spawn(|| {
                        start.wait();
                        for n in 0..500 {
                            let mut value = lock.write();
                            assert_eq!(changing.fetch_add(1, SeqCst), 0);
                            assert_eq!(reading.load(SeqCst), 0);
                            value[0] += 1;
                            if n % 50 == 0 {
                                std::thread::yield_now();
                            }
                            value[1] += 1;
                            changing.fetch_sub(1, SeqCst);
                        }
                    });
                }
            });
            assert_eq!(*lock.read(), [1000; 2]);
        }
    }

    /// Two threads read at once. Someone who wants it alone waits for them
    /// and then has it, though others keep coming to read.
    #[test]
    fn readers_share_it_and_do_not_keep_a_writer_out() {
        let lock = PartLock::new(0);
        let (both, stop) = (Barrier::new(2), AtomicBool::new(false));
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let value = lock.read();
                    both.wait();
                    assert_eq!(*value, 0);
                });
            }
        });
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    while !stop.load(SeqCst) {
                        std::hint::black_box(*lock.read());
                    }
                });
            }
            for _ in 0..100 {
                *lock.write() += 1;
            }
            stop.store(true, SeqCst);
        });
        let alone = lock.write();
        assert_eq!(*alone, 100);
        std::thread::scope(|s| _ = s.spawn(|| assert!(lock.try_read().is_none())));
        drop(alone);
        assert!(lock.try_read().is_some());
    }

    /// Who changes the value holds every part, or without the switch the one
    /// that all readers share, and no more: the one lock there was before.
    #[test]
    fn a_writer_holds_the_parts_that_readers_use() {
        let lock = PartLock::new(0);
        let used = if crate::mac_switches::split_locks() {
            PARTS
        } else {
            1
        };
        let held = lock.write();
        let taken = |p: &Apart<RwLock<()>>| p.0.try_read().is_err();
        assert!((0..PARTS).all(|i| taken(&lock.parts[i]) == (i < used)));
        drop(held);
        assert!(!lock.parts.iter().any(taken) && !lock.gate.0.0.load(SeqCst));
        let parts = Mutex::new(std::collections::BTreeSet::new());
        std::thread::scope(|s| {
            (0..PARTS).for_each(|_| _ = s.spawn(|| parts.lock().unwrap().insert(part())));
        });
        assert!(parts.lock().unwrap().iter().all(|&part| part < used));
    }

    /// Asking again could wait for ever, so the tests must never do it.
    #[test]
    #[cfg(debug_assertions)]
    fn a_thread_that_has_it_is_refused() {
        let (lock, other) = (PartLock::new(()), PartLock::new(()));
        let refused =
            |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err();
        let shared = lock.read();
        assert!(refused(&|| drop(lock.read())));
        assert!(refused(&|| drop(lock.write())));
        drop(other.read());
        drop(shared);
        let alone = lock.write();
        assert!(refused(&|| drop(lock.read())));
        drop(alone);
        drop(lock.read());
    }

    #[test]
    fn a_panic_lets_go_of_it() {
        let lock = PartLock::new(1);
        for alone in [true, false] {
            std::thread::scope(|s| {
                let panics = s.spawn(|| {
                    let (_alone, _shared) = if alone {
                        (Some(lock.write()), None)
                    } else {
                        (None, Some(lock.read()))
                    };
                    panic!("meant");
                });
                assert!(panics.join().is_err());
            });
            *lock.write() += 1;
        }
        assert_eq!(*lock.read(), 3);
    }

    #[test]
    fn counts_lose_nothing_to_who_takes_them() {
        let counts = Counts::<2>::new();
        let mut taken = [0; 2];
        std::thread::scope(|s| {
            let adds: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        (0..5000).for_each(|n| {
                            counts.add(0, 1);
                            counts.add(1, n);
                        })
                    })
                })
                .collect();
            while adds.iter().any(|a| !a.is_finished()) {
                let some = counts.take();
                (0..2).for_each(|i| taken[i] += some[i]);
            }
        });
        let rest = counts.take();
        assert_eq!(
            [taken[0] + rest[0], taken[1] + rest[1]],
            [40_000, 8 * 12_497_500]
        );
        assert_eq!(counts.take(), [0; 2]);
    }

    /// Threads have parts of their own while there are enough, and share them
    /// evenly after that. The part of one that ends is the next one's.
    #[test]
    fn parts_go_round() {
        let seats = Seats(Mutex::new([0; PARTS]));
        let mut taken: Vec<_> = (0..PARTS).map(|_| seats.take()).collect();
        assert!(taken.iter().map(|seat| seat.1).eq(0..PARTS));
        drop(taken.remove(5));
        taken.insert(5, seats.take());
        assert_eq!(taken[5].1, 5);
        taken.extend((0..PARTS).map(|_| seats.take()));
        assert_eq!(*seats.0.lock().unwrap(), [2; PARTS]);

        // Other tests' threads have some of these.
        let lock = PartLock::new(());
        for _ in 0..1000 {
            std::thread::scope(|s| _ = s.spawn(|| drop(lock.read())));
        }
        let left: u32 = SEATS.0.lock().unwrap().iter().sum();
        assert!(left < 500, "threads that ended still have {left} parts");
    }
}
