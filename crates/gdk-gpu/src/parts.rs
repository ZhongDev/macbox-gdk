//! What threads that record at once share, in parts, so that they do not
//! pass the same few words from core to core with every call.
//!
//! `MACBOX_SPLIT_LOCKS=0` (`crate::mac_switches::split_locks`) puts every
//! thread and every key in the first part: one lock for all, as before.

use std::hash::{BuildHasherDefault, Hasher};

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
