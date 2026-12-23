//! A set of page numbers as a table of bits: the pages the guards made
//! read-only (`crate::watch`), 116,000 in a busy scene, asked about in every
//! write fault. A tree of them costs 60 ns a look and 160 to take a page out
//! and put it back; this costs about one.
//!
//! Three levels, as a page table: a page number's upper 9 bits pick a
//! directory, the next 9 a leaf in it, the lower 14 a bit. With 64 KiB pages
//! a leaf is 2 KiB for 1 GiB of addresses, and 48 bits of address are
//! covered. Leaves and directories are made by the first page put in them
//! and never freed, so a look and a removal allocate nothing: the
//! write-fault handler does both. No locks here: `watch` keeps the set under
//! its own.
//!
//! After sahib453/WinMac (e53de89, by froziik), written anew for this tree.

const FANOUT: usize = 512;
const LEAF_PAGES: usize = 1 << 14;
const DIRECTORY_PAGES: usize = FANOUT * LEAF_PAGES;
/// The first page number that has no bit.
const END: usize = FANOUT * DIRECTORY_PAGES;

type Leaf = [u64; LEAF_PAGES / 64];
type Directory = [Option<Box<Leaf>>; FANOUT];

pub(crate) struct PageBits {
    directories: [Option<Box<Directory>>; FANOUT],
    len: usize,
}

impl PageBits {
    pub(crate) const fn new() -> PageBits {
        PageBits {
            directories: [const { None }; FANOUT],
            len: 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Any number may be asked about: a fault's address need not be memory.
    pub(crate) fn contains(&self, &page: &usize) -> bool {
        self.leaf(page)
            .is_some_and(|leaf| leaf[word(page)] & bit(page) != 0)
    }

    /// Whether `page` was not in the set. No address is past [`END`].
    pub(crate) fn insert(&mut self, page: usize) -> bool {
        let directory = self.directories[page / DIRECTORY_PAGES]
            .get_or_insert_with(|| Box::new([const { None }; FANOUT]));
        let leaf = directory[page / LEAF_PAGES % FANOUT]
            .get_or_insert_with(|| Box::new([0; LEAF_PAGES / 64]));
        let new = leaf[word(page)] & bit(page) == 0;
        leaf[word(page)] |= bit(page);
        self.len += usize::from(new);
        new
    }

    /// Whether `page` was in the set.
    pub(crate) fn remove(&mut self, &page: &usize) -> bool {
        let Some(Some(directory)) = self.directories.get_mut(page / DIRECTORY_PAGES) else {
            return false;
        };
        let Some(leaf) = &mut directory[page / LEAF_PAGES % FANOUT] else {
            return false;
        };
        let had = leaf[word(page)] & bit(page) != 0;
        leaf[word(page)] &= !bit(page);
        self.len -= usize::from(had);
        had
    }

    /// The set's pages in `pages`, in order.
    pub(crate) fn range(&self, pages: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        let to = pages.end.min(END);
        // The pages of the word from `at` on that are still to come.
        let (mut at, mut bits) = (pages.start, 0u64);
        std::iter::from_fn(move || {
            if bits == 0 {
                (at, bits) = self.word_from(at, to)?;
            }
            let page = at + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if bits == 0 {
                at = (at / 64 + 1) * 64;
            }
            (page < to).then_some(page)
        })
    }

    fn leaf(&self, page: usize) -> Option<&Leaf> {
        self.directories.get(page / DIRECTORY_PAGES)?.as_ref()?[page / LEAF_PAGES % FANOUT]
            .as_deref()
    }

    /// The first page from `at` on, below `to`, whose word has a page of the
    /// set from there on, and those pages as bits: past a missing directory
    /// or leaf at once, else a word at a time.
    fn word_from(&self, mut at: usize, to: usize) -> Option<(usize, u64)> {
        while at < to {
            let step = if self.directories[at / DIRECTORY_PAGES].is_none() {
                DIRECTORY_PAGES
            } else if let Some(leaf) = self.leaf(at) {
                let bits = leaf[word(at)] >> (at % 64);
                if bits != 0 {
                    return Some((at, bits));
                }
                64
            } else {
                LEAF_PAGES
            };
            at = (at / step + 1) * step;
        }
        None
    }
}

/// Where `page` is in its leaf.
fn word(page: usize) -> usize {
    page % LEAF_PAGES / 64
}

fn bit(page: usize) -> u64 {
    1 << (page % 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Leaves made so far.
    fn leaves(bits: &PageBits) -> usize {
        bits.directories
            .iter()
            .flatten()
            .flat_map(|d| d.iter())
            .flatten()
            .count()
    }

    /// The tree this replaced answers every question the same: random
    /// pages in, out and asked about, and ranges, all near the edges of
    /// words, leaves and directories and at both ends of the numbers.
    #[test]
    fn it_answers_as_a_tree_does() {
        let edges = [
            0,
            64,
            128,
            LEAF_PAGES - 64,
            LEAF_PAGES,
            2 * LEAF_PAGES,
            DIRECTORY_PAGES - LEAF_PAGES,
            DIRECTORY_PAGES,
            3 * DIRECTORY_PAGES + 5 * LEAF_PAGES,
            END - LEAF_PAGES,
            END,
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: usize| {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            (seed.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
        };
        let (mut bits, mut tree) = (PageBits::new(), BTreeSet::new());
        for turn in 0..100_000 {
            let mut near = || (edges[below(edges.len())] + below(140)).saturating_sub(70);
            let (page, other) = (near(), near());
            match turn % 4 {
                // Runs of the way the guards go: more in than out, then the
                // other way.
                0 | 1 if page < END => {
                    if (turn / 10_000) % 2 == 0 || turn % 4 == 0 {
                        assert_eq!(bits.insert(page), tree.insert(page), "{page:#x} in");
                    } else {
                        assert_eq!(bits.remove(&page), tree.remove(&page), "{page:#x} out");
                    }
                }
                2 => assert_eq!(bits.remove(&page), tree.remove(&page), "{page:#x} out"),
                _ => {
                    let (from, to) = (page.min(other), page.max(other));
                    assert!(
                        bits.range(from..to).eq(tree.range(from..to).copied()),
                        "{from:#x}..{to:#x}"
                    );
                    let short = from..from + (to - from).min(130);
                    assert!(
                        bits.range(short.clone())
                            .eq(tree.range(short.clone()).copied()),
                        "{short:x?}"
                    );
                }
            }
            assert_eq!(bits.contains(&page), tree.contains(&page), "{page:#x}");
            assert_eq!(bits.contains(&other), tree.contains(&other), "{other:#x}");
            assert_eq!(bits.len(), tree.len());
        }
        assert!(tree.len() > 100, "{} pages left to compare", tree.len());
        assert!(bits.range(0..usize::MAX).eq(tree.iter().copied()));
    }

    /// Numbers no page has are not in it and end no range early or late.
    #[test]
    fn numbers_past_the_end_are_not_in_it() {
        let mut bits = PageBits::new();
        assert!(bits.insert(0) && bits.insert(END - 1) && !bits.insert(END - 1));
        for page in [END, END + 1, usize::MAX] {
            assert!(!bits.contains(&page) && !bits.remove(&page));
        }
        assert_eq!(bits.range(0..usize::MAX).collect::<Vec<_>>(), [0, END - 1]);
        assert_eq!(bits.range(END..usize::MAX).next(), None);
        assert_eq!(bits.range(5..5).next(), None);
        assert_eq!(bits.len(), 2);
    }

    /// Only a page put in makes a leaf, and taking it out keeps the leaf: so
    /// neither looks nor removals, in the write-fault handler, allocate.
    #[test]
    fn looks_and_removals_make_no_leaf_and_free_none() {
        let mut bits = PageBits::new();
        for page in [0, LEAF_PAGES, 7 * DIRECTORY_PAGES] {
            assert!(
                !bits.contains(&page)
                    && !bits.remove(&page)
                    && bits.range(page..page + 1).next().is_none()
            );
        }
        assert_eq!(leaves(&bits), 0);
        bits.insert(LEAF_PAGES + 3);
        assert_eq!(leaves(&bits), 1);
        assert!(bits.remove(&(LEAF_PAGES + 3)));
        assert_eq!((leaves(&bits), bits.len()), (1, 0));
    }
}
