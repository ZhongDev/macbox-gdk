//! The id the bridge's GPU profiler gives a compute pipeline in
//! `gpu_hot/frame` (`MACBOX_METAL_STATS=2` and up), so a hot entry can be
//! traced back to the shader it was built from. Plain std, so its tests run
//! everywhere.

/// Whether compute pipelines log their profiler id: `MACBOX_METAL_STATS` at
/// 2 or more, the levels where the bridge records it.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_METAL_STATS").is_ok_and(|v| level(&v) >= 2))
}

/// A stats level as the bridge reads it (`atoi`): leading digits after
/// leading blanks, 0 without any.
fn level(v: &str) -> u64 {
    let digits = v.trim_start();
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    digits[..end].parse().unwrap_or(0)
}

/// The bridge's id of a container: FNV-1a over its first 4096 bytes, then
/// its length mixed in (`gprof_note_cpipe` in `tools/macos/metal-bridge.sh`),
/// low 32 bits as `gpu_hot/frame` prints it.
pub(crate) fn id(container: &[u8]) -> u32 {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in container.iter().take(4096) {
        h ^= u64::from(b);
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h ^= (container.len() as u64).wrapping_mul(1_099_511_628_211);
    h as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bridge's FNV-1a over at most the first 4096 bytes, then the
    /// length mixed in.
    #[test]
    fn the_id_is_the_bridges() {
        assert_eq!(id(b"DXBC"), 0x71e4_cd92);
        let long: Vec<u8> = (0..20).flat_map(|_| 0..=255u8).collect();
        assert_eq!(id(&long), 0x89f2_af25, "past 4096 bytes only the length counts");
        let mut longer = long.clone();
        longer[4096] ^= 1;
        assert_eq!(id(&longer), id(&long));
        longer.push(0);
        assert_ne!(id(&longer), id(&long));
    }

    #[test]
    fn the_level_is_read_as_the_bridge_reads_it() {
        assert_eq!(level("3"), 3);
        assert_eq!(level(" 2"), 2);
        assert_eq!(level("2x"), 2);
        assert_eq!(level("on"), 0);
        assert_eq!(level(""), 0);
    }
}
