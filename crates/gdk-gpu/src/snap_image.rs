//! mac: what Metal frame snapshots (`MACBOX_SNAP_DIR`, `metal::snap`)
//! write: texels of the Metal pixel formats images are presented in,
//! decoded to floats; per-channel statistics; an 8-bit RGB PNG; and the
//! summary line. Also the PNG chunks `capture` writes. Plain std, so its
//! tests run everywhere.

/// `MTLPixelFormat` values decoded here.
pub(crate) mod fmt {
    pub(crate) const R32_FLOAT: u64 = 55;
    pub(crate) const RGBA8_UNORM: u64 = 70;
    pub(crate) const RGBA8_UNORM_SRGB: u64 = 71;
    pub(crate) const BGRA8_UNORM: u64 = 80;
    pub(crate) const BGRA8_UNORM_SRGB: u64 = 81;
    pub(crate) const RGB10A2_UNORM: u64 = 90;
    pub(crate) const RG11B10_FLOAT: u64 = 92;
    pub(crate) const RGB9E5_FLOAT: u64 = 93;
    pub(crate) const BGR10A2_UNORM: u64 = 94;
    pub(crate) const RGBA16_FLOAT: u64 = 115;
    pub(crate) const RGBA32_FLOAT: u64 = 125;
}

/// Bytes per texel of `format`, if it is one decoded here.
pub(crate) fn texel_bytes(format: u64) -> Option<usize> {
    use fmt::*;
    match format {
        RGBA8_UNORM | RGBA8_UNORM_SRGB | BGRA8_UNORM | BGRA8_UNORM_SRGB | RGB10A2_UNORM | BGR10A2_UNORM
        | RG11B10_FLOAT | RGB9E5_FLOAT | R32_FLOAT => Some(4),
        RGBA16_FLOAT => Some(8),
        RGBA32_FLOAT => Some(16),
        _ => None,
    }
}

/// A short name of `format` for the summary.
pub(crate) fn format_name(format: u64) -> &'static str {
    use fmt::*;
    match format {
        R32_FLOAT => "r32f",
        RGBA8_UNORM => "rgba8",
        RGBA8_UNORM_SRGB => "rgba8_srgb",
        BGRA8_UNORM => "bgra8",
        BGRA8_UNORM_SRGB => "bgra8_srgb",
        RGB10A2_UNORM => "rgb10a2",
        BGR10A2_UNORM => "bgr10a2",
        RG11B10_FLOAT => "rg11b10f",
        RGB9E5_FLOAT => "rgb9e5",
        RGBA16_FLOAT => "rgba16f",
        RGBA32_FLOAT => "rgba32f",
        _ => "?",
    }
}

fn word(t: &[u8]) -> u32 {
    u32::from_le_bytes([t[0], t[1], t[2], t[3]])
}

fn f16(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    sign * match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    }
}

/// An unsigned float of `man_bits` mantissa bits and 5 exponent bits
/// (R11G11B10's channels).
fn small_float(bits: u32, man_bits: u32) -> f32 {
    let exp = ((bits >> man_bits) & 0x1f) as i32;
    let one = (1u32 << man_bits) as f32;
    let man = (bits & ((1 << man_bits) - 1)) as f32;
    match exp {
        0 => man / one * 2f32.powi(-14),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / one) * 2f32.powi(e - 15),
    }
}

/// One texel of `format` (`texel_bytes` long) as RGBA floats; unorm
/// channels in 0..=1, sRGB ones as stored.
pub(crate) fn decode(format: u64, t: &[u8]) -> [f32; 4] {
    use fmt::*;
    let unorm8 = |b: u8| f32::from(b) / 255.0;
    match format {
        RGBA8_UNORM | RGBA8_UNORM_SRGB => [unorm8(t[0]), unorm8(t[1]), unorm8(t[2]), unorm8(t[3])],
        BGRA8_UNORM | BGRA8_UNORM_SRGB => [unorm8(t[2]), unorm8(t[1]), unorm8(t[0]), unorm8(t[3])],
        RGB10A2_UNORM | BGR10A2_UNORM => {
            let w = word(t);
            let c = |s: u32| ((w >> s) & 0x3ff) as f32 / 1023.0;
            let (r, b) = if format == RGB10A2_UNORM { (c(0), c(20)) } else { (c(20), c(0)) };
            [r, c(10), b, (w >> 30) as f32 / 3.0]
        }
        RG11B10_FLOAT => {
            let w = word(t);
            [small_float(w & 0x7ff, 6), small_float((w >> 11) & 0x7ff, 6), small_float(w >> 22, 5), 1.0]
        }
        RGB9E5_FLOAT => {
            let w = word(t);
            let scale = 2f32.powi((w >> 27) as i32 - 15 - 9);
            let c = |s: u32| ((w >> s) & 0x1ff) as f32 * scale;
            [c(0), c(9), c(18), 1.0]
        }
        R32_FLOAT => [f32::from_le_bytes([t[0], t[1], t[2], t[3]]), 0.0, 0.0, 1.0],
        RGBA16_FLOAT => {
            let h = |i: usize| f16(u16::from_le_bytes([t[2 * i], t[2 * i + 1]]));
            [h(0), h(1), h(2), h(3)]
        }
        RGBA32_FLOAT => {
            let f = |i: usize| f32::from_le_bytes([t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]]);
            [f(0), f(1), f(2), f(3)]
        }
        _ => [0.0; 4],
    }
}

/// Per-channel statistics of an image.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stats {
    pub(crate) min: [f32; 4],
    pub(crate) max: [f32; 4],
    pub(crate) sum: [f64; 4],
    /// Texels whose channel is not 0.
    pub(crate) nonzero: [u64; 4],
    /// Texels with a NaN or infinite channel (left out of the others).
    pub(crate) not_finite: u64,
    pub(crate) texels: u64,
}

impl Stats {
    fn new() -> Stats {
        Stats { min: [f32::INFINITY; 4], max: [f32::NEG_INFINITY; 4], sum: [0.0; 4], nonzero: [0; 4], not_finite: 0, texels: 0 }
    }

    fn add(&mut self, c: [f32; 4]) {
        self.texels += 1;
        if c.iter().any(|v| !v.is_finite()) {
            self.not_finite += 1;
            return;
        }
        for (i, &v) in c.iter().enumerate() {
            self.min[i] = self.min[i].min(v);
            self.max[i] = self.max[i].max(v);
            self.sum[i] += f64::from(v);
            self.nonzero[i] += u64::from(v != 0.0);
        }
    }
}

/// An image read back: 8-bit RGB for the PNG, and its statistics.
pub(crate) struct Image {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: u64,
    pub(crate) rgb: Vec<u8>,
    pub(crate) stats: Stats,
    /// BLAKE3 of the texels as stored (rows without their padding).
    pub(crate) hash: blake3::Hash,
}

/// `height` rows of `width` texels of `format`, `row` bytes apart in
/// `bytes`, as an [`Image`]; floats go to 8 bits clamped to 0..=1, with no
/// tone mapping.
pub(crate) fn convert(format: u64, width: u32, height: u32, row: usize, bytes: &[u8]) -> Option<Image> {
    let tb = texel_bytes(format)?;
    let line = width as usize * tb;
    if width == 0 || height == 0 || row < line || bytes.len() < row * (height as usize - 1) + line {
        return None;
    }
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    let mut stats = Stats::new();
    let mut hasher = blake3::Hasher::new();
    let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    for y in 0..height as usize {
        let r = &bytes[y * row..][..line];
        hasher.update(r);
        for t in r.chunks_exact(tb) {
            let c = decode(format, t);
            stats.add(c);
            rgb.extend([to8(c[0]), to8(c[1]), to8(c[2])]);
        }
    }
    Some(Image { width, height, format, rgb, stats, hash: hasher.finalize() })
}

/// An 8-bit RGB PNG of `width` x `height` pixels, rows packed.
pub(crate) fn png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let line = width as usize * 3;
    let mut raw = Vec::with_capacity((line + 1) * height as usize);
    for r in rgb.chunks_exact(line).take(height as usize) {
        raw.push(0); // filter: none
        raw.extend_from_slice(r);
    }
    png_filtered(width, height, &raw)
}

/// An 8-bit RGB PNG from rows that each start with their filter byte.
pub(crate) fn png_filtered(width: u32, height: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(raw, 3));
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The summary line of image `name`.
pub(crate) fn summary(name: &str, image: &Image) -> String {
    let s = &image.stats;
    let finite = (s.texels - s.not_finite).max(1) as f64;
    let mut line = format!(
        "{name} {}x{} {} blake3={}",
        image.width,
        image.height,
        format_name(image.format),
        image.hash.to_hex()
    );
    for (i, c) in ["r", "g", "b", "a"].iter().enumerate() {
        let (lo, hi) = if s.texels > s.not_finite { (s.min[i], s.max[i]) } else { (0.0, 0.0) };
        line.push_str(&format!(
            " {c}=[{lo:.4}..{hi:.4} mean {:.4} nz {:.1}%]",
            s.sum[i] / finite,
            s.nonzero[i] as f64 * 100.0 / finite
        ));
    }
    line.push_str(&format!(" not_finite={}\n", s.not_finite));
    line
}

/// When to look for the trigger file: at most every `every`.
pub(crate) struct Poll {
    every: std::time::Duration,
    last: Option<std::time::Instant>,
}

impl Poll {
    pub(crate) const fn new(every: std::time::Duration) -> Poll {
        Poll { every, last: None }
    }

    /// Whether to look at `now`.
    pub(crate) fn due(&mut self, now: std::time::Instant) -> bool {
        if self.last.is_some_and(|l| now.saturating_duration_since(l) < self.every) {
            return false;
        }
        self.last = Some(now);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texels_of_each_format_decode() {
        use fmt::*;
        assert_eq!(decode(RGBA8_UNORM, &[255, 0, 51, 255]), [1.0, 0.0, 0.2, 1.0]);
        assert_eq!(decode(BGRA8_UNORM, &[255, 0, 51, 255]), [0.2, 0.0, 1.0, 1.0]);
        // R = 1023, G = 0, B = 0, A = 3 (RGB10A2); R and B swap for BGR10A2.
        let w = (0x3ffu32 | (3 << 30)).to_le_bytes();
        assert_eq!(decode(RGB10A2_UNORM, &w), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(decode(BGR10A2_UNORM, &w), [0.0, 0.0, 1.0, 1.0]);
        // 1.0 in each R11G11B10 channel: exponent 15, mantissa 0.
        let w = (15u32 << 6) | ((15 << 6) << 11) | ((15 << 5) << 22);
        assert_eq!(decode(RG11B10_FLOAT, &w.to_le_bytes()), [1.0, 1.0, 1.0, 1.0]);
        // RGB9E5: mantissa 256 at exponent 16 is 256 * 2^(16-15-9) = 1.0.
        let w = 256u32 | (128 << 9) | (16 << 27);
        assert_eq!(decode(RGB9E5_FLOAT, &w.to_le_bytes()), [1.0, 0.5, 0.0, 1.0]);
        let h: Vec<u8> = [0x3c00u16, 0xc000, 0x7c00, 0x0001].iter().flat_map(|v| v.to_le_bytes()).collect();
        let c = decode(RGBA16_FLOAT, &h);
        assert_eq!(&c[..3], &[1.0, -2.0, f32::INFINITY]);
        assert_eq!(c[3], 2f32.powi(-24));
        let f: Vec<u8> = [0.5f32, 1.5, -1.0, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(RGBA32_FLOAT, &f), [0.5, 1.5, -1.0, 0.0]);
        assert_eq!(decode(R32_FLOAT, &0.25f32.to_le_bytes()), [0.25, 0.0, 0.0, 1.0]);
        assert_eq!(texel_bytes(fmt::RGBA16_FLOAT), Some(8));
        assert_eq!(texel_bytes(1), None, "not a format decoded here");
    }

    #[test]
    fn an_image_gives_its_stats_hash_and_rgb_without_row_padding() {
        // 2 x 2 BGRA8 rows, 12 bytes apart (4 bytes of padding each).
        let mut bytes = vec![0xee; 24];
        bytes[..8].copy_from_slice(&[0, 0, 255, 255, 0, 255, 0, 255]);
        bytes[12..20].copy_from_slice(&[255, 0, 0, 255, 0, 0, 0, 0]);
        let image = convert(fmt::BGRA8_UNORM, 2, 2, 12, &bytes).expect("decoded");
        assert_eq!(image.rgb, [255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0]);
        let mut packed = bytes[..8].to_vec();
        packed.extend_from_slice(&bytes[12..20]);
        assert_eq!(image.hash, blake3::hash(&packed), "the padding is not hashed");
        let s = &image.stats;
        assert_eq!((s.texels, s.not_finite), (4, 0));
        assert_eq!(s.min, [0.0; 4]);
        assert_eq!(s.max, [1.0; 4]);
        assert_eq!(s.nonzero, [1, 1, 1, 3]);
        let line = summary("present", &image);
        assert!(line.starts_with("present 2x2 bgra8 blake3="), "{line}");
        assert!(line.contains(" r=[0.0000..1.0000 mean 0.2500 nz 25.0%]"), "{line}");
        assert!(line.ends_with(" not_finite=0\n"), "{line}");
        assert!(convert(fmt::BGRA8_UNORM, 2, 2, 12, &bytes[..19]).is_none(), "too short");
        assert!(convert(1, 2, 2, 12, &bytes).is_none(), "not a format decoded here");
    }

    #[test]
    fn non_finite_texels_are_counted_apart() {
        let f: Vec<u8> = [f32::NAN, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let image = convert(fmt::RGBA32_FLOAT, 2, 1, 32, &f).expect("decoded");
        assert_eq!(image.stats.not_finite, 1);
        assert_eq!(image.stats.max[0], 2.0);
        assert_eq!(&image.rgb[3..6], &[255, 0, 0], "clamped to 0..=1");
    }

    #[test]
    fn the_png_inflates_to_its_rows() {
        let rgb: Vec<u8> = (0..3 * 5 * 3).map(|i| (i * 11) as u8).collect();
        let png = png(5, 3, &rgb);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        // IHDR: length 13, then width and height.
        assert_eq!(&png[8..16], &[0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        assert_eq!(&png[16..24], &[0, 0, 0, 5, 0, 0, 0, 3]);
        let idat_len = u32::from_be_bytes(png[33..37].try_into().unwrap()) as usize;
        assert_eq!(&png[37..41], b"IDAT");
        let raw = miniz_oxide::inflate::decompress_to_vec_zlib(&png[41..41 + idat_len]).expect("zlib");
        let rows: Vec<u8> = raw
            .as_chunks::<16>()
            .0
            .iter()
            .flat_map(|r| {
                assert_eq!(r[0], 0, "filter none");
                r[1..].to_vec()
            })
            .collect();
        assert_eq!(rows, rgb);
        // Each chunk's CRC covers its kind and data (IHDR's, checked).
        let crc = u32::from_be_bytes(png[29..33].try_into().unwrap());
        assert_eq!(crc, crc32(&png[12..29]));
        assert!(png.ends_with(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82]));
    }

    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }

    #[test]
    fn the_trigger_is_looked_for_at_most_once_an_interval() {
        let t0 = std::time::Instant::now();
        let ms = std::time::Duration::from_millis;
        let mut p = Poll::new(ms(500));
        assert!(p.due(t0), "the first present looks");
        assert!(!p.due(t0 + ms(100)));
        assert!(!p.due(t0 + ms(499)));
        assert!(p.due(t0 + ms(500)));
        assert!(!p.due(t0 + ms(900)));
        assert!(p.due(t0 + ms(1000)));
    }
}
