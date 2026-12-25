//! mac: what Metal frame snapshots (`MACBOX_SNAP_DIR`, `metal::snap`)
//! write: texels of the Metal pixel formats images are presented in, and
//! of the uncompressed ones passes write, decoded to floats; per-channel
//! statistics; an 8-bit RGB PNG; the summary lines of images and buffers;
//! and the pass filter (`MACBOX_SNAP_PASSES`). Also the PNG chunks
//! `capture` writes. Plain std, so its tests run everywhere.

/// `MTLPixelFormat` values decoded here.
pub(crate) mod fmt {
    pub(crate) const R8_UNORM: u64 = 10;
    pub(crate) const R8_UINT: u64 = 13;
    pub(crate) const R16_UNORM: u64 = 20;
    pub(crate) const R16_UINT: u64 = 23;
    pub(crate) const R16_FLOAT: u64 = 25;
    pub(crate) const RG8_UNORM: u64 = 30;
    pub(crate) const R32_UINT: u64 = 53;
    pub(crate) const R32_SINT: u64 = 54;
    pub(crate) const R32_FLOAT: u64 = 55;
    pub(crate) const RG16_UNORM: u64 = 60;
    pub(crate) const RG16_UINT: u64 = 63;
    pub(crate) const RG16_FLOAT: u64 = 65;
    pub(crate) const RGBA8_UNORM: u64 = 70;
    pub(crate) const RGBA8_UNORM_SRGB: u64 = 71;
    pub(crate) const BGRA8_UNORM: u64 = 80;
    pub(crate) const RGBA8_UINT: u64 = 73;
    pub(crate) const BGRA8_UNORM_SRGB: u64 = 81;
    pub(crate) const RGB10A2_UNORM: u64 = 90;
    pub(crate) const RG11B10_FLOAT: u64 = 92;
    pub(crate) const RGB9E5_FLOAT: u64 = 93;
    pub(crate) const BGR10A2_UNORM: u64 = 94;
    pub(crate) const RG32_UINT: u64 = 103;
    pub(crate) const RG32_FLOAT: u64 = 105;
    pub(crate) const RGBA16_UNORM: u64 = 110;
    pub(crate) const RGBA16_UINT: u64 = 113;
    pub(crate) const RGBA16_FLOAT: u64 = 115;
    pub(crate) const RGBA32_UINT: u64 = 123;
    pub(crate) const RGBA32_FLOAT: u64 = 125;
    pub(crate) const DEPTH16_UNORM: u64 = 250;
    pub(crate) const DEPTH32_FLOAT: u64 = 252;
    /// Its depth plane, as a blit copies it out: 32-bit floats.
    pub(crate) const DEPTH32_FLOAT_STENCIL8: u64 = 260;
}

/// Bytes per texel of `format`, if it is one decoded here.
pub(crate) fn texel_bytes(format: u64) -> Option<usize> {
    use fmt::*;
    match format {
        R8_UNORM | R8_UINT => Some(1),
        R16_UNORM | R16_UINT | R16_FLOAT | RG8_UNORM | DEPTH16_UNORM => Some(2),
        DEPTH32_FLOAT | DEPTH32_FLOAT_STENCIL8 => Some(4),
        RGBA8_UNORM | RGBA8_UNORM_SRGB | RGBA8_UINT | BGRA8_UNORM | BGRA8_UNORM_SRGB | RGB10A2_UNORM | BGR10A2_UNORM
        | RG11B10_FLOAT | RGB9E5_FLOAT | R32_UINT | R32_SINT | R32_FLOAT | RG16_UNORM | RG16_UINT | RG16_FLOAT => Some(4),
        RG32_UINT | RG32_FLOAT | RGBA16_UNORM | RGBA16_UINT | RGBA16_FLOAT => Some(8),
        RGBA32_UINT | RGBA32_FLOAT => Some(16),
        _ => None,
    }
}

/// Channels of `format` (a one-channel image is saved grey).
fn channels(format: u64) -> usize {
    use fmt::*;
    match format {
        R8_UNORM | R8_UINT | R16_UNORM | R16_UINT | R16_FLOAT | R32_UINT | R32_SINT | R32_FLOAT | DEPTH16_UNORM
        | DEPTH32_FLOAT | DEPTH32_FLOAT_STENCIL8 => 1,
        RG8_UNORM | RG16_UNORM | RG16_UINT | RG16_FLOAT | RG32_UINT | RG32_FLOAT => 2,
        _ => 4,
    }
}

/// Whether `format`'s values have no 0..1 range of their own (integers)
/// or crowd a corner of it (depth): its PNG shows each channel scaled from
/// its smallest to its largest value.
fn scaled(format: u64) -> bool {
    use fmt::*;
    matches!(
        format,
        R8_UINT | R16_UINT | R32_UINT | R32_SINT | RG16_UINT | RGBA8_UINT | RG32_UINT | RGBA16_UINT | RGBA32_UINT
            | DEPTH16_UNORM | DEPTH32_FLOAT | DEPTH32_FLOAT_STENCIL8
    )
}

/// A short name of `format` for the summary.
pub(crate) fn format_name(format: u64) -> &'static str {
    use fmt::*;
    match format {
        R8_UNORM => "r8",
        R8_UINT => "r8u",
        R16_UNORM => "r16",
        R16_UINT => "r16u",
        R16_FLOAT => "r16f",
        RG8_UNORM => "rg8",
        R32_UINT => "r32u",
        R32_SINT => "r32i",
        R32_FLOAT => "r32f",
        RG16_UNORM => "rg16",
        RG16_UINT => "rg16u",
        RG16_FLOAT => "rg16f",
        RGBA8_UINT => "rgba8u",
        RG32_UINT => "rg32u",
        RG32_FLOAT => "rg32f",
        RGBA16_UNORM => "rgba16",
        RGBA16_UINT => "rgba16u",
        RGBA32_UINT => "rgba32u",
        DEPTH16_UNORM => "d16",
        DEPTH32_FLOAT => "d32f",
        DEPTH32_FLOAT_STENCIL8 => "d32f_s8",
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
    let u16_at = |i: usize| u16::from_le_bytes([t[2 * i], t[2 * i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([t[4 * i], t[4 * i + 1], t[4 * i + 2], t[4 * i + 3]]);
    let unorm16 = |i: usize| f32::from(u16_at(i)) / 65535.0;
    match format {
        R8_UNORM => [unorm8(t[0]), 0.0, 0.0, 1.0],
        R8_UINT => [f32::from(t[0]), 0.0, 0.0, 1.0],
        R16_UNORM | DEPTH16_UNORM => [unorm16(0), 0.0, 0.0, 1.0],
        DEPTH32_FLOAT | DEPTH32_FLOAT_STENCIL8 => [f32::from_bits(u32_at(0)), 0.0, 0.0, 1.0],
        R16_UINT => [f32::from(u16_at(0)), 0.0, 0.0, 1.0],
        R16_FLOAT => [f16(u16_at(0)), 0.0, 0.0, 1.0],
        RG8_UNORM => [unorm8(t[0]), unorm8(t[1]), 0.0, 1.0],
        R32_UINT => [u32_at(0) as f32, 0.0, 0.0, 1.0],
        R32_SINT => [u32_at(0) as i32 as f32, 0.0, 0.0, 1.0],
        RG16_UNORM => [unorm16(0), unorm16(1), 0.0, 1.0],
        RG16_UINT => [f32::from(u16_at(0)), f32::from(u16_at(1)), 0.0, 1.0],
        RG16_FLOAT => [f16(u16_at(0)), f16(u16_at(1)), 0.0, 1.0],
        RGBA8_UINT => [0, 1, 2, 3].map(|i| f32::from(t[i])),
        RG32_UINT => [u32_at(0) as f32, u32_at(1) as f32, 0.0, 1.0],
        RG32_FLOAT => [f32::from_bits(u32_at(0)), f32::from_bits(u32_at(1)), 0.0, 1.0],
        RGBA16_UNORM => [unorm16(0), unorm16(1), unorm16(2), unorm16(3)],
        RGBA16_UINT => [0, 1, 2, 3].map(|i| f32::from(u16_at(i))),
        RGBA32_UINT => [0, 1, 2, 3].map(|i| u32_at(i) as f32),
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
/// tone mapping; integers scaled from each channel's smallest value to its
/// largest. One channel is saved grey.
pub(crate) fn convert(format: u64, width: u32, height: u32, row: usize, bytes: &[u8]) -> Option<Image> {
    let tb = texel_bytes(format)?;
    let line = width as usize * tb;
    if width == 0 || height == 0 || row < line || bytes.len() < row * (height as usize - 1) + line {
        return None;
    }
    let rows = || (0..height as usize).map(|y| &bytes[y * row..][..line]);
    let mut stats = Stats::new();
    let mut hasher = blake3::Hasher::new();
    for r in rows() {
        hasher.update(r);
        for t in r.chunks_exact(tb) {
            stats.add(decode(format, t));
        }
    }
    // What 0 and 1 are in each channel of the PNG.
    let (low, span) = if scaled(format) && stats.texels > stats.not_finite {
        (stats.min, std::array::from_fn(|i| (stats.max[i] - stats.min[i]).max(f32::MIN_POSITIVE)))
    } else {
        ([0.0; 4], [1.0; 4])
    };
    let to8 = |v: f32, i: usize| (((v - low[i]) / span[i]).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let grey = channels(format) == 1;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for r in rows() {
        for t in r.chunks_exact(tb) {
            let c = decode(format, t);
            if grey {
                let v = to8(c[0], 0);
                rgb.extend([v, v, v]);
            } else {
                rgb.extend([to8(c[0], 0), to8(c[1], 1), to8(c[2], 2)]);
            }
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

/// The summary line of buffer `name`, `bytes` as read back: its length,
/// BLAKE3, the share of its dwords that are not 0 and its first dwords.
pub(crate) fn buffer_summary(name: &str, bytes: &[u8]) -> String {
    let dwords = bytes.as_chunks::<4>().0;
    let set = dwords.iter().filter(|d| **d != [0; 4]).count();
    let first: Vec<String> = dwords.iter().take(8).map(|&d| format!("{:08x}", u32::from_le_bytes(d))).collect();
    format!(
        "{name} buffer {} bytes blake3={} nz {:.1}% first [{}]\n",
        bytes.len(),
        blake3::hash(bytes).to_hex(),
        set as f64 * 100.0 / dwords.len().max(1) as f64,
        first.join(" ")
    )
}

/// Which passes a snapshot dumps (`MACBOX_SNAP_PASSES`, or what `go`
/// holds): `*` for every pass, shader hashes as the log gives them (16 hex
/// digits; a shorter prefix matches every hash it starts), or
/// `name:<text>` for shaders whose debug name ([`debug_name`]) holds that
/// text (any case); comma- or space-separated. `size:<W>x<H>` names
/// textures instead ([`Filter::wants_size`]), `volumes` every 3D one, and
/// `frames:<n>` takes that many frames in a row. Other words (not hex
/// digits) are left out with a warning, so stray text in `go` does not
/// arm a filter by accident. A pass matches when one of its stages does.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Filter {
    all: bool,
    hashes: Vec<String>,
    names: Vec<String>,
    sizes: Vec<[u32; 2]>,
    /// 3D textures of any size that a barrier moves on from a write.
    pub(crate) volumes: bool,
    frames: Option<u32>,
}

impl Filter {
    /// Frames in a row one snapshot takes at most.
    const FRAMES: u32 = 16;

    /// `text` as a filter; `None` when it names nothing.
    pub(crate) fn parse(text: &str) -> Option<Filter> {
        let mut f = Filter::default();
        for word in text.split([',', ' ', '\n', '\r', '\t']).map(str::trim).filter(|w| !w.is_empty()) {
            if word == "*" {
                f.all = true;
            } else if let Some(name) = word.strip_prefix("name:") {
                if !name.is_empty() {
                    f.names.push(name.to_lowercase());
                }
            } else if let Some(size) = word.strip_prefix("size:").and_then(|s| s.split_once('x')).and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?])) {
                f.sizes.push(size);
            } else if word == "volumes" {
                f.volumes = true;
            } else if let Some(n) = word.strip_prefix("frames:").and_then(|n| n.parse().ok()).filter(|n| (1..=Self::FRAMES).contains(n)) {
                f.frames = Some(n);
            } else if word.chars().all(|c| c.is_ascii_hexdigit()) {
                f.hashes.push(word.to_ascii_lowercase());
            } else {
                tracing::warn!(word, "metal snapshot: a filter word that is neither hex digits, `*`, `name:<text>`, `size:<W>x<H>`, `volumes` nor `frames:<1 to 16>`; left out");
            }
        }
        (f.all || !f.hashes.is_empty() || !f.names.is_empty() || !f.sizes.is_empty() || f.volumes).then_some(f)
    }

    /// Whether a pass whose stages have shader hashes `hashes` and, those
    /// that carry one, debug names `names` is dumped.
    pub(crate) fn matches<'a>(&self, hashes: impl IntoIterator<Item = &'a str>, names: impl IntoIterator<Item = &'a str>) -> bool {
        self.all
            || hashes.into_iter().any(|h| self.hashes.iter().any(|w| h.starts_with(w.as_str())))
            || (!self.names.is_empty()
                && names.into_iter().any(|n| {
                    let n = n.to_lowercase();
                    self.names.iter().any(|w| n.contains(w.as_str()))
                }))
    }

    /// Whether a texture of `width` by `height` texels that a barrier moves
    /// on from a write is dumped: of a size named, or up to an eighth
    /// larger (titles pad them).
    pub(crate) fn wants_size(&self, width: u32, height: u32) -> bool {
        self.sizes.iter().any(|&[w, h]| (w..=w.saturating_add(w / 8)).contains(&width) && (h..=h.saturating_add(h / 8)).contains(&height))
    }

    /// How many frames in a row it takes.
    pub(crate) fn frames(&self) -> u32 {
        self.frames.unwrap_or(1)
    }

    /// Whether it names passes by debug name.
    pub(crate) fn by_name(&self) -> bool {
        !self.names.is_empty()
    }
}

/// The debug name a shader container carries, if any: its `ILDN` part
/// (flags, name length, then the name, as the compiler writes it for
/// `/Fd` or an embedded PDB name), without folders.
pub(crate) fn debug_name(container: &[u8]) -> Option<String> {
    use gdk_shader::dxbc::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let data = c.part(FourCC(*b"ILDN"))?.data;
    let len = usize::from(u16::from_le_bytes(data.get(2..4)?.try_into().ok()?));
    let name = std::str::from_utf8(data.get(4..4 + len)?).ok()?.trim_end_matches('\0');
    let name = name.rsplit(['/', '\\']).next()?.trim();
    (!name.is_empty() && name.chars().all(|c| !c.is_control())).then(|| name.to_owned())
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

/// A plane read back: `height` rows of `width` texels of `format`, `row`
/// bytes apart.
pub(crate) struct Plane<'a> {
    pub(crate) format: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) row: usize,
    pub(crate) bytes: &'a [u8],
}

impl Plane<'_> {
    /// Texel `(x, y)` as RGBA floats.
    fn at(&self, x: u32, y: u32, tb: usize) -> [f32; 4] {
        decode(self.format, &self.bytes[y as usize * self.row + x as usize * tb..][..tb])
    }

    /// Bytes per texel, if the plane is decoded here and big enough.
    fn texel_bytes(&self) -> Option<usize> {
        let tb = texel_bytes(self.format)?;
        let line = self.width as usize * tb;
        let fits = self.width > 0
            && self.height > 0
            && self.row >= line
            && self.bytes.len() >= self.row * (self.height as usize - 1) + line;
        fits.then_some(tb)
    }
}

/// A photo (`XAppCaptureTakeScreenshot`): `base` as 8-bit RGB with
/// `overlay` (the UI plane) over it by its alpha, sampled nearest in the
/// base's pixels, as the presenter composites them (`composite.rs`, the
/// bridge's overlay pass). Floats are clamped to 0..=1 with no tone
/// mapping; sRGB planes are mixed as stored. `None` if a plane is not one
/// decoded here.
pub(crate) fn photo(base: &Plane, overlay: Option<&Plane>) -> Option<Vec<u8>> {
    let tb = base.texel_bytes()?;
    let over = match overlay {
        Some(o) => Some((o, o.texel_bytes()?)),
        None => None,
    };
    let to8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut rgb = Vec::with_capacity(base.width as usize * base.height as usize * 3);
    for y in 0..base.height {
        for x in 0..base.width {
            let mut p = base.at(x, y, tb);
            if let Some((o, otb)) = over {
                let ox = (u64::from(x) * u64::from(o.width) / u64::from(base.width)) as u32;
                let oy = (u64::from(y) * u64::from(o.height) / u64::from(base.height)) as u32;
                let c = o.at(ox, oy, otb);
                let a = c[3].clamp(0.0, 1.0);
                for i in 0..3 {
                    p[i] += (c[i] - p[i]) * a;
                }
            }
            rgb.extend([to8(p[0]), to8(p[1]), to8(p[2])]);
        }
    }
    Some(rgb)
}

/// A photo's file name: `photo_<date>_<time>_<frame>.png` (UTC), from
/// seconds since 1970.
pub(crate) fn photo_name(unix_seconds: u64, frame: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let secs = unix_seconds % 86_400;
    // Days to a civil date (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "photo_{year:04}{month:02}{day:02}_{:02}{:02}{:02}_{frame}.png",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

/// Presents a photo waits past its frame for a picture it can save
/// before it is given up.
pub(crate) const PHOTO_WAIT: u64 = 30;

/// Where the one photo there can be at a time stands.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PhotoState {
    /// None asked for: a request is taken.
    Idle,
    /// Asked for of frame `at` (or the first after it with a picture),
    /// to be saved in `folder`.
    Asked { at: u64, folder: std::path::PathBuf },
    /// Its picture is being read back and written.
    Writing,
}

/// The photo asked for, one at a time from the request to the end of its
/// write (after larp's reviewed version): a request while another is
/// waited for or written is refused, so one request never overwrites
/// another, and one picture's bytes at most are alive.
/// The frame and the folder are one value under one lock.
pub(crate) struct PhotoSlot {
    state: std::sync::Mutex<PhotoState>,
    /// Not idle: what a present looks at first, one load.
    busy: std::sync::atomic::AtomicBool,
}

impl PhotoSlot {
    pub(crate) const fn new() -> PhotoSlot {
        PhotoSlot {
            state: std::sync::Mutex::new(PhotoState::Idle),
            busy: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, PhotoState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether a photo is asked for or being written: one atomic load.
    pub(crate) fn busy(&self) -> bool {
        self.busy.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Asks for a photo of frame `at` into `folder`; false, and nothing
    /// changes, while another is waited for or written.
    pub(crate) fn request(&self, at: u64, folder: std::path::PathBuf) -> bool {
        let mut state = self.state();
        if *state != PhotoState::Idle {
            return false;
        }
        *state = PhotoState::Asked { at, folder };
        self.busy.store(true, std::sync::atomic::Ordering::Release);
        true
    }

    /// Frame `frame` is presented, with a picture or not: the folder of
    /// the photo it is to be (the slot is then writing until [`done`]).
    /// A request [`PHOTO_WAIT`] presents past its frame with no picture
    /// is given up.
    ///
    /// [`done`]: PhotoSlot::done
    pub(crate) fn claim(&self, frame: u64, picture: bool) -> Option<std::path::PathBuf> {
        let mut state = self.state();
        let PhotoState::Asked { at, .. } = *state else { return None };
        if frame < at {
            return None;
        }
        if !picture {
            if frame - at > PHOTO_WAIT {
                *state = PhotoState::Idle;
                self.busy.store(false, std::sync::atomic::Ordering::Release);
                tracing::warn!(frame, "photo: not taken, no picture presented in {PHOTO_WAIT} presents");
            }
            return None;
        }
        let PhotoState::Asked { folder, .. } = std::mem::replace(&mut *state, PhotoState::Writing) else {
            return None;
        };
        Some(folder)
    }

    /// The photo claimed is written, or could not be: requests are taken
    /// again.
    pub(crate) fn done(&self) {
        *self.state() = PhotoState::Idle;
        self.busy.store(false, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_photo_is_asked_for_at_a_time_until_it_is_written() {
        let slot = PhotoSlot::new();
        assert!(!slot.busy());
        assert!(slot.request(10, "a".into()));
        assert!(slot.busy());
        assert!(!slot.request(11, "b".into()), "busy while asked for");
        assert_eq!(slot.claim(9, true), None, "before its frame");
        assert_eq!(slot.claim(10, false), None, "no picture: waits");
        assert_eq!(slot.claim(11, true), Some("a".into()), "its folder, the first frame with a picture");
        assert_eq!(slot.claim(12, true), None, "claimed once");
        assert!(!slot.request(13, "c".into()), "busy while written");
        slot.done();
        assert!(!slot.busy());
        assert!(slot.request(14, "d".into()));
        // No picture for longer than the wait: given up, free again.
        assert_eq!(slot.claim(14 + PHOTO_WAIT, false), None);
        assert!(slot.busy());
        assert_eq!(slot.claim(15 + PHOTO_WAIT, false), None);
        assert!(!slot.busy());
        assert!(slot.request(50, "e".into()));
    }

    #[test]
    fn a_photo_mixes_the_overlay_over_the_picture_by_its_alpha() {
        use fmt::*;
        // A 4x2 picture of grey 100, with a padded row pitch.
        let row = 4 * 4 + 8;
        let mut base = vec![0xeeu8; row * 2];
        for y in 0..2 {
            for x in 0..4 {
                base[y * row + x * 4..][..4].copy_from_slice(&[100, 100, 100, 255]);
            }
        }
        let picture = Plane { format: RGBA8_UNORM, width: 4, height: 2, row, bytes: &base };
        assert_eq!(photo(&picture, None).unwrap(), vec![100; 4 * 2 * 3]);
        // A 2x1 overlay (BGRA): white at alpha 0 on the left, red at alpha
        // 255 on the right; scaled up nearest, each covers 2x2 pixels.
        let over = [255, 255, 255, 0, 0, 0, 255, 255];
        let overlay = Plane { format: BGRA8_UNORM, width: 2, height: 1, row: 8, bytes: &over };
        let rgb = photo(&picture, Some(&overlay)).unwrap();
        let px = |x: usize, y: usize| &rgb[(y * 4 + x) * 3..][..3];
        for y in 0..2 {
            assert_eq!(px(0, y), [100, 100, 100]);
            assert_eq!(px(1, y), [100, 100, 100]);
            assert_eq!(px(2, y), [255, 0, 0]);
            assert_eq!(px(3, y), [255, 0, 0]);
        }
        // Half alpha: halfway (white over grey 100: 100 + 155 * 128/255).
        let half = [255, 255, 255, 128];
        let overlay = Plane { format: RGBA8_UNORM, width: 1, height: 1, row: 4, bytes: &half };
        let rgb = photo(&picture, Some(&overlay)).unwrap();
        assert!(rgb.iter().all(|&v| v == 178), "{rgb:?}");
        // Formats not decoded here, or too few bytes: no photo.
        let short = Plane { format: RGBA8_UNORM, width: 4, height: 2, row, bytes: &base[..row] };
        assert!(photo(&short, None).is_none());
        let odd = Plane { format: 999, width: 1, height: 1, row: 4, bytes: &half };
        assert!(photo(&picture, Some(&odd)).is_none());
    }

    #[test]
    fn photo_names_carry_the_utc_date_and_time() {
        assert_eq!(photo_name(0, 1), "photo_19700101_000000_1.png");
        // 2026-12-14 15:30:12 UTC.
        assert_eq!(photo_name(1_797_262_212, 42), "photo_20261214_153012_42.png");
        // 2024-02-29 23:59:59 UTC (a leap day).
        assert_eq!(photo_name(1_709_251_199, 7), "photo_20240229_235959_7.png");
    }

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
    fn texels_of_pass_formats_decode() {
        use fmt::*;
        assert_eq!(decode(R8_UNORM, &[51]), [0.2, 0.0, 0.0, 1.0]);
        assert_eq!(decode(R16_UNORM, &[0xff, 0xff]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(decode(R16_FLOAT, &0x3800u16.to_le_bytes()), [0.5, 0.0, 0.0, 1.0]);
        assert_eq!(decode(R32_UINT, &7u32.to_le_bytes()), [7.0, 0.0, 0.0, 1.0]);
        assert_eq!(decode(R32_SINT, &(-3i32).to_le_bytes()), [-3.0, 0.0, 0.0, 1.0]);
        let rg: Vec<u8> = [0x3c00u16, 0xbc00].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(RG16_FLOAT, &rg), [1.0, -1.0, 0.0, 1.0]);
        assert_eq!(decode(RG16_UINT, &[2, 0, 1, 1]), [2.0, 257.0, 0.0, 1.0]);
        assert_eq!(decode(RGBA8_UINT, &[1, 2, 3, 4]), [1.0, 2.0, 3.0, 4.0]);
        let f: Vec<u8> = [0.25f32, -8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(RG32_FLOAT, &f), [0.25, -8.0, 0.0, 1.0]);
        let u: Vec<u8> = [1u32, 2, 3, 0xffff_ffff].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(RGBA32_UINT, &u), [1.0, 2.0, 3.0, 4_294_967_295.0]);
        for f in [R8_UNORM, R16_FLOAT, R32_UINT, RG16_FLOAT, RGBA8_UINT, RG32_FLOAT, RGBA16_UINT, RGBA32_UINT] {
            assert_ne!(format_name(f), "?", "{f}");
        }
        assert_eq!(texel_bytes(RG32_UINT), Some(8));
    }

    #[test]
    fn integer_images_are_scaled_to_their_range_and_one_channel_is_grey() {
        // R32_UINT 10, 20, 30: black, mid grey, white.
        let bytes: Vec<u8> = [10u32, 20, 30].iter().flat_map(|v| v.to_le_bytes()).collect();
        let image = convert(fmt::R32_UINT, 3, 1, 12, &bytes).expect("decoded");
        assert_eq!(image.rgb, [0, 0, 0, 128, 128, 128, 255, 255, 255]);
        assert_eq!((image.stats.min[0], image.stats.max[0]), (10.0, 30.0));
        // A constant image does not divide by 0.
        let image = convert(fmt::R32_UINT, 1, 1, 4, &5u32.to_le_bytes()).expect("decoded");
        assert_eq!(image.rgb, [0, 0, 0]);
        // R16 unorm: grey, not scaled.
        let image = convert(fmt::R16_UNORM, 1, 1, 2, &[0x00, 0x80]).expect("decoded");
        assert_eq!(image.rgb, [128, 128, 128]);
    }

    #[test]
    fn depth_decodes_as_its_plane_and_is_scaled_to_its_range() {
        use fmt::*;
        assert_eq!(decode(DEPTH16_UNORM, &[0xff, 0xff]), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(decode(DEPTH32_FLOAT, &0.75f32.to_le_bytes()), [0.75, 0.0, 0.0, 1.0]);
        assert_eq!(decode(DEPTH32_FLOAT_STENCIL8, &0.5f32.to_le_bytes()), [0.5, 0.0, 0.0, 1.0]);
        assert_eq!((texel_bytes(DEPTH16_UNORM), texel_bytes(DEPTH32_FLOAT_STENCIL8)), (Some(2), Some(4)));
        // Depth near 1 spreads to black and white.
        let bytes: Vec<u8> = [0.99f32, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let image = convert(DEPTH32_FLOAT, 2, 1, 8, &bytes).expect("decoded");
        assert_eq!(image.rgb, [0, 0, 0, 255, 255, 255]);
        assert!(summary("depth", &image).starts_with("depth 2x1 d32f blake3="));
    }

    #[test]
    fn a_buffer_line_gives_its_length_hash_and_set_dwords() {
        let bytes: Vec<u8> = [0u32, 0x1234, 0, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        let line = buffer_summary("uav0", &bytes);
        assert_eq!(
            line,
            format!("uav0 buffer 16 bytes blake3={} nz 50.0% first [00000000 00001234 00000000 00000009]\n", blake3::hash(&bytes).to_hex())
        );
    }

    #[test]
    fn the_pass_filter_takes_hash_prefixes_or_every_pass() {
        assert_eq!(Filter::parse(""), None);
        assert_eq!(Filter::parse(" , \n"), None);
        let f = Filter::parse("001122, 8899AA\n").expect("a filter");
        let none = std::iter::empty::<&str>;
        assert!(f.matches(["11", "0011223344556677"], none()));
        assert!(f.matches(["8899aabbccddeeff"], none()), "upper-case hex");
        assert!(!f.matches(["00112", "0123456789abcdef"], none()), "a hash shorter than the prefix, or another");
        let all = Filter::parse("*").expect("a filter");
        assert!(all.matches(none(), none()));
        let named = Filter::parse("name:Blur").expect("a filter");
        assert!(named.by_name() && !f.by_name());
        assert!(named.matches(["0011223344556677"], ["SceneBlurH"]), "any case, inside the name");
        assert!(!named.matches(["0011223344556677"], ["Tonemap"]));
        assert_eq!(Filter::parse("name:"), None, "an empty name names nothing");
        let sized = Filter::parse("size:640x360").expect("a filter");
        assert!(sized.wants_size(640, 360) && sized.wants_size(640, 368), "the size, padded too");
        assert!(!sized.wants_size(320, 180) && !sized.wants_size(1280, 720) && !sized.wants_size(640, 720));
        assert!(!sized.matches(["0011223344556677"], []) && !all.wants_size(640, 360), "textures and passes are named apart");
        assert_eq!(Filter::parse("size:640"), None);
        assert!(!sized.volumes && sized.frames() == 1);
        let burst = Filter::parse("volumes frames:4").expect("a filter");
        assert!(burst.volumes && burst.frames() == 4 && !burst.wants_size(640, 360));
        assert_eq!(Filter::parse("frames:4"), None, "a count alone names nothing");
        assert_eq!(Filter::parse("volumes frames:0 frames:17").expect("a filter").frames(), 1, "out of range");
        assert_eq!(Filter::parse("go\nnow, please"), None, "words that are not hex digits name nothing");
        assert_eq!(Filter::parse("snap 00ff"), Filter::parse("00ff"), "and are left out");
    }

    /// A container of `parts`, as the compiler lays one out.
    fn container(parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header = 32 + 4 * parts.len();
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (kind, data) in parts {
            offsets.push((header + body.len()) as u32);
            body.extend_from_slice(*kind);
            body.extend((data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
        }
        let mut out = b"DXBC".to_vec();
        out.extend([0; 16]);
        out.extend(1u32.to_le_bytes());
        out.extend(((header + body.len()) as u32).to_le_bytes());
        out.extend((parts.len() as u32).to_le_bytes());
        for o in offsets {
            out.extend(o.to_le_bytes());
        }
        out.extend(body);
        out
    }

    #[test]
    fn a_debug_name_is_read_from_the_ildn_part() {
        let ildn = |name: &str| {
            let mut d = vec![0, 0];
            d.extend((name.len() as u16).to_le_bytes());
            d.extend(name.as_bytes());
            d.push(0);
            d.resize(d.len().next_multiple_of(4), 0);
            d
        };
        let c = container(&[(b"SFI0", vec![0; 8]), (b"ILDN", ildn("shaders\\blur_h.pdb"))]);
        assert_eq!(debug_name(&c).as_deref(), Some("blur_h.pdb"), "without folders");
        assert_eq!(debug_name(&container(&[(b"ILDN", ildn("cs_main"))])).as_deref(), Some("cs_main"));
        assert_eq!(debug_name(&container(&[(b"SFI0", vec![0; 8])])), None, "no ILDN part");
        assert_eq!(debug_name(&container(&[(b"ILDN", vec![0, 0, 40, 0, b'a'])])), None, "a length past the part");
        assert_eq!(debug_name(b"not a container"), None);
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
