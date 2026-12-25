//! Our texture layout library (`modules::xg`) against the console SDK's
//! own `xg_xs.dll`, under Wine or on Windows. Both get the same
//! descriptions; the suggested modes, the whole layout (planes and mips),
//! the size, alignment, mip-offset and tiled-resource slots and the tiled
//! bytes `CopyIntoSubresource` makes must agree, apart from what
//! our known shortcuts explain ([`known`], listed but not failed).
//!
//! `xg_xs.dll` is the user's own copy, from the Microsoft GDK
//! (`GXDK/bin/Scarlett`); it is only loaded, never copied. Run with
//! `MACBOX_GDK_BIN=<that folder> tools/macos/test-wine.sh -p gdk-hle
//! --test gdk_xg -- --ignored --nocapture`. `MACBOX_XG_HARDWARE` picks the
//! console (5 Series X, the default; 4 Series S); `MACBOX_XG_REPORT=<file>`
//! writes every difference there, one per line.
#![cfg(windows)]

use std::collections::BTreeMap;
use std::ffi::c_void;

use gdk_hle::modules::xg::{
    LayoutOut, MipOut, PackedMips, PlaneOut, ResourceDesc, SubresourceTiling,
    XGCreateTextureComputer, XGSuggestSwizzleMode,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

type Create = unsafe extern "C" fn(*const ResourceDesc, *mut *mut c_void) -> i32;
type Suggest = unsafe extern "C" fn(*const ResourceDesc, u32, *mut u32) -> i32;
type SetHardware = unsafe extern "C" fn(u32);

/// Computer methods both libraries put in the same slots.
type Release = unsafe extern "system" fn(*mut c_void) -> u32;
type GetLayout = unsafe extern "system" fn(*mut c_void, *mut LayoutOut) -> i32;
type CopyInto =
    unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32, *const u8, u32, u32) -> i32;
type GetValue = unsafe extern "system" fn(*mut c_void) -> u64;
type GetMipOffset = unsafe extern "system" fn(*mut c_void, u32, u32) -> u64;
type IsTiled = unsafe extern "system" fn(*mut c_void) -> u32;
type GetTiling = unsafe extern "system" fn(
    *mut c_void,
    *mut u32,
    *mut PackedMips,
    *mut [u32; 3],
    *mut u32,
    u32,
    *mut SubresourceTiling,
) -> i32;

struct Library {
    create: Create,
    suggest: Suggest,
}

fn sdk() -> Library {
    let folder = std::env::var_os("MACBOX_GDK_BIN").expect("MACBOX_GDK_BIN");
    let path = std::path::Path::new(&folder).join("xg_xs.dll");
    let name: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
    let hardware = std::env::var("MACBOX_XG_HARDWARE").map_or(5, |v| v.parse().unwrap());
    // SAFETY: plain Win32 calls with NUL-terminated names; the exports have
    // the signatures above (the SDK's xg_xs.h).
    unsafe {
        let module = LoadLibraryW(name.as_ptr());
        assert!(!module.is_null(), "cannot load {}", path.display());
        let get = |n: &std::ffi::CStr| {
            let f = GetProcAddress(module, n.as_ptr().cast());
            assert!(!f.is_null(), "xg_xs.dll lacks {n:?}");
            f
        };
        let set: SetHardware = std::mem::transmute(get(c"XGSetHardwareVersion"));
        set(hardware);
        Library {
            create: std::mem::transmute::<*mut c_void, Create>(get(c"XGCreateTextureComputer")),
            suggest: std::mem::transmute::<*mut c_void, Suggest>(get(c"XGSuggestSwizzleMode")),
        }
    }
}

fn ours() -> Library {
    extern "C" fn create(desc: *const ResourceDesc, out: *mut *mut c_void) -> i32 {
        XGCreateTextureComputer(desc, out.cast())
    }
    extern "C" fn suggest(desc: *const ResourceDesc, flags: u32, out: *mut u32) -> i32 {
        XGSuggestSwizzleMode(desc, flags, out)
    }
    Library { create, suggest }
}

/// A computer's method at `slot` (both are C++-style objects: the table
/// pointer first).
unsafe fn method<T: Copy>(object: *mut c_void, slot: usize) -> T {
    // SAFETY: the caller names a slot both libraries fill with a `T`.
    unsafe {
        let table = *(object as *const *const *const c_void);
        std::mem::transmute_copy(&*table.add(slot))
    }
}

struct Computer(*mut c_void);

impl Computer {
    fn layout(&self) -> Box<LayoutOut> {
        // SAFETY: LayoutOut is plain data; zeroes are a valid start.
        let mut out: Box<LayoutOut> = unsafe { Box::new(std::mem::zeroed()) };
        // SAFETY: slot 0x10 is GetResourceLayout in both.
        let hr = unsafe { method::<GetLayout>(self.0, 2)(self.0, &mut *out) };
        assert!(hr >= 0, "GetResourceLayout failed {hr:#x}");
        out
    }

    fn copy_into(
        &self,
        tiled: &mut [u8],
        plane: u32,
        sub: u32,
        linear: &[u8],
        row: u32,
        slice: u32,
    ) -> i32 {
        // SAFETY: slot 0x40 is CopyIntoSubresource in both; the buffers are
        // as large as the layout and the subresource need.
        unsafe {
            method::<CopyInto>(self.0, 8)(
                self.0,
                tiled.as_mut_ptr(),
                plane,
                sub,
                linear.as_ptr(),
                row,
                slice,
            )
        }
    }
}

impl Computer {
    /// Slots 0x18 (size), 0x20 (alignment) and 0x60 (tiled resource; the
    /// low byte only, as the library's return type is not known).
    fn values(&self) -> (u64, u64, u32) {
        // SAFETY: these slots take only the object in both.
        unsafe {
            (
                method::<GetValue>(self.0, 3)(self.0),
                method::<GetValue>(self.0, 4)(self.0),
                method::<IsTiled>(self.0, 12)(self.0) & 0xff,
            )
        }
    }

    /// Slot 0x28: a mip's offset in bytes.
    fn mip_offset(&self, plane: u32, mip: u32) -> u64 {
        // SAFETY: slot 0x28 is GetMipLevelOffsetBytes in both.
        unsafe { method::<GetMipOffset>(self.0, 5)(self.0, plane, mip) }
    }
}

/// What slot 0x50 (GetResourceTiling) gives for `first` and room for
/// `count` entries, or a null array: `(HRESULT, tiles, standard mips,
/// packed mips, tail tiles, shape, count, (width, height, start) of each
/// entry)`.
type TilingOut = (i32, u32, u8, u8, u32, [u32; 3], u32, Vec<(u32, u16, u32)>);

impl Computer {
    fn tiling(&self, first: u32, count: u32, array: bool) -> TilingOut {
        let (mut tiles, mut shape, mut n) = (0, [0; 3], count);
        let mut packed = PackedMips {
            standard: 0,
            packed: 0,
            tiles: 0,
            start: 0,
        };
        let mut out: Vec<SubresourceTiling> = (0..count)
            .map(|_| SubresourceTiling {
                width: 0,
                height: 0,
                depth: 0,
                start: 0,
            })
            .collect();
        let at = if array {
            out.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: slot 0x50 is GetResourceTiling in both; `out` has room
        // for `count` entries, or is null.
        let hr = unsafe {
            method::<GetTiling>(self.0, 10)(
                self.0,
                &mut tiles,
                &mut packed,
                &mut shape,
                &mut n,
                first,
                at,
            )
        };
        let entries = out
            .iter()
            .take(if array { n as usize } else { 0 })
            .map(|t| (t.width, t.height, t.start))
            .collect();
        (
            hr,
            tiles,
            packed.standard,
            packed.packed,
            packed.tiles,
            shape,
            n,
            entries,
        )
    }
}

impl Drop for Computer {
    fn drop(&mut self) {
        // SAFETY: slot 0x08 is Release in both.
        unsafe { method::<Release>(self.0, 1)(self.0) };
    }
}

fn computer(lib: &Library, desc: &ResourceDesc) -> Result<Computer, i32> {
    let mut out = std::ptr::null_mut();
    // SAFETY: a valid description and room for the pointer.
    let hr = unsafe { (lib.create)(desc, &mut out) };
    if hr < 0 || out.is_null() {
        Err(hr)
    } else {
        Ok(Computer(out))
    }
}

const TEX_1D: u32 = 2;
const TEX_2D: u32 = 3;
const TEX_3D: u32 = 4;
const RT: u32 = 1;
const DS: u32 = 2;

/// Formats by DXGI number, with their bytes per element and block width.
const COLOUR: &[(u32, u32, u32)] = &[
    (2, 16, 1),  // R32G32B32A32_FLOAT
    (10, 8, 1),  // R16G16B16A16_FLOAT
    (24, 4, 1),  // R10G10B10A2_UNORM
    (26, 4, 1),  // R11G11B10_FLOAT
    (28, 4, 1),  // R8G8B8A8_UNORM
    (34, 4, 1),  // R16G16_FLOAT
    (41, 4, 1),  // R32_FLOAT
    (49, 2, 1),  // R8G8_UNORM
    (54, 2, 1),  // R16_FLOAT
    (61, 1, 1),  // R8_UNORM
    (71, 8, 4),  // BC1_UNORM
    (77, 16, 4), // BC3_UNORM
    (80, 8, 4),  // BC4_UNORM
    (83, 16, 4), // BC5_UNORM
    (87, 4, 1),  // B8G8R8A8_UNORM
    (95, 16, 4), // BC6H_UF16
    (98, 16, 4), // BC7_UNORM
];
const DEPTH: &[u32] = &[40, 45, 55, 20]; // D32, D24S8, D16, D32S8X24

/// Swizzle modes a description may name (0x100 | mode), 0 for "pick one"
/// and 1 for row major.
const LAYOUTS: &[u32] = &[
    0, 1, 0x101, 0x102, 0x105, 0x106, 0x109, 0x10a, 0x111, 0x119, 0x11a, 0x11b,
];
const DEPTH_LAYOUTS: &[u32] = &[0, 0x118];

fn descs() -> Vec<(ResourceDesc, u32, u32)> {
    let mut out = Vec::new();
    let desc =
        |dimension, width, height, depth: u16, mips: u16, format, layout, flags| ResourceDesc {
            dimension,
            alignment: 0,
            width,
            height,
            depth_or_array: depth,
            mips,
            format,
            samples: 1,
            quality: 0,
            layout,
            flags,
        };
    let sizes: &[(u64, u32)] = &[
        (1, 1),
        (7, 5),
        (64, 64),
        (100, 37),
        (256, 256),
        (1024, 512),
        (1920, 1080),
        (4096, 4096),
    ];
    for &(format, bpe, block) in COLOUR {
        for &(w, h) in sizes {
            for mips in [1u16, 0] {
                for array in [1u16, 6] {
                    for &layout in LAYOUTS {
                        for flags in [0, RT] {
                            if flags == RT && block > 1 {
                                continue;
                            }
                            out.push((
                                desc(TEX_2D, w, h, array, mips, format, layout, flags),
                                bpe,
                                block,
                            ));
                        }
                    }
                }
            }
        }
        for &(w, h, d) in &[(32u64, 32u32, 32u16), (100, 60, 7), (256, 256, 4)] {
            for mips in [1u16, 0] {
                for &layout in &[0u32, 1, 0x105, 0x109, 0x111] {
                    out.push((desc(TEX_3D, w, h, d, mips, format, layout, 0), bpe, block));
                }
            }
        }
        if block == 1 {
            for w in [1u64, 100, 4096] {
                out.push((desc(TEX_1D, w, 1, 1, 0, format, 0, 0), bpe, block));
            }
        }
    }
    for &format in DEPTH {
        for &(w, h) in sizes {
            for mips in [1u16, 0] {
                for &layout in DEPTH_LAYOUTS {
                    out.push((desc(TEX_2D, w, h, 1, mips, format, layout, DS), 4, 1));
                }
            }
        }
    }
    out
}

/// The fields a title reads of a mip, by name.
fn mip_fields(m: &MipOut) -> [(&'static str, u64); 14] {
    [
        ("size", m.size),
        ("offset", m.offset),
        ("slice size", m.slice_size),
        ("pitch texels", m.pitch_texels.into()),
        ("pitch bytes", m.pitch_bytes.into()),
        ("alignment", m.alignment.into()),
        ("padded w", m.padded[0].into()),
        ("padded h", m.padded[1].into()),
        ("padded d", m.padded[2].into()),
        ("elements w", m.elements[0].into()),
        ("swizzle", m.swizzle.into()),
        ("slice depth", m.slice_depth.into()),
        ("in tail", m.in_tail.into()),
        ("tail position", m.tail_position.into()),
    ]
}

fn plane_fields(p: &PlaneOut) -> [(&'static str, u64); 8] {
    [
        ("usage", p.usage.into()),
        ("size", p.size),
        ("slice size", p.slice_size),
        ("offset", p.offset),
        ("alignment", p.alignment),
        ("element bytes", p.element_bytes.into()),
        ("standard mips", p.standard_mips.into()),
        ("tail mips", p.tail_mips.into()),
    ]
}

fn name(d: &ResourceDesc) -> String {
    format!(
        "dim{} {}x{}x{} mips{} fmt{} layout{:#x} flags{}",
        d.dimension, d.width, d.height, d.depth_or_array, d.mips, d.format, d.layout, d.flags
    )
}

/// Differences our shortcuts explain, by the description they come from:
/// we make no compression metadata planes (CMASK for targets, HTILE for
/// depth: the SDK's sizes, alignments and later planes' offsets differ for
/// those), and we cannot copy the XOR and tiled-resource 64 KiB modes on
/// the CPU (`gdk_formats::texture`, `Error::Unsupported`).
fn known(d: &ResourceDesc, kind: &str) -> bool {
    let metadata = d.flags & (RT | DS) != 0
        && (kind.starts_with("resource size")
            || kind.starts_with("resource alignment")
            || kind.starts_with("plane offset")
            || kind.starts_with("slot 0x18")
            || kind.starts_with("slot 0x20")
            || kind.starts_with("slot 0x28")
            || (kind.starts_with("plane usage") && kind.ends_with("only in the SDK's layout"))
            || kind.starts_with("copy: only the SDK"));
    let xor_copy =
        kind.starts_with("copy: only the SDK") && matches!(d.layout, 0x111 | 0x119 | 0x11a | 0x11b);
    metadata || xor_copy
}

/// Differences by kind, with the first few cases of each, apart from those
/// [`known`] explains.
#[derive(Default)]
struct Findings {
    new: BTreeMap<String, (usize, Vec<String>)>,
    known: BTreeMap<String, (usize, Vec<String>)>,
}

impl Findings {
    fn add(&mut self, d: &ResourceDesc, kind: impl Into<String>, case: String) {
        let kind = kind.into();
        if let Some(path) = std::env::var_os("MACBOX_XG_REPORT") {
            use std::io::Write as _;
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            writeln!(file, "{kind}\t{case}").unwrap();
        }
        let map = if known(d, &kind) {
            &mut self.known
        } else {
            &mut self.new
        };
        let e = map.entry(kind).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push(case);
        }
    }
}

/// Linear data for mip 0 of plane 0, slice 0, tiled by both, compared.
fn compare_copy(
    sdk: &Computer,
    ours: &Computer,
    theirs: &LayoutOut,
    d: &ResourceDesc,
    bpe: u32,
    block: u32,
    f: &mut Findings,
) {
    let size = theirs.size as usize;
    if size > 4 << 20 || theirs.planes != 1 {
        return;
    }
    let w = (d.width as u32).div_ceil(block);
    let h = d.height.div_ceil(block);
    let depth = if d.dimension == TEX_3D {
        u32::from(d.depth_or_array)
    } else {
        1
    };
    let row = w * bpe;
    let slice = row * h;
    let mut linear = vec![0u8; (slice * depth) as usize];
    let mut x = 0x1234_5678_9abc_def0u64;
    for b in &mut linear {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = x as u8;
    }
    let mut a = vec![0u8; size];
    let mut b = vec![0u8; size];
    let ha = sdk.copy_into(&mut a, 0, 0, &linear, row, slice);
    let hb = ours.copy_into(&mut b, 0, 0, &linear, row, slice);
    match (ha >= 0, hb >= 0) {
        (true, true) if a == b => {}
        (true, true) => {
            let first = a.iter().zip(&b).position(|(x, y)| x != y).unwrap();
            f.add(
                d,
                "copy: tiled bytes differ",
                format!("{} (first at byte {first:#x})", name(d)),
            );
        }
        (true, false) => f.add(d, "copy: only the SDK copies", name(d)),
        (false, true) => f.add(d, "copy: only we copy", name(d)),
        (false, false) => {}
    }
}

#[test]
#[ignore = "needs xg_xs.dll from your own Microsoft GDK (MACBOX_GDK_BIN)"]
fn our_layouts_match_the_sdk_library() {
    let (sdk_lib, our_lib) = (sdk(), ours());
    let mut f = Findings::default();
    let cases = descs();
    let mut compared = 0;
    let started = std::time::Instant::now();
    for (i, (d, bpe, block)) in cases.iter().enumerate() {
        if i % 500 == 0 {
            eprintln!(
                "{i}/{} after {:.0?}: {}",
                cases.len(),
                started.elapsed(),
                name(d)
            );
        }
        let mut want = 0u32;
        let mut got = 0u32;
        // SAFETY: a valid description and room for the layout.
        let (hs, ho) = unsafe {
            (
                (sdk_lib.suggest)(d, 0, &mut want),
                (our_lib.suggest)(d, 0, &mut got),
            )
        };
        if d.layout == 0 && hs >= 0 && ho >= 0 && want != got {
            f.add(
                d,
                format!("suggested mode: SDK {want:#x}, ours {got:#x}"),
                name(d),
            );
        }
        let (sdk_c, our_c) = match (computer(&sdk_lib, d), computer(&our_lib, d)) {
            (Ok(a), Ok(b)) => (a, b),
            (Ok(_), Err(_)) => {
                f.add(d, "create: only the SDK makes a computer", name(d));
                continue;
            }
            (Err(_), Ok(_)) => {
                f.add(d, "create: only we make a computer", name(d));
                continue;
            }
            (Err(_), Err(_)) => continue,
        };
        compared += 1;
        let (theirs, mine) = (sdk_c.layout(), our_c.layout());
        for (field, a, b) in [
            ("size", theirs.size, mine.size),
            ("alignment", theirs.alignment, mine.alignment),
            ("mips", theirs.mips.into(), mine.mips.into()),
        ] {
            if a != b {
                f.add(
                    d,
                    format!("resource {field}"),
                    format!("{}: SDK {a:#x}, ours {b:#x}", name(d)),
                );
            }
        }
        // Planes by usage: we make no metadata planes (masks, HTILE, DCC).
        let ours_by_usage: BTreeMap<u32, &PlaneOut> = mine.plane[..mine.planes as usize]
            .iter()
            .map(|p| (p.usage, p))
            .collect();
        for p in &theirs.plane[..theirs.planes as usize] {
            let Some(q) = ours_by_usage.get(&p.usage) else {
                f.add(
                    d,
                    format!("plane usage {} only in the SDK's layout", p.usage),
                    name(d),
                );
                continue;
            };
            for ((field, a), (_, b)) in plane_fields(p).into_iter().zip(plane_fields(q)) {
                if a != b {
                    f.add(
                        d,
                        format!("plane {field}"),
                        format!("{} usage {}: SDK {a:#x}, ours {b:#x}", name(d), p.usage),
                    );
                }
            }
            for (i, (m, n)) in p
                .mips
                .iter()
                .zip(&q.mips)
                .take(theirs.mips as usize)
                .enumerate()
            {
                for ((field, a), (_, b)) in mip_fields(m).into_iter().zip(mip_fields(n)) {
                    if a != b {
                        f.add(
                            d,
                            format!("mip {field}"),
                            format!(
                                "{} usage {} mip {i}: SDK {a:#x}, ours {b:#x}",
                                name(d),
                                p.usage
                            ),
                        );
                    }
                }
            }
        }
        let (a, b) = (sdk_c.values(), our_c.values());
        for (field, x, y) in [
            ("slot 0x18 size", a.0, b.0),
            ("slot 0x20 alignment", a.1, b.1),
            ("slot 0x60 tiled resource", a.2.into(), b.2.into()),
        ] {
            if x != y {
                f.add(d, field, format!("{}: SDK {x:#x}, ours {y:#x}", name(d)));
            }
        }
        // Mip offsets of the planes both have at the same index.
        for (i, (p, q)) in theirs.plane[..theirs.planes as usize]
            .iter()
            .zip(&mine.plane[..mine.planes as usize])
            .enumerate()
        {
            if p.usage != q.usage {
                break;
            }
            for m in 0..theirs.mips.min(mine.mips) {
                let (x, y) = (sdk_c.mip_offset(i as u32, m), our_c.mip_offset(i as u32, m));
                if x != y {
                    f.add(
                        d,
                        "slot 0x28 mip offset",
                        format!("{} plane {i} mip {m}: SDK {x:#x}, ours {y:#x}", name(d)),
                    );
                }
            }
        }
        compare_copy(&sdk_c, &our_c, &theirs, d, *bpe, *block, &mut f);
    }
    println!(
        "{} descriptions, {compared} with a computer from both",
        cases.len()
    );
    for (title, map) in [("explained by our shortcuts", &f.known), ("NEW", &f.new)] {
        println!("-- differences {title}:");
        for (kind, (n, examples)) in map {
            println!("{n:6}  {kind}");
            for e in examples {
                println!("          {e}");
            }
        }
    }
    assert!(
        f.new.is_empty(),
        "{} new kinds of difference (above)",
        f.new.len()
    );
}

/// GetResourceTiling over 64 KiB 2D descriptions, then with no
/// subresource-tiling array but a count of 16: ours writes nothing and
/// gives back 0 (D3D12's count of tilings retrieved). If the SDK's library
/// faults on the null array, titles cannot rely on that call at all.
#[test]
#[ignore = "needs xg_xs.dll from your own Microsoft GDK (MACBOX_GDK_BIN)"]
fn our_tiling_matches_the_sdk_library() {
    let (sdk_lib, our_lib) = (sdk(), ours());
    let mut differ = Vec::new();
    let mut compared = 0;
    for (d, _, _) in descs() {
        if d.dimension != TEX_2D || !matches!(d.layout, 0x109 | 0x10a) {
            continue;
        }
        let (Ok(sdk_c), Ok(our_c)) = (computer(&sdk_lib, &d), computer(&our_lib, &d)) else {
            continue;
        };
        compared += 1;
        for first in [0, 1] {
            let (a, b) = (sdk_c.tiling(first, 16, true), our_c.tiling(first, 16, true));
            if a != b {
                differ.push(format!("{} first {first}: SDK {a:?}, ours {b:?}", name(&d)));
            }
        }
        let (a, b) = (sdk_c.tiling(0, 16, false), our_c.tiling(0, 16, false));
        if a != b {
            differ.push(format!("{} null array: SDK {a:?}, ours {b:?}", name(&d)));
        }
    }
    println!("{compared} descriptions compared");
    for line in differ.iter().take(20) {
        println!("{line}");
    }
    assert!(differ.is_empty(), "{} differences (above)", differ.len());
}
