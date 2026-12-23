//! Translated shaders kept on disk: under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of MacBox keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `gdk-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `macbox translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use gdk_pipeline::{Cache, Converter};
use gdk_shader::emit::{HostShader, StaticSampler, UserData};
use gdk_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened.
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let dir = dir.join(&blake3::Hash::from(*build()).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What a translation depends on besides its container: the translator
/// (`gdk_shader::SOURCE_HASH`: its sources, manifest, locked dependencies
/// and the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time, and whether the host's waves are 32 lanes at most,
/// [`host_wave32`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = gdk_shader::emit::loop_limit();
        if limit != gdk_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "MACBOX_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        key(gdk_shader::SOURCE_HASH, ENCODING, limit, host_wave32())
    })
}

/// Whether translations are for a host of 32-lane waves: the host GPU's
/// (made here if it is not yet: the cache belongs to the GPU it was filled
/// on, as the pipeline library does); none without one.
fn host_wave32() -> bool {
    crate::metal::on() || crate::host::host().is_some_and(crate::host::Host::wave32)
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

fn key(translator: &str, encoding: &[u8], limit: u32, wave32: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(translator.as_bytes());
    h.update(blake3::hash(encoding).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32)]);
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `MACBOX_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("MACBOX_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether the lanes of a wave first try their 64-bit atomics' locks in
/// rounds before the lanes still not done take turns (`emit`, "Atomic
/// locks";): wherever [`atomic_locks`] are on. In practice the rounds
/// took a world frame from 7.9 to 2.5 s on an M2 Max, from 5.29 to 0.71 s
/// on an M4 Pro and from 2.9 to 0.88 s on an M4, and left no GPU resets.
/// `MACBOX_ATOMIC_LOCK_ROUNDS=0` goes back to the turns alone.
fn atomic_lock_rounds() -> bool {
    static ROUNDS: OnceLock<bool> = OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let var = std::env::var("MACBOX_ATOMIC_LOCK_ROUNDS").ok();
        rounds_on(atomic_locks(), var.as_deref())
    })
}

/// Whether a glc-clear 64-bit `umax` first reduces each texel's lanes of
/// a wave to their maximum key, one representative locking (`emit`,
/// "Atomic locks";): opt-in while it is measured,
/// `MACBOX_ATOMIC_UMAX=1`. Only with [`atomic_lock_rounds`].
fn atomic_umax() -> bool {
    static UMAX: OnceLock<bool> = OnceLock::new();
    *UMAX.get_or_init(|| {
        atomic_lock_rounds() && std::env::var("MACBOX_ATOMIC_UMAX").as_deref() == Ok("1")
    })
}

/// The rounds, given whether the locks are on and
/// `MACBOX_ATOMIC_LOCK_ROUNDS`: on with the locks unless it is `0`.
fn rounds_on(locks: bool, var: Option<&str>) -> bool {
    locks && var != Some("0")
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there .
/// `MACBOX_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MACBOX_BIAS_AS_GRADIENTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `MACBOX_NARROW_WAVES=0` or `1` overrides.
fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MACBOX_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether translations for a host of 32-lane waves let a wave64 program
/// that reads across the two halves run with each half answering from its
/// own lanes, instead of refusing it
/// (`gdk_shader::emit::Options::halves_local`): only with
/// `MACBOX_HALVES_LOCAL=1`. An approximation, so never on by itself.
pub fn halves_local() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_HALVES_LOCAL");
        if on {
            tracing::info!(
                "MACBOX_HALVES_LOCAL=1: wave64 programs that read across 32-lane halves run with each half as its own wave"
            );
        }
        on
    })
}

/// Whether translations for a host of 32-lane waves let a group of one
/// console wave64 share LDS between its two halves with nothing ordering
/// them, instead of refusing it
/// (`gdk_shader::emit::Options::halves_shared_lds`): only with
/// `MACBOX_HALVES_SHARED_LDS=1`. The halves race, so a test, not a fix.
pub fn halves_shared_lds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_HALVES_SHARED_LDS");
        if on {
            tracing::info!(
                "MACBOX_HALVES_SHARED_LDS=1: one-wave64 groups share LDS between their two 32-lane halves without sync"
            );
        }
        on
    })
}

/// Whether one-wave groups that share LDS get the exact order of
/// `gdk_shader::emit::Options::lds_order` where there is one
/// (`MACBOX_HALVES_LDS_ORDER=1`; the rule is in `mac_switches`).
pub fn halves_lds_order() -> bool {
    crate::mac_switches::lds_order()
}

/// Whether lane reads across 32-lane halves are handed over through
/// group-shared memory where every lane runs
/// (`gdk_shader::emit::Options::halves_exchange`,
/// `MACBOX_HALVES_EXCHANGE=1`; the rule is in `mac_switches`).
pub fn halves_exchange() -> bool {
    crate::mac_switches::exchange()
}

/// Whether buffer loads through a descriptor around the code's constant
/// table read it (`gdk_shader::emit::Options::code_table_loads`,
/// `MACBOX_CODE_TABLE_LOADS=1`; the rule is in `mac_switches`).
pub fn code_table_loads() -> bool {
    crate::mac_switches::code_table_loads()
}

/// Whether the dwords of one console load are read four a call
/// (`gdk_shader::emit::Options::wide_loads`, `MACBOX_SHADER_OPT=64`;
/// the rule is in `mac_switches`).
pub fn wide_loads() -> bool {
    crate::mac_switches::wide_loads()
}

/// Whether, with that, every lane walks the skips around a hand-over
/// (`gdk_shader::emit::Options::halves_walk`, `MACBOX_HALVES_WALK=1`;
/// the rule is in `mac_switches`).
pub fn halves_walk() -> bool {
    crate::mac_switches::walk()
}

/// From macOS port : whether a descriptor's dwords a program only
/// reads as numbers come from the descriptor's source instead of stopping
/// the program (`gdk_shader::emit::Options::descriptor_as_data`; the
/// host then fills a buffer's record count into the view addresses,
/// `descriptor::host`): only with `MACBOX_DESCRIPTOR_AS_DATA=1`, off by
/// default.
pub fn descriptor_as_data() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MACBOX_DESCRIPTOR_AS_DATA");
        if on {
            tracing::info!(
                "MACBOX_DESCRIPTOR_AS_DATA=1: a program reading a descriptor's dwords as numbers \
                 is translated where the descriptor's source answers them"
            );
        }
        on
    })
}

/// Whether, with half-local reads, the Mac port's hand-over across the
/// halves comes before them (`gdk_shader::emit::Options::halves_across`,
/// `MACBOX_HALVES_ACROSS=1`; the rule is in `mac_switches`).
pub fn halves_across() -> bool {
    crate::mac_switches::across()
}

/// Whether one-wave groups that share LDS across loop rounds get barriers
/// where every thread that has not ended meets
/// (`gdk_shader::emit::Options::lds_rounds`,
/// `MACBOX_HALVES_LDS_ROUNDS=1`; the rule is in `mac_switches`).
pub fn halves_lds_rounds() -> bool {
    crate::mac_switches::lds_rounds()
}

/// Whether the halves' walk also opens regions holding whole-wave code, and
/// a first-lane read under a narrowed EXEC is handed over
/// (`gdk_shader::emit::Options::halves_whole_wave`,
/// `MACBOX_HALVES_WHOLE_WAVE=1`; the rule is in `mac_switches`).
pub fn halves_whole_wave() -> bool {
    crate::mac_switches::whole_wave()
}

/// Whether lane-dependent inputs stay out of the values one per console
/// wave in halves (`gdk_shader::emit::Options::halves_uniform_strict`,
/// on native Metal by default, `MACBOX_HALVES_UNIFORM_STRICT`; the rule is
/// in `mac_switches`).
pub fn halves_uniform_strict() -> bool {
    crate::mac_switches::uniform_strict()
}

/// Whether UAV loads after another lane's store get group barriers in
/// wave64 compute programs (`gdk_shader::emit::Options::halves_order`,
/// `MACBOX_HALVES_ORDER=1`; the rule is in `mac_switches`).
pub fn halves_order() -> bool {
    crate::mac_switches::halves_order()
}

/// Whether programs run in either of those ways here: asked for, on a host
/// of 32-lane waves (elsewhere the settings change no translation).
#[cfg(windows)]
pub(crate) fn halves_local_here() -> bool {
    (halves_local() || halves_shared_lds()) && host_wave32()
}

/// Whether this runs under Wine (on a Mac: D3DMetal's D3D12).
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[cfg(not(windows))]
pub(crate) fn under_wine() -> bool {
    false
}

/// [`build`] for translations with host workarounds (atomic locks, their
/// rounds and umax reduction, bias as gradients, narrow waves, half-local
/// reads and shared LDS in halves, `local`): their own cache entries, one
/// per combination.
fn options_build(
    locks: bool,
    [rounds, umax]: [bool; 2],
    bias: bool,
    narrow: bool,
    local: [bool; 2],
) -> &'static [u8; 32] {
    static BUILDS: [OnceLock<[u8; 32]>; 128] = [const { OnceLock::new() }; 128];
    let n = usize::from(locks)
        | usize::from(bias) << 1
        | usize::from(narrow) << 2
        | usize::from(local[0]) << 3
        | usize::from(local[1]) << 4
        | usize::from(rounds) << 5
        | usize::from(umax) << 6;
    BUILDS[n].get_or_init(|| options_key(build(), locks, [rounds, umax], bias, narrow, local))
}

/// [`options_build`]'s key over the build `build`. A setting that is off
/// adds nothing, so the entries made without it stay the ones read.
fn options_key(
    build: &[u8; 32],
    locks: bool,
    [rounds, umax]: [bool; 2],
    bias: bool,
    narrow: bool,
    local: [bool; 2],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(build);
    if locks {
        h.update(b"atomic locks");
    }
    if rounds {
        h.update(b"atomic lock rounds");
    }
    if umax {
        h.update(b"atomic umax");
    }
    if bias {
        h.update(b"bias as gradients");
    }
    if narrow {
        h.update(b"narrow waves");
    }
    if local[0] {
        h.update(b"halves local");
    }
    if local[1] {
        h.update(b"halves shared lds");
    }
    *h.finalize().as_bytes()
}

/// What the translations made with `options` are keyed by: [`build`], or
/// with host workarounds [`options_build`], and over either the Mac line's
/// settings (`crate::mac_switches::key`). Also what the pre-build's list of
/// the host pipeline library holds for (`crate::pipeline::library`).
pub(crate) fn translation_build(options: gdk_shader::emit::Options) -> &'static [u8; 32] {
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let local = [options.halves_local, options.halves_shared_lds];
    let build = if !locks && !bias && !narrow && local == [false; 2] {
        build()
    } else {
        options_build(locks, [rounds, umax], bias, narrow, local)
    };
    // The Mac line's settings, over whichever of those it is.
    let key = crate::mac_switches::key(
        build,
        options.early_depth,
        [options.atomic_lock_helpers, options.atomic_lock_keys],
        options.lds_order,
        options.halves_exchange,
        options.uav_size_level0,
        options.halves_walk,
    );
    // And the Mac port's hand-over before half-local reads
    // (`MACBOX_HALVES_ACROSS=1`); off, it adds nothing.
    let key = if options.halves_across {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves across");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the four-dword loads (`MACBOX_SHADER_OPT=64`); off, nothing.
    let key = if options.wide_loads {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"wide loads");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And title-memory loads a dword a call under it, as before
    // (`MACBOX_WIDE_MEMORY=0`); four a call (the default), nothing.
    let key = if options.wide_loads && options.no_wide_memory {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no wide memory");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And wide title-memory loads that wrap read in one call and moved
    // into place (on unless `MACBOX_BVH_WIDE_SHIFT=0`), only where such
    // loads are made; off, nothing.
    let key = if options.wide_loads && !options.no_wide_memory && options.bvh_wide_shift {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh wide shift");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And f16 results through the host's conversion (`MACBOX_F16_HOST=1`);
    // off, nothing.
    let key = if options.f16_host {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"f16 host");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the IEEE division steps refused, as before (`MACBOX_IEEE_DIV=0`);
    // lowered (the default), nothing.
    let key = if options.no_ieee_div {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no ieee div");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And fused f16 multiply-adds as before (`MACBOX_F16_FUSED_ODD=0`);
    // rounded to odd first (the default), nothing.
    let key = if options.no_f16_fused_odd {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no f16 fused odd");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And quad permutations as one quad operation (`MACBOX_QUAD_SWAP=1`);
    // off, nothing.
    let key = if options.quad_swap {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"quad swap");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the BVH tests that all miss (`MACBOX_BVH_MISS=1`); off, nothing.
    let key = if options.bvh_miss {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh miss");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And BVH node tests that read every node, as before
    // (`MACBOX_BVH_NODE_GUARD=0`); the guard (the default), nothing.
    let key = if options.no_bvh_node_guard {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no bvh node guard");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the longer box test of BVH nodes, as before
    // (`MACBOX_BVH_SHORT_BOX=0`); the shorter one (the default), nothing.
    let key = if options.no_bvh_short_box {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no bvh short box");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And reads through the first fresh lookup of their page (on unless
    // `MACBOX_BVH_RECORD_LOOKUP=0`); without, nothing.
    let key = if options.bvh_record_lookup {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"bvh record lookup");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And box nodes answered by a Metal ray query (`MACBOX_HW_RAYS`); off,
    // nothing.
    let key = if options.hw_rays != gdk_shader::rays::HwRays::Off {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"hw rays 7");
        h.update(&[options.hw_rays as u8, u8::from(options.hw_rays_mask)]);
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And normalized codes converted in integers, as before
    // (`MACBOX_FLOAT_NORM=0`); the float form (the default), nothing.
    let key = if options.no_float_norm {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no float norm");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the LDS order across loop rounds (`MACBOX_HALVES_LDS_ROUNDS=1`);
    // off, it adds nothing.
    let key = if options.lds_rounds {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves lds rounds");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And descriptor dwords read as data (`MACBOX_DESCRIPTOR_AS_DATA=1`):
    // a program it translates is refused without it. Off, nothing.
    let key = if options.descriptor_as_data {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"descriptor as data");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the whole-wave walk and first-lane hand-over
    // (`MACBOX_HALVES_WHOLE_WAVE=1`); off, it adds nothing.
    let key = if options.halves_whole_wave {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves whole wave");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And that switch without its LDS part (`MACBOX_HALVES_WHOLE_WAVE_LDS`);
    // off, it adds nothing.
    let key = if options.halves_whole_wave_no_lds {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves whole wave no lds");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And buffer loads of the code's table (`MACBOX_CODE_TABLE_LOADS=1`);
    // off, nothing.
    let key = if options.code_table_loads {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"code table loads");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And their range check without SOFFSET, as before
    // (`MACBOX_CODE_TABLE_SOFFSET=0`); with it (the default), nothing.
    let key = if options.code_table_loads && options.no_code_table_soffset {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no code table soffset");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And title-memory accesses across a page left whole
    // (`MACBOX_PAGE_SPLIT=0`); split (the default), nothing.
    let key = if options.no_page_split {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no page split");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And a page-table walk per title-memory access, as before
    // (`MACBOX_MEM_CACHE=0`); lookups reused (the default), nothing.
    let key = if options.no_mem_cache {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no mem cache");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And every write marking its page (`MACBOX_WRITE_MARK_ELISION=0`);
    // marks elided (the default), nothing.
    let key = if options.no_write_mark_elision {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no write mark elision");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And read misses left unmarked (the Metal backend's default, not
    // `MACBOX_READ_MISS_MARKS=1`); marked (D3D12), nothing.
    let key = if options.drop_read_miss_marks {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"drop read miss marks");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And branches on compares of scalars taken per lane, with the host's
    // first lane read, as before (`MACBOX_WAVE_BRANCHES=0`); with the wave
    // (the default), nothing.
    let key = if options.per_lane_branches {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"per lane branches");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And a pixel program's form for draws under the per-quad sample mask
    // (`crate::quad_mask`; `MACBOX_QUAD_MASK=0` makes none); the title's
    // own form, nothing.
    let key = if options.quad_mask {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"quad mask");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And cube image operations as cubes, not cube arrays
    // (`MACBOX_CUBE_ARRAYS=0`); cube arrays (the default), nothing.
    let key = if options.no_cube_arrays {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no cube arrays");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And 16-bit gradients as before (`MACBOX_G16=0`); GFX10.3's layout
    // (the default), nothing.
    let key = if options.no_g16 {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no g16");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // A frame-time substitution depends on the selected constant-buffer offset.
    let key = if let Some(byte) = options.frame_seconds_at {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"frame seconds at");
        h.update(&byte.to_le_bytes());
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the form for dispatches counted in threads (the BVH builder's,
    // `MACBOX_BVH_BUILDER=1`); off, it adds nothing.
    let key = if options.thread_counts {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"thread counts");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And lane-dependent inputs kept out of the values one per console wave
    // (`MACBOX_HALVES_UNIFORM_STRICT`, on native Metal by default); off,
    // nothing.
    let key = if options.halves_uniform_strict {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves uniform strict");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the UAV order across 32-lane halves (`MACBOX_HALVES_ORDER=1`);
    // off, nothing.
    let key = if options.halves_order {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves order");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And which LDS accesses of a one-wave group split into host waves
    // get barriers (`MACBOX_SPLIT_LDS_BARRIERS`); only a read after a write
    // and a write after a read, as before, nothing.
    let mode: Option<&[u8]> = match options.lds_barriers {
        gdk_shader::emit::LdsBarriers::Needed => None,
        gdk_shader::emit::LdsBarriers::WriteAfterWrite => Some(b"waw"),
        gdk_shader::emit::LdsBarriers::All => Some(b"all"),
    };
    let key = if let Some(mode) = mode {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"split lds barriers ");
        h.update(mode);
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the clean-up passes over each module (`MACBOX_SHADER_CLEAN=1`,
    // which of them); off, nothing.
    let key = if options.shader_clean != 0 {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"shader clean");
        h.update(&options.shader_clean.to_le_bytes());
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the float shortcuts (`MACBOX_FAST_MATH=1`); off, nothing.
    let key = if options.fast_math {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"fast math");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And walked regions kept with loops a lane outside EXEC leaves only by
    // ending (`MACBOX_WALK_STALL_GUARD=0`); declined (the default), nothing.
    let key = if options.walk_keeps_stalls {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"walk keeps stalls");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And mesh programs declaring the console's maximum primitives past
    // their lane count (`MACBOX_MESH_CLAMP=0`); clamped (the default),
    // nothing.
    let key = if options.mesh_keeps_maxima {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"mesh keeps maxima");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And console waves paired in host waves (`MACBOX_PAIRED_WAVES=1`), with
    // the VGPR cap (`MACBOX_PAIRED_MAX_VGPRS`); off, nothing.
    let key = if options.paired_waves {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"paired waves");
        h.update(&options.paired_max_vgprs.to_le_bytes());
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the first lane handed over at one barrier
    // (`MACBOX_HALVES_FAST_FIRST=1`); off, nothing.
    let key = if options.halves_fast_first {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"halves fast first");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And no flush of values that cannot be denormals
    // (`MACBOX_FAST_FLUSH=1`); off, nothing.
    let key = if options.fast_flush {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"fast flush");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And minimums and maximums as before the forms for hosts that read
    // denormals as zeros (`MACBOX_FAST_MIN_MAX=0`); the new forms (the
    // default), nothing.
    let key = if options.no_fast_min_max {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no fast min max");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And class tests with a constant mask as before
    // (`MACBOX_CLASS_CONST=0`); as integer compares (the default), nothing.
    let key = if options.no_class_runs {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no class runs");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And wave32 masks joined with a number no lane reads refused, as
    // before (`MACBOX_MASK_JOIN_DEAD=0`); joined (the default), nothing.
    let key = if options.no_mask_join_dead {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no mask join dead");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And helper lanes with the host's answer from wave reductions and lane
    // reads to the end, as before (`MACBOX_HELPER_WAVES=0`); with their own
    // value once they are alone (the default), nothing.
    let key = if options.no_helper_waves {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no helper waves");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And Metal's own 64-bit image maxima and minima instead of locks
    // (`crate::mac_switches::native_image_minmax`); with locks, nothing.
    let key = if locks && options.native_image_minmax {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"native image minmax");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the short form of reciprocals, on the GPU families it is proven
    // for (`crate::mac_switches::short_rcp`); divisions, nothing.
    let key = if options.short_rcp {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"short rcp");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the pass that keeps no old register values nothing reads (mac,
    // `MACBOX_NEED_PASS=1`); without it, nothing.
    let key = if options.need_pass {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"need pass 1");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And the marks left out or left to the host (mac, prep115:
    // `MACBOX_READ_MARKS=0|host|verify`, `MACBOX_WRITE_MARKS=0`); both
    // in the shader, as before, nothing.
    let key = marks_key(key, options);
    // Metal omits view-mark writes (`view_marks: false`), which gets its own cache key.
    let key = if !options.view_marks {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"no view marks");
        *h.finalize().as_bytes()
    } else {
        key
    };
    // And retries started over from the first block, as before they
    // resumed (`MACBOX_SHADER_RESUME=0`): the same translations, kept apart
    // so that turning it off translates again. Resumed (the default),
    // nothing.
    let key = if gdk_shader::emit::resume_retries() {
        key
    } else {
        let mut h = blake3::Hasher::new();
        h.update(&key);
        h.update(b"restart retries");
        *h.finalize().as_bytes()
    };
    if key == *build {
        return build;
    }
    // A handful of combinations in a run: each key kept once, for good.
    static KEYS: Mutex<Vec<&'static [u8; 32]>> = Mutex::new(Vec::new());
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(kept) = keys.iter().find(|k| ***k == key) {
        return kept;
    }
    let kept: &'static [u8; 32] = Box::leak(Box::new(key));
    keys.push(kept);
    kept
}

/// How the BVH builder's own forms are translated under
/// `MACBOX_BVH_BUILDER=1` (`crate::pipeline::builder`): as this run's
/// settings say, but with no half of a console wave answering on its own
/// (`MACBOX_HALVES_LOCAL` and `MACBOX_HALVES_SHARED_LDS` off), so that a
/// read across the halves is handed over exactly or the program is refused;
/// `thread_counts` for the form of dispatches counted in threads.
pub(crate) fn exact_options(thread_counts: bool) -> gdk_shader::emit::Options {
    gdk_shader::emit::Options {
        halves_local: false,
        halves_shared_lds: false,
        thread_counts,
        // mac (prep115): its dispatches bind their own user data, so their
        // read marks stay in the shader.
        host_read_marks: false,
        read_marks_verify: false,
        ..runtime_options()
    }
}

pub(crate) fn runtime_options() -> gdk_shader::emit::Options {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks"). On a host of
    // 32-lane waves, wave64 programs run in halves (`build` keys on it).
    // Which lanes take those locks matters only where there are locks: off
    // elsewhere, so that the switch then makes no cache entries of its own.
    let lock_writers = if atomic_locks() {
        crate::mac_switches::lock_writers(under_wine())
    } else {
        [false; 2]
    };
    gdk_shader::emit::Options {
        view_marks: !crate::metal::on(),
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        lds_barriers: crate::mac_switches::lds_barriers(),
        halves_local: halves_local(),
        halves_shared_lds: halves_shared_lds(),
        early_depth: crate::mac_switches::early_depth(under_wine()),
        atomic_lock_helpers: lock_writers[0],
        atomic_lock_keys: lock_writers[1],
        lds_order: crate::mac_switches::lds_order(),
        halves_exchange: crate::mac_switches::exchange(),
        uav_size_level0: crate::mac_switches::uav_size_level0(),
        halves_walk: crate::mac_switches::walk(),
        halves_across: crate::mac_switches::across(),
        wide_loads: crate::mac_switches::wide_loads(),
        no_wide_memory: crate::mac_switches::no_wide_memory(),
        bvh_wide_shift: crate::mac_switches::bvh_wide_shift(),
        f16_host: crate::mac_switches::f16_host(),
        no_f16_fused_odd: crate::mac_switches::no_f16_fused_odd(),
        no_ieee_div: crate::mac_switches::no_ieee_div(),
        quad_swap: crate::mac_switches::quad_swap(),
        bvh_miss: crate::mac_switches::bvh_miss(),
        no_bvh_node_guard: crate::mac_switches::no_bvh_node_guard(),
        no_bvh_short_box: crate::mac_switches::no_bvh_short_box(),
        bvh_record_lookup: crate::mac_switches::bvh_record_lookup(),
        hw_rays: crate::mac_switches::hw_rays(),
        hw_rays_mask: crate::mac_switches::hw_rays_mask(),
        no_float_norm: crate::mac_switches::no_float_norm(),
        lds_rounds: crate::mac_switches::lds_rounds(),
        descriptor_as_data: descriptor_as_data(),
        halves_whole_wave: crate::mac_switches::whole_wave(),
        // Per program (`host_shader_with`, `MACBOX_HALVES_WHOLE_WAVE_LDS`).
        halves_whole_wave_no_lds: false,
        code_table_loads: crate::mac_switches::code_table_loads(),
        no_code_table_soffset: crate::mac_switches::no_code_table_soffset(),
        no_page_split: crate::mac_switches::no_page_split(),
        no_mem_cache: crate::mac_switches::no_mem_cache(),
        no_write_mark_elision: crate::mac_switches::no_write_mark_elision(),
        drop_read_miss_marks: crate::mac_switches::drop_read_miss_marks(),
        per_lane_branches: crate::mac_switches::per_lane_branches(),
        no_cube_arrays: crate::mac_switches::no_cube_arrays(),
        no_g16: crate::mac_switches::no_g16(),
        frame_seconds_at: None,
        // The pipeline selects its counted variant when a command counts threads.
        thread_counts: false,
        // A pipeline makes its quad mask form when a draw needs it
        // (`crate::quad_mask`).
        quad_mask: false,
        halves_uniform_strict: crate::mac_switches::uniform_strict(),
        halves_order: crate::mac_switches::halves_order(),
        shader_clean: crate::mac_switches::shader_clean(),
        fast_math: crate::mac_switches::fast_math(),
        halves_fast_first: crate::mac_switches::fast_first(),
        paired_waves: crate::mac_switches::paired_waves(),
        paired_max_vgprs: crate::mac_switches::paired_max_vgprs(),
        walk_keeps_stalls: crate::mac_switches::walk_keeps_stalls(),
        mesh_keeps_maxima: crate::mac_switches::mesh_keeps_maxima(),
        fast_flush: crate::mac_switches::fast_flush(),
        no_fast_min_max: crate::mac_switches::no_fast_min_max(),
        no_class_runs: crate::mac_switches::no_class_runs(),
        no_mask_join_dead: crate::mac_switches::no_mask_join_dead(),
        no_helper_waves: crate::mac_switches::no_helper_waves(),
        native_image_minmax: atomic_locks() && crate::mac_switches::native_image_minmax(),
        short_rcp: crate::mac_switches::short_rcp(),
        need_pass: crate::mac_switches::need_pass(),
        // mac (prep115): `MACBOX_READ_MARKS`, `MACBOX_WRITE_MARKS`.
        no_read_marks: crate::marks::read_marks() == crate::marks::ReadMarks::Off,
        no_write_marks: !crate::marks::write_marks(),
        host_read_marks: crate::marks::host_on(),
        read_marks_verify: crate::marks::read_marks() == crate::marks::ReadMarks::Verify,
    }
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    host_shader_with(container, runtime_options())
}

/// [`host_shader`] made from `options` instead of this run's (cached under
/// their own key): the BVH builder's own forms (`crate::pipeline::builder`).
pub(crate) fn host_shader_with(
    container: &[u8],
    options: gdk_shader::emit::Options,
) -> (Result<HostShader, String>, bool) {
    let mut options = options;
    // One program at a time, if the switch lists hashes (mac).
    options.uav_size_level0 = crate::mac_switches::uav_size_level0_for(container);
    // Selective host FP16 allowlist/denylist (`MACBOX_F16_HOST` / `MACBOX_F16_HOST_DENY`).
    options.f16_host = crate::mac_switches::f16_host_for(container);
    // The whole-wave switch's LDS part, if a list leaves this program out.
    options.halves_whole_wave_no_lds =
        options.halves_whole_wave && !crate::mac_switches::whole_wave_lds_for(container);
    let translate =
        |c: &[u8]| gdk_shader::emit::translate_with(c, options).map_err(|e| e.to_string());
    let build = translation_build(options);
    match CACHE.get() {
        Some(cache) => cached(cache, build, container, translate),
        None => (translate(container), false),
    }
}

/// Linked translation of a mesh shader and optional paired pixel shader,
/// cached on disk by `(translation_build, mesh_hash, pixel_hash, merge_rows)`.
/// `load` runs only on cache misses so warm hits avoid cloning raw containers.
#[cfg(windows)]
pub(crate) fn host_linked(
    mesh_hash: &[u8; 32],
    pixel_hash: Option<&[u8; 32]>,
    options: gdk_shader::emit::Options,
    merge_rows: u8,
    load: impl Fn() -> (Vec<u8>, Option<Vec<u8>>) + Send + Sync,
) -> (Result<(HostShader, Option<HostShader>), String>, bool) {
    let mut options = options;
    options.f16_host = crate::mac_switches::f16_host_for_linked(mesh_hash, pixel_hash);
    let input = linked_key(translation_build(options), mesh_hash, pixel_hash, merge_rows);
    let translate = move || {
        let (mesh, pixel) = load();
        gdk_shader::emit::translate_linked(&mesh, pixel.as_deref(), options, merge_rows)
            .map_err(|e| e.to_string())
    };
    match CACHE.get() {
        Some(cache) => cached_linked(cache, &input, translate),
        None => (translate(), false),
    }
}

#[cfg(any(windows, test))]
fn linked_key(
    build: &[u8; 32],
    mesh_hash: &[u8; 32],
    pixel_hash: Option<&[u8; 32]>,
    merge_rows: u8,
) -> Vec<u8> {
    let mut input = Vec::with_capacity(32 + 32 + 1 + 32 + 1);
    input.extend_from_slice(build);
    input.extend_from_slice(mesh_hash);
    input.push(u8::from(pixel_hash.is_some()));
    input.extend_from_slice(pixel_hash.unwrap_or(&[0; 32]));
    input.push(merge_rows);
    input
}

#[cfg(any(windows, test))]
struct TranslateLinked<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Result<(HostShader, Option<HostShader>), String>>>,
}

#[cfg(any(windows, test))]
impl<F: Fn() -> Result<(HostShader, Option<HostShader>), String> + Send + Sync> Converter
    for TranslateLinked<F>
{
    fn id(&self) -> &'static str {
        "shader.linked"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)();
        let bytes = encode_linked(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
}

#[cfg(any(windows, test))]
fn cached_linked(
    cache: &Cache,
    input: &[u8],
    translate: impl Fn() -> Result<(HostShader, Option<HostShader>), String> + Send + Sync,
) -> (Result<(HostShader, Option<HostShader>), String>, bool) {
    let converter = TranslateLinked {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
    };
    let take_made = || converter.made.lock().unwrap_or_else(|e| e.into_inner()).take();
    for _ in 0..2 {
        let Ok(path) = cache.get_or_convert(&converter, input) else { break };
        if let Some(pair) = take_made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            return (pair, false);
        }
        if let Some(pair) = crate::read_file(&path).ok().and_then(|b| decode_linked(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            (if hit { &HITS } else { &MISSES }).fetch_add(1, Ordering::Relaxed);
            return (pair, hit);
        }
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (take_made().unwrap_or_else(|| (converter.translate)()), false)
}

/// [`translation_build`]'s part for the marks (mac, prep115): each kind of
/// mark left out, and read marks left to the host (and checked), add their
/// own words; both kept in the shader, as before, nothing.
fn marks_key(key: [u8; 32], options: gdk_shader::emit::Options) -> [u8; 32] {
    let host = options.host_read_marks;
    let verify = host && options.read_marks_verify;
    if !options.no_read_marks && !options.no_write_marks && !host {
        return key;
    }
    let mut h = blake3::Hasher::new();
    h.update(&key);
    if options.no_read_marks {
        h.update(b"no read marks");
    }
    if options.no_write_marks {
        h.update(b"no write marks");
    }
    if host {
        h.update(b"host read marks");
    }
    if verify {
        h.update(b"read marks verify");
    }
    *h.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit;
/// `made` keeps a miss's translation, so the entry just written is not read
/// back (the first read of a new file costs about as much as a small
/// translation where a virus scanner looks at it: 0.5-3 ms here).
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<Result<HostShader, String>>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let made = (self.translate)(&input[32..]);
        let bytes = encode(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(made);
        Ok(bytes)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some(shader) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (shader, false);
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made().unwrap_or_else(|| (converter.translate)(container)),
        false,
    )
}

const MAGIC: &[u8; 4] = b"VSH2";
#[cfg(any(windows, test))]
const LINKED_MAGIC: &[u8; 4] = b"VSL1";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    match translation {
        Ok(s) => encode_host(s),
        Err(reason) => [REFUSED.as_slice(), reason.as_bytes()].concat(),
    }
}

fn encode_host(s: &HostShader) -> Vec<u8> {
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory,
        memory_writes,
        view_addresses,
        heap,
        heap_writes,
        view_marks,
        host_reads,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, root_srv_bytes.len() as u32);
    for &(slot, end) in root_srv_bytes {
        word(&mut out, u32::from(slot));
        word(&mut out, end);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5,
    );
    // mac (prep115): the read marks the host sets at a draw.
    word(&mut out, host_reads.len() as u32);
    for program in host_reads.iter() {
        word(&mut out, program.len() as u32);
        for &w in program {
            word(&mut out, w);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_srv_bytes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_srv_bytes.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let memory = r.word()?;
    let n = r.word()? as usize;
    let mut host_reads = Vec::with_capacity(n.min(64));
    for _ in 0..n {
        let len = r.word()? as usize;
        host_reads.push((0..len.min(4096)).map(|_| r.word()).collect::<Option<Vec<u32>>>()?);
    }
    r.0.is_empty().then_some(Ok(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        view_marks: memory & 32 != 0,
        host_reads: std::sync::Arc::new(host_reads),
    }))
}

#[cfg(any(windows, test))]
fn encode_linked(translation: &Result<(HostShader, Option<HostShader>), String>) -> Vec<u8> {
    let (ms, ps) = match translation {
        Ok(pair) => pair,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    let ms_bytes = encode_host(ms);
    let ps_bytes = ps.as_ref().map(encode_host);
    let mut out = Vec::with_capacity(
        4 + 4 + ms_bytes.len() + 1 + ps_bytes.as_ref().map_or(0, |b| 4 + b.len()),
    );
    out.extend_from_slice(LINKED_MAGIC);
    out.extend_from_slice(&(ms_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&ms_bytes);
    match ps_bytes {
        Some(b) => {
            out.push(1);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(&b);
        }
        None => out.push(0),
    }
    out
}

#[cfg(any(windows, test))]
fn decode_linked(bytes: &[u8]) -> Option<Result<(HostShader, Option<HostShader>), String>> {
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let rest = bytes.strip_prefix(LINKED_MAGIC)?;
    let (len, rest) = rest.split_at_checked(4)?;
    let ms_len = u32::from_le_bytes(len.try_into().ok()?) as usize;
    let (ms_raw, rest) = rest.split_at_checked(ms_len)?;
    let ms = decode(ms_raw)?.ok()?;
    let (&has_ps, rest) = rest.split_first()?;
    let (ps, rest) = match has_ps {
        0 => (None, rest),
        1 => {
            let (len, rest) = rest.split_at_checked(4)?;
            let ps_len = u32::from_le_bytes(len.try_into().ok()?) as usize;
            let (ps_raw, rest) = rest.split_at_checked(ps_len)?;
            (Some(decode(ps_raw)?.ok()?), rest)
        }
        _ => return None,
    };
    rest.is_empty().then_some(Ok((ms, ps)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rounds are on wherever the locks are, `MACBOX_ATOMIC_LOCK_ROUNDS=0`
    /// turns them off, and without the locks there are none .
    #[test]
    fn lock_rounds_are_on_with_the_locks_unless_turned_off() {
        assert!(rounds_on(true, None), "on by default with the locks");
        assert!(rounds_on(true, Some("1")), "the old opt-in still works");
        assert!(!rounds_on(true, Some("0")), "0 goes back to the turns");
        assert!(!rounds_on(false, None), "no rounds without the locks");
        assert!(!rounds_on(false, Some("1")), "nor when asked for");
    }

    /// `MACBOX_BVH_MISS` changes the translation, so the cache keys on it;
    /// off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_bvh_miss() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { bvh_miss: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { bvh_miss: false, ..off }));
    }

    /// `MACBOX_DESCRIPTOR_AS_DATA` changes the translation, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_descriptor_as_data() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { descriptor_as_data: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let bvh = gdk_shader::emit::Options { bvh_miss: true, ..off };
        assert_ne!(translation_build(bvh), translation_build(gdk_shader::emit::Options { descriptor_as_data: true, ..bvh }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { descriptor_as_data: false, ..off }));
    }

    /// `MACBOX_HALVES_WHOLE_WAVE` changes translations, so the cache keys on
    /// it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_whole_wave() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { halves_whole_wave: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { halves_whole_wave: false, ..off }));
    }

    /// `MACBOX_SHADER_CLEAN` changes translations, so the cache keys on it
    /// and on which passes; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_shader_clean() {
        let off = gdk_shader::emit::Options::default();
        let all = gdk_shader::emit::Options { shader_clean: gdk_shader::emit::clean::ALL, ..off };
        let dead = gdk_shader::emit::Options { shader_clean: gdk_shader::emit::clean::DEAD, ..off };
        assert_ne!(translation_build(off), translation_build(all));
        assert_ne!(translation_build(all), translation_build(dead));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { shader_clean: 0, ..all }));
    }

    /// The whole-wave switch without its LDS part is another translation,
    /// so the cache keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_whole_wave_no_lds() {
        let on = gdk_shader::emit::Options { halves_whole_wave: true, ..Default::default() };
        let no_lds = gdk_shader::emit::Options { halves_whole_wave_no_lds: true, ..on };
        assert_ne!(translation_build(on), translation_build(no_lds));
        assert_eq!(translation_build(on), translation_build(gdk_shader::emit::Options { halves_whole_wave_no_lds: false, ..on }));
    }

    /// The form for dispatches counted in threads (`Options::thread_counts`)
    /// is another translation, so the cache keys on it; off, nothing changes.
    #[test]
    fn the_cache_keys_on_thread_counts() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { thread_counts: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { thread_counts: false, ..off }));
    }

    /// Buffer loads of the code's table (`Options::code_table_loads`) change
    /// the translation, so the cache keys on them; off, nothing changes.
    #[test]
    fn the_cache_keys_on_code_table_loads() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { code_table_loads: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { code_table_loads: false, ..off }));
    }

    /// Their range check without SOFFSET (`Options::no_code_table_soffset`)
    /// changes translations with such loads, so the cache keys on it there.
    #[test]
    fn the_cache_keys_on_no_code_table_soffset() {
        let on = gdk_shader::emit::Options { code_table_loads: true, ..Default::default() };
        let before = gdk_shader::emit::Options { no_code_table_soffset: true, ..on };
        assert_ne!(translation_build(on), translation_build(before));
        let without = |options| translation_build(gdk_shader::emit::Options { code_table_loads: false, ..options });
        assert_eq!(without(on), without(before));
    }

    /// Title-memory accesses across a page left whole
    /// (`Options::no_page_split`) change the translation, so the cache keys
    /// on them; split (the default), nothing changes.
    #[test]
    fn the_cache_keys_on_no_page_split() {
        let split = gdk_shader::emit::Options::default();
        let whole = gdk_shader::emit::Options { no_page_split: true, ..split };
        assert_ne!(translation_build(split), translation_build(whole));
        assert_eq!(translation_build(split), translation_build(gdk_shader::emit::Options { no_page_split: false, ..split }));
    }

    /// A page-table walk per title-memory access, as before
    /// (`Options::no_mem_cache`), changes the translation, so the cache keys
    /// on it; lookups reused (the default), nothing changes.
    #[test]
    fn the_cache_keys_on_no_mem_cache() {
        let reused = gdk_shader::emit::Options::default();
        let walked = gdk_shader::emit::Options { no_mem_cache: true, ..reused };
        assert_ne!(translation_build(reused), translation_build(walked));
        assert_eq!(translation_build(reused), translation_build(gdk_shader::emit::Options { no_mem_cache: false, ..reused }));
    }

    /// Every write marking its page (`Options::no_write_mark_elision`)
    /// changes the translation, so the cache keys on it; marks elided (the
    /// default), nothing changes.
    #[test]
    fn the_cache_keys_on_no_write_mark_elision() {
        let elided = gdk_shader::emit::Options::default();
        let every = gdk_shader::emit::Options { no_write_mark_elision: true, ..elided };
        assert_ne!(translation_build(elided), translation_build(every));
        let same = gdk_shader::emit::Options { no_write_mark_elision: false, ..elided };
        assert_eq!(translation_build(elided), translation_build(same));
    }

    /// Read misses left unmarked (`Options::drop_read_miss_marks`) change
    /// the translation, so the cache keys on them; marked (the D3D12
    /// backend's), nothing changes.
    #[test]
    fn the_cache_keys_on_drop_read_miss_marks() {
        let marked = gdk_shader::emit::Options::default();
        let dropped = gdk_shader::emit::Options { drop_read_miss_marks: true, ..marked };
        assert_ne!(translation_build(marked), translation_build(dropped));
        let same = gdk_shader::emit::Options { drop_read_miss_marks: false, ..marked };
        assert_eq!(translation_build(marked), translation_build(same));
    }

    /// Walked regions kept with loops a lane outside EXEC leaves only by
    /// ending (`Options::walk_keeps_stalls`) change the translation, so the
    /// cache keys on them; declined (the default), nothing changes.
    #[test]
    fn the_cache_keys_on_walk_keeps_stalls() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { walk_keeps_stalls: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(
            translation_build(off),
            translation_build(gdk_shader::emit::Options { walk_keeps_stalls: false, ..off })
        );
    }

    /// Mesh programs declaring the console's maximum primitives past their
    /// lane count (`Options::mesh_keeps_maxima`) change the translation, so
    /// the cache keys on them; clamped (the default), nothing changes.
    #[test]
    fn the_cache_keys_on_mesh_keeps_maxima() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options {
            mesh_keeps_maxima: true,
            ..off
        };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(
            translation_build(off),
            translation_build(gdk_shader::emit::Options {
                mesh_keeps_maxima: false,
                ..off
            })
        );
    }

    /// Paired console waves (`Options::paired_waves`) and their VGPR cap
    /// change the translation, so the cache keys on them; off, nothing
    /// changes, and the cap alone changes nothing.
    #[test]
    fn the_cache_keys_on_paired_waves() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { paired_waves: true, ..off };
        let capped = gdk_shader::emit::Options { paired_max_vgprs: 64, ..on };
        assert_ne!(translation_build(off), translation_build(on));
        assert_ne!(translation_build(on), translation_build(capped));
        assert_eq!(
            translation_build(off),
            translation_build(gdk_shader::emit::Options { paired_max_vgprs: 64, ..off })
        );
    }

    /// Branches on compares of scalars taken per lane, as before
    /// (`Options::per_lane_branches`), change the translation, so the cache
    /// keys on them; with the wave (the default), nothing changes.
    #[test]
    fn the_cache_keys_on_per_lane_branches() {
        let wave = gdk_shader::emit::Options::default();
        let lanes = gdk_shader::emit::Options {
            per_lane_branches: true,
            ..wave
        };
        assert_ne!(translation_build(wave), translation_build(lanes));
        assert_eq!(
            translation_build(wave),
            translation_build(gdk_shader::emit::Options {
                per_lane_branches: false,
                ..wave
            })
        );
    }

    /// The quad mask's form of a pixel program (`Options::quad_mask`) is a
    /// translation of its own, so the cache keys on it; the title's form,
    /// nothing changes.
    #[test]
    fn the_cache_keys_on_the_quad_mask() {
        let plain = gdk_shader::emit::Options::default();
        let quad = gdk_shader::emit::Options { quad_mask: true, ..plain };
        assert_ne!(translation_build(plain), translation_build(quad));
        assert_eq!(translation_build(plain), translation_build(gdk_shader::emit::Options { quad_mask: false, ..plain }));
    }

    /// Cube image operations as cubes (`Options::no_cube_arrays`) change
    /// the translation, so the cache keys on them; cube arrays (the
    /// default), nothing changes.
    #[test]
    fn the_cache_keys_on_no_cube_arrays() {
        let arrays = gdk_shader::emit::Options::default();
        let cubes = gdk_shader::emit::Options { no_cube_arrays: true, ..arrays };
        assert_ne!(translation_build(arrays), translation_build(cubes));
        assert_eq!(translation_build(arrays), translation_build(gdk_shader::emit::Options { no_cube_arrays: false, ..arrays }));
    }

    /// 16-bit gradients as before (`Options::no_g16`) change the
    /// translation, so the cache keys on them; the default, nothing.
    #[test]
    fn the_cache_keys_on_no_g16() {
        let g16 = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_g16: true, ..g16 };
        assert_ne!(translation_build(g16), translation_build(before));
        assert_eq!(translation_build(g16), translation_build(gdk_shader::emit::Options { no_g16: false, ..g16 }));
    }

    /// The frame time in place of a constant dword
    /// (`Options::frame_seconds_at`) changes the translation, so the cache
    /// keys on it and on the byte; off, nothing changes.
    #[test]
    fn the_cache_keys_on_frame_seconds() {
        let off = gdk_shader::emit::Options::default();
        let on = |at| gdk_shader::emit::Options { frame_seconds_at: Some(at), ..off };
        assert_ne!(translation_build(off), translation_build(on(20)));
        assert_ne!(translation_build(on(20)), translation_build(on(24)));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { frame_seconds_at: None, ..off }));
    }

    /// Lane-dependent inputs kept out of the values one per console wave
    /// (`Options::halves_uniform_strict`) change translations, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_uniform_strict() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { halves_uniform_strict: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { halves_uniform_strict: false, ..off }));
    }

    /// f16 results through the host's conversion (`Options::f16_host`)
    /// change translations, so the cache keys on them; off, the key is the
    /// one without.
    #[test]
    fn the_cache_keys_on_f16_host() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { f16_host: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let wide = gdk_shader::emit::Options { wide_loads: true, ..off };
        assert_ne!(translation_build(wide), translation_build(gdk_shader::emit::Options { f16_host: true, ..wide }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { f16_host: false, ..off }));
    }

    /// Quad permutations as one quad operation (`Options::quad_swap`)
    /// change translations, so the cache keys on them, apart from the f16
    /// switch's; off, the key is the one without.
    #[test]
    fn the_cache_keys_on_quad_swap() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { quad_swap: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let f16 = gdk_shader::emit::Options { f16_host: true, ..off };
        assert_ne!(translation_build(f16), translation_build(on));
        assert_ne!(translation_build(f16), translation_build(gdk_shader::emit::Options { quad_swap: true, ..f16 }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { quad_swap: false, ..off }));
    }

    /// The UAV order across 32-lane halves (`Options::halves_order`)
    /// changes translations, so the cache keys on it; off, the key is the
    /// one without it.
    #[test]
    fn the_cache_keys_on_halves_order() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { halves_order: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let strict = gdk_shader::emit::Options { halves_uniform_strict: true, ..off };
        assert_ne!(translation_build(strict), translation_build(gdk_shader::emit::Options { halves_order: true, ..strict }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { halves_order: false, ..off }));
    }

    /// Which LDS accesses of a one-wave group get barriers
    /// (`Options::lds_barriers`) changes translations, so the cache keys on
    /// it, each mode its own; as before (`Needed`), the key is the one
    /// without it.
    #[test]
    fn the_cache_keys_on_lds_barriers() {
        use gdk_shader::emit::LdsBarriers;
        let off = gdk_shader::emit::Options::default();
        let waw = gdk_shader::emit::Options {
            lds_barriers: LdsBarriers::WriteAfterWrite,
            ..off
        };
        let all = gdk_shader::emit::Options {
            lds_barriers: LdsBarriers::All,
            ..off
        };
        assert_ne!(translation_build(off), translation_build(waw));
        assert_ne!(translation_build(off), translation_build(all));
        assert_ne!(translation_build(waw), translation_build(all));
        let ordered = gdk_shader::emit::Options {
            halves_order: true,
            ..off
        };
        assert_ne!(
            translation_build(ordered),
            translation_build(gdk_shader::emit::Options {
                lds_barriers: LdsBarriers::WriteAfterWrite,
                ..ordered
            })
        );
        assert_eq!(
            translation_build(off),
            translation_build(gdk_shader::emit::Options {
                lds_barriers: LdsBarriers::Needed,
                ..off
            })
        );
    }

    /// The float shortcuts (`Options::fast_math`) change translations, so
    /// the cache keys on them; off, the key is the one without them.
    #[test]
    fn the_cache_keys_on_fast_math() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { fast_math: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let ordered = gdk_shader::emit::Options { halves_order: true, ..off };
        assert_ne!(translation_build(ordered), translation_build(gdk_shader::emit::Options { fast_math: true, ..ordered }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { fast_math: false, ..off }));
    }

    /// The first lane handed over at one barrier
    /// (`Options::halves_fast_first`) changes translations, so the cache
    /// keys on it; off, the key is the one without it.
    #[test]
    fn the_cache_keys_on_halves_fast_first() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { halves_fast_first: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let fast = gdk_shader::emit::Options { fast_math: true, ..off };
        assert_ne!(translation_build(fast), translation_build(gdk_shader::emit::Options { halves_fast_first: true, ..fast }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { halves_fast_first: false, ..off }));
    }

    /// No flush of values that cannot be denormals (`Options::fast_flush`)
    /// changes translations, so the cache keys on it; off, the key is the
    /// one without it.
    #[test]
    fn the_cache_keys_on_fast_flush() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { fast_flush: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        let fast = gdk_shader::emit::Options { fast_math: true, ..off };
        assert_ne!(translation_build(fast), translation_build(gdk_shader::emit::Options { fast_flush: true, ..fast }));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { fast_flush: false, ..off }));
    }

    /// The IEEE division steps refused (`Options::no_ieee_div`) change
    /// translations, so the cache keys on it; the default keeps the key
    /// without it.
    #[test]
    fn the_cache_keys_on_no_ieee_div() {
        let lowered = gdk_shader::emit::Options::default();
        let refused = gdk_shader::emit::Options { no_ieee_div: true, ..lowered };
        assert_ne!(translation_build(lowered), translation_build(refused));
        assert_eq!(translation_build(lowered), translation_build(gdk_shader::emit::Options { no_ieee_div: false, ..lowered }));
    }

    /// Fused f16 multiply-adds as before (`Options::no_f16_fused_odd`)
    /// change translations, so the cache keys on it; the default keeps the
    /// key without it.
    #[test]
    fn the_cache_keys_on_no_f16_fused_odd() {
        let odd = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_f16_fused_odd: true, ..odd };
        assert_ne!(translation_build(odd), translation_build(before));
        assert_eq!(translation_build(odd), translation_build(gdk_shader::emit::Options { no_f16_fused_odd: false, ..odd }));
    }

    /// Normalized codes in integers (`Options::no_float_norm`) change
    /// translations, so the cache keys on it; the default keeps the key
    /// without it.
    #[test]
    fn the_cache_keys_on_no_float_norm() {
        let float = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_float_norm: true, ..float };
        assert_ne!(translation_build(float), translation_build(before));
        assert_eq!(translation_build(float), translation_build(gdk_shader::emit::Options { no_float_norm: false, ..float }));
    }

    /// BVH node tests as before (`Options::no_bvh_node_guard`) change
    /// translations, so the cache keys on it; the default keeps the key
    /// without it.
    #[test]
    fn the_cache_keys_on_no_bvh_node_guard() {
        let guard = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_bvh_node_guard: true, ..guard };
        assert_ne!(translation_build(guard), translation_build(before));
        assert_eq!(translation_build(guard), translation_build(gdk_shader::emit::Options { no_bvh_node_guard: false, ..guard }));
    }

    /// The longer box test of BVH nodes (`Options::no_bvh_short_box`)
    /// changes translations, so the cache keys on it; the default keeps the
    /// key without it.
    #[test]
    fn the_cache_keys_on_no_bvh_short_box() {
        let short = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_bvh_short_box: true, ..short };
        assert_ne!(translation_build(short), translation_build(before));
        assert_eq!(translation_build(short), translation_build(gdk_shader::emit::Options { no_bvh_short_box: false, ..short }));
    }

    /// Reads through the last fresh lookup of their page
    /// (`Options::bvh_record_lookup`) change translations, so the cache
    /// keys on it; the default keeps the key without it.
    #[test]
    fn the_cache_keys_on_bvh_record_lookup() {
        let off = gdk_shader::emit::Options::default();
        let on = gdk_shader::emit::Options { bvh_record_lookup: true, ..off };
        assert_ne!(translation_build(off), translation_build(on));
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { bvh_record_lookup: false, ..off }));
    }

    /// Title-memory loads a dword a call (`Options::no_wide_memory`) change
    /// translations only with four-dword loads, so the cache keys on it
    /// there; the default keeps the key without it.
    #[test]
    fn the_cache_keys_on_no_wide_memory() {
        let wide = gdk_shader::emit::Options { wide_loads: true, ..Default::default() };
        let narrow = gdk_shader::emit::Options { no_wide_memory: true, ..wide };
        assert_ne!(translation_build(wide), translation_build(narrow));
        let off = gdk_shader::emit::Options::default();
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { no_wide_memory: true, ..off }));
    }

    /// Box nodes answered by Metal ray queries (`Options::hw_rays`) change
    /// translations, so the cache keys on the form and the mask rule; off,
    /// nothing, and the mask rule alone neither.
    #[test]
    fn the_cache_keys_on_hw_rays() {
        use gdk_shader::rays::HwRays;
        let off = gdk_shader::emit::Options::default();
        let of = |hw_rays, hw_rays_mask| translation_build(gdk_shader::emit::Options { hw_rays, hw_rays_mask, ..off });
        assert_eq!(translation_build(off), of(HwRays::Off, true));
        let keys = [
            translation_build(off),
            of(HwRays::Auto, false),
            of(HwRays::Auto, true),
            of(HwRays::First, false),
            of(HwRays::First, true),
            of(HwRays::All, false),
            of(HwRays::All, true),
        ];
        for (i, a) in keys.iter().enumerate() {
            assert!(keys[i + 1..].iter().all(|b| a != b));
        }
    }

    /// Wrapping wide title-memory loads in one call
    /// (`Options::bvh_wide_shift`) change translations only where title
    /// memory is read four dwords a call, so the cache keys on it there;
    /// off, the key is the one without.
    #[test]
    fn the_cache_keys_on_bvh_wide_shift() {
        let wide = gdk_shader::emit::Options { wide_loads: true, ..Default::default() };
        let shift = gdk_shader::emit::Options { bvh_wide_shift: true, ..wide };
        assert_ne!(translation_build(wide), translation_build(shift));
        assert_eq!(translation_build(wide), translation_build(gdk_shader::emit::Options { bvh_wide_shift: false, ..wide }));
        let off = gdk_shader::emit::Options::default();
        assert_eq!(translation_build(off), translation_build(gdk_shader::emit::Options { bvh_wide_shift: true, ..off }));
        let narrow = gdk_shader::emit::Options { no_wide_memory: true, ..wide };
        assert_eq!(translation_build(narrow), translation_build(gdk_shader::emit::Options { bvh_wide_shift: true, ..narrow }));
    }

    /// Minimums and maximums as before (`Options::no_fast_min_max`) change
    /// translations, so the cache keys on it; the new forms (the default)
    /// keep the key without it.
    #[test]
    fn the_cache_keys_on_no_fast_min_max() {
        let new = gdk_shader::emit::Options::default();
        let old = gdk_shader::emit::Options { no_fast_min_max: true, ..new };
        assert_ne!(translation_build(new), translation_build(old));
        let flush = gdk_shader::emit::Options { fast_flush: true, ..new };
        assert_ne!(translation_build(flush), translation_build(gdk_shader::emit::Options { no_fast_min_max: true, ..flush }));
    }

    /// Class tests with a constant mask as before (`Options::no_class_runs`)
    /// change translations, so the cache keys on them; the default, nothing.
    #[test]
    fn the_cache_keys_on_no_class_runs() {
        let runs = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_class_runs: true, ..runs };
        assert_ne!(translation_build(runs), translation_build(before));
    }

    /// Mask joins refused as before (`Options::no_mask_join_dead`) change
    /// which programs translate, so the cache keys on it.
    #[test]
    fn the_cache_keys_on_no_mask_join_dead() {
        let joined = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_mask_join_dead: true, ..joined };
        assert_ne!(translation_build(joined), translation_build(before));
    }

    /// Helper lanes' answers as before (`Options::no_helper_waves`) change
    /// translations, so the cache keys on it.
    #[test]
    fn the_cache_keys_on_no_helper_waves() {
        let own = gdk_shader::emit::Options::default();
        let before = gdk_shader::emit::Options { no_helper_waves: true, ..own };
        assert_ne!(translation_build(own), translation_build(before));
    }

    /// Native 64-bit image maxima and minima
    /// (`Options::native_image_minmax`) change translations that would have
    /// locks, so the cache keys on it there.
    #[test]
    fn the_cache_keys_on_native_image_minmax() {
        let with = |atomic_locks, native_image_minmax| {
            translation_build(gdk_shader::emit::Options { atomic_locks, native_image_minmax, ..Default::default() })
        };
        assert_ne!(with(true, true), with(true, false));
        assert_eq!(with(false, true), with(false, false));
    }

    /// The short reciprocal (`Options::short_rcp`) changes translations, so
    /// the cache keys on it: a cache made on one GPU family gives another
    /// the plain division.
    #[test]
    fn the_cache_keys_on_short_rcp() {
        let with = |short_rcp| translation_build(gdk_shader::emit::Options { short_rcp, ..Default::default() });
        assert_ne!(with(true), with(false));
    }

    /// The pass that keeps no old register values nothing reads
    /// (`Options::need_pass`) changes translations, so the cache keys on it.
    #[test]
    fn the_cache_keys_on_the_need_pass() {
        let with = |need_pass| translation_build(gdk_shader::emit::Options { need_pass, ..Default::default() });
        assert_ne!(with(true), with(false));
    }

    /// Each kind of mark left out (mac, prep115: `MACBOX_READ_MARKS=0`,
    /// `MACBOX_WRITE_MARKS=0`), and read marks left to the host
    /// (`MACBOX_READ_MARKS=host`, `verify`), change translations, so the
    /// cache keys on each apart; both kept in the shader, the key is the
    /// one before the switches.
    #[test]
    fn the_cache_keys_on_the_marks_left_out() {
        let marks = gdk_shader::emit::Options { view_marks: true, ..Default::default() };
        let no_read = gdk_shader::emit::Options { no_read_marks: true, ..marks };
        let no_write = gdk_shader::emit::Options { no_write_marks: true, ..marks };
        let neither = gdk_shader::emit::Options { no_read_marks: true, ..no_write };
        let host = gdk_shader::emit::Options { host_read_marks: true, ..marks };
        let verify = gdk_shader::emit::Options { read_marks_verify: true, ..host };
        let keys = [marks, no_read, no_write, neither, host, verify].map(translation_build);
        for i in 0..keys.len() {
            for j in i + 1..keys.len() {
                assert_ne!(keys[i], keys[j], "{i} and {j}");
            }
        }
        assert_eq!(marks_key(*build(), marks), *build(), "both kept: the key before the switches");
        let lone_verify = gdk_shader::emit::Options { read_marks_verify: true, ..marks };
        assert_eq!(translation_build(lone_verify), translation_build(marks), "verify alone is nothing");
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            root_srv_bytes: vec![(1, 48), (5, 16384)],
            memory: true,
            memory_writes: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            view_marks: true,
            // mac (prep115): slot 3 + user dword 2, and user dword 9 >> 5.
            host_reads: std::sync::Arc::new(vec![vec![0, 3, 1, 2, 2], vec![1, 9, 0, 5, 9]]),
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("unsupported".to_owned())
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// A translator that panics leaves nothing on disk, and no lock that
    /// the next translation of the container trips over: it is translated
    /// and stored then (a run after a fix, say).
    #[test]
    fn a_panic_in_a_translation_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let translate = |works: bool| {
            let translate = move |_: &[u8]| if works { Ok(shader()) } else { panic!("asked to by a test") };
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cached(&cache, &[7; 32], b"container", translate)))
        };
        assert!(translate(false).is_err());
        assert!(walk(dir.path()).is_empty(), "an entry for a panic");
        assert_eq!(translate(true).unwrap(), (Ok(shader()), false));
        assert_eq!(translate(false).unwrap(), (Ok(shader()), true), "from the cache");
    }

    /// A translation whose entry cannot be written (the cache folder is
    /// a file now) is handed back as it was made, not made again.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    /// The key's parts: a change to any of them (the translator's sources,
    /// this file's encoding, the loop limit, the host's wave width) makes
    /// another key, so no entry written before it is read.
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = key("0123456789abcdef", b"encoding", 1 << 20, false);
        assert_eq!(k, key("0123456789abcdef", b"encoding", 1 << 20, false));
        assert_ne!(k, key("fedcba9876543210", b"encoding", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding.", 1 << 20, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 19, false));
        assert_ne!(k, key("0123456789abcdef", b"encoding", 1 << 20, true));
        assert_eq!(
            *build(),
            key(
                gdk_shader::SOURCE_HASH,
                ENCODING,
                gdk_shader::emit::loop_limit(),
                host_wave32()
            )
        );
        // Half-local reads (`MACBOX_HALVES_LOCAL=1`) and shared LDS in
        // halves (`MACBOX_HALVES_SHARED_LDS=1`) are entries of their own
        // in every combination; off, the key is what it was without them.
        for n in 0..8u8 {
            let (l, b, w) = (n & 1 != 0, n & 2 != 0, n & 4 != 0);
            let keys: std::collections::HashSet<[u8; 32]> =
                [[false, false], [true, false], [false, true], [true, true]]
                    .map(|local| options_key(&k, l, [false; 2], b, w, local))
                    .into();
            assert_eq!(keys.len(), 4);
        }
        let mut narrow = blake3::Hasher::new();
        narrow.update(&k);
        narrow.update(b"narrow waves");
        assert_eq!(
            options_key(&k, false, [false; 2], false, true, [false, false]),
            *narrow.finalize().as_bytes()
        );
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    #[test]
    fn linked_translations_round_trip_and_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let mut ms = shader();
        ms.stage = HwStage::Ms;
        let ps = shader();

        let bytes = encode_linked(&Ok((ms.clone(), Some(ps.clone()))));
        assert_eq!(decode_linked(&bytes), Some(Ok((ms.clone(), Some(ps.clone())))));
        assert_eq!(decode_linked(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode_linked(&encode_linked(&Ok((ms.clone(), None)))), Some(Ok((ms.clone(), None))));

        let runs = AtomicU64::new(0);
        let translate = || {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok((ms.clone(), Some(ps.clone())))
        };
        let key_a = linked_key(&[7; 32], &[1; 32], Some(&[2; 32]), 0);
        assert_eq!(cached_linked(&cache, &key_a, translate).1, false);
        assert_eq!(cached_linked(&cache, &key_a, translate).1, true);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_ne!(key_a, linked_key(&[7; 32], &[1; 32], Some(&[2; 32]), 1));
        assert_ne!(key_a, linked_key(&[7; 32], &[1; 32], None, 0));
    }
}
