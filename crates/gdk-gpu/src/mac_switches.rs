//! The Mac line's translation switches (`gdk_shader::emit::Options`,
//! `lower::mac` there): read once from the environment, and part of the
//! shader cache key ([`key`], used by `shader_cache`), so translations made
//! with and without one never mix. The rules are here, outside the
//! Windows-only shader cache, so that their tests run on any host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;

/// Whether pixel programs that ask for the depth test before the shader
/// get DXIL's early depth-stencil flag
/// (`gdk_shader::emit::Options::early_depth`): by default under Wine
/// (`wine`). `MACBOX_EARLY_DEPTH=0` or `1` overrides.
pub(crate) fn early_depth(wine: bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_EARLY_DEPTH").ok().as_deref(), wine);
        tracing::info!(
            on,
            "MACBOX_EARLY_DEPTH: pixel programs that ask for the depth test first get the early depth-stencil flag"
        );
        on
    })
}

/// Whether a GPU copy into one level or slice of a Metal texture keeps
/// only that subresource from uploads of title memory
/// (`crate::metal::texture::MetalTexture::gpu_wrote_sub`): by default.
/// `MACBOX_COPIED_LEVELS=0`: any copy into a texture keeps all of it from
/// uploads, as before. Not a translation switch.
pub(crate) fn copied_levels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_COPIED_LEVELS").ok().as_deref(), true);
        if !on {
            tracing::info!("MACBOX_COPIED_LEVELS=0: a copy into any level of a Metal texture keeps all of it from uploads");
        }
        on
    })
}

/// Whether a Metal texture keeps the texels it uploaded from pages the
/// title has unmapped since (`crate::metal::texture`), until they are
/// mapped again: by default. `MACBOX_KEEP_UNMAPPED_TEXELS=0`: zeros are
/// uploaded over them, as before. Not a translation switch.
pub(crate) fn keep_unmapped_texels() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_KEEP_UNMAPPED_TEXELS").ok().as_deref(), true);
        if !on {
            tracing::info!("MACBOX_KEEP_UNMAPPED_TEXELS=0: zeros are uploaded over the texels of pages a title unmaps");
        }
        on
    })
}

/// Whether the memory a list was recorded in goes on to the next
/// (`crate::metal::stream`): by default. `MACBOX_STREAM_REUSE=0`: each
/// recording grows its own from nothing, as before. Not a translation switch.
pub(crate) fn stream_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_STREAM_REUSE").ok().as_deref(), true);
        if !on {
            tracing::info!("MACBOX_STREAM_REUSE=0: each list recorded grows its command stream from nothing");
        }
        on
    })
}

/// Whether a compute dispatch of no groups is recorded like any other, as
/// before (`MACBOX_EMPTY_DISPATCHES=1`): it ends the render pass it comes in,
/// runs the clears that wait and can bring a barrier, all for no work. By
/// default it is left out (`crate::list::metal`). Not a translation switch.
#[cfg(windows)]
pub(crate) fn empty_dispatches() -> bool {
    #[cfg(test)]
    if EMPTY_DISPATCHES_HERE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_EMPTY_DISPATCHES").ok().as_deref().map(str::trim), false);
        if on {
            tracing::info!("MACBOX_EMPTY_DISPATCHES=1: compute dispatches of no groups are recorded, and end the pass they come in");
        }
        on
    })
}

/// Whether the threads' address caches keep spans that are buffers of their
/// own too, as before (`MACBOX_OWN_SPAN_CACHE=1`): after a range over two
/// wraps, one inside a single wrap then gets the span's GPU address and not
/// the wrap's (`crate::metal::memory::WrapCacheGuard`). Not a translation
/// switch.
#[cfg(windows)]
pub(crate) fn own_span_cache() -> bool {
    #[cfg(test)]
    if OWN_SPAN_CACHE_HERE.get() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_OWN_SPAN_CACHE").ok().as_deref().map(str::trim), false);
        if on {
            tracing::info!("MACBOX_OWN_SPAN_CACHE=1: a range in one wrap of title memory may get the address of a span over two");
        }
        on
    })
}

/// Whether an indirect call waits for unfinished work that may have written
/// its arguments at another GPU address (`crate::metal::two_addresses::Order`):
/// by default. `MACBOX_ORDER_ARGUMENTS=0`: not, as before. Not a translation
/// switch.
#[cfg(windows)]
pub(crate) fn order_arguments() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_ORDER_ARGUMENTS").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_ORDER_ARGUMENTS=0: indirect calls may read arguments older than the work before them wrote");
        }
        on
    })
}

#[cfg(all(test, windows))]
thread_local! {
    /// [`empty_dispatches`] is on for lists this thread records.
    pub(crate) static EMPTY_DISPATCHES_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`own_span_cache`] is on for the addresses this thread looks up.
    pub(crate) static OWN_SPAN_CACHE_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether what recording threads share is in parts (`crate::parts`): by
/// default. `MACBOX_SPLIT_LOCKS=0`: one lock for all threads, as before.
/// Not a translation switch.
pub(crate) fn split_locks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_SPLIT_LOCKS").ok().as_deref(), true);
        if !on {
            tracing::info!("MACBOX_SPLIT_LOCKS=0: threads that record at once share one lock each time, not one in parts");
        }
        on
    })
}

/// Which lanes stay out of the lock loop of a 64-bit image atomic
/// (`gdk_shader::emit::Options::atomic_lock_helpers` and
/// `atomic_lock_keys`; they act only where atomic locks are on): by default
/// under Wine (`wine`) both the helper lanes of pixel programs and the lanes
/// whose `umax` key is below the texel's. `MACBOX_ATOMIC_LOCK_WRITERS=0`:
/// every lane takes the lock, as before; `helpers`: only helper lanes stay
/// out; `1`: both, anywhere.
pub(crate) fn lock_writers(wine: bool) -> [bool; 2] {
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_ATOMIC_LOCK_WRITERS").ok();
        let [helpers, keys] = writers(value.as_deref(), wine);
        tracing::info!(
            helpers,
            keys,
            "MACBOX_ATOMIC_LOCK_WRITERS: lanes that cannot change the texel stay out of the lock loop of 64-bit image atomics"
        );
        [helpers, keys]
    })
}

/// Which parts of the quicker heap sync are on (`crate::descriptor::sync_heaps`
/// makes 25,000 to 40,000 host descriptor slots again in a world frame, on
/// the submitting thread): the heap census in hash maps
/// (`crate::census_maps`), and buffer shader views made from one lookup
/// (`crate::descriptor::host`, "quick"). By default both under Wine (`wine`
/// says whether; asked once), where a frame's CPU part is the cost.
/// `MACBOX_QUICK_SYNC=0`: neither, as before; `maps` or `views`: that part
/// alone; `1`: both, anywhere. Neither changes what a slot shows.
///
/// mac: `MACBOX_AB=MACBOX_QUICK_SYNC` (`crate::ab`) flips the views part
/// only (read once a heap sync pass); the maps are how a census is made.
pub(crate) fn quick_sync(wine: impl Fn() -> bool) -> [bool; 2] {
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    let [maps, views] = *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_QUICK_SYNC").ok();
        let [maps, views] = quick(value.as_deref(), wine());
        tracing::info!(
            maps,
            views,
            "MACBOX_QUICK_SYNC: the heap census in hash maps, buffer shader views of a heap sync made from one lookup"
        );
        [maps, views]
    });
    [maps, crate::ab::flag("MACBOX_QUICK_SYNC", views, |v| quick(Some(v), wine())[1])]
}

/// [`quick_sync`]'s rule: census maps, views.
fn quick(value: Option<&str>, default: bool) -> [bool; 2] {
    match value {
        Some("maps") => [true, false],
        Some("views") => [false, true],
        value => [setting(value, default); 2],
    }
}

/// Whether a compute group of one console wave that shares LDS in a way
/// barriers at its common blocks cannot order by themselves gets the finer
/// order of `gdk_shader::emit::lower::lds_order`
/// (`gdk_shader::emit::Options::lds_order`; `internal notes`,
/// "Shared LDS"): only with `MACBOX_HALVES_LDS_ORDER=1`
/// (`tools/macos/run.sh` turns it on). Exact where it applies; a program
/// it cannot order stays refused, or runs unsynced with
/// `MACBOX_HALVES_SHARED_LDS=1`. Its barriers sync the group and fence
/// group-shared memory, which is all LDS needs; they order no UAV.
pub(crate) fn lds_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_LDS_ORDER").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_LDS_ORDER=1: one-wave64 groups that share LDS get group barriers where every lane runs, when that orders the LDS exactly"
            );
        }
        on
    })
}

/// Which LDS accesses of a compute group of one console wave, run as
/// several narrower host waves, get group barriers between them
/// (`gdk_shader::emit::Options::lds_barriers`; the barriers of narrow waves
/// and of `MACBOX_HALVES_LDS_ROUNDS`): by default also a write after a
/// write (`waw`), which the console's lockstep orders and two 32-lane host
/// waves land in either order. `MACBOX_SPLIT_LDS_BARRIERS=needed` (or `0`):
/// only a read after a write and a write after a read, as before; `all`:
/// before every LDS access that follows another, for bisecting.
pub(crate) fn lds_barriers() -> gdk_shader::emit::LdsBarriers {
    static MODE: OnceLock<gdk_shader::emit::LdsBarriers> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = lds_barriers_rule(std::env::var("MACBOX_SPLIT_LDS_BARRIERS").ok().as_deref());
        tracing::info!(
            ?mode,
            "MACBOX_SPLIT_LDS_BARRIERS: which LDS accesses of one-wave groups split into 32-lane host waves get group barriers"
        );
        mode
    })
}

/// [`lds_barriers`]' rule.
fn lds_barriers_rule(value: Option<&str>) -> gdk_shader::emit::LdsBarriers {
    use gdk_shader::emit::LdsBarriers;
    match value.map(str::trim) {
        Some("0" | "needed") => LdsBarriers::Needed,
        Some("all") => LdsBarriers::All,
        _ => LdsBarriers::WriteAfterWrite,
    }
}

#[cfg(test)]
mod lds_barriers_tests {
    use super::lds_barriers_rule;
    use gdk_shader::emit::LdsBarriers;

    #[test]
    fn a_write_after_a_write_is_ordered_unless_asked_not_to() {
        for waw in [None, Some(""), Some("1"), Some("waw"), Some("yes")] {
            assert_eq!(
                lds_barriers_rule(waw),
                LdsBarriers::WriteAfterWrite,
                "{waw:?}"
            );
        }
        for needed in [Some("0"), Some("needed"), Some(" needed ")] {
            assert_eq!(lds_barriers_rule(needed), LdsBarriers::Needed, "{needed:?}");
        }
        assert_eq!(lds_barriers_rule(Some("all")), LdsBarriers::All);
    }
}

/// Whether a lane read across the two 32-lane halves of a console wave64,
/// in a block every lane runs once, is handed over through group-shared
/// memory at a group barrier (`gdk_shader::emit::lower::exchange`,
/// `gdk_shader::emit::Options::halves_exchange`;
/// `internal notes`): only with `MACBOX_HALVES_EXCHANGE=1`.
/// Exact where it applies; a read it does not cover stays refused, or is
/// answered by the reader's half with `MACBOX_HALVES_LOCAL=1`.
pub(crate) fn exchange() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_EXCHANGE").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_EXCHANGE=1: lane reads across 32-lane halves are handed over through group-shared memory where every lane runs"
            );
        }
        on
    })
}

/// Whether, in a program in halves with half-local reads
/// (`MACBOX_HALVES_LOCAL=1`), a read across the halves is handed over the
/// way macOS port does it (its and;
/// `gdk_shader::emit::Options::halves_across`) before it is answered
/// from the reader's own half: only with `MACBOX_HALVES_ACROSS=1`. This
/// line's own exchange (`MACBOX_HALVES_EXCHANGE=1`) still comes first.
/// Unset, a translation with half-local reads is what it was before that
/// hand-over was merged; without half-local reads the hand-over is always
/// made, as in macOS port, where the read would otherwise be refused.
pub(crate) fn across() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_ACROSS").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_ACROSS=1: reads across 32-lane halves are handed over where every lane of the group runs together, before half-local reads answer them"
            );
        }
        on
    })
}

/// Whether a compute group of one console wave that shares LDS across the
/// rounds of a loop, with lanes that leave the program before it, gets
/// group barriers where every thread that has not ended meets
/// (`gdk_shader::emit::lower::lds_rounds`,
/// `gdk_shader::emit::Options::lds_rounds`): only with `MACBOX_HALVES_LDS_ROUNDS=1`. Exact for the LDS where it applies; a program it
/// does not order stays as it was (refused, or raced with
/// `MACBOX_HALVES_SHARED_LDS=1`). It rests on a thread that has ended not
/// holding up a group barrier, measured on D3DMetal.
pub(crate) fn lds_rounds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_LDS_ROUNDS").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_LDS_ROUNDS=1: one-wave64 groups that share LDS across loop rounds get group barriers where every thread that has not ended meets, when that orders the LDS exactly"
            );
        }
        on
    })
}

/// Whether a wave64 compute program of more than 32 threads that
/// loads a UAV after a UAV store with no group barrier between gets group
/// barriers where every lane of the group runs together
/// (`gdk_shader::emit::Options::halves_order`): only with
/// `MACBOX_HALVES_ORDER=1`. The console wave's lockstep orders such a load
/// after another lane's store; two 32-lane host waves do not. The programs
/// that have it are logged at translation either way ("UAV order across
/// 32-lane halves").
pub(crate) fn halves_order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_ORDER").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_ORDER=1: wave64 compute programs that load a UAV after another lane's store get group barriers where every lane runs together"
            );
        }
        on
    })
}

/// After staged-copy's `FAST_MATH` (upstream, `fork/gdk-shader-speed.patch`):
/// whether the float lowering leaves out what a known operand makes
/// unnecessary (`gdk_shader::emit::Options::fast_math`): the signed-zero
/// fix-up of a minimum or maximum of one value twice or with a constant that
/// is no zero, the flush of the other operand where that constant beats every
/// denormal, and the zero tests of a legacy multiply with a constant, of a
/// square, or of a positive constant times a value converted from an integer.
/// On by default on native Metal (`MACBOX_GPU=metal`; override with
/// `MACBOX_FAST_MATH=0`). The same results, bit for bit.
pub(crate) fn fast_math() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(
            std::env::var("MACBOX_FAST_MATH").ok().as_deref(),
            !cfg!(test) && metal_default(),
        );
        if on {
            tracing::info!(
                "MACBOX_FAST_MATH=1: minimum, maximum and legacy multiply leave out the fix-ups a known operand makes unnecessary"
            );
        }
        on
    })
}

/// Whether the halves walk (`MACBOX_HALVES_WALK`) walks a region even where
/// a lane outside the EXEC its skip tested is held in a loop it leaves only
/// by the iteration limit ending its program, as before
/// (`gdk_shader::emit::Options::walk_keeps_stalls`):
/// `MACBOX_WALK_STALL_GUARD=0`. By default such a form is declined and the
/// program translated as without the walk. For an A/B.
pub(crate) fn walk_keeps_stalls() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !setting(std::env::var("MACBOX_WALK_STALL_GUARD").ok().as_deref().map(str::trim), true);
        if on {
            tracing::info!("MACBOX_WALK_STALL_GUARD=0: the halves walk keeps regions with loops a lane outside EXEC leaves only by ending, as before");
        }
        on
    })
}

/// Whether a depth bias meant for 16-bit depth is scaled for the 32-bit
/// float depth that stands in for it (`crate::resource::pc_format`,
/// `GraphicsState::host_rasterizer`); `MACBOX_D16_BIAS_SCALE=0` gives the
/// host the title's number, as before.
#[cfg(windows)]
pub(crate) fn d16_bias_scale() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_D16_BIAS_SCALE").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_D16_BIAS_SCALE=0: depth biases for 16-bit depth count in 32-bit float steps, as before");
        }
        on
    })
}

/// Whether Metal samplers carry their LOD bias where converted shaders do
/// not apply it (Apple 10 and later, `crate::metal::Metal::native_lod_bias`):
/// by default. `MACBOX_METAL_LOD_BIAS=0`: it is lost there, as before.
#[cfg(windows)]
pub(crate) fn metal_lod_bias() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_unless_zero(std::env::var("MACBOX_METAL_LOD_BIAS").ok().as_deref());
        if !on {
            tracing::info!("MACBOX_METAL_LOD_BIAS=0: sampler LOD biases are not given to Metal samplers");
        }
        on
    })
}

/// Whether a pending clear becomes the load action of a pass smaller than
/// its target, which clears only part of it, as before:
/// `MACBOX_METAL_CLEAR_FOLD_ANY_SIZE=1`. By default such a clear gets a
/// pass of its own. For an A/B.
#[cfg(windows)]
pub(crate) fn clear_fold_any_size() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_METAL_CLEAR_FOLD_ANY_SIZE").ok().as_deref().map(str::trim), false);
        if on {
            tracing::info!("MACBOX_METAL_CLEAR_FOLD_ANY_SIZE=1: clears join passes smaller than their target, as before");
        }
        on
    })
}

/// Whether a clear of part of a render target that no compute clear can
/// write, or of part of a depth-stencil texture, clears only the given
/// rectangles (`metal-bridge.sh::K_CLEAR_RECT`): by default.
/// `MACBOX_METAL_RECT_CLEARS=0` clears the whole target, as before.
#[cfg(windows)]
pub(crate) fn rect_clears() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_METAL_RECT_CLEARS").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_METAL_RECT_CLEARS=0: clears of part of a depth target, or of a target shaders cannot write, clear all of it, as before");
        }
        on
    })
}

/// Whether an indirect rectangle list of several records (or a count) is
/// drawn, each record's rectangles expanded on the GPU;
/// `MACBOX_METAL_RECT_INDIRECT_RECORDS=0` drops it and draws only those of
/// one record, as before.
#[cfg(windows)]
pub(crate) fn rect_indirect_records() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_METAL_RECT_INDIRECT_RECORDS").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_METAL_RECT_INDIRECT_RECORDS=0: indirect rectangle lists of several records are dropped, as before");
        }
        on
    })
}

/// Whether copies between a buffer and a depth-stencil texture's stencil
/// plane are made; `MACBOX_METAL_STENCIL_COPY=0` drops them, as before.
#[cfg(windows)]
pub(crate) fn stencil_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_METAL_STENCIL_COPY").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_METAL_STENCIL_COPY=0: buffer copies of stencil planes are dropped, as before");
        }
        on
    })
}

/// Whether the descriptors waiting for a texture's upload are taken for a
/// submission before the uploads are (`crate::descriptor::metal::take_late`):
/// the default. `MACBOX_LATE_FIRST=0` takes them after, as before: one made
/// in between could reach the GPU ahead of its texture's first upload.
#[cfg(windows)]
pub(crate) fn late_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_LATE_FIRST").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_LATE_FIRST=0: waiting descriptors are taken after the uploads, as before");
        }
        on
    })
}

/// Whether a mesh program declares the maximum primitives of the
/// console's metadata even where that is more than its group's lanes, as
/// before (`gdk_shader::emit::Options::mesh_keeps_maxima`):
/// `MACBOX_MESH_CLAMP=0`. By default it declares no more primitives than
/// lanes, since a lane writes only its own primitive and the slots past the
/// lanes were never written. For an A/B.
pub(crate) fn mesh_keeps_maxima() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !setting(std::env::var("MACBOX_MESH_CLAMP").ok().as_deref().map(str::trim), true);
        if on {
            tracing::info!("MACBOX_MESH_CLAMP=0: mesh programs declare the console's maximum primitives even past their lane count, as before");
        }
        on
    })
}

/// Whether a wave64 compute program no exact form takes runs each console
/// wave in one 32-lane host wave, each host thread running console lanes
/// `n` and `n + 32` (`gdk_shader::emit::Options::paired_waves`, after
/// srt54558's fork): `MACBOX_PAIRED_WAVES=1`. Off by default: each thread
/// holds two lanes' registers; without it such programs keep half-local
/// reads (each 32-lane half answering for itself).
pub(crate) fn paired_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_PAIRED_WAVES").ok().as_deref().map(str::trim), false);
        if on {
            tracing::info!(
                max_vgprs = paired_max_vgprs(),
                "MACBOX_PAIRED_WAVES=1: wave64 compute programs no exact form takes run each console wave in one 32-lane host wave"
            );
        }
        on
    })
}

/// With [`paired_waves`]: programs of more VGPRs than this keep half-local
/// reads instead of pairing (`gdk_shader::emit::Options::paired_max_vgprs`):
/// `MACBOX_PAIRED_MAX_VGPRS=<n>`; unset, empty or `0`: no cap (the default).
pub(crate) fn paired_max_vgprs() -> u16 {
    static MAX: OnceLock<u16> = OnceLock::new();
    *MAX.get_or_init(|| paired_cap(std::env::var("MACBOX_PAIRED_MAX_VGPRS").ok().as_deref()))
}

/// [`paired_max_vgprs`]'s rule: a number of VGPRs, anything else no cap.
fn paired_cap(value: Option<&str>) -> u16 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(0)
}

/// After staged-copy's `FAST_EXCHANGE` (upstream, `fork/gdk-shader-speed.patch`,
/// the fused pair exchange): whether, with `MACBOX_HALVES_WHOLE_WAVE=1`, a
/// first-lane read under a narrowed EXEC is handed over across the 32-lane
/// halves at one group barrier, each half's ballot and its own first lane's
/// value together, instead of two (`gdk_shader::emit::Options::halves_fast_first`).
/// On by default on native Metal (`MACBOX_GPU=metal`; override with
/// `MACBOX_HALVES_FAST_FIRST=0`). The same value.
pub(crate) fn fast_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(
            std::env::var("MACBOX_HALVES_FAST_FIRST").ok().as_deref(),
            !cfg!(test) && metal_default(),
        );
        if on {
            tracing::info!(
                "MACBOX_HALVES_FAST_FIRST=1: a first-lane read under a narrowed EXEC is handed over across the halves at one barrier"
            );
        }
        on
    })
}

/// Whether the console's flush of 32-bit denormals is left out where the
/// value cannot be one (`gdk_shader::emit::Options::fast_flush`): the
/// result of a minimum, maximum or median, after an output modifier, a
/// flushed value clamped, a converted integer, a constant. On by default on
/// native Metal (`MACBOX_GPU=metal`; override with `MACBOX_FAST_FLUSH=0`).
/// With it the lowering also takes the host to read denormals as zeros in
/// float compares and adds and to flush its float results' denormals, as
/// Apple GPUs do, unless `MACBOX_FAST_MIN_MAX=0` ([`no_fast_min_max`]):
/// the same results, bit for bit, on such a host. `MACBOX_FAST_FLUSH=0` is
/// the form that holds on any host.
pub(crate) fn fast_flush() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(
            std::env::var("MACBOX_FAST_FLUSH").ok().as_deref(),
            !cfg!(test) && metal_default(),
        );
        if on {
            tracing::info!(
                "MACBOX_FAST_FLUSH=1: values that cannot be denormals are not flushed again"
            );
        }
        on
    })
}

/// Whether float minimums, maximums, medians and the console's flush are
/// lowered as before (`gdk_shader::emit::Options::no_fast_min_max`):
/// `MACBOX_FAST_MIN_MAX=0`. By default, with `MACBOX_FAST_FLUSH`, the
/// lowering takes the host to read denormals as zeros in float compares
/// and adds and to flush the denormal results of its float arithmetic, as
/// Apple GPUs do (the Metal test
/// `apple_gpus_read_denormals_as_zeros_and_flush_float_results` checks it
/// on this Mac); off, it decides on the bits, which holds on any host.
pub(crate) fn no_fast_min_max() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_FAST_MIN_MAX").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_FAST_MIN_MAX=0: float minimums, maximums and flushes are lowered as before, on the bits");
        }
        off
    })
}

/// Whether triangle lists of pipelines that ask for conservative
/// rasterization, which Apple's GPUs have not, draw every pixel a triangle
/// touches through a geometry program
/// (`crate::pipeline::metal`): only with `MACBOX_CONSERVATIVE_GRID=1`.
pub(crate) fn conservative_grid() -> bool {
    #[cfg(test)]
    if CONSERVATIVE_GRID.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_CONSERVATIVE_GRID").ok().as_deref(), false);
        if on {
            tracing::info!("MACBOX_CONSERVATIVE_GRID=1: conservatively rasterized triangle lists without targets draw every pixel they touch");
        }
        on
    })
}

/// [`conservative_grid`] is on in every thread: pipelines are made by the
/// workers. One test alone makes pipelines that ask for it, and sets this.
#[cfg(test)]
pub(crate) static CONSERVATIVE_GRID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// macOS port (FIocker, 8dd30fc6): whether
/// the analysis of values one per console wave in halves leaves out
/// lane-dependent inputs (the inline sources 251-254
/// and attributes, the destination's old value of a MAC, a `c` dot
/// product, `v_swap_b32` and the M0-relative moves, the high dword of a
/// 64-bit lane mask, and constant or opaque lane masks whose lane bit
/// differs; `gdk_shader::emit::Options::halves_uniform_strict`), and
/// `lds_rounds` takes no MAC or dot product over a per-lane old value for
/// a group value. On by default on native Metal (`MACBOX_GPU=metal`);
/// `MACBOX_HALVES_UNIFORM_STRICT=0` restores the old rules, `1` turns them
/// on anywhere. More conservative only: a first-lane read of such a value
/// is handed over across the halves, or the program refused, where it was
/// kept as the host wave's first lane before.
pub(crate) fn uniform_strict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_HALVES_UNIFORM_STRICT").ok();
        let on = setting(value.as_deref().map(str::trim), !cfg!(test) && metal_default());
        if on {
            tracing::info!(
                "MACBOX_HALVES_UNIFORM_STRICT=1: in halves, inline sources 251-254, attributes, implicit destination reads (MAC, dot, swap, M0-relative moves), both dwords of scalar masks and constant masks are not one value per console wave"
            );
        } else if value.as_deref().map(str::trim) == Some("0") {
            tracing::info!("MACBOX_HALVES_UNIFORM_STRICT=0: in halves, the analysis of values one per console wave keeps its old rules");
        }
        on
    })
}

/// Whether the halves' walk also opens regions holding whole-wave code, and
/// a first-lane read under a narrowed EXEC is handed over across the halves
/// (`gdk_shader::emit::Options::halves_whole_wave`): only with
/// `MACBOX_HALVES_WHOLE_WAVE=1`, and only where `MACBOX_HALVES_EXCHANGE=1`
/// and `MACBOX_HALVES_WALK=1` are on. Whole-wave ballot/binning computations
/// then count over all 64 console lanes instead of each 32-lane half alone,
/// and one-wave groups with unsynchronised LDS across branches get barriers.
/// Exact where it applies; a program it does not make exact stays as it was.
pub(crate) fn whole_wave() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_WHOLE_WAVE").ok().as_deref(), false);
        if on {
            tracing::info!(
                "MACBOX_HALVES_WHOLE_WAVE=1: the halves' walk opens regions with whole-wave code, and first-lane reads under a narrowed EXEC are handed over, where that is exact"
            );
        }
        on
    })
}

/// Whether the program `container` keeps the LDS part of
/// `MACBOX_HALVES_WHOLE_WAVE=1`: unset or empty applies to every program,
/// `0` applies to none, and a comma-separated list of 16-digit shader hashes
/// applies to those programs only.
pub(crate) fn whole_wave_lds_for(container: &[u8]) -> bool {
    match whole_wave_lds_rule() {
        None => true,
        Some(only) => only.contains(&blake3::hash(container).to_hex()[..16].to_owned()),
    }
}

fn whole_wave_lds_rule() -> &'static Option<Vec<String>> {
    static RULE: OnceLock<Option<Vec<String>>> = OnceLock::new();
    RULE.get_or_init(|| {
        let rule = whole_wave_lds(std::env::var("MACBOX_HALVES_WHOLE_WAVE_LDS").ok().as_deref());
        if let Some(only) = &rule {
            tracing::info!(
                programs = ?only,
                "MACBOX_HALVES_WHOLE_WAVE_LDS: the whole-wave walk orders one-wave LDS in these programs only"
            );
        }
        rule
    })
}

/// `MACBOX_HALVES_WHOLE_WAVE_LDS`'s rule: `None` is every program (unset,
/// empty or unreadable: today's behaviour), `Some` the programs listed
/// (`0`: none).
fn whole_wave_lds(value: Option<&str>) -> Option<Vec<String>> {
    let value = value.unwrap_or_default().trim();
    if value.is_empty() {
        return None;
    }
    if value == "0" {
        return Some(Vec::new());
    }
    let hashes: Vec<String> = value.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
    hashes
        .iter()
        .all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .then_some(hashes)
}

/// Whether a size query on a writable image asks for level 0 in every
/// program (`gdk_shader::emit::Options::uav_size_level0`): on by default when
/// `MACBOX_GPU=metal` (override with `MACBOX_UAV_SIZE_LEVEL0=0`), otherwise
/// only with `MACBOX_UAV_SIZE_LEVEL0=1`. D3DMetal and the native Metal shader
/// converter answer the undefined level DXC writes with a size of 0
/// (measured: `uav_size_tests` in `gdk-shader`), which breaks tiled bounds
/// calculations. A list of hashes turns it on for those programs only
/// ([`uav_size_level0_for`]).
pub(crate) fn uav_size_level0() -> bool {
    uav_size_rule().0
}

/// Whether the program in `container` gets the level-0 size query: by default
/// under `MACBOX_GPU=metal`, with `MACBOX_UAV_SIZE_LEVEL0=1`, or when the
/// variable lists its hash (16 digits, as `shader translated` lines print it;
/// several with commas), to try the change on one program at a time.
pub(crate) fn uav_size_level0_for(container: &[u8]) -> bool {
    let (all, only) = uav_size_rule();
    *all || (!only.is_empty() && only.contains(&blake3::hash(container).to_hex()[..16].to_owned()))
}

fn metal_default() -> bool {
    #[cfg(windows)]
    {
        crate::metal::on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn uav_size_rule() -> &'static (bool, Vec<String>) {
    static RULE: OnceLock<(bool, Vec<String>)> = OnceLock::new();
    RULE.get_or_init(|| {
        let rule = uav_size_with_default(
            std::env::var("MACBOX_UAV_SIZE_LEVEL0").ok().as_deref(),
            metal_default(),
        );
        if rule.0 {
            tracing::info!("MACBOX_UAV_SIZE_LEVEL0=1: size queries on writable images ask for level 0");
        } else if !rule.1.is_empty() {
            tracing::info!(
                programs = ?rule.1,
                "MACBOX_UAV_SIZE_LEVEL0: size queries on writable images ask for level 0 in these programs only"
            );
        }
        rule
    })
}

/// `MACBOX_UAV_SIZE_LEVEL0`'s rule: `None` follows `default_on` (`true` on
/// native Metal); `1` is every program; a list of 16-digit shader hashes is
/// those programs; `0` or anything else is off.
fn uav_size_with_default(value: Option<&str>, default_on: bool) -> (bool, Vec<String>) {
    let Some(raw) = value else {
        return (default_on, Vec::new());
    };
    let value = raw.trim();
    if value == "1" {
        return (true, Vec::new());
    }
    if value.is_empty() || value == "0" {
        return (false, Vec::new());
    }
    let hashes: Vec<String> = value.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
    if hashes.iter().all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())) {
        (false, hashes)
    } else {
        (false, Vec::new())
    }
}

#[cfg(test)]
fn uav_size(value: Option<&str>) -> (bool, Vec<String>) {
    uav_size_with_default(value, false)
}

/// Whether a console wave64 program whose hand-overs across the halves
/// sit in code only some lanes run is translated with those skips left
/// out, every lane walking the skipped code with its EXEC bit clear
/// (`gdk_shader::emit::walk`, `gdk_shader::emit::Options::halves_walk`): only with
/// `MACBOX_HALVES_WALK=1`, and only together with
/// `MACBOX_HALVES_EXCHANGE=1` (alone it changes nothing, and is then left
/// out of the cache key too). Exact where it applies; a program it does
/// not make exact is translated as without it.
pub(crate) fn walk() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HALVES_WALK").ok().as_deref(), false);
        if on && exchange() {
            tracing::info!(
                "MACBOX_HALVES_WALK=1: every lane walks the skips around a hand-over across 32-lane halves, where that makes the program exact"
            );
        } else if on {
            tracing::warn!("MACBOX_HALVES_WALK=1 does nothing without MACBOX_HALVES_EXCHANGE=1");
        }
        on && exchange()
    })
}

/// Whether a title copy recorded in a list keeps its order with the
/// commands before it that read what it changes, and the longest read
/// range looked at: only with `MACBOX_COPY_ORDER=split` (every range) or
/// `split:<bytes>` (ranges of at most so many bytes).
///
/// On the console a list's copies (`CopyBufferRegion`, buffer
/// `CopyResource`, `CopyMemoryToMemoryX`) and its draws and dispatches run
/// in their order. Here every copy of a host submission is done on the CPU
/// before its first GPU command, into the one host copy of each buffer, so
/// a command recorded before such a copy ran with the bytes meant for the
/// commands after it. With the switch the title
/// list is cut at such a copy (`crate::list`) and a queue's piece is split
/// there into two host submissions (`crate::host::copy_order_parts`): the
/// first has run on the GPU before the copy is made. `0`, `keep` and
/// anything else leave it off (the diagnostics of `crate::host` read the
/// same variable).
///
/// This is side A of `MACBOX_AB` (`crate::ab`); what a list records reads
/// its title list's side ([`copy_order_split_at`]).
pub(crate) fn copy_order_split() -> Option<usize> {
    #[cfg(test)]
    if tests::FORCED_COPY_ORDER.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        return Some(usize::MAX);
    }
    static RULE: OnceLock<Option<usize>> = OnceLock::new();
    *RULE.get_or_init(|| {
        let rule = copy_order(std::env::var("MACBOX_COPY_ORDER").ok().as_deref());
        match rule {
            Some(usize::MAX) => tracing::info!(
                "MACBOX_COPY_ORDER=split: a title copy that changes what earlier commands of its submission read starts a new host submission"
            ),
            Some(bytes) => tracing::info!(
                bytes,
                "MACBOX_COPY_ORDER=split:<bytes>: a title copy that changes a range of at most so many bytes that earlier commands of its submission read starts a new host submission"
            ),
            None => {}
        }
        rule
    })
}

/// mac: [`copy_order_split`] on `MACBOX_AB` side `b` (`crate::ab`): side
/// B is off where A splits, else every range, or `=<value>` by the rule.
pub(crate) fn copy_order_split_at(b: bool) -> Option<usize> {
    let a = copy_order_split();
    crate::ab::value_at(
        "MACBOX_COPY_ORDER",
        b,
        a,
        |a| if a.is_some() { None } else { Some(usize::MAX) },
        |v| copy_order(Some(v)),
    )
}

/// `MACBOX_COPY_ORDER`'s rule for the split: `split` is every read range,
/// `split:<bytes>` those of at most `bytes` (1 or more); anything else is
/// off.
fn copy_order(value: Option<&str>) -> Option<usize> {
    match value?.trim().strip_prefix("split")? {
        "" => Some(usize::MAX),
        bound => bound.strip_prefix(':')?.parse().ok().filter(|&bytes| bytes > 0),
    }
}

/// How the clamps of indirect draws are recorded (`crate::indirect`):
/// whether the clamps of a run of indirect draws go to the host list before
/// the one that draws, and whether a run's clamps are then one dispatch.
/// Both only with `MACBOX_BATCH_CLAMPS=1`; `hoist` moves the clamps and
/// leaves each a dispatch of its own (to tell the two steps apart in a
/// run). Off by default: each clamp is a dispatch of ours just before its
/// draw, about 4,200 a world frame, each between two draws.
///
/// This is side A of `MACBOX_AB` (`crate::ab`); lists read their title
/// list's side ([`batch_clamps_at`]).
pub(crate) fn batch_clamps() -> [bool; 2] {
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    *ON.get_or_init(|| {
        let [hoist, batch] = clamps(std::env::var("MACBOX_BATCH_CLAMPS").ok().as_deref());
        if hoist {
            tracing::info!(
                batch,
                "MACBOX_BATCH_CLAMPS: the clamps of a run of indirect draws go to the host list before it (batch: as one dispatch a run)"
            );
        }
        [hoist, batch]
    })
}

/// mac: [`batch_clamps`] on `MACBOX_AB` side `b` (`crate::ab`), a title
/// list's from its reset: side B is off where A hoists, else both, or
/// `=<value>` by the rule.
pub(crate) fn batch_clamps_at(b: bool) -> [bool; 2] {
    crate::ab::value_at(
        "MACBOX_BATCH_CLAMPS",
        b,
        batch_clamps(),
        |a| if a[0] { [false, false] } else { [true, true] },
        |v| clamps(Some(v)),
    )
}

/// `MACBOX_BATCH_CLAMPS`'s rule: hoisted, batched. `1` is both, `hoist`
/// the first alone; anything else is off.
fn clamps(value: Option<&str>) -> [bool; 2] {
    match value.map(str::trim) {
        Some("1") => [true, true],
        Some("hoist") => [true, false],
        _ => [false, false],
    }
}

/// Whether the clamps of indirect dispatches go to the host list before
/// too, as those of draws do with `MACBOX_BATCH_CLAMPS` (`crate::indirect`,
/// `crate::list`): `MACBOX_DISPATCH_CLAMPS=1`, and only where
/// `MACBOX_BATCH_CLAMPS` hoists (`1` batches them, `hoist` leaves each a
/// dispatch of its own). A run of them ends at the title's next barrier,
/// pipeline sync, copy, clear or immediate write, not at its dispatches.
/// Off by default: each indirect dispatch has a clamp of ours just before
/// it, about many per frame in heavy test scenes.
///
/// mac: on `MACBOX_AB` side `b` (`crate::ab`; false is the switch as set),
/// a title list's from its reset: asked for on that side (the opposite of
/// side A's asking, or `=<value>`), and only where that side hoists
/// ([`batch_clamps_at`]: a toggle of the draws' clamps takes these along).
pub(crate) fn dispatch_clamps_at(b: bool) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let asked = dispatch_rule(std::env::var("MACBOX_DISPATCH_CLAMPS").ok().as_deref());
        if asked && batch_clamps()[0] {
            tracing::info!(
                batch = batch_clamps()[1],
                "MACBOX_DISPATCH_CLAMPS: the clamps of a run of indirect dispatches go to the host list before it too (a run ends at the title's next barrier)"
            );
        } else if asked {
            tracing::warn!("MACBOX_DISPATCH_CLAMPS=1 does nothing without MACBOX_BATCH_CLAMPS=1 or hoist");
        }
        asked
    });
    crate::ab::flag_at("MACBOX_DISPATCH_CLAMPS", b, asked, |v| dispatch_rule(Some(v))) && batch_clamps_at(b)[0]
}

/// Whether the clamps of a run of indirect dispatches are one dispatch of
/// ours in the title's own host list (`crate::indirect::dispatch_batch`):
/// `MACBOX_DISPATCH_BATCH=1`, off by default (from upstream's
/// staged-copy). The run ends where `MACBOX_DISPATCH_CLAMPS`'s does, but
/// the title list is not cut: the first dispatch of a run records the
/// batch, the others add their entry to its table. Where
/// `MACBOX_DISPATCH_CLAMPS` hoists a dispatch's clamp, that comes first.
///
/// mac: on `MACBOX_AB` side `b` (`crate::ab`), a title list's from its
/// reset, as [`dispatch_clamps_at`].
pub(crate) fn dispatch_batch_at(b: bool) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let asked = dispatch_rule(std::env::var("MACBOX_DISPATCH_BATCH").ok().as_deref());
        if asked {
            tracing::info!(
                "MACBOX_DISPATCH_BATCH=1: the clamps of a run of indirect dispatches are one dispatch in the title's list (a run ends at the title's next barrier)"
            );
        }
        asked
    });
    crate::ab::flag_at("MACBOX_DISPATCH_BATCH", b, asked, |v| dispatch_rule(Some(v)))
}

/// Whether every BVH node test misses without reading the node
/// (`gdk_shader::emit::Options::bvh_miss`): `MACBOX_BVH_MISS=1`, as in
/// upstream 24a479d3. Off by default. This line holds the structure
/// builder back, so the title's reflection rays walk memory that was never
/// built: in heavy test scenes, whole 8x8 tiles of the reflections came back dark
/// once the denoiser's history reached the lighting (`MACBOX_PLACED_TWIN`;
/// run 08-32-25 of without the ray binning pass had none).
pub(crate) fn bvh_miss() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_BVH_MISS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("MACBOX_BVH_MISS=1: every BVH node test misses without reading the node (the title's rays find nothing)");
        }
        on
    })
}

/// Whether a vector buffer load through a descriptor a program builds
/// around its own constant table reads the table
/// (`gdk_shader::emit::Options::code_table_loads`): on by default when
/// `MACBOX_GPU=metal` (override with `MACBOX_CODE_TABLE_LOADS=0`), otherwise
/// only with `MACBOX_CODE_TABLE_LOADS=1`. Without it, such a load is a
/// missing value (e.g. a display LUT of one value).
pub(crate) fn code_table_loads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(
            std::env::var("MACBOX_CODE_TABLE_LOADS").ok().as_deref(),
            metal_default(),
        );
        if on {
            tracing::info!("MACBOX_CODE_TABLE_LOADS=1: buffer loads through a descriptor around the code's constant table read the table");
        }
        on
    })
}

/// Whether the range check of those loads leaves the scalar offset out, as
/// before (`gdk_shader::emit::Options::no_code_table_soffset`):
/// `MACBOX_CODE_TABLE_SOFFSET=0`. By default it counts.
pub(crate) fn no_code_table_soffset() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_CODE_TABLE_SOFFSET").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_CODE_TABLE_SOFFSET=0: buffer loads of the code's constant table are checked without their scalar offset, as before");
        }
        off
    })
}

/// Whether title-memory accesses of more than a dword that cross onto the
/// next 64 KiB page are left whole (`gdk_shader::emit::Options::no_page_split`):
/// `MACBOX_PAGE_SPLIT=0`, macOS port. Split by default: the dwords on the
/// next page are read and written through that page's copy (on Metal, its
/// own wrap). Left whole, they go through the first page's, past its end.
pub(crate) fn no_page_split() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_PAGE_SPLIT").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_PAGE_SPLIT=0: title-memory accesses across a 64 KiB page go through the first page's copy");
        }
        off
    })
}

/// Whether each title-memory access walks the page table and marks its page
/// on its own, as before (`gdk_shader::emit::Options::no_mem_cache`):
/// `MACBOX_MEM_CACHE=0`, macOS port. By default an access to a page an
/// earlier access in code that always runs before it (or in the same
/// lanes' part of a branch) looked up, at an address it provably shares a
/// page with, reuses that lookup, and a read of a page whose miss is
/// already marked marks it no more.
pub(crate) fn no_mem_cache() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_MEM_CACHE").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_MEM_CACHE=0: each title-memory access walks the page table on its own");
        }
        off
    })
}

/// Whether, with title-memory lookups reused, every write still marks its
/// page (`gdk_shader::emit::Options::no_write_mark_elision`):
/// `MACBOX_WRITE_MARK_ELISION=0`, macOS port. By default a write through a
/// reused lookup whose write marked the page in the same lanes marks it no
/// more; Metal drains the bitmap while work may still run, so a drain
/// between the two writes leaves the second unnoticed.
pub(crate) fn no_write_mark_elision() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_WRITE_MARK_ELISION").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_WRITE_MARK_ELISION=0: every title-memory write marks its page");
        }
        off
    })
}

/// Whether, with title-memory lookups reused, reads leave pages no copy
/// holds unmarked (`gdk_shader::emit::Options::drop_read_miss_marks`):
/// macOS port, on the Metal backend unless `MACBOX_READ_MISS_MARKS=1`.
/// That backend's only reader of the written-pages bitmap
/// (`metal::pages::drain_bitmap`) refreshes every marked page as written,
/// so a read miss's mark only refreshed a page nothing wrote. Never on the
/// D3D12 backend, which counts read misses to withhold a submission's
/// writes.
pub(crate) fn drop_read_miss_marks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if cfg!(test) || !metal_default() {
            return false;
        }
        let keep = setting(std::env::var("MACBOX_READ_MISS_MARKS").ok().as_deref().map(str::trim), false);
        if keep {
            tracing::info!("MACBOX_READ_MISS_MARKS=1: title-memory reads mark pages no copy holds");
        }
        !keep
    })
}

/// Whether a branch on a lane mask that is EXEC under a compare of scalars
/// (or SCC) is taken by each lane's own bit, and a first-lane read where
/// lanes outside EXEC run it reads the host's first lane, as before
/// (`gdk_shader::emit::Options::per_lane_branches`): `MACBOX_WAVE_BRANCHES=0`.
/// By default every lane, in EXEC or not, goes the way the console's wave
/// goes, and such a read takes EXEC's lowest lane; the switch is for an
/// A/B of a regression.
pub(crate) fn per_lane_branches() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !setting(std::env::var("MACBOX_WAVE_BRANCHES").ok().as_deref().map(str::trim), true);
        if on {
            tracing::info!("MACBOX_WAVE_BRANCHES=0: branches on compares of scalars are taken per lane, and first-lane reads take the host's first lane, as before");
        }
        on
    })
}

/// Whether cube image operations declare a cube, not a cube array, and
/// cube views stay cubes (`gdk_shader::emit::Options::no_cube_arrays`):
/// `MACBOX_CUBE_ARRAYS=0`. Cube arrays by default: a shader reads the
/// slice its face operand names (8 × the slice plus the face) and cube
/// views are one-cube arrays to match (`crate::descriptor`, both
/// backends). Read once, so translations and views agree.
pub(crate) fn no_cube_arrays() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_CUBE_ARRAYS").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_CUBE_ARRAYS=0: cube image operations sample the first cube of a view, and cube views are cubes");
        }
        off
    })
}

/// Whether image operations take 16-bit gradients as before
/// (`gdk_shader::emit::Options::no_g16`): `MACBOX_G16=0`. By default their
/// operands are laid out as on GFX10.3: a16 packs the coordinates, LOD and
/// clamp, and the `_g16` opcodes each direction's gradients.
pub(crate) fn no_g16() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_G16").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_G16=0: a16 image samples read 16-bit gradients, and _g16 image samples are refused");
        }
        off
    })
}

/// Whether `v_cmp_class_f32` with a constant mask is translated as before
/// (`gdk_shader::emit::Options::no_class_runs`): `MACBOX_CLASS_CONST=0`. By
/// default most such tests (is it NaN, infinite, finite) are an integer
/// compare, the same result for every operand.
pub(crate) fn no_class_runs() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_CLASS_CONST").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_CLASS_CONST=0: float class tests with a constant mask work the class out, as before");
        }
        off
    })
}

/// Whether a wave32 lane mask joined with a number refuses the program
/// (`gdk_shader::emit::Options::no_mask_join_dead`), as before:
/// `MACBOX_MASK_JOIN_DEAD=0`. By default it translates where no lane reads
/// the number as a mask.
pub(crate) fn no_mask_join_dead() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_MASK_JOIN_DEAD").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_MASK_JOIN_DEAD=0: programs that join a lane mask with a number are refused, as before");
        }
        off
    })
}

/// Whether helper lanes of pixel programs take the host's answer from wave
/// reductions and lane reads (`gdk_shader::emit::Options::no_helper_waves`),
/// as before: `MACBOX_HELPER_WAVES=0`. By default they take their own value
/// once no covered lane is left.
pub(crate) fn no_helper_waves() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = !setting(std::env::var("MACBOX_HELPER_WAVES").ok().as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_HELPER_WAVES=0: helper lanes take the host's answer from wave reductions and lane reads also when they are alone, as before");
        }
        off
    })
}

/// Whether 64-bit image maxima and minima no one reads the old value of are
/// Metal's own texture atomics instead of locks, in programs with no other
/// 64-bit image atomic (`gdk_shader::emit::Options::native_image_minmax`),
/// and R32G32_UINT textures are made for them
/// (`crate::metal::texture::atomic_usage`): by default on the Metal backend
/// on the GPU families they were compared on, with
/// `MACBOX_NATIVE_IMAGE_MINMAX=1` from Apple GPU family 9, the first that
/// has them. `MACBOX_NATIVE_IMAGE_MINMAX=0`: under locks, as before.
pub(crate) fn native_image_minmax() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_NATIVE_IMAGE_MINMAX").ok();
        let on = native_image_minmax_of(value.as_deref(), metal_family());
        if on {
            tracing::info!("64-bit image maxima and minima are Metal's own atomics (MACBOX_NATIVE_IMAGE_MINMAX=0: under locks)");
        }
        on
    })
}

/// The Apple GPU families (1010 is family 10) on which
/// `metal::tests::wide_atomics` has compared Metal's 64-bit texture atomics
/// with the locks, also through a view of a texture made without the usage
/// Metal asks for (`crate::metal::texture::note_atomic_view`): that they are
/// exact there is only seen, not promised. Add one after running those tests
/// on it.
const NATIVE_IMAGE_MINMAX_FAMILIES: [u64; 1] = [1010];

/// [`native_image_minmax`], from the setting and the Apple GPU family
/// (1009 is family 9; 0 without the Metal backend).
fn native_image_minmax_of(value: Option<&str>, family: u64) -> bool {
    family >= 1009 && setting(value.map(str::trim), NATIVE_IMAGE_MINMAX_FAMILIES.contains(&family))
}

#[test]
fn native_image_minmax_is_for_the_families_it_was_compared_on_unless_asked_for() {
    for (value, family, on) in [
        (None, 1010, true),
        (Some("1"), 1010, true),
        (Some("0"), 1010, false),
        // Not compared: before the list, and after it.
        (None, 1009, false),
        (None, 1011, false),
        (Some("1"), 1009, true),
        (Some("1"), 1011, true),
        (None, 1008, false),
        (Some("1"), 1007, false),
        (Some("1"), 0, false),
    ] {
        assert_eq!(native_image_minmax_of(value, family), on, "{value:?}, family {family}");
    }
}

/// Whether reciprocals are the GPU's estimate and one step to the rounded
/// result instead of a division (`gdk_shader::emit::Options::short_rcp`):
/// by default on the Metal backend on the GPU families whose every
/// reciprocal was compared. `MACBOX_RCP_EXACT_SHORT=0`: divisions, as
/// before.
pub(crate) fn short_rcp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_RCP_EXACT_SHORT").ok();
        let on = short_rcp_of(value.as_deref(), metal_family());
        if on {
            tracing::info!("reciprocals are the short exact form (MACBOX_RCP_EXACT_SHORT=0: divisions)");
        }
        on
    })
}

/// The Apple GPU families (1010 is family 10) on which
/// `metal::tests::float_exact` has compared the short reciprocal with the
/// division for all 2^32 floats. Add one after running
/// `the_short_reciprocal_is_the_division_for_every_float` on it.
const SHORT_RCP_FAMILIES: [u64; 1] = [1010];

/// [`short_rcp`], from the setting and the Apple GPU family.
fn short_rcp_of(value: Option<&str>, family: u64) -> bool {
    SHORT_RCP_FAMILIES.contains(&family) && setting(value.map(str::trim), true)
}

#[test]
fn the_short_reciprocal_is_for_the_families_it_was_compared_on() {
    for (value, family, on) in [
        (None, 1010, true),
        (Some("1"), 1010, true),
        (Some("0"), 1010, false),
        (None, 1009, false),
        (Some("1"), 1009, false),
        (Some("1"), 1011, false),
        (Some("1"), 0, false),
    ] {
        assert_eq!(short_rcp_of(value, family), on, "{value:?}, family {family}");
    }
}

/// Whether translated modules get the pass that keeps no old register
/// values nothing reads (`gdk_shader::emit::Options::need_pass`):
/// `MACBOX_NEED_PASS=1`, off by default. Exact, but a longer translation,
/// and every program is translated again the first time.
pub(crate) fn need_pass() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_NEED_PASS").ok();
        let on = setting(value.as_deref().map(str::trim), false);
        if on {
            tracing::info!("MACBOX_NEED_PASS=1: old register values nothing reads are not kept");
        }
        on
    })
}

/// The Metal device's Apple GPU family (1010 is family 10), 0 without the
/// Metal backend. One later than the bridge knows is the number after its
/// last, so that it is on no list of families something was compared on.
/// Every later family has that number, so the bridge's `LAST_FAMILY` goes up
/// before it is put on one.
fn metal_family() -> u64 {
    #[cfg(windows)]
    if crate::metal::on() {
        return crate::metal::metal().map_or(0, |m| m.gpu_family() + u64::from(m.later_family()));
    }
    0
}

/// Whether the dwords of one console load are read four a call
/// (`gdk_shader::emit::Options::wide_loads`): bit 64 of
/// `MACBOX_SHADER_OPT`, as in 64bitMango 759c4d6b and
/// upstream/upstream port (a number, decimal or `0x` hex; its other bits are
/// the fork's and not read here). Off by default. 64bitMango measured 19
/// to 29 ms less GPU time of about 150 in a recorded frame on the same Wine
/// and D3DMetal route.
pub(crate) fn wide_loads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("MACBOX_SHADER_OPT").ok();
        let on = match env.as_deref() {
            Some(v) => shader_opt_wide(Some(v)),
            None => {
                #[cfg(windows)]
                {
                    crate::metal::on()
                }
                #[cfg(not(windows))]
                {
                    false
                }
            }
        };
        if on {
            tracing::info!("wide_loads on: the dwords of one console load are read four a call where that is exact");
        }
        on
    })
}

/// Whether, with [`wide_loads`], loads of title memory (at offsets
/// computed at run time, through the page table) are read a dword a call
/// as before (`gdk_shader::emit::Options::no_wide_memory`):
/// `MACBOX_WIDE_MEMORY=0`. By default they are read four dwords a call too.
pub(crate) fn no_wide_memory() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_WIDE_MEMORY").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_WIDE_MEMORY=0: title-memory loads are read a dword a call");
        }
        off
    })
}

/// Whether, with title-memory loads four dwords a call, a load of two to
/// four dwords whose offset would wrap past 32 bits (an access before its
/// copy's start) reads them with the same one call as any other lane, and
/// selects move them into place, instead of a branch to a call a dword
/// (`gdk_shader::emit::Options::bvh_wide_shift`): by default; not with
/// `MACBOX_BVH_WIDE_SHIFT=0`. The same dwords where the converter checks a
/// raw view's bounds.
pub(crate) fn bvh_wide_shift() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_BVH_WIDE_SHIFT").ok();
        let on = setting(value.as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_BVH_WIDE_SHIFT=0: wide title-memory loads that wrap read a dword a call, as before");
        }
        on
    })
}

/// Whether a BVH node test reads the node in every lane and runs the box
/// and triangle tests each under a guard, as before
/// (`gdk_shader::emit::Options::no_bvh_node_guard`): `MACBOX_BVH_NODE_GUARD=0`.
/// By default only lanes at a triangle or box node read it, and each runs
/// its one test; the results are the same.
pub(crate) fn no_bvh_node_guard() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_BVH_NODE_GUARD").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_BVH_NODE_GUARD=0: BVH node tests read every node, as before");
        }
        off
    })
}

/// Whether the box test of a BVH node keeps its longer form, as before
/// (`gdk_shader::emit::Options::no_bvh_short_box`): `MACBOX_BVH_SHORT_BOX=0`.
/// By default it is the shorter one, with the same results.
pub(crate) fn no_bvh_short_box() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_BVH_SHORT_BOX").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_BVH_SHORT_BOX=0: the box test of BVH nodes in its longer form, as before");
        }
        off
    })
}

/// Whether a title-memory read of more than a dword whose page no kept
/// lookup names reads through the first lookup made afresh in its block
/// where it lies in that lookup's page
/// (`gdk_shader::emit::Options::bvh_record_lookup`): by default; not with
/// `MACBOX_BVH_RECORD_LOOKUP=0`. The results are the same.
pub(crate) fn bvh_record_lookup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_BVH_RECORD_LOOKUP").ok();
        let on = setting(value.as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_BVH_RECORD_LOOKUP=0: every title-memory read looks up its page, as before");
        }
        on
    })
}

/// How box nodes of the title's ray-tracing walks are answered by Metal ray
/// queries (`gdk_shader::emit::Options::hw_rays`, [`gdk_shader::rays`]):
/// `MACBOX_HW_RAYS=1`, in programs that mostly take what a query finds;
/// `first`, in all of them; `all`, every triangle in turn. The last two are
/// there to compare with. Off by default, without the Metal backend and with
/// `MACBOX_BVH_MISS=1`.
pub(crate) fn hw_rays() -> gdk_shader::rays::HwRays {
    use gdk_shader::rays::HwRays;
    static RAYS: OnceLock<HwRays> = OnceLock::new();
    *RAYS.get_or_init(|| {
        let value = std::env::var("MACBOX_HW_RAYS").ok();
        let Some(rays) = hw_rays_of(value.as_deref()) else {
            tracing::warn!(?value, "MACBOX_HW_RAYS is not 0, 1, first or all: left off");
            return HwRays::Off;
        };
        if rays == HwRays::Off {
            return rays;
        }
        if !metal_default() || bvh_miss() {
            tracing::warn!("MACBOX_HW_RAYS needs MACBOX_GPU=metal and no MACBOX_BVH_MISS: left off");
            return HwRays::Off;
        }
        tracing::info!(?rays, "MACBOX_HW_RAYS: ray-tracing walks ask Metal ray queries for the triangles they meet");
        rays
    })
}

/// `MACBOX_HW_RAYS`'s value; `None` where it is not one.
fn hw_rays_of(value: Option<&str>) -> Option<gdk_shader::rays::HwRays> {
    use gdk_shader::rays::HwRays;
    match value.unwrap_or_default().trim() {
        "" | "0" => Some(HwRays::Off),
        "1" => Some(HwRays::Auto),
        "first" => Some(HwRays::First),
        "all" => Some(HwRays::All),
        _ => None,
    }
}

#[test]
fn the_values_of_hw_rays() {
    use gdk_shader::rays::HwRays;
    for (value, is) in [
        (None, Some(HwRays::Off)),
        (Some(""), Some(HwRays::Off)),
        (Some("0"), Some(HwRays::Off)),
        (Some(" 1 "), Some(HwRays::Auto)),
        (Some("first"), Some(HwRays::First)),
        (Some("all"), Some(HwRays::All)),
        (Some("2"), None),
    ] {
        assert_eq!(hw_rays_of(value), is, "{value:?}");
    }
}

/// With [`hw_rays`]: instances the program refuses take their mask bits out
/// of the ray's (`gdk_shader::emit::Options::hw_rays_mask`):
/// `MACBOX_HW_RAYS_MASK=1`.
pub(crate) fn hw_rays_mask() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_HW_RAYS_MASK").ok();
        let on = setting(value.as_deref().map(str::trim), false) && hw_rays() != gdk_shader::rays::HwRays::Off;
        if on {
            tracing::info!("MACBOX_HW_RAYS_MASK=1: a refused instance takes its mask bits out of the ray's");
        }
        on
    })
}

/// With [`hw_rays`]: the GPU's caches are pushed out before a tree is read
/// that the title's builder may have written through a second buffer
/// (`crate::metal::rays`): by default. `MACBOX_HW_RAYS_FLUSH=0`: such a tree
/// may be read as it was before.
pub(crate) fn hw_rays_flush() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HW_RAYS_FLUSH").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_HW_RAYS_FLUSH=0: trees written through a second buffer are read without pushing the GPU's caches out");
        }
        on
    })
}

/// With [`hw_rays`]: triangles outside their tree's root box are left out,
/// and a tree with many is built again (`crate::metal::rays`): by default.
/// `MACBOX_HW_RAYS_ROOT_BOX=0`: every triangle is built as it was read.
pub(crate) fn hw_rays_root_box() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_HW_RAYS_ROOT_BOX").ok().as_deref().map(str::trim), true);
        if !on {
            tracing::info!("MACBOX_HW_RAYS_ROOT_BOX=0: triangles outside their tree's root box are built like any other");
        }
        on
    })
}

/// With `MACBOX_HW_RAYS=1`: programs whose ray queries are slower than their
/// own walks are kept from asking (`crate::metal::rays_guard`), for which
/// their GPU time is taken. On by default; `MACBOX_HW_RAYS_GUARD=0` for an
/// A/B, and to see what queries cost without it.
pub(crate) fn hw_rays_guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("MACBOX_HW_RAYS_GUARD").ok();
        let on = setting(value.as_deref().map(str::trim), true);
        if !on && hw_rays() == gdk_shader::rays::HwRays::Auto {
            tracing::info!("MACBOX_HW_RAYS_GUARD=0: programs ask ray queries however slow those are");
        }
        on
    })
}

/// Whether the steps of the IEEE f32 division sequence refuse a program,
/// as before (`gdk_shader::emit::Options::no_ieee_div`):
/// `MACBOX_IEEE_DIV=0`. By default they are lowered.
pub(crate) fn no_ieee_div() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_IEEE_DIV").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_IEEE_DIV=0: programs with v_div_scale_f32, v_div_fmas_f32 or v_div_fixup_f32 are refused, as before");
        }
        off
    })
}

/// Whether fused f16 multiply-adds are lowered as before
/// (`gdk_shader::emit::Options::no_f16_fused_odd`): `MACBOX_F16_FUSED_ODD=0`.
/// By default, without `MACBOX_F16_HOST`, each is rounded to odd in f32
/// and then once to f16, as the console rounds it.
pub(crate) fn no_f16_fused_odd() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_F16_FUSED_ODD").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_F16_FUSED_ODD=0: fused f16 multiply-adds as before");
        }
        off
    })
}

/// Whether normalized codes of typed buffer and vertex loads convert in
/// integers, as before (`gdk_shader::emit::Options::no_float_norm`):
/// `MACBOX_FLOAT_NORM=0`. By default two float products and an add give
/// the same bits.
pub(crate) fn no_float_norm() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("MACBOX_FLOAT_NORM").ok();
        let off = !setting(value.as_deref().map(str::trim), true);
        if off {
            tracing::info!("MACBOX_FLOAT_NORM=0: normalized codes convert in integers, as before");
        }
        off
    })
}

/// `MACBOX_SHADER_OPT`'s bit 64; off when unset or unreadable.
fn shader_opt_wide(value: Option<&str>) -> bool {
    let bits = value.map(str::trim).and_then(|v| match v.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    });
    bits.is_some_and(|b: u32| b & 64 != 0)
}

/// The clean-up passes over each translated module
/// (`gdk_shader::emit::Options::shader_clean`; from staged-copy's
/// `emit/bitcode/opt.rs`): `MACBOX_SHADER_CLEAN=1` turns them on, every
/// pass unless `MACBOX_SHADER_CLEAN_PASSES` names some (a mask of
/// `gdk_shader::emit::clean`'s bits, decimal or `0x` hex: 1 dead code,
/// 2 constants and identities, 4 one instruction for one value, 8 what a
/// branch taken says, 16 one read for one place within a block). Off by
/// default. Exact: fewer instructions, the same results. It changes every
/// translation, so the first run with it translates every program again.
pub(crate) fn shader_clean() -> u32 {
    static PASSES: OnceLock<u32> = OnceLock::new();
    *PASSES.get_or_init(|| {
        let on = std::env::var("MACBOX_SHADER_CLEAN").ok();
        let passes = std::env::var("MACBOX_SHADER_CLEAN_PASSES").ok();
        let passes = shader_clean_passes_with_default(
            on.as_deref(),
            passes.as_deref(),
            !cfg!(test) && metal_default(),
        );
        if passes != 0 {
            tracing::info!(passes, "MACBOX_SHADER_CLEAN=1: translated modules get the clean-up passes (IR cleanup)");
        }
        passes
    })
}

/// [`shader_clean`]'s passes from the two variables; `None` follows `default_on`
/// (on for native Metal), `0` turns it off, `1` turns on every pass unless the
/// second variable names a bitmask.
fn shader_clean_passes_with_default(on: Option<&str>, passes: Option<&str>, default_on: bool) -> u32 {
    let enabled = match on.map(str::trim) {
        None => default_on,
        Some("1") => true,
        _ => false,
    };
    if !enabled {
        return 0;
    }
    let all = gdk_shader::emit::clean::ALL;
    let mask = passes.map(str::trim).and_then(|v| match v.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => v.parse().ok(),
    });
    mask.map_or(all, |m: u32| m & all)
}

#[cfg(test)]
fn shader_clean_passes(on: Option<&str>, passes: Option<&str>) -> u32 {
    shader_clean_passes_with_default(on, passes, false)
}

#[cfg(test)]
mod shader_clean_tests {
    use super::{shader_clean_passes, shader_clean_passes_with_default};

    #[test]
    fn the_clean_up_switch_is_off_or_names_its_passes() {
        let all = gdk_shader::emit::clean::ALL;
        assert_eq!(shader_clean_passes(None, None), 0);
        assert_eq!(shader_clean_passes(Some("0"), Some("31")), 0);
        assert_eq!(shader_clean_passes(Some("on"), None), 0);
        assert_eq!(shader_clean_passes(Some(" 1 "), None), all);
        assert_eq!(shader_clean_passes(Some("1"), Some("lots")), all);
        assert_eq!(shader_clean_passes(Some("1"), Some("6")), 6);
        assert_eq!(shader_clean_passes(Some("1"), Some("0x1")), 1);
        assert_eq!(shader_clean_passes(Some("1"), Some("0xffff")), all);
        assert_eq!(shader_clean_passes(Some("1"), Some("0")), 0);
        assert_eq!(shader_clean_passes_with_default(None, None, true), all);
        assert_eq!(shader_clean_passes_with_default(None, Some("6"), true), 6);
        assert_eq!(shader_clean_passes_with_default(Some("0"), None, true), 0);
    }
}

#[cfg(test)]
mod wide_load_tests {
    use super::shader_opt_wide;

    #[test]
    fn the_shader_opt_bit_is_read_or_off() {
        assert!(!shader_opt_wide(None));
        assert!(!shader_opt_wide(Some("0")));
        assert!(shader_opt_wide(Some(" 64 ")));
        assert!(shader_opt_wide(Some("0x40")));
        assert!(shader_opt_wide(Some("127")));
        assert!(!shader_opt_wide(Some("31")), "the fork's other bits are not this one");
        assert!(!shader_opt_wide(Some("on")));
    }
}

/// From staged-copy (credit upstream): whether 16-bit float results are the
/// host's conversion and the fused `v_fma_f16` an f32 multiply-add before it
/// (`gdk_shader::emit::Options::f16_host`, `lower::host16` there): only
/// with `MACBOX_F16_HOST=1` or an allowlist of 16-char Blake3 shader hashes
/// (`MACBOX_F16_HOST=hash1,hash2`), optionally excluding specific hashes via
/// `MACBOX_F16_HOST_DENY=hash1,hash2`. The results are the exact forms' where
/// the host's conversion rounds to nearest even and keeps f16 denormals, apart
/// from a fused multiply-add whose f32 sum lands on an f16 midpoint (one
/// f16 ulp). D3DMetal's conversion is measured by
/// `tools/macos/f16-host-probe.sh`. Measured on the M4 Pro: D3DMetal's
/// f32-to-f16 conversion truncates (217,095 of about 508,000 probed inputs
/// one f16 step toward zero), so the switch stays off by default there. On
/// Metal, where it is on, it is a conversion to a half
/// (`Lower::f32_to_f16`), which rounds to nearest even
/// (`metal/tests/float_exact.rs`).
pub(crate) fn f16_host() -> bool {
    f16_host_rule().0
}

/// Whether the shader container gets native host FP16 lowering.
pub(crate) fn f16_host_for(container: &[u8]) -> bool {
    let (all, only, deny) = f16_host_rule();
    if !*all && only.is_empty() {
        return false;
    }
    if *all && deny.is_empty() {
        return true;
    }
    let hex = blake3::hash(container).to_hex();
    f16_host_match(*all, only, deny, &hex[..16])
}

/// Whether a linked mesh(+pixel) pair gets native host FP16 lowering.
/// Because linked translation uses one shared `Options`, enabling either stage
/// in an allowlist enables the pair, while denying either stage falls back to
/// exact software FP16 for the pair.
#[cfg(windows)]
pub(crate) fn f16_host_for_linked(mesh_hash: &[u8; 32], pixel_hash: Option<&[u8; 32]>) -> bool {
    let (all, only, deny) = f16_host_rule();
    if !*all && only.is_empty() {
        return false;
    }
    if *all && deny.is_empty() {
        return true;
    }
    let mhex = blake3::Hash::from_bytes(*mesh_hash).to_hex();
    let phex = pixel_hash.map(|ph| blake3::Hash::from_bytes(*ph).to_hex());
    f16_host_linked_match(*all, only, deny, &mhex[..16], phex.as_deref().map(|s| &s[..16]))
}

#[cfg(any(windows, test))]
fn f16_host_linked_match(
    all: bool,
    only: &[String],
    deny: &[String],
    mesh_hex: &str,
    pixel_hex: Option<&str>,
) -> bool {
    if deny.iter().any(|d| d.eq_ignore_ascii_case(mesh_hex)) {
        return false;
    }
    match pixel_hex {
        Some(phex) => {
            if deny.iter().any(|d| d.eq_ignore_ascii_case(phex)) {
                return false;
            }
            f16_host_match(all, only, deny, mesh_hex) || f16_host_match(all, only, deny, phex)
        }
        None => f16_host_match(all, only, deny, mesh_hex),
    }
}

fn f16_host_rule() -> &'static (bool, Vec<String>, Vec<String>) {
    static RULE: OnceLock<(bool, Vec<String>, Vec<String>)> = OnceLock::new();
    RULE.get_or_init(|| {
        let rule = parse_f16_host_with_default(
            std::env::var("MACBOX_F16_HOST").ok().as_deref(),
            std::env::var("MACBOX_F16_HOST_DENY").ok().as_deref(),
            !cfg!(test) && metal_default(),
        );
        if rule.0 {
            if rule.2.is_empty() {
                tracing::info!("MACBOX_F16_HOST=1: 16-bit float results go through the host's conversion, fused f16 multiply-adds through an f32 multiply-add");
            } else {
                tracing::info!(
                    denied = ?rule.2,
                    "MACBOX_F16_HOST=1 (selective): host FP16 active except denied shader hashes (MACBOX_F16_HOST_DENY)"
                );
            }
        } else if !rule.1.is_empty() {
            tracing::info!(
                allowed = ?rule.1,
                denied = ?rule.2,
                "MACBOX_F16_HOST (allowlist): host FP16 active for listed shader hashes only"
            );
        }
        rule
    })
}

fn parse_hash_list(value: Option<&str>) -> Vec<String> {
    let value = value.unwrap_or_default().trim();
    if value.is_empty() {
        return Vec::new();
    }
    value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

fn parse_f16_host_with_default(
    value: Option<&str>,
    deny: Option<&str>,
    default_on: bool,
) -> (bool, Vec<String>, Vec<String>) {
    let deny_list = parse_hash_list(deny);
    let (all, only) = uav_size_with_default(value, default_on);
    (all, only, deny_list)
}

#[cfg(test)]
fn parse_f16_host(value: Option<&str>, deny: Option<&str>) -> (bool, Vec<String>, Vec<String>) {
    parse_f16_host_with_default(value, deny, false)
}

fn f16_host_match(all: bool, only: &[String], deny: &[String], hex: &str) -> bool {
    if deny.iter().any(|d| d.eq_ignore_ascii_case(hex)) {
        return false;
    }
    all || only.iter().any(|a| a.eq_ignore_ascii_case(hex))
}

/// From staged-copy's `quad_pick` (credit upstream): whether quad
/// permutations in pixel and mesh programs that swap lanes across X, Y or
/// the diagonal, read one lane or none are one quad operation instead of
/// four quad reads and a select
/// (`gdk_shader::emit::Options::quad_swap`, `lower::quad_swap` there):
/// only with `MACBOX_QUAD_SWAP=1`. Exact.
pub(crate) fn quad_swap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = setting(std::env::var("MACBOX_QUAD_SWAP").ok().as_deref(), false);
        if on {
            tracing::info!("MACBOX_QUAD_SWAP=1: quad swaps and broadcasts are one quad operation");
        }
        on
    })
}

/// `MACBOX_DISPATCH_CLAMPS`'s rule: on only for `1`.
fn dispatch_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether view heaps' censuses (`crate::bindless::Viewed`) take their lock
/// less (`crate::census_fast`): the ranges a heap's unordered views write
/// are kept apart and their answer kept until they change, so a list's
/// heap-writing draws no longer walk every range of the census under its
/// lock at each barrier, and a heap sync enters the slots of a pass a batch
/// at a time, not one lock a slot. Only with `MACBOX_CENSUS_FAST=1`, read
/// once (at the first view heap). What a slot shows, what a submission
/// refreshes and what widened views get stay as they are.
pub(crate) fn census_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = census_rule(std::env::var("MACBOX_CENSUS_FAST").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_CENSUS_FAST=1: view heap censuses keep their unordered ranges apart with a kept answer, and heap syncs enter their slots in batches"
            );
        }
        on
    })
}

/// `MACBOX_CENSUS_FAST`'s rule: on only for `1`.
fn census_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// From macOS port : whether a submission's refresh of a buffer
/// range none of whose pages the title wrote since the host copy took them
/// is left out (`MACBOX_SYNC_EPOCH=1`, `crate::shadow::Shadow::synced`):
/// `Shadow::update` would copy nothing there, and asking costs the copy's
/// locks and a place in the submission's batch. Off (unset, `0`, or
/// anything else): every request is refreshed, as before. Nothing with
/// `MACBOX_FLIGHTS=1`, where refreshes are asked for while the submission
/// before still runs and its copy-back can still change title memory.
///
/// mac: `MACBOX_AB=MACBOX_SYNC_EPOCH` (`crate::ab`) flips it per range
/// asked; refused with `MACBOX_FLIGHTS=1` ([`ab_blocked`]).
pub(crate) fn sync_epoch(flights: impl FnOnce() -> bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let asked = epoch(std::env::var("MACBOX_SYNC_EPOCH").ok().as_deref());
        let on = asked && !flights();
        if on {
            tracing::info!(
                "MACBOX_SYNC_EPOCH=1: a refresh of a buffer range no page of changed since the copy took it is left out"
            );
        } else if asked {
            tracing::warn!("MACBOX_SYNC_EPOCH=1 does nothing with MACBOX_FLIGHTS=1");
        }
        on
    });
    crate::ab::flag("MACBOX_SYNC_EPOCH", a, |v| epoch(Some(v)))
}

/// [`sync_epoch`]'s rule: `1` turns it on; every other value leaves it off.
fn epoch(value: Option<&str>) -> bool {
    setting(value, false)
}

/// From macOS port : `MACBOX_TEXTURE_WORKERS`'s rule
/// (`crate::texture`'s worker threads): a count of 2 or more, at most the
/// CPUs, asks for that many; anything else (and unset) leaves the quarter
/// of the CPUs, four at most, as before. `None` where that is fewer than
/// two: the work runs on the submitting thread.
pub(crate) fn texture_workers(value: Option<&str>, cpus: usize) -> Option<usize> {
    let threads = match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(asked) if asked >= 2 => asked.min(cpus.max(1)),
        _ => (cpus / 4).clamp(1, 4),
    };
    (threads >= 2).then_some(threads)
}

/// Whether a heap sync pass also holds the census updates of the slots
/// `HostHeap::mirror` and `HostHeap::make_null` make in it, and enters them
/// a batch at a time (`crate::bindless::Pass`, `crate::census_fast::Hold`)
/// instead of one census lock a slot. Only with `MACBOX_CENSUS_BATCH=1`
/// and `MACBOX_CENSUS_FAST=1` (whose tickets keep a slot's last making),
/// read once (at the first view heap). Every held update is entered before
/// the pass returns.
pub(crate) fn census_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = census_rule(std::env::var("MACBOX_CENSUS_BATCH").ok().as_deref());
        let on = asked && census_fast();
        if on {
            tracing::info!(
                "MACBOX_CENSUS_BATCH=1: heap sync passes hold the census updates of mirror and make_null too, \
                 entered 256 at a time and before the pass returns"
            );
        } else if asked {
            tracing::warn!("MACBOX_CENSUS_BATCH=1 does nothing without MACBOX_CENSUS_FAST=1");
        }
        on
    })
}

/// Whether block-compressed host textures are made castable only to their
/// sRGB partner (`crate::resource::castable_metal`, macOS port):
/// Metal views block-compressed memory only in its own compression and
/// aborts the process (SIGABRT `0x80000101`) on a view in another; Series
/// a console build reuses BC5 memory as BC7 in the world. Such memory then gets its
/// own host texture, as on hosts that refuse castable lists, and a copy that
/// asked for a same-family cast (BC5 UNORM as SNORM) no longer finds it in the
/// list. Only with `MACBOX_METAL_BC_CASTS=1` and under Wine (`wine`, asked
/// only then), read once (at the first colour host texture).
pub(crate) fn metal_bc_casts(wine: impl FnOnce() -> bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = bc_casts_rule(std::env::var("MACBOX_METAL_BC_CASTS").ok().as_deref());
        let on = asked && wine();
        if on {
            tracing::info!(
                "MACBOX_METAL_BC_CASTS=1: block-compressed host textures are castable only to their sRGB partner; \
                 memory viewed in another compression gets its own host texture"
            );
        } else if asked {
            tracing::warn!("MACBOX_METAL_BC_CASTS=1 does nothing outside Wine");
        }
        on
    })
}

/// Whether a list's buffer barriers take the UAV writes since the last one
/// into its widened history in place (`crate::host::widened_in_place`,
/// macOS port): the old way copies the whole history and the new
/// writes into a list made for `crate::widened::sync` at every barrier that
/// has widened RGB32 views to refresh (about 90,000 writes and 2 MB in
/// upstream' world frames, 50 to 90 ms a frame of growing and freeing heap
/// blocks), and makes the list of a barrier's expanded writes again each
/// time. In place, the buffers stay with the list, and keep their room from
/// one use to the next. The same writes reach `sync` in the same order.
/// Only with `MACBOX_WIDENED_IN_PLACE=1`, read once (at the first barrier).
///
/// This is side A of `MACBOX_AB` (`crate::ab`); a host list reads its
/// title list's side from its reset to its close ([`widened_in_place_at`]).
pub(crate) fn widened_in_place() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = in_place_rule(std::env::var("MACBOX_WIDENED_IN_PLACE").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_WIDENED_IN_PLACE=1: buffer barriers take new UAV writes into the widened history without copying it"
            );
        }
        on
    })
}

/// mac: [`widened_in_place`] on `MACBOX_AB` side `b` (`crate::ab`).
pub(crate) fn widened_in_place_at(b: bool) -> bool {
    crate::ab::flag_at("MACBOX_WIDENED_IN_PLACE", b, widened_in_place(), |v| in_place_rule(Some(v)))
}

/// macOS port : whether a write snapshot keeps only
/// the bytes each declared GPU write newly covers
/// (`crate::snapshot_spans::Spans`), instead of merging overlapping
/// declarations into one segment copied again whenever it grows. Only for
/// unmarked writes (marked ones keep no snapshot). Only with
/// `MACBOX_SNAPSHOT_SPANS=1`, read once.
///
/// mac: `MACBOX_AB=MACBOX_SNAPSHOT_SPANS` (`crate::ab`): a snapshot keeps
/// the form its first capture took until copy-back empties it
/// (`crate::shadow::Shadow::writing`), so a flip changes the next ones.
pub(crate) fn snapshot_spans() -> bool {
    #[cfg(test)]
    if tests::SPANS_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = spans_rule(std::env::var("MACBOX_SNAPSHOT_SPANS").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_SNAPSHOT_SPANS=1: write snapshots copy only the bytes no earlier declaration of the submission took"
            );
        }
        on
    });
    crate::ab::flag("MACBOX_SNAPSHOT_SPANS", a, |v| spans_rule(Some(v)))
}

/// `MACBOX_SNAPSHOT_SPANS`'s rule: on only for `1`.
fn spans_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// mac: whether a placed buffer view whose resource description has
/// Width 0 takes its range from the view (first element and element
/// count) on the Metal path (`crate::descriptor::metal::placed_len`), as
/// the console's descriptor does, instead of coming out empty. On unless
/// `MACBOX_PLACED_BY_VIEW=0`, read once.
pub(crate) fn placed_by_view() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_unless_zero(std::env::var("MACBOX_PLACED_BY_VIEW").ok().as_deref());
        if !on {
            tracing::info!("MACBOX_PLACED_BY_VIEW=0: placed buffer views of zero-width resources stay empty");
        }
        on
    })
}

/// The rule of switches on by default (`MACBOX_PLACED_BY_VIEW`, `MACBOX_VIEW_SHAPE_PADDING`): on unless `0`.
fn on_unless_zero(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// mac: whether the title's placed views are recorded in a canonical form
/// (`crate::descriptor::canonical_placed`): the padding words of their
/// resource and view descriptions, the view words past their dimension's
/// fields and the console's words 12 to 15 zeroed, so that equal views have
/// equal records and shapes (`MACBOX_VIEW_INLINE`), and the title's create
/// of one always makes its heap slot again. On unless
/// `MACBOX_VIEW_SHAPE_PADDING=0` (the title's words as written), read once.
pub(crate) fn view_shape_padding() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_unless_zero(std::env::var("MACBOX_VIEW_SHAPE_PADDING").ok().as_deref());
        if !on {
            tracing::info!("MACBOX_VIEW_SHAPE_PADDING=0: placed views are recorded with the title's padding words");
        }
        on
    })
}

/// Whether descriptor heap syncs (`crate::descriptor::sync_heaps`,
/// `crate::descriptor::host::sync_fast`) scan dirty pages in parallel with
/// verified-block fast skips, copy staged CPU descriptors via
/// `CopyDescriptorsSimple`, precompute `descriptor_as_data` words, skip
/// same-buffer retirements, and update the bindless census in place. Off
/// unless `MACBOX_HEAP_SYNC_FAST=1`.
///
/// mac: `MACBOX_AB=MACBOX_HEAP_SYNC_FAST` (`crate::ab`): read per heap-sync
/// pass; both sides leave `HostHeap` and `Viewed` in the same state.
pub(crate) fn heap_sync_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = heap_sync_fast_rule(std::env::var("MACBOX_HEAP_SYNC_FAST").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_HEAP_SYNC_FAST=1: heap syncs batch dirty pages, stage buffer views for CopyDescriptorsSimple, skip same-buffer retirements, and update census slots in place"
            );
        }
        on
    });
    crate::ab::flag("MACBOX_HEAP_SYNC_FAST", a, |v| heap_sync_fast_rule(Some(v)))
}

fn heap_sync_fast_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// Whether marked and snapshot copy-backs scan 8 bytes at a time, batch
/// marked-page tracker and guard locks, and write back only coalesced changed
/// byte spans (`crate::copy_back_spans`, `crate::shadow::copy_back_fast`).
/// Worker splitting stays under `MACBOX_COPY_BACK_SPLIT`. Off unless
/// `MACBOX_COPY_BACK_SPANS=1`.
///
/// mac: `MACBOX_AB=MACBOX_COPY_BACK_SPANS` (`crate::ab`): read per copy-back
/// call, and both sides leave `Shadow` and page guards in the same state.
pub(crate) fn copy_back_spans() -> bool {
    #[cfg(test)]
    if tests::COPY_BACK_SPANS_HERE.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = copy_back_spans_rule(std::env::var("MACBOX_COPY_BACK_SPANS").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_COPY_BACK_SPANS=1: marked and snapshot copy-backs word-scan pages, batch marked-page guard locks, and write back only changed byte spans"
            );
        }
        on
    });
    crate::ab::flag("MACBOX_COPY_BACK_SPANS", a, |v| copy_back_spans_rule(Some(v)))
}

/// `MACBOX_COPY_BACK_SPANS`'s rule: on only for `1`.
fn copy_back_spans_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// macOS port (18f33b86): whether a title copy made while a
/// submission is prepared (not into memory shown at two addresses) makes
/// only the pending refreshes whose queued ranges reach its window, leaving
/// the others queued until the submission's flush (`crate::host`,
/// `Batch::title_copied`). Off: every title copy makes all pending
/// refreshes first, as before. Only with `MACBOX_FLUSH_OVERLAPPING=1`, read
/// once.
///
/// mac: `MACBOX_AB=MACBOX_FLUSH_OVERLAPPING` (`crate::ab`): a submission's
/// batch takes the side once, when it is made.
pub(crate) fn flush_overlapping() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = overlapping_rule(std::env::var("MACBOX_FLUSH_OVERLAPPING").ok().as_deref());
        if on {
            tracing::info!(
                "MACBOX_FLUSH_OVERLAPPING=1: a title copy makes only the pending refreshes it can change"
            );
        }
        on
    });
    crate::ab::flag("MACBOX_FLUSH_OVERLAPPING", a, |v| overlapping_rule(Some(v)))
}

/// `MACBOX_FLUSH_OVERLAPPING`'s rule: on only for `1`.
fn overlapping_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `MACBOX_METAL_BC_CASTS`'s rule: on only for `1`.
fn bc_casts_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `MACBOX_WIDENED_IN_PLACE`'s rule: on only for `1`.
fn in_place_rule(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// What a heap sync does with a slot it finds rewritten with a view of a
/// placed texture. Without it
/// the slot is left null until a shader has read it: one submission of
/// zeros for the draws that pick it by index, an object black for a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacedAtOnce {
    /// Unset, empty or `0`: as before.
    Off,
    /// `1`: the slot is made at once when the texture's host texture is
    /// made already (making the view then makes no texture).
    Made,
    /// `keep`: as `1`, and a slot that held a host view keeps it until a
    /// shader has read the slot (the old texture for that submission
    /// instead of zeros; the title moving a texture leaves the same texels).
    Keep,
    /// `all`: every such slot is made at once, its texture made if it is
    /// not yet (the host textures the null rule spares: memory).
    All,
    /// `read`: as `keep`, and a slot a shader read through the heap in the
    /// last `MACBOX_PLACED_READ_FRAMES` frames is made at once as with
    /// `all` (`crate::placed_read`).
    Read,
}

impl PlacedAtOnce {
    /// Whether a view whose host texture is made is made at once.
    pub(crate) fn made(self) -> bool {
        self != PlacedAtOnce::Off
    }

    /// Whether a slot left for later keeps the host view it held (`keep`,
    /// and `read` for the slots it does not make at once).
    pub(crate) fn keeps(self) -> bool {
        matches!(self, PlacedAtOnce::Keep | PlacedAtOnce::Read)
    }
}

/// `MACBOX_PLACED_AT_ONCE`'s rule.
fn placed_rule(value: Option<&str>) -> PlacedAtOnce {
    match value.map(str::trim) {
        Some("1") => PlacedAtOnce::Made,
        Some("keep") => PlacedAtOnce::Keep,
        Some("all") => PlacedAtOnce::All,
        Some("read") => PlacedAtOnce::Read,
        _ => PlacedAtOnce::Off,
    }
}

/// `MACBOX_PLACED_AT_ONCE`, read once ([`PlacedAtOnce`]).
///
/// mac: `MACBOX_AB=MACBOX_PLACED_AT_ONCE` (`crate::ab`): side B is off
/// where A is on, else `all`, or `=<value>`; read once a slot a heap sync
/// makes. A slot made either way stays valid the other way: a view made at
/// once stays until the slot is rewritten, a slot left null is made when a
/// shader reads it.
pub(crate) fn placed_at_once() -> PlacedAtOnce {
    #[cfg(test)]
    if let Some(mode) = tests::PLACED_HERE.with(std::cell::Cell::get) {
        return mode;
    }
    static ON: OnceLock<PlacedAtOnce> = OnceLock::new();
    let a = *ON.get_or_init(|| {
        let mode = placed_rule(std::env::var("MACBOX_PLACED_AT_ONCE").ok().as_deref());
        match mode {
            PlacedAtOnce::Off => {}
            PlacedAtOnce::Made => tracing::info!(
                "MACBOX_PLACED_AT_ONCE=1: heap slots rewritten with views of placed textures whose host texture is made are made at once, not left null until read"
            ),
            PlacedAtOnce::Keep => tracing::info!(
                "MACBOX_PLACED_AT_ONCE=keep: as =1, and a slot that showed a view keeps it until a shader reads the slot, not null"
            ),
            PlacedAtOnce::All => tracing::info!(
                "MACBOX_PLACED_AT_ONCE=all: every heap slot rewritten with a view of a placed texture is made at once, its texture made if need be"
            ),
            // Its line is `crate::placed_read`'s, with the window.
            PlacedAtOnce::Read => {}
        }
        mode
    });
    crate::ab::value(
        "MACBOX_PLACED_AT_ONCE",
        a,
        |a| if a.made() { PlacedAtOnce::Off } else { PlacedAtOnce::All },
        |v| placed_rule(Some(v)),
    )
}

/// Which views a record names whole instead of through the view table
/// (`crate::descriptor::inline`, after upstream's fork):
/// `MACBOX_VIEW_INLINE=1`, constant buffer views; `all`, also views of
/// placed memory. Unset or `0`: every view is a table entry, as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ViewInline {
    Off,
    Constants,
    All,
}

/// `MACBOX_VIEW_INLINE`'s rule.
fn view_inline_rule(value: Option<&str>) -> ViewInline {
    match value.map(str::trim) {
        Some("1") => ViewInline::Constants,
        Some("all") => ViewInline::All,
        _ => ViewInline::Off,
    }
}

/// `MACBOX_VIEW_INLINE`, read once ([`ViewInline`]).
pub(crate) fn view_inline() -> ViewInline {
    static ON: OnceLock<ViewInline> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = view_inline_rule(std::env::var("MACBOX_VIEW_INLINE").ok().as_deref());
        match mode {
            ViewInline::Off => {}
            ViewInline::Constants => tracing::info!(
                "MACBOX_VIEW_INLINE=1: constant buffer views are named whole in their records, not entries of the view table"
            ),
            ViewInline::All => tracing::info!(
                "MACBOX_VIEW_INLINE=all: constant buffer views and views of placed memory are named whole in their records, not entries of the view table"
            ),
        }
        mode
    })
}

#[cfg(test)]
mod view_inline_tests {
    use super::{ViewInline, view_inline_rule};

    #[test]
    fn views_are_entries_unless_the_switch_says_otherwise() {
        assert_eq!(view_inline_rule(None), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("0")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("yes")), ViewInline::Off);
        assert_eq!(view_inline_rule(Some("1")), ViewInline::Constants);
        assert_eq!(view_inline_rule(Some(" all ")), ViewInline::All);
    }
}

#[cfg(test)]
mod census_tests {
    use super::{bc_casts_rule, census_rule, in_place_rule};

    #[test]
    fn metal_bc_casts_are_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2")] {
            assert!(!bc_casts_rule(off), "{off:?}");
        }
        assert!(bc_casts_rule(Some("1")) && bc_casts_rule(Some(" 1 ")));
    }

    #[test]
    fn widened_in_place_is_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("2")] {
            assert!(!in_place_rule(off), "{off:?}");
        }
        assert!(in_place_rule(Some("1")) && in_place_rule(Some(" 1 ")));
    }

    #[test]
    fn the_census_switch_is_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("true"), Some("2")] {
            assert!(!census_rule(off), "{off:?}");
        }
        assert!(census_rule(Some("1")));
        assert!(census_rule(Some(" 1 ")));
    }

    #[test]
    fn placed_views_at_once_are_off_by_default() {
        use super::{PlacedAtOnce, placed_rule};
        for off in [None, Some(""), Some("0"), Some("yes"), Some("true"), Some("2"), Some("Keep")] {
            assert_eq!(placed_rule(off), PlacedAtOnce::Off, "{off:?}");
            assert!(!placed_rule(off).made());
        }
        assert_eq!(placed_rule(Some(" 1 ")), PlacedAtOnce::Made);
        assert_eq!(placed_rule(Some("keep")), PlacedAtOnce::Keep);
        assert_eq!(placed_rule(Some("all")), PlacedAtOnce::All);
        assert_eq!(placed_rule(Some(" read ")), PlacedAtOnce::Read);
        assert!(
            [PlacedAtOnce::Made, PlacedAtOnce::Keep, PlacedAtOnce::All, PlacedAtOnce::Read].iter().all(|m| m.made())
        );
        // `read` keeps a slot's old view where it does not make it at once.
        assert_eq!(
            [PlacedAtOnce::Off, PlacedAtOnce::Made, PlacedAtOnce::Keep, PlacedAtOnce::All, PlacedAtOnce::Read]
                .map(PlacedAtOnce::keeps),
            [false, false, true, false, true]
        );
        // Read once; the tests never set it.
        if std::env::var_os("MACBOX_PLACED_AT_ONCE").is_none() {
            assert_eq!(super::placed_at_once(), PlacedAtOnce::Off);
        }
    }

    #[test]
    fn the_census_batch_is_off_by_default() {
        // Read once; the tests never set it.
        if std::env::var_os("MACBOX_CENSUS_BATCH").is_none() {
            assert!(!super::census_batch());
        }
    }
}

#[cfg(test)]
mod clamp_tests {
    use super::{clamps, dispatch_rule};

    #[test]
    fn the_clamp_switch_is_off_unless_it_is_1_or_hoist() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("batch"), Some("2")] {
            assert_eq!(clamps(off), [false, false], "{off:?}");
        }
        assert_eq!(clamps(Some("1")), [true, true]);
        assert_eq!(clamps(Some(" 1 ")), [true, true]);
        assert_eq!(clamps(Some("hoist")), [true, false]);
    }

    #[test]
    fn the_dispatch_clamp_switch_is_off_unless_it_is_1() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("hoist"), Some("2")] {
            assert!(!dispatch_rule(off), "{off:?}");
        }
        assert!(dispatch_rule(Some("1")));
        assert!(dispatch_rule(Some(" 1 ")));
    }
}

/// mac: `MACBOX_AB` (`crate::ab`): side B of each switch read here. The
/// tests set none of these switches, so side A is each one's default.
#[cfg(test)]
mod ab_tests {
    use super::*;

    /// Runs `f` with `MACBOX_AB=<toggle>` on side `b` on this thread.
    fn with(toggle: &str, b: bool, f: impl FnOnce()) {
        crate::ab::force(Some(crate::ab::parse(toggle).unwrap()), b);
        f();
        crate::ab::force(None, false);
    }

    fn unset(names: &[&str]) -> bool {
        names.iter().all(|n| std::env::var_os(n).is_none())
    }

    #[test]
    fn on_off_switches_read_the_opposite_or_the_value_on_side_b() {
        if !unset(&["MACBOX_FLUSH_OVERLAPPING", "MACBOX_SNAPSHOT_SPANS", "MACBOX_HEAP_SYNC_FAST", "MACBOX_COPY_BACK_SPANS", "MACBOX_SYNC_EPOCH", "MACBOX_WIDENED_IN_PLACE"]) {
            return;
        }
        assert!(!flush_overlapping() && !snapshot_spans() && !heap_sync_fast() && !copy_back_spans() && !sync_epoch(|| false) && !widened_in_place());
        with("MACBOX_FLUSH_OVERLAPPING:10", true, || assert!(flush_overlapping()));
        with("MACBOX_FLUSH_OVERLAPPING:10", false, || assert!(!flush_overlapping(), "side A: as set"));
        with("MACBOX_FLUSH_OVERLAPPING=0:10", true, || assert!(!flush_overlapping(), "=0 on side B: off (A/A)"));
        with("MACBOX_SNAPSHOT_SPANS:10", true, || {
            assert!(snapshot_spans());
            assert!(!flush_overlapping(), "another switch keeps side A");
        });
        with("MACBOX_HEAP_SYNC_FAST:10", true, || {
            assert!(heap_sync_fast());
            assert!(!snapshot_spans(), "another switch keeps side A");
        });
        with("MACBOX_COPY_BACK_SPANS:10", true, || {
            assert!(copy_back_spans());
            assert!(!snapshot_spans(), "another switch keeps side A");
        });
        with("MACBOX_SYNC_EPOCH:10", true, || assert!(sync_epoch(|| false)));
        // A list's side, not the side now.
        with("MACBOX_WIDENED_IN_PLACE:10", false, || {
            assert!(widened_in_place_at(true) && !widened_in_place_at(false));
        });
    }

    #[test]
    fn quick_sync_flips_only_its_views() {
        if !unset(&["MACBOX_QUICK_SYNC"]) {
            return;
        }
        let a = quick_sync(|| true);
        with("MACBOX_QUICK_SYNC:10", true, || assert_eq!(quick_sync(|| true), [a[0], !a[1]]));
        with("MACBOX_QUICK_SYNC=views:10", true, || assert_eq!(quick_sync(|| true), [a[0], true]));
        with("MACBOX_QUICK_SYNC=0:10", true, || assert_eq!(quick_sync(|| true), [a[0], false]));
    }

    #[test]
    fn placed_views_are_made_at_once_on_side_b_where_side_a_leaves_them() {
        if !unset(&["MACBOX_PLACED_AT_ONCE"]) {
            return;
        }
        assert_eq!(placed_at_once(), PlacedAtOnce::Off);
        with("MACBOX_PLACED_AT_ONCE:10", true, || assert_eq!(placed_at_once(), PlacedAtOnce::All));
        with("MACBOX_PLACED_AT_ONCE=keep:10", true, || assert_eq!(placed_at_once(), PlacedAtOnce::Keep));
        with("MACBOX_PLACED_AT_ONCE=read:10", true, || assert_eq!(placed_at_once(), PlacedAtOnce::Read));
    }

    #[test]
    fn clamps_flip_per_list_and_take_the_dispatch_clamps_along() {
        if !unset(&["MACBOX_BATCH_CLAMPS", "MACBOX_DISPATCH_CLAMPS"]) {
            return;
        }
        assert_eq!(batch_clamps_at(false), [false, false]);
        with("MACBOX_BATCH_CLAMPS:10", false, || {
            assert_eq!(batch_clamps_at(true), [true, true], "a list on side B");
            assert_eq!(batch_clamps_at(false), [false, false], "a list on side A");
            assert!(!dispatch_clamps_at(true), "dispatch clamps not asked for: off on both sides");
        });
        with("MACBOX_BATCH_CLAMPS=hoist:10", false, || assert_eq!(batch_clamps_at(true), [true, false]));
        // Dispatch clamps asked for on side B only hoist where side B hoists.
        with("MACBOX_DISPATCH_CLAMPS:10", false, || {
            assert!(!dispatch_clamps_at(true), "side A does not hoist the draws' clamps");
        });
    }

    #[test]
    fn the_copy_order_split_flips_per_list() {
        if !unset(&["MACBOX_COPY_ORDER"]) || tests::FORCED_COPY_ORDER.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            return;
        }
        assert_eq!(copy_order_split_at(false), None);
        with("MACBOX_COPY_ORDER:10", false, || {
            // (Another test may force the split on meanwhile: then both are.)
            if tests::FORCED_COPY_ORDER.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                assert_eq!(copy_order_split_at(true), Some(usize::MAX));
                assert_eq!(copy_order_split_at(false), None);
            }
        });
        with("MACBOX_COPY_ORDER=split:4096:10", false, || {
            if tests::FORCED_COPY_ORDER.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                assert_eq!(copy_order_split_at(true), Some(4096));
            }
        });
    }
}

/// [`lock_writers`]' rule: helper lanes, low keys.
fn writers(value: Option<&str>, default: bool) -> [bool; 2] {
    match value {
        Some("helpers") => [true, false],
        value => [setting(value, default); 2],
    }
}

/// `MACBOX_ASYNC_HEAP_SYNC`'s rule (`crate::descriptor::ahead`): off when
/// unset, empty or `0`; else on, and the milliseconds between a round of
/// the heap sync and the next while the GPU still runs: 8 for `1` (or
/// anything that is no number), a larger number for itself.
pub(crate) fn heap_sync_pause(value: Option<&str>) -> Option<u64> {
    match value {
        None | Some("" | "0") => None,
        Some(v) => Some(v.parse::<u64>().ok().filter(|&ms| ms > 1).unwrap_or(8)),
    }
}

/// `MACBOX_HEAP_LOCKS`'s rule (`crate::descriptor::slots`): whether a host
/// heap's slots get locks of their own, and whether lock waits and made
/// slots are counted. Unset, empty or `0`: neither, as before; `count`:
/// the one lock as before, counted; anything else: both.
pub(crate) fn heap_locks(value: Option<&str>) -> [bool; 2] {
    match value {
        None | Some("" | "0") => [false, false],
        Some("count") => [false, true],
        Some(_) => [true, true],
    }
}

/// `MACBOX_HEAP_SYNC_THREADS`'s rule (`crate::descriptor::pool`): the
/// threads a heap sync makes a pass's changed slots on, its own among them;
/// 1 is the syncing thread alone, as before. Unset, no number, 0 or 1: 1;
/// a larger number: itself, `most` at most. Always 1 unless the heap's
/// slots have locks of their own (`split`, `MACBOX_HEAP_LOCKS=1`).
pub(crate) fn heap_sync_threads(value: Option<&str>, split: bool, most: usize) -> usize {
    let asked = value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1);
    if split { asked.clamp(1, most.max(1)) } else { 1 }
}

/// mac: what `MACBOX_ALIAS_PHYSICAL` asks of the title's physical pages
///.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AliasPhysical {
    /// Unset, empty or `0`: nothing, not even the counts (`crate::physical_runs`);
    /// each section is a pagefile section, as before.
    Off,
    /// `count`, or a value that names nothing built: stage 2's counts alone.
    Count,
    /// `cpu`: each section is backed by a CPU-visible D3D12 heap and every
    /// title view of its pages is remapped onto it (macOS port's
    /// section heap): the heap backing alone, with the counts; the GPU still
    /// reads the pages through host copies.
    Cpu,
    /// `gpu`: `cpu`, and one reserved buffer per piece of each placeholder
    /// reservation, tiled from the heaps as the title maps its pages
    /// (`crate::alias_physical`). A range that is one unbroken run of one
    /// section's pages is a view of a placed buffer over that section's heap
    /// (canonical: every title address of a page reaches one GPU range);
    /// other ranges in one piece are views of the piece.
    Gpu,
    /// `gpu-tiles`: `gpu` without the section views: every range in one piece
    /// is a view of the piece (I4's order, for comparison).
    GpuTiles,
    /// `gpu-single`: `gpu-tiles`, but a range with a page shown at two or
    /// more addresses keeps its copy.
    GpuSingle,
    /// `verify`: `gpu`'s heaps, pieces, tile flushes and views, but nothing
    /// is drawn through the views: every lookup keeps its host copy, as with
    /// the switch off, and each view `gpu` would have bound is checked on the
    /// CPU against the title's bytes (`crate::alias_verify`,
    /// `internal notes`).
    Verify,
    /// `verify-tiles`: `verify` in `gpu-tiles`' order (no section views).
    VerifyTiles,
    /// `gpu-sections`: `gpu`'s views of sections alone: no reserved pieces,
    /// no tile mappings, no sink and no flush. A range that is one run of one
    /// section's pages is a view of the placed buffer over the section's heap
    /// (every title address of a page reaches that one GPU range); every other
    /// range keeps its host copy, as with the switch off
    ///.
    GpuSections,
    /// `verify-sections`: `verify` for `gpu-sections` (views of sections only,
    /// checked, never drawn through).
    VerifySections,
    /// `gpu-ranges-old`: `gpu` with I4b's rule for views beside copies (a
    /// lookup over tiles views of the other kind hold keeps a copy, and
    /// nothing else), for comparison with the one-range rule.
    GpuRangesOld,
    /// `verify-ranges-old`: `verify` with I4b's rule, as `gpu-ranges-old`.
    VerifyRangesOld,
}

impl AliasPhysical {
    /// Whether the title's sections get heaps.
    pub(crate) fn heaps(self) -> bool {
        matches!(
            self,
            AliasPhysical::Cpu
                | AliasPhysical::Gpu
                | AliasPhysical::GpuTiles
                | AliasPhysical::GpuSingle
                | AliasPhysical::Verify
                | AliasPhysical::VerifyTiles
                | AliasPhysical::GpuSections
                | AliasPhysical::VerifySections
                | AliasPhysical::GpuRangesOld
                | AliasPhysical::VerifyRangesOld
        )
    }

    /// Whether the GPU side is on (`crate::alias_physical`): the GPU reads the
    /// pages through views of the sections' heaps and (but `gpu-sections`)
    /// of the reservations' pieces, or (`verify`) their views are checked
    /// and not used.
    pub(crate) fn gpu(self) -> bool {
        matches!(
            self,
            AliasPhysical::Gpu
                | AliasPhysical::GpuTiles
                | AliasPhysical::GpuSingle
                | AliasPhysical::Verify
                | AliasPhysical::VerifyTiles
                | AliasPhysical::GpuSections
                | AliasPhysical::VerifySections
                | AliasPhysical::GpuRangesOld
                | AliasPhysical::VerifyRangesOld
        )
    }

    /// Whether the reservations get pieces, reserved buffers tiled from the
    /// heaps as the title maps its pages (all GPU modes but `gpu-sections`
    /// and `verify-sections`, which never map a tile).
    pub(crate) fn pieces(self) -> bool {
        self.gpu() && !matches!(self, AliasPhysical::GpuSections | AliasPhysical::VerifySections)
    }

    /// Whether runs of a section's pages are views of the section's heap
    /// (`=gpu`, canonical views first; `=verify` checks them).
    pub(crate) fn canonical(self) -> bool {
        matches!(
            self,
            AliasPhysical::Gpu
                | AliasPhysical::Verify
                | AliasPhysical::GpuSections
                | AliasPhysical::VerifySections
                | AliasPhysical::GpuRangesOld
                | AliasPhysical::VerifyRangesOld
        )
    }

    /// Whether a heap tile is reached through one GPU range at most while
    /// views reach it (`crate::one_range`): all canonical modes but
    /// `gpu-ranges-old` and `verify-ranges-old`, which keep I4b's rule.
    pub(crate) fn one_range(self) -> bool {
        self.canonical() && !matches!(self, AliasPhysical::GpuRangesOld | AliasPhysical::VerifyRangesOld)
    }

    /// Whether the views are only checked, never drawn through (`verify`,
    /// `verify-tiles`, `verify-sections`, `verify-ranges-old`).
    pub(crate) fn verify(self) -> bool {
        matches!(
            self,
            AliasPhysical::Verify
                | AliasPhysical::VerifyTiles
                | AliasPhysical::VerifySections
                | AliasPhysical::VerifyRangesOld
        )
    }

    /// The switch as written.
    pub(crate) fn name(self) -> &'static str {
        match self {
            AliasPhysical::Off => "MACBOX_ALIAS_PHYSICAL unset",
            AliasPhysical::Count => "MACBOX_ALIAS_PHYSICAL=count",
            AliasPhysical::Cpu => "MACBOX_ALIAS_PHYSICAL=cpu",
            AliasPhysical::Gpu => "MACBOX_ALIAS_PHYSICAL=gpu",
            AliasPhysical::GpuTiles => "MACBOX_ALIAS_PHYSICAL=gpu-tiles",
            AliasPhysical::GpuSingle => "MACBOX_ALIAS_PHYSICAL=gpu-single",
            AliasPhysical::Verify => "MACBOX_ALIAS_PHYSICAL=verify",
            AliasPhysical::VerifyTiles => "MACBOX_ALIAS_PHYSICAL=verify-tiles",
            AliasPhysical::GpuSections => "MACBOX_ALIAS_PHYSICAL=gpu-sections",
            AliasPhysical::VerifySections => "MACBOX_ALIAS_PHYSICAL=verify-sections",
            AliasPhysical::GpuRangesOld => "MACBOX_ALIAS_PHYSICAL=gpu-ranges-old",
            AliasPhysical::VerifyRangesOld => "MACBOX_ALIAS_PHYSICAL=verify-ranges-old",
        }
    }
}

/// mac: `MACBOX_WITHHELD_COPIES` (`internal notes`, "Withheld
/// writes"): which ranges written by programs using title memory stop being
/// written through an alias (`MACBOX_ALIAS_BUFFERS`) or a view
/// (`MACBOX_ALIAS_PHYSICAL=gpu`) and get a host copy instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WithheldCopies {
    /// Unset, empty or `0`: none, as before (withheld writes through an
    /// alias or a view are in title memory and stay).
    Off,
    /// `1`: a range in which a withheld write landed in title memory, from
    /// then on (carved at the submission's finish).
    Evidence,
    /// `all`: every range such a program binds for unordered access through
    /// a root view, before it is bound, whether its writes are withheld or
    /// not (for comparison).
    All,
}

/// [`WithheldCopies`], read once.
pub(crate) fn withheld_copies() -> WithheldCopies {
    static RULE: OnceLock<WithheldCopies> = OnceLock::new();
    *RULE.get_or_init(|| {
        let value = std::env::var("MACBOX_WITHHELD_COPIES").ok();
        let rule = withheld_copies_rule(value.as_deref());
        if rule != WithheldCopies::Off {
            tracing::info!(
                "MACBOX_WITHHELD_COPIES={}: {} gets a host copy, never an alias or a view, so that what \
                 programs using title memory write while it is withheld stays out of title memory; frame line \
                 'withheld writes'",
                value.as_deref().unwrap_or_default().trim(),
                if rule == WithheldCopies::All {
                    "every range such a program binds for unordered access through a root view"
                } else {
                    "a range in which a withheld write landed in title memory, from then on,"
                }
            );
        }
        rule
    })
}

fn withheld_copies_rule(value: Option<&str>) -> WithheldCopies {
    match value.map(str::trim) {
        Some("1") => WithheldCopies::Evidence,
        Some("all") => WithheldCopies::All,
        _ => WithheldCopies::Off,
    }
}

/// [`AliasPhysical`], read once (at the title's first `xmem` call that asks).
/// Any other value gives the counts alone, with a warning.
pub(crate) fn alias_physical() -> AliasPhysical {
    static RULE: OnceLock<AliasPhysical> = OnceLock::new();
    *RULE.get_or_init(|| {
        let value = std::env::var("MACBOX_ALIAS_PHYSICAL").ok();
        let (rule, known) = alias_physical_rule(value.as_deref());
        if !known {
            tracing::warn!(
                "MACBOX_ALIAS_PHYSICAL={}: not one of count, cpu, gpu, gpu-tiles, gpu-single, gpu-sections, gpu-ranges-old, \
                 verify, verify-tiles, verify-sections and verify-ranges-old; stage 2's counts alone",
                value.as_deref().unwrap_or_default()
            );
        }
        if rule != AliasPhysical::Off {
            tracing::info!(
                "MACBOX_ALIAS_PHYSICAL: stage 2's counts of the title's physical pages, in the physical pages line"
            );
        }
        rule
    })
}

/// [`alias_physical`]'s rule, and whether the value names something built.
fn alias_physical_rule(value: Option<&str>) -> (AliasPhysical, bool) {
    match value.map(str::trim) {
        None | Some("" | "0") => (AliasPhysical::Off, true),
        Some("count") => (AliasPhysical::Count, true),
        Some("cpu") => (AliasPhysical::Cpu, true),
        Some("gpu") => (AliasPhysical::Gpu, true),
        Some("gpu-tiles") => (AliasPhysical::GpuTiles, true),
        Some("gpu-single") => (AliasPhysical::GpuSingle, true),
        Some("verify") => (AliasPhysical::Verify, true),
        Some("verify-tiles") => (AliasPhysical::VerifyTiles, true),
        Some("gpu-sections") => (AliasPhysical::GpuSections, true),
        Some("verify-sections") => (AliasPhysical::VerifySections, true),
        Some("gpu-ranges-old") => (AliasPhysical::GpuRangesOld, true),
        Some("verify-ranges-old") => (AliasPhysical::VerifyRangesOld, true),
        Some(_) => (AliasPhysical::Count, false),
    }
}

/// A switch's state: `0` off, `1` on, anything else (and unset) `default`.
fn setting(value: Option<&str>, default: bool) -> bool {
    match value {
        Some("0") => false,
        Some("1") => true,
        _ => default,
    }
}

/// mac: why `MACBOX_AB` (`crate::ab`) cannot flip switch `name` in this
/// run (side B's `value`, if given), asked at the first present: a side
/// the switch's own rules refuse would measure nothing, or a picture the
/// line never runs with.
#[cfg(windows)]
pub(crate) fn ab_blocked(name: &str, value: Option<&str>) -> Option<String> {
    let _ = value;
    match name {
        "MACBOX_SYNC_EPOCH" if crate::host::unwaited::flights::on() => {
            Some("MACBOX_SYNC_EPOCH does nothing with MACBOX_FLIGHTS=1".to_owned())
        }
        "MACBOX_DISPATCH_CLAMPS" if !batch_clamps()[0] => {
            Some("MACBOX_DISPATCH_CLAMPS does nothing without MACBOX_BATCH_CLAMPS=1 or hoist".to_owned())
        }
        // `crate::alias` turns the aliasing on only with the split: off on
        // side B, commands before a title copy into aliased memory would
        // read its new bytes.
        "MACBOX_COPY_ORDER" if crate::alias::enabled() && copy_order_split_at(true).is_none() => Some(
            "MACBOX_ALIAS_BUFFERS is on, which needs MACBOX_COPY_ORDER=split on both sides \
             (side B may be =split:<bytes>)"
                .to_owned(),
        ),
        _ => None,
    }
}

/// The cache key `build` for translations made with these settings. A
/// setting that is off adds nothing, so the entries made without it stay
/// the ones read.
pub(crate) fn key(
    build: &[u8; 32],
    early_depth: bool,
    lock_writers: [bool; 2],
    lds_order: bool,
    exchange: bool,
    uav_size_level0: bool,
    walk: bool,
) -> [u8; 32] {
    if !early_depth
        && lock_writers == [false; 2]
        && !lds_order
        && !exchange
        && !uav_size_level0
        && !walk
    {
        return *build;
    }
    let mut h = blake3::Hasher::new();
    h.update(build);
    if early_depth {
        h.update(b"early depth");
    }
    if lock_writers[0] {
        h.update(b"atomic lock helpers");
    }
    if lock_writers[1] {
        h.update(b"atomic lock keys");
    }
    if lds_order {
        h.update(b"lds order");
    }
    if exchange {
        h.update(b"halves exchange");
    }
    if uav_size_level0 {
        h.update(b"uav size level 0");
    }
    if walk {
        h.update(b"halves walk");
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        AliasPhysical, WithheldCopies, alias_physical_rule, withheld_copies_rule, copy_order, epoch, heap_locks, copy_back_spans_rule, heap_sync_fast_rule, heap_sync_pause,
        on_unless_zero, heap_sync_threads, key, overlapping_rule, paired_cap, quick, setting, spans_rule, texture_workers,
        uav_size, whole_wave_lds, writers,
    };

    /// `MACBOX_PAIRED_MAX_VGPRS`: a number caps, anything else is no cap.
    #[test]
    fn the_paired_cap_is_a_number_or_none() {
        assert_eq!(paired_cap(None), 0);
        assert_eq!(paired_cap(Some("")), 0);
        assert_eq!(paired_cap(Some("x")), 0);
        assert_eq!(paired_cap(Some(" 64 ")), 64);
        assert_eq!(paired_cap(Some("0")), 0);
    }

    #[test]
    fn alias_physical_counts_only_when_set() {
        assert!(AliasPhysical::Gpu.heaps() && AliasPhysical::Gpu.gpu());
        assert!(AliasPhysical::Gpu.canonical() && !AliasPhysical::Gpu.verify());
        for tiles in [AliasPhysical::GpuTiles, AliasPhysical::GpuSingle] {
            assert!(tiles.heaps() && tiles.gpu() && !tiles.canonical() && !tiles.verify(), "{tiles:?}");
        }
        // Verify modes run the GPU side's bookkeeping and only check its views.
        let v = AliasPhysical::Verify;
        assert!(v.heaps() && v.gpu() && v.canonical() && v.verify());
        let v = AliasPhysical::VerifyTiles;
        assert!(v.heaps() && v.gpu() && !v.canonical() && v.verify());
        assert!(!AliasPhysical::Cpu.verify() && !AliasPhysical::Count.verify());
        // Sections alone: no pieces, no tiles.
        for s in [AliasPhysical::GpuSections, AliasPhysical::VerifySections] {
            assert!(s.heaps() && s.gpu() && s.canonical() && !s.pieces(), "{s:?}");
        }
        assert!(AliasPhysical::VerifySections.verify() && !AliasPhysical::GpuSections.verify());
        for pieces in [
            AliasPhysical::Gpu,
            AliasPhysical::Verify,
            AliasPhysical::GpuTiles,
            AliasPhysical::GpuSingle,
            AliasPhysical::VerifyTiles,
        ] {
            assert!(pieces.pieces(), "{pieces:?}");
        }
        assert!(!AliasPhysical::Cpu.pieces() && !AliasPhysical::Off.pieces());
        // The one-range rule: every canonical mode but the old ones.
        for one in [
            AliasPhysical::Gpu,
            AliasPhysical::Verify,
            AliasPhysical::GpuSections,
            AliasPhysical::VerifySections,
        ] {
            assert!(one.one_range(), "{one:?}");
        }
        for old in [AliasPhysical::GpuRangesOld, AliasPhysical::VerifyRangesOld] {
            assert!(old.gpu() && old.canonical() && old.pieces() && !old.one_range(), "{old:?}");
        }
        assert!(AliasPhysical::VerifyRangesOld.verify() && !AliasPhysical::GpuRangesOld.verify());
        for tiles in [AliasPhysical::GpuTiles, AliasPhysical::GpuSingle, AliasPhysical::VerifyTiles] {
            assert!(!tiles.one_range(), "{tiles:?}");
        }
        assert!(AliasPhysical::Cpu.heaps() && !AliasPhysical::Cpu.gpu());
        assert!(!AliasPhysical::Count.heaps() && !AliasPhysical::Off.heaps());
        for off in [None, Some(""), Some("0")] {
            assert_eq!(
                alias_physical_rule(off),
                (AliasPhysical::Off, true),
                "{off:?}"
            );
        }
        for (value, rule) in [
            ("count", AliasPhysical::Count),
            (" count ", AliasPhysical::Count),
            ("cpu", AliasPhysical::Cpu),
            (" cpu ", AliasPhysical::Cpu),
            ("gpu", AliasPhysical::Gpu),
            ("gpu-tiles", AliasPhysical::GpuTiles),
            ("gpu-single", AliasPhysical::GpuSingle),
            ("verify", AliasPhysical::Verify),
            (" verify-tiles", AliasPhysical::VerifyTiles),
            ("gpu-sections", AliasPhysical::GpuSections),
            ("verify-sections ", AliasPhysical::VerifySections),
            ("gpu-ranges-old", AliasPhysical::GpuRangesOld),
            ("verify-ranges-old", AliasPhysical::VerifyRangesOld),
        ] {
            assert_eq!(alias_physical_rule(Some(value)), (rule, true), "{value:?}");
        }
        // Any other value: the counts, with a warning.
        for other in [Some("1"), Some("GPU"), Some("CPU"), Some("yes")] {
            assert_eq!(
                alias_physical_rule(other),
                (AliasPhysical::Count, false),
                "{other:?}"
            );
        }
    }

    #[test]
    fn withheld_copies_by_evidence_or_for_all() {
        for off in [None, Some(""), Some("0"), Some("yes"), Some("ALL")] {
            assert_eq!(withheld_copies_rule(off), WithheldCopies::Off, "{off:?}");
        }
        assert_eq!(withheld_copies_rule(Some("1")), WithheldCopies::Evidence);
        assert_eq!(withheld_copies_rule(Some(" 1 ")), WithheldCopies::Evidence);
        assert_eq!(withheld_copies_rule(Some("all")), WithheldCopies::All);
    }

    thread_local! {
        /// `snapshot_spans` is on for this thread's snapshots ([`SpansHere`]).
        pub(crate) static SPANS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// While it lives, `snapshot_spans` is on for snapshots this thread
    /// starts, as with `MACBOX_SNAPSHOT_SPANS=1` (other threads' tests keep
    /// the default form).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct SpansHere;

    impl SpansHere {
        #[cfg_attr(not(windows), allow(dead_code))]
        pub(crate) fn new() -> Self {
            SPANS_HERE.with(|on| on.set(true));
            SpansHere
        }
    }

    impl Drop for SpansHere {
        fn drop(&mut self) {
            SPANS_HERE.with(|on| on.set(false));
        }
    }

    #[test]
    fn heap_sync_fast_is_on_only_when_asked_for() {
        assert!(heap_sync_fast_rule(Some("1")));
        assert!(heap_sync_fast_rule(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("2"), Some("on")] {
            assert!(!heap_sync_fast_rule(off), "{off:?}");
        }
    }

    thread_local! {
        /// `copy_back_spans` is on for this thread's copy-backs ([`CopyBackSpansHere`]).
        pub(crate) static COPY_BACK_SPANS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct CopyBackSpansHere;

    impl CopyBackSpansHere {
        #[cfg_attr(not(windows), allow(dead_code))]
        pub(crate) fn new() -> Self {
            COPY_BACK_SPANS_HERE.with(|on| on.set(true));
            CopyBackSpansHere
        }
    }

    impl Drop for CopyBackSpansHere {
        fn drop(&mut self) {
            COPY_BACK_SPANS_HERE.with(|on| on.set(false));
        }
    }

    #[test]
    fn copy_back_spans_are_on_only_when_asked_for() {
        assert!(copy_back_spans_rule(Some("1")));
        assert!(copy_back_spans_rule(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("2"), Some("on")] {
            assert!(!copy_back_spans_rule(off), "{off:?}");
        }
    }

    thread_local! {
        /// `placed_at_once` on this thread, whatever the environment says
        /// ([`PlacedHere`]).
        pub(crate) static PLACED_HERE: std::cell::Cell<Option<super::PlacedAtOnce>> =
            const { std::cell::Cell::new(None) };
    }

    /// While it lives, `placed_at_once` is `mode` on this thread: for tests
    /// that assert what a heap sync does with a placed view under one rule,
    /// so that `MACBOX_PLACED_AT_ONCE` set for the suite (or `=read`'s
    /// history, one per process, filled by other tests) does not change it.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct PlacedHere(Option<super::PlacedAtOnce>);

    impl PlacedHere {
        #[cfg_attr(not(windows), allow(dead_code))]
        pub(crate) fn new(mode: super::PlacedAtOnce) -> Self {
            PlacedHere(PLACED_HERE.with(|here| here.replace(Some(mode))))
        }
    }

    impl Drop for PlacedHere {
        fn drop(&mut self) {
            PLACED_HERE.with(|here| here.set(self.0));
        }
    }

    #[test]
    fn a_placed_rule_pinned_here_holds_on_this_thread_only() {
        use super::{PlacedAtOnce, placed_at_once};
        let outside = placed_at_once();
        {
            let _read = PlacedHere::new(PlacedAtOnce::Read);
            assert_eq!(placed_at_once(), PlacedAtOnce::Read);
            {
                let _off = PlacedHere::new(PlacedAtOnce::Off);
                assert_eq!(placed_at_once(), PlacedAtOnce::Off);
            }
            assert_eq!(placed_at_once(), PlacedAtOnce::Read, "the outer pin is back");
            assert_eq!(std::thread::spawn(placed_at_once).join().unwrap(), outside, "other threads keep theirs");
        }
        assert_eq!(placed_at_once(), outside);
    }

    #[test]
    fn flushing_only_overlapping_refreshes_is_on_only_when_asked_for() {
        assert!(overlapping_rule(Some("1")));
        for off in [None, Some(""), Some("0"), Some("2"), Some("yes")] {
            assert!(!overlapping_rule(off), "{off:?}");
        }
    }

    #[test]
    fn placed_by_view_is_on_unless_turned_off() {
        for on in [None, Some(""), Some("1"), Some("yes")] {
            assert!(on_unless_zero(on), "{on:?}");
        }
        assert!(!on_unless_zero(Some("0")));
        assert!(!on_unless_zero(Some(" 0 ")));
    }

    #[test]
    fn snapshot_spans_are_on_only_when_asked_for() {
        assert!(spans_rule(Some("1")));
        assert!(spans_rule(Some(" 1 ")));
        for off in [None, Some(""), Some("0"), Some("2"), Some("on")] {
            assert!(!spans_rule(off), "{off:?}");
        }
    }

    #[test]
    fn texture_workers_are_a_quarter_of_the_cpus_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some("1"), Some("many")] {
            assert_eq!(texture_workers(off, 18), Some(4), "{off:?}");
            assert_eq!(texture_workers(off, 14), Some(3), "{off:?}");
            assert_eq!(texture_workers(off, 8), Some(2), "{off:?}");
            assert_eq!(texture_workers(off, 4), None, "{off:?}");
            assert_eq!(texture_workers(off, 1), None, "{off:?}");
        }
        assert_eq!(texture_workers(Some("6"), 18), Some(6));
        assert_eq!(texture_workers(Some(" 6 "), 14), Some(6));
        assert_eq!(texture_workers(Some("64"), 14), Some(14));
        assert_eq!(texture_workers(Some("2"), 18), Some(2));
        // Two asked for on a one-CPU machine: none, as before.
        assert_eq!(texture_workers(Some("2"), 1), None);
    }

    #[test]
    fn the_epoch_skip_is_on_only_when_asked_for() {
        assert!(epoch(Some("1")));
        // Unset, `0`, or a word: every request refreshes, as the bench needs.
        for off in [None, Some(""), Some("0"), Some("2"), Some("on"), Some("yes")] {
            assert!(!epoch(off), "{off:?}");
        }
    }

    /// How many tests have the copy-order split forced on right now.
    pub(crate) static FORCED_COPY_ORDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// While it lives, `copy_order_split` is on for the process, as with
    /// `MACBOX_COPY_ORDER=split` (other tests then only note what their
    /// lists read).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) struct ForcedCopyOrder;

    #[cfg_attr(not(windows), allow(dead_code))]
    impl ForcedCopyOrder {
        pub(crate) fn on() -> ForcedCopyOrder {
            FORCED_COPY_ORDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ForcedCopyOrder
        }
    }

    impl Drop for ForcedCopyOrder {
        fn drop(&mut self) {
            FORCED_COPY_ORDER.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn the_copy_order_switch_is_split_with_an_optional_bound() {
        for off in [None, Some(""), Some("0"), Some("1"), Some("keep"), Some("split:"), Some("split:0"), Some("split:x"), Some("splits")] {
            assert_eq!(copy_order(off), None, "{off:?}");
        }
        assert_eq!(copy_order(Some("split")), Some(usize::MAX));
        assert_eq!(copy_order(Some(" split ")), Some(usize::MAX));
        assert_eq!(copy_order(Some("split:256")), Some(256));
        assert_eq!(copy_order(Some("split:65536")), Some(65536));
    }

    #[test]
    fn the_size_query_switch_is_all_programs_or_a_list_of_hashes() {
        assert_eq!(uav_size(None), (false, vec![]));
        assert_eq!(uav_size(Some("")), (false, vec![]));
        assert_eq!(uav_size(Some("0")), (false, vec![]));
        assert_eq!(uav_size(Some("1")), (true, vec![]));
        assert_eq!(uav_size(Some("yes")), (false, vec![]));
        let two = vec!["0123456789abcdef".to_owned(), "fedcba9876543210".to_owned()];
        assert_eq!(uav_size(Some("0123456789ABCDEF, fedcba9876543210")), (false, two.clone()));
        // A list with a wrong entry is no list: nothing is turned on.
        assert_eq!(uav_size(Some("0123456789abcdef,1")), (false, vec![]));
        // Native Metal defaults to all programs when unset, while allowing explicit opt-out or hash lists.
        assert_eq!(super::uav_size_with_default(None, true), (true, vec![]));
        assert_eq!(super::uav_size_with_default(Some("0"), true), (false, vec![]));
        assert_eq!(super::uav_size_with_default(Some(""), true), (false, vec![]));
        assert_eq!(
            super::uav_size_with_default(Some("0123456789ABCDEF, fedcba9876543210"), true),
            (false, two)
        );
    }

    #[test]
    fn the_whole_wave_lds_list_is_every_program_unless_it_names_some() {
        assert_eq!(whole_wave_lds(None), None);
        assert_eq!(whole_wave_lds(Some("")), None);
        assert_eq!(whole_wave_lds(Some(" ")), None);
        assert_eq!(whole_wave_lds(Some("0")), Some(vec![]));
        let two = vec!["0011223344556677".to_owned(), "8899aabbccddeeff".to_owned()];
        assert_eq!(whole_wave_lds(Some("0011223344556677, 8899AABBCCDDEEFF")), Some(two));
        // A list with a wrong entry is no list: every program, as unset.
        assert_eq!(whole_wave_lds(Some("0011223344556677,1")), None);
    }

    #[test]
    fn the_heap_sync_ahead_is_off_unless_asked_and_takes_its_pause() {
        assert_eq!(heap_sync_pause(None), None);
        assert_eq!(heap_sync_pause(Some("")), None);
        assert_eq!(heap_sync_pause(Some("0")), None);
        assert_eq!(heap_sync_pause(Some("1")), Some(8));
        assert_eq!(heap_sync_pause(Some("yes")), Some(8));
        assert_eq!(heap_sync_pause(Some("4")), Some(4));
        assert_eq!(heap_sync_pause(Some("1000")), Some(1000));
    }

    #[test]
    fn the_heap_locks_are_one_and_uncounted_unless_asked() {
        assert_eq!(heap_locks(None), [false, false]);
        assert_eq!(heap_locks(Some("")), [false, false]);
        assert_eq!(heap_locks(Some("0")), [false, false]);
        assert_eq!(heap_locks(Some("count")), [false, true]);
        assert_eq!(heap_locks(Some("1")), [true, true]);
        assert_eq!(heap_locks(Some("yes")), [true, true]);
    }

    #[test]
    fn a_heap_sync_has_one_thread_unless_asked_and_the_locks_are_split() {
        for value in [None, Some(""), Some("0"), Some("1"), Some("yes"), Some("-3")] {
            assert_eq!(heap_sync_threads(value, true, 8), 1, "{value:?}");
        }
        assert_eq!(heap_sync_threads(Some("2"), true, 8), 2);
        assert_eq!(heap_sync_threads(Some(" 4 "), true, 8), 4);
        assert_eq!(heap_sync_threads(Some("64"), true, 8), 8);
        for value in [None, Some("1"), Some("4"), Some("64")] {
            assert_eq!(heap_sync_threads(value, false, 8), 1, "{value:?} without the split locks");
        }
    }

    #[test]
    fn the_quick_sync_switch_names_its_parts() {
        for default in [false, true] {
            assert_eq!(quick(Some("0"), default), [false, false]);
            assert_eq!(quick(Some("maps"), default), [true, false]);
            assert_eq!(quick(Some("views"), default), [false, true]);
            assert_eq!(quick(Some("1"), default), [true, true]);
            assert_eq!(quick(None, default), [default, default]);
            assert_eq!(quick(Some("both"), default), [default, default]);
        }
    }

    #[test]
    fn a_switch_is_off_at_0_on_at_1_and_else_the_default() {
        for default in [false, true] {
            assert!(!setting(Some("0"), default));
            assert!(setting(Some("1"), default));
            assert_eq!(setting(None, default), default);
            assert_eq!(setting(Some(""), default), default);
            assert_eq!(setting(Some("yes"), default), default);
        }
    }

    #[test]
    fn the_lock_writers_switch_has_three_states() {
        for default in [false, true] {
            assert_eq!(writers(Some("0"), default), [false, false]);
            assert_eq!(writers(Some("helpers"), default), [true, false]);
            assert_eq!(writers(Some("1"), default), [true, true]);
            assert_eq!(writers(None, default), [default, default]);
            assert_eq!(writers(Some("keys"), default), [default, default]);
        }
    }

    /// Every combination of the settings is a key of its own; all off is
    /// the key without them; early depth alone is what it was before the
    /// lock settings came, the three of them without the LDS order what
    /// they were before it came, and all four without the exchange what
    /// they were before that came; and every key without the walk is what
    /// it was before the walk came.
    #[test]
    fn each_combination_of_settings_has_cache_entries_of_its_own() {
        let build = [7u8; 32];
        assert_eq!(
            key(&build, false, [false, false], false, false, false, false),
            build
        );
        let of = |build: &[u8; 32], n: u8| {
            key(
                build,
                n & 1 != 0,
                [n & 2 != 0, n & 4 != 0],
                n & 8 != 0,
                n & 16 != 0,
                n & 32 != 0,
                n & 64 != 0,
            )
        };
        let mut keys = std::collections::HashSet::new();
        for n in 0..128u8 {
            let k = of(&build, n);
            assert_eq!(k, of(&build, n));
            keys.insert(k);
            // Over another build (other settings, another translator).
            assert!(n == 0 || k != of(&[8u8; 32], n));
        }
        assert_eq!(keys.len(), 128);
        // The exchange and the level-0 size query, as before the walk.
        let mut two = blake3::Hasher::new();
        two.update(&build);
        two.update(b"halves exchange");
        two.update(b"uav size level 0");
        assert_eq!(of(&build, 48), *two.finalize().as_bytes());
        two = blake3::Hasher::new();
        two.update(&build);
        two.update(b"halves exchange");
        two.update(b"halves walk");
        assert_eq!(of(&build, 80), *two.finalize().as_bytes());
        let mut early = blake3::Hasher::new();
        early.update(&build);
        early.update(b"early depth");
        assert_eq!(
            key(&build, true, [false, false], false, false, false, false),
            *early.finalize().as_bytes()
        );
        let mut four = blake3::Hasher::new();
        four.update(&build);
        four.update(b"early depth");
        four.update(b"atomic lock helpers");
        four.update(b"atomic lock keys");
        four.update(b"lds order");
        assert_eq!(of(&build, 15), *four.finalize().as_bytes());
        let mut three = blake3::Hasher::new();
        three.update(&build);
        three.update(b"early depth");
        three.update(b"atomic lock helpers");
        three.update(b"atomic lock keys");
        assert_eq!(of(&build, 7), *three.finalize().as_bytes());
    }

    #[test]
    fn selective_f16_host_allowlist_and_denylist() {
        let (all, only, deny) = super::parse_f16_host(None, None);
        assert!(!all && only.is_empty() && deny.is_empty());
        assert!(!super::f16_host_match(all, &only, &deny, "0123456789abcdef"));

        let (all, only, deny) = super::parse_f16_host(Some("1"), Some("fedcba9876543210"));
        assert!(all && only.is_empty() && deny == ["fedcba9876543210"]);
        assert!(super::f16_host_match(all, &only, &deny, "0123456789abcdef"));
        assert!(!super::f16_host_match(all, &only, &deny, "fedcba9876543210"));
        // Linked pair: deny on either stage overrides global enable.
        assert!(super::f16_host_linked_match(all, &only, &deny, "0123456789abcdef", Some("8899aabbccddeeff")));
        assert!(!super::f16_host_linked_match(all, &only, &deny, "0123456789abcdef", Some("fedcba9876543210")));
        assert!(!super::f16_host_linked_match(all, &only, &deny, "fedcba9876543210", Some("0123456789abcdef")));

        let (all, only, deny) = super::parse_f16_host(
            Some("0123456789abcdef,0011223344556677"),
            Some("0011223344556677"),
        );
        assert!(!all);
        assert!(super::f16_host_match(all, &only, &deny, "0123456789abcdef"));
        assert!(!super::f16_host_match(all, &only, &deny, "0011223344556677"));
        assert!(!super::f16_host_match(all, &only, &deny, "8899aabbccddeeff"));
        // Linked pair in allowlist mode: allowed if either stage is listed and neither is denied.
        assert!(super::f16_host_linked_match(all, &only, &deny, "0123456789abcdef", Some("8899aabbccddeeff")));
        assert!(super::f16_host_linked_match(all, &only, &deny, "8899aabbccddeeff", Some("0123456789abcdef")));
        assert!(!super::f16_host_linked_match(all, &only, &deny, "0123456789abcdef", Some("0011223344556677")));
        assert!(!super::f16_host_linked_match(all, &only, &deny, "8899aabbccddeeff", None));

        // Native Metal default turns host FP16 on when unset, while honoring =0 and denylist.
        let (all, only, deny) = super::parse_f16_host_with_default(None, None, true);
        assert!(all && only.is_empty() && deny.is_empty());
        let (all, only, deny) = super::parse_f16_host_with_default(Some("0"), None, true);
        assert!(!all && only.is_empty() && deny.is_empty());
        let (all, only, deny) = super::parse_f16_host_with_default(None, Some("fedcba9876543210"), true);
        assert!(all && only.is_empty() && deny == ["fedcba9876543210"]);
    }
}
