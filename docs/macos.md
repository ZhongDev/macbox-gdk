# MacBox GDK on Apple Silicon macOS

MacBox GDK runs Xbox Series X|S (GDK) executables on Apple Silicon Macs under Rosetta 2 + patched x86_64 CrossOver Wine, translating D3D12.X directly to **Apple Metal** (`MACBOX_GPU=metal`) or via Apple's D3DMetal (`MACBOX_GPU=d3d12`).

## Setup

Run `./setup.sh` from the repository root on macOS 15+ (Apple Silicon):
1. Installs required build tools via Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support and the compatibility patches in `tools/macos/patches/` (virtual-memory fixes, `NtQueryDirectoryObject` restart-byte fix, skipping the WASAPI CoreAudio event timer for polling streams, following the macOS default audio output device on live device switches, and making `RtlWakeAddressSingle`/`RtlWakeAddressAll` finish with a waiter's queue entry before releasing it, so a waiter that returns on its own no longer has its stack written by the waker, and bounds-checking DWARF symbol names of 2000 bytes or more in `dbghelp.dll`, so `MiniDumpWriteDump` no longer crashes on `gdk-run.exe`'s long Rust names).
4. Extracts `D3DMetal.framework` (and `libmetalirconverter.dylib`) from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling needs a process with a valid code signature.
6. Builds `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh`
with MinGW-w64 installed and a default audio output device available. Set
`WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to
check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `MACBOX_GPU=metal`, builds `target/metal` automatically if missing or outdated, wires `MACBOX_METAL_DLL`, `MACBOX_MSC_LIB`, `WINEDLLPATH`, and `MACBOX_METAL_CACHE`, sets Apple Silicon RDNA2/D3D12.X compatibility defaults, keeps the default Wine prefix outside the repository (`~/Library/Caches/macbox-gdk/wineprefix`), and converts POSIX `/...` paths in arguments and `MACBOX_*` variables to Wine `Z:\...` paths:

```bash
# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/macbox_metal.so` and `target/metal/x86_64-windows/macbox_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `MACBOX_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `MACBOX_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\macbox_metal.dll`, and `MACBOX_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal) |
| `MACBOX_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables) |
| `MACBOX_BCPACK_OLD_BC7=1` | Read the BC7 dictionary of the BCPack tables as before its fix (skip the word after the index widths, 31 indices), for an A/B. Off by default: that reading differs from the console's decoder |
| `MACBOX_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository) |
| `MACBOX_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these shaders (16-digit hashes), e.g. to drop an effect that renders wrongly. A workaround, not a fix |
| `MACBOX_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository) |
| `MACBOX_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores) |
| `MACBOX_XMEM_WRITE_WATCH=0` | With fault tracking on, leave the write watch off the runtime's pools (`XMemVirtualAlloc` reservations), and so every guard and tracker on pool memory, while view and physical-page guards and the store patching stay. A diagnostic for crashes with zeroed or garbage title memory, to tell pool tracking apart from the rest; not a mode to play in: slower (pool textures are checksummed, 64 a frame, and placed descriptor heaps in pools rescanned once a frame), and writes made mid-frame can show late. Unset (or `1`), the pools are watched as before |
| `MACBOX_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking: `count`, `copies`, `views`, `heaps` (picture risk), or `1` = `count,copies,views`. `tools/macos/run.sh` defaults to `1` with fault tracking on (macOS 27+) and the Metal backend; `0`/`off` guards everything as before |
| `MACBOX_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries (`DeserializeComputePipelineStateX` currently returns `E_NOTIMPL`; use `MACBOX_FIDELITYFX_METALFX` to choose the upscaler mode) |
| `MACBOX_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal needs Wine's loader to have a valid code signature, which `setup.sh` gives it. Without one the bridge uses the spatial scaler and says why, but the title still jitters its frames for temporal, so the image shimmers until `./setup.sh` is run or `spatial` is set |
| `MACBOX_RENDER_SCALE=<0.35..1.0>` | Opt-in, costs fidelity; off (`1.0`) by default and never set by `tools/macos/run.sh`. With the native MetalFX stand-in, the FidelityFX ratio and render-size queries answer each quality mode's ratio divided by this scale (at most 3x): at `0.75` the 1.5x mode becomes 2x, so 1920x1080 output renders 960x540 instead of 1280x720 and MetalFX rebuilds the output from fewer pixels. Only titles that size their render from those queries render smaller; more reconstruction means more ghosting and shimmer, especially from 2x up. The first ratio and size answered are logged (`FidelityFX: the title asked for ...`), and a dispatch larger than its context's maximum render size is refused with a warning. The GPU time saved was not measured |
| `MACBOX_FIDELITYFX_NATIVE=1` | Opt-in fidelity reference, off by default: every FidelityFX quality mode answers ratio 1.0, so a title sizing its render from the queries renders at output size and MetalFX only antialiases, which tells upscaler artefacts from translation bugs. Costs the GPU time of every output pixel (about 2.25x the 1.5x mode's pixels); a title whose memory budgets assume its usual render size may not fit. Overrides `MACBOX_RENDER_SCALE` |
| `MACBOX_METALFX_SHARPNESS=<0..1>` | Optional perceptual RCAS post-upscale sharpening strength (default `0`, or title-requested sharpness when non-zero) |
| `MACBOX_METAL_STRETCH=1` | Stretch presented frame to fill the drawable instead of aspect-preserving letterboxing |
| `MACBOX_METAL_RETINA=0` | Keep the Metal layer at scale 1 instead of the window's screen scale (by default the drawable matches the window's pixels on Retina displays, so the picture is not upscaled again by the system) |
| `MACBOX_METAL_UNCOVER=0` | Keep winemac's layer order in the window: by default the Metal view is drawn above the opaque shape layer winemac puts over a full-screen window's area outside the Win32 window, which on a display whose origin is not the desktop's covers all of the picture but its right edge |
| `MACBOX_COMPUTE_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled compute pipelines (adaptive default: `100` ms on first use when `<= 8` pipelines are queued, dropping to `20` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_COMPUTE_LASTING_MS=<ms>` | A compute pipeline still being made when the frame's budget runs out waits on, from an allowance of its own, in the frame it is first waited for and once more on its next request if that wait ran out, so a dispatch the title runs once (a table, a cache, a bake) is not lost: at most `<ms>` per frame over all such waits (default `2000`), from a bank of twice that which refills at a quarter of the time that passes. `0` turns it off (dispatches dropped at the budget, as before). The frame summary counts compute skips as `skipped_compute=` and these waits as `lasting_waits=[made, not made, ms]`; a pipeline made after its dispatches were skipped logs `compute pipeline made after dispatches with it were skipped` |
| `MACBOX_PREWARM_COMPUTE=0` | On the Metal backend, make a compute pipeline no earlier run used at its first dispatch, as before. By default every compute pipeline of one shader is queued for the pipeline workers when the title creates it (a Metal compute pipeline is made from its shader and root layout alone, so it is the same pipeline), so its translation and Metal compile run during loading and its first dispatch waits less or not at all; pipelines an earlier run used are started early either way (`early-pipelines.txt`). These starts wait behind every pipeline a draw or dispatch waits for, and are left out of the queue length that switches first-use waits to the burst budget (`MACBOX_COMPUTE_BUDGET_MS`, `MACBOX_GRAPHICS_BUDGET_MS`) until a use waits for one. The cost falls on cold caches: background CPU while loading, memory for translated shaders and pipelines the title may never dispatch, and a larger pipeline archive. The frame summary counts `prewarm=[started so far, first dispatched since the last line and made by then, first dispatched and still being made]`; `host pipelines all made` logs `started_at_creation=`. Thread-counted forms of builder pipelines (`MACBOX_BVH_BUILDER`) are still made at first use |
| `MACBOX_GRAPHICS_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled graphics pipelines (adaptive default: `80` ms on first use when `<= 8` pipelines are queued, dropping to `12` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_WINDOW_MAX=<WxH>` | Maximum initial window size (e.g. `1280x720`) |
| `MACBOX_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`) |
| `MACBOX_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`) |
| `MACBOX_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables) |
| `MACBOX_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_ROOT_VIEW_MB=<power of two>` | How many MiB of title memory one root SRV/UAV view covers in each direction (default `16`, so 32 MiB in all). A shader that follows pointers reads the page table, which at the default names 4 MiB around the address, so a wider root view alone does not reach the rest of the structure. Above 16, the page table names the same span (twice the value, in all). The walks then run, and a frame costs more |
| `MACBOX_METAL_EVICT_GPU_WRITTEN=1` | Evict idle textures the GPU wrote (copies, resolves, shader writes) at the same age as textures uploaded from title memory, as before they were kept. By default they stay until the texture cache passes its hard budget and they have gone 600 frames unused, or another texture at their memory was used since, because one made again is uploaded from title memory the GPU never wrote. For A/B runs; the `MACBOX_METAL_STATS` line counts them under `tex_unused=... gpu_written=` with how many were evicted and made again |
| `MACBOX_METAL_COPY_TWINS=0` | Turn off copies into twins: textures the title reads over the same memory that Metal keeps apart (another block format it makes no views between, such as BC3 and BC7, or another level count) are separate textures, so by default what a GPU copy writes into one is copied into the others, level by level where the console puts the level at the same bytes; a twin made later starts from one the GPU wrote (from the next frame), and a title copy between two such block formats of one block size runs through a buffer. With `0`, as before: twins keep what title memory held and such copies are dropped. The frame summary counts `copy_twins=[levels copied into twins, levels a new twin started from, copies between block formats]` |
| `MACBOX_VIEW_SHAPE_PADDING=0` | Record the title's placed views with the words it left in them, as before. By default a placed view's record is made from its canonical form: the padding words of its resource and view descriptions, the view words past its dimension's fields and the console's words 12 to 15 are zeroed, so equal views share one record and one shape (`MACBOX_VIEW_INLINE`), and the title's create of one always makes its heap slot again |
| `MACBOX_OWNERLESS_VIEWS=<n>` | How many view-table entries of constant buffer and placed memory views (which no release frees) are kept: `0`, the default, keeps all. Off by default: past the cap a view the title wrote once and keeps using can lose its entry (a large body of water went undrawn with `1048576`). Past it the oldest goes unless the title wrote it or a heap slot read it since it was queued; a record of one gone reads as no view. An INFO line every five minutes shows the table's fill, with a WARN when the shapes of placed views fill or the cap is first reached |
| `MACBOX_PLACED_BY_VIEW=0` | On the Metal backend, leave placed buffer views whose resource description has Width 0 empty, as before. By default such a view takes its range from its own first element and element count, as the console's descriptor does (an INFO line counts them at powers of two) |
| `MACBOX_MIP_NONE_BASE=0` | Clamp a sampler description (`CreateSamplerX`) with no mip filter to its minimum LOD, as before. By default such a sampler reads the view's base level whatever its minimum LOD, as the shader's immediate samplers already do; only samplers with a minimum LOD above 0 change, and an INFO line counts them at powers of two (both backends) |
| `MACBOX_CUBE_ARRAYS=0` | Translate cube image operations (`dim:3`) as cubes and make cube views cubes, as before. By default they are cube arrays on both backends: a shader samples the slice its face operand names (8 × the slice plus the face; it sampled the first cube, so every cube past the first read the first one's +X face), clamped to the view's last cube, a cube's size query gives 6 × its cubes as the depth (it gave 1), and a pixel shader's level-of-detail query on a cube translates (it was refused). A title cube view is a cube array of one cube. Translations are cached per setting |
| `MACBOX_G16=0` | Lay out the operands of image samples with explicit gradients as before: with `a16` the gradients are read as 16-bit, packed with the coordinates, and the `_g16` opcodes are refused (their programs do not translate). By default they are laid out as on GFX10.3: `a16` packs the coordinates, LOD and clamp only, so an `a16` `image_sample_d` reads 32-bit gradients from their own VGPRs (it read halves of them and took its coordinates from the y gradients), and `_g16` packs each direction's gradients two to a VGPR, so `image_sample_d(_cl)_g16` translates. Translations are cached per setting |
| `MACBOX_SAMPLER_REDUCTION=0` | On the Metal backend, let minimum and maximum samplers (D3D12 filter reductions, often used to build depth pyramids) average as before. By default they reduce through `MTLSamplerDescriptor.reductionMode` (macOS 26 and later), which Apple documents as applied only when the min, mag and mip filters are all linear (`tools/macos/test-metal.sh` prints what the GPU does with point mips). An INFO line (`metal: min/max reduction sampler`) gives the filter of the first three such samplers and then one at each power of two, and whether their filters are all linear |
| `MACBOX_METAL_MERGE_CLEARS=0` | Give each deferred render-target clear a render pass of its own, as before. A whole-target clear waits for the next pass drawing to that target, which takes it as its load action; clears no pass takes are flushed before a dispatch, a barrier, a sync or the end of a segment. By default consecutive flushed clears of one size share one pass: single-slice, single-sample, not 3D, on distinct textures, at most 8 colour targets of at most 32 bytes per pixel together, and one depth-stencil target, each attachment with its own clear value (a depth-only clear still loads the stencil). Layered, 3D and multisampled clears keep their own pass. Their order against all other work is unchanged. The frame summary counts `clear_passes_saved`, the passes not opened |
| `MACBOX_METAL_COLOR_VARIANTS=0` | Always bind a render pipeline as it was made. By default a pipeline made for one RGB10A2 target (with a pixel shader, one sample, no depth or stencil) that is bound in a pass whose only attachment is RG11B10 float or RGBA8 (one sample, no depth or stencil) is bound as a copy made for that format, as console hardware converts the shader's export to the target's format; without it Metal writes RGB10A2 bits that the target reads as its own. Each copy is compiled at its first bind (inside the submit, once a run; not kept in the pipeline archive). The bridge prints `macbox_metal: colour-format variant` for the first three copies and then one at each power of two; a copy that fails to compile is reported once and the pipeline is bound as it is |
| `MACBOX_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: counters, `2`: GPU pass timings, `3`: per-pipeline compute timing). At any level, a `metal frame times` line every 5 s lists each frame's present-to-present time in ms; the `metal frame summary` line always carries their p50/p95/p99, maximum and count over 100 ms. In the counters line, `ind(... unclamped=)` counts graphics indirect draws per frame that did not run because their pass never clamped their records; it should be 0 |
| `MACBOX_METAL_ERROR_INFO=1\|2` | Names the command buffer and encoder a GPU error came from. `1`: command buffers record their encoders' execution status and are labelled (`submit#<serial>`, MetalFX, present), every encoder is labelled, and each compute pipeline switch and internal helper (indirect clamps, rectangle expansion, depth-twin sync, UAV clears, upscaling) leaves a signpost naming it (a title pipeline by its DXIL hash, thread-group size and length); a failed command buffer then logs its label and its encoders' states, faulted ones first, with their last 24 signposts. Costs CPU time per encoder and pipeline switch and some GPU time, so it is off by default; use it for runs that reproduce a GPU error. `2`: also gives each title compute pipeline and each helper a compute encoder of its own, so the faulted encoder names one of them; slower, with fence waits between them that can hide a fault that depends on overlap. The logged hashes are runtime data: keep them out of the repository |
| `MACBOX_METAL_FPS_OVERLAY=0` | Disable the Metal present FPS HUD overlay |
| `MACBOX_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory. Each save (at 128 new pipelines of a kind, or 30 s after the first) writes the pipelines made since the last one as a new shard (`pipelines[-c\|-m\|-g]-NN.metallib`, up to 256 of each kind); shards are never opened for writing again, as gpuarchiver refuses some pipelines it packed before when a shard is packed a second time. A save refused as a whole is split in halves, each its own shard, until a pipeline it refuses stands alone; that one is dropped (it compiles at its first use in every run) and logged with its kind, targets and write masks. Render, mesh and geometry pipelines that write no colour (no fragment function, no colour target, or every write mask 0) stay out of the archive. Start-up logs `pipeline archive: N shards loaded`; the frame summary carries `archive_hits`, `archive_misses` (both since start) and `archive_shards=<loaded>+<written>`, and the `MACBOX_METAL_STATS` counters line `arch_fail(... drop=)`. Pipelines made in the last 30 s before exit are not saved. To start again with fewer shards, delete the cache folder |
| `MACBOX_METAL_NO_CACHE=1` | Disable `MTLBinaryArchive` persistence |
| `MACBOX_METAL_SERIAL_COMPUTE=direct\|pipeline\|1\|0` | Compute encoder sync mode (default `direct`: barrier on direct-dispatch pipeline switches, indirect dispatches overlap until the title's barrier; `pipeline`: barrier on every pipeline switch; `1`: strict serial; `0`: concurrent) |
| `MACBOX_METAL_PER_CB_RESIDENCY=0` | Attach `MTLResidencySet` to `MTLCommandQueue` instead of per command buffer via `useResidencySet:` (default per-CB) |
| `MACBOX_METAL_RT_COMPRESS=1` | Omit speculative `MTLTextureUsageShaderWrite` on pure render targets so Apple7–9 GPUs retain lossless TBDR render-target compression |
| `MACBOX_METAL_FAST_IR=0\|1\|2` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `1`: drops loop-yield / redundant bounds checks while keeping LOD clamps, position invariance, sample NaN to zero below Apple 10, and coherent views; `2` also drops positions inf to NaN, position invariance, sample NaN to zero, coherent views and FP64 emulation) |
| `MACBOX_METAL_IR_FLAGS=<mask>` | Replace the converter's whole compatibility-flag mask (decimal, `0x` hex or `0` octal; anything else is ignored) for A/B tests of single bits: bounds checks `0x1`, positions inf to NaN `0x2`, minimum LOD clamp `0x4`, LOD bias `0x8`, position invariance `0x10`, sample NaN to zero `0x20`. The `MACBOX_METAL_FAST_IR` level still chooses loop yield, globally coherent views and FP64 emulation. The bridge logs the mask it uses; each mask converts and caches its own pipelines (cache folder `metal-cache-v2-f<family>-c<mask>`), so warm it before measuring. Example, Apple 10 at level `1`: `0x697` is the default `0x696` plus bounds checks |
| `MACBOX_METAL_BOUNDS_SHADERS=<hash,...>\|*` | Keep the converter's bounds checks in these compute shaders (16-digit hashes as logged; `*` for every compute shader) whatever the flag mask drops, so accesses past a raw or structured view's end read 0 and write nothing, as on D3D12, instead of reaching the memory after the view. A diagnostic: checks cost GPU time. To check every shader, graphics too, set bit `0x1` in `MACBOX_METAL_IR_FLAGS` |
| `MACBOX_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta / non-AMD hosts) |
| `MACBOX_REWRITE_TRAPS=0` | Keep emulating trapped AMD-only instructions instead of rewriting each site at its first trap (`monitorx`, `mwaitx`, `rdpru`, single `clwb`, `insertq`; default on) |
| `MACBOX_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_HALVES_LDS_ORDER=0\|1` | A compute group that is one console wave64 whose LDS the barriers of narrow waves cannot order (a read, in code only some lanes run, of what such code wrote: a flag one lane sets and the others poll) gets the exact order of `lds_order` where it has one: group barriers in blocks every lane runs once, typically two (after the clear, before the read every lane makes). It is tried before `MACBOX_HALVES_LDS_ROUNDS` and the whole-wave walk (`MACBOX_HALVES_WHOLE_WAVE`), which order some of these programs too; the rest ran with their two SIMD groups unsynced (`MACBOX_HALVES_SHARED_LDS=1`). `tools/macos/run.sh` defaults to `1`. The barriers fence group-shared memory only: this orders LDS, not UAVs |
| `MACBOX_SPLIT_LDS_BARRIERS=waw\|needed\|all` | Which LDS accesses of a compute group that is one console wave64 get group barriers when Metal runs it as two 32-lane SIMD groups (in the blocks every lane runs together). Default `waw`: a read after a write, a write after a read, and a write after a write, which the console's lockstep orders (the later write stays) and the two SIMD groups land in either order; it costs a group barrier before each such write. `needed` (or `0`): no barrier between two writes, as before. `all`: a barrier before every LDS access that follows another, for bisecting LDS corruption. Each mode translates and caches its own shaders |
| `MACBOX_WAVE_BRANCHES=0` | Take a branch on a lane mask that is EXEC under a compare of scalars and constants (`v_cmp_* vcc, sN, k` then `s_cbranch_vccz`, how the console's compiler tests wave-uniform data) by each lane's own bit, and let a `v_readfirstlane_b32` that lanes outside EXEC also run read the host wave's first lane, as before. By default every lane, in EXEC or not, goes the way the console's wave goes, so lanes outside EXEC no longer run alone into loops only running lanes advance (to the loop limit) or past barriers, and such a read takes EXEC's lowest lane. For an A/B of a regression; each setting translates and caches its own shaders |
| `MACBOX_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_AUDIO_FOLLOW_DEFAULT=0` | Pin CoreAudio render streams to the startup `AudioDeviceID` (`kAudioUnitSubType_HALOutput`) instead of following macOS default output changes (`kAudioUnitSubType_DefaultOutput`) |
| `MACBOX_TEXTURE_BACK=<kinds>\|1\|0` | Copy shader-written textures back into title memory after their list runs (`tools/macos/run.sh` defaults to `1`: `256x256f41,256x256f16,64x64f16,128x128f36`). `0` or empty disables. A custom list is `<width>x<height>f<DXGI format>`, comma-separated |
| `MACBOX_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, e.g. `16:Enter:0.4`), counted from the title's first `GameInputCreate`; `Enter` is the stand-in pad's A button |
| `MACBOX_HOST_PADS=0` | Hide host controllers from the title, so the keyboard's stand-in pad (and `MACBOX_KEYS`) drives it |
| `MACBOX_FRAME_HZ=<hz>` | Our frame clock ticks at this rate instead of the title's interval (`1000` lifts the cap, for benchmarks) |
| `MACBOX_CRASH_MEMORY=0` | Leave the memory at the registers out of crash reports. By default an unhandled exception's record in `crashes.log` is followed by one with the faulting instruction's bytes and the 16 words around each register that points at readable data, which can hold title data such as strings: set this before sharing a log that must not |
| `MACBOX_STALL_S=<sec>` | The stall watch. Once frames have begun, when none has for this long it appends `no frame begun for N s` to `crashes.log` and writes every other thread's stack to `stacks.txt` beside it, and once more at three times as long if frames have not come back (at most two such dumps a run). At the first write to address 0 (how a title's watchdog may end a run whose frames stopped) or unhandled exception, it writes them once more and the crash waits for that a few seconds at most. Stacks are raw addresses, with the module table written at the start and after each dump; a thread that took an exception a moment ago is not stopped. Every crash report also gives the frame count and how long ago the last frame began. Default `20`, or 5 more than `MACBOX_SCREEN_PASS_WAIT` if that is more; `0` turns the watch off (the frame line stays). A thread polling an atomic every 100 ms |
| `MACBOX_MEMORY_TRACE=1` | Keep a history of title memory and write it out when an unhandled exception ends the run, to `memory-trace-<process>-<time>.log` beside `crashes.log`, after the crash records: the regions of the faulting address and of each register, then the events oldest first, numbered in one order across five rings. `virtual` (65536 events): `XMemVirtualAlloc` reservations and the title's `VirtualFree`s, with the extent freed. `heap` (65536): `XMemAllocDefault` blocks and their frees. `physical` (262144): physical pages allocated (first page number, section) and freed, views mapped and unmapped (address, section and offset; an unmap's GPU token), maps that failed. `storage` (65536): DirectStorage writes (address, or section and offset for physical pages), failed reads, status entries. `gpu` (131072): tokens the GPU completed, waits that gave up on it, and what the GPU side writes into title memory (buffer downloads, shader writes, texture copy-backs, bottom-of-pipe writes). To find what last touched a crash address, look for it in the virtual and physical events, then for its section and offset. The title's own allocator, the CRT heap and `VirtualAlloc` outside XMem are not seen. Records take no lock; off, each costs one load. On, the rings take about 36 MiB, and an event costs about 5 ns on one thread, more when several threads record at once. The addresses come from a title's run: keep the files out of the repository |
| `MACBOX_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`) |
| `MACBOX_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature |

## Unattended Test Runs

`tools/macos/test-run.sh` starts a title, presses A a set time after the title first asks for input (`MACBOX_KEYS`, with host controllers hidden), waits for the load, averages the Metal frame summaries over a measuring window and closes the title through its window (WM_CLOSE), so it ends normally and saves its caches. Each run appends a row to `target/test-runs/results.tsv`, flagged when the title crashed or the press did not take (macbox's `wraps` count stays still on a start screen):

```bash
# Baseline and a variant, three runs each, then per-label means
tools/macos/test-run.sh --label baseline --runs 3 /path/to/your/title.exe
MACBOX_SOME_SWITCH=0 tools/macos/test-run.sh --label variant --runs 3 /path/to/your/title.exe
tools/macos/test-run.sh --summary
```

`--press`, `--load` and `--measure` set the timing (20 s after input starts, 75 s, 60 s by default), `--uncapped` lifts the frame-rate cap, and `--keep-pads` leaves controllers visible. A run that reaches the title's frame-rate cap compares better by GPU time than by frame rate.

## Controllers

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 / DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `MACBOX_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.

To stress `RtlWaitOnAddress` against `RtlWakeAddressSingle`/`RtlWakeAddressAll`, run:

```bash
tools/macos/tests/wake-address-race.sh [SECONDS]
```

It runs 20 seconds by default. Each round queues more than 256 waiters on one address, wakes a few of them spuriously while `RtlWakeAddressAll` alerts the first batch, and fails when any other waiter is never woken. A Wine without `ntdll-wake-address-race.patch` fails within a few rounds.

To check that `dbghelp.dll` loads a DWARF symbol name longer than its 2000-byte buffer and writes a minidump, run:

```bash
tools/macos/tests/dbghelp-long-dwarf-name.sh
```
