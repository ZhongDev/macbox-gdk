# MacBox GDK

Clean-room Xbox Series X|S (GDK) compatibility layer for Apple Silicon Macs and Windows. Combines a PE32+ loader, console runtime libraries (`xgameruntime`, `d3d12_xs`, `dstorage`, `GameInput`, `XMem`, `XAudio2`/`XMA`), an RDNA2-to-DXIL shader recompiler, and a native Apple Metal backend (`MACBOX_GPU=metal`).

User-supplied, unencrypted executables only. This repository contains no game files, keys, screenshots, title-specific patches, or DRM bypasses.

## What this fork adds

This is a fork of [0xjohnnydev/macbox-gdk](https://github.com/0xjohnnydev/macbox-gdk). It adds nearly 500 commits on top of upstream `main` (5558f45). Each change was either built here or taken from another project (credited in parentheses and listed under Sources below). Most changes that can alter the picture or the timing have a `MACBOX_*` switch to go back to the old behaviour; every switch is listed in [docs/macos.md](docs/macos.md). The Wine patches below take effect once `setup.sh` rebuilds Wine, which it does when they change.

### Stability and title memory

- Freed or remapped title memory is handled whole on the GPU side, so reused addresses no longer show stale buffers, holes or zeros (from victory-bogdy, larp, MiniXS).
- Memory is reused only after the GPU has really finished with it. Completions, queue fences and unmaps are handled in order, which closes several use-after-free races (from srt54558, larp, vodka, MiniXS, VIctory-xmem).
- Async calls, task queues, audio streams and DirectStorage files keep what they use until their work ends, so cancelling or closing early no longer frees memory under running work (from larp, larp-amd, vodka, MiniXS).
- Streaming races are closed: a slot's wait key is stored before it waits, typed views wait on the page they miss, late descriptors are taken before their uploads, and page-table entries are written in one store (from srt54558, upstream; `MACBOX_LATE_FIRST`).
- Handing title memory to Metal no longer leaves pages read-only with nothing watching them, which could crash the title at its next write there (from sahib453/WinMac, srt54558).
- Buffer views of title memory no longer read zeros where they miss committed memory, and descriptor slots whose view was cut short are mirrored again (built here; from upstream PR #71).
- Typed buffer views and idle spans are released when nothing uses them, and placed view records are kept in canonical form, which bounds memory and object growth over long sessions (from srt54558, larp, VIctory-xmem, upstream PR #87).
- Fewer crashes and stalls under Rosetta: masked-store patching touches only real instructions, `rdpid` is emulated instead of ending the title, and `clwb` write-back loops are made no-ops on any build and in title DLLs, not only at one build's loop count (from srt54558, upstream PR #77, larp, victory-bogdy, vodka; the leaf-function case built here).
- A buffer inside one mapped block of title memory gets the same GPU address whatever was looked up before it, and when the GPU gives up on a submission, its indirect draws and dispatches no longer run with counts left by an earlier one (from sahib453/WinMac; `MACBOX_OWN_SPAN_CACHE` for the address).
- Wine patches fix a wait-on-address race that could leave threads asleep, and a dbghelp crash that stopped a title's crash handler from writing its minidump (from VIctory-xmem, srt54558).
- More Wine patches, tested on their own but not yet tried in a title: threads can list controllers and other devices at the same time without a crash, coming back to the window no longer waits without limit for `explorer.exe`, threads that wait for Wine's wait-on-address lock sleep after a short spin instead of spinning without end, and full-screen black bars no longer cover the picture on a display left of the main one (from sahib453/WinMac; `MACBOX_DISPLAY_CHANGE_WAIT`, `MACBOX_WAKE_LOCK_SLEEP`).

### Saves and files

- Saves and title data live in `~/Library/Application Support/macbox-gdk/data`, so they survive cache cleaning and prefix resets. Existing data is copied there once (from srt54558).
- Quitting from the macOS menu or the Dock, or logging out, suspends the title first so it can save (from srt54558, vodka; `MACBOX_QUIT_SUSPENDS`).
- A torn save is skipped instead of replacing the last good one, and converting an old save never deletes data it did not move (from MiniXS, vodka, VIctory-xmem).
- `..` can no longer climb out of a virtual drive into host folders, a title id written with `0x` no longer falls to id 0 and a shared save folder, and a space prompt grants only what can be written now (from larp).

### Picture fixes

- Full screen works, including on a secondary display: the picture follows the window and screen, and it is drawn above winemac's cover layer (built here; `MACBOX_METAL_UNCOVER`).
- Traced lighting (indoor bounce light, probes) is no longer black and depth of field is no longer blocky; on M1-M4 GPUs (Apple 7-9) NaNs no longer spread through blurs and HDR passes (from upstream PRs #53, #69 and #110, srt54558).
- Sampler LOD biases and mip ranges follow the console (titles that render below output size use the bias to sharpen), min/max samplers for depth pyramids and comparison samplers for shadows work, and 16-bit depth bias is scaled for the 32-bit stand-in (from larp-amd, vodka, victory-bogdy, srt54558). On Apple 10 GPUs, where every bias used to be lost, the Metal sampler now carries it (from sahib453/WinMac; `MACBOX_METAL_LOD_BIAS`).
- Dithered level-of-detail crossfades draw only the kept pixels (from VIctory-xmem, larp, MiniXS; `MACBOX_QUAD_MASK`).
- Draws and clears that used to go wrong are fixed: indirect draws after a barrier, some mesh draws, rectangle-list and batched quad draws and stencil copies are drawn, a cleared rectangle (one shadow-atlas tile, say) clears only itself, clears reach every slice, and a barrier inside a render pass also holds for the next pass (from srt54558, sahib453/WinMac, upstream PRs #103 and #104; the pass barrier built here; `MACBOX_METAL_RECT_CLEARS`).
- Format mismatches are handled: an RGB10A2 pipeline drawn into an RG11B10 or RGBA8 target, B8G8R8X8 alpha read as one, and multisampled pass sample counts (from upstream PR #113 via srt54558, sahib453/WinMac).
- Title-memory accesses that cross a 64 KiB page are split in two, so their tail reads the right page (from larp, MiniXS).
- GPU-written textures stay correct: they are kept while the cache has room, copies reach other views of the same memory, and packed 16-bit formats are backed by RGBA8 (from srt54558, VIctory-xmem; RGBA8 backing built here).
- Textures keep their picture when the title unmaps part of their memory, instead of getting black bands or levels, and finer levels streamed in later are uploaded (from sahib453/WinMac; `MACBOX_KEEP_UNMAPPED_TEXELS`).
- Distant scenery no longer flickers dark: an indirect draw or dispatch waits, on the GPU, for counts that were just written at another GPU address of the same memory. A title needed 1-3 such waits a frame, at 0.05-0.15 ms each (the fault and the wait reported by srt54558 and sahib453/WinMac; finding the calls that need it built here; `MACBOX_ORDER_ARGUMENTS`).
- Small lights no longer flicker: the copies behind typed buffer views that Metal cannot express are kept in step with title memory, at about 0.3 ms a frame (built here; `MACBOX_METAL_SHADOW_REFRESH`).
- Depth that shaders write is read back up to date: when an enhanced barrier marks the change, the copy those writes went to is brought back into the depth texture (built here; `MACBOX_METAL_BARRIER_GROUPS`).
- Copying GPU-written textures back to title memory, for textures the CPU reads (a height map used for water buoyancy, say), is on by default in `run.sh` (`MACBOX_TEXTURE_BACK`), and now covers the render-target layouts such data uses (built here; from upstream PR #97, victory-bogdy, VIctory-xmem).
- Wave64 programs run correctly on 32-lane Apple GPUs in more cases: branches, shared-memory ordering and lane-uniform values follow the console (from VIctory-xmem, MiniXS, larp, larp-amd, srt54558, upstream PR #80).
- An opt-in mode runs each 64-lane console wave in one 32-lane Apple wave, so shaders that otherwise have to guess from half a wave get the exact answer. It now also takes the lane counts some lighting shaders make as 64-bit floats. In one run of one title it changed nothing visible and looked slower (from srt54558; the lane counts built here; `MACBOX_PAIRED_WAVES=1`, off by default).
- More shaders translate instead of having their draws dropped: precise division, half-precision dot products, float atomics, clamped and offset samples, several scalar instructions, and, in 32-lane programs, lane masks that share a register with a number no lane reads (`MACBOX_MASK_JOIN_DEAD`; from larp, VIctory-xmem, victory-bogdy, MiniXS, sahib453/WinMac).
- Shaders no longer read title data from the tables in their own code when a register held such a table's address earlier (built here), and a load past the end of such a table reads 0; whether the console does the same is not proven (from sahib453/WinMac; `MACBOX_CODE_TABLE_SOFFSET`).
- Two opt-in picture switches, both off by default: `MACBOX_CONSERVATIVE_GRID=1` (tried in one title, without errors) draws every pixel a triangle touches for some of the pipelines that ask for conservative rasterization, which Apple GPUs lack (triangle lists that draw into no target), and `MACBOX_METALFX_CLAMP=1` (not yet tried in a title) keeps negative and non-finite colours from MetalFX's temporal upscaler, where one non-finite pixel can turn a frame black (from sahib453/WinMac).
- MetalFX frame generation (`MACBOX_METALFX_FG`, opt-in) reads only the rendered part under dynamic resolution, keeps the title's frame when a drawable is missing, and says why it is idle (from sahib453/WinMac).
- Optional HDR10 output on HDR displays, tone-mapped to SDR otherwise (from VIctory-xmem, larp, MiniXS; `MACBOX_HDR`, off by default, not yet tried in a title).
- Known issue: in one title, the light in a room seen through a doorway flickers in soft patches. The cause has not been found, and it may be the title's own lighting noise.

### Faster recording, GPU work and translation

Numbers below were measured on an M5 Max.

- Threads that record at the same time wait for each other less: the locks they share are split into parts, a finished list's memory is used again, guarded pages are looked up in a table of bits, and a thread tries a page-guard lock for a moment before it sleeps. With eight threads, a draw with new tables takes 3 µs instead of 7 in the benchmark. In the heaviest scenes of one title threads waited about a quarter less for the page-guard locks, but frames were only about 2 ms shorter than with the old locks switched back on (19.2 instead of 18.6 fps), which is within the spread of the one run each way (from sahib453/WinMac; the wait before sleeping built here; `MACBOX_SPLIT_LOCKS`, `MACBOX_STREAM_REUSE`, `MACBOX_GUARD_SPIN`).
- A shorter box test for software ray-tracing walks: 12-15% less walk time in the benchmark, 15-17% at a title's start spot (built here; `MACBOX_BVH_SHORT_BOX`).
- Reads in a page just looked up reuse that lookup, and two- to four-dword reads lose their wrap branch: 7-9% less walk time in the benchmark (13% with many live values) and a further 15% at a title's start spot, with identical results (built here; `MACBOX_BVH_RECORD_LOOKUP`, `MACBOX_BVH_WIDE_SHIFT`).
- Title-memory access in every translated shader is cheaper: page-table lookups are reused within a page, repeated write marks and page checks are dropped, read misses are left unmarked on Metal, and loads read four dwords a call (from srt54558).
- The ray-tracing node test runs only the test a node needs; float min/max/med3 take fewer instructions and UNORM/SNORM conversion needs no division (from upstream PRs #79 and #81, srt54558, larp-amd).
- On Apple 10 GPUs (M5), float reciprocals take four instructions instead of ten with the same bits for every input, which takes 3-4% off the GPU time of 270 real shaders in the benchmark (from sahib453/WinMac; the exact step built here; `MACBOX_RCP_EXACT_SHORT`).
- On Apple 10 GPUs, shaders whose only 64-bit image atomics are unsigned maxima and minima use Metal's own atomics instead of a lock: in the benchmark 61 ms becomes 0.05 ms at worst, where many threads fight over a few texels, and 1.3 ms becomes 0.1 ms in a more usual case (from sahib453/WinMac; `MACBOX_NATIVE_IMAGE_MINMAX`).
- Some pixel-shader loops no longer run up to 16,384 rounds for pixels just outside a triangle: 4.5-9 ms becomes 0.1 ms in the benchmark (from sahib453/WinMac; `MACBOX_HELPER_WAVES`).
- Indirect compute dispatches overlap up to the title's own barrier (from upstream PR #83).
- Cache trimming and object release run on their own thread, which removed periodic 8-17 ms hitches in a title (built here; `MACBOX_METAL_REAP_THREAD`).
- Fewer cold-cache stalls: compute pipelines start building when the title creates them, the pipeline cache no longer breaks on a refused save, the shader cache follows the converter version, and runs of clears share one pass (from srt54558, sahib453/WinMac).
- Shader translation is faster on a cold cache, and a panic over one shader costs only that shader (from larp, srt54558, sahib453/WinMac).
- Converter bounds checks can be turned on for chosen compute shaders, and the converter's flags can be set whole (from upstream PRs #106 and #110 via srt54558; `MACBOX_METAL_BOUNDS_SHADERS`, `MACBOX_METAL_IR_FLAGS`).
- An optional clean-up pass drops register values that nothing reads: real shaders get about 2% shorter on average. Their GPU time is not settled: the 2% measured, and the few cases that got several times slower, were of test forms with the branches taken out, which hold only a part of some shaders (from sahib453/WinMac; `MACBOX_NEED_PASS=1`, off by default).
- Optional lower internal render scale for upscaled titles (from srt54558; `MACBOX_RENDER_SCALE`, off by default).
- Experimental hardware ray tracing: Metal's ray-tracing hardware finds the triangles for some of a title's ray-tracing programs, and a program that gets slower with it goes back to its own walk (built here; `MACBOX_HW_RAYS=1`, off by default). In the benchmark such walks run up to 2.6 times as fast, but in the one title tried so far it was no gain: at a fixed spot the GPU took 31.4 ms a frame with it and 24.8 ms without.

### Audio

- Opus decode-and-convert and PCM convert connections play instead of staying silent (from larp, VIctory-xmem; `MACBOX_APU_CONVERT`).
- XMA audio no longer inserts silence or garbage blocks, a voice that ran dry resumes, and decoding, reverb and rate conversion are cheaper or cleaner (from larp, VIctory-xmem, vodka, MiniXS, srt54558).
- A stream the title reopens after the Mac's output changes also follows the new output, and the title's volume and mute act on its own samples instead of the Mac's output (from srt54558; Wine patches).
- Releasing a spatial audio stream stops its thread, fixing a thread pile-up over long sessions (from srt54558; Wine patch).
- Opt-in audio switches for more APU workers, asynchronous DSP, XMA first frames and spatial waits (from upstream PR #85, larp, sahib453/WinMac).

### Input

- Start screens that ask which user owns the controller can proceed (from upstream PR #76, srt54558).
- Rumble keeps running while the title holds it, and quick taps are not missed (from larp, larp-amd, vodka, MiniXS, VIctory-xmem, sahib453/WinMac).
- AZERTY and QWERTZ keyboards get the same controls as US ones (from larp-amd, VIctory-xmem).
- The mouse arrow is hidden over the picture, controller input keeps the Mac awake, and titles are told the player's language (from larp, MiniXS, larp-amd).

### Streaming (DirectStorage) and APIs

- BCPack BC7 textures decompress with the right texels (from larp, VIctory-xmem).
- Missing DirectStorage methods are implemented, real-time queues get top priority, and a bad request fails cleanly instead of hanging its queue (from larp, vodka).
- Status entries complete in order, and closing a queue waits for its pending work (built here).
- More of the console API: XMem alignment and allocation hooks, XG texture queries, APU heap state, and screenshots taken by the title saved on Metal (from larp; `MACBOX_PHOTO`).

### Crash diagnostics

- Crash reports show the faulting bytes and the memory the registers point at, and they reach the log even when the reporter itself hits trouble or the thread was printing when it crashed (from larp, larp-amd, srt54558, upstream PR #60, sahib453/WinMac).
- A stall watch dumps every thread's stack when frames stop, so hangs can be told apart from crashes (from larp, vodka; `MACBOX_STALL_S`).
- Opt-in memory trace, free quarantine, minidumps, frame and per-pass snapshots, and labelled GPU errors (from srt54558, larp).
- Per-pass snapshots can also pick textures by size, save 3D textures whole, and take up to 16 frames in a row, with the texels as read back (built here; `MACBOX_SNAP_PASSES`).

### Setup and tools

- `setup.sh` installs a newer Game Porting Toolkit over the installed one, keeping the old one if the copy fails, and the dependency build fetches FreeType from SourceForge before savannah (built here).
- `tools/macos/test-run.sh` runs unattended A/B tests, the Metal frame summary carries frame-time percentiles, and a software ray-tracing benchmark runs without a title (built here; auto-advance from larp, VIctory-xmem and MiniXS; keep-awake from vodka and larp; percentiles from upstream PR #37 via srt54558).
- With `MACBOX_METAL_STATS` on, the log says what the GPU's pauses over 1 ms were waiting for, and it always counts the draws and dispatches lost to a shader that does not translate (built here; the idea of timing the pauses from sahib453/WinMac).
- Benchmarks that run without a title measure recording, the shared locks, the page guards, shader arithmetic, texture heaps and more; [docs/macos.md](docs/macos.md) lists the commands (built here; the ideas for two of them from sahib453/WinMac).

### Sources

All of these projects are GPL-3.0-or-later. Six upstream pull requests (#53, #69, #71, #79, #83, #97) were applied by hand with their authors kept. Everything else was rewritten by hand from the idea; nothing from the other projects was merged.

- Upstream pull requests ([0xjohnnydev/macbox-gdk](https://github.com/0xjohnnydev/macbox-gdk)): pull requests not merged into upstream `main`.
- [srt54558/macbox-gdk](https://github.com/srt54558/macbox-gdk): a fork of upstream used as a community integration branch.
- [sahib453/WinMac](https://github.com/sahib453/WinMac): a renamed fork of this project.
- VIctory-xmem (lobomfz): a separate GDK runtime, no shared history.
- victory-bogdy (ByBogdy): a separate GDK runtime, no shared history.
- larp (larpcity, hosted on its own Gitea): a separate GDK runtime, no shared history.
- larp-amd (iceboerg00): a separate GDK runtime, no shared history.
- vodka (skuza-oss): a separate GDK runtime, no shared history.
- MiniXS (Androtim): a separate GDK runtime, no shared history.

## Quick Start (macOS Apple Silicon)

Requires an Apple Silicon Mac on macOS 15+ with Rosetta 2 (`softwareupdate --install-rosetta`), Xcode Command Line Tools, Homebrew, and Apple's [Game Porting Toolkit](https://developer.apple.com/download/all/?q=game%20porting%20toolkit) (provides `D3DMetal.framework` and `libmetalirconverter.dylib`).

### 1. Build the runtime and toolchain

```bash
GPTK_DMG=/path/to/Game_Porting_Toolkit.dmg ./setup.sh
```

Installs Rust (`x86_64-pc-windows-gnullvm`), builds patched x86_64 CrossOver Wine, extracts `D3DMetal.framework` / `libmetalirconverter.dylib` (the newest toolkit in this folder or `~/Downloads` if `GPTK_DMG` is omitted; run it again after downloading a newer one), compiles the native Metal bridge (`target/metal`), and builds `gdk-run.exe`.

### 2. Run a title

Always launch through `tools/macos/run.sh` rather than invoking `gdk-run.exe` directly. `run.sh` sets the full verified Apple Silicon configuration (`MACBOX_GPU=metal`, `WINEMSYNC=1`, Series S profile, MetalFX temporal upscaling, wave64-to-SIMD32 compute compatibility switches, write-watch tracking, and tuned DirectStorage workers) and converts POSIX paths to Wine `Z:\` paths. Running `gdk-run.exe` manually without those switches often causes visual artifacts, missing UI overlays, or poor frame pacing.

```bash
tools/macos/run.sh run --execute /path/to/your/title/executable.exe
```

Keep title packages, caches, and save data outside this repository (the runtime rejects paths inside the source tree). `run.sh` keeps save data in `~/Library/Application Support/macbox-gdk/data` unless `MACBOX_DATA_DIR` or `data_dir` in `macbox.toml` says otherwise; data from the earlier default inside the Wine prefix (under `~/Library/Caches`) is copied there at the first run and left in place. The first launch compiles shaders and populates the on-disk DXIL and Metal binary archive caches, so frame times settle once the cache is warm.

Useful overrides (prefix the command above):

```bash
# Store caches and saves in custom directories
MACBOX_CACHE_DIR=/path/to/cache \
MACBOX_DATA_DIR=/path/to/saves \
MACBOX_METAL_CACHE=/path/to/metal-cache \
  tools/macos/run.sh run --execute /path/to/your/title/executable.exe

# Common tuning / debug switches
MACBOX_METAL_FPS_OVERLAY=0               # hide the FPS overlay
MACBOX_WINDOW_MAX=1280x720               # cap window size
MACBOX_FIDELITYFX_METALFX=spatial        # temporal (default), spatial, or bilinear
MACBOX_LOG=info MACBOX_METAL_STATS=1     # print per-frame GPU/CPU/memory stats
```

Add `--console series-x` after the executable path to report Series X instead of the default Series S profile (Series S is recommended for lower memory and GPU load). See [docs/macos.md](docs/macos.md) for the full list of switches and keyboard/controller mappings.

## Testing

```bash
cargo test --workspace        # host unit tests
cargo xtask policy            # clean-room asset and compliance checks
tools/macos/test-metal.sh     # synthetic Metal GPU tests under Wine
```

## Changelog

### 2026-12-02
- `67beea2` — Isolated MetalFX temporal/spatial encoding in dedicated retained command buffers with synchronous initialization, input usage checks, and transient `MTLCompilerService` XPC retries (`66/66` Metal tests).
- `f816a81` — Defaulted `MACBOX_FAULT_TRACKING` off below macOS 27 in `tools/macos/run.sh` and fixed `docs/macos.md` env documentation.
- `6ec2754` — Refreshed `tools/macos/patches/wineserver-view-tree.patch` against CrossOver 26.3.0 so `./setup.sh` applies cleanly.
- `9aae538` — Aligned `tools/macos/run.sh` defaults (`WINEMSYNC=1`, `MACBOX_DSTORAGE_WORKERS=6`, `MACBOX_SCREEN_PASS_WAIT=15`, `MACBOX_PRESENT_COMPOSITE=1`).
- `60c3ac4` — Cut streaming write-watch, texture upload, descriptor-heap sync, and segment-resolution CPU overhead (`MACBOX_HOT_OPEN=4` Metal default, frame-windowed `take_many` streaks, `PAGE_SCRATCH` direct-reservation hashing, `WRAPS`-backed descriptor sync, `REMOVED_RING`/`GROW_RING` validation, `MACBOX_METAL_STATS=1` CPU breakdown; `65/65` Metal tests).
- `6a23247` — Defaulted `MACBOX_UAV_SIZE_LEVEL0` and `MACBOX_CODE_TABLE_LOADS` on native Metal.

### 2026-12-01
- `7a267fd` — Cut moving memory footprint, lock contention, and compile stalls (console-RAM-bounded texture eviction, lock-light wrapping, coalesced physical spans, `WrapCacheGuard`, live compute/graphics pipeline wait budgets; `64/64` Metal tests).
- `f1bae74` — Added native MetalFX temporal upscaling (`MTLFXTemporalScaler`), `RGB9E5` packing, linear aspect-preserving presentation, and exact client-ratio window sizing.
- `bf16169` — Enabled pipeline-ordered concurrent Metal compute (`MACBOX_METAL_SERIAL_COMPUTE=pipeline`) and `MACBOX_METAL_FAST_IR=1` (`60/60` Metal tests).
- `25076a8` — Sized Metal texture eviction to host working set and reduced write-watch contention.
- `42d0a52` — Translated AMD `clzero` clear loops on non-CLZERO / Rosetta hosts.
- `3dbfac8` — Enabled generic shader clarity and compute defaults in `tools/macos/run.sh`.
- `4a83a22` / `ca7d552` — Added GitHub Actions CI (`policy`, host tests, Windows non-GPU tests, Clippy correctness).
- `414e2db` — Bundled BCPack format constant tables by default.
- `1c39214` — Streamlined the native Metal macOS launcher, setup script, and docs (`59/59` Metal tests).
- `f59bbea` — Initial clean-room MacBox GDK repository with native Metal backend (`58/58` Metal tests).

## Roadmap

- [ ] Cut remaining CPU time spent scanning and mirroring large shader-visible descriptor heaps during heavy multi-zone streaming.
- [ ] Cap long-session Metal texture/heap/staging allocations so extended runs stay flat on unified memory.
- [ ] Expand exact wave64-to-SIMD32 cross-half UAV ordering (`MACBOX_HALVES_ORDER`, whose group barriers fence group-shared memory but not UAVs yet, and `MACBOX_HALVES_ACROSS`) with minimal barrier cost. LDS ordering (`MACBOX_HALVES_LDS_ORDER`, `MACBOX_SPLIT_LDS_BARRIERS`) is on by default.
- [ ] Reduce per-frame `gpu_ms` through tighter encoder batching, IR lowering cleanup, and redundant barrier elimination.
- [ ] Grow synthetic test coverage in `tests/fixtures/hle-probe` and `tools/macos/test-metal.sh`.

## Docs & Contributing

- [docs/macos.md](docs/macos.md) — macOS Metal backend, environment switches, and controls
- [docs/architecture.md](docs/architecture.md) — crate layout and runtime data flow
- [docs/replay.md](docs/replay.md) — single-frame GPU capture and offline replay
- [docs/asset-policy.md](docs/asset-policy.md) — clean-room and static policy rules
- [CONTRIBUTING.md](CONTRIBUTING.md) / [DEVELOPING.md](DEVELOPING.md) — workflow and PR guidelines

Bug reports and PRs are welcome on [GitHub](https://github.com/0xjohnnydev/macbox-gdk/issues). Include your Apple Silicon model, commit hash, exact command, and relevant `MACBOX_LOG=info` / `MACBOX_METAL_STATS=1` output — keep everything clean-room (no proprietary binaries, assets, screenshots, or hashes).

## License

Declared GPL-3.0-or-later; see [LICENSE](LICENSE) and [docs/provenance.md](docs/provenance.md).
