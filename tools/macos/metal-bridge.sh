#!/bin/sh
# Builds the bridge to Metal for MACBOX_GPU=metal (crates/gdk-gpu/src/metal):
#   tools/macos/metal-bridge.sh OUTPUT_DIR WINDOWS_CC
# It writes OUTPUT_DIR/x86_64-unix/macbox_metal.so, an x86_64 macOS library
# that calls Metal, and OUTPUT_DIR/x86_64-windows/macbox_metal.dll, a PE stub
# marked as a Wine builtin DLL. Wine loads the stub with the library as its
# unix side when OUTPUT_DIR is on WINEDLLPATH. MacBox loads the stub by its
# full path (MACBOX_METAL_DLL) or from beside gdk-run.exe; Wine then loads
# the WINEDLLPATH copy and binds the library to it.
#
# WINDOWS_CC is the llvm-mingw clang for x86_64-w64-mingw32. The sources are
# kept here because the repository's asset policy allows shell scripts but
# not C or Objective-C files. The library is x86_64 because gdk-run.exe runs
# under Rosetta: one process, one architecture. macOS 15 is the floor: the
# backend keeps all its memory resident through one MTLResidencySet.
set -e
out="$1"
cc="$2"
[ -n "$out" ] && [ -n "$cc" ] || { echo "usage: $0 OUTPUT_DIR WINDOWS_CC" >&2; exit 2; }
mkdir -p "$out/x86_64-unix" "$out/x86_64-windows"
so="$out/x86_64-unix/macbox_metal.so"
dll="$out/x86_64-windows/macbox_metal.dll"
# A folder of its own, so that the debug bundle clang writes beside the library
# has the library's name, by which a debugger looks for it.
tmp="$out/tmp.$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
so_tmp="$tmp/macbox_metal.so"
dll_tmp="$tmp/macbox_metal.dll"

/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -g -fobjc-arc -fvisibility=hidden \
    -Wall -Wno-unused-function -dynamiclib -install_name @rpath/macbox_metal.so -o "$so_tmp" \
    -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore -framework Foundation -framework AppKit \
    -framework IOKit <<'OBJC'
// The unix side of MacBox's Metal backend. Wine calls these entries from
// gdk-run.exe through ntdll's __wine_unix_call with one argument pointer, on
// the calling thread's unix stack (1 MiB). Every argument struct holds only
// 64-bit words and byte arrays, so Win64 and SysV lay it out alike; the Rust
// side (crates/gdk-gpu/src/metal/bridge.rs) declares the same structs.
//
// Objects are handed to the PE side as handles: a retained pointer as a
// 64-bit word, released by the release entry. Both halves share one address
// space, so the PE side's memory (command streams, argument bytes, uploads)
// is read here in place.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#if __has_include(<MetalFX/MTLFXFrameInterpolator.h>)
#define MACBOX_HAVE_MFX_FG 1
#else
#define MACBOX_HAVE_MFX_FG 0
#endif
// A frame interpolator can be told the part of its input in use from the
// macOS 27 SDK on.
#if MACBOX_HAVE_MFX_FG && defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
#define MACBOX_HAVE_MFX_FG_CONTENT 1
#else
#define MACBOX_HAVE_MFX_FG_CONTENT 0
#endif
#import <QuartzCore/QuartzCore.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdlib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef uint32_t NTSTATUS;
typedef uint64_t u64;

// Raised whenever an entry, an argument struct or a stream command changes.
#define ABI 33

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLSharedEvent> event;
// Every resource is untracked, so Metal orders nothing by itself: `fence`
// orders compute/blit/present transitions, while `rfence` tracks render-pass
// fragment completion so consecutive barrier-free render passes can overlap
// vertex/mesh tiling with the prior pass's fragment stage on Apple Silicon TBDR.
static id<MTLFence> fence;
static id<MTLFence> rfence;
// K_BARRIER_ADDRESSES, under `submit_lock`: signalled and waited for on the GPU only.
static id<MTLSharedEvent> address_event;
static u64 address_waits;
static int rfence_armed;
static int render_barrier_pending;
static id<MTLResidencySet> residency;
static os_unfair_lock residency_lock = OS_UNFAIR_LOCK_INIT;
static int residency_added;
static u64 residency_removed;
static NSString *const WRAP_LABEL = @"wrap";
static _Atomic u64 res_wrap_cnt, res_wrap_bytes;
static _Atomic u64 res_th_cnt, res_th_bytes;
static _Atomic u64 res_rh_cnt, res_rh_bytes;
static _Atomic u64 res_bh_cnt, res_bh_bytes;
static _Atomic u64 res_stex_cnt, res_stex_bytes;
static _Atomic u64 res_sbuf_cnt, res_sbuf_bytes;
// Metal IR (converted MTLLibrary + reflection) and sharded MTLBinaryArchive cache.
// `read_archives` is loaded once at init and never mutated, so all pipeline worker
// threads look up cached binaries lock-free in parallel. Cache misses compile and
// return immediately, then record asynchronously into a new delta shard on a
// background serial queue (never blocking lookups or stalling on huge saves).
static NSString *ir_cache_dir;
static NSString *archive_root;
static NSMutableDictionary<NSString *, NSArray *> *ir_cache;
static os_unfair_lock ir_cache_lock = OS_UNFAIR_LOCK_INIT;
static NSArray<id<MTLBinaryArchive>> *read_archives;
// Binary archive streams for vertex render (0), compute (1), mesh+fragment
// (2), and object+mesh+fragment geometry emulation (3) so Apple's gpuarchiver
// never mixes mismatched pipeline stage layouts in one shard.
//
// Shards are immutable: each save packs the pipelines registered since the
// previous save into a new archive and writes it as the next free shard. An
// archive serialized or loaded before is never added to and packed again:
// gpuarchiver refuses some pipelines it packed before on such a second pass
// ("expecting 'mesh' stage in pipeline no. N"), and that refusal used to
// drop every pipeline registered since the shard's last save, and the next
// session reopened the same shard and failed the same way.
enum { ARCHIVE_KIND_RENDER = 0, ARCHIVE_KIND_COMPUTE = 1, ARCHIVE_KIND_MESH = 2, ARCHIVE_KIND_GEOM = 3, ARCHIVE_KINDS = 4 };
// The next free shard of each kind.
static int write_shard_idx[ARCHIVE_KINDS];
static dispatch_queue_t archive_save_queue;
static _Atomic u64 archive_dirty_count[ARCHIVE_KINDS], archive_save_scheduled, archive_pending;
static _Atomic u64 archive_hits, archive_misses;
// Shards read at init, shards written to disk, failures registering a
// pipeline, serializing a shard or moving it into place (`archive_stats`),
// and pipelines left out of every shard.
static _Atomic u64 archive_shards_loaded, archive_shards_written;
static _Atomic u64 archive_add_failures, archive_save_failures, archive_rename_failures;
static _Atomic u64 archive_dropped;
// A pipeline's registration, replayed into the archive of the save it goes
// in, with a short description for the log if it is dropped.
typedef void (^archive_add_block)(id<MTLBinaryArchive>, NSString *);
// Registrations not yet in a shard: arrays of [block, description].
static NSMutableArray<NSArray *> *archive_unsaved[ARCHIVE_KINDS];
// A kind none of whose new pipelines serializes, or whose shards are all
// used, is no longer saved this session.
static _Atomic int archive_kind_off[ARCHIVE_KINDS];
static const NSUInteger ARCHIVE_GIVE_UP_AT = 16;
// Test hook (a file `macbox-test-archive-refuse-once` in the cache folder
// given, which a Windows child's environment cannot reach here): the first
// batch of two or more pipelines is refused once, as gpuarchiver refuses
// one, so a test sees it split.
static int archive_refuse_once;
static int gpu_family;
// The last Apple GPU family known here. A later GPU supports this one too and
// goes by it (ir_flags says whether it is one).
enum { LAST_FAMILY = 1010 };

// A save waits for this many new pipelines, or `ARCHIVE_SAVE_DELAY_S` after
// the first one: each save is a shard file of its own, so deltas are batched.
static const u64 ARCHIVE_SAVE_BATCH = 128;
static const long long ARCHIVE_SAVE_DELAY_S = 30;
// Shards of each kind (an index past it is not written). Each shard is
// another archive every pipeline lookup searches; delete the cache folder
// to start again with fewer.
static const int ARCHIVE_MAX_SHARDS = 255;
// Serializations one save may try while splitting refused batches; past
// that the rest of the save's pipelines are dropped.
static const int ARCHIVE_SPLIT_TRIES = 32;

static NSString *archive_shard_path(int kind, int idx)
{
    if (!archive_root) return nil;
    if (kind == ARCHIVE_KIND_COMPUTE) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-c-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_MESH) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-m-%02d.metallib", idx]];
    }
    if (kind == ARCHIVE_KIND_GEOM) {
        return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-g-%02d.metallib", idx]];
    }
    if (idx <= 0) return [archive_root stringByAppendingPathComponent:@"pipelines.metallib"];
    return [archive_root stringByAppendingPathComponent:[NSString stringWithFormat:@"pipelines-%02d.metallib", idx]];
}

// Rate-limited: the first few archive write failures of each kind.
static void archive_warn(_Atomic u64 *count, const char *what, NSString *path, const char *why)
{
    if (atomic_fetch_add(count, 1) < 8)
        fprintf(stderr, "macbox_metal: binary archive %s failed for %s (%s)\n",
                what, path.lastPathComponent.UTF8String ?: "?", why ?: "?");
}

static u64 file_size_bytes(NSString *path)
{
    if (!path) return 0;
    struct stat st;
    return (stat(path.UTF8String, &st) == 0 && st.st_size > 0) ? (u64)st.st_size : 0;
}

// Find the existing prefix before creating a cache path. Inspect its real
// ancestors so a symlink cannot redirect a cache write into a source tree.
static BOOL external_cache_path(NSString *path)
{
    if (!path.isAbsolutePath || [path.pathComponents containsObject:@".."]) return NO;
    NSString *existing = path;
    struct stat st;
    while (lstat(existing.fileSystemRepresentation, &st) != 0) {
        if (errno != ENOENT) return NO;
        existing = existing.stringByDeletingLastPathComponent;
        if (!existing.length) return NO;
    }
    char *resolved = realpath(existing.fileSystemRepresentation, NULL);
    if (!resolved) return NO;
    NSString *ancestor = [[NSFileManager defaultManager]
        stringWithFileSystemRepresentation:resolved length:strlen(resolved)];
    free(resolved);
    while (ancestor.length) {
        NSString *marker = [ancestor stringByAppendingPathComponent:@".macbox-root"];
        if (lstat(marker.fileSystemRepresentation, &st) == 0 || (errno != ENOENT && errno != ENOTDIR)) return NO;
        if ([ancestor isEqualToString:@"/"]) break;
        ancestor = ancestor.stringByDeletingLastPathComponent;
    }
    return YES;
}

static uint64_t ir_compat_flags(void);

// Which converter MACBOX_MSC_LIB names: its size and the version its
// framework's Info.plist gives (beside it in D3DMetal.framework), or its
// change time when there is no such file (a library set by hand). Not the
// time alone: installing the same toolkit again changes that. nil: no file.
static NSString *converter_id(void)
{
    const char *path = getenv("MACBOX_MSC_LIB");
    struct stat st;
    if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return nil;
    NSString *plist = [[[NSString stringWithUTF8String:path] stringByDeletingLastPathComponent]
        stringByAppendingPathComponent:@"Info.plist"];
    id version = plist ? [NSDictionary dictionaryWithContentsOfFile:plist][@"CFBundleVersion"] : nil;
    if (![version isKindOfClass:[NSString class]] || ![(NSString *)version length])
        return [NSString stringWithFormat:@"%llx-t%llx", (u64)st.st_size, (u64)st.st_mtimespec.tv_sec];
    char safe[33];
    size_t n = 0;
    for (const char *c = [(NSString *)version UTF8String]; *c && n + 1 < sizeof(safe); c++)
        safe[n++] = (*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || *c == '.' ? *c : '_';
    safe[n] = 0;
    return [NSString stringWithFormat:@"%llx-v%s", (u64)st.st_size, safe];
}

// The folder in `base` for this GPU family, these converter flags and this
// converter: programs another converter made are not read.
//
// Folders made before the name carried the converter are taken over, once,
// by renaming them: they hold thousands of programs, and the converter
// installed now most likely made them. Not when a folder of another
// converter is there, which says the toolkit changed since. rename() is one
// step, so of two processes starting at once one renames and the other finds
// the new name; if it fails while the new name is still missing, this run
// uses the old folder rather than start cold.
static NSString *choose_cache_root(NSString *base)
{
    NSString *old_name = [NSString stringWithFormat:@"metal-cache-v2-f%d-c%llx", gpu_family, (unsigned long long)ir_compat_flags()];
    NSString *converter = converter_id();
    NSString *old = [base stringByAppendingPathComponent:old_name];
    if (!converter) return old;
    NSString *name = [old_name stringByAppendingFormat:@"-m%@", converter];
    NSString *root = [base stringByAppendingPathComponent:name];
    if (!external_cache_path(root)) return root;
    NSString *suffix = [@"-m" stringByAppendingString:converter];
    NSMutableArray<NSString *> *others = [NSMutableArray new];
    int other_converter = 0;
    for (NSString *entry in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:base error:nil]) {
        if (![entry hasPrefix:@"metal-cache-v"] || [entry isEqualToString:name]) continue;
        [others addObject:entry];
        if ([entry rangeOfString:@"-m"].location != NSNotFound && ![entry hasSuffix:suffix]) other_converter = 1;
    }
    struct stat st;
    if (!other_converter && stat(root.fileSystemRepresentation, &st) != 0 && errno == ENOENT
        && stat(old.fileSystemRepresentation, &st) == 0 && S_ISDIR(st.st_mode)) {
        if (rename(old.fileSystemRepresentation, root.fileSystemRepresentation) == 0) {
            fprintf(stderr, "macbox_metal: cache folder %s is now %s\n", old_name.UTF8String, name.UTF8String);
        } else {
            int why = errno;
            if (stat(root.fileSystemRepresentation, &st) != 0 && stat(old.fileSystemRepresentation, &st) == 0) {
                fprintf(stderr, "macbox_metal: cache folder %s keeps its name this run (%s)\n", old_name.UTF8String, strerror(why));
                return old;
            }
        }
    }
    if (stat(old.fileSystemRepresentation, &st) != 0) [others removeObject:old_name];
    if (others.count)
        fprintf(stderr, "macbox_metal: cache folders this run does not read (other converters, flags or GPUs; delete them if not needed): %s\n",
                [[others sortedArrayUsingSelector:@selector(compare:)] componentsJoinedByString:@", "].UTF8String);
    return root;
}

// `raw`: the cache folder the caller found in its environment (empty: none).
static int is_transient_compiler_error(NSError *error);

static void init_cache(const char *raw)
{
    for (gpu_family = LAST_FAMILY; gpu_family > 1001 && ![device supportsFamily:(MTLGPUFamily)gpu_family]; gpu_family--) {}
    ir_cache = [NSMutableDictionary new];
    if (!raw[0]) return;
    // Convert Wine Z:\... paths to POSIX /...
    char buf[1024];
    size_t i = 0, o = 0;
    if ((raw[0] == 'Z' || raw[0] == 'z') && raw[1] == ':') i = 2;
    for (; raw[i] && o + 1 < sizeof(buf); i++) buf[o++] = raw[i] == '\\' ? '/' : raw[i];
    buf[o] = 0;
    if (raw[i] || buf[0] != '/') return;
    NSString *base = [NSString stringWithUTF8String:buf];
    NSString *root = choose_cache_root(base);
    ir_cache_dir = [root stringByAppendingPathComponent:@"ir"];
    archive_root = root;
    NSError *err = nil;
    if (!external_cache_path(ir_cache_dir) || ![[NSFileManager defaultManager] createDirectoryAtPath:ir_cache_dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "macbox_metal: cache %s unusable (%s); pipelines are not cached\n",
                root.UTF8String ?: "?", err ? err.localizedDescription.UTF8String ?: "?" : "inside the source tree");
        ir_cache_dir = nil;
        archive_root = nil;
        return;
    }
    dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
    archive_save_queue = dispatch_queue_create("macbox.metal.archive_save", qa);
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
    struct stat hook;
    archive_refuse_once = stat([base stringByAppendingPathComponent:@"macbox-test-archive-refuse-once"].UTF8String, &hook) == 0;
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        int last_existing = -1;
        for (int idx = 0; idx <= ARCHIVE_MAX_SHARDS; idx++) {
            NSString *p = archive_shard_path(kind, idx);
            if (!file_size_bytes(p)) continue;
            // Never written over, loaded or not.
            last_existing = idx;
            MTLBinaryArchiveDescriptor *bd = [MTLBinaryArchiveDescriptor new];
            bd.url = [NSURL fileURLWithPath:p];
            err = nil;
            id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:bd error:&err];
            if (a) {
                [loaded addObject:a];
                atomic_fetch_add(&archive_shards_loaded, 1);
            } else {
                fprintf(stderr, "macbox_metal: binary archive %s reload failed (%s), skipping\n",
                        p.lastPathComponent.UTF8String ?: "?", err.localizedDescription.UTF8String ?: "?");
            }
        }
        write_shard_idx[kind] = last_existing + 1;
    }
    read_archives = [loaded copy];
    fprintf(stderr, "macbox_metal: pipeline archive: %lu shards loaded from %s\n",
            (unsigned long)loaded.count, root.UTF8String ?: "?");
}

// Packs `adds` ([block, description] pairs) into a new archive and writes
// it as the next free shard; how many it kept. gpuarchiver refuses a whole
// archive for one pipeline it cannot pack, so a refused batch is split in
// halves, each written as a shard of its own, until a refused pipeline
// stands alone and is dropped (after one more try if `retry_alone`).
// `tries`: serializations left for this save. After a transient compiler
// service failure the unsaved rest goes to `requeue`.
static NSUInteger archive_write_batch(int kind, NSArray<NSArray *> *adds, int retry_alone, int *tries,
                                      NSMutableArray<NSArray *> *requeue, int *transient)
{
    if (!adds.count) return 0;
    if (*transient) {
        [requeue addObjectsFromArray:adds];
        return 0;
    }
    // Another process on this cache may have written the next index since.
    struct stat taken;
    while (write_shard_idx[kind] <= ARCHIVE_MAX_SHARDS
           && stat(archive_shard_path(kind, write_shard_idx[kind]).UTF8String, &taken) == 0 && S_ISREG(taken.st_mode))
        write_shard_idx[kind]++;
    if (write_shard_idx[kind] > ARCHIVE_MAX_SHARDS) {
        if (!atomic_exchange(&archive_kind_off[kind], 1))
            fprintf(stderr, "macbox_metal: binary archive: all %d shards of %s are used; no more of this kind are saved (delete the cache folder to start again)\n",
                    ARCHIVE_MAX_SHARDS + 1, archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?");
        atomic_fetch_add(&archive_dropped, adds.count);
        return 0;
    }
    if (*tries <= 0) {
        atomic_fetch_add(&archive_dropped, adds.count);
        return 0;
    }
    NSString *path = archive_shard_path(kind, write_shard_idx[kind]);
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", path, (int)getpid()];
    if (!external_cache_path(tmp) || !external_cache_path(path)) {
        archive_warn(&archive_save_failures, "save", path, "path inside the source tree");
        atomic_fetch_add(&archive_dropped, adds.count);
        return 0;
    }
    NSError *err = nil;
    BOOL saved = NO;
    @autoreleasepool {
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
        if (!archive) {
            archive_warn(&archive_save_failures, "creation", path, err.localizedDescription.UTF8String);
            [requeue addObjectsFromArray:adds];
            *transient = 1;
            return 0;
        }
        for (NSArray *add in adds) ((archive_add_block)add[0])(archive, path);
        err = nil;
        (*tries)--;
        if (archive_refuse_once && adds.count >= 2) {
            archive_refuse_once = 0;
            err = [NSError errorWithDomain:@"macbox" code:1 userInfo:@{NSLocalizedDescriptionKey: @"refused by the test hook"}];
        } else {
            saved = [archive serializeToURL:[NSURL fileURLWithPath:tmp] error:&err];
        }
    }
    if (saved) {
        if (rename(tmp.UTF8String, path.UTF8String) != 0) {
            archive_warn(&archive_rename_failures, "rename", path, strerror(errno));
            unlink(tmp.UTF8String);
            atomic_fetch_add(&archive_dropped, adds.count);
            return 0;
        }
        atomic_fetch_add(&archive_shards_written, 1);
        write_shard_idx[kind]++;
        return adds.count;
    }
    archive_warn(&archive_save_failures, "serialization", tmp, err.localizedDescription.UTF8String);
    unlink(tmp.UTF8String);
    if (is_transient_compiler_error(err)) {
        *transient = 1;
        [requeue addObjectsFromArray:adds];
        return 0;
    }
    if (adds.count == 1) {
        if (retry_alone) return archive_write_batch(kind, adds, 0, tries, requeue, transient);
        static _Atomic u64 told;
        if (atomic_fetch_add(&told, 1) < 8)
            fprintf(stderr, "macbox_metal: binary archive: dropped a pipeline it cannot save: %s\n",
                    [(NSString *)adds[0][1] UTF8String] ?: "?");
        atomic_fetch_add(&archive_dropped, 1);
        return 0;
    }
    NSUInteger half = adds.count / 2;
    NSUInteger kept = archive_write_batch(kind, [adds subarrayWithRange:NSMakeRange(0, half)], 0, tries, requeue, transient);
    kept += archive_write_batch(kind, [adds subarrayWithRange:NSMakeRange(half, adds.count - half)], 0, tries, requeue, transient);
    return kept;
}

static void save_archive_kind_on_queue(int kind)
{
    u64 dirty = atomic_exchange(&archive_dirty_count[kind], 0);
    if (!dirty || !archive_unsaved[kind].count) return;
    NSArray<NSArray *> *adds = [archive_unsaved[kind] copy];
    [archive_unsaved[kind] removeAllObjects];
    NSMutableArray<NSArray *> *requeue = [NSMutableArray new];
    int transient = 0, tries = ARCHIVE_SPLIT_TRIES;
    u64 shards_before = atomic_load(&archive_shards_written);
    u64 failures_before = atomic_load(&archive_save_failures) + atomic_load(&archive_rename_failures);
    NSUInteger kept = archive_write_batch(kind, adds, 1, &tries, requeue, &transient);
    if (requeue.count) {
        [archive_unsaved[kind] addObjectsFromArray:requeue];
        atomic_fetch_add(&archive_dirty_count[kind], requeue.count);
    }
    u64 failures = atomic_load(&archive_save_failures) + atomic_load(&archive_rename_failures) - failures_before;
    if (!failures) return;
    NSUInteger dropped = adds.count - kept - requeue.count;
    if (!kept && adds.count >= ARCHIVE_GIVE_UP_AT && !requeue.count) {
        atomic_store(&archive_kind_off[kind], 1);
        fprintf(stderr, "macbox_metal: binary archive %s: none of %lu new pipelines serializes; no more of this kind are saved this session\n",
                archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?", (unsigned long)adds.count);
        return;
    }
    fprintf(stderr, "macbox_metal: binary archive %s: kept %lu of %lu new pipelines in %llu shards, dropped %lu it could not save%s\n",
            archive_shard_path(kind, 0).lastPathComponent.UTF8String ?: "?", (unsigned long)kept, (unsigned long)adds.count,
            (unsigned long long)(atomic_load(&archive_shards_written) - shards_before), (unsigned long)dropped,
            requeue.count ? ", the rest waits for the compiler service" : "");
}

static void save_archive_on_queue(void)
{
    for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
        save_archive_kind_on_queue(kind);
    }
}

static void mark_archive_dirty_on_queue(int kind)
{
    u64 n = atomic_fetch_add(&archive_dirty_count[kind], 1) + 1;
    if (!archive_save_queue) return;
    if (n >= ARCHIVE_SAVE_BATCH) {
        save_archive_kind_on_queue(kind);
        return;
    }
    if (atomic_exchange(&archive_save_scheduled, 1) == 0) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ARCHIVE_SAVE_DELAY_S * NSEC_PER_SEC), archive_save_queue, ^{
            @autoreleasepool {
                save_archive_on_queue();
            }
            atomic_store(&archive_save_scheduled, 0);
        });
    }
}

static int archive_write_enabled(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && archive_save_queue != nil;
}

// Keeps a pipeline's registration (`what` describes it) for the next save,
// which replays it into that save's new archive.
static void enqueue_archive_add(int kind, NSString *what, void (^add_fn)(id<MTLBinaryArchive>, NSString *))
{
    if (!archive_write_enabled() || !archive_root || atomic_load(&archive_kind_off[kind])) return;
    if (atomic_fetch_add(&archive_pending, 1) >= 4096) {
        atomic_fetch_sub(&archive_pending, 1);
        return;
    }
    NSArray *add = @[[add_fn copy], what ?: @"?"];
    dispatch_async(archive_save_queue, ^{
        @autoreleasepool {
            if (!archive_unsaved[kind]) archive_unsaved[kind] = [NSMutableArray new];
            [archive_unsaved[kind] addObject:add];
            mark_archive_dirty_on_queue(kind);
        }
        atomic_fetch_sub(&archive_pending, 1);
    });
}
// Serials are taken and committed under this lock, so they rise in the
// queue's order.
static pthread_mutex_t submit_lock = PTHREAD_MUTEX_INITIALIZER;
static u64 last_serial;
// PE memory: the last serial the GPU finished, and how many command buffers
// ended in an error.
static _Atomic u64 *completion_word;
static _Atomic u64 *error_word;
// Nanoseconds the GPU spent running command buffers, summed.
static _Atomic u64 *gpu_word;

static u64 now_ns(void)
{
    static mach_timebase_info_data_t base;
    if (!base.denom) mach_timebase_info(&base);
    return mach_absolute_time() * base.numer / base.denom;
}

// Opt-in GPU stream profiler (`MACBOX_METAL_STATS=1`: counts/frame;
// `MACBOX_METAL_STATS=2`: counts/frame + Apple Silicon hardware GPU pass timestamps).
static int metal_stats = -1;
struct stream_stats {
    u64 frames, cbs, words, tlab_bytes;
    u64 compute_enc, render_enc, blit_enc, render_pipelined;
    u64 dispatches, draws, mesh_draws;
    u64 ind_c_batches, ind_c_calls, ind_c_u1, ind_r_batches, ind_r_calls, ind_r_unclamped;
    u64 barriers_c, barriers_c_imp, barriers_r, address_waits, sync_depth, clear_uav, res_commits;
    u64 res_commit_ns;
    u64 enc_cpu_ns;
    u64 last_report_ns;
};
static struct stream_stats gstats;
static _Atomic u64 gstats_gpu_gap_ns;
static _Atomic u64 gstats_gpu_gap_n02;
static _Atomic u64 gstats_gpu_gap_n2;
static _Atomic u64 gstats_gpu_gap_max_ns;
static double gstats_last_gpu_end;
static os_unfair_lock gstats_gap_lock = OS_UNFAIR_LOCK_INIT;

// Residency churn for the stats line: allocations added to and removed from
// the residency set since the last report, by kind (wrap, other buffer,
// texture, heap); each add is memory the kernel wires before the GPU uses it.
static _Atomic u64 churn_n[2][4], churn_b[2][4];

// Used and allocated bytes of the private texture, render-target and buffer
// heap pools, for the stats line (defined with the pools).
static void heap_pool_usage(u64 used[3], u64 size[3]);

// The search for room in the private texture heaps, oldest first under one
// lock, for the stats line: textures that went looking, heaps asked, the time
// to a place (the wait for the lock in it), and with the texture and a new heap
// made, that time and the longest.
static _Atomic u64 room_n, room_asked, room_ns, room_all_ns, room_max_ns;
static void note_room(u64 asked, u64 found_ns, u64 all_ns)
{
    atomic_fetch_add(&room_n, 1);
    atomic_fetch_add(&room_asked, asked);
    atomic_fetch_add(&room_ns, found_ns);
    atomic_fetch_add(&room_all_ns, all_ns);
    u64 most = atomic_load(&room_max_ns);
    while (all_ns > most && !atomic_compare_exchange_weak(&room_max_ns, &most, all_ns)) {}
}

// Host time of the last commit of title work, under `submit_lock`.
static double last_commit_at;

// Negative and non-finite texels the upscaler was given since the last call,
// and its inputs looked at (defined with the upscaler).
static u64 mfx_odd_texels(u64 n[2]);

// The gaps between command buffers past 1 ms that `gpu_gaps` has not handed
// over yet, under `gstats_gap_lock` (the oldest go when nobody asks). `kind`:
// 0 before a submission, 1 before a present. Then the times, in ns as `now_ns`
// counts: the GPU's last work before it done, the next command buffer
// committed, taken up by the driver and done with (0: it does not say),
// started and ended by the GPU.
struct gpu_gap { u64 kind, serial, from, commit, driver, driven, start, end; };
enum { GPU_GAPS = 512 };
static struct gpu_gap gpu_gap_ring[GPU_GAPS];
static u64 gpu_gap_n, gpu_gap_given;
// Somebody asks for them (`gpu_gaps`), whatever MACBOX_METAL_STATS says.
static _Atomic int gpu_gaps_wanted;

// The GPU's idle time before a command buffer that ran from `gpu_start` to
// `gpu_end`, for the stats line; returns it in seconds (0 if none).
static double stats_note_gpu_span(double gpu_start, double gpu_end)
{
    double gap = 0.0;
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gstats_last_gpu_end > 0.0 && gpu_start > gstats_last_gpu_end) {
        gap = gpu_start - gstats_last_gpu_end;
        if (gap < 1.0) {
            u64 gn = (u64)(gap * 1e9);
            atomic_fetch_add(&gstats_gpu_gap_ns, gn);
            if (gn > 200000ull) atomic_fetch_add(&gstats_gpu_gap_n02, 1);
            if (gn > 2000000ull) atomic_fetch_add(&gstats_gpu_gap_n2, 1);
            u64 prev_max = atomic_load(&gstats_gpu_gap_max_ns);
            while (gn > prev_max && !atomic_compare_exchange_weak(&gstats_gpu_gap_max_ns, &prev_max, gn)) {}
        }
    }
    if (gpu_end > gstats_last_gpu_end) gstats_last_gpu_end = gpu_end;
    os_unfair_lock_unlock(&gstats_gap_lock);
    return gap;
}

// `stats_note_gpu_span` for `done`. A gap past 100 ms is written at once with
// when `done` was committed: late after the commit before it, the CPU held the
// work back; late after its own commit, the GPU did. The driver's span
// (`kernelStartTime` to `kernelEndTime`, where residency is made) splits the
// latter: `driver` waited before the driver took the buffer, `in driver` is
// the driver's own time, `then` the wait for the GPU after it.
// Gaps past 1 ms are kept for the caller (`gpu_gaps`).
static void note_gpu_gap(id<MTLCommandBuffer> done, int present, u64 serial, double committed, double prev_committed)
{
    double gap = stats_note_gpu_span(done.GPUStartTime, done.GPUEndTime);
    if (gap > 0.001 && gap < 1.0) {
        double ks = done.kernelStartTime, ke = done.kernelEndTime, start = done.GPUStartTime;
        int k = ks > 0.0 && ke >= ks;
        os_unfair_lock_lock(&gstats_gap_lock);
        gpu_gap_ring[gpu_gap_n++ % GPU_GAPS] = (struct gpu_gap){
            .kind = (u64)present, .serial = serial, .from = (u64)((start - gap) * 1e9), .commit = (u64)(committed * 1e9),
            .driver = k ? (u64)(ks * 1e9) : 0, .driven = k ? (u64)(ke * 1e9) : 0,
            .start = (u64)(start * 1e9), .end = (u64)(done.GPUEndTime * 1e9),
        };
        os_unfair_lock_unlock(&gstats_gap_lock);
    }
    if (gap > 0.1 && gap < 1.0) {
        double ks = done.kernelStartTime, ke = done.kernelEndTime;
        int k = ks > 0.0 && ke >= ks;
        fprintf(stderr,
                "macbox_metal: GPU idle %.0f ms before %s %llu: committed %.0f ms after the commit before, "
                "started %.0f ms after its own commit (driver after %.0f ms, in driver %.1f ms, then %.0f ms), ran %.1f ms\n",
                gap * 1e3, present ? "the present of frame" : "serial", serial, (committed - prev_committed) * 1e3, (done.GPUStartTime - committed) * 1e3,
                k ? (ks - committed) * 1e3 : -1.0, k ? (ke - ks) * 1e3 : -1.0, k ? (done.GPUStartTime - ke) * 1e3 : -1.0,
                (done.GPUEndTime - done.GPUStartTime) * 1e3);
    }
}

// Notes the gap before a MetalFX command buffer once it ran: `serial` is the
// submission's it is a part of, or (`present`) the frame's. Called under
// `submit_lock`, right before its commit.
static int stats_enabled(void);
static void watch_gpu_gap(id<MTLCommandBuffer> commands, int present, u64 serial)
{
    int st_on = stats_enabled();
    double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
    last_commit_at = committed;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if ((st_on || atomic_load(&gpu_gaps_wanted)) && done.status == MTLCommandBufferStatusCompleted
            && done.GPUEndTime > done.GPUStartTime)
            note_gpu_gap(done, present, serial, committed, prev_committed);
    }];
}

enum {
    GPROF_COMP_TITLE = 0,
    GPROF_COMP_CLAMP = 1,
    GPROF_COMP_MIX   = 2,
    GPROF_COMP_AUX   = 3,
    GPROF_REND_VTX   = 4,
    GPROF_REND_FRAG  = 5,
    GPROF_REND_DEPTH = 6,
    GPROF_REND_COLOR = 7,
    GPROF_BLIT_SDEPTH = 8,
    GPROF_BLIT_OTHER  = 9,
    // MACBOX_HW_RAYS: the kernels before and after Metal's builds, and those.
    GPROF_RAYS_KERNELS = 10,
    GPROF_RAYS_BUILDS  = 11,
    GPROF_CB_WALL_NS  = 12,
    GPROF_MFX_WALL_NS = 13,
    GPROF_BUCKETS     = 14,
    // Per command buffer: 8192 timestamps (4096 where Metal refuses that
    // many), 4096 encoder records. Past either, encoders run untimed and
    // `gprof_dropped` counts them.
    GPROF_MAX_SAMPLES = 8192,
    GPROF_MIN_SAMPLES = 4096,
    GPROF_MAX_RECS    = 4096,
    GPROF_SLOTS       = 32,
    GPROF_CMETA_MAX   = 16384,
    GPROF_CHOT_MAX    = 1024,
    GPROF_LCHOT_MAX   = 512,
    GPROF_RHOT_MAX    = 64,
    GPROF_LRHOT_MAX   = 32,
};

struct gprof_rec {
    uint16_t kind;   // 0=compute, 1=render, 2=blit
    uint16_t flags;  // compute: 1=title 2=clamp 4=aux; render: 1=depth_only; blit: 1=sdepth 2=other
    uint16_t s0, s1, s2, s3;
    uint16_t rw, rh;
    uint32_t disps;  // compute: dispatches (direct, or indirect records) in this encoder
    u64 cpipe;       // 0=none, ~0ull=multi-pipeline, else single pipeline handle
};

struct gprof_cmeta { u64 handle, hash; uint32_t dxil_len; uint16_t tx, ty, tz; };
struct gprof_chot  { u64 cpipe, ticks, encs, disps; };
struct gprof_rhot  { uint16_t w, h, depth_only; u64 ticks, encs; };
static os_unfair_lock gprof_hot_lock = OS_UNFAIR_LOCK_INIT;
static struct gprof_cmeta gprof_cmeta_tab[GPROF_CMETA_MAX];
static u64 gprof_cmeta_n;
static struct gprof_chot gprof_chot_tab[GPROF_CHOT_MAX];
static u64 gprof_chot_n;
static struct gprof_rhot gprof_rhot_tab[GPROF_RHOT_MAX];
static u64 gprof_rhot_n;
// Coverage the gpu_hot line reports, since the last report: encoders a
// timed command buffer ran untimed (past its samples or records) and the
// title dispatches in them, command buffers that found no free sample
// buffer, and timed encoders the per-command-buffer or global hot tables
// had no room for.
static _Atomic u64 gprof_dropped, gprof_dropped_disps, gprof_untimed_cbs, gprof_hot_over;

// Labels `cpipe_debug_label` made, by handle (direct-mapped, under
// `gprof_hot_lock`); one per tag.
enum { CPIPE_LABEL_SLOTS = 512, CPIPE_LABEL_TAGS = 3 };
static u64 cpipe_label_handle[CPIPE_LABEL_SLOTS];
static __strong NSString *cpipe_label_text[CPIPE_LABEL_SLOTS][CPIPE_LABEL_TAGS];

static void gprof_note_cpipe(u64 handle, const uint8_t *dxil, u64 len, u64 tx, u64 ty, u64 tz)
{
    u64 h = 14695981039346656037ull;
    for (u64 i = 0; i < len && i < 4096; i++) { h ^= dxil[i]; h *= 1099511628211ull; }
    h ^= len * 1099511628211ull;
    struct gprof_cmeta rec = {
        .handle = handle, .hash = h, .dxil_len = (uint32_t)len,
        .tx = (uint16_t)tx, .ty = (uint16_t)ty, .tz = (uint16_t)tz,
    };
    os_unfair_lock_lock(&gprof_hot_lock);
    // Handles are object pointers, so a new pipeline can reuse a released
    // one's: replace its entry rather than add a second one.
    int updated = 0;
    for (u64 m = gprof_cmeta_n; m > 0; m--) {
        if (gprof_cmeta_tab[m - 1].handle == handle) {
            gprof_cmeta_tab[m - 1] = rec;
            updated = 1;
            break;
        }
    }
    if (!updated && gprof_cmeta_n < GPROF_CMETA_MAX) gprof_cmeta_tab[gprof_cmeta_n++] = rec;
    u64 slot = (handle >> 4) % CPIPE_LABEL_SLOTS;
    if (cpipe_label_handle[slot] == handle) {
        cpipe_label_handle[slot] = 0;
        for (int t = 0; t < CPIPE_LABEL_TAGS; t++) cpipe_label_text[slot][t] = nil;
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
}

static _Atomic u64 gprof_accum[GPROF_BUCKETS];
static id<MTLCounterSet> gprof_ts_set;
static int gprof_ts_checked;
static __strong id<MTLCounterSampleBuffer> gprof_ring_sb[GPROF_SLOTS];
static u64 gprof_ring_cap[GPROF_SLOTS];
static _Atomic int gprof_ring_busy[GPROF_SLOTS];
static u64 gprof_cal_wall_ns;
static MTLTimestamp gprof_cal_gpu;

static int stats_enabled(void)
{
    if (metal_stats < 0) {
        const char *v = getenv("MACBOX_METAL_STATS");
        metal_stats = (v && v[0]) ? atoi(v) : 0;
    }
    return metal_stats;
}

// Opt-in fault localisation (`MACBOX_METAL_ERROR_INFO`), read once:
// - 0 (default): command buffers and encoders exactly as without it.
// - 1: command buffers made with MTLCommandBufferErrorOptionEncoderExecutionStatus
//   and labelled (the submit's serial, MetalFX, present), every encoder labelled,
//   a debug signpost at each compute pipeline switch (the pipeline's DXIL hash,
//   thread-group size and length) and each internal helper's dispatch; a failed
//   command buffer then logs its label and its encoders' states, faulted first,
//   with their last signposts. Costs CPU time per encoder and switch, and some
//   GPU time for the execution status.
// - 2: also a compute encoder of its own for each title pipeline and each
//   helper, so the faulted encoder names one of them. Adds fence waits between
//   them: slower, and it can hide a fault that depends on overlap.
static _Atomic int error_info = -1;
static int error_info_level(void)
{
    int v = atomic_load_explicit(&error_info, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("MACBOX_METAL_ERROR_INFO");
        v = (e && e[0]) ? atoi(e) : 0;
        if (v < 0) v = 0;
        int expected = -1;
        if (!atomic_compare_exchange_strong(&error_info, &expected, v)) v = expected;
    }
    return v;
}

static id<MTLCommandBuffer> new_command_buffer(id<MTLCommandQueue> q, int retained, NSString *label)
{
    if (!error_info_level()) return retained ? [q commandBuffer] : [q commandBufferWithUnretainedReferences];
    MTLCommandBufferDescriptor *d = [MTLCommandBufferDescriptor new];
    d.retainedReferences = retained ? YES : NO;
    d.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    id<MTLCommandBuffer> cb = [q commandBufferWithDescriptor:d];
    if (cb && label) cb.label = label;
    return cb;
}

// The last GPU error report (`report_error`, `log_encoder_infos`), for the
// `error_info` entry.
static os_unfair_lock fault_report_lock = OS_UNFAIR_LOCK_INIT;
static char fault_report[2048];
static size_t fault_report_len;

// Prints one line of a GPU error report and keeps it; `first` starts a new report.
static void fault_line(int first, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fault_line(int first, const char *fmt, ...)
{
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    fputs(line, stderr);
    os_unfair_lock_lock(&fault_report_lock);
    if (first) fault_report_len = 0;
    size_t len = strlen(line), room = sizeof(fault_report) - 1 - fault_report_len;
    if (len > room) len = room;
    memcpy(fault_report + fault_report_len, line, len);
    fault_report_len += len;
    fault_report[fault_report_len] = 0;
    os_unfair_lock_unlock(&fault_report_lock);
}

// A compute pipeline's label, `tag` (0 "disp", 1 "ind", 2 "ind1") and the
// DXIL hash, thread-group size and length `gprof_note_cpipe` noted, else the
// handle; made once per handle and tag.
static NSString *cpipe_debug_label(u64 handle, int tag)
{
    static const char *const tags[CPIPE_LABEL_TAGS] = { "disp", "ind", "ind1" };
    u64 slot = (handle >> 4) % CPIPE_LABEL_SLOTS;
    os_unfair_lock_lock(&gprof_hot_lock);
    NSString *made = cpipe_label_handle[slot] == handle ? cpipe_label_text[slot][tag] : nil;
    struct gprof_cmeta c = {0};
    if (!made) {
        for (u64 m = gprof_cmeta_n; m > 0; m--) {
            if (gprof_cmeta_tab[m - 1].handle == handle) {
                c = gprof_cmeta_tab[m - 1];
                break;
            }
        }
    }
    os_unfair_lock_unlock(&gprof_hot_lock);
    if (made) return made;
    made = c.hash
        ? [NSString stringWithFormat:@"%s:%016llx(%ux%ux%u,%uB)", tags[tag], (unsigned long long)c.hash,
                                     (unsigned)c.tx, (unsigned)c.ty, (unsigned)c.tz, (unsigned)c.dxil_len]
        : [NSString stringWithFormat:@"%s:0x%llx", tags[tag], (unsigned long long)handle];
    os_unfair_lock_lock(&gprof_hot_lock);
    if (cpipe_label_handle[slot] != handle) {
        cpipe_label_handle[slot] = handle;
        for (int t = 0; t < CPIPE_LABEL_TAGS; t++) cpipe_label_text[slot][t] = nil;
    }
    cpipe_label_text[slot][tag] = made;
    os_unfair_lock_unlock(&gprof_hot_lock);
    return made;
}

static void log_one_encoder_info(id<MTLCommandBufferEncoderInfo> info, NSUInteger i, NSUInteger total)
{
    static const char *const state_names[] = { "unknown", "completed", "affected", "pending", "faulted" };
    MTLCommandEncoderErrorState st = info.errorState;
    const char *sn = ((NSUInteger)st < 5) ? state_names[st] : "?";
    const char *label = info.label.length ? info.label.UTF8String : "(unlabeled)";
    NSArray<NSString *> *sp = info.debugSignposts;
    if (sp.count > 0) {
        // The last 24: those nearest the fault.
        NSUInteger start = sp.count > 24 ? sp.count - 24 : 0;
        NSString *joined = [[sp subarrayWithRange:NSMakeRange(start, sp.count - start)] componentsJoinedByString:@", "];
        fault_line(0, "macbox_metal:   encoder[%lu/%lu] state=%s label=\"%s\" signposts(%lu)=[%s%s]\n",
                   (unsigned long)i, (unsigned long)total, sn, label, (unsigned long)sp.count,
                   start > 0 ? "..., " : "", joined.UTF8String);
    } else {
        fault_line(0, "macbox_metal:   encoder[%lu/%lu] state=%s label=\"%s\"\n",
                   (unsigned long)i, (unsigned long)total, sn, label);
    }
}

// A failed command buffer's encoders (MACBOX_METAL_ERROR_INFO): every faulted
// one, then up to 16 in all of the others, leaving out completed ones.
static void log_encoder_infos(NSError *e)
{
    if (!e || !error_info_level()) return;
    NSArray<id<MTLCommandBufferEncoderInfo>> *infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
    if (!infos.count) return;
    NSUInteger total = infos.count, shown = 0, faulted = 0;
    for (NSUInteger i = 0; i < total; i++) {
        if (infos[i].errorState == MTLCommandEncoderErrorStateFaulted) {
            log_one_encoder_info(infos[i], i, total);
            faulted++;
            shown++;
        }
    }
    for (NSUInteger i = 0; i < total; i++) {
        MTLCommandEncoderErrorState st = infos[i].errorState;
        if (st == MTLCommandEncoderErrorStateFaulted) continue;
        if (st == MTLCommandEncoderErrorStateCompleted && (faulted > 0 || i + 1 < total)) continue;
        if (shown >= 16) {
            fault_line(0, "macbox_metal:   ... (more encoders left out; %lu in all)\n", (unsigned long)total);
            break;
        }
        log_one_encoder_info(infos[i], i, total);
        shown++;
    }
}

// Whether a command buffer failed because macOS took the GPU away from this
// process, after too many hangs or timeouts; what that means is said once.
static _Atomic int gpu_revoked;
static int access_revoked(NSError *e)
{
    if (e.code != MTLCommandBufferErrorAccessRevoked || ![e.domain isEqualToString:MTLCommandBufferErrorDomain]) return 0;
    if (!atomic_exchange(&gpu_revoked, 1))
        fprintf(stderr, "macbox_metal: macOS took the GPU away from this process after too many hangs or timeouts, "
                        "so nothing more can be drawn. Quit the title and start it again.\n");
    return 1;
}

// A free timestamp sample buffer from the ring and its sample count
// (`*out_cap`), else nil.
static id<MTLCounterSampleBuffer> gprof_acquire_sb(int *out_slot, u64 *out_cap)
{
    *out_slot = -1;
    *out_cap = 0;
    if (!device) return nil;
    if (!gprof_ts_checked) {
        gprof_ts_checked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    gprof_ts_set = cs;
                    break;
                }
            }
        }
        if (gprof_ts_set) {
            MTLTimestamp c0 = 0, g0 = 0;
            [device sampleTimestamps:&c0 gpuTimestamp:&g0];
            gprof_cal_wall_ns = now_ns();
            gprof_cal_gpu = g0;
        }
    }
    if (!gprof_ts_set) return nil;
    for (int i = 0; i < GPROF_SLOTS; i++) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&gprof_ring_busy[i], &expected, 1)) {
            if (!gprof_ring_sb[i]) {
                u64 cap = GPROF_MAX_SAMPLES;
                MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
                d.counterSet = gprof_ts_set;
                d.sampleCount = cap;
                d.storageMode = MTLStorageModeShared;
                NSError *err = nil;
                gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                if (!gprof_ring_sb[i]) {
                    cap = GPROF_MIN_SAMPLES;
                    d.sampleCount = cap;
                    err = nil;
                    gprof_ring_sb[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
                }
                if (!gprof_ring_sb[i]) {
                    atomic_store(&gprof_ring_busy[i], 0);
                    return nil;
                }
                gprof_ring_cap[i] = cap;
                static _Atomic int said;
                if (!atomic_exchange(&said, 1))
                    fprintf(stderr, "macbox_metal: GPU profiler: %llu timestamps per command buffer\n", cap);
            }
            *out_slot = i;
            *out_cap = gprof_ring_cap[i];
            return gprof_ring_sb[i];
        }
    }
    return nil;
}

// Threads of the title's seen doing a job (bits: 1 submits, 2 presents), by
// their system-wide thread id (entry 24). Never removed: ids are not reused.
static os_unfair_lock jobs_lock = OS_UNFAIR_LOCK_INIT;
static struct { u64 tid, jobs; } thread_jobs[64];
static int thread_jobs_n;

static u64 jobs_of(u64 tid)
{
    u64 jobs = 0;
    os_unfair_lock_lock(&jobs_lock);
    for (int i = 0; i < thread_jobs_n; i++)
        if (thread_jobs[i].tid == tid) jobs = thread_jobs[i].jobs;
    os_unfair_lock_unlock(&jobs_lock);
    return jobs;
}

struct thread_cpu { u64 tid, jobs; double ms; char name[MAXTHREADNAMESIZE]; };

static int by_jobs_then_cpu(const void *x, const void *y)
{
    const struct thread_cpu *a = x, *b = y;
    if (!a->jobs != !b->jobs) return a->jobs ? -1 : 1;
    return a->ms < b->ms ? 1 : a->ms > b->ms ? -1 : 0;
}

// The CPU time each thread of the process ran since the last call, in ms a
// frame and as a share of the `wall_ns` between: a thread near 100% never
// waited, so it sets the pace. The title's submitting and presenting threads
// come first, then the busiest ten. `total` also has threads that ended
// meanwhile. With no frames only takes the times to compare with next.
static void report_threads(u64 frames, u64 wall_ns)
{
    static NSMutableDictionary<NSNumber *, NSNumber *> *before;
    static u64 total_before;
    thread_act_array_t threads = NULL;
    mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &threads, &n) != KERN_SUCCESS) return;
    NSMutableDictionary<NSNumber *, NSNumber *> *after = [NSMutableDictionary dictionaryWithCapacity:n];
    struct thread_cpu *rows = calloc(n ? n : 1, sizeof(*rows));
    int count = 0;
    for (mach_msg_type_number_t i = 0; i < n; i++) {
        thread_identifier_info_data_t id;
        thread_extended_info_data_t ext;
        mach_msg_type_number_t id_n = THREAD_IDENTIFIER_INFO_COUNT, ext_n = THREAD_EXTENDED_INFO_COUNT;
        if (thread_info(threads[i], THREAD_IDENTIFIER_INFO, (thread_info_t)&id, &id_n) == KERN_SUCCESS
            && thread_info(threads[i], THREAD_EXTENDED_INFO, (thread_info_t)&ext, &ext_n) == KERN_SUCCESS) {
            u64 ns = ext.pth_user_time + ext.pth_system_time;
            u64 was = before[@(id.thread_id)].unsignedLongLongValue;
            after[@(id.thread_id)] = @(ns);
            if (rows && frames) {
                struct thread_cpu *row = &rows[count++];
                row->tid = id.thread_id;
                row->jobs = jobs_of(id.thread_id);
                row->ms = ns > was ? (ns - was) * 1e-6 / (double)frames : 0;
                memcpy(row->name, ext.pth_name, sizeof(row->name));
                row->name[sizeof(row->name) - 1] = 0;
            }
        }
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)threads, n * sizeof(*threads));
    before = after;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    u64 total = (u64)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000000000ull
        + (u64)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1000ull;
    if (rows && frames && wall_ns) {
        static const char *const job_names[4] = { "", " [submits]", " [presents]", " [submits, presents]" };
        double wall = wall_ns * 1e-6 / (double)frames;
        qsort(rows, (size_t)count, sizeof(*rows), by_jobs_then_cpu);
        char line[4096];
        size_t at = 0;
        int others = 0;
        for (int i = 0; i < count && at < sizeof(line) - 160; i++) {
            if (!rows[i].jobs && (others++ == 10 || rows[i].ms * 100 < wall)) break;
            at += (size_t)snprintf(line + at, sizeof(line) - at, "; %s%s #%llu %.2fms %.0f%%",
                                   rows[i].name[0] ? rows[i].name : "unnamed", job_names[rows[i].jobs & 3],
                                   rows[i].tid, rows[i].ms, rows[i].ms * 100 / wall);
        }
        line[at] = 0;
        fprintf(stderr, "macbox_metal: threads/frame (n=%llu frame=%.2fms): total=%.2fms in %d threads%s\n",
                frames, wall, (total - total_before) * 1e-6 / (double)frames, count, line);
    }
    total_before = total;
    free(rows);
}

static void stats_maybe_report_locked(void)
{
    int st = stats_enabled();
    if (!st) return;
    gstats.frames++;
    u64 now = now_ns();
    if (!gstats.last_report_ns) {
        gstats.last_report_ns = now;
        report_threads(0, 0);
        return;
    }
    u64 dt_ns = now - gstats.last_report_ns;
    if (dt_ns < 5000000000ull || !gstats.frames) return;
    double f = (double)gstats.frames;
    os_unfair_lock_lock(&residency_lock);
    u64 res_allocs = residency ? residency.allocationCount : 0;
    u64 res_bytes = residency ? residency.allocatedSize : 0;
    os_unfair_lock_unlock(&residency_lock);
    u64 gap_ns = atomic_exchange(&gstats_gpu_gap_ns, 0);
    u64 gap_n02 = atomic_exchange(&gstats_gpu_gap_n02, 0);
    u64 gap_n2 = atomic_exchange(&gstats_gpu_gap_n2, 0);
    u64 gap_max = atomic_exchange(&gstats_gpu_gap_max_ns, 0);
    // The Mac's thermal state, at first and when it changed: a hot one slows
    // down, so runs in different states do not compare.
    static const char *const thermal_states[] = { " thermal=nominal", " thermal=fair", " thermal=serious", " thermal=critical" };
    static NSInteger thermal_said = -1;
    NSInteger thermal = NSProcessInfo.processInfo.thermalState;
    const char *thermal_text = thermal != thermal_said && thermal >= 0 && thermal < 4 ? thermal_states[thermal] : "";
    thermal_said = thermal;
    fprintf(stderr,
            "macbox_metal: stats/frame (n=%llu %.1fs): cbs=%.1f enc(c=%.1f r=%.1f b=%.1f) "
            "disp=%.1f draw=%.1f mesh=%.1f ind(c=%.1f/%.1f/u1=%.1f r=%.1f/%.1f unclamped=%.1f) "
            "bar(c=%.1f+%.1f r=%.1f waits=%.1f) sdepth=%.1f clruav=%.1f rpipe=%.1f res_commit=%.2f(%.2fms) "
            "enc_cpu=%.2fms gpu_gap=%.2fms(>.2:%.1f >2:%.1f max:%.2fms) "
            "tlab=%.0fKiB res=%llu(%.2fGiB w=%llu/%.2fG th=%llu/%.2fG rh=%llu/%.2fG bh=%llu/%.2fG st=%llu/%.2fG sb=%llu/%.2fG) "
            "dev=%.2fGiB arch=%llu/%llu shards(l=%llu w=%llu) arch_fail(add=%llu save=%llu mv=%llu drop=%llu)%s\n",
            gstats.frames, dt_ns * 1e-9,
            gstats.cbs / f, gstats.compute_enc / f, gstats.render_enc / f, gstats.blit_enc / f,
            gstats.dispatches / f, gstats.draws / f, gstats.mesh_draws / f,
            gstats.ind_c_batches / f, gstats.ind_c_calls / f, gstats.ind_c_u1 / f,
            gstats.ind_r_batches / f, gstats.ind_r_calls / f, gstats.ind_r_unclamped / f,
            gstats.barriers_c / f, gstats.barriers_c_imp / f, gstats.barriers_r / f, gstats.address_waits / f,
            gstats.sync_depth / f, gstats.clear_uav / f, gstats.render_pipelined / f,
            gstats.res_commits / f, (gstats.res_commit_ns * 1e-6) / f,
            (gstats.enc_cpu_ns * 1e-6) / f, (gap_ns * 1e-6) / f,
            gap_n02 / f, gap_n2 / f, gap_max * 1e-6,
            (gstats.tlab_bytes / f) / 1024.0,
            res_allocs, res_bytes / 1073741824.0,
            atomic_load(&res_wrap_cnt), atomic_load(&res_wrap_bytes) / 1073741824.0,
            atomic_load(&res_th_cnt), atomic_load(&res_th_bytes) / 1073741824.0,
            atomic_load(&res_rh_cnt), atomic_load(&res_rh_bytes) / 1073741824.0,
            atomic_load(&res_bh_cnt), atomic_load(&res_bh_bytes) / 1073741824.0,
            atomic_load(&res_stex_cnt), atomic_load(&res_stex_bytes) / 1073741824.0,
            atomic_load(&res_sbuf_cnt), atomic_load(&res_sbuf_bytes) / 1073741824.0,
            device ? device.currentAllocatedSize / 1073741824.0 : 0.0,
            atomic_load(&archive_hits), atomic_load(&archive_misses),
            atomic_load(&archive_shards_loaded), atomic_load(&archive_shards_written),
            atomic_load(&archive_add_failures), atomic_load(&archive_save_failures), atomic_load(&archive_rename_failures),
            atomic_load(&archive_dropped), thermal_text);
    report_threads(gstats.frames, dt_ns);
    {
        u64 n[2][4], b[2][4];
        for (int r = 0; r < 2; r++)
            for (int k = 0; k < 4; k++) {
                n[r][k] = atomic_exchange(&churn_n[r][k], 0);
                b[r][k] = atomic_exchange(&churn_b[r][k], 0);
            }
        const double m = 1.0 / 1048576.0;
        u64 hu[3], hs[3];
        heap_pool_usage(hu, hs);
        fprintf(stderr,
                "macbox_metal: residency churn (%.1fs): added wrap=%llu/%.0fM buf=%llu/%.0fM tex=%llu/%.0fM heap=%llu/%.0fM; "
                "removed wrap=%llu/%.0fM buf=%llu/%.0fM tex=%llu/%.0fM heap=%llu/%.0fM; "
                "heaps used tex=%.0f/%.0fM rt=%.0f/%.0fM buf=%.0f/%.0fM; "
                "texture heap search n=%llu asked=%llu search=%.2fms all=%.2fms max=%.2fms\n",
                dt_ns * 1e-9, n[0][0], b[0][0] * m, n[0][1], b[0][1] * m, n[0][2], b[0][2] * m, n[0][3], b[0][3] * m,
                n[1][0], b[1][0] * m, n[1][1], b[1][1] * m, n[1][2], b[1][2] * m, n[1][3], b[1][3] * m,
                hu[0] * m, hs[0] * m, hu[1] * m, hs[1] * m, hu[2] * m, hs[2] * m,
                atomic_exchange(&room_n, 0), atomic_exchange(&room_asked, 0), atomic_exchange(&room_ns, 0) * 1e-6,
                atomic_exchange(&room_all_ns, 0) * 1e-6, atomic_exchange(&room_max_ns, 0) * 1e-6);
    }
    if (st >= 2 && gprof_ts_set && device) {
        MTLTimestamp c1 = 0, g1 = 0;
        [device sampleTimestamps:&c1 gpuTimestamp:&g1];
        u64 w1 = now_ns();
        u64 raw[GPROF_BUCKETS];
        for (int b = 0; b < GPROF_BUCKETS; b++) raw[b] = atomic_exchange(&gprof_accum[b], 0);
        u64 dropped = atomic_exchange(&gprof_dropped, 0);
        u64 dropped_disps = atomic_exchange(&gprof_dropped_disps, 0);
        u64 untimed_cbs = atomic_exchange(&gprof_untimed_cbs, 0);
        u64 hot_over = atomic_exchange(&gprof_hot_over, 0);
        if (w1 > gprof_cal_wall_ns && g1 > gprof_cal_gpu) {
            double to_ms = ((double)(w1 - gprof_cal_wall_ns) / (double)(g1 - gprof_cal_gpu)) * 1e-6 / f;
            double cb_ms = (double)raw[GPROF_CB_WALL_NS] * 1e-6 / f;
            double mfx_ms = (double)raw[GPROF_MFX_WALL_NS] * 1e-6 / f;
            double ct = raw[GPROF_COMP_TITLE] * to_ms;
            double cc = raw[GPROF_COMP_CLAMP] * to_ms;
            double cm = raw[GPROF_COMP_MIX] * to_ms;
            double ca = raw[GPROF_COMP_AUX] * to_ms;
            double rv = raw[GPROF_REND_VTX] * to_ms;
            double rf = raw[GPROF_REND_FRAG] * to_ms;
            double rd = raw[GPROF_REND_DEPTH] * to_ms;
            double rc = raw[GPROF_REND_COLOR] * to_ms;
            double bs = raw[GPROF_BLIT_SDEPTH] * to_ms;
            double bo = raw[GPROF_BLIT_OTHER] * to_ms;
            double kr = raw[GPROF_RAYS_KERNELS] * to_ms, br = raw[GPROF_RAYS_BUILDS] * to_ms;
            double enc_sum = ct + cc + cm + ca + rd + rc + bs + bo + kr + br;
            fprintf(stderr,
                    "macbox_metal: gpu_ms/frame (n=%llu): cb=%.2f mfx=%.2f | comp(title=%.2f clamp=%.2f mix=%.2f aux=%.2f) "
                    "| rend(vtx=%.2f frag=%.2f depth=%.2f color=%.2f) | blit(sdepth=%.2f other=%.2f) | enc_sum=%.2f%s%s\n",
                    gstats.frames, cb_ms, mfx_ms, ct, cc, cm, ca, rv, rf, rd, rc, bs, bo, enc_sum,
                    dropped ? " [SAMPLES_CAPPED]" : "", untimed_cbs ? " [UNTIMED_CBS]" : "");
            if (kr + br > 0)
                fprintf(stderr, "macbox_metal: ray structures/frame: kernels=%.2fms builds=%.2fms%s\n",
                        kr, br, st < 3 ? " (MACBOX_METAL_STATS=3 tells kernels from title work)" : "");
            u64 odd[2], inputs = mfx_odd_texels(odd);
            if (inputs)
                fprintf(stderr, "macbox_metal: upscaler input: negative texels %.1f, not finite %.1f a frame over %llu\n",
                        (double)odd[0] / (double)inputs, (double)odd[1] / (double)inputs, inputs);
            // Under `submit_lock`, the only caller.
            static struct gprof_chot csnap[GPROF_CHOT_MAX];
            static struct gprof_rhot rsnap[GPROF_RHOT_MAX];
            u64 cn = 0, rn = 0;
            os_unfair_lock_lock(&gprof_hot_lock);
            cn = gprof_chot_n;
            if (cn > GPROF_CHOT_MAX) cn = GPROF_CHOT_MAX;
            memcpy(csnap, gprof_chot_tab, cn * sizeof(csnap[0]));
            gprof_chot_n = 0;
            rn = gprof_rhot_n;
            if (rn > GPROF_RHOT_MAX) rn = GPROF_RHOT_MAX;
            memcpy(rsnap, gprof_rhot_tab, rn * sizeof(rsnap[0]));
            gprof_rhot_n = 0;
            os_unfair_lock_unlock(&gprof_hot_lock);
            u64 top_c = (st >= 3) ? 24 : 6;
            u64 top_r = (st >= 3) ? 8 : 5;
            double c_total_ms = 0.0;
            for (u64 i = 0; i < cn; i++) c_total_ms += csnap[i].ticks * to_ms;
            // Selection-sort the top compute and render buckets.
            for (u64 i = 0; i < cn && i < top_c; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < cn; j++) if (csnap[j].ticks > csnap[best].ticks) best = j;
                if (best != i) { struct gprof_chot tmp = csnap[i]; csnap[i] = csnap[best]; csnap[best] = tmp; }
            }
            for (u64 i = 0; i < rn && i < top_r; i++) {
                u64 best = i;
                for (u64 j = i + 1; j < rn; j++) if (rsnap[j].ticks > rsnap[best].ticks) best = j;
                if (best != i) { struct gprof_rhot tmp = rsnap[i]; rsnap[i] = rsnap[best]; rsnap[best] = tmp; }
            }
            fprintf(stderr, "macbox_metal: gpu_hot/frame (uniq_c=%llu sum_c=%.2fms drop=%llue/%llud untimed_cb=%llu over=%llu): comp=[",
                    cn, c_total_ms, dropped, dropped_disps, untimed_cbs, hot_over);
            for (u64 i = 0; i < cn && i < top_c; i++) {
                if (i) fprintf(stderr, " ");
                if (csnap[i].cpipe == ~0ull) {
                    fprintf(stderr, "multi:%.2fms(%.1fe/%.1fd)", csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disps / f);
                } else {
                    u64 h = 0; uint32_t dl = 0; uint16_t tx = 0, ty = 0, tz = 0;
                    os_unfair_lock_lock(&gprof_hot_lock);
                    for (u64 m = 0; m < gprof_cmeta_n; m++) {
                        if (gprof_cmeta_tab[m].handle == csnap[i].cpipe) {
                            h = gprof_cmeta_tab[m].hash; dl = gprof_cmeta_tab[m].dxil_len;
                            tx = gprof_cmeta_tab[m].tx; ty = gprof_cmeta_tab[m].ty; tz = gprof_cmeta_tab[m].tz;
                            break;
                        }
                    }
                    os_unfair_lock_unlock(&gprof_hot_lock);
                    fprintf(stderr, "%08llx(%ux%ux%u,%uB):%.2fms(%.1fe/%.1fd)",
                            h & 0xffffffffull, tx, ty, tz, dl, csnap[i].ticks * to_ms, csnap[i].encs / f, csnap[i].disps / f);
                }
            }
            fprintf(stderr, "] rend=[");
            for (u64 i = 0; i < rn && i < top_r; i++) {
                if (i) fprintf(stderr, " ");
                fprintf(stderr, "%ux%u%c:%.2fms(%.1f)",
                        rsnap[i].w, rsnap[i].h, rsnap[i].depth_only ? 'd' : 'c',
                        rsnap[i].ticks * to_ms, rsnap[i].encs / f);
            }
            fprintf(stderr, "]\n");
        }
        gprof_cal_wall_ns = w1;
        gprof_cal_gpu = g1;
    }
    memset(&gstats, 0, sizeof(gstats));
    gstats.last_report_ns = now;
}

#define SAY(field, ...) snprintf(field, sizeof(field), __VA_ARGS__)
#define OBJ(handle) ((__bridge id)(void *)(uintptr_t)(handle))

static u64 hand_out(id object) { return (u64)(uintptr_t)(__bridge_retained void *)object; }

static u64 host_mem_bytes, host_wire_limit_bytes;
static _Atomic u64 wrap_refused_total;
static id<NSObject> app_nap_activity;

// Scoped per-process App Nap suppression (never touches global NSAppSleepDisabled).
// Default ON once a presentation window attaches (disable with MACBOX_NO_APPNAP=0);
// also activates in init() when MACBOX_NO_APPNAP=1 is set explicitly.
static void app_nap_suppress(int from_init)
{
    const char *e = getenv("MACBOX_NO_APPNAP");
    if (e && (strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0 || strcasecmp(e, "false") == 0))
        return;
    if (from_init && (!e || !e[0])) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSActivityOptions opts = NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical;
        app_nap_activity = [[NSProcessInfo processInfo] beginActivityWithOptions:opts
                                                                          reason:@"MacBox Metal GPU rendering"];
        if (app_nap_activity) {
            fprintf(stderr, "macbox_metal: App Nap suppressed for this process "
                    "(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)\n");
        }
    });
}

static void os_health_init(void)
{
    size_t sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &sz, NULL, 0) != 0) host_mem_bytes = 0;
    sz = sizeof(host_wire_limit_bytes);
    if (sysctlbyname("vm.global_user_wire_limit", &host_wire_limit_bytes, &sz, NULL, 0) != 0) host_wire_limit_bytes = 0;

    u64 ws = device ? (u64)device.recommendedMaxWorkingSetSize : 0;
    if (ws > 0 && host_wire_limit_bytes > 0 && host_wire_limit_bytes < ws) {
        fprintf(stderr,
                "macbox_metal: WARNING: vm.global_user_wire_limit is %.1f GiB "
                "(RAM %.1f GiB, Metal working set %.1f GiB) — GPU evictions "
                "may cause submission stalls\n",
                host_wire_limit_bytes / 1073741824.0,
                host_mem_bytes / 1073741824.0,
                ws / 1073741824.0);
    }
    app_nap_suppress(1);
}

// GPU memory and residency summary, reported on GPU errors and refused wraps.
static void say_memory(const char *when)
{
    os_unfair_lock_lock(&residency_lock);
    u64 resident = residency.allocatedSize, count = residency.allocationCount;
    os_unfair_lock_unlock(&residency_lock);
    u64 refused = atomic_load(&wrap_refused_total);
    fprintf(stderr,
            "macbox_metal: memory at %s: device %.1f GiB allocated of %.1f GiB working set"
            " (wire_limit %.1f GiB); residency set %.1f GiB in %llu allocations; refused_wraps=%llu\n",
            when, device.currentAllocatedSize / 1073741824.0, device.recommendedMaxWorkingSetSize / 1073741824.0,
            host_wire_limit_bytes / 1073741824.0, resident / 1073741824.0, count, refused);
}

static void note_churn(id<MTLAllocation> allocation, int removed)
{
    if (!allocation || !stats_enabled()) return;
    int kind;
    if ([allocation conformsToProtocol:@protocol(MTLHeap)]) kind = 3;
    else if ([allocation conformsToProtocol:@protocol(MTLTexture)]) kind = 2;
    else kind = [(id<MTLBuffer>)allocation label] == WRAP_LABEL ? 0 : 1;
    atomic_fetch_add(&churn_n[removed][kind], 1);
    atomic_fetch_add(&churn_b[removed][kind], (u64)allocation.allocatedSize);
}

static void make_resident(id<MTLAllocation> allocation)
{
    note_churn(allocation, 0);
    os_unfair_lock_lock(&residency_lock);
    [residency addAllocation:allocation];
    residency_added = 1;
    os_unfair_lock_unlock(&residency_lock);
}

// Per-CB useResidencySet: avoids queue-attached kernel re-wiring slow modes
// (MACBOX_METAL_PER_CB_RESIDENCY=0 restores queue-attached mode).
static int per_cb_residency = 1;
static inline void attach_residency(id<MTLCommandBuffer> cb)
{
    if (per_cb_residency && residency && cb) {
        [cb useResidencySet:residency];
    }
}

static void mfx_fg_init(void);
static uint64_t ir_compat_flags(void);

// Whether samplers can and must carry their own LOD bias: from Apple 10 on
// the converter's LOD bias flag, 8, is off, so converted shaders do not read
// the bias in a sampler's table entry. Not where MACBOX_METAL_IR_FLAGS sets
// the flag: the bias would count twice.
static int native_lod_bias(void)
{
    if (gpu_family < 1010 || (ir_compat_flags() & 8)) return 0;
    if (@available(macOS 26.0, *)) return [MTLSamplerDescriptor instancesRespondToSelector:@selector(setLodBias:)];
    return 0;
}

// 0: the device, its queue, the completion event and the residency set,
// made once. `completion` and `errors` are PE words this library writes.
struct init_args { u64 abi, ok, completion, errors, gpu_ns, max_buffer, working_set, unified, max_samplers, native_lod_bias; char cache[1024]; char name[64]; char err[128]; };
static NTSTATUS init(void *p)
{
    struct init_args *a = p;
    @autoreleasepool {
        if (a->abi != ABI) {
            SAY(a->err, "the library has ABI %d and the caller %llu: rebuild both", ABI, a->abi);
            a->abi = ABI;
            return 0;
        }
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            queue = [device newCommandQueueWithMaxCommandBufferCount:256];
            event = [device newSharedEvent];
            fence = [device newFence];
            rfence = [device newFence];
            MTLResidencySetDescriptor *rd = [MTLResidencySetDescriptor new];
            rd.label = @"macbox";
            rd.initialCapacity = 4096;
            NSError *e = nil;
            const char *pcbr = getenv("MACBOX_METAL_PER_CB_RESIDENCY");
            if (pcbr && pcbr[0] == '0' && pcbr[1] == '\0') per_cb_residency = 0;
            residency = [device newResidencySetWithDescriptor:rd error:&e];
            if (residency) {
                [residency requestResidency];
                if (!per_cb_residency) {
                    [queue addResidencySet:residency];
                }
            }
            init_cache(a->cache);
            os_health_init();
            mfx_fg_init();
        }
        if (!device || !queue || !event || !fence || !residency) {
            SAY(a->err, "no Metal device, queue, event or residency set");
            return 0;
        }
        completion_word = (_Atomic u64 *)(uintptr_t)a->completion;
        error_word = (_Atomic u64 *)(uintptr_t)a->errors;
        gpu_word = (_Atomic u64 *)(uintptr_t)a->gpu_ns;
        a->max_buffer = device.maxBufferLength;
        a->working_set = device.recommendedMaxWorkingSetSize;
        a->unified = device.hasUnifiedMemory;
        a->max_samplers = device.maxArgumentBufferSamplerCount;
        a->native_lod_bias = (u64)native_lod_bias();
        strncpy(a->name, device.name.UTF8String, sizeof(a->name) - 1);
        a->ok = 1;
    }
    return 0;
}

// 1: nothing; the cost of a call.
static NTSTATUS nop(void *p)
{
    (void)p;
    return 0;
}

// winemac's table for D3DMetal (winemac.drv/d3dmetal.c): its first ten
// entries. client_cocoa_view is at offset 24 of the window data.
struct macdrv_functions {
    void (*init_display_devices)(int);
    void *(*get_win_data)(void *hwnd);
    void (*release_win_data)(void *data);
    void *(*get_cocoa_window)(void *hwnd, int require_on_screen);
    void *(*create_metal_device)(void);
    void (*release_metal_device)(void *device);
    void *(*view_create_metal_view)(void *view, void *device);
    void *(*view_get_metal_layer)(void *metal_view);
    void (*view_release_metal_view)(void *metal_view);
    void (*on_main_thread)(dispatch_block_t block);
};
static struct macdrv_functions *macdrv;
static CAMetalLayer *layer;
static void *metal_view;
static int mfx_fg_enabled;

// The backing scale of the screen the layer's window is on (2 on Retina
// displays). winemac leaves the Metal layer at its default scale of 1, so on
// a 2x display the drawable had half the window's pixels in each direction
// and the system scaled the presented picture up again. On the main thread.
// MACBOX_METAL_RETINA=0 keeps the layer's own scale.
static CGFloat window_scale(void)
{
    static int keep = -1;
    if (keep < 0) {
        const char *v = getenv("MACBOX_METAL_RETINA");
        keep = v && !strcmp(v, "0");
    }
    if (keep) return layer.contentsScale;
    NSView *view = (__bridge NSView *)metal_view;
    NSWindow *window = [view isKindOfClass:[NSView class]] ? view.window : nil;
    CGFloat scale = window ? window.backingScaleFactor : NSScreen.mainScreen.backingScaleFactor;
    return scale >= 1 ? scale : layer.contentsScale;
}

// Set on the main thread when the Metal view's frame, or its window's size,
// scale, screen or full-screen state, changes; the next present refits the
// drawable. winemac moves the client view asynchronously on the main thread
// after the Win32 window rect has already changed, so a refit that only
// follows the rect (every `REFIT` frames, when it moved) can read the old
// bounds, then see no further change and keep the stale drawable.
static _Atomic int layer_dirty;

// Where the layer sits, said when a refit changes the drawable or the view's
// place in its window (at most 32 times a run): for misplaced pictures, such
// as on entering or leaving full screen. On the main thread.
static void say_layer_geometry(CGSize was, CGFloat scale)
{
    static int said;
    static NSRect last_in_window;
    NSView *view = (__bridge NSView *)metal_view;
    if (![view isKindOfClass:[NSView class]] || said >= 32) return;
    NSWindow *window = view.window;
    NSRect in_window = [view convertRect:view.bounds toView:nil];
    if (CGSizeEqualToSize(was, layer.drawableSize) && NSEqualRects(in_window, last_in_window)) return;
    last_in_window = in_window;
    said++;
    NSRect content = window ? [window contentRectForFrameRect:window.frame] : NSZeroRect;
    NSRect screen = window.screen ? window.screen.frame : NSZeroRect;
    fprintf(stderr,
        "macbox_metal: layer refit: drawable %.0fx%.0f (was %.0fx%.0f) scale %.1f; view %.0f,%.0f %.0fx%.0f in window, "
        "superview %.0fx%.0f; window content %.0f,%.0f %.0fx%.0f; screen %.0f,%.0f %.0fx%.0f; full screen %d\n",
        layer.drawableSize.width, layer.drawableSize.height, was.width, was.height, scale,
        in_window.origin.x, in_window.origin.y, in_window.size.width, in_window.size.height,
        view.superview.frame.size.width, view.superview.frame.size.height,
        content.origin.x, content.origin.y, content.size.width, content.size.height,
        screen.origin.x, screen.origin.y, screen.size.width, screen.size.height,
        window ? (int)((window.styleMask & NSWindowStyleMaskFullScreen) != 0) : -1);
}

// Watches the Metal view and its window for changes that need a refit
// (`layer_dirty`). On the main thread, once, after the layer is made.
static void watch_layer(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    if (![view isKindOfClass:[NSView class]]) return;
    NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
    void (^dirty)(NSNotification *) = ^(NSNotification *note) {
        (void)note;
        atomic_store_explicit(&layer_dirty, 1, memory_order_release);
    };
    view.postsFrameChangedNotifications = YES;
    [nc addObserverForName:NSViewFrameDidChangeNotification object:view queue:nil usingBlock:dirty];
    NSWindow *window = view.window;
    if (!window) return;
    for (NSNotificationName name in @[ NSWindowDidResizeNotification, NSWindowDidChangeBackingPropertiesNotification,
                                       NSWindowDidChangeScreenNotification, NSWindowDidEnterFullScreenNotification,
                                       NSWindowDidExitFullScreenNotification ])
        [nc addObserverForName:name object:window queue:nil usingBlock:dirty];
}

// In full screen winemac covers what it takes to lie outside the Win32
// window with an opaque shape layer, a sibling of the client view's layer.
// On a display whose origin is not the desktop's, it reads the Win32 window
// rect in desktop coordinates as the window's own: on a display right of the
// main one, the cover hid all of the picture but its right edge. The picture
// fills the client area, so the Metal view and the views holding it, up to
// the window's content view, are drawn above their sibling layers
// (`MACBOX_METAL_UNCOVER=0` keeps winemac's order). On the main thread.
static void lift_picture(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_UNCOVER");
        on = !(e && strcmp(e, "0") == 0);
    }
    NSView *view = (__bridge NSView *)metal_view;
    if (!on || ![view isKindOfClass:[NSView class]]) return;
    NSView *top = view.window.contentView;
    static int said;
    for (NSView *v = view; v && v != top; v = v.superview) {
        CALayer *l = v.layer;
        if (!l) continue;
        if (l.zPosition < 1) l.zPosition = 1;
        for (CALayer *sibling in l.superlayer.sublayers) {
            if (![sibling isKindOfClass:[CAShapeLayer class]] || !((CAShapeLayer *)sibling).path || said >= 8) continue;
            CGRect b = CGPathGetBoundingBox(((CAShapeLayer *)sibling).path);
            if (CGRectIsEmpty(b)) continue;
            said++;
            fprintf(stderr, "macbox_metal: the picture is drawn above a shape layer of winemac's over %.0f,%.0f %.0fx%.0f\n",
                b.origin.x, b.origin.y, b.size.width, b.size.height);
        }
    }
}

// HDR10 output (`MACBOX_HDR`, `crate::hdr`; off unless the caller asks at
// `make_layer`). The title was told HDR is on: it presents its scene as PQ
// over BT.2020 (colour space 12), often with an sRGB interface plane. While
// the window's display has EDR headroom, the layer shows PQ: RGB10A2
// drawables, the ITU-R BT.2100 PQ colour space, extended range and HDR10
// metadata (the luminance the title was told), so Core Animation maps it to
// the headroom the display has; sRGB planes are drawn at the paper white.
// On a display without headroom (or if the HDR pipelines cannot be made)
// the layer stays as without HDR and PQ planes are tone-mapped to SDR in
// the present pass (`present_hdr_fragment`).
static int hdr_wanted;
static double hdr_min_nits, hdr_max_nits = 1000.0, hdr_paper_white = 203.0;
// The layer is set up for PQ (1) or as without HDR (0); -1: not yet.
static int layer_hdr = -1;
static double layer_headroom = 1.0;
static id<MTLRenderPipelineState> make_hdr_pipeline(MTLPixelFormat format);

// The potential EDR headroom of the layer's display (of the main one
// before the window has one); 1: none. On the main thread.
static double layer_screen_headroom(void)
{
    NSView *view = (__bridge NSView *)metal_view;
    NSScreen *screen = [view isKindOfClass:[NSView class]] ? view.window.screen : nil;
    if (!screen) screen = NSScreen.mainScreen;
    return screen ? screen.maximumPotentialExtendedDynamicRangeColorComponentValue : 1.0;
}

// Sets the layer up for PQ or as without HDR, by its display's headroom,
// when HDR is wanted; said when it changes. On the main thread.
static void apply_layer_mode(void)
{
    if (!hdr_wanted || !layer) return;
    double headroom = layer_screen_headroom();
    int want = headroom > 1.0 && make_hdr_pipeline(MTLPixelFormatRGB10A2Unorm) != nil;
    CGColorSpaceRef pq = want ? CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ) : NULL;
    if (want && !pq) want = 0;
    if (want == layer_hdr) {
        CGColorSpaceRelease(pq);
        layer_headroom = headroom;
        return;
    }
    if (want) {
        layer.pixelFormat = MTLPixelFormatRGB10A2Unorm;
        layer.colorspace = pq;
        layer.wantsExtendedDynamicRangeContent = YES;
        // Normalized PQ content: the scale is taken as 10,000 (CAEDRMetadata.h).
        // With this metadata macOS maps the picture to the display itself. A
        // scale of 100/203 in the shaders, which PQ without metadata needs to
        // show paper white as SDR white, would darken it a second time.
        layer.EDRMetadata = [CAEDRMetadata HDR10MetadataWithMinLuminance:(float)hdr_min_nits
                                                             maxLuminance:(float)hdr_max_nits
                                                       opticalOutputScale:10000.0f];
    } else {
        layer.EDRMetadata = nil;
        layer.wantsExtendedDynamicRangeContent = NO;
        layer.colorspace = NULL;
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    }
    CGColorSpaceRelease(pq);
    if (want)
        fprintf(stderr, "macbox_metal: HDR: the layer presents PQ over BT.2020, HDR10 metadata %.4g-%.4g nits, "
                "sRGB planes at %.0f nits (display EDR headroom %.2f)\n",
                hdr_min_nits, hdr_max_nits, hdr_paper_white, headroom);
    else
        fprintf(stderr, "macbox_metal: HDR: the layer presents SDR and PQ planes are tone-mapped to it "
                "(display EDR headroom %.2f)\n", headroom);
    layer_hdr = want;
    layer_headroom = headroom;
}

// The layer's size in pixels from its bounds and its window's scale, on the
// main thread; set as its drawable size when it differs (the window was
// resized or moved to a screen of another scale).
static CGSize fit_layer(void)
{
    __block CGSize size;
    macdrv->on_main_thread(^{
        if (mfx_fg_enabled && layer.maximumDrawableCount < 3)
            layer.maximumDrawableCount = 3;
        CGSize was = layer.drawableSize;
        CGSize points = layer.bounds.size;
        CGFloat scale = window_scale();
        if (layer.contentsScale != scale) layer.contentsScale = scale;
        CGSize pixels = CGSizeMake(points.width * scale, points.height * scale);
        if (pixels.width >= 1 && pixels.height >= 1 && !CGSizeEqualToSize(pixels, layer.drawableSize))
            layer.drawableSize = pixels;
        size = layer.drawableSize;
        say_layer_geometry(was, scale);
        lift_picture();
        apply_layer_mode();
    });
    return size;
}

// 2: a Metal layer on window `hwnd`'s client area, through winemac. With
// `hdr` (the title was told HDR is on; `min_nits`, `max_nits` and
// `paper_white` as double bits) it presents PQ while its display has EDR
// headroom (`apply_layer_mode`); `hdr_shown` and `headroom` say how it is.
struct layer_args { u64 hwnd, ok, width, height, hdr, min_nits, max_nits, paper_white, hdr_shown, headroom; char err[128]; };
static double double_bits(u64 bits)
{
    double d;
    memcpy(&d, &bits, sizeof d);
    return d;
}
static u64 bits_double(double d)
{
    u64 bits;
    memcpy(&bits, &d, sizeof bits);
    return bits;
}
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (a->hdr && !hdr_wanted) {
            hdr_min_nits = double_bits(a->min_nits);
            hdr_max_nits = double_bits(a->max_nits);
            hdr_paper_white = double_bits(a->paper_white);
            hdr_wanted = 1;
            // The frame interpolator has not been tried with PQ planes.
            if (mfx_fg_enabled) {
                mfx_fg_enabled = 0;
                fprintf(stderr, "macbox_metal: MACBOX_METALFX_FG is off under HDR output (not tried with PQ planes)\n");
            }
        }
        // Made here rather than on the main thread (`apply_layer_mode`).
        if (hdr_wanted) {
            make_hdr_pipeline(MTLPixelFormatRGB10A2Unorm);
            make_hdr_pipeline(MTLPixelFormatBGRA8Unorm);
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                watch_layer();
            });
            app_nap_suppress(0);
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->hdr_shown = layer_hdr > 0;
        a->headroom = bits_double(layer_headroom);
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with MACBOX_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, overlay_pipeline, fps_hud_pipeline;
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
    float color[4];
    uint32_t count0, fps_chars, count1, pad1;
    uint8_t chars[64];
};
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return float4(plane.sample(s, v.uv).rgb, 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    return plane.sample(s, v.uv);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "    float4 color;\n"
    "    uint count0, fps_chars, count1, pad1;\n"
    "    uchar chars[64];\n"
    "};\n"
    "constant uchar kHudGlyphs[26][7] = {\n"
    "    {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},\n" // 0
    "    {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},\n" // 1
    "    {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F},\n" // 2
    "    {0x0E,0x11,0x01,0x06,0x01,0x11,0x0E},\n" // 3
    "    {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},\n" // 4
    "    {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},\n" // 5
    "    {0x0E,0x10,0x1E,0x11,0x11,0x11,0x0E},\n" // 6
    "    {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},\n" // 7
    "    {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},\n" // 8
    "    {0x0E,0x11,0x11,0x0F,0x01,0x01,0x0E},\n" // 9
    "    {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C},\n" // 10: .
    "    {0x00,0x00,0x00,0x00,0x00,0x00,0x00},\n" // 11: space
    "    {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},\n" // 12: F
    "    {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},\n" // 13: P
    "    {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},\n" // 14: S
    "    {0x00,0x00,0x1A,0x15,0x15,0x11,0x11},\n" // 15: m
    "    {0x00,0x00,0x0F,0x10,0x0E,0x01,0x1E},\n" // 16: s
    "    {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},\n" // 17: -
    "    {0x00,0x00,0x00,0x04,0x00,0x00,0x00},\n" // 18: dot sep
    "    {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},\n" // 19: C
    "    {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},\n" // 20: U
    "    {0x18,0x19,0x02,0x04,0x08,0x13,0x03},\n" // 21: %
    "    {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},\n" // 22: R
    "    {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},\n" // 23: A
    "    {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},\n" // 24: M
    "    {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},\n" // 25: G
    "};\n"
    "static inline bool hud_hit(int2 gp, constant FpsHud &h, thread uint &row_out, thread uint &ci_out) {\n"
    "    if (gp.x < 0 || gp.y < 0) return false;\n"
    "    uint row, ry, cnt;\n"
    "    if (gp.y < 7) {\n"
    "        row = 0u; ry = uint(gp.y); cnt = h.count0;\n"
    "    } else if (gp.y >= 10 && gp.y < 17) {\n"
    "        row = 1u; ry = uint(gp.y - 10); cnt = h.count1;\n"
    "    } else {\n"
    "        return false;\n"
    "    }\n"
    "    uint ci = uint(gp.x) / 6u;\n"
    "    uint gx = uint(gp.x) % 6u;\n"
    "    if (ci >= cnt || gx >= 5u) return false;\n"
    "    uchar g = h.chars[row * 32u + ci];\n"
    "    if (g >= 26u) return false;\n"
    "    row_out = row;\n"
    "    ci_out = ci;\n"
    "    return ((kHudGlyphs[g][ry] >> (4u - gx)) & 1u) != 0u;\n"
    "}\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "static inline float4 hud_shade(V v, constant FpsHud &h, thread bool &drop) {\n"
    "    float sc = h.inv_target.z;\n"
    "    float radius = 3.5 * sc;\n"
    "    float2 half_sz = h.rect.zw * 0.5;\n"
    "    float2 q = abs(v.uv - half_sz) - (half_sz - radius);\n"
    "    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;\n"
    "    if (d > 0.5) { drop = true; return float4(0); }\n"
    "    float edge_a = clamp(0.5 - d, 0.0, 1.0);\n"
    "    float border = smoothstep(-1.5, -0.5, d);\n"
    "    float4 bg = mix(float4(0.05, 0.07, 0.10, 0.76), float4(1.0, 1.0, 1.0, 0.24), border);\n"
    "    bg.a *= edge_a;\n"
    "    int2 gp = int2(floor((v.uv - float2(5.0 * sc, 3.0 * sc)) / sc));\n"
    "    uint row = 0, ci = 0;\n"
    "    if (hud_hit(gp, h, row, ci)) {\n"
    "        float3 fg = (row == 0u) ? ((ci < h.fps_chars) ? h.color.rgb : float3(0.86, 0.90, 0.94)) : float3(0.76, 0.84, 0.92);\n"
    "        return float4(fg, 0.98 * edge_a);\n"
    "    }\n"
    "    uint srow = 0, sci = 0;\n"
    "    if (hud_hit(gp - int2(1, 1), h, srow, sci)) {\n"
    "        return float4(0.0, 0.0, 0.0, 0.85 * edge_a);\n"
    "    }\n"
    "    return bg;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    bool drop = false;\n"
    "    float4 c = hud_shade(v, h, drop);\n"
    "    if (drop) discard_fragment();\n"
    "    return c;\n"
    "}\n";

// HDR output (`apply_layer_mode`), compiled after PRESENT_SOURCE. The planes
// are drawn in one pass, an sRGB overlay mixed over the base by its alpha
// in sRGB's encoding relative to the paper white, as without HDR (values
// past white go on along the curve), a PQ one in linear light: into a PQ
// target as nits over BT.2020 (a PQ base with no
// overlay as it is; sRGB planes at the paper white), or into an SDR target
// with a PQ plane converted to BT.709 relative to the paper white and its
// highlights rolled off past 0.75 towards 1 (the same curve for every
// title). `HdrPresent.flags`: 1 the base is PQ, 2 an overlay is drawn, 4 the
// overlay is PQ, 8 the base samples as linear (an sRGB format), 16 so does
// the overlay, 32 the target is PQ, 64 an sRGB overlay is mixed in linear
// light too (`MACBOX_HDR_INTERFACE_BLEND=linear`). The FPS HUD is drawn into a PQ target
// at the paper white (`FpsHud.inv_target.w`).
static NSString *const PRESENT_HDR_SOURCE = @
    "struct HdrPresent { uint flags; float paper_white; float pad0; float pad1; };\n"
    "constant float3x3 k709_to_2020 = float3x3(float3(0.6274039, 0.0690973, 0.0163914),\n"
    "    float3(0.3292830, 0.9195404, 0.0880133), float3(0.0433131, 0.0113623, 0.8955953));\n"
    "constant float3x3 k2020_to_709 = float3x3(float3(1.6604910, -0.1245505, -0.0181508),\n"
    "    float3(-0.5876411, 1.1328999, -0.1005789), float3(-0.0728499, -0.0083494, 1.1187297));\n"
    "static float3 srgb_to_linear(float3 c) {\n"
    "    c = saturate(c);\n"
    "    return select(powr((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);\n"
    "}\n"
    "static float3 linear_to_srgb(float3 c) {\n"
    "    c = saturate(c);\n"
    "    return select(1.055 * powr(c, 1.0 / 2.4) - 0.055, c * 12.92, c <= 0.0031308);\n"
    "}\n"
    // The same curves past 0..1: the sign kept, nothing cut above 1.
    "static float3 extended_to_srgb(float3 c) {\n"
    "    float3 a = abs(c);\n"
    "    return sign(c) * select(1.055 * powr(a, 1.0 / 2.4) - 0.055, a * 12.92, a <= 0.0031308);\n"
    "}\n"
    "static float3 extended_from_srgb(float3 c) {\n"
    "    float3 a = abs(c);\n"
    "    return sign(c) * select(powr((a + 0.055) / 1.055, 2.4), a / 12.92, a <= 0.04045);\n"
    "}\n"
    "static float3 pq_to_nits(float3 e) {\n"
    "    float3 p = powr(saturate(e), 1.0 / 78.84375);\n"
    "    return 10000.0 * powr(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);\n"
    "}\n"
    "static float3 nits_to_pq(float3 n) {\n"
    "    float3 y = powr(saturate(n / 10000.0), 0.1593017578125);\n"
    "    return powr((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);\n"
    "}\n"
    "static float3 hdr_nits(float3 c, bool pq, bool lin, float paper) {\n"
    "    if (pq) return pq_to_nits(c);\n"
    "    return (k709_to_2020 * (lin ? saturate(c) : srgb_to_linear(c))) * paper;\n"
    "}\n"
    "static float3 sdr_linear(float3 c, bool pq, bool lin, float paper) {\n"
    "    if (!pq) return lin ? saturate(c) : srgb_to_linear(c);\n"
    "    float3 l = max(k2020_to_709 * (pq_to_nits(c) / paper), 0.0);\n"
    "    float m = max(max(l.r, l.g), l.b);\n"
    "    const float knee = 0.75;\n"
    "    if (m > knee) l *= (knee + (1.0 - knee) * (1.0 - exp(-(m - knee) / (1.0 - knee)))) / m;\n"
    "    return l;\n"
    "}\n"
    "fragment float4 present_hdr_fragment(V v [[stage_in]], texture2d<float> base [[texture(0)]],\n"
    "                                     texture2d<float> overlay [[texture(1)]], constant HdrPresent &u [[buffer(0)]]) {\n"
    "    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);\n"
    "    float3 b = base.sample(s, v.uv).rgb;\n"
    "    bool base_pq = (u.flags & 1u) != 0u, base_lin = (u.flags & 8u) != 0u;\n"
    "    bool over = (u.flags & 2u) != 0u, over_pq = (u.flags & 4u) != 0u, over_lin = (u.flags & 16u) != 0u;\n"
    "    float4 o = over ? overlay.sample(s, v.uv) : float4(0);\n"
    "    float a = saturate(o.a);\n"
    "    over = a > 0.0;\n"
    "    bool encoded = over && !over_pq && (u.flags & 64u) == 0u;\n"
    "    float3 ui = over_lin ? linear_to_srgb(o.rgb) : saturate(o.rgb);\n"
    "    if ((u.flags & 32u) != 0u) {\n"
    "        if (base_pq && !over) return float4(b, 1);\n"
    "        float3 n = hdr_nits(b, base_pq, base_lin, u.paper_white);\n"
    "        if (encoded) {\n"
    "            float3 g = mix(extended_to_srgb(k2020_to_709 * (n / u.paper_white)), ui, a);\n"
    "            n = max(k709_to_2020 * extended_from_srgb(g), 0.0) * u.paper_white;\n"
    "        } else if (over) n = mix(n, hdr_nits(o.rgb, over_pq, over_lin, u.paper_white), a);\n"
    "        return float4(nits_to_pq(n), 1);\n"
    "    }\n"
    "    float3 l = sdr_linear(b, base_pq, base_lin, u.paper_white);\n"
    "    if (encoded) return float4(mix(linear_to_srgb(l), ui, a), 1);\n"
    "    if (over) l = mix(l, sdr_linear(o.rgb, over_pq, over_lin, u.paper_white), a);\n"
    "    return float4(linear_to_srgb(l), 1);\n"
    "}\n"
    "fragment float4 fps_hud_pq_fragment(V v [[stage_in]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    bool drop = false;\n"
    "    float4 c = hud_shade(v, h, drop);\n"
    "    if (drop) discard_fragment();\n"
    "    return float4(nits_to_pq((k709_to_2020 * srgb_to_linear(c.rgb)) * h.inv_target.w), c.a);\n"
    "}\n";

static int fps_overlay_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_FPS_OVERLAY");
        on = (!e || strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int present_stretch_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_STRETCH");
        on = (e && strcmp(e, "1") == 0) ? 1 : 0;
    }
    return on;
}

static uint8_t hud_char_code(char ch)
{
    if (ch >= '0' && ch <= '9') return (uint8_t)(ch - '0');
    switch (ch) {
    case '.': return 10;
    case ' ': return 11;
    case 'F': return 12;
    case 'P': return 13;
    case 'S': return 14;
    case 'm': return 15;
    case 's': return 16;
    case '-': return 17;
    case '|': return 18;
    case 'C': return 19;
    case 'U': return 20;
    case '%': return 21;
    case 'R': return 22;
    case 'A': return 23;
    case 'M': return 24;
    case 'G': return 25;
    default:  return 11;
    }
}

static void fill_fps_hud(struct fps_hud_uniform *hud, float target_w, float target_h, int presented_frames, int fg_active)
{
    static u64 ts[128];
    static uint8_t fw[128];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_ms = -1.0;
    static int disp_fg = 0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static u64 last_update = 0, last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    if (presented_frames > 0) {
        ts[head] = now;
        fw[head] = (uint8_t)presented_frames;
        head = (head + 1) & 127;
        if (count < 128) count++;
        disp_fg = fg_active ? 1 : 0;

        if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
            // Walk back up to ~500 ms (at least 2 samples) and sum presented frames
            // after `oldest` so MetalFX FG interpolated frames are counted accurately.
            int samples = 1;
            int oldest_idx = (head - 1) & 127;
            u64 oldest = ts[oldest_idx];
            u64 sum_frames = fw[oldest_idx];
            for (int i = 1; i < count; i++) {
                int idx = (head - 1 - i) & 127;
                u64 t = ts[idx];
                if (now - t > 500000000ull && samples >= 2) break;
                oldest = t;
                oldest_idx = idx;
                sum_frames += fw[idx];
                samples++;
            }
            u64 total_frames = sum_frames - fw[oldest_idx];
            if (samples >= 2 && now > oldest && total_frames > 0) {
                double dt = (double)(now - oldest) * 1e-9;
                disp_fps = (double)total_frames / dt;
                disp_ms = (disp_fps > 0.01) ? (1000.0 / disp_fps) : 999.9;
                last_update = now;
            }
        }
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
    }

    char row0[32], row1[32];
    int fps_len = 8;
    if (disp_fps >= 0.0) {
        double f = disp_fps > 999.9 ? 999.9 : disp_fps;
        double m = disp_ms > 999.9 ? 999.9 : disp_ms;
        fps_len = snprintf(row0, sizeof(row0), "%4.1f FPS", f);
        if (fps_len < 0) fps_len = 8;
        if (fps_len > 12) fps_len = 12;
        snprintf(row0 + fps_len, sizeof(row0) - (size_t)fps_len, "%s | %4.1f ms", disp_fg ? " FG" : "", m);
    } else {
        snprintf(row0, sizeof(row0), "--.- FPS | --.- ms");
    }
    if (disp_cpu >= 0.0 && disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU %3.0f%% | RAM %4.1fG", disp_cpu, r);
    } else if (disp_ram_gb >= 0.0) {
        double r = disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb;
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM %4.1fG", r);
    } else {
        snprintf(row1, sizeof(row1), "CPU  --%% | RAM --.-G");
    }

    memset(hud, 0, sizeof(*hud));
    uint32_t len0 = (uint32_t)strlen(row0);
    uint32_t len1 = (uint32_t)strlen(row1);
    if (len0 > 32) len0 = 32;
    if (len1 > 32) len1 = 32;
    for (uint32_t i = 0; i < len0; i++) hud->chars[i] = hud_char_code(row0[i]);
    for (uint32_t i = 0; i < len1; i++) hud->chars[32u + i] = hud_char_code(row1[i]);
    hud->count0 = len0;
    hud->fps_chars = (uint32_t)fps_len;
    hud->count1 = len1;

    uint32_t max_len = len0 > len1 ? len0 : len1;
    float sc = (target_h >= 1200.0f) ? 4.0f : ((target_h >= 800.0f) ? 3.0f : 2.0f);
    float box_w = ((float)(max_len * 6u - 1u) + 10.0f) * sc;
    float box_h = (17.0f + 6.0f) * sc;
    float margin = 6.0f * sc;
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = box_w;
    hud->rect[3] = box_h;
    hud->inv_target[0] = target_w > 0.0f ? (1.0f / target_w) : 0.0f;
    hud->inv_target[1] = target_h > 0.0f ? (1.0f / target_h) : 0.0f;
    hud->inv_target[2] = sc;
    hud->inv_target[3] = 0.0f;

    if (disp_fps < 0.0 || disp_fps >= 28.0) {
        hud->color[0] = 0.35f; hud->color[1] = 0.96f; hud->color[2] = 0.55f; hud->color[3] = 1.0f;
    } else if (disp_fps >= 20.0) {
        hud->color[0] = 1.00f; hud->color[1] = 0.82f; hud->color[2] = 0.25f; hud->color[3] = 1.0f;
    } else {
        hud->color[0] = 1.00f; hud->color[1] = 0.38f; hud->color[2] = 0.35f; hud->color[3] = 1.0f;
    }
}

static id<MTLRenderPipelineState> make_present_pipeline(void)
{
    if (present_pipeline) return present_pipeline;
    NSError *e = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "macbox_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return present_pipeline;
}

// The HDR present pipeline (`PRESENT_HDR_SOURCE`) for a target of `format`:
// BGRA8 (SDR, PQ planes tone-mapped) or RGB10A2 (PQ, with the FPS HUD's PQ
// pipeline). nil when it cannot be made (said once).
static id<MTLRenderPipelineState> hdr_pipelines[2], hdr_hud_pipeline;
static int hdr_pipeline_failed[2];
static id<MTLLibrary> hdr_library;
static id<MTLRenderPipelineState> make_hdr_pipeline(MTLPixelFormat format)
{
    int pq = format == MTLPixelFormatRGB10A2Unorm;
    if (!pq && format != MTLPixelFormatBGRA8Unorm) return nil;
    if (hdr_pipelines[pq] || hdr_pipeline_failed[pq] || !device) return hdr_pipelines[pq];
    NSError *e = nil;
    if (!hdr_library) {
        MTLCompileOptions *o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        hdr_library = [device newLibraryWithSource:[PRESENT_SOURCE stringByAppendingString:PRESENT_HDR_SOURCE]
                                           options:o error:&e];
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [hdr_library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [hdr_library newFunctionWithName:@"present_hdr_fragment"];
    d.colorAttachments[0].pixelFormat = format;
    id<MTLRenderPipelineState> made = hdr_library ? [device newRenderPipelineStateWithDescriptor:d error:&e] : nil;
    if (made && pq) {
        d.vertexFunction = [hdr_library newFunctionWithName:@"fps_hud_vertex"];
        d.fragmentFunction = [hdr_library newFunctionWithName:@"fps_hud_pq_fragment"];
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
        hdr_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
        if (!hdr_hud_pipeline) made = nil;
    }
    if (!made) {
        hdr_pipeline_failed[pq] = 1;
        fprintf(stderr, "macbox_metal: HDR present pipeline (%s) failed: %s\n", pq ? "PQ" : "SDR",
                e.localizedDescription.UTF8String ?: "?");
    }
    hdr_pipelines[pq] = made;
    return made;
}

// `present_args.flags` (`bridge::PLANE_*`): the shown plane is PQ over
// BT.2020, and so is the overlay; an sRGB overlay is mixed in linear light.
#define PLANE_BASE_PQ 1u
#define PLANE_OVERLAY_PQ 2u
#define PLANE_LINEAR_BLEND 4u
struct hdr_present_uniform { uint32_t flags; float paper_white, pad0, pad1; };

static int srgb_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatRGBA8Unorm_sRGB || f == MTLPixelFormatBGRA8Unorm_sRGB;
}

// Draws plane `src`, and `overlay` over it by its alpha, into a pass whose
// target has format `format`: as without HDR, unless HDR is wanted (`hdr`)
// and the target is PQ or a plane is (`flags`); then through
// `present_hdr_fragment` with sRGB planes at `paper` nits. 0: no pipeline.
static int draw_planes(id<MTLRenderCommandEncoder> encoder, MTLPixelFormat format, id<MTLTexture> src,
                       id<MTLTexture> overlay, u64 flags, int hdr, double paper)
{
    int out_pq = format == MTLPixelFormatRGB10A2Unorm;
    if (hdr && (out_pq || (flags & (PLANE_BASE_PQ | PLANE_OVERLAY_PQ)))) {
        id<MTLRenderPipelineState> pipeline = make_hdr_pipeline(format);
        if (!pipeline) return 0;
        struct hdr_present_uniform u = { 0, (float)paper, 0, 0 };
        if (flags & PLANE_BASE_PQ) u.flags |= 1;
        else if (srgb_format(src.pixelFormat)) u.flags |= 8;
        if (overlay) {
            u.flags |= 2;
            if (flags & PLANE_OVERLAY_PQ) u.flags |= 4;
            else if (srgb_format(overlay.pixelFormat)) u.flags |= 16;
        }
        if (out_pq) u.flags |= 32;
        if (flags & PLANE_LINEAR_BLEND) u.flags |= 64;
        [encoder setRenderPipelineState:pipeline];
        [encoder setFragmentTexture:src atIndex:0];
        [encoder setFragmentTexture:overlay atIndex:1];
        [encoder setFragmentBytes:&u length:sizeof u atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        return 1;
    }
    id<MTLRenderPipelineState> pipeline = make_present_pipeline();
    if (!pipeline) return 0;
    [encoder setRenderPipelineState:pipeline];
    [encoder setFragmentTexture:src atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (overlay && overlay_pipeline) {
        [encoder setRenderPipelineState:overlay_pipeline];
        [encoder setFragmentTexture:overlay atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    return 1;
}

// An sRGB colour as PQ over BT.2020 at `paper` nits (`present_hdr_fragment`'s
// rule), for clears into a PQ target.
static MTLClearColor pq_clear_color(double r, double g, double b, double paper)
{
    static const double m[3][3] = {
        { 0.6274039, 0.3292830, 0.0433131 },
        { 0.0690973, 0.9195404, 0.0113623 },
        { 0.0163914, 0.0880133, 0.8955953 },
    };
    double c[3] = { r, g, b }, l[3], out[3];
    for (int i = 0; i < 3; i++) {
        double v = fmin(fmax(c[i], 0.0), 1.0);
        l[i] = v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4);
    }
    for (int i = 0; i < 3; i++) {
        double n = (m[i][0] * l[0] + m[i][1] * l[1] + m[i][2] * l[2]) * paper / 10000.0;
        double y = pow(fmin(fmax(n, 0.0), 1.0), 0.1593017578125);
        out[i] = pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
    }
    return MTLClearColorMake(out[0], out[1], out[2], 1.0);
}

// MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 26+).
// Live presentation FG (`MACBOX_METALFX_FG=1`) consumes the exact depth and
// motion-vector snapshots captured by `K_TEMPORAL_UPSCALE`, generates an
// intermediate frame with `MTLFXFrameInterpolator`, composites the crisp UI
// overlay onto both frames independently, and paces the real frame via
// non-blocking `presentDrawable:afterMinimumDuration:`.
static int mfx_fg_ok;
static int mfx_fg_mtl4_ok;
static int fg_mv_scale_custom;
static float fg_mv_sx = 1.0f, fg_mv_sy = 1.0f;

#if MACBOX_HAVE_MFX_FG
struct mfx_fg_entry {
    int used;
    int failed;
    u64 color_fmt, depth_fmt, motion_fmt, ui_fmt, output_fmt;
    u64 in_w, in_h, out_w, out_h;
    u64 last_use;
    __strong id interp; // id<MTLFXFrameInterpolator> on macOS 26+
};
#define MFX_FG_CACHE_CAP 4
static struct mfx_fg_entry mfx_fg_cache[MFX_FG_CACHE_CAP];
static u64 mfx_fg_use_clock;
#endif

// Guarded by `submit_lock`; `fg_snap_valid` and `fg_prev_ready` are atomic for
// lock-free pre-checks before `[layer nextDrawable]`.
static _Atomic int fg_snap_valid;
static _Atomic int fg_prev_ready;
static id<MTLTexture> fg_depth_r32f;
static u64 fg_depth_w, fg_depth_h, fg_depth_fmt, fg_depth_usage;
static id<MTLTexture> fg_motion_snap;
static u64 fg_mv_w, fg_mv_h, fg_mv_fmt, fg_mv_usage;
static id<MTLTexture> fg_prev_color;
static u64 fg_prev_w, fg_prev_h, fg_prev_fmt, fg_prev_usage;
static id<MTLTexture> fg_curr_color;
static u64 fg_curr_w, fg_curr_h, fg_curr_fmt, fg_curr_usage;
static id<MTLTexture> fg_interp_out;
static u64 fg_out_w, fg_out_h, fg_out_fmt, fg_out_usage;
static NSUInteger fg_snap_w, fg_snap_h;
// The part of the snapshot this frame rendered to, from its top left corner.
static NSUInteger fg_snap_cw, fg_snap_ch;
static float fg_snap_mv_sx = 1.0f, fg_snap_mv_sy = 1.0f;
static int fg_snap_depth_rev = 1;
static int fg_snap_reset = 0;
static u64 fg_prev_time_ns;
static double fg_ema_dt = 1.0 / 30.0;
static int fg_need_reset = 1;
static u64 fg_interp_count;
static id<MTLComputePipelineState> fg_depth_pso;
static int fg_depth_pso_failed;

// Whether a frame interpolator takes a part of its input textures
// (`contentWidth`, macOS 27). An interpolator is made for one input size, so
// cutting the snapshot to the rendered part instead would make another one,
// with the submit lock held, at every step of a title's dynamic resolution:
// where this is missing the snapshot stays whole, as before.
static int mfx_fg_content_ok(void)
{
#if MACBOX_HAVE_MFX_FG_CONTENT
    if (@available(macOS 27.0, *)) return 1;
#endif
    return 0;
}

// Why frame generation, switched on, makes no frame: each reason is told
// once. Under `submit_lock`.
enum { FG_IDLE_MISSING, FG_IDLE_SIZES, FG_IDLE_SMALL, FG_IDLE_FORMAT, FG_IDLE_TEXTURES, FG_IDLE_USAGE, FG_IDLE_NO_UPSCALE };
// Frames presented before the last is told, about 30 s at 60 fps: menus and
// loading screens run no upscaler either.
enum { FG_IDLE_FRAMES = 1800 };
static int fg_upscales_seen;
static u64 fg_presents;

static void fg_idle(int reason, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void fg_idle(int reason, const char *fmt, ...)
{
    static unsigned said;
    if (said & (1u << reason)) return;
    said |= 1u << reason;
    char why[256];
    va_list args;
    va_start(args, fmt);
    vsnprintf(why, sizeof(why), fmt, args);
    va_end(args);
    fprintf(stderr, "macbox_metal: frame generation idle: %s\n", why);
}

static int mfx_is_depth_format(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float
        || f == MTLPixelFormatDepth32Float_Stencil8
        || f == MTLPixelFormatDepth16Unorm
        || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

static void mfx_fg_init(void)
{
#if MACBOX_HAVE_MFX_FG
    if (@available(macOS 26.0, *)) {
        if ([MTLFXFrameInterpolatorDescriptor class]) {
            mfx_fg_ok = [MTLFXFrameInterpolatorDescriptor supportsDevice:device] ? 1 : 0;
            mfx_fg_mtl4_ok = [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:device] ? 1 : 0;
        }
    }
#endif
    const char *fg = getenv("MACBOX_METALFX_FG");
    if (fg && fg[0] && strcmp(fg, "0") != 0 && strcasecmp(fg, "false") != 0 && strcasecmp(fg, "off") != 0) {
        if (mfx_fg_ok) {
            mfx_fg_enabled = 1;
            const char *mvs = getenv("MACBOX_METALFX_FG_MV_SCALE");
            if (mvs && mvs[0]) {
                float sx = 0.0f, sy = 0.0f;
                if (sscanf(mvs, "%f,%f", &sx, &sy) == 2) {
                    fg_mv_scale_custom = 1;
                    fg_mv_sx = sx;
                    fg_mv_sy = sy;
                }
            }
            fprintf(stderr, "macbox_metal: MetalFX Frame Interpolation enabled (fg=1, metal4fx=%d, mv_scale=%s)\n",
                    mfx_fg_mtl4_ok, fg_mv_scale_custom ? mvs : "temporal-input-px");
        } else {
            fprintf(stderr, "macbox_metal: MACBOX_METALFX_FG=1 requested but MTLFXFrameInterpolator is unavailable on this OS/GPU; falling back\n");
        }
    }
}

static id<MTLComputePipelineState> mfx_depth_r32f_pipeline(void)
{
    if (fg_depth_pso || fg_depth_pso_failed || !device) return fg_depth_pso;
    static NSString *const src =
        @"#include <metal_stdlib>\n"
        @"using namespace metal;\n"
        @"kernel void depth_to_r32f(\n"
        @"    depth2d<float, access::read> src [[texture(0)]],\n"
        @"    texture2d<float, access::write> dst [[texture(1)]],\n"
        @"    uint2 gid [[thread_position_in_grid]])\n"
        @"{\n"
        @"    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;\n"
        @"    dst.write(float4(src.read(gid), 0.0f, 0.0f, 1.0f), gid);\n"
        @"}\n";
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"depth_to_r32f"] : nil;
    fg_depth_pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!fg_depth_pso) {
        fg_depth_pso_failed = 1;
        fprintf(stderr, "macbox_metal: depth_to_r32f pipeline failed: %s\n",
                err.localizedDescription.UTF8String ?: "?");
    }
    return fg_depth_pso;
}

static id<MTLTexture> mfx_ensure_private_tex(
    __strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
    NSUInteger w, NSUInteger h, MTLPixelFormat fmt, MTLTextureUsage usage,
    NSMutableArray *cb_retain)
{
    if (*slot && *sw == (u64)w && *sh == (u64)h && *sfmt == (u64)fmt
        && ((*susage & (u64)usage) == (u64)usage)) {
        return *slot;
    }
    if (*slot) {
        if (cb_retain) [cb_retain addObject:*slot];
        note_churn(*slot, 1);
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:*slot];
        residency_removed++;
        os_unfair_lock_unlock(&residency_lock);
        *slot = nil;
    }
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    td.usage = usage;
    id<MTLTexture> t = [device newTextureWithDescriptor:td];
    if (!t) return nil;
    make_resident(t);
    *slot = t;
    *sw = (u64)w;
    *sh = (u64)h;
    *sfmt = (u64)fmt;
    *susage = (u64)usage;
    return t;
}

#if MACBOX_HAVE_MFX_FG
API_AVAILABLE(macos(26.0))
static id<MTLFXFrameInterpolator> mfx_get_frame_interpolator(
    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, MTLPixelFormat motion_fmt,
    MTLPixelFormat ui_fmt, MTLPixelFormat output_fmt,
    NSUInteger in_w, NSUInteger in_h, NSUInteger out_w, NSUInteger out_h)
{
    if (!mfx_fg_ok || !in_w || !in_h || !out_w || !out_h) return nil;
    int victim = 0;
    u64 oldest = ~0ull;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) {
        struct mfx_fg_entry *e = &mfx_fg_cache[i];
        if (e->used && e->color_fmt == (u64)color_fmt && e->depth_fmt == (u64)depth_fmt
            && e->motion_fmt == (u64)motion_fmt && e->ui_fmt == (u64)ui_fmt
            && e->output_fmt == (u64)output_fmt
            && e->in_w == (u64)in_w && e->in_h == (u64)in_h
            && e->out_w == (u64)out_w && e->out_h == (u64)out_h) {
            e->last_use = ++mfx_fg_use_clock;
            return e->failed ? nil : (id<MTLFXFrameInterpolator>)e->interp;
        }
        if (!e->used) { victim = i; oldest = 0; }
        else if (e->last_use < oldest) { oldest = e->last_use; victim = i; }
    }
    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = color_fmt;
    d.outputTextureFormat = output_fmt;
    d.depthTextureFormat = depth_fmt;
    d.motionTextureFormat = motion_fmt;
    if (ui_fmt != MTLPixelFormatInvalid) d.uiTextureFormat = ui_fmt;
    d.inputWidth = in_w;
    d.inputHeight = in_h;
    d.outputWidth = out_w;
    d.outputHeight = out_h;
    id<MTLFXFrameInterpolator> fg = [d newFrameInterpolatorWithDevice:device];
    struct mfx_fg_entry *slot = &mfx_fg_cache[victim];
    slot->used = 1;
    slot->failed = (fg == nil) ? 1 : 0;
    slot->color_fmt = (u64)color_fmt;
    slot->depth_fmt = (u64)depth_fmt;
    slot->motion_fmt = (u64)motion_fmt;
    slot->ui_fmt = (u64)ui_fmt;
    slot->output_fmt = (u64)output_fmt;
    slot->in_w = (u64)in_w;
    slot->in_h = (u64)in_h;
    slot->out_w = (u64)out_w;
    slot->out_h = (u64)out_h;
    slot->last_use = ++mfx_fg_use_clock;
    slot->interp = fg;
    if (!fg) {
        static _Atomic u64 fg_fail;
        if (atomic_fetch_add(&fg_fail, 1) < 4)
            fprintf(stderr, "macbox_metal: MTLFXFrameInterpolator creation failed (%lux%lu c=%lu d=%lu mv=%lu ui=%lu -> %lux%lu o=%lu)\n",
                    (unsigned long)in_w, (unsigned long)in_h, (unsigned long)color_fmt,
                    (unsigned long)depth_fmt, (unsigned long)motion_fmt, (unsigned long)ui_fmt,
                    (unsigned long)out_w, (unsigned long)out_h, (unsigned long)output_fmt);
        return nil;
    }
    return fg;
}
#endif

static void present_fit_rect(
    id<MTLTexture> src, id<MTLTexture> target,
    MTLViewport *vp, MTLScissorRect *sc, int *letterboxed)
{
    *vp = (MTLViewport){ 0.0, 0.0, (double)target.width, (double)target.height, 0.0, 1.0 };
    *sc = (MTLScissorRect){ 0, 0, target.width, target.height };
    *letterboxed = 0;
    if (src && !present_stretch_enabled()
        && src.width > 0 && src.height > 0 && target.width > 0 && target.height > 0) {
        double sw = (double)src.width, sh = (double)src.height;
        double tw = (double)target.width, th = (double)target.height;
        double scale = fmin(tw / sw, th / sh);
        double vw = floor(sw * scale + 0.5);
        double vh = floor(sh * scale + 0.5);
        if (vw < 1.0) vw = 1.0;
        if (vh < 1.0) vh = 1.0;
        if (vw > tw) vw = tw;
        if (vh > th) vh = th;
        if (fabs(vw - tw) > 1.5 || fabs(vh - th) > 1.5) {
            vp->originX = floor((tw - vw) * 0.5);
            vp->originY = floor((th - vh) * 0.5);
            vp->width = vw;
            vp->height = vh;
            sc->x = (NSUInteger)vp->originX;
            sc->y = (NSUInteger)vp->originY;
            sc->width = (NSUInteger)vp->width;
            sc->height = (NSUInteger)vp->height;
            *letterboxed = 1;
        }
    }
}

// 3: presents frame `frame`: texture `texture` scaled to the drawable, or a
// clear to a colour that moves with the frame number when it is 0. The
// present is committed behind everything submitted before it. `cpu_ns` is
// the time in this call, `waited_ns` the part of it spent waiting for a
// drawable. The drawable size follows the window when `refit` is set (the
// Win32 window rect moved) or the view or its window changed (`layer_dirty`).
// `flags`: `PLANE_BASE_PQ`, `PLANE_OVERLAY_PQ` (set only under HDR output).
struct present_args { u64 frame, refit, texture, overlay, flags, ok, width, height, cpu_ns, waited_ns; };
static NTSTATUS present(void *p)
{
    struct present_args *a = p;
    @autoreleasepool {
        if (!layer) return 0;
        u64 start = now_ns();
        int dirty = atomic_exchange_explicit(&layer_dirty, 0, memory_order_acq_rel);
        if (a->refit || dirty) fit_layer();
        u64 asked = now_ns();
        int want_fg = (mfx_fg_enabled && mfx_fg_ok && a->texture
                       && atomic_load_explicit(&fg_snap_valid, memory_order_acquire)
                       && atomic_load_explicit(&fg_prev_ready, memory_order_acquire));
        id<CAMetalDrawable> drawable_interp = want_fg ? [layer nextDrawable] : nil;
        id<CAMetalDrawable> drawable = [layer nextDrawable];
        a->waited_ns = now_ns() - asked;
        // No second drawable: the one meant for the made frame shows the
        // title's frame, which is then the start of a new history.
        if (!drawable && drawable_interp) {
            drawable = drawable_interp;
            drawable_interp = nil;
        }
        if (!drawable) {
            a->cpu_ns = now_ns() - start;
            return 0;
        }
        id<MTLTexture> target = drawable.texture;
        id<MTLTexture> src = a->texture ? OBJ(a->texture) : nil;
        MTLViewport vp;
        MTLScissorRect sc;
        int letterboxed = 0;
        present_fit_rect(src, target, &vp, &sc, &letterboxed);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderPipelineState> pipeline = src ? make_present_pipeline() : nil;
        if (!pipeline && fps_overlay_enabled()) make_present_pipeline();
        if (pipeline) {
            if (letterboxed) {
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            } else {
                pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            }
        } else {
            double f = (double)(a->frame % 240) / 240.0;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, 1.0);
            if (hdr_wanted && target.pixelFormat == MTLPixelFormatRGB10A2Unorm)
                pass.colorAttachments[0].clearColor = pq_clear_color(0.1 + 0.5 * f, 0.25, 0.6 - 0.5 * f, hdr_paper_white);
        }
        // Encoded and committed under the submit lock: Metal orders a fence's
        // waits and updates as they are encoded, so a command buffer must
        // be committed in the order its fence waits were encoded, or one
        // waits for an update committed after it and the queue stalls.
        pthread_mutex_lock(&submit_lock);
        id<MTLTexture> present_src = src;
        int fg_seeded_this_frame = 0;
        int fg_paced_real = 0;
        double fg_pace_dt = 0.0;
        id<MTLTexture> fg_seed_dst = nil;
        if (__builtin_expect(mfx_fg_enabled && mfx_fg_ok, 0)) {
            if (!fg_upscales_seen && ++fg_presents == FG_IDLE_FRAMES)
                fg_idle(FG_IDLE_NO_UPSCALE, "%d frames shown and the title has run no temporal upscale yet, whose depth and motion it needs", FG_IDLE_FRAMES);
            int has_snap = atomic_exchange_explicit(&fg_snap_valid, 0, memory_order_acq_rel);
            NSUInteger snap_w = fg_snap_w, snap_h = fg_snap_h;
            NSUInteger snap_cw = fg_snap_cw, snap_ch = fg_snap_ch;
            fg_snap_w = 0;
            fg_snap_h = 0;
            fg_snap_cw = 0;
            fg_snap_ch = 0;
            if (has_snap && src && pipeline && fg_depth_r32f && fg_motion_snap) {
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    NSUInteger in_w = snap_w, in_h = snap_h;
                    NSUInteger out_w = src.width, out_h = src.height;
                    id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                        src.pixelFormat, MTLPixelFormatR32Float, fg_motion_snap.pixelFormat,
                        MTLPixelFormatInvalid, src.pixelFormat,
                        in_w, in_h, out_w, out_h);
                    if (fg
                        && (fg_depth_r32f.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                        && (fg_motion_snap.usage & fg.motionTextureUsage) == fg.motionTextureUsage) {
                        MTLTextureUsage col_u = MTLTextureUsageShaderRead | fg.colorTextureUsage;
                        MTLTextureUsage out_u = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | fg.outputTextureUsage;
                        int prev_matches = atomic_load_explicit(&fg_prev_ready, memory_order_acquire)
                            && fg_prev_color != nil
                            && fg_prev_w == (u64)out_w && fg_prev_h == (u64)out_h
                            && fg_prev_fmt == (u64)src.pixelFormat
                            && (fg_prev_usage & (u64)col_u) == (u64)col_u;
                        if (!prev_matches || !drawable_interp) {
                            id<MTLTexture> seed = mfx_ensure_private_tex(
                                &fg_prev_color, &fg_prev_w, &fg_prev_h, &fg_prev_fmt, &fg_prev_usage,
                                out_w, out_h, src.pixelFormat, col_u, nil);
                            if (seed) {
                                fg_seed_dst = seed;
                                fg_seeded_this_frame = 1;
                                atomic_store_explicit(&fg_prev_ready, 1, memory_order_release);
                                fg_need_reset = 1;
                                fg_prev_time_ns = now_ns();
                            } else {
                                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                                fg_need_reset = 1;
                            }
                            drawable_interp = nil;
                        } else {
                            NSMutableArray *fg_retain = [NSMutableArray new];
                            id<MTLTexture> cur_c = mfx_ensure_private_tex(
                                &fg_curr_color, &fg_curr_w, &fg_curr_h, &fg_curr_fmt, &fg_curr_usage,
                                out_w, out_h, src.pixelFormat, col_u, fg_retain);
                            id<MTLTexture> out_c = mfx_ensure_private_tex(
                                &fg_interp_out, &fg_out_w, &fg_out_h, &fg_out_fmt, &fg_out_usage,
                                out_w, out_h, src.pixelFormat, out_u, fg_retain);
                            if (cur_c && out_c) {
                                os_unfair_lock_lock(&residency_lock);
                                if (residency_added) {
                                    [residency commit];
                                    residency_added = 0;
                                    residency_removed = 0;
                                }
                                os_unfair_lock_unlock(&residency_lock);

                                u64 now_fg = now_ns();
                                double elapsed_s = (fg_prev_time_ns > 0 && now_fg > fg_prev_time_ns)
                                    ? (double)(now_fg - fg_prev_time_ns) * 1e-9 : (1.0 / 30.0);
                                fg_prev_time_ns = now_fg;
                                if (elapsed_s > 0.25) {
                                    fg_need_reset = 1;
                                    fg_ema_dt = 1.0 / 30.0;
                                } else {
                                    double clamped_e = elapsed_s < 0.008 ? 0.008 : (elapsed_s > 0.125 ? 0.125 : elapsed_s);
                                    fg_ema_dt = 0.85 * fg_ema_dt + 0.15 * clamped_e;
                                }
                                float dt = (float)elapsed_s;
                                if (dt < 0.008f) dt = 0.008f;
                                if (dt > 0.125f) dt = 0.125f;
                                double half_dt = fg_ema_dt * 0.35;
                                if (half_dt < 0.004) half_dt = 0.004;
                                if (half_dt > 0.014) half_dt = 0.014;

                                // MTLFXFrameInterpolator expects motionVectorScale in inputWidth x inputHeight
                                // pixel units and internally scales to outputWidth x outputHeight.
                                float mv_sx = fg_mv_scale_custom ? fg_mv_sx : fg_snap_mv_sx;
                                float mv_sy = fg_mv_scale_custom ? fg_mv_sy : fg_snap_mv_sy;

                                id<MTLCommandBuffer> cb_interp = new_command_buffer(queue, 1, @"fg-interp");
                                id<MTLBlitCommandEncoder> fg_blit = [cb_interp blitCommandEncoder];
                                if (error_info_level() > 0) fg_blit.label = @"fg-blit";
                                [fg_blit waitForFence:fence];
                                if (rfence_armed) {
                                    [fg_blit waitForFence:rfence];
                                    rfence_armed = 0;
                                    render_barrier_pending = 0;
                                }
                                [fg_blit copyFromTexture:src sourceSlice:0 sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(out_w, out_h, 1)
                                               toTexture:cur_c destinationSlice:0 destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                                [fg_blit updateFence:fence];
                                [fg_blit endEncoding];

                                fg.colorTexture = cur_c;
                                fg.prevColorTexture = fg_prev_color;
                                fg.depthTexture = fg_depth_r32f;
                                fg.motionTexture = fg_motion_snap;
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                                fg.outputTexture = out_c;
                                fg.motionVectorScaleX = mv_sx;
                                fg.motionVectorScaleY = mv_sy;
#if MACBOX_HAVE_MFX_FG_CONTENT
                                // Set at every use: interpolators are kept and shared by sizes.
                                if (@available(macOS 27.0, *)) {
                                    fg.contentWidth = snap_cw;
                                    fg.contentHeight = snap_ch;
                                }
#endif
                                // `src` at present() has already been de-jittered by K_TEMPORAL_UPSCALE
                                // (MTLFXTemporalScaler), so pass 0 jitter to MTLFXFrameInterpolator.
                                fg.jitterOffsetX = 0.0f;
                                fg.jitterOffsetY = 0.0f;
                                fg.deltaTime = dt;
                                fg.nearPlane = 0.1f;
                                fg.farPlane = 1000.0f;
                                fg.fieldOfView = 60.0f;
                                fg.aspectRatio = (float)out_w / (float)out_h;
                                fg.shouldResetHistory = (fg_need_reset || fg_snap_reset) ? YES : NO;
                                fg.depthReversed = fg_snap_depth_rev ? YES : NO;
                                fg.fence = fence;
                                [fg encodeToCommandBuffer:cb_interp];
                                fg.colorTexture = nil;
                                fg.prevColorTexture = nil;
                                fg.depthTexture = nil;
                                fg.motionTexture = nil;
                                fg.uiTexture = nil;
                                fg.outputTexture = nil;
                                fg_need_reset = 0;

                                u64 fg_seq = ++fg_interp_count;
                                if (fg_seq == 1) {
                                    fprintf(stderr,
                                            "macbox_metal: MetalFX Frame Generation active (world=%lux%lu fmt=%lu, mv/depth=%lux%lu of %lux%lu, mv_scale=%.2f,%.2f, drawable=%lux%lu)\n",
                                            (unsigned long)out_w, (unsigned long)out_h, (unsigned long)src.pixelFormat,
                                            (unsigned long)snap_cw, (unsigned long)snap_ch, (unsigned long)in_w, (unsigned long)in_h, mv_sx, mv_sy,
                                            (unsigned long)drawable_interp.texture.width, (unsigned long)drawable_interp.texture.height);
                                }

                                id<MTLTexture> itarget = drawable_interp.texture;
                                MTLViewport ivp;
                                MTLScissorRect isc;
                                int iletterboxed = 0;
                                present_fit_rect(out_c, itarget, &ivp, &isc, &iletterboxed);
                                MTLRenderPassDescriptor *ipass = [MTLRenderPassDescriptor renderPassDescriptor];
                                ipass.colorAttachments[0].texture = itarget;
                                ipass.colorAttachments[0].storeAction = MTLStoreActionStore;
                                if (iletterboxed) {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionClear;
                                    ipass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                                } else {
                                    ipass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                                }
                                id<MTLRenderCommandEncoder> ienc = [cb_interp renderCommandEncoderWithDescriptor:ipass];
                                if (error_info_level() > 0) ienc.label = @"fg-present";
                                [ienc waitForFence:fence beforeStages:MTLRenderStageFragment];
                                if (iletterboxed) {
                                    [ienc setViewport:ivp];
                                    [ienc setScissorRect:isc];
                                }
                                [ienc setRenderPipelineState:pipeline];
                                [ienc setFragmentTexture:out_c atIndex:0];
                                [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                if (a->overlay && overlay_pipeline) {
                                    [ienc setRenderPipelineState:overlay_pipeline];
                                    [ienc setFragmentTexture:OBJ(a->overlay) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                if (fps_overlay_enabled() && fps_hud_pipeline) {
                                    struct fps_hud_uniform ihud;
                                    fill_fps_hud(&ihud, (float)ivp.width, (float)ivp.height, 2, 1);
                                    [ienc setRenderPipelineState:fps_hud_pipeline];
                                    [ienc setVertexBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc setFragmentBytes:&ihud length:sizeof(ihud) atIndex:0];
                                    [ienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                }
                                [ienc updateFence:fence afterStages:MTLRenderStageFragment];
                                [ienc endEncoding];

                                [fg_retain addObject:fg];
                                [cb_interp addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                    (void)fg_retain;
                                    if (done.status == MTLCommandBufferStatusError) {
                                        if (error_word) atomic_fetch_add(error_word, 1);
                                        static _Atomic u64 fgsaid;
                                        if (atomic_fetch_add(&fgsaid, 1) < 4) {
                                            fprintf(stderr, "macbox_metal: fg interp command buffer failed: code %ld, %s\n",
                                                    (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                            log_encoder_infos(done.error);
                                        }
                                    } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                               && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                        atomic_fetch_add(gpu_word, cb_ns);
                                    }
                                }];
                                [cb_interp presentDrawable:drawable_interp];
                                attach_residency(cb_interp);
                                watch_gpu_gap(cb_interp, 1, a->frame);
                                [cb_interp commit];

                                // Swap fg_prev_color <-> fg_curr_color for O(1) history handoff
                                // and present the already-copied `cur_c` as the paced real frame.
                                present_src = cur_c;
                                id<MTLTexture> tmp_t = fg_prev_color; fg_prev_color = fg_curr_color; fg_curr_color = tmp_t;
                                u64 tmp_u;
                                tmp_u = fg_prev_w; fg_prev_w = fg_curr_w; fg_curr_w = tmp_u;
                                tmp_u = fg_prev_h; fg_prev_h = fg_curr_h; fg_curr_h = tmp_u;
                                tmp_u = fg_prev_fmt; fg_prev_fmt = fg_curr_fmt; fg_curr_fmt = tmp_u;
                                tmp_u = fg_prev_usage; fg_prev_usage = fg_curr_usage; fg_curr_usage = tmp_u;

                                fg_paced_real = 1;
                                fg_pace_dt = half_dt;
                                drawable_interp = nil;
                            } else {
                                fg_idle(FG_IDLE_TEXTURES, "no memory for its textures (%lux%lu)", (unsigned long)out_w, (unsigned long)out_h);
                                drawable_interp = nil;
                            }
                        }
                    } else {
                        // `mfx_get_frame_interpolator` told why there is none.
                        if (fg) fg_idle(FG_IDLE_USAGE, "the interpolator needs a texture usage the depth and motion copies lack (%#lx, %#lx)",
                                        (unsigned long)fg.depthTextureUsage, (unsigned long)fg.motionTextureUsage);
                        drawable_interp = nil;
                    }
                } else {
                    drawable_interp = nil;
                }
#else
                (void)snap_w; (void)snap_h; (void)snap_cw; (void)snap_ch;
                drawable_interp = nil;
#endif
            } else {
                // Frames without a temporal depth/MV snapshot (e.g. menus): reset history.
                atomic_store_explicit(&fg_prev_ready, 0, memory_order_release);
                fg_need_reset = 1;
                drawable_interp = nil;
            }
        }
        id<MTLCommandBuffer> commands = new_command_buffer(queue, 1, @"present");
        if (__builtin_expect(fg_seeded_this_frame && fg_seed_dst != nil && present_src != nil, 0)) {
            os_unfair_lock_lock(&residency_lock);
            if (residency_added) {
                [residency commit];
                residency_added = 0;
                residency_removed = 0;
            }
            os_unfair_lock_unlock(&residency_lock);
            id<MTLBlitCommandEncoder> sblit = [commands blitCommandEncoder];
            if (error_info_level() > 0) sblit.label = @"present-seed";
            [sblit waitForFence:fence];
            if (rfence_armed) {
                [sblit waitForFence:rfence];
                rfence_armed = 0;
                render_barrier_pending = 0;
            }
            [sblit copyFromTexture:present_src sourceSlice:0 sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(present_src.width, present_src.height, 1)
                         toTexture:fg_seed_dst destinationSlice:0 destinationLevel:0
                 destinationOrigin:MTLOriginMake(0, 0, 0)];
            [sblit updateFence:fence];
            [sblit endEncoding];
        }
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        if (error_info_level() > 0) encoder.label = @"present";
        // After every encoder submitted before it, and before the next frame
        // overwrites the presented texture (all untracked).
        [encoder waitForFence:fence beforeStages:MTLRenderStageFragment];
        if (rfence_armed) [encoder waitForFence:rfence beforeStages:MTLRenderStageFragment];
        if (letterboxed) {
            [encoder setViewport:vp];
            [encoder setScissorRect:sc];
        }
        if (pipeline)
            draw_planes(encoder, target.pixelFormat, present_src, a->overlay ? OBJ(a->overlay) : nil, a->flags,
                        hdr_wanted, hdr_paper_white);
        if (fps_overlay_enabled() && fps_hud_pipeline) {
            struct fps_hud_uniform hud;
            fill_fps_hud(&hud, (float)vp.width, (float)vp.height, fg_paced_real ? 0 : 1, fg_paced_real);
            id<MTLRenderPipelineState> hud_pipeline = fps_hud_pipeline;
            if (hdr_wanted && target.pixelFormat == MTLPixelFormatRGB10A2Unorm) {
                hud_pipeline = hdr_hud_pipeline;
                hud.inv_target[3] = (float)hdr_paper_white;
            }
            if (hud_pipeline) {
                [encoder setRenderPipelineState:hud_pipeline];
                [encoder setVertexBytes:&hud length:sizeof(hud) atIndex:0];
                [encoder setFragmentBytes:&hud length:sizeof(hud) atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
        }
        [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        rfence_armed = 0;
        render_barrier_pending = 0;
        [encoder endEncoding];
        int st_on = stats_enabled();
        u64 shown = a->frame;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if ((st_on || atomic_load(&gpu_gaps_wanted)) && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime)
                note_gpu_gap(done, 1, shown, committed, prev_committed);
            if (done.status == MTLCommandBufferStatusError) {
                static _Atomic u64 psaid;
                if (atomic_fetch_add(&psaid, 1) < 4) {
                    fprintf(stderr, "macbox_metal: present command buffer failed: code %ld, %s\n",
                            (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                    log_encoder_infos(done.error);
                }
            }
        }];
        if (fg_paced_real) {
            [commands presentDrawable:drawable afterMinimumDuration:fg_pace_dt];
        } else {
            [commands presentDrawable:drawable];
        }
        attach_residency(commands);
        [commands commit];
        os_unfair_lock_lock(&residency_lock);
        if (residency_removed >= 64 || (residency_removed > 0 && (a->frame & 31) == 0)) {
            u64 r0 = stats_enabled() ? now_ns() : 0;
            [residency commit];
            residency_added = 0;
            residency_removed = 0;
            if (stats_enabled()) {
                gstats.res_commits++;
                gstats.res_commit_ns += now_ns() - r0;
            }
        }
        os_unfair_lock_unlock(&residency_lock);
        stats_maybe_report_locked();
        pthread_mutex_unlock(&submit_lock);
        a->width = target.width;
        a->height = target.height;
        a->cpu_ns = now_ns() - start;
        a->ok = 1;
    }
    return 0;
}

// Wine implements MEM_WRITE_WATCH by keeping untouched pages at Mach
// VM_PROT_READ while VirtualQuery reports PAGE_READWRITE (and
// VirtualProtect(PAGE_READWRITE) leaves VPROT_WRITEWATCH pages
// VM_PROT_READ). On Apple Silicon, newBufferWithBytesNoCopy maps
// VM_PROT_READ pages read-only in the GPU MMU, so a GPU write there
// faults. Lift any writable-max read-only Mach subregions before
// wrapping so every page receives a read-write GPU mapping.
// Returns how many subregions it lifted.
static int lift_readonly(u64 va, u64 len)
{
    int lifted = 0;
    mach_vm_address_t cur = (mach_vm_address_t)va;
    mach_vm_address_t end = cur + (mach_vm_address_t)len;
    natural_t depth = 0;
    while (cur < end) {
        mach_vm_address_t reg_addr = cur;
        mach_vm_size_t reg_size = 0;
        vm_region_submap_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
        kern_return_t kr = mach_vm_region_recurse(mach_task_self(), &reg_addr, &reg_size, &depth,
                                                  (vm_region_recurse_info_t)&info, &count);
        if (kr != KERN_SUCCESS || reg_size == 0) break;
        if (info.is_submap) {
            depth++;
            continue;
        }
        if (reg_addr >= end) break;
        mach_vm_address_t seg_start = reg_addr > cur ? reg_addr : cur;
        mach_vm_address_t seg_end = reg_addr + reg_size;
        if (seg_end > end) seg_end = end;
        if (seg_end <= cur) break;
        if ((info.protection & VM_PROT_READ) && !(info.protection & VM_PROT_WRITE)
            && (info.max_protection & VM_PROT_WRITE)) {
            if (mach_vm_protect(mach_task_self(), seg_start, seg_end - seg_start, FALSE,
                                info.protection | VM_PROT_WRITE) == KERN_SUCCESS)
                lifted++;
        }
        cur = seg_end;
        depth = 0;
    }
    return lifted;
}

// 4: wraps PE memory [va, va + len) as a shared, untracked Metal buffer with
// no copy, and makes it resident. Both ends must be page-aligned.
struct wrap_args { u64 va, len, ok, handle, gpu; };
enum { WRAP_RETRIES = 2 };
static NTSTATUS wrap(void *p)
{
    struct wrap_args *a = p;
    @autoreleasepool {
        // Wine's write watch can set pages read-only again on another
        // thread between the lift and the wrap, and newBufferWithBytesNoCopy
        // then refuses the range; lift again and retry.
        lift_readonly(a->va, a->len);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                deallocator:nil];
        for (int k = 1; !b && k <= WRAP_RETRIES; k++) {
            int lifted = lift_readonly(a->va, a->len);
            b = [device newBufferWithBytesNoCopy:(void *)(uintptr_t)a->va length:a->len
                                         options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                     deallocator:nil];
            static _Atomic u64 retry_said;
            if (atomic_fetch_add(&retry_said, 1) < 16) {
                fprintf(stderr, "macbox_metal: wrap retry %d of %d (%d read-only subregions lifted again): %s\n",
                        k, WRAP_RETRIES, lifted, b ? "made" : "still refused");
            }
            if (!b && lifted == 0) break;
        }
        if (!b) {
            if (atomic_fetch_add(&wrap_refused_total, 1) < 4) {
                char why[96];
                snprintf(why, sizeof(why), "a refused wrap (va=0x%llx len=%llu)", a->va, a->len);
                say_memory(why);
            }
            return 0;
        }
        b.label = WRAP_LABEL;
        make_resident(b);
        atomic_fetch_add(&res_wrap_cnt, 1);
        atomic_fetch_add(&res_wrap_bytes, (u64)b.allocatedSize);
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->ok = 1;
    }
    return 0;
}

// 5: releases a handle (any object this library handed out); a buffer or
// texture also leaves the residency set.
static void prune_empty_tex_heaps(void);
struct release_args { u64 handle; };
static NTSTATUS release_handle(void *p)
{
    struct release_args *a = p;
    @autoreleasepool {
        id object = (__bridge_transfer id)(void *)(uintptr_t)a->handle;
        // Heap-backed resources stay resident via their owning MTLHeap, and
        // texture/buffer views stay resident via their parent; none of them
        // are added to or removed from the residency set individually.
        int from_heap = [object conformsToProtocol:@protocol(MTLResource)] && [(id<MTLResource>)object heap] != nil;
        int is_view = [object conformsToProtocol:@protocol(MTLTexture)]
            && ([(id<MTLTexture>)object parentTexture] != nil || [(id<MTLTexture>)object buffer] != nil);
        if (!from_heap && !is_view && [object conformsToProtocol:@protocol(MTLAllocation)]) {
            u64 sz = (u64)[(id<MTLAllocation>)object allocatedSize];
            if ([object conformsToProtocol:@protocol(MTLTexture)]) {
                atomic_fetch_sub(&res_stex_cnt, 1);
                atomic_fetch_sub(&res_stex_bytes, sz);
            } else if ([object conformsToProtocol:@protocol(MTLBuffer)]) {
                if ([(id<MTLBuffer>)object label] == WRAP_LABEL) {
                    atomic_fetch_sub(&res_wrap_cnt, 1);
                    atomic_fetch_sub(&res_wrap_bytes, sz);
                } else {
                    atomic_fetch_sub(&res_sbuf_cnt, 1);
                    atomic_fetch_sub(&res_sbuf_bytes, sz);
                }
            }
            note_churn(object, 1);
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:object];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
        }
        object = nil;
        if (from_heap) {
            static _Atomic u64 heap_releases = 0;
            if ((atomic_fetch_add(&heap_releases, 1) & 63) == 63)
                prune_empty_tex_heaps();
        }
    }
    return 0;
}

// The converter's C API (Apple's Metal shader converter), loaded at run time
// from MACBOX_MSC_LIB. The shader's DXIL container carries its root
// signature, which the converter honours.
typedef struct IRCompiler IRCompiler;
typedef struct IRObject IRObject;
typedef struct IRError IRError;
typedef struct IRMetalLibBinary IRMetalLibBinary;
typedef struct IRShaderReflection IRShaderReflection;
static struct {
    IRCompiler *(*CompilerCreate)(void);
    void (*CompilerDestroy)(IRCompiler *);
    IRObject *(*ObjectCreateFromDXIL)(const uint8_t *, size_t, int);
    IRObject *(*CompileAndLink)(IRCompiler *, const char *, const IRObject *, IRError **);
    int (*ObjectStage)(const IRObject *);
    IRMetalLibBinary *(*LibCreate)(void);
    bool (*ObjectLib)(const IRObject *, int, IRMetalLibBinary *);
    size_t (*LibSize)(const IRMetalLibBinary *);
    size_t (*LibBytes)(const IRMetalLibBinary *, uint8_t *);
    void (*LibDestroy)(IRMetalLibBinary *);
    uint32_t (*ErrorCode)(const IRError *);
    void (*ErrorDestroy)(IRError *);
    IRShaderReflection *(*ReflCreate)(void);
    bool (*ObjectRefl)(const IRObject *, int, IRShaderReflection *);
    const char *(*ReflEntry)(const IRShaderReflection *);
    const char *(*ReflJSON)(const IRShaderReflection *);
    void (*ReflReleaseString)(const char *);
    void (*ReflDestroy)(IRShaderReflection *);
    void (*ObjectDestroy)(IRObject *);
    // Geometry emulation; may be missing (then kind 3 pipelines are refused).
    void (*EnableEmulation)(IRCompiler *, bool);
    void (*HasGeometryShader)(IRCompiler *, bool);
    void (*InputTopology)(IRCompiler *, int);
    // Dual-source blending (IRDualSourceBlendingConfiguration); may be missing.
    void (*DualSource)(IRCompiler *, int);
    // The settings D3DMetal makes (`configure`); each may be missing.
    void (*CompatibilityFlags)(IRCompiler *, uint64_t);
    void (*MinimumFamily)(IRCompiler *, int);
    void (*Yield)(IRCompiler *, bool, int, uint16_t, uint16_t);
    void (*GloballyCoherent)(IRCompiler *, bool);
    void (*FP64Emulation)(IRCompiler *, bool);
    void (*FloatToUnorm)(IRCompiler *, bool);
    void (*PayloadReadWA)(IRCompiler *, bool);
    void (*ShaderDetection)(IRCompiler *, bool);
} ir;
static pthread_mutex_t converter_lock = PTHREAD_MUTEX_INITIALIZER;

static int load_converter(char *err, size_t errlen)
{
    pthread_mutex_lock(&converter_lock);
    int ok = ir.CompilerCreate != NULL;
    if (!ok) {
        const char *path = getenv("MACBOX_MSC_LIB");
        void *h = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        ok = h != NULL;
        if (!h) snprintf(err, errlen, "dlopen %s: %s", path ? path : "(MACBOX_MSC_LIB unset)", dlerror());
#define SYM(field, name) if (ok && !(*(void **)&ir.field = dlsym(h, name))) { snprintf(err, errlen, "missing %s", name); ok = 0; }
        SYM(CompilerDestroy, "IRCompilerDestroy")
        SYM(ObjectCreateFromDXIL, "IRObjectCreateFromDXIL") SYM(CompileAndLink, "IRCompilerAllocCompileAndLink")
        SYM(ObjectStage, "IRObjectGetMetalIRShaderStage") SYM(LibCreate, "IRMetalLibBinaryCreate")
        SYM(ObjectLib, "IRObjectGetMetalLibBinary") SYM(LibSize, "IRMetalLibGetBytecodeSize")
        SYM(LibBytes, "IRMetalLibGetBytecode") SYM(LibDestroy, "IRMetalLibBinaryDestroy")
        SYM(ErrorCode, "IRErrorGetCode") SYM(ErrorDestroy, "IRErrorDestroy")
        SYM(ReflCreate, "IRShaderReflectionCreate") SYM(ObjectRefl, "IRObjectGetReflection")
        SYM(ReflEntry, "IRShaderReflectionGetEntryPointFunctionName") SYM(ReflDestroy, "IRShaderReflectionDestroy")
        SYM(ReflJSON, "IRShaderReflectionCopyJSONString") SYM(ReflReleaseString, "IRShaderReflectionReleaseString")
        SYM(ObjectDestroy, "IRObjectDestroy")
        if (ok) {
            *(void **)&ir.EnableEmulation = dlsym(h, "IRCompilerEnableGeometryAndTessellationEmulation");
            *(void **)&ir.HasGeometryShader = dlsym(h, "IRCompilerSetHasGeometryShader");
            *(void **)&ir.InputTopology = dlsym(h, "IRCompilerSetInputTopology");
            *(void **)&ir.DualSource = dlsym(h, "IRCompilerSetDualSourceBlendingConfiguration");
            *(void **)&ir.CompatibilityFlags = dlsym(h, "IRCompilerSetCompatibilityFlags");
            *(void **)&ir.MinimumFamily = dlsym(h, "IRCompilerSetMinimumGPUFamily");
            // C++ entries of the converter D3DMetal ships, by their mangled names.
            *(void **)&ir.Yield = dlsym(h, "_Z21IRCompilerEnableYieldP10IRCompilerb17DXIL2AIRYieldModett");
            *(void **)&ir.GloballyCoherent = dlsym(h, "_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb");
            *(void **)&ir.FP64Emulation = dlsym(h, "_Z29IRCompilerEnableFP64EmulationP10IRCompilerb");
            *(void **)&ir.FloatToUnorm = dlsym(h, "_Z27IRCompilerPatchFloatToUnormP10IRCompilerb");
            *(void **)&ir.PayloadReadWA = dlsym(h, "_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb");
            *(void **)&ir.ShaderDetection = dlsym(h, "_Z31IRCompilerEnableShaderDetectionP10IRCompilerb");
        }
        // Last: the other calls test this one to know the table is whole.
        SYM(CompilerCreate, "IRCompilerCreate")
#undef SYM
    }
    pthread_mutex_unlock(&converter_lock);
    return ok;
}

static int fast_ir_mode(void)
{
    static int mode = -1;
    if (mode < 0) {
        const char *v = getenv("MACBOX_METAL_FAST_IR");
        mode = (v && v[0]) ? atoi(v) : 1;
    }
    return mode;
}

// `text` read in full as a number (decimal, 0x hex or 0 octal) into `out`.
static int whole_mask(const char *text, uint64_t *out)
{
    if (!text || text[0] < '0' || text[0] > '9') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(text, &end, 0);
    if (errno || !end || *end) return 0;
    *out = (uint64_t)v;
    return 1;
}

// The converter's compatibility flags for GPU family `family` (1007 is
// Apple 7) at MACBOX_METAL_FAST_IR level `fast`, or `whole` instead when it
// is a number (MACBOX_METAL_IR_FLAGS, e.g. 0x697). The whole mask lets one
// bit be compared alone; the level still chooses loop yield, globally
// coherent views and FP64 emulation.
static uint64_t compat_flags_for(int family, int fast, const char *whole)
{
    uint64_t mask;
    if (whole_mask(whole, &mask)) return mask;
    // Bounds check 1, positions inf to NaN 2, minimum LOD clamp 4, LOD bias 8
    // (below Apple 10; from there on see `native_lod_bias`), position
    // invariance 16, sample NaN to zero 32 (below Apple 10), D3DMetal's 0x80
    // and 0x100 (below Apple 8 only), and 0x600.
    // Bit 0x100 is omitted on Apple 8/9 GPUs where it causes flat-colour panels
    // and zeroed deferred lighting/sky HDR outputs. Level 1 drops only the
    // bounds checks, keeping bit 32 where the mask sets it: D3D12 gives 0
    // for a sample at NaN coordinates, and a NaN there spreads through
    // blurs and HDR passes. Level 2 drops the NaN and invariance fixes too.
    uint64_t flags = 1 | 2 | 4 | 16 | 0x80 | 0x600;
    if (family < 1010) flags |= 8 | 32;
    if (family < 1008) flags |= 0x100;
    if (fast >= 1) flags &= ~(uint64_t)1;
    if (fast >= 2) flags &= ~(uint64_t)(2 | 16 | 32 | 0x100);
    return flags;
}

// The flags this process converts with; says once what MACBOX_METAL_IR_FLAGS
// gave. The mask names the cache folder and is in every IR cache key, so a
// mask converts and caches its own pipelines.
static uint64_t ir_compat_flags(void)
{
    const char *whole = getenv("MACBOX_METAL_IR_FLAGS");
    uint64_t flags = compat_flags_for(gpu_family, fast_ir_mode(), whole);
    static atomic_int said;
    if (whole && whole[0] && !atomic_exchange(&said, 1)) {
        uint64_t mask;
        if (whole_mask(whole, &mask))
            fprintf(stderr, "macbox_metal: converter flags 0x%llx (MACBOX_METAL_IR_FLAGS)\n", (unsigned long long)flags);
        else
            fprintf(stderr, "macbox_metal: MACBOX_METAL_IR_FLAGS=%s is not a number; converter flags 0x%llx\n", whole, (unsigned long long)flags);
    }
    return flags;
}

// Configure the shader converter with bounds checks, loop yield on Apple 9/10,
// globally coherent views, FP64 emulation, and family workarounds for the
// highest GPU family supported by the device (up to Apple 10); `extra`:
// flags this program keeps whatever the mask drops (bounds checks, 1, for
// a compute pipeline that asks for them).
static void configure(IRCompiler *compiler, uint64_t extra)
{
    int family = gpu_family;
    int fast = fast_ir_mode();
    int yield = (fast == 0) && (family == 1009 || family == 1010);
    uint64_t flags = ir_compat_flags() | extra;
    if (ir.CompatibilityFlags) ir.CompatibilityFlags(compiler, flags);
    if (ir.MinimumFamily) ir.MinimumFamily(compiler, family);
    if (ir.Yield) ir.Yield(compiler, yield, yield ? 3 : 0, yield ? 128 : 0, yield ? 2048 : 0);
    if (ir.GloballyCoherent) ir.GloballyCoherent(compiler, fast >= 2 ? 0 : 1);
    if (ir.FP64Emulation) ir.FP64Emulation(compiler, fast >= 2 ? 0 : 1);
    if (ir.FloatToUnorm) ir.FloatToUnorm(compiler, 1);
    if (ir.PayloadReadWA) ir.PayloadReadWA(compiler, 1);
    if (ir.ShaderDetection) ir.ShaderDetection(compiler, family >= 1008);
}

// How convert() takes a program: by itself, or as one of the converter's
// geometry emulation: a vertex program feeding a geometry program (its
// object function) or the geometry program (a mesh function).
enum { PLAIN = 0, EMULATED_VERTEX = 1, EMULATED_GEOMETRY = 2 };

// The attribute index the converter gave vertex input `name` (its
// "vertex_inputs" entry's "index"), or -1 if the program reads no such input.
static long vertex_input_index(NSString *json, const char *name)
{
    const char *text = json.UTF8String;
    const char *start = text ? strstr(text, "\"vertex_inputs\":[") : NULL;
    if (!start) return -1;
    const char *end = strchr(start, ']');
    char key[64];
    snprintf(key, sizeof(key), "\"name\":\"%s\"", name);
    const char *at = strstr(start, key);
    if (!at || (end && at > end)) return -1;
    const char *object = at;
    while (object > start && *object != '{') object--;
    const char *index = strstr(object, "\"index\":");
    return index && index < at ? strtol(index + 8, NULL, 10) : -1;
}

// "name":number in a reflection's text, else `otherwise`.
static long number(NSString *json, const char *name, long otherwise)
{
    const char *text = json.UTF8String;
    char key[96];
    snprintf(key, sizeof(key), "\"%s\":", name);
    const char *at = text ? strstr(text, key) : NULL;
    long value;
    return at && sscanf(at + strlen(key), "%ld", &value) == 1 ? value : otherwise;
}

static NSString *ir_cache_key(u64 dxil, u64 len, int mode, int dual, uint64_t extra)
{
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t hdr[3] = {(uint32_t)mode, (uint32_t)dual, (uint32_t)gpu_family};
    CC_SHA256_Update(&ctx, hdr, sizeof(hdr));
    uint64_t flags = ir_compat_flags() | extra;
    CC_SHA256_Update(&ctx, &flags, sizeof(flags));
    int fast = fast_ir_mode();
    if (fast) {
        uint32_t fv = (uint32_t)fast;
        CC_SHA256_Update(&ctx, &fv, sizeof(fv));
    }
    CC_SHA256_Update(&ctx, (const void *)(uintptr_t)dxil, (CC_LONG)len);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex[i * 2] = d[digest[i] >> 4];
        hex[i * 2 + 1] = d[digest[i] & 15];
    }
    hex[CC_SHA256_DIGEST_LENGTH * 2] = 0;
    return [NSString stringWithUTF8String:hex];
}

static void on_big_stack(void (^body)(void));

// Converts one DXIL container (carrying its root signature) to a Metal
// function; with `json`, the converter's reflection as text. The emulated
// programs are specialized with the vertex program's output size,
// `*vertex_output` (the vertex program sets it). A pixel program for
// dual-source blending (`dual`) writes its second target as the first
// target's second source. `extra`: converter flags added to the mask for
// this program (configure()). Uses an in-memory and on-disk IR cache; only
// cache misses invoke `libmetalirconverter` (on a big stack).
static id<MTLFunction> convert_as(u64 dxil, u64 len, int mode, long *vertex_output, int dual, uint64_t extra, char *err, size_t errlen, NSString **json)
{
    static const uint32_t IR_MAGIC = 0x564D4952u; // "VMIR"
    NSString *key = ir_cache_key(dxil, len, mode, dual, extra);
    id<MTLLibrary> library = nil;
    NSString *entry = nil, *reflected = nil;

    // 1. In-memory IR cache lookup.
    os_unfair_lock_lock(&ir_cache_lock);
    NSArray *cached = ir_cache[key];
    os_unfair_lock_unlock(&ir_cache_lock);
    if (cached) {
        library = cached[0];
        entry = cached[1];
        NSString *r = cached[2];
        reflected = r.length ? r : nil;
    }

    // 2. On-disk IR cache lookup.
    NSString *file_path = (!library && ir_cache_dir) ? [ir_cache_dir stringByAppendingPathComponent:[key stringByAppendingString:@".ir"]] : nil;
    if (!library && file_path) {
        NSData *blob = [NSData dataWithContentsOfFile:file_path];
        if (blob.length >= 16) {
            const uint8_t *p = (const uint8_t *)blob.bytes;
            uint32_t h[4];
            memcpy(h, p, 16);
            if (h[0] == IR_MAGIC && (size_t)16 + h[1] + h[2] + h[3] == blob.length && h[1] > 0 && h[3] > 0) {
                NSString *e_str = [[NSString alloc] initWithBytes:p + 16 length:h[1] encoding:NSUTF8StringEncoding];
                NSString *j_str = h[2] ? [[NSString alloc] initWithBytes:p + 16 + h[1] length:h[2] encoding:NSUTF8StringEncoding] : nil;
                dispatch_data_t data = dispatch_data_create(p + 16 + h[1] + h[2], h[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                NSError *lib_err = nil;
                id<MTLLibrary> lib = [device newLibraryWithData:data error:&lib_err];
                if (lib && e_str) {
                    library = lib;
                    entry = e_str;
                    reflected = j_str;
                    os_unfair_lock_lock(&ir_cache_lock);
                    if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
                    ir_cache[key] = @[library, entry, reflected ?: @""];
                    os_unfair_lock_unlock(&ir_cache_lock);
                }
            }
        }
    }

    // 3. Cache miss: run Apple's DXIL-to-Metal-IR converter.
    if (!library) {
        if (!load_converter(err, errlen)) return nil;
        IRCompiler *compiler = ir.CompilerCreate();
        configure(compiler, extra);
        if (dual) {
            if (!ir.DualSource) {
                snprintf(err, errlen, "this converter has no dual-source blending");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            // IRDualSourceBlendingConfigurationForceEnabled.
            ir.DualSource(compiler, 1);
        }
        if (mode != PLAIN) {
            if (!ir.EnableEmulation || !ir.HasGeometryShader || !ir.InputTopology) {
                snprintf(err, errlen, "this converter has no geometry emulation");
                ir.CompilerDestroy(compiler);
                return nil;
            }
            ir.EnableEmulation(compiler, true);
            if (mode == EMULATED_VERTEX) {
                ir.HasGeometryShader(compiler, true);
                // Triangles: the only input the recorder feeds a geometry program.
                ir.InputTopology(compiler, 3);
            }
        }
        IRObject *in = ir.ObjectCreateFromDXIL((const uint8_t *)(uintptr_t)dxil, len, 0);
        __block IRError *e = NULL;
        __block IRObject *out = NULL;
        if (in) {
            on_big_stack(^{
                out = ir.CompileAndLink(compiler, NULL, in, &e);
            });
        }
        if (!out) {
            snprintf(err, errlen, "the converter refused it (error %u)", e ? ir.ErrorCode(e) : 0);
            if (e) ir.ErrorDestroy(e);
            if (in) ir.ObjectDestroy(in);
            ir.CompilerDestroy(compiler);
            return nil;
        }
        int stage = ir.ObjectStage(out);
        IRMetalLibBinary *lib = ir.LibCreate();
        NSMutableData *bytes = nil;
        if (ir.ObjectLib(out, stage, lib)) {
            bytes = [NSMutableData dataWithLength:ir.LibSize(lib)];
            ir.LibBytes(lib, bytes.mutableBytes);
        }
        entry = @"main";
        IRShaderReflection *r = ir.ReflCreate();
        if (ir.ObjectRefl(out, stage, r)) {
            if (ir.ReflEntry(r)) entry = [NSString stringWithUTF8String:ir.ReflEntry(r)];
            // Always capture reflection JSON so cache hits serve any caller needing it.
            const char *text = ir.ReflJSON(r);
            if (text) {
                reflected = [NSString stringWithUTF8String:text];
                ir.ReflReleaseString(text);
            }
        }
        ir.ReflDestroy(r);
        ir.LibDestroy(lib);
        ir.ObjectDestroy(out);
        ir.ObjectDestroy(in);
        ir.CompilerDestroy(compiler);
        if (!bytes) {
            snprintf(err, errlen, "no metallib for stage %d", stage);
            return nil;
        }
        NSError *lib_err = nil;
        dispatch_data_t data = dispatch_data_create(bytes.bytes, bytes.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        library = [device newLibraryWithData:data error:&lib_err];
        if (!library) {
            snprintf(err, errlen, "newLibraryWithData: %s", lib_err.localizedDescription.UTF8String ?: "?");
            return nil;
        }
        os_unfair_lock_lock(&ir_cache_lock);
        if (ir_cache_dir && ir_cache.count >= 512) [ir_cache removeAllObjects];
        ir_cache[key] = @[library, entry, reflected ?: @""];
        os_unfair_lock_unlock(&ir_cache_lock);
        if (file_path) {
            NSData *e_data = [entry dataUsingEncoding:NSUTF8StringEncoding];
            NSData *j_data = reflected ? [reflected dataUsingEncoding:NSUTF8StringEncoding] : [NSData data];
            uint32_t h[4] = {IR_MAGIC, (uint32_t)e_data.length, (uint32_t)j_data.length, (uint32_t)bytes.length};
            NSMutableData *out_blob = [NSMutableData dataWithCapacity:16 + e_data.length + j_data.length + bytes.length];
            [out_blob appendBytes:h length:16];
            [out_blob appendData:e_data];
            [out_blob appendData:j_data];
            [out_blob appendData:bytes];
            NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d.%llu", file_path, (int)getpid(), (u64)(uintptr_t)pthread_self()];
            if (external_cache_path(tmp) && external_cache_path(file_path) && [out_blob writeToFile:tmp atomically:YES]) {
                rename(tmp.UTF8String, file_path.UTF8String);
            } else {
                unlink(tmp.UTF8String);
            }
        }
    }

    if (json) *json = reflected;
    NSError *error = nil;
    if (mode == PLAIN) {
        id<MTLFunction> function = [library newFunctionWithName:entry];
        if (!function) snprintf(err, errlen, "no function: %s", error.localizedDescription.UTF8String ?: "");
        return function;
    }
    if (mode == EMULATED_VERTEX) {
        *vertex_output = number(reflected, "vertex_output_size_in_bytes", 0);
        entry = [entry stringByAppendingString:@".dxil_irconverter_object_shader"];
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    bool tessellation = false;
    int size = (int)*vertex_output;
    [constants setConstantValue:&tessellation type:MTLDataTypeBool withName:@"tessellationEnabled"];
    [constants setConstantValue:&size type:MTLDataTypeInt withName:@"vertex_shader_output_size_fc"];
    id<MTLFunction> function = [library newFunctionWithName:entry constantValues:constants error:&error];
    if (!function) snprintf(err, errlen, "no %s: %s", entry.UTF8String, error.localizedDescription.UTF8String ?: "");
    return function;
}

static id<MTLFunction> convert(u64 dxil, u64 len, char *err, size_t errlen, NSString **json)
{
    return convert_as(dxil, len, PLAIN, NULL, 0, 0, err, errlen, json);
}

// "name":[x,y,z] in a reflection's text, into `out`.
static void three(NSString *json, const char *name, u64 *out)
{
    const char *text = json.UTF8String;
    char key[64];
    snprintf(key, sizeof(key), "\"%s\":[", name);
    const char *at = text ? strstr(text, key) : NULL;
    unsigned x = 0, y = 0, z = 0;
    if (at && sscanf(at + strlen(key), "%u,%u,%u", &x, &y, &z) == 3) {
        out[0] = x;
        out[1] = y;
        out[2] = z;
    }
}

// Runs `body` on a thread with a 16 MiB stack (the converter recurses
// deeply; the unix-call stack is 1 MiB).
static void *run_block(void *p)
{
    void (^body)(void) = (__bridge void (^)(void))p;
    body();
    return NULL;
}
static void on_big_stack(void (^body)(void))
{
    pthread_attr_t attr;
    pthread_t thread;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16 << 20);
    if (pthread_create(&thread, &attr, run_block, (__bridge void *)body) == 0) pthread_join(thread, NULL);
    pthread_attr_destroy(&attr);
}

// 6: a compute pipeline from a DXIL container that carries its root
// signature; `threads` is its thread-group size. `kind` is 0, or 1 << 32 to
// keep the converter's bounds checks for this program whatever the mask
// drops (MACBOX_METAL_BOUNDS_SHADERS).
struct pipeline_args { u64 kind, dxil, len, ok, handle, threads_x, threads_y, threads_z, convert_us, build_us; char err[256]; };
static int use_binary_archive(void)
{
    static int on = -1;
    if (on < 0) on = !getenv("MTL_SHADER_VALIDATION");
    return on && read_archives.count > 0;
}

// The blit option that moves a combined depth-stencil texture's depth plane
// (or with `stencil` its stencil plane) to or from a buffer (Metal refuses
// such a blit without one); none for any other texture.
static MTLBlitOption plane_option(id<MTLTexture> t, int stencil)
{
    switch (t.pixelFormat) {
    case MTLPixelFormatDepth32Float_Stencil8:
    case MTLPixelFormatDepth24Unorm_Stencil8:
        return stencil ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
    default:
        return MTLBlitOptionNone;
    }
}

static int is_transient_compiler_error(NSError *error)
{
    if (!error) return 0;
    NSString *desc = error.localizedDescription;
    if (!desc) return 0;
    return ([desc rangeOfString:@"interrupt" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"compiler service" options:NSCaseInsensitiveSearch].location != NSNotFound
            || [desc rangeOfString:@"XPC" options:NSCaseInsensitiveSearch].location != NSNotFound);
}

// Cap concurrent live Metal compiler XPC requests (archive hits stay unthrottled)
// and serialize transient XPC retries so worker bursts never thundering-herd
// MTLCompilerService into dropping connections.
static dispatch_semaphore_t compiler_xpc_sem(void)
{
    static dispatch_semaphore_t sem;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const char *v = getenv("MACBOX_METAL_COMPILER_JOBS");
        long n = (v && v[0]) ? strtol(v, NULL, 10) : 4;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        sem = dispatch_semaphore_create(n);
    });
    return sem;
}
static pthread_mutex_t compiler_retry_lock = PTHREAD_MUTEX_INITIALIZER;

static id compile_with_retry(const char *kind_name, NSError **out_error, id (^build)(NSError **))
{
    dispatch_semaphore_t sem = compiler_xpc_sem();
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    NSError *err = nil;
    id obj = build(&err);
    dispatch_semaphore_signal(sem);
    if (!obj && is_transient_compiler_error(err)) {
        pthread_mutex_lock(&compiler_retry_lock);
        for (int retry = 0; !obj && retry < 2 && is_transient_compiler_error(err); retry++) {
            fprintf(stderr, "macbox_metal: compiler service interrupted; retrying %s pipeline (%d/2)\n", kind_name, retry + 1);
            usleep((useconds_t)(100000u << retry));
            err = nil;
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            obj = build(&err);
            dispatch_semaphore_signal(sem);
        }
        pthread_mutex_unlock(&compiler_retry_lock);
    }
    if (out_error) *out_error = err;
    return obj;
}

static NTSTATUS make_pipeline(void *p)
{
    struct pipeline_args *a = p;
    uint64_t bounds = a->kind == (1ull << 32) ? 1 : 0;
    if (a->kind != 0 && !bounds) {
        SAY(a->err, "pipeline kind %llu: use the graphics entry", a->kind);
        return 0;
    }
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        id<MTLFunction> function = convert_as(a->dxil, a->len, PLAIN, NULL, 0, bounds, a->err, sizeof(a->err), &json);
        a->convert_us = (now_ns() - t) / 1000;
        if (!function) return 0;
        three(json, "tg_size", &a->threads_x);
        t = now_ns();
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = nil;
        MTLComputePipelineDescriptor *cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = function;
        u64 cthreads = a->threads_x * (a->threads_y ? a->threads_y : 1) * (a->threads_z ? a->threads_z : 1);
        if (cthreads > 0 && cthreads <= 1024) {
            cd.maxTotalThreadsPerThreadgroup = (NSUInteger)cthreads;
            if ((cthreads & 31) == 0) cd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        }
        if (use_binary_archive()) {
            cd.binaryArchives = read_archives;
            pipeline = [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
        }
        if (pipeline) {
            atomic_fetch_add(&archive_hits, 1);
        } else {
            if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
            cd.binaryArchives = nil;
            pipeline = compile_with_retry("compute", &error, ^id(NSError **e) {
                return [device newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:e];
            });
            if (pipeline) {
                enqueue_archive_add(ARCHIVE_KIND_COMPUTE, @"compute", ^(id<MTLBinaryArchive> wa, NSString *wp) {
                    NSError *e = nil;
                    if (![wa addComputePipelineFunctionsWithDescriptor:cd error:&e]) archive_warn(&archive_add_failures, "compute pipeline registration", wp, e.localizedDescription.UTF8String);
                });
            }
        }
        a->build_us = (now_ns() - t) / 1000;
        if (!pipeline) {
            SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
            return 0;
        }
        a->handle = hand_out(pipeline);
        if (stats_enabled() >= 2 || error_info_level() > 0) {
            gprof_note_cpipe(a->handle, (const uint8_t *)(uintptr_t)a->dxil, a->len,
                             a->threads_x, a->threads_y, a->threads_z);
        }
        a->ok = 1;
    }
    return 0;
}

// 12: a render pipeline: kind 1, a vertex and a fragment program; kind 2, a
// mesh and a fragment program (no object stage); kind 3, a vertex, a
// geometry and a fragment program, through the converter's geometry
// emulation (the vertex program as an object function, the geometry
// program as a mesh function). `fragment` may be 0 (depth only). Formats are MTLPixelFormat values; each `blend` word packs
// one target's state: enabled (bit 0), source and destination factors and
// operation for colour (bits 1-5, 6-10, 11-13) and alpha (14-18, 19-23,
// 24-26), and the MTLColorWriteMask (27-30). `topology` is the input
// MTLPrimitiveTopologyClass of a vertex pipeline. `threads` returns a mesh
// program's thread-group size; for kind 3, the vertices an object thread
// group runs (whole triangles whose outputs fit the payload), the input
// triangles a mesh thread group takes and the geometry program's instances.
// A vertex input of an input layout: the converter's name for it (the
// semantic in lower case and its index), MTLVertexFormat, byte offset, the
// title's vertex buffer slot, per instance, instance step rate.
struct vertex_input { char name[40]; u64 format, offset, slot, instanced, step_rate; };
struct graphics_args {
    u64 kind, first, first_len, geometry, geometry_len, fragment, fragment_len;
    u64 colors[8], depth, stencil, samples, alpha_to_coverage, topology, blend[8];
    u64 inputs;
    struct vertex_input input[16];
    u64 ok, handle, threads[3], convert_us, build_us;
    char err[256];
};
// Colour-format variants. Console hardware converts a pixel shader's export
// to the bound target's format, so a title can draw with a pipeline made for
// an RGB10A2 target into an RG11B10 float or RGBA8 one. Metal packs the
// fragment output in the pipeline's format, and the attachment then reads
// RGB10A2 bits as its own (wrong colours, and a validation error). A pipeline
// that can meet this (one RGB10A2 target, a fragment function, one sample, no
// depth or stencil) keeps its descriptor, and a pass whose only attachment is
// RG11B10 float or RGBA8 (one sample, no depth or stencil) binds a copy made
// for that format, compiled at its first bind and kept with the pipeline.
// A copy that fails to compile is remembered, and the pipeline is bound as
// it is. MACBOX_METAL_COLOR_VARIANTS=0: pipelines are always bound as they are.
static char rgb10_descriptor_key, rg11_variant_key, rgba8_variant_key;
static int color_variants_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("MACBOX_METAL_COLOR_VARIANTS");
        on = !(e && strcmp(e, "0") == 0);
    }
    return on;
}
static id<MTLRenderPipelineState> pipeline_for_color_target(id<MTLRenderPipelineState> original, MTLPixelFormat format)
{
    id descriptor = objc_getAssociatedObject(original, &rgb10_descriptor_key);
    if (!descriptor) return original;
    const void *key = format == MTLPixelFormatRG11B10Float ? &rg11_variant_key : &rgba8_variant_key;
    id cached = objc_getAssociatedObject(original, key);
    if (!cached) {
        @synchronized (original) {
            cached = objc_getAssociatedObject(original, key);
            if (!cached) {
                NSError *error = nil;
                id variant;
                if ([descriptor isKindOfClass:MTLRenderPipelineDescriptor.class]) {
                    MTLRenderPipelineDescriptor *d = [descriptor copy];
                    d.colorAttachments[0].pixelFormat = format;
                    d.binaryArchives = nil;
                    variant = compile_with_retry("render colour-format variant", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithDescriptor:d error:e];
                    });
                } else {
                    MTLMeshRenderPipelineDescriptor *d = [descriptor copy];
                    d.colorAttachments[0].pixelFormat = format;
                    d.binaryArchives = nil;
                    variant = compile_with_retry("mesh colour-format variant", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                }
                static _Atomic u64 made;
                if (variant) {
                    u64 n = atomic_fetch_add(&made, 1) + 1;
                    if (n <= 3 || (n & (n - 1)) == 0)
                        fprintf(stderr, "macbox_metal: colour-format variant %llu: an RGB10A2 pipeline drawn into %s\n",
                                (unsigned long long)n, format == MTLPixelFormatRG11B10Float ? "RG11B10 float" : "RGBA8");
                } else {
                    fprintf(stderr, "macbox_metal: colour-format variant (format %lu) not made, the pipeline is bound as it is: %s\n",
                            (unsigned long)format, error.localizedDescription.UTF8String ?: "?");
                }
                cached = variant ?: (id)[NSNull null];
                objc_setAssociatedObject(original, key, cached, OBJC_ASSOCIATION_RETAIN);
            }
        }
    }
    return cached == (id)[NSNull null] ? original : cached;
}

static NTSTATUS make_graphics(void *p)
{
    struct graphics_args *a = p;
    @autoreleasepool {
        u64 t = now_ns();
        NSString *json = nil;
        long vertex_output = 0;
        id<MTLFunction> first = a->kind == 3
            ? convert_as(a->first, a->first_len, EMULATED_VERTEX, &vertex_output, 0, 0, a->err, sizeof(a->err), NULL)
            : convert(a->first, a->first_len, a->err, sizeof(a->err), &json);
        id<MTLFunction> geometry = first && a->kind == 3
            ? convert_as(a->geometry, a->geometry_len, EMULATED_GEOMETRY, &vertex_output, 0, 0, a->err, sizeof(a->err), &json)
            : nil;
        // Dual-source blending: the first target's blending reads the
        // second source (MTLBlendFactorSource1Color to
        // OneMinusSource1Alpha, 15 to 18).
        static const int factors_at[] = {1, 6, 14, 19};
        int dual = 0;
        for (int i = 0; i < 4 && (a->blend[0] & 1); i++) {
            u64 factor = a->blend[0] >> factors_at[i] & 31;
            dual |= factor >= 15 && factor <= 18;
        }
        id<MTLFunction> fragment = first && (a->kind != 3 || geometry) && a->fragment
            ? convert_as(a->fragment, a->fragment_len, PLAIN, NULL, dual, 0, a->err, sizeof(a->err), NULL) : nil;
        a->convert_us = (now_ns() - t) / 1000;
        if (!first || (a->kind == 3 && !geometry) || (a->fragment && !fragment)) return 0;
            t = now_ns();
            NSError *error = nil;
            id descriptor = nil;
            id<MTLRenderPipelineState> pipeline = nil;
            void (^targets)(MTLRenderPipelineColorAttachmentDescriptorArray *) = ^(MTLRenderPipelineColorAttachmentDescriptorArray *colors) {
                for (int i = 0; i < 8; i++) {
                    if (!a->colors[i]) continue;
                    MTLRenderPipelineColorAttachmentDescriptor *c = colors[i];
                    u64 b = a->blend[i];
                    c.pixelFormat = (MTLPixelFormat)a->colors[i];
                    c.blendingEnabled = b & 1;
                    c.sourceRGBBlendFactor = (MTLBlendFactor)(b >> 1 & 31);
                    c.destinationRGBBlendFactor = (MTLBlendFactor)(b >> 6 & 31);
                    c.rgbBlendOperation = (MTLBlendOperation)(b >> 11 & 7);
                    c.sourceAlphaBlendFactor = (MTLBlendFactor)(b >> 14 & 31);
                    c.destinationAlphaBlendFactor = (MTLBlendFactor)(b >> 19 & 31);
                    c.alphaBlendOperation = (MTLBlendOperation)(b >> 24 & 7);
                    c.writeMask = (MTLColorWriteMask)(b >> 27 & 15);
                }
            };
            // Whether it writes any colour (an archive registration needs it),
            // and what it is, for the log if the archive drops it.
            int archive_has_color = 0;
            for (int ci = 0; ci < 8; ci++) if (a->colors[ci] && ((a->blend[ci] >> 27) & 15)) archive_has_color = 1;
            NSString *(^archive_what)(NSString *) = ^NSString *(NSString *kind_name) {
                NSMutableString *w = [NSMutableString stringWithFormat:@"%@, depth %llu, stencil %llu, %llu samples", kind_name,
                                      a->depth, a->stencil, a->samples ? a->samples : 1];
                for (int ci = 0; ci < 8; ci++)
                    if (a->colors[ci]) [w appendFormat:@", colour %d format %llu mask %llu", ci, a->colors[ci], (a->blend[ci] >> 27) & 15];
                return w;
            };
            if (a->kind == 1) {
                MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
                descriptor = d;
                d.vertexFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                d.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)a->topology;
                // An input layout: Metal's vertex fetch, the converter's
                // stage-in attributes from 11, the title's slot s at buffer
                // 6 + s, strides given with each draw's buffers.
                if (a->inputs) {
                    MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
                    for (u64 i = 0; i < a->inputs && i < 16; i++) {
                        const struct vertex_input *e = &a->input[i];
                        char name[41];
                        memcpy(name, e->name, 40);
                        name[40] = 0;
                        long index = vertex_input_index(json, name);
                        if (index < 0) continue;
                        MTLVertexAttributeDescriptor *at = v.attributes[11 + index];
                        at.format = (MTLVertexFormat)e->format;
                        at.offset = e->offset;
                        at.bufferIndex = 6 + e->slot;
                        MTLVertexBufferLayoutDescriptor *l = v.layouts[6 + e->slot];
                        l.stride = MTLBufferLayoutStrideDynamic;
                        if (!e->instanced) {
                            l.stepFunction = MTLVertexStepFunctionPerVertex;
                        } else if (e->step_rate) {
                            l.stepFunction = MTLVertexStepFunctionPerInstance;
                            l.stepRate = e->step_rate;
                        } else {
                            l.stepFunction = MTLVertexStepFunctionConstant;
                            l.stepRate = 0;
                        }
                    }
                    d.vertexDescriptor = v;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("render", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithDescriptor:d error:e];
                    });
                    // Depth-only render pipelines (fragment == nil) and those that
                    // write no colour (no target, or every write mask 0) trigger
                    // gpuarchiver serialization failures ("expecting 'fragment'
                    // stage"); they stay out of the archive.
                    if (pipeline && fragment && archive_has_color) {
                        enqueue_archive_add(ARCHIVE_KIND_RENDER, archive_what(@"render"), ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "render pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 2) {
                three(json, "num_threads", a->threads);
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                descriptor = d;
                d.meshFunction = first;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                u64 threads = a->threads[0] * (a->threads[1] ? a->threads[1] : 1) * (a->threads[2] ? a->threads[2] : 1);
                if (threads) {
                    d.maxTotalThreadsPerMeshThreadgroup = threads;
                    if ((threads & 31) == 0) d.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = YES;
                }
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("mesh", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment && archive_has_color) {
                        enqueue_archive_add(ARCHIVE_KIND_MESH, archive_what(@"mesh"), ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "mesh pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
            } else if (a->kind == 3) {
                long payload = number(json, "max_payload_size_in_bytes", 0);
                long prims = number(json, "max_input_primitives_per_mesh_threadgroup", 0);
                if (vertex_output <= 0 || payload <= 0 || prims <= 0) {
                    SAY(a->err, "geometry emulation sizes: vertex output %ld, payload %ld, primitives %ld", vertex_output, payload, prims);
                    return 0;
                }
                MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];
                descriptor = d;
                d.objectFunction = first;
                d.meshFunction = geometry;
                d.fragmentFunction = fragment;
                targets(d.colorAttachments);
                d.depthAttachmentPixelFormat = (MTLPixelFormat)a->depth;
                d.stencilAttachmentPixelFormat = (MTLPixelFormat)a->stencil;
                d.rasterSampleCount = a->samples ? a->samples : 1;
                d.alphaToCoverageEnabled = a->alpha_to_coverage != 0;
                if (use_binary_archive()) {
                    d.binaryArchives = read_archives;
                    pipeline = [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
                }
                if (pipeline) {
                    atomic_fetch_add(&archive_hits, 1);
                } else {
                    if (use_binary_archive()) atomic_fetch_add(&archive_misses, 1);
                    d.binaryArchives = nil;
                    pipeline = compile_with_retry("geom", &error, ^id(NSError **e) {
                        return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:e];
                    });
                    if (pipeline && fragment && archive_has_color) {
                        enqueue_archive_add(ARCHIVE_KIND_GEOM, archive_what(@"geometry"), ^(id<MTLBinaryArchive> wa, NSString *wp) {
                            NSError *e = nil;
                            if (![wa addMeshRenderPipelineFunctionsWithDescriptor:d error:&e]) archive_warn(&archive_add_failures, "geom pipeline registration", wp, e.localizedDescription.UTF8String);
                        });
                    }
                }
                // Whole triangles: as many as the payload holds and an
                // object thread group runs.
                long most = pipeline ? (long)pipeline.maxTotalThreadsPerObjectThreadgroup : 0;
                long vertices = payload / vertex_output / 3 * 3;
                if (vertices > most / 3 * 3) vertices = most / 3 * 3;
                if (pipeline && vertices < 3) {
                    SAY(a->err, "geometry emulation: a %ld-byte vertex leaves no triangle in %ld payload bytes", vertex_output, payload);
                    return 0;
                }
                a->threads[0] = (u64)vertices;
                a->threads[1] = (u64)prims;
                a->threads[2] = (u64)number(json, "instance_count", 1);
            } else {
                SAY(a->err, "graphics kind %llu unknown", a->kind);
                return 0;
            }
            a->build_us = (now_ns() - t) / 1000;
            if (!pipeline) {
                SAY(a->err, "pipeline: %s", error.localizedDescription.UTF8String ?: "?");
                return 0;
            }
            if (fragment && a->colors[0] == MTLPixelFormatRGB10A2Unorm && a->samples <= 1 && !a->depth && !a->stencil &&
                color_variants_on()) {
                int single = 1;
                for (int i = 1; i < 8; i++) if (a->colors[i]) single = 0;
                if (single) objc_setAssociatedObject(pipeline, &rgb10_descriptor_key, descriptor, OBJC_ASSOCIATION_RETAIN);
            }
            a->handle = hand_out(pipeline);
            a->ok = 1;
        }
    return 0;
}

// 13: a depth-stencil state. Compares are MTLCompareFunction values, the
// stencil operations MTLStencilOperation values (front, then back face:
// fail, depth fail, pass, compare).
struct depth_args { u64 compare, write, stencil, front[4], back[4], read_mask, write_mask, ok, handle; };
static NTSTATUS make_depth(void *p)
{
    struct depth_args *a = p;
    @autoreleasepool {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = (MTLCompareFunction)a->compare;
        d.depthWriteEnabled = a->write != 0;
        if (a->stencil) {
            MTLStencilDescriptor *faces[2] = {[MTLStencilDescriptor new], [MTLStencilDescriptor new]};
            const u64 *ops[2] = {a->front, a->back};
            for (int f = 0; f < 2; f++) {
                faces[f].stencilFailureOperation = (MTLStencilOperation)ops[f][0];
                faces[f].depthFailureOperation = (MTLStencilOperation)ops[f][1];
                faces[f].depthStencilPassOperation = (MTLStencilOperation)ops[f][2];
                faces[f].stencilCompareFunction = (MTLCompareFunction)ops[f][3];
                faces[f].readMask = (uint32_t)a->read_mask;
                faces[f].writeMask = (uint32_t)a->write_mask;
            }
            d.frontFaceStencil = faces[0];
            d.backFaceStencil = faces[1];
        }
        id<MTLDepthStencilState> state = [device newDepthStencilStateWithDescriptor:d];
        if (!state) return 0;
        a->handle = hand_out(state);
        a->ok = 1;
    }
    return 0;
}

// The command stream: 64-bit words, each command a header word (kind in
// bits 0-15, its length in words, header included, in bits 16-31) and its
// operands. Kinds (crates/gdk-gpu/src/metal/stream.rs keeps the same):
enum {
    K_DISPATCH = 1,  // pipeline, resource heap, sampler heap, tlab address, tlab bytes, groups x y z, threads x y z
    K_BARRIER = 2,   // (nothing): earlier writes are visible to later commands
    K_COPY = 3,      // source buffer, source offset, destination buffer, destination offset, bytes
    K_FILL = 4,      // buffer, offset, bytes, byte value
    K_PASS = 5,      // a render pass: 8 colours (texture, level | slice << 16, load | store << 8,
                     // clear red | green << 32, clear blue | alpha << 32, as float bits), depth
                     // (texture, level | slice << 16, load | store << 8, clear depth bits), stencil
                     // (texture, level | slice << 16, load | store << 8, clear value), width,
                     // height, samples, layers. Load: 0 load, 1 clear, 2 don't care. Store: 0
                     // store, 1 don't care.
    K_END_PASS = 6,  // (nothing)
    K_RENDER_PIPELINE = 7, // pipeline, depth-stencil state (0: none)
    K_RASTER = 8,    // cull, winding, fill, depth bias, slope, clamp (float bits), depth clip mode
    K_VIEWPORTS = 9, // count, then x | y << 32, width | height << 32, near | far << 32 (float bits) each
    K_SCISSORS = 10, // count, then x | y << 32, width | height << 32 each
    K_BLEND_COLOR = 11, // red | green << 32, blue | alpha << 32 (float bits)
    K_STENCIL_REF = 12, // front, back
    K_ARGS = 13,     // stage (0 vertex, 1 fragment, 2 mesh, 3 object), tlab address, tlab bytes, resource heap, sampler heap
    K_DRAW = 14,     // primitive, vertex start, vertex count, instances, base instance
    K_DRAW_INDEXED = 15, // primitive, index count, index type (0 16-bit, 1 32-bit), index buffer,
                     // index offset, instances, base vertex, base instance
    K_DRAW_MESH = 16, // groups x y z, threads per mesh group x y z
    K_UPLOAD = 17,   // buffer, offset, row bytes, image bytes, texture, level, slice, x, y, z, width, height, depth
    K_DOWNLOAD = 18, // texture, level, slice, x, y, z, width, height, depth, buffer, offset, row bytes, image bytes
    K_DRAW_GEOMETRY = 19, // through a kind 3 pipeline: index type (0 none, 1 16-bit, 2 32-bit), index
                     // buffer GPU address, count, instances, first vertex or index, base vertex,
                     // base instance, vertices per object group, triangles per mesh group, instances
                     // of the geometry program
    K_COPY_TEXTURE = 20, // source texture, slice, level, x, y, z, width, height, depth, destination
                     // texture, slice, level, x, y, z
    K_VERTEX_BUFFERS = 22, // count, then per buffer: the title's slot, buffer, offset, stride
    K_INDIRECT = 21, // ExecuteIndirect of one argument: kind (0 draw, 1 indexed draw, 2 dispatch, 3 mesh
                     // dispatch), records buffer, offset, stride, most records, count buffer (0: none),
                     // offset, the most groups in x; then a draw's primitive, an indexed draw's primitive,
                     // index type (0 16-bit, 1 32-bit), index buffer and offset, a dispatch's pipeline,
                     // resource heap, sampler heap, tlab address, tlab bytes, threads x y z, a mesh
                     // dispatch's threads x y z (16 operands in all)
    K_SYNC_DEPTH = 23, // mode (0 u16->d, 1 d->u16, 2 u32->d, 3 d->u32, 4 u8->s, 5 s->u8), src tex, dst tex, w, h
    K_CLEAR_UAV = 25, // mode (0 buf, 1..9 tex), handle, p2, p3, p4, v0|v1, v2|v3
    K_SPATIAL_UPSCALE = 27,
    K_TEMPORAL_UPSCALE = 28,
    K_RESOLVE = 29, // src tex, src_lvl | src_slc<<16, dst tex, dst_lvl | dst_slc<<16, format (0: src), flags (bit0: depth)
    K_METALFX_INTERPOLATE = 31, // flags, color, prev_color, depth, motion, ui, output, mv_scale, jitter, dt|near, far|fov, aspect, pad
    K_CLEAR_RECT = 32, // what (0 float, 1 unsigned, 2 signed colour; 4 | 1 depth | 2 stencil), target,
                     // level | first slice << 16, slices, v0 | v1 << 32 (depth bits | stencil << 32),
                     // v2 | v3 << 32, then per rectangle x | y << 32, width | height << 32
    K_RAY_KERNELS = 33, // arguments buffer, offset, buffer of a level's thread groups, offset, then per
                     // dispatch: kernel (RAY_*) | 1 << 8 (after a barrier) | 1 << 9 (a level's thread
                     // groups), threads
    K_RAY_BOTTOMS = 34, // corners buffer, scratch buffer, then per bottom-level structure to build: it,
                     // its triangles, their offset in the corners, its offset in the scratch
    K_RAY_TOP = 35,  // structure, most instances, instances buffer, offset, count buffer, offset,
                     // scratch buffer, offset
    K_COMMIT = 36,   // (nothing): what was recorded so far goes to the GPU as a command buffer of its own
    K_EXPAND_RECTS_INDIRECT = 26, // slot, src_buf, src_off, stride, max_rects (a record) | records << 32, elems_len, elems...
};
// Header bit 32 on K_BARRIER: texture-only barrier that cannot synchronize
// indirect argument buffers, so clamp look-ahead may batch across it while
// the barrier itself still executes at its exact stream position.
static const u64 K_BARRIER_NO_IND = 1ull << 32;
// Header bit 33 on K_BARRIER, outside a render pass: earlier writes are also
// visible at the other GPU addresses of the memory they went to, which no
// barrier or fence of Metal 3 gives (tools/macos/tests/two-addresses.sh).
static const u64 K_BARRIER_ADDRESSES = 1ull << 33;
// Header bit 32 on K_UPLOAD and K_DOWNLOAD: the copy is of a combined
// depth-stencil texture's stencil plane, not its depth plane.
static const u64 K_COPY_STENCIL_PLANE = 1ull << 32;
// Header bit 32 on K_DISPATCH and on K_INDIRECT of a dispatch: its GPU time
// goes to `timed_ring`, under the number in bits 33-40.
static const u64 K_TIMED = 1ull << 32;

// Indirect records are clamped on the GPU before they run, as the D3D12
// path clamps them (src/indirect-clamp.hlsl, the same rules): vertex and
// index counts to 2^24 (to none when too few for one primitive),
// instances to 2^26 vertex instances, groups to
// 65,535 a dimension (x up to `widest`) and 2^20 a dispatch, mesh
// dispatches one-dimensional (a record's y and z are no counts: it runs its
// x groups, one in y and z), and a budget of 2^27 vertex instances or
// threads per command buffer past which records run empty. Records past
// the count run empty too. The clamped records go to the command buffer's
// scratch, 20 bytes each (a budget word first); indirect draws are clamped
// before their render pass, so that nothing comes between its draws.
static const char *CLAMP_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "static uint clamped(device const uint *a, device uint *d, uint kind, uint widest, uint vertices, uint min_vertices) {\n"
    "    if (kind <= 1 || kind >= 4) {\n"
    "        uint indexed = (kind == 1 || kind == 5) ? 1u : 0u;\n"
    "        uint count = min(a[0], 1u << 24);\n"
    "        if (count < min_vertices) count = 0;\n"
    "        uint instances = min(a[1], (1u << 26) / max(count, 1u));\n"
    "        d[0] = count; d[1] = instances; d[2] = a[2]; d[3] = a[3]; d[4] = indexed ? a[4] : 0;\n"
    "        if (kind >= 4) {\n"
    "            uint gx = (count && instances && vertices) ? (count + vertices - 1u) / vertices : 0u;\n"
    "            d[5] = gx; d[6] = gx ? instances : 0u; d[7] = gx ? 1u : 0u;\n"
    "        }\n"
    "        return count * instances;\n"
    "    }\n"
    "    uint3 g = uint3(a[0], a[1], a[2]);\n"
    "    if (kind == 2) {\n"
    "        g = uint3(g.x <= widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));\n"
    "        if ((g.y != 0 && g.x > (1u << 20) / g.y) || (g.z != 0 && g.x * g.y > (1u << 20) / g.z)) g = uint3(0);\n"
    "    } else {\n"
    "        g = uint3(min(g.x, 65535u), 1u, 1u);\n"
    "    }\n"
    "    d[0] = g.x; d[1] = g.y; d[2] = g.z; d[3] = 0; d[4] = 0;\n"
    "    return g.x * g.y * g.z * (kind == 2 ? 64u : 128u);\n"
    "}\n"
    "struct ClampJob {\n"
    "    ulong in_gpu;\n"
    "    ulong count_gpu;\n"
    "    uint out_off, kind, stride, records, counted, widest, vertices, min_vertices;\n"
    "};\n"
    "kernel void clamp_batch(device const ClampJob *jobs [[buffer(0)]], device atomic_uint *budget [[buffer(1)]],\n"
    "                        device uchar *dest_base [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint lane [[thread_index_in_threadgroup]]) {\n"
    "    ClampJob r = jobs[tg];\n"
    "    device const uchar *args = (device const uchar *)r.in_gpu;\n"
    "    device const uint *count = (device const uint *)r.count_gpu;\n"
    "    device uint *dest = (device uint *)(dest_base + r.out_off);\n"
    "    threadgroup uint costs[64];\n"
    "    uint walked = r.counted ? min(r.records, count[0]) : r.records;\n"
    "    uint words = r.kind >= 4 ? 8u : 5u;\n"
    "    for (uint tile = 0; tile < (r.records + 63) / 64; tile++) {\n"
    "        uint record = tile * 64 + lane;\n"
    "        device uint *d = dest + record * words;\n"
    "        uint cost = 0;\n"
    "        if (record < walked) cost = clamped((device const uint *)(args + record * r.stride), d, r.kind, r.widest, r.vertices, r.min_vertices);\n"
    "        else if (record < r.records) {\n"
    "            for (uint j = 0; j < words; j++) d[j] = 0;\n"
    "        }\n"
    "        costs[lane] = cost;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lane == 0 && tile * 64 < walked) {\n"
    "            uint used = atomic_load_explicit(budget, memory_order_relaxed);\n"
    "            uint left = (1u << 27) - min(used, 1u << 27);\n"
    "            uint spent = 0;\n"
    "            for (uint i = 0; i < 64; i++) {\n"
    "                if (costs[i] > left) { costs[i] = 0xffffffffu; left = 0; } else { left -= costs[i]; spent += costs[i]; }\n"
    "            }\n"
    "            if (spent) atomic_fetch_add_explicit(budget, spent, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (costs[lane] == 0xffffffffu) {\n"
    "            d[0] = 0;\n"
    "            if (r.kind >= 4) { d[5] = 0; d[6] = 0; d[7] = 0; }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Compute kernels that sync a depth/stencil texture with its compute-writable twin
// (matching crates/gdk-gpu/src/twin.rs, including the 16-bit 0x37800080 scale).
// Apple Silicon forbids compute `access::write` on depth/stencil pixel formats, so
// twin -> depth/stencil copies go through a scratch buffer + MTLBlitCommandEncoder
// (with `u16_to_f32_buf` converting R16_UINT -> float32 for upgraded D16 -> Depth32Float).
static const char *SYNC_DEPTH_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void u16_to_f32_buf(texture2d<uint, access::read> s [[texture(0)]], device float *d [[buffer(0)]], constant uint &stride [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < s.get_width() && p.y < s.get_height()) d[p.y * stride + p.x] = float(s.read(p).x) * as_type<float>(0x37800080u);\n"
    "}\n"
    "kernel void depth_to_u16(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(uint(saturate(s.read(p).x) * 65535.0f + 0.5f), 0, 0, 0), p);\n"
    "}\n"
    "kernel void depth_to_u32(texture2d<float, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(as_type<uint>(s.read(p).x), 0, 0, 0), p);\n"
    "}\n"
    "kernel void u8_copy(texture2d<uint, access::read> s [[texture(0)]], texture2d<uint, access::write> d [[texture(1)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < d.get_width() && p.y < d.get_height()) d.write(uint4(s.read(p).x, 0, 0, 0), p);\n"
    "}\n";

static id<MTLComputePipelineState> sync_depth_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[4];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:SYNC_DEPTH_SOURCE] options:nil error:&e];
        static NSString *names[4] = {@"u16_to_f32_buf", @"depth_to_u16", @"depth_to_u32", @"u8_copy"};
        for (int i = 0; i < 4; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: sync_depth[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 4 ? made[mode] : nil;
}

// Serial-ring pool of private scratch MTLBuffers (never overwritten while in-flight on GPU).
static id<MTLBuffer> acquire_private_scratch(
    __strong id<MTLBuffer> *ring, u64 *serials, int cap_slots,
    u64 bytes, u64 done_serial, int *out_slot)
{
    *out_slot = -1;
    for (int i = 0; i < cap_slots; i++) {
        if (ring[i] && serials[i] <= done_serial && ring[i].length >= bytes) {
            *out_slot = i;
            return ring[i];
        }
    }
    u64 want = (bytes + 65535ull) & ~65535ull;
    if (want < (1ull << 20)) want = 1ull << 20;
    id<MTLBuffer> next = [device newBufferWithLength:want
                                             options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!next) return nil;
    for (int i = 0; i < cap_slots; i++) {
        if (!ring[i] || serials[i] <= done_serial) {
            ring[i] = next;
            *out_slot = i;
            break;
        }
    }
    return next;
}

// Compute kernels for ClearUnorderedAccessViewUint / Float (buffers & 2D/2DArray/3D textures).
static const char *CLEAR_UAV_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct ClearUavArgs { uint4 v; uint x0; uint y0; uint w; uint h; uint slices; uint channels; uint z0; uint _pad; };\n"
    "kernel void clear_buf_u32(device uint *dst [[buffer(0)]], constant ClearUavArgs &a [[buffer(1)]], uint id [[thread_position_in_grid]]) {\n"
    "    if (id < a.w) { uint ch = max(a.channels, 1u); dst[id] = a.v[id % ch]; }\n"
    "}\n"
    "kernel void clear_tex2d_f(texture2d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_u(texture2d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2d_i(texture2d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y));\n"
    "}\n"
    "kernel void clear_tex2da_f(texture2d_array<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_u(texture2d_array<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex2da_i(texture2d_array<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint2(a.x0 + p.x, a.y0 + p.y), p.z);\n"
    "}\n"
    "kernel void clear_tex3d_f(texture3d<float, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<float4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_u(texture3d<uint, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(a.v, uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void clear_tex3d_i(texture3d<int, access::write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) d.write(as_type<int4>(a.v), uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z));\n"
    "}\n"
    "kernel void scale_tex3d_f(texture3d<float, access::read_write> d [[texture(0)]], constant ClearUavArgs &a [[buffer(0)]], uint3 p [[thread_position_in_grid]]) {\n"
    "    if (p.x < a.w && p.y < a.h && p.z < a.slices) { uint3 c = uint3(a.x0 + p.x, a.y0 + p.y, a.z0 + p.z); d.write(d.read(c) * as_type<float>(a.v.x), c); }\n"
    "}\n";

// What the upscaling kernels share, ahead of their own source. They are built
// with fast math, under which the compiler may take it that no value is
// infinite or NaN and drop an isfinite(), so these look at the bits.
//
// pack_rgb9e5: negative, infinite and NaN channels are 0 and the rest is
// capped at 65408, after which bits order as the values do. The largest
// channel's exponent field gives the shared exponent; one that rounds up to
// 512 needs the next. Rounding is half up, done in integers: in floats, 0.5
// added to the number just below 0.5 makes 1.
static NSString *const MFX_SHARED_MSL =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
    "static inline float3 finite_or_zero(float3 v) {\n"
    "    return select(float3(0.0f), v, (as_type<uint3>(v) & 0x7f800000u) != 0x7f800000u);\n"
    "}\n"
    "static inline uint pack_rgb9e5(float3 v) {\n"
    "    uint3 bits = as_type<uint3>(v);\n"
    "    bits = select(uint3(0u), min(bits, 0x477f8000u), bits < 0x7f800000u);\n"
    "    uint e = uint(max(int(max3(bits.r, bits.g, bits.b) >> 23u) - 111, 0));\n"
    // 2 to the (25 - e): mantissas in halves, so that the last bit rounds.
    "    uint3 m = (uint3(as_type<float3>(bits) * as_type<float>((152u - e) << 23u)) + 1u) >> 1u;\n"
    "    if (max3(m.r, m.g, m.b) == 512u) {\n"
    "        e += 1u;\n"
    "        m = (uint3(as_type<float3>(bits) * as_type<float>((152u - e) << 23u)) + 1u) >> 1u;\n"
    "    }\n"
    "    return m.r | (m.g << 9u) | (m.b << 18u) | (e << 27u);\n"
    "}\n";

static id<MTLComputePipelineState> spatial_upscale_pipeline(int dst_rgb9e5)
{
    static id<MTLComputePipelineState> pipelines[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = [MFX_SHARED_MSL stringByAppendingString:@""
            "kernel void upscale(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<float,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(src.sample(s, uv), p); }\n"
            "kernel void upscale_rgb9e5(texture2d<float,access::sample> src [[texture(0)]],"
            "texture2d<uint,access::write> dst [[texture(1)]],constant uint4 &size [[buffer(0)]],"
            "uint2 p [[thread_position_in_grid]]) {"
            "if (any(p >= size.zw)) return;"
            "constexpr sampler s(coord::pixel, address::clamp_to_edge, filter::linear);"
            "float2 uv = clamp((float2(p)+0.5f)*float2(size.xy)/float2(size.zw), float2(0.5f), float2(size.xy)-0.5f);"
            "dst.write(uint4(pack_rgb9e5(src.sample(s, uv).rgb), 0u, 0u, 0u), p); }"];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[2] = { @"upscale", @"upscale_rgb9e5" };
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: spatial upscaler (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return pipelines[dst_rgb9e5 ? 1 : 0];
}

struct mfx_finish_args { uint32_t w, h; float sharpness, pad; };

static id<MTLComputePipelineState> mfx_finish_pipeline(int idx)
{
    static id<MTLComputePipelineState> pipelines[5];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *source = [MFX_SHARED_MSL stringByAppendingString:@""
            "struct Args { uint w; uint h; float sharpness; float pad; };\n"
            "static inline float luma(float3 v) { return dot(max(v, 0.0f), float3(0.2126f, 0.7152f, 0.0722f)); }\n"
            "static inline float3 to_perceptual(float3 v) { float3 c = max(finite_or_zero(v), 0.0f); return c / (1.0f + luma(c)); }\n"
            "static inline float3 from_perceptual(float3 v) { return v / max(1.0f - luma(v), 1e-4f); }\n"
            "static inline float3 cas_sample(texture2d<float, access::read> src, uint2 p, Args a) {\n"
            "    float3 c = src.read(p).rgb;\n"
            "    if (a.sharpness <= 0.001f) return c;\n"
            "    uint2 hi = uint2(a.w - 1u, a.h - 1u);\n"
            "    float3 tc = to_perceptual(c);\n"
            "    float3 tn = to_perceptual(src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb);\n"
            "    float3 ts = to_perceptual(src.read(uint2(p.x, min(p.y + 1u, hi.y))).rgb);\n"
            "    float3 tw = to_perceptual(src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb);\n"
            "    float3 te = to_perceptual(src.read(uint2(min(p.x + 1u, hi.x), p.y)).rgb);\n"
            "    float3 mn = min(tc, min(min(tn, ts), min(tw, te)));\n"
            "    float3 mx = max(tc, max(max(tn, ts), max(tw, te)));\n"
            "    float3 amp = sqrt(clamp(min(mn, 1.0f - mx) / max(mx, 1e-5f), 0.0f, 1.0f));\n"
            "    float3 wt = amp * (-0.125f * clamp(a.sharpness, 0.0f, 1.0f));\n"
            "    float3 out_t = clamp((tc + (tn + ts + tw + te) * wt) / (1.0f + 4.0f * wt), mn, mx);\n"
            "    return max(from_perceptual(out_t), 0.0f);\n"
            "}\n"
            "kernel void mfx_finish(texture2d<float, access::read> src [[texture(0)]],\n"
            "                       texture2d<float, access::write> dst [[texture(1)]],\n"
            "                       constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    float4 c = src.read(p);\n"
            "    dst.write(float4(cas_sample(src, p, a), c.a), p);\n"
            "}\n"
            "kernel void mfx_finish_rgb9e5(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<uint, access::write> dst [[texture(1)]],\n"
            "                              constant Args &a [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x >= a.w || p.y >= a.h) return;\n"
            "    dst.write(uint4(pack_rgb9e5(cas_sample(src, p, a)), 0u, 0u, 0u), p);\n"
            "}\n"
            "kernel void mfx_copy_exposure(texture2d<float, access::read> src [[texture(0)]],\n"
            "                              texture2d<half, access::write> dst [[texture(1)]],\n"
            "                              uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x != 0u || p.y != 0u) return;\n"
            "    float e = src.read(uint2(0u, 0u)).r;\n"
            "    if (as_type<uint>(e) - 1u >= 0x7f7fffffu) e = 1.0f;\n" // not above 0 and finite
            "    dst.write(half4(half(clamp(e, 1e-4f, 65504.0f)), 0.0h, 0.0h, 1.0h), uint2(0u, 0u));\n"
            "}\n"
            // The scaler's colour input without what it cannot use: infinite and
            // NaN channels and those below 0 are 0. By the bits, as above; -0 is
            // not counted. `Odd`: texels with a colour channel below 0, and not
            // finite, within `Args`: beside the part rendered the scaler reads
            // none.
            "struct Odd { atomic_uint below, open; };\n"
            "static inline float4 clean(float4 c, bool counts, device Odd &odd) {\n"
            "    uint4 b = as_type<uint4>(c);\n"
            "    bool4 open = (b & 0x7f800000u) == 0x7f800000u, below = b >= 0x80000000u && !open;\n"
            "    if (counts && any(open.xyz)) atomic_fetch_add_explicit(&odd.open, 1u, memory_order_relaxed);\n"
            "    if (counts && any(below.xyz && b.xyz != 0x80000000u)) atomic_fetch_add_explicit(&odd.below, 1u, memory_order_relaxed);\n"
            "    return as_type<float4>(select(min(b, 0x477fe000u), uint4(0u), open || below));\n" // at most 65504
            "}\n"
            "kernel void mfx_clean_colour(texture2d<float, access::read> src [[texture(0)]],\n"
            "                             texture2d<float, access::write> dst [[texture(1)]],\n"
            "                             constant Args &a [[buffer(0)]], device Odd &odd [[buffer(1)]],\n"
            "                             uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x < src.get_width() && p.y < src.get_height()) dst.write(clean(src.read(p), p.x < a.w && p.y < a.h, odd), p);\n"
            "}\n"
            "kernel void mfx_count_colour(texture2d<float, access::read> src [[texture(0)]],\n"
            "                             constant Args &a [[buffer(0)]], device Odd &odd [[buffer(1)]],\n"
            "                             uint2 p [[thread_position_in_grid]]) {\n"
            "    if (p.x < src.get_width() && p.y < src.get_height()) clean(src.read(p), p.x < a.w && p.y < a.h, odd);\n"
            "}\n"];
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
        NSString *names[5] = { @"mfx_finish", @"mfx_finish_rgb9e5", @"mfx_copy_exposure", @"mfx_clean_colour", @"mfx_count_colour" };
        for (int i = 0; i < 5; i++) {
            id<MTLFunction> f = [lib newFunctionWithName:names[i]];
            if (f) pipelines[i] = [device newComputePipelineStateWithFunction:f error:&error];
            if (!pipelines[i]) fprintf(stderr, "macbox_metal: mfx finish (%s): %s\n",
                names[i].UTF8String, error.localizedDescription.UTF8String ?: "?");
        }
    });
    return (idx >= 0 && idx < 5) ? pipelines[idx] : nil;
}

// Cached MetalFX scaler + private intermediate textures (guarded by submit_lock).
struct mfx_temporal_key {
    MTLPixelFormat color_fmt, depth_fmt, motion_fmt, reactive_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    uint64_t cfg_flags;
};
struct mfx_spatial_key {
    MTLPixelFormat color_fmt;
    NSUInteger in_w, in_h, out_w, out_h;
    MTLFXSpatialScalerColorProcessingMode mode;
};
static id<MTLFXTemporalScaler> mfx_temporal;
static struct mfx_temporal_key mfx_temporal_k;
static id<MTLFXSpatialScaler> mfx_spatial;
static struct mfx_spatial_key mfx_spatial_k;
static id<MTLTexture> mfx_out;
static NSUInteger mfx_out_w, mfx_out_h;
static MTLTextureUsage mfx_out_usage;
static id<MTLTexture> mfx_exp;
static id<MTLTexture> mfx_held_exp;

// MetalFX temporal upscaling needs a process with a valid code signature.
// Without one the Neural Engine refuses to compile the scaler's model. After
// that, under load, the scaler's command buffers have been seen to take about
// 4 s each and time out, and after a few such timeouts macOS ignores all of
// this process's work. Wine runs every program as its loader
// (lib/wine/x86_64-unix/wine), which setup.sh signs. csops has no public
// header: CS_OPS_STATUS is 0 and CS_VALID is 0x1.
extern int csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize);
// Set once two of its command buffers fail by themselves. After that, or once macOS took the GPU
// away, another could stall for seconds and then end the process, inside
// Apple's code for the Neural Engine.
static _Atomic int mfx_temporal_failed;
// Metal stopped this command buffer for a fault in another one's work.
static int fault_elsewhere(NSError *e)
{
    return e.code == MTLCommandBufferErrorInternal && [e.localizedDescription containsString:@"InnocentVictim"];
}
static int mfx_temporal_allowed(void)
{
    if (atomic_load(&mfx_temporal_failed) || atomic_load(&gpu_revoked)) return 0;
    static _Atomic int known = -1;
    int v = atomic_load(&known);
    if (v < 0) {
        uint32_t flags = 0;
        int ok = csops(getpid(), 0, &flags, sizeof(flags)) == 0 && (flags & 0x1u) != 0;
        int expect = -1;
        if (atomic_compare_exchange_strong(&known, &expect, ok) && !ok)
            fprintf(stderr, "macbox_metal: MetalFX temporal upscaling is off and spatial is used: this process has no valid code signature, "
                            "so the Neural Engine refuses the temporal scaler and the GPU would time out. The title still jitters its frames for temporal, "
                            "so the image shimmers. Run ./setup.sh to sign Wine's loader, or set MACBOX_FIDELITYFX_METALFX=spatial for a steady image.\n");
        v = ok;
    }
    return v;
}

static id<MTLTexture> ensure_mfx_out(NSUInteger w, NSUInteger h, MTLTextureUsage req_usage, NSMutableArray *cb_retain)
{
    MTLTextureUsage need = req_usage | MTLTextureUsageShaderRead;
    if (mfx_out && mfx_out_w == w && mfx_out_h == h && (mfx_out_usage & need) == need) return mfx_out;
    if (mfx_out) {
        [cb_retain addObject:mfx_out];
        note_churn(mfx_out, 1);
        os_unfair_lock_lock(&residency_lock);
        [residency removeAllocation:mfx_out];
        residency_removed++;
        os_unfair_lock_unlock(&residency_lock);
        mfx_out = nil;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = need;
    mfx_out = [device newTextureWithDescriptor:d];
    if (mfx_out) {
        make_resident(mfx_out);
        mfx_out_w = w;
        mfx_out_h = h;
        mfx_out_usage = need;
    }
    return mfx_out;
}

static id<MTLTexture> ensure_mfx_exp(void)
{
    if (mfx_exp) return mfx_exp;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    mfx_exp = [device newTextureWithDescriptor:d];
    if (mfx_exp) make_resident(mfx_exp);
    return mfx_exp;
}

// MACBOX_METALFX_CLAMP=1 (upscale flag bit 20): the scaler reads a copy of the
// colour with neither negative nor non-finite texels in this texture.
static id<MTLTexture> mfx_colour;
static u64 mfx_colour_w, mfx_colour_h, mfx_colour_fmt, mfx_colour_usage;

// Whether a colour of `format` can hold them (RGB9E5 and the normalised ones
// cannot).
static int mfx_colour_open(MTLPixelFormat format)
{
    return format == MTLPixelFormatRGBA16Float || format == MTLPixelFormatRGBA32Float || format == MTLPixelFormatRG11B10Float;
}

// How many the scaler was given (`Odd`), counted on up by the GPU: with the
// switch, or from MACBOX_METAL_STATS=2 on. nil if it cannot be made.
static id<MTLBuffer> mfx_odd(void)
{
    static id<MTLBuffer> odd;
    if (!odd) {
        odd = [device newBufferWithLength:8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (odd) {
            memset(odd.contents, 0, 8);
            make_resident(odd);
        }
    }
    return odd;
}
static u64 mfx_odd_inputs; // under `submit_lock`
static u64 mfx_odd_texels(u64 n[2])
{
    static uint32_t was[2];
    u64 inputs = mfx_odd_inputs;
    mfx_odd_inputs = 0;
    n[0] = n[1] = 0;
    if (!inputs) return 0;
    _Atomic uint32_t *at = mfx_odd().contents;
    for (int i = 0; i < 2; i++) {
        uint32_t is = atomic_load(&at[i]);
        n[i] = is - was[i];
        was[i] = is;
    }
    return inputs;
}

// The binary16 bits of `v`, a number within its normal range.
static uint16_t half_bits(float v)
{
    int e;
    float m = frexpf(v, &e); // 0.5 to 1; a mantissa that rounds up to 1024 carries into the exponent
    return (uint16_t)(((uint32_t)(e + 14) << 10) + (uint32_t)lrintf((2.0f * m - 1.0f) * 1024.0f));
}

// A 1x1 R16Float exposure texture holding `value`, for MACBOX_METALFX_EXPOSURE
// (upscale flag bits 32 to 63). MetalFX's auto exposure reduces the whole colour
// input to one value, so a single +Inf or NaN texel can black out the whole
// upscaled frame; a fixed exposure keeps the damage to that texel. One value a
// run (only tests change it, once the GPU is done with the last). nil if it
// cannot be made, in which case the caller keeps auto exposure.
static id<MTLTexture> ensure_mfx_held_exp(float value)
{
    static uint16_t holds;
    uint16_t half = half_bits(value);
    if (mfx_held_exp) {
        if (holds != half) [mfx_held_exp replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&half bytesPerRow:2];
        holds = half;
        return mfx_held_exp;
    }
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:1 height:1 mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    if (!t) return nil;
    [t replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&half bytesPerRow:2];
    make_resident(t);
    holds = half;
    mfx_held_exp = t;
    return mfx_held_exp;
}

struct clear_uav_args { uint32_t v[4]; uint32_t x0, y0, w, h, slices, channels, z0, _pad; };

static id<MTLComputePipelineState> clear_uav_pipeline(u64 mode)
{
    static id<MTLComputePipelineState> made[11];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_UAV_SOURCE] options:nil error:&e];
        static NSString *names[11] = {
            @"clear_buf_u32",
            @"clear_tex2d_f", @"clear_tex2d_u", @"clear_tex2d_i",
            @"clear_tex2da_f", @"clear_tex2da_u", @"clear_tex2da_i",
            @"clear_tex3d_f", @"clear_tex3d_u", @"clear_tex3d_i",
            @"scale_tex3d_f"
        };
        for (int i = 0; i < 11; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: clear_uav[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return mode < 11 ? made[mode] : nil;
}

// K_CLEAR_RECT: a clear of part of a target that no compute clear can write
// (an sRGB view, several samples, no shader write, depth or stencil). One
// triangle over the whole pass, cut to each rectangle by the scissor, writes
// the value: a colour as floats or as the integers the caller made of it, or
// a depth, with the stencil by its reference value.
static const char *CLEAR_RECT_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct Corner { float4 at [[position]]; };\n"
    "struct Depth { float value [[depth(any)]]; };\n"
    "vertex Corner whole_pass(uint i [[vertex_id]]) {\n"
    "    return { float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.0, 1.0) };\n"
    "}\n"
    "fragment float4 fill_float(constant float4 &v [[buffer(0)]]) { return v; }\n"
    "fragment uint4 fill_unsigned(constant uint4 &v [[buffer(0)]]) { return v; }\n"
    "fragment int4 fill_signed(constant int4 &v [[buffer(0)]]) { return v; }\n"
    "fragment Depth fill_depth(constant float4 &v [[buffer(0)]]) { return { v.x }; }\n";

static int has_stencil_plane(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatDepth24Unorm_Stencil8;
}

// The pipeline that writes `what` (K_CLEAR_RECT) into targets of `format`
// and `samples`, made at its first use and kept; nil, said once, where Metal
// makes none. Called under the submit lock.
static id<MTLRenderPipelineState> clear_rect_pipeline(u64 what, MTLPixelFormat format, NSUInteger samples)
{
    static NSMutableDictionary<NSNumber *, id> *made;
    static id<MTLLibrary> library;
    if (!made) made = [NSMutableDictionary new];
    u64 fill = what & 4 ? 3 : what;
    NSNumber *key = @((u64)format | (u64)samples << 32 | fill << 48);
    id state = made[key];
    if (!state) {
        NSError *e = nil;
        if (!library) library = [device newLibraryWithSource:[NSString stringWithUTF8String:CLEAR_RECT_SOURCE] options:nil error:&e];
        if (library) {
            static NSString *const fills[4] = { @"fill_float", @"fill_unsigned", @"fill_signed", @"fill_depth" };
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [library newFunctionWithName:@"whole_pass"];
            d.fragmentFunction = [library newFunctionWithName:fills[fill]];
            d.rasterSampleCount = samples;
            if (fill == 3) {
                d.depthAttachmentPixelFormat = format;
                if (has_stencil_plane(format)) d.stencilAttachmentPixelFormat = format;
            } else {
                d.colorAttachments[0].pixelFormat = format;
            }
            state = compile_with_retry("rectangle clear", &e, ^id(NSError **err) {
                return [device newRenderPipelineStateWithDescriptor:d error:err];
            });
        }
        if (!state)
            fprintf(stderr, "macbox_metal: no pipeline clears rectangles of format %lu, %lu samples: these clears are dropped: %s\n",
                    (unsigned long)format, (unsigned long)samples, e.localizedDescription.UTF8String ?: "?");
        made[key] = state ?: (id)[NSNull null];
    }
    return state == (id)[NSNull null] ? nil : state;
}

// The depth-stencil state of a rectangle clear: `planes` 1 writes the depth,
// 2 replaces the stencil with the reference value. Under the submit lock.
static id<MTLDepthStencilState> clear_rect_planes(u64 planes)
{
    static id<MTLDepthStencilState> made[4];
    if (!made[planes & 3]) {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionAlways;
        d.depthWriteEnabled = (planes & 1) != 0;
        if (planes & 2) {
            MTLStencilDescriptor *s = [MTLStencilDescriptor new];
            s.stencilCompareFunction = MTLCompareFunctionAlways;
            s.depthStencilPassOperation = MTLStencilOperationReplace;
            d.frontFaceStencil = s;
            d.backFaceStencil = s;
        }
        made[planes & 3] = [device newDepthStencilStateWithDescriptor:d];
    }
    return made[planes & 3];
}

// Compute kernels for GPU-side indirect RECTANGLE_LIST vertex expansion (3 corners -> 6 triangle vertices).
static const char *EXPAND_RECTS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RectExpandParams {\n"
    "    uint stride; uint max_rects; uint elems_len; uint indexed; uint src_verts;\n"
    "    uint elem_off[16]; uint elem_kind[16]; uint elem_n[16];\n"
    "};\n"
    "struct RectRewriteParams { uint max_rects; uint is_indexed; };\n"
    "static inline uint elem_bytes(uint k) { return k == 0 ? 4u : ((k == 1 || k == 2 || k == 4) ? 2u : 1u); }\n"
    "static inline float read_comp(const device uchar *p, uint k) {\n"
    "    if (k == 0) { uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); return as_type<float>(u); }\n"
    "    if (k == 1) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(as_type<half>(u)); }\n"
    "    if (k == 2) { ushort u = ushort(p[0]) | (ushort(p[1]) << 8); return float(u) / 65535.0f; }\n"
    "    if (k == 3) { return float(p[0]) / 255.0f; }\n"
    "    if (k == 4) { short s = as_type<short>(ushort(uint(p[0]) | (uint(p[1]) << 8))); return max(float(s) / 32767.0f, -1.0f); }\n"
    "    char s = as_type<char>(p[0]); return max(float(s) / 127.0f, -1.0f);\n"
    "}\n"
    "static inline void write_comp(device uchar *p, uint k, float v) {\n"
    "    if (k == 0) { uint u = as_type<uint>(v); p[0]=u&255; p[1]=(u>>8)&255; p[2]=(u>>16)&255; p[3]=(u>>24)&255; }\n"
    "    else if (k == 1) { ushort u = as_type<ushort>(half(v)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 2) { ushort u = ushort(rint(clamp(v, 0.0f, 1.0f) * 65535.0f)); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else if (k == 3) { p[0] = uchar(rint(clamp(v, 0.0f, 1.0f) * 255.0f)); }\n"
    "    else if (k == 4) { ushort u = as_type<ushort>(short(rint(clamp(v, -1.0f, 1.0f) * 32767.0f))); p[0]=u&255; p[1]=(u>>8)&255; }\n"
    "    else { p[0] = as_type<uchar>(char(rint(clamp(v, -1.0f, 1.0f) * 127.0f))); }\n"
    "}\n"
    "static inline uint fetch_index(const device uchar *ib, uint idx, uint indexed, int base_v, uint max_v) {\n"
    "    uint raw = (indexed == 2u)\n"
    "        ? (uint(ib[idx*4u]) | (uint(ib[idx*4u+1u]) << 8) | (uint(ib[idx*4u+2u]) << 16) | (uint(ib[idx*4u+3u]) << 24))\n"
    "        : (uint(ib[idx*2u]) | (uint(ib[idx*2u+1u]) << 8));\n"
    "    int v = int(raw) + base_v;\n"
    "    return uint(clamp(v, 0, max(int(max_v) - 1, 0)));\n"
    "}\n"
    "kernel void expand_rects_indirect(\n"
    "    const device uint *all_args [[buffer(0)]],\n"
    "    const device uchar *src [[buffer(1)]],\n"
    "    device uchar *dst [[buffer(2)]],\n"
    "    constant RectExpandParams &p [[buffer(3)]],\n"
    "    const device uchar *ib [[buffer(4)]],\n"
    "    uint2 gid [[thread_position_in_grid]]\n"
    ") {\n"
    // One row of threads a record; each record's vertices follow the last's.
    "    uint rid = gid.x, rec = gid.y;\n"
    "    const device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, p.max_rects);\n"
    "    if (rid >= rects || p.stride == 0 || p.src_verts == 0) return;\n"
    "    uint start_i = args[2];\n"
    "    uint v0, v1, v2;\n"
    "    if (p.indexed == 0u) {\n"
    "        uint last = p.src_verts - 1u;\n"
    "        v0 = min(start_i + rid * 3u, last);\n"
    "        v1 = min(v0 + 1u, last);\n"
    "        v2 = min(v0 + 2u, last);\n"
    "    } else {\n"
    "        int bv = as_type<int>(args[3]);\n"
    "        v0 = fetch_index(ib, start_i + rid * 3u, p.indexed, bv, p.src_verts);\n"
    "        v1 = fetch_index(ib, start_i + rid * 3u + 1u, p.indexed, bv, p.src_verts);\n"
    "        v2 = fetch_index(ib, start_i + rid * 3u + 2u, p.indexed, bv, p.src_verts);\n"
    "    }\n"
    "    uint s0 = v0 * p.stride;\n"
    "    uint s1 = v1 * p.stride;\n"
    "    uint s2 = v2 * p.stride;\n"
    "    uint right = 1u;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        if (k <= 1u && n >= 2u && off + 2u * eb <= p.stride) {\n"
    "            float2 q0 = float2(read_comp(src + s0 + off, k), read_comp(src + s0 + off + eb, k));\n"
    "            float2 q1 = float2(read_comp(src + s1 + off, k), read_comp(src + s1 + off + eb, k));\n"
    "            float2 q2 = float2(read_comp(src + s2 + off, k), read_comp(src + s2 + off + eb, k));\n"
    "            float d0 = abs(dot(q1 - q0, q2 - q0));\n"
    "            float d1 = abs(dot(q0 - q1, q2 - q1));\n"
    "            float d2 = abs(dot(q0 - q2, q1 - q2));\n"
    "            right = (d0 <= d1 && d0 <= d2) ? 0u : ((d1 <= d2) ? 1u : 2u);\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "    uint a = (right + 2u) % 3u, b = (right + 1u) % 3u;\n"
    "    uint sv[3] = { s0, s1, s2 };\n"
    "    uint map[6] = { 0u, 1u, 2u, a, b, a };\n"
    "    uint db = (rec * p.max_rects + rid) * 6u * p.stride;\n"
    "    for (uint slot = 0; slot < 6u; slot++) {\n"
    "        uint sp = sv[map[slot]], dp = db + slot * p.stride;\n"
    "        for (uint i = 0; i < p.stride; i++) dst[dp + i] = src[sp + i];\n"
    "    }\n"
    "    uint d5 = db + 5u * p.stride;\n"
    "    for (uint e = 0; e < p.elems_len; e++) {\n"
    "        uint k = p.elem_kind[e], off = p.elem_off[e], n = p.elem_n[e];\n"
    "        uint eb = elem_bytes(k);\n"
    "        uint inside = (off < p.stride) ? ((p.stride - off) / eb) : 0u;\n"
    "        uint cnt = min(n, inside);\n"
    "        for (uint c = 0; c < cnt; c++) {\n"
    "            uint co = off + c * eb;\n"
    "            float va = read_comp(src + sv[a] + co, k);\n"
    "            float vb = read_comp(src + sv[b] + co, k);\n"
    "            float vr = read_comp(src + sv[right] + co, k);\n"
    "            write_comp(dst + d5 + co, k, va + vb - vr);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void rewrite_rect_indirect(device uint *all_args [[buffer(0)]], constant RectRewriteParams &rw [[buffer(1)]],\n"
    "                                  uint rec [[thread_position_in_grid]]) {\n"
    "    device uint *args = all_args + rec * 5u;\n"
    "    uint rects = min(args[0] / 3u, rw.max_rects);\n"
    "    args[0] = rects * 6u;\n"
    "    args[2] = rec * rw.max_rects * 6u;\n"
    "    if (rw.is_indexed != 0u) args[3] = args[4];\n"
    "}\n";

struct rect_expand_params {
    uint32_t stride, max_rects, elems_len, indexed, src_verts;
    uint32_t elem_off[16], elem_kind[16], elem_n[16];
};
struct rect_rewrite_params { uint32_t max_rects, is_indexed; };

static id<MTLComputePipelineState> expand_rects_pipeline(int rewrite)
{
    static id<MTLComputePipelineState> made[2];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:EXPAND_RECTS_SOURCE] options:nil error:&e];
        static NSString *names[2] = {@"expand_rects_indirect", @"rewrite_rect_indirect"};
        for (int i = 0; i < 2; i++) {
            id<MTLFunction> f = [l newFunctionWithName:names[i]];
            made[i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!made[i]) fprintf(stderr, "macbox_metal: expand_rects[%d] failed: %s\n", i, e.localizedDescription.UTF8String ?: "?");
        }
    });
    return made[rewrite ? 1 : 0];
}

static id<MTLComputePipelineState> clamp_batch_pipeline(void)
{
    static id<MTLComputePipelineState> made;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *e = nil;
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&e];
        id<MTLFunction> f = [l newFunctionWithName:@"clamp_batch"];
        made = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!made) fprintf(stderr, "macbox_metal: indirect clamp did not build: %s\n", e.localizedDescription.UTF8String ?: "?");
    });
    return made;
}

struct clamp_job {
    u64 in_gpu;
    u64 count_gpu;
    uint32_t out_off, kind, stride, records, counted, widest, vertices, min_vertices;
};
_Static_assert(sizeof(struct clamp_job) == 48, "clamp_job must match MSL ClampJob (48 bytes)");

// The vertices of one whole primitive. A draw of fewer draws nothing, but
// with millions of instances such a draw has hung the GPU and lost its
// command buffer (srt-macbox), so none is encoded.
static u64 primitive_vertices(u64 type)
{
    switch (type) {
    case MTLPrimitiveTypeLine:
    case MTLPrimitiveTypeLineStrip: return 2;
    case MTLPrimitiveTypeTriangle:
    case MTLPrimitiveTypeTriangleStrip: return 3;
    default: return 1;
    }
}

// Dispatches `n_jobs` clamp_job entries written at `scratch + jobs_off`.
static void dispatch_clamp_batch(id<MTLComputeCommandEncoder> compute, id<MTLBuffer> scratch, u64 jobs_off, u64 n_jobs)
{
    id<MTLComputePipelineState> p = clamp_batch_pipeline();
    if (!p || !scratch || !n_jobs) return;
    [compute setComputePipelineState:p];
    [compute setBuffer:scratch offset:jobs_off atIndex:0];
    [compute setBuffer:scratch offset:0 atIndex:1];
    [compute setBuffer:scratch offset:0 atIndex:2];
    [compute dispatchThreadgroups:MTLSizeMake(n_jobs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// MACBOX_HW_RAYS: compute kernels that read the console's ray-tracing trees
// in title memory and write what Metal's acceleration structures are built
// from (crates/gdk-gpu/src/metal/rays.rs says how they follow each other and
// has the same structs; node formats: crates/gdk-shader/src/emit/lower/bvh.rs).
// A tree is walked from its root in passes of a few levels, all trees of a
// batch together. Every loop is bounded, whatever memory holds.
static const char *RAYS_SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "constant uint NONE = 0xffffffffu, LEAF = 0x1fffffffu, PAIR = 0x80000000u, NO_ROOT = 0x3fffffffu;\n"
    "// Why a structure cannot be used (metal/rays.rs, WHY): a bit each.\n"
    "constant uint UNKNOWN = 1, STALE = 2, OVERFLOW = 4, LEVELS = 8, UNNAMED = 16, SPLIT = 32, MATRIX = 64, ODD = 128, PART = 512, OUTSIDE = 1024, OLD = 2048;\n"
    "struct Args {\n"
    "    ulong table, entries;               // a view heap twin's page table and entries\n"
    "    ulong data;                         // the ray data\n"
    "    ulong dir, recs, live, stamps, names, owners, stats;    // the book, kept for the run\n"
    "    ulong jobs, groups;                 // this recording's\n"
    "    ulong tail, counts, queue, corners, leaves, best, desc, made;   // scratch\n"
    "    uint queue_most, dir_mask, frame, kind;\n"
    "    uint k, generation, slot, serial, rows, rows_most, forgets, pad;\n"
    "    ulong looks;\n"
    "};\n"
    "struct Job { ulong va, as; uint slot0, most, nodes_most, leaves, rec, structure, serial, flags; };\n"
    "// Of `flags` (metal/rays.rs): memory with a second buffer, corners are held\n"
    "// against the root box, taken whatever falls out, built again by us; of a\n"
    "// look, that the tree is a top level, and from bit 8 which look it is.\n"
    "constant uint DOUBLED = 1, GUARD = 2, TAKE = 4, AGAIN = 8, TOP = 16;\n"
    "// Beside the number in `outside`: more than a few, and taken in spite of it.\n"
    "constant uint MANY = 1u << 31, CHECK = 1u << 30;\n"
    "struct Rec { ulong as; uint base, leaves, structure, serial, root, print, count, why, reach, outside; };\n"
    "struct Tail { atomic_uint tail; uint start, end, pad; uint groups[3]; uint pad2; };\n"
    "struct Count { atomic_uint leaves, nodes, why, reach, walked, outside, hash; uint root; packed_float3 lo; uint boxed; packed_float3 hi; uint pad; };\n"
    "struct Owner { uint allowed, now, reach, why; };\n"
    "struct Look { uint number, state, before, after, root, pad[3]; };\n"
    "struct Forget { uint kind, index, generation, why; };\n"
    "struct Miss { uint number, reading, lack, base, node, low, high, row; };\n"
    "struct Row { uint node, root, low, high, leaves, mask, index, pad; };\n"
    "struct Top { uint low, high, root, rows, count, slot, serial, pad; };\n"
    "// MTLIndirectAccelerationStructureInstanceDescriptor, its matrix in rows.\n"
    "struct Desc { packed_float4 m[3]; uint options, mask, functions, user; packed_uint2 as; };\n"
    "static_assert(sizeof(Args) == 216 && sizeof(Job) == 48 && sizeof(Rec) == 48 && sizeof(Count) == 64 && sizeof(Look) == 32 && sizeof(Desc) == 72 && sizeof(Miss) == 32, \"metal/rays.rs has the same\");\n"
    "// Words of a top level's bits, one a structure; box nodes one lane walks in\n"
    "// a pass (three whole levels under one).\n"
    "constant uint NAMES = 2048, AT_ONCE = 21;\n"
    "// Past any world; the squares of what is nearer are still numbers.\n"
    "constant float FAR = 1e18f;\n"
    "#define A constant Args &a [[buffer(0)]]\n"
    "#define AT(T, p) ((device T *)(p))\n"
    "#define LOAD(x) atomic_load_explicit(&(x), memory_order_relaxed)\n"
    "#define STORE(x, v) atomic_store_explicit(&(x), (v), memory_order_relaxed)\n"
    "#define ADD(x, v) atomic_fetch_add_explicit(&(x), (v), memory_order_relaxed)\n"
    "#define OR(x, v) atomic_fetch_or_explicit(&(x), (v), memory_order_relaxed)\n"
    "\n"
    "// 64 bytes of title memory at a multiple of 64, through the page table; 0\n"
    "// where it names nothing. (A longer node can lie in two wraps.)\n"
    "static device const uint *block(constant Args &a, ulong va) {\n"
    "    if (va >> 40) return 0;\n"
    "    device const uint *t = AT(const uint, a.table);\n"
    "    uint b = t[uint(va >> 28)];\n"
    "    if (!b) return 0;\n"
    "    uint2 e = AT(const uint2, a.table + 16384)[b * 4096 + (uint(va >> 16) & 4095)];\n"
    "    device const ulong *h = AT(const ulong, a.entries + ulong(e.x) * 24);\n"
    "    uint len = uint(h[2]), off = uint(va) - e.y;\n"
    "    ulong g = h[0];\n"
    "    return g && len >= 64 && off <= len - 64 ? AT(const uint, g + off) : 0;\n"
    "}\n"
    "static ulong node_at(ulong base, uint p) { return base + (ulong(p & ~7u) << 3); }\n"
    "// For the log (metal/rays.rs, Miss): `va`, of node `p` of the tree at `base`,\n"
    "// cannot be read. Kept while there is room; the host takes them each frame.\n"
    "static void miss(constant Args &a, uint reading, ulong base, uint p, ulong va, uint row) {\n"
    "    if (a.kind == 2) return;    // a look may find anything\n"
    "    device atomic_uint *s = AT(atomic_uint, a.stats);\n"
    "    uint n = ADD(s[48], 1), lack = 1;\n"
    "    if (n - LOAD(s[49]) >= 16) return;\n"
    "    if (!(va >> 40)) {\n"
    "        uint b = AT(const uint, a.table)[uint(va >> 28)];\n"
    "        uint e = b ? AT(const uint2, a.table + 16384)[b * 4096 + (uint(va >> 16) & 4095)].x : 0;\n"
    "        lack = !b ? 2 : !AT(const ulong, a.entries + ulong(e) * 24)[0] ? 3 : block(a, va) ? 0 : 4;\n"
    "    }\n"
    "    AT(Miss, a.stats + 512)[n % 16] = Miss{n + 1, reading, lack, uint(base >> 8), p, uint(va), uint(va >> 32), row};\n"
    "}\n"
    "// Bytes 64 `k` on of node `p`, or 0 as `block`, which is said (`reading`:\n"
    "// metal/rays.rs, READING; `row`: the instance node that led there).\n"
    "static device const uint *node(constant Args &a, ulong base, uint p, uint k, uint reading, uint row) {\n"
    "    ulong va = node_at(base, p) + 64 * k;\n"
    "    device const uint *w = block(a, va);\n"
    "    if (!w) miss(a, reading, base, p, va, row);\n"
    "    return w;\n"
    "}\n"
    "static bool is_box(uint p) { return (p & 6) == 4; }\n"
    "// Where node `p` ends, in units of 64 bytes from its tree's start.\n"
    "static uint end_of(uint p) { return (p >> 3) + ((p & 7) == 5 || (p & 7) == 6 ? 2 : 1); }\n"
    "// The words of the box or triangle node `p`, mixed; false: not named.\n"
    "static bool print_of(constant Args &a, ulong base, uint p, uint reading, uint row, thread uint &print) {\n"
    "    uint h = 2166136261u;\n"
    "    for (uint k = 0; k < ((p & 7) == 5 ? 2u : 1u); k++) {\n"
    "        device const uint *w = node(a, base, p, k, reading, row);\n"
    "        if (!w) return false;\n"
    "        for (uint i = 0; i < 16; i++) h = (h ^ w[i]) * 16777619u;\n"
    "    }\n"
    "    print = h;\n"
    "    return true;\n"
    "}\n"
    "// The leaf words of triangle pointer `p`: two where its node holds two\n"
    "// triangles and a walk given the first goes on to the second by itself.\n"
    "static uint leaf_words(constant Args &a, ulong base, uint p, thread uint *l, thread uint &why) {\n"
    "    if ((p & 7) == 0) {\n"
    "        device const uint *w = node(a, base, p, 0, 1, NONE);\n"
    "        if (!w) { why |= UNNAMED; return 0; }\n"
    "        if (w[12] & 0x80) { l[0] = p | PAIR; l[1] = p | 1 | PAIR; return 2; }\n"
    "    }\n"
    "    l[0] = p;\n"
    "    return 1;\n"
    "}\n"
    "// The tree `r` tells of is another from here on: a standing top level that\n"
    "// names its structure has boxes, and perhaps triangles, that are no longer\n"
    "// the nodes', so its walks read those until it is built again. (`why`: for\n"
    "// the host, which builds it again with the tree.)\n"
    "static void strike(constant Args &a, Rec r, uint why = 0) {\n"
    "    uint s = r.structure;\n"
    "    if (!r.serial || AT(const uint, a.live)[s] != r.serial) return;\n"
    "    for (uint k = 0; k < 16; k++) {\n"
    "        device atomic_uint *names = AT(atomic_uint, a.names) + k * NAMES;\n"
    "        if (!(LOAD(names[s / 32]) >> (s % 32) & 1)) continue;\n"
    "        if (atomic_exchange_explicit(AT(atomic_uint, a.data + 64) + k * 8 + 2, 0, memory_order_relaxed)) ADD(AT(atomic_uint, a.stats)[42], 1);\n"
    "        if (why) AT(Owner, a.owners)[k].why = why;\n"
    "        // What it names is no longer held for it.\n"
    "        for (uint w = 0; w < NAMES; w++) STORE(names[w], 0);\n"
    "    }\n"
    "}\n"
    "static uint mix(device const uint *w, uint h) {\n"
    "    for (uint i = 0; i < 16; i++) h = (h ^ w[i]) * 16777619u;\n"
    "    return h;\n"
    "}\n"
    "// For a look: node `p` as a number to add up, whatever order nodes come in.\n"
    "static uint words_of(constant Args &a, ulong base, uint p, thread uint &why) {\n"
    "    uint h = 2166136261u;\n"
    "    for (uint k = 0; k < ((p & 7) == 5 || (p & 7) == 6 ? 2u : 1u); k++) {\n"
    "        device const uint *w = block(a, node_at(base, p) + 64 * k);\n"
    "        if (!w) { why |= UNNAMED; return 0; }\n"
    "        h = mix(w, h);\n"
    "    }\n"
    "    return h * (2 * p + 1);\n"
    "}\n"
    "// The box round everything a walk can come to from box node `root`: false\n"
    "// where it has none. A walk never enters a child whose box is NaN or the\n"
    "// wrong way round, so such a child adds nothing.\n"
    "static bool root_box(constant Args &a, ulong base, uint root, thread float3 &lo, thread float3 &hi) {\n"
    "    bool wide = (root & 7) == 5, any = false;\n"
    "    device const uint *w = block(a, node_at(base, root)), *x = wide ? block(a, node_at(base, root) + 64) : w;\n"
    "    if (!w || !x) return false;\n"
    "    lo = float3(INFINITY); hi = float3(-INFINITY);\n"
    "    for (uint k = 0; k < 4; k++) {\n"
    "        if (w[k] == NONE) continue;\n"
    "        float3 p, q;\n"
    "        if (wide) {\n"
    "            float f[6];\n"
    "            for (uint n = 0; n < 6; n++) { uint i = 4 + 6 * k + n; f[n] = as_type<float>(i < 16 ? w[i] : x[i - 16]); }\n"
    "            p = float3(f[0], f[1], f[2]); q = float3(f[3], f[4], f[5]);\n"
    "        } else {\n"
    "            float2 f = float2(as_type<half2>(w[4 + 3 * k])), g = float2(as_type<half2>(w[5 + 3 * k])), h = float2(as_type<half2>(w[6 + 3 * k]));\n"
    "            p = float3(f, g.x); q = float3(g.y, h);\n"
    "        }\n"
    "        if (!all(p <= q)) continue;\n"
    "        lo = min(lo, p); hi = max(hi, q); any = true;\n"
    "    }\n"
    "    // Room for a builder that rounds: a hundredth of its size, and what half\n"
    "    // floats are off by where it lies.\n"
    "    float3 room = 0.01f * length(hi - lo) + 1e-3f * max(abs(lo), abs(hi));\n"
    "    lo -= room; hi += room;\n"
    "    return any;\n"
    "}\n"
    "static device uint *leaves_of(constant Args &a, thread const Job &b) { return AT(uint, a.kind ? a.leaves : a.data + b.leaves); }\n"
    "\n"
    "kernel void rays_begin(A) {\n"
    "    device Tail &t = *AT(Tail, a.tail);\n"
    "    STORE(t.tail, 0);\n"
    "    t.start = t.end = 0;\n"
    "}\n"
    "kernel void rays_seed(A, uint j [[thread_position_in_grid]]) {\n"
    "    Job b = AT(const Job, a.jobs)[j];\n"
    "    uint why = 0, root = NONE, print = 0, count = 0, nodes = 0, hash = 0, l[2];\n"
    "    bool top = a.kind == 1 || (a.kind == 2 && (b.flags & TOP)), boxed = false;\n"
    "    float3 lo = 0, hi = 0;\n"
    "    device const uint *h = block(a, b.va);\n"
    "    if (!h) { why = UNNAMED; miss(a, top ? 2 : 0, b.va, NONE, b.va, NONE); }\n"
    "    else if (h[12] == NONE) why = ODD;\n"
    "    else {\n"
    "        root = h[12] & LEAF;\n"
    "        if (!print_of(a, b.va, root, top ? 2 : 0, NONE, print)) why = UNNAMED;\n"
    "        else if (is_box(root)) {\n"
    "            uint at = ADD(AT(Tail, a.tail)->tail, 1);\n"
    "            if (at < a.queue_most) AT(uint2, a.queue)[at] = uint2(j, root); else why = OVERFLOW;\n"
    "            nodes = 1;\n"
    "            boxed = a.kind == 0 && (b.flags & GUARD) && root_box(a, b.va, root, lo, hi);\n"
    "            if (a.kind == 0 && (b.flags & GUARD) && !boxed) ADD(AT(atomic_uint, a.stats)[54], 1);\n"
    "        } else if (!top && (root & 7) < 4) {\n"
    "            count = leaf_words(a, b.va, root, l, why);\n"
    "            for (uint k = 0; k < count && k < b.most && a.kind == 0; k++) leaves_of(a, b)[k] = l[k];\n"
    "            hash = print;\n"
    "        } else why = ODD;\n"
    "    }\n"
    "    device Count &c = AT(Count, a.counts)[j];\n"
    "    STORE(c.outside, 0); STORE(c.hash, hash); c.root = print; c.lo = lo; c.hi = hi; c.boxed = boxed;\n"
    "    STORE(c.leaves, count); STORE(c.nodes, nodes); STORE(c.walked, 0); STORE(c.why, why); STORE(c.reach, root == NONE ? 2 : max(2u, end_of(root)));\n"
    "    if (a.kind == 0) strike(a, AT(const Rec, a.recs)[b.rec]);\n"
    "    if (a.kind == 0) AT(Rec, a.recs)[b.rec] = Rec{b.as, uint(b.va >> 8), b.leaves, b.structure, b.serial, root, print, 0, UNKNOWN, 0, 0};\n"
    "    if (a.kind == 1) AT(uint, a.made)[1] = root;\n"
    "}\n"
    "// The next level: what was put on the queue since the last one.\n"
    "kernel void rays_step(A) {\n"
    "    device Tail &t = *AT(Tail, a.tail);\n"
    "    uint to = min(LOAD(t.tail), a.queue_most);\n"
    "    t.start = t.end; t.end = to;\n"
    "    t.groups[0] = (to - t.start + 31) / 32; t.groups[1] = t.groups[2] = 1;\n"
    "}\n"
    "// A lane goes on down from its node, nearest nodes first, and leaves the rest\n"
    "// for the next pass.\n"
    "kernel void rays_walk(A, uint i [[thread_position_in_grid]]) {\n"
    "    device Tail &t = *AT(Tail, a.tail);\n"
    "    uint at = t.start + i;\n"
    "    if (at >= t.end) return;\n"
    "    uint2 q = AT(const uint2, a.queue)[at];\n"
    "    Job b = AT(const Job, a.jobs)[q.x];\n"
    "    device Count &c = AT(Count, a.counts)[q.x];\n"
    "    uint todo[4 * AT_ONCE + 1], all = 1, done = 0, why = 0, reach = 0, hash = 0;\n"
    "    bool look = a.kind == 2, top = a.kind == 1 || (look && (b.flags & TOP));\n"
    "    todo[0] = q.y;\n"
    "    while (done < all && done < AT_ONCE) {\n"
    "        device const uint *w = node(a, b.va, todo[done++], 0, top ? 3 : 1, NONE);\n"
    "        if (!w) { why |= UNNAMED; break; }\n"
    "        if (look) hash += words_of(a, b.va, todo[done - 1], why);\n"
    "        uint4 child = *(device const uint4 *)w;\n"
    "        uint l[8], nl = 0;\n"
    "        for (uint k = 0; k < 4; k++) {\n"
    "            if (child[k] == NONE) continue;\n"
    "            uint p = child[k] & LEAF;\n"
    "            reach = max(reach, end_of(p));\n"
    "            if (is_box(p)) todo[all++] = p;\n"
    "            else if (top ? (p & 7) == 6 : (p & 7) < 4) {\n"
    "                if (look) hash += words_of(a, b.va, p, why);\n"
    "                if (top) l[nl++] = p; else nl += leaf_words(a, b.va, p, l + nl, why);\n"
    "            } else why |= ODD;\n"
    "        }\n"
    "        if (nl) {\n"
    "            uint to = ADD(c.leaves, nl);\n"
    "            for (uint k = 0; k < nl && !look; k++) if (to + k < b.most) leaves_of(a, b)[to + k] = l[k];\n"
    "        }\n"
    "    }\n"
    "    ADD(c.walked, done);\n"
    "    if (look) ADD(c.hash, hash);\n"
    "    // A tree that is none (a loop, freed memory) ends at its own bound, and\n"
    "    // leaves the others of the batch their room on the queue.\n"
    "    uint found = all - 1, rest = all - done;\n"
    "    if (found && ADD(c.nodes, found) + found > b.nodes_most) why |= OVERFLOW;\n"
    "    else if (rest) {\n"
    "        uint to = ADD(t.tail, rest);\n"
    "        for (uint k = 0; k < rest; k++) if (to + k < a.queue_most) AT(uint2, a.queue)[to + k] = uint2(q.x, todo[done + k]); else why |= OVERFLOW;\n"
    "    }\n"
    "    atomic_fetch_max_explicit(&c.reach, reach, memory_order_relaxed);\n"
    "    if (why) OR(c.why, why);\n"
    "}\n"
    "// Nodes left when every pass recorded was made.\n"
    "kernel void rays_rest(A, uint i [[thread_position_in_grid]]) {\n"
    "    device Tail &t = *AT(Tail, a.tail);\n"
    "    if (t.start + i < t.end) OR(AT(Count, a.counts)[AT(const uint2, a.queue)[t.start + i].x].why, LEVELS);\n"
    "}\n"
    "// Why the tree walked is not whole: what the walk met, no room, or a node\n"
    "// that was put on the queue and that no lane came to.\n"
    "static uint why_of(constant Args &a, device Count &c, uint most) {\n"
    "    uint why = LOAD(c.why) | (LOAD(c.leaves) > most ? OVERFLOW : 0);\n"
    "    return why || LOAD(c.walked) == LOAD(c.nodes) ? why : LEVELS;\n"
    "}\n"
    "// Every slot of every bottom level: a triangle, or NaN past what it holds\n"
    "// and for one no ray can hit, so that Metal builds from sound numbers.\n"
    "kernel void rays_corners(A, uint i [[thread_position_in_grid]]) {\n"
    "    uint j = AT(const uint, a.groups)[i >> 6];\n"
    "    Job b = AT(const Job, a.jobs)[j];\n"
    "    device Count &c = AT(Count, a.counts)[j];\n"
    "    uint s = i - b.slot0;\n"
    "    float3 v[3] = {float3(NAN), float3(NAN), float3(NAN)};\n"
    "    if (s < b.most && s < LOAD(c.leaves)) {\n"
    "        uint p = leaves_of(a, b)[s];\n"
    "        const uchar3 T[4] = {uchar3(0, 1, 2), uchar3(1, 3, 2), uchar3(2, 3, 4), uchar3(2, 4, 0)};\n"
    "        device const uint *w = node(a, b.va, p & LEAF, 0, 1, NONE);\n"
    "        if (w) for (uint k = 0; k < 3; k++) v[k] = float3(((device const packed_float3 *)w)[T[p & 3][k]]);\n"
    "        else OR(c.why, UNNAMED);\n"
    "        if (c.boxed && all(isfinite(v[0])) && all(isfinite(v[1])) && all(isfinite(v[2]))) {\n"
    "            float3 lo = c.lo, hi = c.hi, from = min(v[0], min(v[1], v[2])), to = max(v[0], max(v[1], v[2]));\n"
    "            if (any(from < lo) || any(to > hi)) {\n"
    "                // Another tree's, or one a walk meets only inside its leaf's box.\n"
    "                // Metal would put a box round it and all that lies between.\n"
    "                float3 f = max(abs(from), abs(to));\n"
    "                uint far = as_type<uint>(max(f.x, max(f.y, f.z))), at = 55 + (b.flags & DOUBLED ? 1 : 0);\n"
    "                device atomic_uint *s = AT(atomic_uint, a.stats);\n"
    "                atomic_fetch_max_explicit(&s[at], far, memory_order_relaxed);\n"
    "                atomic_fetch_max_explicit(&s[at + 2], far, memory_order_relaxed);\n"
    "                ADD(c.outside, 1);\n"
    "                v[0] = v[1] = v[2] = float3(NAN);\n"
    "            }\n"
    "        }\n"
    "        if (!(all(abs(v[0]) < FAR) && all(abs(v[1]) < FAR) && all(abs(v[2]) < FAR))) v[0] = v[1] = v[2] = float3(NAN);\n"
    "    }\n"
    "    for (uint k = 0; k < 3; k++) AT(packed_float3, a.corners)[3 * i + k] = v[k];\n"
    "}\n"
    "static void tally(constant Args &a, uint at, uint why) {\n"
    "    device atomic_uint *s = AT(atomic_uint, a.stats) + at;\n"
    "    ADD(s[why ? 1 : 0], 1);\n"
    "    for (uint k = 0; k < 16; k++) if (why >> k & 1) ADD(s[2 + k], 1);\n"
    "}\n"
    "// After Metal's builds: until then a tree's record says it is not known, so\n"
    "// one whose commands the GPU gave up on is never named.\n"
    "kernel void rays_finish(A, uint j [[thread_position_in_grid]]) {\n"
    "    Job b = AT(const Job, a.jobs)[j];\n"
    "    device Count &c = AT(Count, a.counts)[j];\n"
    "    device Rec &r = AT(Rec, a.recs)[b.rec];\n"
    "    uint n = LOAD(c.leaves), why = why_of(a, c, b.most), out = LOAD(c.outside), of = out;\n"
    "    device atomic_uint *s = AT(atomic_uint, a.stats);\n"
    "    if (out) {\n"
    "        uint at = 50 + (b.flags & DOUBLED ? 2 : 0);\n"
    "        ADD(s[at], out); ADD(s[at + 1], 1);\n"
    "        // More than a few: half of it is another tree's, and as many of its own\n"
    "        // are missing. The host has it built again once the work of now is\n"
    "        // done, and what falls out then is the title's own. (Of a small tree a\n"
    "        // few are much.) One that the title built where such a tree was lately is\n"
    "        // taken, and held against its memory later.\n"
    "        if (out > min(2 + n / 256, n / 8)) {\n"
    "            of |= MANY;\n"
    "            if (!(b.flags & TAKE)) why |= OUTSIDE;\n"
    "            else if (!(b.flags & AGAIN)) { of |= CHECK; ADD(s[68], 1); }\n"
    "        }\n"
    "    }\n"
    "    if (b.flags & AGAIN) { ADD(s[59], 1); if (!why && !out) ADD(s[60], 1); }\n"
    "    r.count = n; r.outside = of; r.why = why; r.reach = LOAD(c.reach);\n"
    "    tally(a, 0, why);\n"
    "    if (!why) ADD(AT(atomic_uint, a.stats)[40], n);\n"
    "}\n"
    "// What a look found (metal/rays.rs, Look): 0 before the caches are pushed\n"
    "// out, 1 after, 2 once the build's work is done. A tree that has the same\n"
    "// root then and other words was read half old: it is not valid, and the host\n"
    "// has it built again.\n"
    "kernel void rays_look(A, uint j [[thread_position_in_grid]]) {\n"
    "    Job b = AT(const Job, a.jobs)[j];\n"
    "    device Count &c = AT(Count, a.counts)[j];\n"
    "    device atomic_uint *s = AT(atomic_uint, a.stats);\n"
    "    uint n = uint(b.as), which = b.flags >> 8, top = b.flags & TOP ? 1 : 0;\n"
    "    uint h = LOAD(c.hash) ^ why_of(a, c, b.most) << 20;\n"
    "    device Look &l = AT(Look, a.looks)[n % 4096];\n"
    "    if (which == 0) { l.number = n; l.before = h; l.state = 1; return; }\n"
    "    if (l.number != n) return;\n"
    "    if (which == 1) {\n"
    "        ADD(s[61 + top], 1);\n"
    "        if (l.before != h) ADD(s[63 + top], 1);\n"
    "        l.after = h; l.root = c.root; l.state = 2;\n"
    "        return;\n"
    "    }\n"
    "    device Rec &r = AT(Rec, a.recs)[b.rec];\n"
    "    if (l.root != c.root || r.serial != b.serial || r.print != l.root) { ADD(s[67], 1); return; }\n"
    "    ADD(s[65], 1);\n"
    "    if (l.after == h) return;\n"
    "    ADD(s[66], 1);\n"
    "    if (r.why) return;\n"
    "    strike(a, r, OLD);\n"
    "    r.why = OLD;\n"
    "}\n"
    "kernel void rays_forget(A, uint i [[thread_position_in_grid]]) {\n"
    "    Forget f = AT(const Forget, a.groups)[i];\n"
    "    if (f.kind == 0) { strike(a, AT(const Rec, a.recs)[f.index]); AT(Rec, a.recs)[f.index].why = f.why; return; }\n"
    "    if (AT(Owner, a.owners)[f.index].now != f.generation) return;\n"
    "    AT(Top, a.data + 64)[f.index].root = 0;\n"
    "    for (uint w = 0; w < NAMES; w++) AT(uint, a.names)[f.index * NAMES + w] = 0;\n"
    "}\n"
    "\n"
    "// The top level: the walk above gives its instance nodes, of 128 bytes:\n"
    "// the matrix to the world at +0, the mask in the top byte of +48, the root\n"
    "// in the bottom level at +56 (bit 31: the matrix to it is the identity), the\n"
    "// bottom level's address / 256 at +60, the offset and the rows of the matrix\n"
    "// to it at +64 and +76, the index at +112. (WinMac, GPL-3, names the fields.)\n"
    "kernel void rays_open(A) {\n"
    "    device Owner &o = AT(Owner, a.owners)[a.k];\n"
    "    STORE(*AT(atomic_uint, a.made), 0);\n"
    "    if (o.allowed != a.generation && o.now != a.generation) return;    // another top level's entry by now\n"
    "    AT(Top, a.data + 64)[a.k].root = 0;\n"
    "    o.now = o.allowed == a.generation ? a.generation : 0;\n"
    "    for (uint w = 0; w < NAMES; w++) AT(uint, a.names)[a.k * NAMES + w] = 0;\n"
    "}\n"
    "// By instance index: the node that stands for it, then how many it has.\n"
    "kernel void rays_clear(A, uint i [[thread_position_in_grid]]) { AT(uint4, a.best)[i] = uint4(i < 16384 ? NONE : 0); }\n"
    "struct Instance { device const uint *w, *x; uint p, root, mask, index; bool there; };\n"
    "static Instance instance(constant Args &a, ulong base, uint p, thread uint &why) {\n"
    "    Instance n;\n"
    "    n.w = node(a, base, p, 0, 3, NONE); n.x = node(a, base, p, 1, 3, NONE); n.p = p; n.there = false;\n"
    "    if (!n.w || !n.x) { why |= UNNAMED; return n; }\n"
    "    n.root = n.w[14] & NO_ROOT; n.mask = n.w[12] >> 24; n.index = n.x[12] & 0xffff;\n"
    "    n.there = n.root != NO_ROOT && n.mask != 0;\n"
    "    return n;\n"
    "}\n"
    "// Of an instance split into several nodes one with a box root stands for\n"
    "// all: the one with the lowest pointer, the same every time.\n"
    "kernel void rays_pick(A, uint i [[thread_position_in_grid]]) {\n"
    "    Job b = AT(const Job, a.jobs)[0];\n"
    "    device Count &c = *AT(Count, a.counts);\n"
    "    if (i >= min(b.most, LOAD(c.leaves))) return;\n"
    "    uint why = 0;\n"
    "    Instance n = instance(a, b.va, AT(const uint, a.leaves)[i], why);\n"
    "    if (n.there) ADD(AT(atomic_uint, a.best)[65536 + n.index], 1);\n"
    "    if (n.there && is_box(n.root)) atomic_fetch_min_explicit(AT(atomic_uint, a.best) + n.index, n.p, memory_order_relaxed);\n"
    "    if (why) OR(c.why, why);\n"
    "}\n"
    "// Metal's matrix, bottom level to world: the node's own where it undoes the\n"
    "// walk's matrix `r` and offset `t`, else the inverse of those.\n"
    "static bool matrix_of(device const uint *w, thread const float3 *r, float3 t, thread packed_float4 *m, thread bool &inverted) {\n"
    "    bool same = true;\n"
    "    for (uint i = 0; i < 3; i++) {\n"
    "        float4 o = float4(((device const packed_float4 *)w)[i]), e = float4(0);\n"
    "        e[i] = 1;\n"
    "        float3 p = o.x * r[0] + o.y * r[1] + o.z * r[2];\n"
    "        float s = o.x * t.x + o.y * t.y + o.z * t.z + o.w, size = abs(o.x * t.x) + abs(o.y * t.y) + abs(o.z * t.z) + abs(o.w);\n"
    "        same = same && all(abs(p - e.xyz) <= 2e-5f) && abs(s) <= 1e-4f + 1e-6f * size && isfinite(size);\n"
    "        m[i] = o;\n"
    "    }\n"
    "    inverted = !same;\n"
    "    if (same) return all(abs(float4(m[0])) < FAR) && all(abs(float4(m[1])) < FAR) && all(abs(float4(m[2])) < FAR);\n"
    "    float3 c[3] = {cross(r[1], r[2]), cross(r[2], r[0]), cross(r[0], r[1])};\n"
    "    float det = dot(r[0], c[0]);\n"
    "    if (!isfinite(det) || det == 0) return false;\n"
    "    bool good = true;\n"
    "    for (uint i = 0; i < 3; i++) {\n"
    "        float3 o = float3(c[0][i], c[1][i], c[2][i]) / det;\n"
    "        float4 v = float4(o, -(o.x * t.x + o.y * t.y + o.z * t.z));\n"
    "        good = good && all(abs(v) < FAR);\n"
    "        m[i] = v;\n"
    "    }\n"
    "    return good;\n"
    "}\n"
    "// An instance of a tree that is not known; the last one's is kept for the log.\n"
    "static void unknown(constant Args &a, device Count &c, uint base) {\n"
    "    OR(c.why, UNKNOWN);\n"
    "    ADD(AT(atomic_uint, a.stats)[43], 1);\n"
    "    STORE(AT(atomic_uint, a.stats)[44], base);\n"
    "}\n"
    "kernel void rays_place(A, uint i [[thread_position_in_grid]]) {\n"
    "    Job b = AT(const Job, a.jobs)[0];\n"
    "    device Count &c = *AT(Count, a.counts);\n"
    "    if (i >= min(b.most, LOAD(c.leaves))) return;\n"
    "    uint why = 0;\n"
    "    Instance n = instance(a, b.va, AT(const uint, a.leaves)[i], why);\n"
    "    if (!n.there) { if (why) OR(c.why, why); return; }\n"
    "    float3 rows[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)}, t = float3(((device const packed_float3 *)n.x)[0]);\n"
    "    if (!(n.w[14] >> 31)) for (uint k = 0; k < 3; k++) rows[k] = float3(((device const packed_float3 *)n.x)[1 + k]);\n"
    "    // Hidden by a scale of 0, which has no inverse: in it every ray is NaN or\n"
    "    // has no direction, and such a ray misses every triangle.\n"
    "    float3 sizes = abs(rows[0]) + abs(rows[1]) + abs(rows[2]);\n"
    "    if (any(isnan(sizes)) || any(isnan(t)) || all(sizes == 0)) return;\n"
    "    if ((n.root & 7) > 5) { OR(c.why, ODD); return; }\n"
    "    uint win = AT(const uint, a.best)[n.index];\n"
    "    if (win != NONE && win != n.p) {    // a part of a split instance: the same tree at the same place?\n"
    "        Instance o = instance(a, b.va, win, why);\n"
    "        if (why) { OR(c.why, why); return; }\n"
    "        bool same = n.w[15] == o.w[15] && n.w[14] >> 31 == o.w[14] >> 31 && n.mask == o.mask;\n"
    "        if (!(n.w[14] >> 31)) for (uint k = 0; k < 12; k++) same = same && n.x[k] == o.x[k];\n"
    "        if (!same) OR(c.why, SPLIT);\n"
    "        return;\n"
    "    }\n"
    "    uint base = n.w[15], h = base * 2654435761u >> 12, rec = NONE;\n"
    "    for (uint k = 0; k < 64; k++) {\n"
    "        uint2 e = AT(const uint2, a.dir)[(h + k) & a.dir_mask];\n"
    "        if (e.y == NONE) break;\n"
    "        if (e.x == base && e.y != NONE - 1) { rec = e.y; break; }\n"
    "    }\n"
    "    if (rec == NONE) { unknown(a, c, base); return; }\n"
    "    Rec r = AT(const Rec, a.recs)[rec];\n"
    "    ulong at = ulong(base) << 8;\n"
    "    uint print = 0;\n"
    "    if (r.base != base) why = UNKNOWN;\n"
    "    else if (r.why) {\n"
    "        // The tree's own reasons, which are said of it too.\n"
    "        why = r.why;\n"
    "        if (why != UNKNOWN) { ADD(AT(atomic_uint, a.stats)[45], 1); STORE(AT(atomic_uint, a.stats)[46], why); }\n"
    "    }\n"
    "    else if (AT(const uint, a.live)[r.structure] != r.serial) why = UNKNOWN;\n"
    "    else if (!print_of(a, at, r.root, 4, n.p, print)) why = UNNAMED;\n"
    "    else if (print != r.print) why = STALE;\n"
    "    // Metal has the whole tree. An instance of one node whose root is\n"
    "    // another than the tree's has a part of it.\n"
    "    else if (((n.root ^ r.root) & LEAF & ~7u) && AT(const uint, a.best)[65536 + n.index] == 1) why = PART;\n"
    "    if (why == UNKNOWN) { unknown(a, c, base); return; }\n"
    "    if (why) { OR(c.why, why); return; }\n"
    "    Desc d;\n"
    "    bool inverted;\n"
    "    if (!matrix_of(n.w, rows, t, d.m, inverted)) { OR(c.why, MATRIX); return; }\n"
    "    if (inverted) ADD(AT(atomic_uint, a.stats)[41], 1);\n"
    "    uint to = ADD(*AT(atomic_uint, a.made), 1);\n"
    "    if (to >= a.rows_most) { OR(c.why, OVERFLOW); return; }\n"
    "    d.options = 0; d.mask = n.mask; d.functions = 0; d.user = n.p; d.as = as_type<uint2>(r.as);\n"
    "    AT(Desc, a.desc)[to] = d;\n"
    "    ulong root = node_at(at, n.root);\n"
    "    AT(Row, a.data + a.rows)[to] = Row{n.p, n.root, uint(root), uint(root >> 32), r.leaves, n.mask, n.index, 0};\n"
    "    if (AT(const Owner, a.owners)[a.k].now == a.generation) OR(AT(atomic_uint, a.names)[a.k * NAMES + r.structure / 32], 1u << (r.structure % 32));\n"
    "    STORE(AT(atomic_uint, a.stamps)[r.structure], a.frame);\n"
    "}\n"
    "// How many instances Metal builds, none where the top level is not valid.\n"
    "kernel void rays_crown(A) {\n"
    "    Job b = AT(const Job, a.jobs)[0];\n"
    "    device Count &c = *AT(Count, a.counts);\n"
    "    device Owner &o = AT(Owner, a.owners)[a.k];\n"
    "    uint why = why_of(a, c, b.most);\n"
    "    bool ours = o.now == a.generation;\n"
    "    tally(a, 20, why);\n"
    "    AT(uint, a.made)[2] = why;\n"
    "    if (why || !ours) STORE(*AT(atomic_uint, a.made), 0);\n"
    "    if (!ours) return;\n"
    "    o.reach = LOAD(c.reach); o.why = why;\n"
    "    for (uint w = 0; why && w < NAMES; w++) AT(uint, a.names)[a.k * NAMES + w] = 0;\n"
    "}\n"
    "// After Metal's build: walks find the top level from here on.\n"
    "kernel void rays_stand(A) {\n"
    "    if (AT(Owner, a.owners)[a.k].now != a.generation) return;\n"
    "    uint n = LOAD(*AT(atomic_uint, a.made)), root = AT(const uint, a.made)[1], why = AT(const uint, a.made)[2];\n"
    "    ulong at = root == NONE ? 0 : node_at(AT(const Job, a.jobs)[0].va, root);\n"
    "    AT(Top, a.data + 64)[a.k] = Top{uint(at), uint(at >> 32), why ? 0 : root, a.rows, n, a.slot, a.serial, 0};\n"
    "    if (!why) atomic_fetch_max_explicit(AT(atomic_uint, a.data), a.k + 1, memory_order_relaxed);\n"
    "}\n";

// Tests: a ray query of ours through a top level (`MTLCompileOptions` as above).
static const char *RAYS_TRACE_SOURCE =
    "#include <metal_stdlib>\n"
    "#include <metal_raytracing>\n"
    "using namespace metal;\n"
    "struct Header { raytracing::instance_acceleration_structure as; ulong contributions; ulong pad[6]; };\n"
    "struct Args { ulong rays, out, data, header; uint k, all, first, pad; };\n"
    "struct Ray { packed_float3 from; float far; packed_float3 to; uint mask; };\n"
    "// Tests: rays through top level `k`: t, the leaf word and the instance's\n"
    "// node of what is hit, and how many triangles were met.\n"
    "kernel void rays_trace(constant Args &a [[buffer(0)]], uint id [[thread_position_in_grid]]) {\n"
    "    Ray r = ((device const Ray *)a.rays)[id];\n"
    "    device const uint *top = (device const uint *)(a.data + 64 + 32 * a.k);\n"
    "    uint4 o = uint4(as_type<uint>(r.far), ~0u, ~0u, 0);\n"
    "    if (top[2]) {\n"
    "        raytracing::ray q(float3(r.from), float3(r.to), 0, r.far);\n"
    "        raytracing::intersection_params p;\n"
    "        p.assume_geometry_type(raytracing::geometry_type::triangle);\n"
    "        p.force_opacity(a.all ? raytracing::forced_opacity::non_opaque : raytracing::forced_opacity::opaque);\n"
    "        raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> i;\n"
    "        i.reset(q, ((device const Header *)a.header)[top[5] - a.first].as, r.mask, p);\n"
    "        uint n = 0;\n"
    "        while (n < 4096 && i.next()) { n++; i.commit_triangle_intersection(); }\n"
    "        if (i.get_committed_intersection_type() == raytracing::intersection_type::triangle) {\n"
    "            device const uint *row = (device const uint *)(a.data + top[3] + 32 * i.get_committed_instance_id());\n"
    "            uint leaf = ((device const uint *)(a.data + row[4]))[i.get_committed_primitive_id()];\n"
    "            o = uint4(as_type<uint>(i.get_committed_distance()), leaf, row[0], n);\n"
    "        }\n"
    "    }\n"
    "    ((device uint4 *)a.out)[id] = o;\n"
    "}\n"
    "// Tests: a compute write of words, as a title's builder makes them.\n"
    "kernel void rays_put(constant Args &a [[buffer(0)]], uint id [[thread_position_in_grid]]) {\n"
    "    ((device uint *)a.out)[id] = ((device const uint *)a.rays)[id];\n"
    "}\n";

enum { RAY_KERNELS = 15, RAY_TRACE = 15, RAY_TESTS = 2, RAY_WALK_THREADS = 32 };
static __strong id<MTLComputePipelineState> ray_pipelines[RAY_KERNELS + RAY_TESTS];

static int make_ray_pipelines(const char *source, NSString *const __strong *names, int first, int count, char *err, size_t errlen)
{
    MTLCompileOptions *o = [MTLCompileOptions new];
    // NaN ends unused triangles and refuses broken matrices.
    o.mathMode = MTLMathModeSafe;
    o.languageVersion = MTLLanguageVersion3_1;
    NSError *e = nil;
    id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:o error:&e];
    for (int i = 0; i < count; i++) {
        id<MTLFunction> f = [l newFunctionWithName:names[i]];
        ray_pipelines[first + i] = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!ray_pipelines[first + i]) {
            snprintf(err, errlen, "%s: %s", names[i].UTF8String, e.localizedDescription.UTF8String ?: "?");
            return 0;
        }
    }
    return 1;
}

// The GPU time of the dispatches a stream marks (K_TIMED), at every
// MACBOX_METAL_STATS level. Metal times whole encoders, so such dispatches
// have encoders of their own, one for those of one number in a row, with
// timestamps in small sample buffers of their own. A command buffer without
// any takes none. The completion handler writes what they took into a ring
// in the caller's memory (crates/gdk-gpu/src/metal/rays_guard.rs has the same
// structs), before it raises the completion word.
enum { TIMED_ENTRIES = 1024, TIMED_CBS = 16, TIMED_RECS = 32, TIMED_INDIRECTS = 64 };
// `seq`: 1 + how many entries came before, written last. `ns`: TIMED_GAVE_UP
// where the command buffer ended in an error, whichever program's fault.
static const u64 TIMED_GAVE_UP = ~0ull;
struct timed_entry { _Atomic u64 seq; u64 tag, number, groups, ns; };
// `tag`: the caller's, copied into the entries of what is submitted under it.
// `lost`: encoders without a time.
struct timed_ring { _Atomic u64 tag, written, lost; struct timed_entry entries[TIMED_ENTRIES]; };
static struct timed_ring *_Atomic timed_ring;
// An encoder: its two samples from `s0` on, in the profiler's sample buffer
// (`gprof`) where that timed it already.
struct timed_rec { int number, gprof; u64 s0, groups; };
struct timed_indirect { struct timed_rec *rec; u64 offset, records; };
// What one command buffer timed, until its handler is through.
struct timed_cb {
    _Atomic int busy;
    __strong id<MTLCounterSampleBuffer> samples;
    MTLTimestamp from;
    u64 tag, n, indirects;
    struct timed_rec recs[TIMED_RECS];
    struct timed_indirect indirect[TIMED_INDIRECTS];
};
static struct timed_cb timed_cbs[TIMED_CBS];
// Nanoseconds of a GPU tick, and the first pair of clocks it is told from.
static _Atomic double timed_tick = 1.0;
static u64 timed_wall0;
static MTLTimestamp timed_gpu0;

// A record for an encoder of dispatches of `number`, in `*cb`, which is taken
// at the command buffer's first; NULL when there is no room. Under the submit
// lock.
static struct timed_rec *timed_take(struct timed_cb **cb, int number)
{
    static id<MTLCounterSet> set;
    static int asked;
    struct timed_ring *ring = atomic_load(&timed_ring);
    if (!asked) {
        asked = 1;
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
            for (id<MTLCounterSet> cs in device.counterSets)
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) set = cs;
        if (!set) fprintf(stderr, "macbox_metal: the GPU has no timestamps: ray query programs are not timed\n");
    }
    for (int i = 0; set && !*cb && i < TIMED_CBS; i++) {
        struct timed_cb *c = &timed_cbs[i];
        if (atomic_load(&c->busy)) continue;
        if (!c->samples) {
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = set;
            d.sampleCount = 2 * TIMED_RECS;
            d.storageMode = MTLStorageModeShared;
            c->samples = [device newCounterSampleBufferWithDescriptor:d error:nil];
            if (!c->samples) break;
        }
        MTLTimestamp cpu = 0;
        [device sampleTimestamps:&cpu gpuTimestamp:&c->from];
        u64 wall = now_ns();
        if (!timed_wall0) {
            timed_wall0 = wall;
            timed_gpu0 = c->from;
        } else if (wall - timed_wall0 > 100000000ull && c->from > timed_gpu0) {
            atomic_store(&timed_tick, (double)(wall - timed_wall0) / (double)(c->from - timed_gpu0));
        }
        c->n = c->indirects = 0;
        c->tag = atomic_load(&ring->tag);
        atomic_store(&c->busy, 1);
        *cb = c;
    }
    if (!*cb || (*cb)->n == TIMED_RECS) {
        atomic_fetch_add(&ring->lost, 1);
        return NULL;
    }
    struct timed_rec *rec = &(*cb)->recs[(*cb)->n];
    *rec = (struct timed_rec){ .number = number, .gprof = 0, .s0 = 2 * (*cb)->n };
    (*cb)->n++;
    return rec;
}

// The thread groups of `records` records at `offset` in the scratch buffer
// are of `rec`: known once the GPU is through.
static void timed_note_indirect(struct timed_cb *cb, struct timed_rec *rec, u64 offset, u64 records)
{
    if (cb->indirects == TIMED_INDIRECTS) {
        rec->number = -1;
        return;
    }
    cb->indirect[cb->indirects++] = (struct timed_indirect){ rec, offset, records };
}

// The command buffer is through (`ok`: without an error).
static void timed_done(struct timed_cb *cb, int ok, id<MTLBuffer> scratch, id<MTLCounterSampleBuffer> gprof)
{
    struct timed_ring *ring = atomic_load(&timed_ring);
    for (u64 i = 0; scratch && i < cb->indirects; i++) {
        struct timed_indirect in = cb->indirect[i];
        for (u64 k = 0; k < in.records; k++) {
            const uint32_t *g = (const uint32_t *)((const uint8_t *)scratch.contents + in.offset + 20 * k);
            in.rec->groups += (u64)g[0] * g[1] * g[2];
        }
    }
    double tick = atomic_load(&timed_tick);
    NSData *own = ok ? [cb->samples resolveCounterRange:NSMakeRange(0, (NSUInteger)(2 * cb->n))] : nil;
    for (u64 i = 0; i < cb->n; i++) {
        struct timed_rec *rec = &cb->recs[i];
        NSData *of = rec->gprof && ok && gprof ? [gprof resolveCounterRange:NSMakeRange((NSUInteger)rec->s0, 2)] : own;
        u64 at = rec->gprof ? 0 : rec->s0;
        const MTLCounterResultTimestamp *t = of && of.length >= (at + 2) * sizeof(*t) ? (const MTLCounterResultTimestamp *)of.bytes + at : NULL;
        if (rec->number < 0 || (ok && (!t || !t[0].timestamp || t[0].timestamp == MTLCounterErrorValue || t[1].timestamp == MTLCounterErrorValue
            || t[0].timestamp < cb->from || t[1].timestamp < t[0].timestamp))) {
            atomic_fetch_add(&ring->lost, 1);
            continue;
        }
        u64 k = atomic_fetch_add(&ring->written, 1);
        struct timed_entry *e = &ring->entries[k % TIMED_ENTRIES];
        atomic_store(&e->seq, 0);
        e->tag = cb->tag;
        e->number = (u64)rec->number;
        e->groups = rec->groups;
        e->ns = ok ? (u64)((double)(t[1].timestamp - t[0].timestamp) * tick) : TIMED_GAVE_UP;
        atomic_store(&e->seq, k + 1);
    }
    atomic_store(&cb->busy, 0);
}

// 25: the kernels of MACBOX_HW_RAYS, made once; with `trace`, the tests' too.
// `times`: the caller's `timed_ring`, 0 for none.
struct rays_init_args { u64 trace, times, ok; char err[256]; };
static NTSTATUS rays_init(void *p)
{
    struct rays_init_args *a = p;
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    static NSString *names[RAY_KERNELS] = {
        @"rays_begin", @"rays_seed", @"rays_step", @"rays_walk", @"rays_rest", @"rays_corners", @"rays_finish",
        @"rays_forget", @"rays_open", @"rays_clear", @"rays_pick", @"rays_place", @"rays_crown", @"rays_stand",
        @"rays_look",
    };
    static NSString *trace[RAY_TESTS] = { @"rays_trace", @"rays_put" };
    @autoreleasepool {
        if (!device.supportsRaytracing) {
            SAY(a->err, "the device has no ray tracing");
            return 0;
        }
        pthread_mutex_lock(&lock);
        a->ok = ray_pipelines[RAY_KERNELS - 1] || make_ray_pipelines(RAYS_SOURCE, names, 0, RAY_KERNELS, a->err, sizeof(a->err));
        if (a->ok && a->trace && !ray_pipelines[RAY_TRACE])
            a->ok = make_ray_pipelines(RAYS_TRACE_SOURCE, trace, RAY_TRACE, RAY_TESTS, a->err, sizeof(a->err));
        if (a->ok && a->times) atomic_store(&timed_ring, (struct timed_ring *)(uintptr_t)a->times);
        pthread_mutex_unlock(&lock);
    }
    return 0;
}

// The geometry of a bottom level: `most` triangles of packed corners, not
// opaque. Built whole every time, never refitted.
static MTLPrimitiveAccelerationStructureDescriptor *ray_bottom(id<MTLBuffer> corners, NSUInteger offset, NSUInteger most)
{
    MTLAccelerationStructureTriangleGeometryDescriptor *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    g.vertexBuffer = corners;
    g.vertexBufferOffset = offset;
    g.vertexStride = 12;
    g.vertexFormat = MTLAttributeFormatFloat3;
    g.triangleCount = most;
    g.opaque = NO;
    MTLPrimitiveAccelerationStructureDescriptor *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    d.geometryDescriptors = @[g];
    d.usage = MTLAccelerationStructureUsagePreferFastBuild;
    return d;
}

static MTLIndirectInstanceAccelerationStructureDescriptor *ray_top(id<MTLBuffer> instances, NSUInteger offset, NSUInteger most,
                                                                 id<MTLBuffer> count, NSUInteger count_offset)
{
    MTLIndirectInstanceAccelerationStructureDescriptor *d = [MTLIndirectInstanceAccelerationStructureDescriptor descriptor];
    d.instanceDescriptorBuffer = instances;
    d.instanceDescriptorBufferOffset = offset;
    d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
    d.instanceTransformationMatrixLayout = MTLMatrixLayoutRowMajor;
    d.maxInstanceCount = most;
    d.instanceCountBuffer = count;
    d.instanceCountBufferOffset = count_offset;
    return d;
}
_Static_assert(sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) == 72, "Desc in RAYS_SOURCE");

// Acceleration structures come from private heaps of their own, which are
// what the residency set holds: thousands of structures are few allocations.
static NSMutableArray<id<MTLHeap>> *ray_heaps;
static os_unfair_lock ray_heap_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic u64 res_ah_cnt, res_ah_bytes;
static const NSUInteger RAY_HEAP_BYTES = 64ull << 20;
static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p,
                                   NSMutableArray *gone);

// 26: an acceleration structure for `most` triangles (kind 0) or instances
// (1), with nothing built in it; its bytes and what a build needs as scratch.
// Released with entry 5.
struct ray_structure_args { u64 kind, most, ok, handle, resource_id, bytes, scratch; };
static NTSTATUS ray_structure(void *p)
{
    struct ray_structure_args *a = p;
    @autoreleasepool {
        if (!a->most) return 0;
        MTLAccelerationStructureDescriptor *d = a->kind ? (MTLAccelerationStructureDescriptor *)ray_top(nil, 0, a->most, nil, 0)
                                                        : ray_bottom(nil, 0, a->most);
        MTLAccelerationStructureSizes sizes = [device accelerationStructureSizesWithDescriptor:d];
        MTLSizeAndAlign sa = [device heapAccelerationStructureSizeAndAlignWithSize:sizes.accelerationStructureSize];
        if (!sa.size) return 0;
        id<MTLAccelerationStructure> s = nil;
        os_unfair_lock_lock(&ray_heap_lock);
        if (!ray_heaps) ray_heaps = [NSMutableArray new];
        for (id<MTLHeap> h in ray_heaps) {
            if ([h maxAvailableSizeWithAlignment:sa.align] < sa.size) continue;
            s = [h newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            if (s) break;
        }
        if (!s) {
            MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
            hd.type = MTLHeapTypeAutomatic;
            hd.storageMode = MTLStorageModePrivate;
            hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            hd.size = sa.size > RAY_HEAP_BYTES ? sa.size : RAY_HEAP_BYTES;
            id<MTLHeap> h = [device newHeapWithDescriptor:hd];
            if (h) {
                make_resident(h);
                atomic_fetch_add(&res_ah_cnt, 1);
                atomic_fetch_add(&res_ah_bytes, (u64)h.allocatedSize);
                [ray_heaps addObject:h];
                s = [h newAccelerationStructureWithSize:sizes.accelerationStructureSize];
            }
        }
        os_unfair_lock_unlock(&ray_heap_lock);
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->bytes = s.size;
        a->scratch = sizes.buildScratchBufferSize;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// What the converter's emulated stages read at buffer 5 (object and mesh).
struct __attribute__((packed)) draw_info {
    uint16_t index_type;
    uint8_t topology, threads_per_patch;
    uint16_t primitives_per_mesh_group, object_group_vertices, mesh_group_primitives;
    uint16_t geometry_instances, patches_per_object_group, control_points;
    uint64_t index_buffer;
};
_Static_assert(sizeof(struct draw_info) == 24, "the converter's draw info is 24 bytes");

static float as_float(u64 bits)
{
    uint32_t b = (uint32_t)bits;
    float f;
    memcpy(&f, &b, 4);
    return f;
}

// Whether an integer pixel format's channels are signed, and how wide each
// is; 0 for a format that isn't an integer colour format.
static int integer_channels(MTLPixelFormat f, int *is_signed, int bits[4])
{
    int b;
    switch (f) {
    case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint: b = 8; *is_signed = 0; break;
    case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint: b = 8; *is_signed = 1; break;
    case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint: b = 16; *is_signed = 0; break;
    case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint: b = 16; *is_signed = 1; break;
    case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint: b = 32; *is_signed = 0; break;
    case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint: b = 32; *is_signed = 1; break;
    case MTLPixelFormatRGB10A2Uint:
        *is_signed = 0; bits[0] = bits[1] = bits[2] = 10; bits[3] = 2;
        return 1;
    default:
        return 0;
    }
    bits[0] = bits[1] = bits[2] = bits[3] = b;
    return 1;
}

// A float clear value for an integer channel, as the double Metal is given:
// the closest value in the channel's range, ties to even, NaN as 0 (D3D11.3
// functional spec 5.2.3.1, 3.2.2 and 5.2.3.3; `int_clear.rs` on the Rust
// side). Given the raw floats, the conversion seen here (x86_64 under
// Rosetta) truncates fractions and wraps or saturates out-of-range values by
// format: -1 cleared a UINT32 target to all ones, +inf a SINT32 target to its
// minimum. The rounding uses floor, so it doesn't depend on the thread's
// rounding mode.
static double integer_clear_value(float v, int is_signed, int bits)
{
    double hi = is_signed ? ldexp(1.0, bits - 1) - 1.0 : ldexp(1.0, bits) - 1.0;
    double lo = is_signed ? -ldexp(1.0, bits - 1) : 0.0;
    if (isnan(v)) return 0.0;
    if (isinf(v)) return v > 0 ? hi : lo;
    double f = floor((double)v), d = (double)v - f; // exact for any float
    double r = d > 0.5 ? f + 1.0 : d < 0.5 ? f : (fmod(f, 2.0) == 0.0 ? f : f + 1.0);
    return r < lo ? lo : r > hi ? hi : r;
}

// The stages a fence or barrier waits for or covers in a render pass.
static const MTLRenderStages ALL_RENDER = MTLRenderStageVertex | MTLRenderStageFragment | MTLRenderStageObject | MTLRenderStageMesh;

// Report the first few command buffers that caused GPU errors. The victims of
// an earlier fault (code 1) and those refused once macOS took the GPU away
// are counted apart, so that they do not use up the room for a cause.
static void report_error(id<MTLCommandBuffer> done, u64 serial)
{
    static _Atomic u64 said, said_code1, said_revoked;
    NSError *e = done.error;
    _Atomic u64 *count = access_revoked(e) ? &said_revoked : e.code == 1 ? &said_code1 : &said;
    if (atomic_fetch_add(count, 1) >= (count == &said ? 10 : 4)) return;
    say_memory("a GPU error");
    // With MACBOX_METAL_ERROR_INFO, the label names the command buffer (the
    // submit's serial, or a part of it).
    NSString *label = done.label;
    fault_line(1, "macbox_metal: command buffer %llu%s%s%s failed: code %ld, %s\n", serial,
               label.length ? " (" : "", label.length ? label.UTF8String : "", label.length ? ")" : "",
               (long)e.code, e.localizedDescription.UTF8String ?: "?");
    log_encoder_infos(e);
}

// Raises `ev` to `target` from the CPU, never lowering it past another CPU
// raise. A GPU signal landing between the read and the write can still be
// lowered; that only delays waiters, which also read the completion word.
static os_unfair_lock event_raise_lock = OS_UNFAIR_LOCK_INIT;
static void raise_event(id<MTLSharedEvent> ev, u64 target)
{
    os_unfair_lock_lock(&event_raise_lock);
    if (ev.signaledValue < target) ev.signaledValue = target;
    os_unfair_lock_unlock(&event_raise_lock);
}

// A submit's command buffer ended in an error: count it, and raise `ev` to
// its serial. A failed or ignored (code 1) command buffer may never signal
// the event it encoded, so without this, waits on it ran to their timeout
// and the scratch, TLAB, rect and depth rings, which recycle by the event's
// value, kept its slots until a later submit succeeded.
static void fail_serial(id<MTLSharedEvent> ev, _Atomic u64 *errors, u64 serial)
{
    if (errors) atomic_fetch_add(errors, 1);
    raise_event(ev, serial);
}

// A pass of at most 256x256 pixels without targets gets tiles of 16x16 pixels
// (`MACBOX_METAL_SMALL_TILES=0`: Metal's own choice, 32x32). As a core takes a
// tile whole, few cores would otherwise share the pixels of a small pass.
static int small_tiles = -1;

// `MACBOX_METAL_CLAMP_SCAN_ONCE=0`: every render pass searches the rest of its
// barrier-free run for indirect draws to clamp, not only the run's first.
static int clamp_scan_once = -1;

// 7: encodes one stream into one command buffer and commits it. `serial`
// gets the number the completion word reaches when the GPU has finished it.
// `bad` names the word where decoding stopped, when it did.
struct submit_args { u64 stream, words, ok, serial, bad; };
static NTSTATUS submit(void *p)
{
    struct submit_args *a = p;
    @autoreleasepool {
        const u64 *w = (const u64 *)(uintptr_t)a->stream;
        // Encoded and committed under the submit lock, in one piece: fence
        // waits are ordered as encoded (see `present`).
        pthread_mutex_lock(&submit_lock);
        int err_info = error_info_level();
        id<MTLCommandBuffer> commands = new_command_buffer(
            queue, 0, err_info ? [NSString stringWithFormat:@"submit#%llu", (unsigned long long)(last_serial + 1)] : nil);
        NSMutableArray *cb_retain = nil;
        id<MTLComputeCommandEncoder> compute = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        id<MTLRenderCommandEncoder> render = nil;
        id<MTLAccelerationStructureCommandEncoder> accel = nil;
        u64 cur_cpipe = 0, cur_ch0 = 0, cur_ch1 = 0;
        int cur_ctlab = 0, cur_rtlab[4] = {0, 0, 0, 0};
        // MACBOX_METAL_ERROR_INFO: the open compute encoder has work in it.
        int err_cenc_used = 0;
        u64 cur_rpipe = 0, cur_rdstate = ~0ull, cur_rh[4][2] = {{0}};
        // The pass's only attachment's format when a pipeline made for
        // RGB10A2 needs a colour-format variant there (pipeline_for_color_target).
        MTLPixelFormat packed_color_target = MTLPixelFormatInvalid;
        u64 cur_raster[7] = {0}, cur_blend[2] = {0}, cur_sref[2] = {0};
        u64 cur_vp_n = 0, cur_vp[48] = {0}, cur_sc_n = 0, cur_sc[32] = {0};
        u64 cur_vb_buf[32] = {0}, cur_vb_off[32] = {0}, cur_vb_str[32] = {0};
        uint8_t cur_vb_set[32] = {0};
        int cur_has_raster = 0, cur_has_blend = 0, cur_has_sref = 0;
        int compute_dirty = 0, render_dirty = 0, rect_expanded_next = 0;
        // Compute encoder dispatch mode (`MACBOX_METAL_SERIAL_COMPUTE`):
        // - default (`direct`): `MTLDispatchTypeConcurrent` with an automatic
        //   memory barrier only on direct compute (`K_DISPATCH`) pipeline
        //   switches, letting back-to-back indirect compute (`K_INDIRECT`)
        //   passes overlap until an explicit `K_BARRIER` (a GPU-bound
        //   title: 19-21 -> 23 fps over `pipeline`; `0` renders white).
        // - `pipeline`: an automatic memory barrier on every compute pipeline
        //   switch (both direct and indirect).
        // - `1`: strict `MTLDispatchTypeSerial` (drains after every dispatch).
        // - `0`: full `MTLDispatchTypeConcurrent` (only explicit barriers sync).
        static int serial_compute = -1;
        if (serial_compute < 0) {
            const char *v = getenv("MACBOX_METAL_SERIAL_COMPUTE");
            if (!v || !v[0] || strcmp(v, "direct") == 0) serial_compute = 3;
            else if (strcmp(v, "pipeline") == 0) serial_compute = 2;
            else if (strcmp(v, "0") == 0) serial_compute = 0;
            else serial_compute = 1;
        }
        static id<MTLDepthStencilState> default_depth = nil;
        if (!default_depth) {
            MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
            dd.depthCompareFunction = MTLCompareFunctionAlways;
            dd.depthWriteEnabled = NO;
            default_depth = [device newDepthStencilStateWithDescriptor:dd];
        }
        int st_on = stats_enabled();
        u64 st_enc_t0 = st_on ? now_ns() : 0;
        u64 st_cenc = 0, st_renc = 0, st_benc = 0, st_rpipe = 0;
        u64 st_disp = 0, st_draw = 0, st_mesh = 0;
        u64 st_icb = 0, st_icc = 0, st_icu1 = 0, st_irb = 0, st_irc = 0, st_irun = 0;
        u64 st_bc = 0, st_bc_imp = 0, st_br = 0, st_bw = 0, st_sdepth = 0, st_cuav = 0, st_rcom = 0, st_rcom_ns = 0, st_extra_cbs = 0;
        u64 pass_w = 0, pass_h = 0;
        int depth_scratch_dirty = 0, cb_encoded = 0;
        // The command buffers committed before the last one.
        NSMutableArray<id<MTLCommandBuffer>> *sent = nil;
        static int tbdr_pipeline = -1;
        if (tbdr_pipeline < 0) {
            const char *v = getenv("MACBOX_METAL_TBDR_PIPELINE");
            tbdr_pipeline = (!v || strcmp(v, "0") != 0);
        }
        // Direct dispatch for uncounted single-record indirect compute (`o[5] == 0 && records == 1`):
        // avoids GPU clamp_batch + MTLFence compute encoder splits (`=1` default, `=2` fence split on dirty, `=0` off).
        static int direct_ind_c = -1;
        if (direct_ind_c < 0) {
            const char *v = getenv("MACBOX_METAL_DIRECT_INDIRECT_COMPUTE");
            direct_ind_c = (v && v[0]) ? atoi(v) : 1;
        }
        int compute_wrote_since_enc = 0;
        int ind_c_saw_barrier = 0;
        int saved_rfence_armed = rfence_armed;
        int saved_render_barrier = render_barrier_pending;
        // Command buffers split across separate submissions always serialize at entry.
        if (rfence_armed) render_barrier_pending = 1;
        int gprof_slot = -1;
        u64 gprof_sb_cap = 0;
        id<MTLCounterSampleBuffer> gprof_sb = (st_on >= 2) ? gprof_acquire_sb(&gprof_slot, &gprof_sb_cap) : nil;
        MTLTimestamp gprof_min_ts = 0;
        // Encoder records, only while timing; the completion handler takes
        // and frees them.
        struct gprof_rec *gprof_recs = gprof_sb ? malloc(GPROF_MAX_RECS * sizeof(struct gprof_rec)) : NULL;
        if (gprof_sb && !gprof_recs) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        if (gprof_sb) {
            MTLTimestamp _c = 0;
            [device sampleTimestamps:&_c gpuTimestamp:&gprof_min_ts];
        } else if (st_on >= 2 && gprof_ts_set) {
            atomic_fetch_add(&gprof_untimed_cbs, 1);
        }
        u64 gprof_rc = 0, gprof_nsamp = 0;
        int gprof_cur = -1;
        // Marked dispatches (K_TIMED): what this command buffer timed, the
        // record of the open compute encoder, and of the one to open next.
        int timed_on = atomic_load(&timed_ring) != NULL;
        struct timed_cb *timed = NULL;
        struct timed_rec *timed_cur = NULL, *timed_next = NULL;
// The number of the dispatch with header `h`, -1 where it is not marked.
#define TIMED_NUMBER(h) (timed_on && ((h) & K_TIMED) && (((h) & 0xffff) == K_DISPATCH || ((h) & 0xffff) == K_INDIRECT) \
            ? (int)((h) >> 33 & 0xff) : -1)
// Before a dispatch of number `num` (-1: not marked): it goes into an encoder
// of that number's alone.
#define TIME_COMPUTE(num) do { \
            int _n = (num); \
            if (_n >= 0 && !(timed_cur && timed_cur->number == _n)) { \
                struct timed_rec *_rec = timed_take(&timed, _n); \
                if (_rec) { END_COMPUTE timed_next = _rec; } \
            } \
        } while (0)
#define GPROF_TAG(bit) do { if (gprof_cur >= 0) gprof_recs[gprof_cur].flags |= (uint16_t)(bit); } while (0)
#define GPROF_DISP(n) do { \
            if (gprof_cur >= 0) gprof_recs[gprof_cur].disps += (uint32_t)(n); \
            else if (gprof_sb) atomic_fetch_add(&gprof_dropped_disps, (n)); \
        } while (0)
#define GPROF_CPIPE(h) do { if (gprof_cur >= 0 && (h)) { \
            u64 _cp = gprof_recs[gprof_cur].cpipe; \
            if (_cp == 0) gprof_recs[gprof_cur].cpipe = (h); \
            else if (_cp != (h)) gprof_recs[gprof_cur].cpipe = ~0ull; \
        } } while (0)
// Before title compute work with pipeline `pipe`: at MACBOX_METAL_STATS=3,
// end a timed encoder that ran another pipeline or helper work (clamps,
// MetalFX, depth sync, UAV clears), so each pipeline's time is its own;
// with MACBOX_METAL_ERROR_INFO=2, end one that ran other work, so the
// encoder names one pipeline.
#define GPROF_SPLIT_COMPUTE(pipe) do { \
            if (__builtin_expect(st_on >= 3, 0) && compute && gprof_cur >= 0 \
                && ((gprof_recs[gprof_cur].cpipe && gprof_recs[gprof_cur].cpipe != (pipe)) \
                    || (gprof_recs[gprof_cur].flags & 6) != 0)) { \
                END_COMPUTE \
            } else if (__builtin_expect(err_info >= 2, 0) && err_cenc_used && compute && cur_cpipe != (pipe)) { \
                END_COMPUTE \
            } \
        } while (0)
#define RESET_COMPUTE_CACHE() do { cur_cpipe = 0; cur_ch0 = 0; cur_ch1 = 0; cur_ctlab = 0; } while (0)
#define RESET_RENDER_CACHE() do { cur_rpipe = 0; cur_rdstate = ~0ull; memset(cur_rh, 0, sizeof(cur_rh)); memset(cur_rtlab, 0, sizeof(cur_rtlab)); cur_has_raster = 0; cur_has_blend = 0; cur_has_sref = 0; cur_vp_n = 0; cur_sc_n = 0; memset(cur_vb_set, 0, sizeof(cur_vb_set)); } while (0)
#define END_COMPUTE if (compute) { [compute updateFence:fence]; [compute endEncoding]; compute = nil; compute_dirty = 0; compute_wrote_since_enc = 0; ind_c_saw_barrier = 0; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; timed_cur = NULL; RESET_COMPUTE_CACHE(); err_cenc_used = 0; }
#define END_BLIT if (blit) { [blit updateFence:fence]; [blit endEncoding]; blit = nil; depth_scratch_dirty = 0; rfence_armed = 0; render_barrier_pending = 0; gprof_cur = -1; }
#define END_RENDER if (render) { [render updateFence:rfence afterStages:ALL_RENDER]; [render endEncoding]; render = nil; render_dirty = 0; rect_expanded_next = 0; pass_w = 0; pass_h = 0; rfence_armed = 1; gprof_cur = -1; RESET_RENDER_CACHE(); }
#define END_ACCEL if (accel) { [accel updateFence:fence]; [accel endEncoding]; accel = nil; rfence_armed = 0; render_barrier_pending = 0; }
#define COMPUTE if (!compute) { END_BLIT END_RENDER END_ACCEL \
            if (gprof_sb && gprof_nsamp + 2 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) { \
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                cpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 0, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                if (timed_next) { timed_next->gprof = 1; timed_next->s0 = gprof_nsamp; } \
                gprof_nsamp += 2; \
            } else { \
                if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1); \
                if (timed_next) { \
                    MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor]; \
                    cpd.dispatchType = (serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent; \
                    cpd.sampleBufferAttachments[0].sampleBuffer = timed->samples; \
                    cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)timed_next->s0; \
                    cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(timed_next->s0 + 1); \
                    compute = [commands computeCommandEncoderWithDescriptor:cpd]; \
                } else { \
                    compute = [commands computeCommandEncoderWithDispatchType:(serial_compute == 1) ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent]; \
                } \
                gprof_cur = -1; \
            } \
            timed_cur = timed_next; timed_next = NULL; \
            [compute waitForFence:fence]; if (rfence_armed) [compute waitForFence:rfence]; st_cenc++; cb_encoded = 1; \
            if (__builtin_expect(err_info > 0, 0)) compute.label = [NSString stringWithFormat:@"compute#%llu", (unsigned long long)st_cenc]; }
#define BLIT if (!blit) { END_COMPUTE END_RENDER END_ACCEL \
            if (gprof_sb && gprof_nsamp + 2 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) { \
                MTLBlitPassDescriptor *bpd = [MTLBlitPassDescriptor blitPassDescriptor]; \
                bpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                bpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                bpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                blit = [commands blitCommandEncoderWithDescriptor:bpd]; \
                gprof_cur = (int)gprof_rc; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 2, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1); \
                blit = [commands blitCommandEncoder]; \
                gprof_cur = -1; \
            } \
            [blit waitForFence:fence]; if (rfence_armed) [blit waitForFence:rfence]; st_benc++; cb_encoded = 1; \
            if (__builtin_expect(err_info > 0, 0)) blit.label = [NSString stringWithFormat:@"blit#%llu", (unsigned long long)st_benc]; }
// Builds of acceleration structures; those of one encoder may run at once.
#define ACCEL if (!accel) { END_COMPUTE END_BLIT END_RENDER \
            if (gprof_sb && gprof_nsamp + 2 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) { \
                MTLAccelerationStructurePassDescriptor *apd = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor]; \
                apd.sampleBufferAttachments[0].sampleBuffer = gprof_sb; \
                apd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)gprof_nsamp; \
                apd.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(gprof_nsamp + 1); \
                accel = [commands accelerationStructureCommandEncoderWithDescriptor:apd]; \
                gprof_recs[gprof_rc++] = (struct gprof_rec){ .kind = 3, .flags = 0, .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1), .s2 = 0, .s3 = 0 }; \
                gprof_nsamp += 2; \
            } else { \
                if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1); \
                accel = [commands accelerationStructureCommandEncoder]; \
            } \
            [accel waitForFence:fence]; if (rfence_armed) [accel waitForFence:rfence]; cb_encoded = 1; \
            if (__builtin_expect(err_info > 0, 0)) accel.label = @"aux:ray-structures"; }
// Before an internal helper's compute work, named `tag`. At
// MACBOX_METAL_STATS=3, a timed encoder holding title work ends, so the
// helper's time is not charged to the title pipeline before it.
// MACBOX_METAL_ERROR_INFO: a signpost in the compute encoder, or (2) an
// encoder of its own.
#define ERR_AUX_COMPUTE(tag) do { \
            if (__builtin_expect(st_on >= 3, 0) && compute && gprof_cur >= 0 \
                && (gprof_recs[gprof_cur].flags & 1) != 0) { \
                END_COMPUTE \
                COMPUTE \
            } \
            if (__builtin_expect(err_info > 0, 0)) { \
                if (err_info >= 2 && compute && err_cenc_used) { END_COMPUTE } \
                COMPUTE \
                if (err_info >= 2) compute.label = @tag; \
                else [compute insertDebugSignpost:@tag]; \
                err_cenc_used = 1; \
            } \
        } while (0)
// MACBOX_METAL_ERROR_INFO: a title compute pipeline `pipe` becomes current
// (`tag` for `cpipe_debug_label`): a signpost, or (2) the encoder's label.
#define ERR_CPIPE(pipe, tag) do { \
            if (__builtin_expect(err_info > 0, 0)) { \
                NSString *_l = cpipe_debug_label((pipe), (tag)); \
                if (err_info >= 2) compute.label = _l; \
                else [compute insertDebugSignpost:_l]; \
            } \
        } while (0)
#define FLUSH_RESIDENCY() do { \
            os_unfair_lock_lock(&residency_lock); \
            if (residency_added) { \
                u64 _r0 = st_on ? now_ns() : 0; \
                [residency commit]; \
                if (st_on) st_rcom_ns += now_ns() - _r0; \
                residency_added = 0; \
                residency_removed = 0; \
                st_rcom++; \
            } \
            os_unfair_lock_unlock(&residency_lock); \
        } while (0)
#define SENT(cb) do { if (!sent) sent = [NSMutableArray new]; [sent addObject:(cb)]; } while (0)
#define FLUSH_PRE_MFX() do { \
            if (render || rfence_armed) { BLIT END_BLIT } \
            else { END_COMPUTE END_BLIT END_RENDER END_ACCEL } \
            FLUSH_RESIDENCY(); \
            if (cb_encoded) { \
                id<MTLCommandBuffer> _pre_cb = commands; \
                u64 _pre_ser = last_serial + 1; \
                double _pre_at = CACurrentMediaTime(), _pre_prev = last_commit_at; \
                last_commit_at = _pre_at; \
                [_pre_cb addCompletedHandler:^(id<MTLCommandBuffer> done) { \
                    if (done.status == MTLCommandBufferStatusError && error_word) { \
                        atomic_fetch_add(error_word, 1); \
                        report_error(done, _pre_ser); \
                    } \
                    if (gpu_word && done.status == MTLCommandBufferStatusCompleted \
                        && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) { \
                        u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9); \
                        atomic_fetch_add(gpu_word, cb_ns); \
                        if (gprof_sb) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns); \
                        if (st_on || atomic_load(&gpu_gaps_wanted)) note_gpu_gap(done, 0, _pre_ser, _pre_at, _pre_prev); \
                    } \
                }]; \
                attach_residency(_pre_cb); \
                [_pre_cb commit]; \
                SENT(_pre_cb); \
                commands = new_command_buffer(queue, 0, err_info ? [NSString stringWithFormat:@"submit#%llu:after-mfx", (unsigned long long)_pre_ser] : nil); \
                cb_encoded = 0; \
                st_extra_cbs++; \
            } \
        } while (0)
        // Indirect commands + TLAB arguments: pre-size pooled scratch and TLAB
        // shared buffers in one pass so dispatches/draws use `setBufferOffset:`
        // instead of per-call `setBytes:`.
        u64 indirect = 0, scratch_bytes = 16, tlab_bytes = 0;
        u64 rect_expands = 0, rect_scratch_bytes = 0, sync_depth_max_bytes = 0;
        u64 sync_depth_run_bytes = 0, sync_depth_run_count = 0;
        for (u64 i = 0; i < a->words;) {
            u64 h = w[i], k = h & 0xffff, l = (h >> 16) & 0xffff;
            // A command running past the stream is not read here; decoding
            // stops at it below.
            if (l == 0 || i + l > a->words) break;
            int is_write_sdepth = 0;
            if (k == K_DISPATCH && l == 12) {
                tlab_bytes += (w[i + 5] + 15) & ~15ull;
            } else if (k == K_ARGS && l == 6) {
                tlab_bytes += (w[i + 3] + 15) & ~15ull;
            } else if (k == K_INDIRECT && l == 17) {
                indirect++;
                u64 rec_bytes = w[i + 1] >= 4 ? 32 : 20;
                scratch_bytes += ((w[i + 5] * rec_bytes + 15) & ~15ull) + sizeof(struct clamp_job);
                if (w[i + 1] == 2) tlab_bytes += (w[i + 13] + 15) & ~15ull;
            } else if (k == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                rect_expands++;
                u64 out_b = (w[i + 5] & 0xffffffffu) * (w[i + 5] >> 32) * 6ull * (w[i + 4] & 0xffffffffu);
                rect_scratch_bytes += (out_b + 15) & ~15ull;
            } else if (k == K_SYNC_DEPTH && l == 6) {
                u64 smode = w[i + 1];
                if (smode == 0 || smode == 2 || smode == 4) {
                    is_write_sdepth = 1;
                    if (sync_depth_run_count >= 64) {
                        sync_depth_run_bytes = 0;
                        sync_depth_run_count = 0;
                    }
                    u64 sw = w[i + 4], sh = w[i + 5];
                    u64 sbpp = (smode == 4) ? 1 : 4;
                    u64 sbpr = ((sw * sbpp) + 255ull) & ~255ull;
                    u64 sb = (sbpr * sh + 255ull) & ~255ull;
                    sync_depth_run_bytes += sb;
                    sync_depth_run_count++;
                    if (sync_depth_run_bytes > sync_depth_max_bytes) sync_depth_max_bytes = sync_depth_run_bytes;
                }
            }
            if (!is_write_sdepth) {
                sync_depth_run_bytes = 0;
                sync_depth_run_count = 0;
            }
            i += l;
        }
        static u64 rect_ring_serial[16], depth_ring_serial[16];
        static __strong id<MTLBuffer> rect_ring_buf[16], depth_ring_buf[16];
        static u64 scratch_serial[32];
        static __strong id<MTLBuffer> scratch_buf[32];
        // A completion handler is still to read it (`timed_done`).
        static _Atomic int scratch_held[32];
        id<MTLBuffer> scratch = nil;
        int scratch_slot = -1, rect_slot = -1, depth_slot = -1;
        u64 *clamped_at = NULL, scratch_used = 16, indirect_seen = 0;
        // Where a pass's search for draws to clamp stopped: a later pass before
        // it would stop there too, and find them all clamped.
        u64 clamp_scanned_to = 0;
        if (clamp_scan_once < 0) {
            const char *v = getenv("MACBOX_METAL_CLAMP_SCAN_ONCE");
            clamp_scan_once = !v || strcmp(v, "0") != 0;
        }
        u64 done_serial = (indirect || tlab_bytes || rect_scratch_bytes || sync_depth_max_bytes) ? event.signaledValue : 0;
        id<MTLBuffer> rect_scratch = rect_scratch_bytes > 0
            ? acquire_private_scratch(rect_ring_buf, rect_ring_serial, 16, rect_scratch_bytes, done_serial, &rect_slot)
            : nil;
        id<MTLBuffer> depth_scratch = sync_depth_max_bytes > 0
            ? acquire_private_scratch(depth_ring_buf, depth_ring_serial, 16, sync_depth_max_bytes, done_serial, &depth_slot)
            : nil;
        u64 *rect_offs = rect_expands ? calloc(rect_expands, sizeof(u64)) : NULL;
        u64 rect_scratch_used = 0, rect_seen = 0, rect_prepped = 0;
        if (indirect) {
            for (int i = 0; i < 32; i++) {
                if (scratch_buf[i] && scratch_serial[i] <= done_serial && !atomic_load(&scratch_held[i]) && scratch_buf[i].length >= scratch_bytes) {
                    scratch = scratch_buf[i];
                    scratch_slot = i;
                    break;
                }
            }
            if (!scratch) {
                u64 want = (scratch_bytes + 65535) & ~65535ull;
                scratch = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (scratch) {
                    for (int i = 0; i < 32; i++) {
                        if (!scratch_buf[i] || (scratch_serial[i] <= done_serial && !atomic_load(&scratch_held[i]))) {
                            scratch_buf[i] = scratch;
                            scratch_slot = i;
                            break;
                        }
                    }
                }
            }
            // All this submission uses, not only the budget word: where the GPU
            // gives up before a clamp ran, its draws and dispatches must find
            // counts of 0 and not what an earlier submission left there.
            if (scratch) memset(scratch.contents, 0, scratch_bytes);
            clamped_at = calloc(indirect, sizeof(u64));
        }
        static u64 tlab_serial[32];
        static __strong id<MTLBuffer> tlab_buf[32];
        id<MTLBuffer> tlab = nil;
        uint8_t *tlab_ptr = NULL;
        u64 tlab_cap = 0, tlab_used = 0;
        int tlab_slot = -1;
        if (tlab_bytes) {
            for (int i = 0; i < 32; i++) {
                if (tlab_buf[i] && tlab_serial[i] <= done_serial && tlab_buf[i].length >= tlab_bytes) {
                    tlab = tlab_buf[i];
                    tlab_slot = i;
                    break;
                }
            }
            if (!tlab) {
                u64 want = (tlab_bytes + 262143) & ~262143ull;
                if (want < 1048576) want = 1048576;
                tlab = [device newBufferWithLength:want options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                if (tlab) {
                    for (int i = 0; i < 32; i++) {
                        if (!tlab_buf[i] || tlab_serial[i] <= done_serial) {
                            tlab_buf[i] = tlab;
                            tlab_slot = i;
                            break;
                        }
                    }
                }
            }
            if (tlab) {
                tlab_ptr = (uint8_t *)tlab.contents;
                tlab_cap = tlab.length;
            }
        }
        u64 at = 0;
        int ok = 1;
        while (at < a->words) {
            u64 header = w[at];
            u64 kind = header & 0xffff, len = (header >> 16) & 0xffff;
            if (len == 0 || at + len > a->words) { ok = 0; break; }
            const u64 *o = w + at + 1;
            // Its time is that of the dispatches of its number alone.
            if (__builtin_expect(timed_cur != NULL, 0) && kind != K_BARRIER && TIMED_NUMBER(header) != timed_cur->number) { END_COMPUTE }
            switch (kind) {
            case K_INDIRECT: {
                if (len != 17) { ok = 0; break; }
                u64 k = indirect_seen++, records = o[4];
                if (!records) { rect_expanded_next = 0; break; }
                u64 off = ~0ull;
                if (o[0] == 2) {
                    // A marked one runs from clamped records, which tell its
                    // thread groups later; the clamp is not in its time.
                    int number = TIMED_NUMBER(header), clamped = clamped_at && clamped_at[k];
                    if (timed_cur && !clamped) { END_COMPUTE }
                    if (number < 0 || !clamped) { COMPUTE }
                    if (number < 0 && direct_ind_c > 0 && o[5] == 0 && records == 1 && o[1]) {
                        if (direct_ind_c == 2 && compute_wrote_since_enc && (ind_c_saw_barrier || (cur_cpipe && cur_cpipe != o[8]))) {
                            END_COMPUTE
                            COMPUTE
                        } else if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            st_bc_imp++;
                            compute_dirty = 0;
                        }
                        GPROF_SPLIT_COMPUTE(o[8]);
                        COMPUTE
                        st_icu1++;
                        if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; ERR_CPIPE(o[8], 2); }
                        err_cenc_used = 1;
                        if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                        if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                        if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                            u64 toff = tlab_used;
                            memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                            tlab_used += (o[12] + 15) & ~15ull;
                            if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                            else [compute setBufferOffset:toff atIndex:2];
                        } else if (o[12]) {
                            [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                            cur_ctlab = 0;
                        }
                        [compute dispatchThreadgroupsWithIndirectBuffer:OBJ(o[1]) indirectBufferOffset:o[2]
                                                  threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                        GPROF_TAG(1);
                        GPROF_CPIPE(o[8]);
                        GPROF_DISP(1);
                        st_icc += 1;
                        compute_dirty = 1;
                        compute_wrote_since_enc = 1;
                        break;
                    }
                    if (clamped_at && clamped_at[k]) {
                        off = clamped_at[k];
                    } else if (scratch && clamped_at) {
                        // Batch all kind-2 K_INDIRECTs across barrier-free compute dispatches,
                        // texture-only barriers (K_BARRIER_NO_IND), and texture-only UAV clears,
                        // cutting redundant clamp + MTLFence compute encoder splits.
                        u64 n_jobs = 0;
                        for (u64 si = at, sk = k; si < a->words;) {
                            u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                            if (sl == 0) break;
                            if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                if (!clamped_at[sk] && w[si + 5] && w[si + 2]) n_jobs++;
                                sk++;
                            } else if ((skind == K_DISPATCH && sl == 12)
                                       || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                       || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                // Cannot modify indirect argument buffers: safe to look past.
                            } else {
                                break;
                            }
                            si += sl;
                        }
                        if (n_jobs > 0) {
                            u64 jobs_off = scratch_used;
                            scratch_used += n_jobs * sizeof(struct clamp_job);
                            struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                            u64 ji = 0;
                            for (u64 si = at, sk = k; si < a->words && ji < n_jobs;) {
                                u64 sh = w[si], sl = (sh >> 16) & 0xffff, skind = sh & 0xffff;
                                if (sl == 0) break;
                                if (skind == K_INDIRECT && sl == 17 && w[si + 1] == 2) {
                                    const u64 *co = w + si + 1;
                                    if (!clamped_at[sk] && co[4] && co[1]) {
                                        u64 out_off = scratch_used;
                                        scratch_used += (co[4] * 20 + 15) & ~15ull;
                                        __unsafe_unretained id<MTLBuffer> inb = OBJ(co[1]);
                                        __unsafe_unretained id<MTLBuffer> cntb = co[5] ? OBJ(co[5]) : nil;
                                        jobs[ji++] = (struct clamp_job){
                                            .in_gpu = inb.gpuAddress + co[2],
                                            .count_gpu = cntb ? (cntb.gpuAddress + co[6]) : 0,
                                            .out_off = (uint32_t)out_off,
                                            .kind = 2,
                                            .stride = (uint32_t)co[3],
                                            .records = (uint32_t)co[4],
                                            .counted = co[5] != 0,
                                            .widest = (uint32_t)co[7],
                                            .vertices = 0,
                                            .min_vertices = 0,
                                        };
                                        clamped_at[sk] = out_off;
                                    }
                                    sk++;
                                } else if ((skind == K_DISPATCH && sl == 12)
                                           || (skind == K_BARRIER && (sh & K_BARRIER_NO_IND) != 0)
                                           || (skind == K_CLEAR_UAV && sl == 8 && w[si + 1] >= 1)) {
                                    // Cannot modify indirect argument buffers: keep scanning.
                                } else {
                                    break;
                                }
                                si += sl;
                            }
                            ERR_AUX_COMPUTE("aux:clamp-dispatch");
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                            GPROF_TAG(2);
                            st_icb++;
                            // End and restart the compute encoder so the indirect command
                            // processor waits on the MTLFence before reading clamped args
                            // from `scratch` (`MTLBarrierScopeBuffers` only orders shader
                            // buffer reads, not indirect dispatch fetches).
                            END_COMPUTE
                            if (number < 0) { COMPUTE }
                        }
                        off = clamped_at[k] ? clamped_at[k] : ~0ull;
                    }
                    if (off == ~0ull) break;
                    GPROF_SPLIT_COMPUTE(o[8]);
                    TIME_COMPUTE(number);
                    COMPUTE
                    if (compute_dirty && serial_compute == 2 && cur_cpipe && cur_cpipe != o[8]) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        st_bc_imp++;
                        compute_dirty = 0;
                    }
                    if (o[5] == 0 && records == 1) st_icu1++;
                    if (cur_cpipe != o[8]) { [compute setComputePipelineState:OBJ(o[8])]; cur_cpipe = o[8]; ERR_CPIPE(o[8], 1); }
                    err_cenc_used = 1;
                    if (o[9] && cur_ch0 != o[9]) { [compute setBuffer:OBJ(o[9]) offset:0 atIndex:0]; cur_ch0 = o[9]; }
                    if (o[10] && cur_ch1 != o[10]) { [compute setBuffer:OBJ(o[10]) offset:0 atIndex:1]; cur_ch1 = o[10]; }
                    if (tlab_ptr && o[12] && tlab_used + o[12] <= tlab_cap) {
                        u64 toff = tlab_used;
                        memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[11], o[12]);
                        tlab_used += (o[12] + 15) & ~15ull;
                        if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                        else [compute setBufferOffset:toff atIndex:2];
                    } else if (o[12]) {
                        [compute setBytes:(const void *)(uintptr_t)o[11] length:o[12] atIndex:2];
                        cur_ctlab = 0;
                    }
                    if (timed_cur) timed_note_indirect(timed, timed_cur, off, records);
                    for (u64 r = 0; r < records; r++)
                        [compute dispatchThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:off + 20 * r
                                                 threadsPerThreadgroup:MTLSizeMake(o[13], o[14], o[15])];
                    GPROF_TAG(1);
                    GPROF_CPIPE(o[8]);
                    GPROF_DISP(records);
                    st_icc += records;
                    compute_dirty = 1;
                    compute_wrote_since_enc = 1;
                    break;
                }
                if (!render) { ok = 0; break; }
                off = clamped_at ? clamped_at[k] : 0;
                if (!off || off == ~0ull) {
                    // No clamped records, so the draw cannot run: its pass's
                    // clamp scan (K_PASS) stopped at a barrier without
                    // K_BARRIER_NO_IND before it, or there was no scratch.
                    static _Atomic u64 unclamped_logged;
                    if (atomic_fetch_add(&unclamped_logged, 1) < 3)
                        fprintf(stderr, "macbox_metal: an indirect draw at word %llu had no clamped records and did not run\n", at);
                    st_irun++;
                    rect_expanded_next = 0;
                    break;
                }
                render_dirty = 1;
                st_irc += records;
                if (o[0] == 4 || o[0] == 5) {
                    uint32_t vertices = (uint32_t)o[8], prims = (uint32_t)o[9];
                    if (!vertices || !prims) break;
                    struct draw_info info = {
                        .index_type = (uint16_t)(o[0] == 5 ? o[11] : 0), .topology = 3,
                        .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                        .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[10] ? o[10] : 1),
                        .index_buffer = o[0] == 5 ? o[12] : 0,
                    };
                    [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                    [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                    for (u64 r = 0; r < records; r++) {
                        u64 rec = off + 32 * r;
                        [render setObjectBuffer:scratch offset:rec atIndex:4];
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec + 20
                                           threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                    }
                    break;
                }
                for (u64 r = 0; r < records; r++) {
                    u64 rec = off + 20 * r;
                    if (o[0] == 0 || (o[0] == 1 && rect_expanded_next))
                        [render drawPrimitives:(MTLPrimitiveType)o[8] indirectBuffer:scratch indirectBufferOffset:rec];
                    else if (o[0] == 1)
                        [render drawIndexedPrimitives:(MTLPrimitiveType)o[8] indexType:o[9] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                          indexBuffer:OBJ(o[10]) indexBufferOffset:o[11] indirectBuffer:scratch indirectBufferOffset:rec];
                    else
                        [render drawMeshThreadgroupsWithIndirectBuffer:scratch indirectBufferOffset:rec
                                           threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                                             threadsPerMeshThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                }
                rect_expanded_next = 0;
                break;
            }
            case K_DISPATCH:
                if (len != 12) { ok = 0; break; }
                GPROF_SPLIT_COMPUTE(o[0]);
                TIME_COMPUTE(TIMED_NUMBER(header));
                COMPUTE
                if (compute_dirty && (serial_compute == 2 || serial_compute == 3) && cur_cpipe && cur_cpipe != o[0]) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc_imp++;
                    compute_dirty = 0;
                }
                if (cur_cpipe != o[0]) { [compute setComputePipelineState:OBJ(o[0])]; cur_cpipe = o[0]; ERR_CPIPE(o[0], 0); }
                err_cenc_used = 1;
                if (o[1] && cur_ch0 != o[1]) { [compute setBuffer:OBJ(o[1]) offset:0 atIndex:0]; cur_ch0 = o[1]; }
                if (o[2] && cur_ch1 != o[2]) { [compute setBuffer:OBJ(o[2]) offset:0 atIndex:1]; cur_ch1 = o[2]; }
                if (tlab_ptr && o[4] && tlab_used + o[4] <= tlab_cap) {
                    u64 toff = tlab_used;
                    memcpy(tlab_ptr + toff, (const void *)(uintptr_t)o[3], o[4]);
                    tlab_used += (o[4] + 15) & ~15ull;
                    if (!cur_ctlab) { [compute setBuffer:tlab offset:toff atIndex:2]; cur_ctlab = 1; }
                    else [compute setBufferOffset:toff atIndex:2];
                } else if (o[4]) {
                    [compute setBytes:(const void *)(uintptr_t)o[3] length:o[4] atIndex:2];
                    cur_ctlab = 0;
                }
                [compute dispatchThreadgroups:MTLSizeMake(o[5], o[6], o[7])
                        threadsPerThreadgroup:MTLSizeMake(o[8], o[9], o[10])];
                if (timed_cur) timed_cur->groups += o[5] * o[6] * o[7];
                GPROF_TAG(1);
                GPROF_CPIPE(o[0]);
                GPROF_DISP(1);
                st_disp++;
                compute_dirty = 1;
                compute_wrote_since_enc = 1;
                break;
            case K_BARRIER:
                if (header & K_BARRIER_ADDRESSES) {
                    // The blit waits for all encoded before, in earlier
                    // command buffers too, and ends what is open.
                    BLIT
                    END_BLIT
                    if (!address_event) address_event = [device newSharedEvent];
                    [commands encodeSignalEvent:address_event value:++address_waits];
                    [commands encodeWaitForEvent:address_event value:address_waits];
                    st_bw++;
                    break;
                }
                // Inside a compute encoder or a render pass, a memory barrier;
                // skip redundant barriers with no intervening work (new encoders
                // already synchronized via `waitForFence:`).
                if (compute && compute_dirty) {
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    st_bc++;
                    compute_dirty = 0;
                }
                if (compute && (header & K_BARRIER_NO_IND) == 0) ind_c_saw_barrier = 1;
                if (render && render_dirty) {
                    [render memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                                       afterStages:ALL_RENDER
                                      beforeStages:ALL_RENDER];
                    st_br++;
                    render_dirty = 0;
                }
                // Between an open pass and the next too (it may have drawn or only
                // cleared), which otherwise waits for it with its fragments only.
                if (render || rfence_armed) render_barrier_pending = 1;
                END_BLIT
                END_ACCEL
                break;
            case K_COPY:
                if (len != 6) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] toBuffer:OBJ(o[2]) destinationOffset:o[3] size:o[4]];
                break;
            case K_FILL:
                if (len != 5) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit fillBuffer:OBJ(o[0]) range:NSMakeRange(o[1], o[2]) value:(uint8_t)o[3]];
                break;
            case K_PASS: {
                if (len != 53) { ok = 0; break; }
                END_BLIT
                END_ACCEL
                END_RENDER
                // Hoist indirect-draw clamping across all consecutive barrier-free render
                // passes (no intervening K_BARRIER / compute / blit), avoiding redundant
                // RENDER -> COMPUTE(clamp) -> RENDER pipeline drains between back-to-back
                // render passes and keeping TBDR vertex/fragment overlap intact.
                if (clamped_at && scratch) {
                    u64 n_jobs = 0, i = at + len;
                    for (u64 k = indirect_seen; i >= clamp_scanned_to && i < a->words;) {
                        u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                        if (l == 0) break;
                        if (sk == K_INDIRECT && l == 17) {
                            if (w[i + 1] == 2) break;
                            if (!clamped_at[k] && w[i + 5] && w[i + 2]) n_jobs++;
                            k++;
                        } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                   || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                   || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                   || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                   || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                   || sk == K_EXPAND_RECTS_INDIRECT || sk == K_CLEAR_RECT
                                   || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                            // Barrier-free render pass or texture-only barrier: safe to hoist clamps across.
                        } else {
                            break;
                        }
                        i += l;
                    }
                    if (clamp_scan_once && i > clamp_scanned_to) clamp_scanned_to = i;
                    if (n_jobs > 0) {
                        u64 jobs_off = scratch_used;
                        scratch_used += n_jobs * sizeof(struct clamp_job);
                        struct clamp_job *jobs = (struct clamp_job *)((uint8_t *)scratch.contents + jobs_off);
                        u64 ji = 0;
                        for (u64 i = at + len, k = indirect_seen; i < a->words && ji < n_jobs;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff, sk = h & 0xffff;
                            if (l == 0) break;
                            if (sk == K_INDIRECT && l == 17) {
                                if (w[i + 1] == 2) break;
                                const u64 *c = w + i + 1;
                                if (!clamped_at[k] && c[4] && c[1]) {
                                    u64 rec_bytes = c[0] >= 4 ? 32 : 20;
                                    u64 out_off = scratch_used;
                                    scratch_used += (c[4] * rec_bytes + 15) & ~15ull;
                                    __unsafe_unretained id<MTLBuffer> inb = OBJ(c[1]);
                                    __unsafe_unretained id<MTLBuffer> cntb = c[5] ? OBJ(c[5]) : nil;
                                    jobs[ji++] = (struct clamp_job){
                                        .in_gpu = inb.gpuAddress + c[2],
                                        .count_gpu = cntb ? (cntb.gpuAddress + c[6]) : 0,
                                        .out_off = (uint32_t)out_off,
                                        .kind = (uint32_t)c[0],
                                        .stride = (uint32_t)c[3],
                                        .records = (uint32_t)c[4],
                                        .counted = c[5] != 0,
                                        .widest = (uint32_t)c[7],
                                        .vertices = (uint32_t)(c[0] >= 4 ? c[8] : 0),
                                        .min_vertices = c[0] <= 1 ? (uint32_t)primitive_vertices(c[8]) : 0,
                                    };
                                    clamped_at[k] = out_off;
                                }
                                k++;
                            } else if (sk == K_PASS || sk == K_END_PASS || sk == K_RENDER_PIPELINE
                                       || sk == K_RASTER || sk == K_VIEWPORTS || sk == K_SCISSORS
                                       || sk == K_BLEND_COLOR || sk == K_STENCIL_REF || sk == K_ARGS
                                       || sk == K_DRAW || sk == K_DRAW_INDEXED || sk == K_VERTEX_BUFFERS
                                       || sk == K_DRAW_GEOMETRY || sk == K_DRAW_MESH
                                       || sk == K_EXPAND_RECTS_INDIRECT || sk == K_CLEAR_RECT
                                       || (sk == K_BARRIER && (h & K_BARRIER_NO_IND) != 0)) {
                                // Keep scanning the same render-pass region.
                            } else {
                                break;
                            }
                            i += l;
                        }
                        ERR_AUX_COMPUTE("aux:clamp-draw");
                        COMPUTE
                        if (compute_dirty) {
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                            compute_dirty = 0;
                        }
                        dispatch_clamp_batch(compute, scratch, jobs_off, ji);
                        GPROF_TAG(2);
                        st_irb++;
                        RESET_COMPUTE_CACHE();
                    }
                    // GPU-side indirect RECTANGLE_LIST vertex expansion right after clamping.
                    if (rect_scratch && rect_offs) {
                        u64 n_rects_pass = 0;
                        for (u64 i = at + len; i < a->words;) {
                            u64 h = w[i], l = (h >> 16) & 0xffff;
                            if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                            if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) n_rects_pass++;
                            i += l;
                        }
                        if (n_rects_pass > 0) {
                            id<MTLComputePipelineState> ep = expand_rects_pipeline(0);
                            id<MTLComputePipelineState> rp = expand_rects_pipeline(1);
                            ERR_AUX_COMPUTE("aux:rect-expand");
                            COMPUTE
                            [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            for (u64 i = at + len, k = indirect_seen; i < a->words;) {
                                u64 h = w[i], l = (h >> 16) & 0xffff;
                                if (l == 0 || (h & 0xffff) == K_END_PASS || (h & 0xffff) == K_PASS) break;
                                if ((h & 0xffff) == K_EXPAND_RECTS_INDIRECT && l >= 9) {
                                    // Find the immediately following K_INDIRECT's clamped slot `k` and rewrite once.
                                    u64 group_start = i, group_end = i;
                                    u64 min_max_rects = ~0ull, group_records = 1;
                                    uint32_t group_indexed = 0;
                                    while (group_end < a->words) {
                                        u64 gh = w[group_end], gl = (gh >> 16) & 0xffff;
                                        if (gl == 0 || (gh & 0xffff) != K_EXPAND_RECTS_INDIRECT || gl < 9) break;
                                        // The slots' bounds are equal when there is more than one record.
                                        if ((w[group_end + 5] & 0xffffffffu) < min_max_rects) min_max_rects = w[group_end + 5] & 0xffffffffu;
                                        group_records = w[group_end + 5] >> 32;
                                        if ((w[group_end + 1] >> 33) & 1u) group_indexed = 1;
                                        group_end += gl;
                                    }
                                    u64 args_off = (k < indirect) ? clamped_at[k] : 0;
                                    for (u64 gi = group_start; gi < group_end;) {
                                        u64 gl = (w[gi] >> 16) & 0xffff;
                                        const u64 *ro = w + gi + 1;
                                        u64 stride = ro[3] & 0xffffffffu, src_verts = ro[3] >> 32;
                                        u64 max_rects = ro[4] & 0xffffffffu, records = ro[4] >> 32, elen = ro[5];
                                        uint32_t is_idx = (uint32_t)((ro[0] >> 33) & 1u);
                                        uint32_t wide_idx = (uint32_t)((ro[0] >> 32) & 1u);
                                        if (elen > 16) elen = 16;
                                        u64 out_b = (max_rects * records * 6ull * stride + 15) & ~15ull;
                                        u64 out_off = rect_scratch_used;
                                        rect_scratch_used += out_b;
                                        if (rect_prepped < rect_expands) rect_offs[rect_prepped++] = out_off;
                                        if (ep && args_off && ro[1] && (!is_idx || ro[6]) && max_rects > 0 && records > 0 && stride > 0) {
                                            struct rect_expand_params prm = {0};
                                            prm.stride = (uint32_t)stride;
                                            prm.max_rects = (uint32_t)max_rects;
                                            prm.elems_len = (uint32_t)elen;
                                            prm.indexed = is_idx ? (wide_idx ? 2u : 1u) : 0u;
                                            prm.src_verts = (uint32_t)src_verts;
                                            for (u64 ei = 0; ei < elen; ei++) {
                                                u64 ew = ro[8 + ei];
                                                prm.elem_off[ei] = (uint32_t)(ew & 0xffffffffu);
                                                prm.elem_kind[ei] = (uint32_t)((ew >> 32) & 0xffu);
                                                prm.elem_n[ei] = (uint32_t)((ew >> 40) & 0xffu);
                                            }
                                            [compute setComputePipelineState:ep];
                                            [compute setBuffer:scratch offset:args_off atIndex:0];
                                            [compute setBuffer:OBJ(ro[1]) offset:ro[2] atIndex:1];
                                            [compute setBuffer:rect_scratch offset:out_off atIndex:2];
                                            [compute setBytes:&prm length:sizeof(prm) atIndex:3];
                                            [compute setBuffer:(is_idx ? OBJ(ro[6]) : scratch) offset:(is_idx ? ro[7] : 0) atIndex:4];
                                            [compute dispatchThreadgroups:MTLSizeMake((max_rects + 63) / 64, records, 1)
                                                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                        }
                                        gi += gl;
                                    }
                                    if (rp && args_off && min_max_rects != ~0ull && group_records) {
                                        struct rect_rewrite_params rw = { (uint32_t)min_max_rects, group_indexed };
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                        [compute setComputePipelineState:rp];
                                        [compute setBuffer:scratch offset:args_off atIndex:0];
                                        [compute setBytes:&rw length:sizeof(rw) atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(group_records, 1, 1)
                                                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    }
                                    RESET_COMPUTE_CACHE();
                                    i = group_end;
                                    continue;
                                }
                                if ((h & 0xffff) == K_INDIRECT && l == 17) k++;
                                i += l;
                            }
                        }
                    }
                }
                END_COMPUTE
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                static const MTLLoadAction loads[3] = {MTLLoadActionLoad, MTLLoadActionClear, MTLLoadActionDontCare};
                static const MTLStoreAction stores[2] = {MTLStoreActionStore, MTLStoreActionDontCare};
                packed_color_target = MTLPixelFormatInvalid;
                for (int i = 0; i < 8; i++) {
                    const u64 *c = o + 5 * i;
                    if (!c[0]) continue;
                    __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *d = pass.colorAttachments[i];
                    __unsafe_unretained id<MTLTexture> ct = OBJ(c[0]);
                    d.texture = ct;
                    if (i == 0 && !o[40] && !o[44] && ct.sampleCount == 1 &&
                        (ct.pixelFormat == MTLPixelFormatRG11B10Float || ct.pixelFormat == MTLPixelFormatRGBA8Unorm)) {
                        packed_color_target = ct.pixelFormat;
                    } else {
                        packed_color_target = MTLPixelFormatInvalid;
                    }
                    d.level = c[1] & 0xffff;
                    // A 3D texture's slices are its depth planes.
                    if (ct.textureType == MTLTextureType3D) d.depthPlane = c[1] >> 16 & 0xffff;
                    else d.slice = c[1] >> 16 & 0xffff;
                    d.loadAction = loads[(c[2] & 0xff) % 3];
                    d.storeAction = stores[(c[2] >> 8 & 0xff) % 2];
                    float cc[4] = {as_float(c[3]), as_float(c[3] >> 32), as_float(c[4]), as_float(c[4] >> 32)};
                    int is_signed = 0, bits[4];
                    if (integer_channels(ct.pixelFormat, &is_signed, bits)) {
                        d.clearColor = MTLClearColorMake(integer_clear_value(cc[0], is_signed, bits[0]),
                                                         integer_clear_value(cc[1], is_signed, bits[1]),
                                                         integer_clear_value(cc[2], is_signed, bits[2]),
                                                         integer_clear_value(cc[3], is_signed, bits[3]));
                    } else {
                        d.clearColor = MTLClearColorMake(cc[0], cc[1], cc[2], cc[3]);
                    }
                }
                const u64 *dp = o + 40, *st = o + 44;
                if (dp[0]) {
                    __unsafe_unretained MTLRenderPassDepthAttachmentDescriptor *da = pass.depthAttachment;
                    da.texture = OBJ(dp[0]);
                    da.level = dp[1] & 0xffff;
                    da.slice = dp[1] >> 16 & 0xffff;
                    da.loadAction = loads[(dp[2] & 0xff) % 3];
                    da.storeAction = stores[(dp[2] >> 8 & 0xff) % 2];
                    da.clearDepth = as_float(dp[3]);
                }
                if (st[0]) {
                    __unsafe_unretained MTLRenderPassStencilAttachmentDescriptor *sa = pass.stencilAttachment;
                    sa.texture = OBJ(st[0]);
                    sa.level = st[1] & 0xffff;
                    sa.slice = st[1] >> 16 & 0xffff;
                    sa.loadAction = loads[(st[2] & 0xff) % 3];
                    sa.storeAction = stores[(st[2] >> 8 & 0xff) % 2];
                    sa.clearStencil = (uint32_t)st[3];
                }
                // A pass with no attachment (rasterizing for its side effects)
                // needs its size and sample count given.
                pass.renderTargetWidth = o[48];
                pass.renderTargetHeight = o[49];
                pass.defaultRasterSampleCount = o[50] ? o[50] : 1;
                if (o[51] > 1) pass.renderTargetArrayLength = o[51];
                int has_color_att = 0;
                for (int ci = 0; ci < 8; ci++) {
                    if (o[5 * ci]) { has_color_att = 1; break; }
                }
                if (small_tiles < 0) {
                    const char *v = getenv("MACBOX_METAL_SMALL_TILES");
                    small_tiles = !v || strcmp(v, "0") != 0;
                }
                if (small_tiles && !has_color_att && !dp[0] && !st[0] && o[48] <= 256 && o[49] <= 256)
                    pass.tileWidth = pass.tileHeight = 16;
                if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                    pass.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_cur = (int)gprof_rc;
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(has_color_att ? 0 : 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)o[48], .rh = (uint16_t)o[49], .cpipe = 0,
                    };
                    gprof_nsamp += 4;
                } else {
                    if (gprof_sb) atomic_fetch_add(&gprof_dropped, 1);
                    gprof_cur = -1;
                }
                render = [commands renderCommandEncoderWithDescriptor:pass];
                if (!render) { ok = 0; break; }
                if (__builtin_expect(err_info > 0, 0)) {
                    render.label = [NSString stringWithFormat:@"render#%llu(%llux%llu%s)", (unsigned long long)(st_renc + 1),
                                                              (unsigned long long)o[48], (unsigned long long)o[49], has_color_att ? "" : ",depth"];
                }
                st_renc++;
                cb_encoded = 1;
                RESET_RENDER_CACHE();
                [render waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) {
                    if (render_barrier_pending || !tbdr_pipeline) {
                        [render waitForFence:rfence beforeStages:ALL_RENDER];
                        render_barrier_pending = 0;
                    } else {
                        [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                        st_rpipe++;
                    }
                }
                pass_w = o[48];
                pass_h = o[49];
                break;
            }
            case K_END_PASS:
                END_RENDER
                break;
            case K_RENDER_PIPELINE:
                if (len != 3 || !render) { ok = 0; break; }
                if (cur_rpipe != o[0]) {
                    id<MTLRenderPipelineState> pipeline = OBJ(o[0]);
                    if (packed_color_target != MTLPixelFormatInvalid) pipeline = pipeline_for_color_target(pipeline, packed_color_target);
                    [render setRenderPipelineState:pipeline];
                    cur_rpipe = o[0];
                }
                if (cur_rdstate != o[1]) { [render setDepthStencilState:o[1] ? OBJ(o[1]) : default_depth]; cur_rdstate = o[1]; }
                break;
            case K_RASTER:
                if (len != 8 || !render) { ok = 0; break; }
                if (!cur_has_raster || memcmp(cur_raster, o, sizeof(cur_raster)) != 0) {
                    memcpy(cur_raster, o, sizeof(cur_raster));
                    cur_has_raster = 1;
                    [render setCullMode:(MTLCullMode)o[0]];
                    [render setFrontFacingWinding:(MTLWinding)o[1]];
                    [render setTriangleFillMode:(MTLTriangleFillMode)o[2]];
                    [render setDepthBias:as_float(o[3]) slopeScale:as_float(o[4]) clamp:as_float(o[5])];
                    [render setDepthClipMode:(MTLDepthClipMode)o[6]];
                }
                break;
            case K_VIEWPORTS: {
                if (len < 2 || !render || len != 2 + 3 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 vn = o[0];
                if (cur_vp_n == vn && memcmp(cur_vp, o + 1, vn * 3 * sizeof(u64)) == 0) break;
                cur_vp_n = vn;
                memcpy(cur_vp, o + 1, vn * 3 * sizeof(u64));
                MTLViewport v[16];
                for (u64 i = 0; i < vn; i++) {
                    const u64 *x = o + 1 + 3 * i;
                    v[i] = (MTLViewport){as_float(x[0]), as_float(x[0] >> 32), as_float(x[1]), as_float(x[1] >> 32),
                                         as_float(x[2]), as_float(x[2] >> 32)};
                }
                [render setViewports:v count:vn];
                break;
            }
            case K_SCISSORS: {
                if (len < 2 || !render || len != 2 + 2 * o[0] || o[0] > 16) { ok = 0; break; }
                u64 sn = o[0];
                if (cur_sc_n == sn && memcmp(cur_sc, o + 1, sn * 2 * sizeof(u64)) == 0) break;
                cur_sc_n = sn;
                memcpy(cur_sc, o + 1, sn * 2 * sizeof(u64));
                MTLScissorRect r[16];
                for (u64 i = 0; i < sn; i++) {
                    const u64 *x = o + 1 + 2 * i;
                    NSUInteger sx = (NSUInteger)(x[0] & 0xffffffff), sy = (NSUInteger)(x[0] >> 32);
                    NSUInteger sw = (NSUInteger)(x[1] & 0xffffffff), sh = (NSUInteger)(x[1] >> 32);
                    if (pass_w && sx > pass_w) sx = pass_w;
                    if (pass_h && sy > pass_h) sy = pass_h;
                    if (pass_w && sx + sw > pass_w) sw = pass_w - sx;
                    if (pass_h && sy + sh > pass_h) sh = pass_h - sy;
                    r[i] = (MTLScissorRect){sx, sy, sw, sh};
                }
                [render setScissorRects:r count:sn];
                break;
            }
            case K_BLEND_COLOR:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_blend || cur_blend[0] != o[0] || cur_blend[1] != o[1]) {
                    cur_blend[0] = o[0]; cur_blend[1] = o[1]; cur_has_blend = 1;
                    [render setBlendColorRed:as_float(o[0]) green:as_float(o[0] >> 32) blue:as_float(o[1]) alpha:as_float(o[1] >> 32)];
                }
                break;
            case K_STENCIL_REF:
                if (len != 3 || !render) { ok = 0; break; }
                if (!cur_has_sref || cur_sref[0] != o[0] || cur_sref[1] != o[1]) {
                    cur_sref[0] = o[0]; cur_sref[1] = o[1]; cur_has_sref = 1;
                    [render setStencilFrontReferenceValue:(uint32_t)o[0] backReferenceValue:(uint32_t)o[1]];
                }
                break;
            case K_ARGS: {
                if (len != 6 || !render) { ok = 0; break; }
                const void *bytes = (const void *)(uintptr_t)o[1];
                int use_tlab = (tlab_ptr && o[2] && tlab_used + o[2] <= tlab_cap);
                u64 toff = 0;
                if (use_tlab) {
                    toff = tlab_used;
                    memcpy(tlab_ptr + toff, bytes, o[2]);
                    tlab_used += (o[2] + 15) & ~15ull;
                }
                // A stage with no root bytes binds nothing at 2 (Metal's API
                // validation rejects setBytes of length 0); so do dispatches.
                switch (o[0]) {
                case 0:
                    if (o[3] && cur_rh[0][0] != o[3]) { [render setVertexBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[0][0] = o[3]; }
                    if (o[4] && cur_rh[0][1] != o[4]) { [render setVertexBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[0][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[0]) { [render setVertexBuffer:tlab offset:toff atIndex:2]; cur_rtlab[0] = 1; }
                        else [render setVertexBufferOffset:toff atIndex:2];
                    } else if (o[2]) { [render setVertexBytes:bytes length:o[2] atIndex:2]; cur_rtlab[0] = 0; }
                    break;
                case 1:
                    if (o[3] && cur_rh[1][0] != o[3]) { [render setFragmentBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[1][0] = o[3]; }
                    if (o[4] && cur_rh[1][1] != o[4]) { [render setFragmentBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[1][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[1]) { [render setFragmentBuffer:tlab offset:toff atIndex:2]; cur_rtlab[1] = 1; }
                        else [render setFragmentBufferOffset:toff atIndex:2];
                    } else if (o[2]) { [render setFragmentBytes:bytes length:o[2] atIndex:2]; cur_rtlab[1] = 0; }
                    break;
                case 2:
                    if (o[3] && cur_rh[2][0] != o[3]) { [render setMeshBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[2][0] = o[3]; }
                    if (o[4] && cur_rh[2][1] != o[4]) { [render setMeshBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[2][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[2]) { [render setMeshBuffer:tlab offset:toff atIndex:2]; cur_rtlab[2] = 1; }
                        else [render setMeshBufferOffset:toff atIndex:2];
                    } else if (o[2]) { [render setMeshBytes:bytes length:o[2] atIndex:2]; cur_rtlab[2] = 0; }
                    break;
                case 3:
                    if (o[3] && cur_rh[3][0] != o[3]) { [render setObjectBuffer:OBJ(o[3]) offset:0 atIndex:0]; cur_rh[3][0] = o[3]; }
                    if (o[4] && cur_rh[3][1] != o[4]) { [render setObjectBuffer:OBJ(o[4]) offset:0 atIndex:1]; cur_rh[3][1] = o[4]; }
                    if (use_tlab) {
                        if (!cur_rtlab[3]) { [render setObjectBuffer:tlab offset:toff atIndex:2]; cur_rtlab[3] = 1; }
                        else [render setObjectBufferOffset:toff atIndex:2];
                    } else if (o[2]) { [render setObjectBytes:bytes length:o[2] atIndex:2]; cur_rtlab[3] = 0; }
                    break;
                default:
                    ok = 0;
                }
                break;
            }
            case K_DRAW:
                if (len != 6 || !render) { ok = 0; break; }
                if (o[2] < primitive_vertices(o[0])) break;
                render_dirty = 1;
                st_draw++;
                [render drawPrimitives:(MTLPrimitiveType)o[0] vertexStart:o[1] vertexCount:o[2] instanceCount:o[3] baseInstance:o[4]];
                break;
            case K_DRAW_INDEXED:
                if (len != 9 || !render) { ok = 0; break; }
                if (o[1] < primitive_vertices(o[0])) break;
                render_dirty = 1;
                st_draw++;
                [render drawIndexedPrimitives:(MTLPrimitiveType)o[0] indexCount:o[1]
                                    indexType:o[2] ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16
                                  indexBuffer:OBJ(o[3]) indexBufferOffset:o[4]
                                instanceCount:o[5] baseVertex:(NSInteger)o[6] baseInstance:o[7]];
                break;
            case K_UPLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                // A combined depth-stencil texture takes its depth plane
                // (D3D12's plane 0), or its stencil plane where the header says.
                [blit copyFromBuffer:OBJ(o[0]) sourceOffset:o[1] sourceBytesPerRow:o[2] sourceBytesPerImage:o[3]
                          sourceSize:MTLSizeMake(o[10], o[11], o[12]) toTexture:OBJ(o[4]) destinationSlice:o[6]
                    destinationLevel:o[5] destinationOrigin:MTLOriginMake(o[7], o[8], o[9])
                             options:plane_option(OBJ(o[4]), (header & K_COPY_STENCIL_PLANE) != 0)];
                break;
            case K_COPY_TEXTURE:
                if (len != 16) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[1] sourceLevel:o[2] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toTexture:OBJ(o[9]) destinationSlice:o[10]
                     destinationLevel:o[11] destinationOrigin:MTLOriginMake(o[12], o[13], o[14])];
                break;
            case K_DOWNLOAD:
                if (len != 14) { ok = 0; break; }
                BLIT
                GPROF_TAG(2);
                [blit copyFromTexture:OBJ(o[0]) sourceSlice:o[2] sourceLevel:o[1] sourceOrigin:MTLOriginMake(o[3], o[4], o[5])
                           sourceSize:MTLSizeMake(o[6], o[7], o[8]) toBuffer:OBJ(o[9]) destinationOffset:o[10]
               destinationBytesPerRow:o[11] destinationBytesPerImage:o[12]
                              options:plane_option(OBJ(o[0]), (header & K_COPY_STENCIL_PLANE) != 0)];
                break;
            case K_VERTEX_BUFFERS: {
                if (len < 2 || !render || len != 2 + 4 * o[0]) { ok = 0; break; }
                for (u64 i = 0; i < o[0]; i++) {
                    const u64 *b = o + 1 + 4 * i;
                    u64 slot = b[0];
                    if (slot < 32 && cur_vb_set[slot] && cur_vb_buf[slot] == b[1]
                        && cur_vb_off[slot] == b[2] && cur_vb_str[slot] == b[3]) {
                        continue;
                    }
                    if (slot < 32) {
                        cur_vb_set[slot] = 1;
                        cur_vb_buf[slot] = b[1];
                        cur_vb_off[slot] = b[2];
                        cur_vb_str[slot] = b[3];
                    }
                    [render setVertexBuffer:OBJ(b[1]) offset:b[2] attributeStride:b[3] atIndex:6 + slot];
                }
                break;
            }
            case K_DRAW_GEOMETRY: {
                if (len != 11 || !render) { ok = 0; break; }
                uint32_t count = (uint32_t)o[2], instances = (uint32_t)o[3];
                uint32_t vertices = (uint32_t)o[7], prims = (uint32_t)o[8];
                if (!count || !instances || !vertices || !prims) break;
                // {count, instances, first, base instance} drawn, {count,
                // instances, first index, base vertex, base instance} indexed.
                uint32_t args[5] = {count, instances, (uint32_t)o[4], (uint32_t)(o[0] ? o[5] : o[6]), (uint32_t)(o[0] ? o[6] : 0)};
                struct draw_info info = {
                    .index_type = (uint16_t)o[0], .topology = 3,
                    .primitives_per_mesh_group = (uint16_t)prims, .object_group_vertices = (uint16_t)vertices,
                    .mesh_group_primitives = (uint16_t)prims, .geometry_instances = (uint16_t)(o[9] ? o[9] : 1),
                    .index_buffer = o[1],
                };
                [render setObjectBytes:args length:sizeof(args) atIndex:4];
                [render setObjectBytes:&info length:sizeof(info) atIndex:5];
                [render setMeshBytes:&info length:sizeof(info) atIndex:5];
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake((count + vertices - 1) / vertices, instances, 1)
                 threadsPerObjectThreadgroup:MTLSizeMake(vertices, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(prims, 1, 1)];
                break;
            }
            case K_DRAW_MESH:
                if (len != 7 || !render) { ok = 0; break; }
                render_dirty = 1;
                st_mesh++;
                [render drawMeshThreadgroups:MTLSizeMake(o[0], o[1], o[2])
                 threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                   threadsPerMeshThreadgroup:MTLSizeMake(o[3], o[4], o[5])];
                break;
            case K_SYNC_DEPTH: {
                if (len != 6) { ok = 0; break; }
                u64 mode = o[0], dw = o[3], dh = o[4];
                if (mode == 1 || mode == 3 || mode == 5) {
                    if (!o[1] || !o[2] || !dw || !dh) break;
                    st_sdepth++;
                    // Depth/stencil -> color uint twin: compute read of depth/stencil is valid on Metal.
                    u64 pidx = mode == 1 ? 1 : (mode == 3 ? 2 : 3);
                    __unsafe_unretained id<MTLComputePipelineState> sp = sync_depth_pipeline(pidx);
                    if (!sp) break;
                    ERR_AUX_COMPUTE("aux:sync-depth-read");
                    COMPUTE
                    if (compute_dirty) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                        compute_dirty = 0;
                    }
                    [compute setComputePipelineState:sp];
                    cur_cpipe = 0;
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setTexture:OBJ(o[2]) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((dw + 7) / 8, (dh + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    GPROF_TAG(4);
                    int next_read_sync = 0;
                    if (at + len < a->words) {
                        const u64 *nc = w + at + len;
                        u64 nh = nc[0];
                        if ((nh & 0xffff) == K_SYNC_DEPTH && ((nh >> 16) & 0xffff) == 6) {
                            u64 nm = nc[1];
                            next_read_sync = (nm == 1 || nm == 3 || nm == 5);
                        }
                    }
                    if (!next_read_sync) {
                        [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    }
                } else if (mode == 0 || mode == 2 || mode == 4) {
                    // Color uint twin -> depth/stencil: batch consecutive write-syncs
                    // (e.g. 6-slice shadow cubemaps) into disjoint `depth_scratch` offsets
                    // so all source reads and all depth writes each share one encoder.
                    struct dsync_item {
                        __unsafe_unretained id<MTLTexture> sv, st, dt;
                        NSUInteger sl, ss, dl, ds;
                        u64 dw, dh, bpr, bytes, off;
                        MTLBlitOption bopt;
                        int upgraded;
                    };
                    struct dsync_item items[64];
                    u64 n_items = 0, run_off = 0, run_end = at;
                    int any_upgraded = 0, any_native = 0;
                    while (run_end < a->words && n_items < 64) {
                        u64 sh = w[run_end], sk = sh & 0xffff, slen = (sh >> 16) & 0xffff;
                        if (sk != K_SYNC_DEPTH || slen != 6 || run_end + slen > a->words) break;
                        const u64 *so = w + run_end + 1;
                        u64 sm = so[0], sw = so[3], shh = so[4];
                        if (sm != 0 && sm != 2 && sm != 4) break;
                        if (!so[1] || !so[2] || !sw || !shh) {
                            run_end += slen;
                            continue;
                        }
                        __unsafe_unretained id<MTLTexture> sv = OBJ(so[1]);
                        __unsafe_unretained id<MTLTexture> dv = OBJ(so[2]);
                        __unsafe_unretained id<MTLTexture> st = sv.parentTexture ?: sv;
                        NSUInteger sl = sv.parentTexture ? sv.parentRelativeLevel : 0;
                        NSUInteger ss = sv.parentTexture ? sv.parentRelativeSlice : 0;
                        __unsafe_unretained id<MTLTexture> dt = dv.parentTexture ?: dv;
                        NSUInteger dl = dv.parentTexture ? dv.parentRelativeLevel : 0;
                        NSUInteger ds = dv.parentTexture ? dv.parentRelativeSlice : 0;
                        MTLPixelFormat dfmt = dt.pixelFormat;
                        MTLBlitOption bopt = MTLBlitOptionNone;
                        if (dfmt == MTLPixelFormatDepth32Float_Stencil8) {
                            bopt = (sm == 4) ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil;
                        }
                        int upgraded = (sm == 0 && dfmt != MTLPixelFormatDepth16Unorm);
                        u64 bpp = upgraded ? 4 : ((sm == 0) ? 2 : (sm == 2 ? 4 : 1));
                        u64 bpr = ((sw * bpp) + 255ull) & ~255ull;
                        u64 bytes = bpr * shh;
                        u64 aligned_bytes = (bytes + 255ull) & ~255ull;
                        if (!depth_scratch || run_off + bytes > depth_scratch.length) break;
                        items[n_items++] = (struct dsync_item){
                            .sv = sv, .st = st, .dt = dt,
                            .sl = sl, .ss = ss, .dl = dl, .ds = ds,
                            .dw = sw, .dh = shh, .bpr = bpr, .bytes = bytes, .off = run_off,
                            .bopt = bopt, .upgraded = upgraded,
                        };
                        run_off += aligned_bytes;
                        if (upgraded) any_upgraded = 1;
                        else any_native = 1;
                        st_sdepth++;
                        run_end += slen;
                    }
                    if (n_items > 0) {
                        __unsafe_unretained id<MTLComputePipelineState> sp_up = any_upgraded ? sync_depth_pipeline(0) : nil;
                        if (any_upgraded && sp_up) {
                            ERR_AUX_COMPUTE("aux:sync-depth-write");
                            COMPUTE
                            if (compute_dirty) {
                                [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                compute_dirty = 0;
                            }
                            [compute setComputePipelineState:sp_up];
                            RESET_COMPUTE_CACHE();
                            for (u64 k = 0; k < n_items; k++) {
                                if (!items[k].upgraded) continue;
                                uint32_t stride = (uint32_t)(items[k].bpr / 4);
                                [compute setTexture:items[k].sv atIndex:0];
                                [compute setBuffer:depth_scratch offset:items[k].off atIndex:0];
                                [compute setBytes:&stride length:sizeof(stride) atIndex:1];
                                [compute dispatchThreadgroups:MTLSizeMake((items[k].dw + 7) / 8, (items[k].dh + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            }
                            GPROF_TAG(4);
                            compute_dirty = 1;
                        }
                        if (any_native) {
                            if (blit && depth_scratch_dirty) {
                                END_BLIT
                            }
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded) continue;
                                [blit copyFromTexture:items[k].st sourceSlice:items[k].ss sourceLevel:items[k].sl
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                             toBuffer:depth_scratch destinationOffset:items[k].off
                                 destinationBytesPerRow:items[k].bpr destinationBytesPerImage:items[k].bytes];
                            }
                            // Separate write and read on the untracked scratch buffer via a fence.
                            END_BLIT
                        }
                        if (any_native || sp_up) {
                            BLIT
                            GPROF_TAG(1);
                            for (u64 k = 0; k < n_items; k++) {
                                if (items[k].upgraded && !sp_up) continue;
                                [blit copyFromBuffer:depth_scratch sourceOffset:items[k].off
                                   sourceBytesPerRow:items[k].bpr sourceBytesPerImage:items[k].bytes
                                          sourceSize:MTLSizeMake(items[k].dw, items[k].dh, 1)
                                           toTexture:items[k].dt destinationSlice:items[k].ds destinationLevel:items[k].dl
                                   destinationOrigin:MTLOriginMake(0, 0, 0) options:items[k].bopt];
                            }
                            depth_scratch_dirty = 1;
                        }
                    }
                    if (run_end > at) at = run_end - len;
                }
                break;
            }
            case K_SPATIAL_UPSCALE: {
                if (len != 7) { ok = 0; break; }
                id<MTLTexture> src_tex = OBJ(o[0]);
                id<MTLTexture> dst_tex = OBJ(o[1]);
                if (!src_tex || !dst_tex) { ok = 0; break; }
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> src_view = (src_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [src_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : src_tex;
                if (!src_view) { ok = 0; break; }
                if (src_view != src_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:src_view];
                }
                id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                if (!pipeline) { ok = 0; break; }
                uint32_t sizes[] = { (uint32_t)o[2], (uint32_t)o[3], (uint32_t)o[4], (uint32_t)o[5] };
                ERR_AUX_COMPUTE("aux:spatial-upscale");
                COMPUTE
                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                [compute setComputePipelineState:pipeline];
                RESET_COMPUTE_CACHE();
                [compute setTexture:src_view atIndex:0];
                [compute setTexture:dst_tex atIndex:1];
                [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                [compute dispatchThreadgroups:MTLSizeMake((sizes[2]+7)/8, (sizes[3]+7)/8, 1)
                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                GPROF_TAG(4);
                compute_dirty = 0;
                break;
            }
            case K_TEMPORAL_UPSCALE: {
                if (len != 15) { ok = 0; break; }
                id<MTLTexture> color_tex = o[0] ? OBJ(o[0]) : nil;
                id<MTLTexture> depth_tex = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> motion_tex = o[2] ? OBJ(o[2]) : nil;
                id<MTLTexture> exp_tex = o[3] ? OBJ(o[3]) : nil;
                id<MTLTexture> reactive_tex = o[4] ? OBJ(o[4]) : nil;
                id<MTLTexture> dst_tex = o[5] ? OBJ(o[5]) : nil;
                if (!color_tex || !dst_tex) { ok = 0; break; }
                uint32_t in_w = (uint32_t)(o[6] & 0xffffffffull);
                uint32_t in_h = (uint32_t)(o[6] >> 32);
                uint32_t out_w = (uint32_t)(o[7] & 0xffffffffull);
                uint32_t out_h = (uint32_t)(o[7] >> 32);
                float jx = as_float(o[9] & 0xffffffffull);
                float jy = as_float(o[9] >> 32);
                float mvx = as_float(o[10] & 0xffffffffull);
                float mvy = as_float(o[10] >> 32);
                float pre_exp = as_float(o[11] & 0xffffffffull);
                float sharpness = as_float(o[11] >> 32);
                u64 uflags = o[12];
                int umode = (int)((uflags >> 18) & 3ull); // 0=temporal, 1=spatial, 2=bilinear
                int reset = (uflags & (1ull << 16)) != 0;
                int enable_sharpen = (uflags & (1ull << 17)) != 0;
                static int env_init = 0;
                static float env_j_sign_x = 1.0f, env_j_sign_y = 1.0f;
                static float env_mv_sign_x = 1.0f, env_mv_sign_y = 1.0f;
                static float env_sharp = -1.0f;
                if (!env_init) {
                    env_init = 1;
                    const char *s = getenv("MACBOX_METALFX_SHARPNESS");
                    if (s && s[0]) env_sharp = strtof(s, NULL);
                    const char *js = getenv("MACBOX_METALFX_JITTER_SIGN");
                    if (js && js[0]) {
                        if (strcmp(js, "-1") == 0 || strcmp(js, "--") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "+-") == 0) { env_j_sign_x = 1.0f; env_j_sign_y = -1.0f; }
                        else if (strcmp(js, "-+") == 0) { env_j_sign_x = -1.0f; env_j_sign_y = 1.0f; }
                    }
                    const char *ms = getenv("MACBOX_METALFX_MV_SIGN");
                    if (ms && ms[0]) {
                        if (strcmp(ms, "-1") == 0 || strcmp(ms, "--") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "+-") == 0) { env_mv_sign_x = 1.0f; env_mv_sign_y = -1.0f; }
                        else if (strcmp(ms, "-+") == 0) { env_mv_sign_x = -1.0f; env_mv_sign_y = 1.0f; }
                    }
                }
                float use_sharp = (env_sharp >= 0.0f) ? env_sharp : (enable_sharpen ? sharpness : 0.0f);
                if (!isfinite(use_sharp) || use_sharp < 0.0f) use_sharp = 0.0f;
                if (use_sharp > 1.0f) use_sharp = 1.0f;
                int dst_rgb9e5 = (dst_tex.pixelFormat == MTLPixelFormatR32Uint);
                id<MTLTexture> color_view = (color_tex.pixelFormat == MTLPixelFormatR32Uint)
                    ? [color_tex newTextureViewWithPixelFormat:MTLPixelFormatRGB9E5Float]
                    : color_tex;
                if (!color_view) { ok = 0; break; }
                if (color_view != color_tex) {
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:color_view];
                }
                int did_mfx = 0;
                // Prefer MetalFX Temporal when depth & motion vectors are supplied.
                if (umode == 0 && depth_tex && motion_tex && [MTLFXTemporalScalerDescriptor supportsDevice:device]
                    && mfx_temporal_allowed()) {
                    // Auto exposure when the title asks for it or passes no exposure
                    // texture (FidelityFX ignores a texture under its auto flag, so it
                    // may be stale). Bits 32 to 63 (MACBOX_METALFX_EXPOSURE) swap auto
                    // for a constant texture; a title's own texture is used as before.
                    int title_wants_auto = ((uflags & 0x20ull) != 0) || !exp_tex;
                    float held = as_float(uflags >> 32);
                    id<MTLTexture> held_exp = title_wants_auto && held >= 0.01f && held <= 100.0f ? ensure_mfx_held_exp(held) : nil;
                    int auto_exp = title_wants_auto && !held_exp;
                    int disp_mv = (uflags & 0x2ull) != 0;
                    int jit_mv = (uflags & 0x4ull) != 0;
                    int dyn_res = ((uflags & 0x40ull) != 0) || in_w != color_view.width || in_h != color_view.height;
                    int use_reactive = reactive_tex != nil && reactive_tex.width >= in_w && reactive_tex.height >= in_h;
                    // The colour as it is, or a clean copy of it; made below.
                    id<MTLTexture> colour_in = color_view;
                    id<MTLComputePipelineState> look = nil;
                    int clean = (uflags & (1ull << 20)) != 0;
                    if ((clean || st_on >= 2) && mfx_colour_open(color_view.pixelFormat) && mfx_odd()) {
                        look = mfx_finish_pipeline(clean ? 3 : 4);
                        if (look && clean) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            colour_in = mfx_ensure_private_tex(&mfx_colour, &mfx_colour_w, &mfx_colour_h, &mfx_colour_fmt, &mfx_colour_usage,
                                                               color_view.width, color_view.height, MTLPixelFormatRGBA16Float,
                                                               MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                            if (!colour_in) {
                                colour_in = color_view;
                                look = nil;
                            }
                        }
                    }
                    struct mfx_temporal_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = colour_in.pixelFormat;
                    want.depth_fmt = depth_tex.pixelFormat;
                    want.motion_fmt = motion_tex.pixelFormat;
                    want.reactive_fmt = use_reactive ? reactive_tex.pixelFormat : MTLPixelFormatInvalid;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.cfg_flags = (uint64_t)((auto_exp ? 1u : 0u) | (disp_mv ? 2u : 0u) | (jit_mv ? 4u : 0u) | (dyn_res ? 8u : 0u) | (use_reactive ? 16u : 0u));
                    int just_created = 0;
                    if (!mfx_temporal || memcmp(&mfx_temporal_k, &want, sizeof(want)) != 0) {
                        if (mfx_temporal) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_temporal];
                            mfx_temporal = nil;
                        }
                        MTLFXTemporalScalerDescriptor *md = [MTLFXTemporalScalerDescriptor new];
                        md.colorTextureFormat = want.color_fmt;
                        md.depthTextureFormat = want.depth_fmt;
                        md.motionTextureFormat = want.motion_fmt;
                        md.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        md.inputWidth = want.in_w;
                        md.inputHeight = want.in_h;
                        md.outputWidth = want.out_w;
                        md.outputHeight = want.out_h;
                        md.autoExposureEnabled = auto_exp ? YES : NO;
                        md.requiresSynchronousInitialization = YES;
                        if (dyn_res) {
                            md.inputContentPropertiesEnabled = YES;
                            float min_s = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
                            float max_s = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
                            md.inputContentMinScale = min_s > 1.0f ? min_s : 1.0f;
                            md.inputContentMaxScale = max_s < 3.0f ? max_s : 3.0f;
                        }
                        if (use_reactive) {
                            md.reactiveMaskTextureEnabled = YES;
                            md.reactiveMaskTextureFormat = want.reactive_fmt;
                        }
                        if (disp_mv && [md respondsToSelector:@selector(setOutputResolutionMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setOutputResolutionMotionVectorsEnabled:), YES);
                        }
                        if (jit_mv && [md respondsToSelector:@selector(setJitteredMotionVectorsEnabled:)]) {
                            ((void (*)(id, SEL, BOOL))objc_msgSend)(md, @selector(setJitteredMotionVectorsEnabled:), YES);
                        }
                        mfx_temporal = [md newTemporalScalerWithDevice:device];
                        if (mfx_temporal) {
                            mfx_temporal_k = want;
                            just_created = 1;
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler created %lux%lu -> %lux%lu (cfmt=%lu dfmt=%lu mfmt=%lu rfmt=%lu auto_exp=%d held_exp=%g dyn=%d)\n",
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h,
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.reactive_fmt, auto_exp, held_exp ? held : 0.0f, dyn_res);
                        } else {
                            fprintf(stderr, "macbox_metal: MetalFX temporal scaler unsupported for cfmt=%lu dfmt=%lu mfmt=%lu %lux%lu->%lux%lu; falling back\n",
                                    (unsigned long)want.color_fmt, (unsigned long)want.depth_fmt, (unsigned long)want.motion_fmt,
                                    (unsigned long)want.in_w, (unsigned long)want.in_h, (unsigned long)want.out_w, (unsigned long)want.out_h);
                        }
                    }
                    if (mfx_temporal) {
                        MTLTextureUsage req_reactive = 0;
                        if (use_reactive) {
                            if ([mfx_temporal respondsToSelector:@selector(reactiveMaskTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveMaskTextureUsage));
                            } else if ([mfx_temporal respondsToSelector:@selector(reactiveTextureUsage)]) {
                                req_reactive = ((MTLTextureUsage (*)(id, SEL))objc_msgSend)(mfx_temporal, @selector(reactiveTextureUsage));
                            }
                        }
                        int usage_ok = ((colour_in.usage & mfx_temporal.colorTextureUsage) == mfx_temporal.colorTextureUsage)
                            && ((depth_tex.usage & mfx_temporal.depthTextureUsage) == mfx_temporal.depthTextureUsage)
                            && ((motion_tex.usage & mfx_temporal.motionTextureUsage) == mfx_temporal.motionTextureUsage)
                            && (!use_reactive || (reactive_tex.usage & req_reactive) == req_reactive);
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = usage_ok ? ensure_mfx_out(out_w, out_h, mfx_temporal.outputTextureUsage, cb_retain) : nil;
                        if (out_tex) {
                            id<MTLTexture> exp_r16 = held_exp;
                            if (!title_wants_auto && exp_tex) {
                                if (exp_tex.pixelFormat == MTLPixelFormatR16Float) {
                                    exp_r16 = exp_tex;
                                } else {
                                    exp_r16 = ensure_mfx_exp();
                                    id<MTLComputePipelineState> ep = mfx_finish_pipeline(2);
                                    if (exp_r16 && ep) {
                                        ERR_AUX_COMPUTE("aux:mfx-exposure");
                                        COMPUTE
                                        if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                        [compute setComputePipelineState:ep];
                                        RESET_COMPUTE_CACHE();
                                        [compute setTexture:exp_tex atIndex:0];
                                        [compute setTexture:exp_r16 atIndex:1];
                                        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                                        compute_dirty = 1;
                                    }
                                }
                            }
                            if (look) {
                                ERR_AUX_COMPUTE("aux:mfx-clean");
                                COMPUTE
                                if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                [compute setComputePipelineState:look];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:color_view atIndex:0];
                                [compute setTexture:colour_in atIndex:1];
                                struct mfx_finish_args read = { in_w, in_h, 0.0f, 0.0f };
                                [compute setBytes:&read length:sizeof(read) atIndex:0];
                                [compute setBuffer:mfx_odd() offset:0 atIndex:1];
                                [compute dispatchThreadgroups:MTLSizeMake((color_view.width + 7) / 8, (color_view.height + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                GPROF_TAG(4);
                                compute_dirty = 1;
                                mfx_odd_inputs++;
                            }
                            FLUSH_PRE_MFX();
                            mfx_temporal.colorTexture = colour_in;
                            mfx_temporal.depthTexture = depth_tex;
                            mfx_temporal.motionTexture = motion_tex;
                            mfx_temporal.outputTexture = out_tex;
                            mfx_temporal.exposureTexture = auto_exp ? nil : exp_r16;
                            mfx_temporal.reactiveMaskTexture = use_reactive ? reactive_tex : nil;
                            mfx_temporal.inputContentWidth = in_w;
                            mfx_temporal.inputContentHeight = in_h;
                            mfx_temporal.jitterOffsetX = (isfinite(jx) ? jx : 0.0f) * env_j_sign_x;
                            mfx_temporal.jitterOffsetY = (isfinite(jy) ? jy : 0.0f) * env_j_sign_y;
                            mfx_temporal.motionVectorScaleX = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                            mfx_temporal.motionVectorScaleY = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                            mfx_temporal.depthReversed = (uflags & 0x8ull) != 0 ? YES : NO;
                            mfx_temporal.preExposure = (isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
                            mfx_temporal.reset = (reset || just_created) ? YES : NO;
                            mfx_temporal.fence = fence;
                            // Encode MetalFX into its own retained command buffer so MetalFX's
                            // internal resources, ANE handoff, and completion handler are isolated
                            // from the title's unretained multi-pass command buffers.
                            id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-temporal");
                            [mfx_temporal encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_err_said;
                                    u64 before = atomic_fetch_add(&mfx_err_said, 1);
                                    if (before < 8) {
                                        say_memory("a MetalFX temporal GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX temporal command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                    // One error of its own may pass, and any after a fault elsewhere.
                                    static _Atomic u64 mfx_own_errors;
                                    if (!access_revoked(done.error) && !fault_elsewhere(done.error)
                                        && atomic_fetch_add(&mfx_own_errors, 1) > 0 && !atomic_exchange(&mfx_temporal_failed, 1))
                                        fprintf(stderr, "macbox_metal: MetalFX temporal upscaling is off for the rest of this run and spatial is used. "
                                                        "The title still jitters its frames for temporal, so the image shimmers until it is started again.\n");
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                }
                            }];
                            attach_residency(mfx_cb);
                            watch_gpu_gap(mfx_cb, 0, last_serial + 1);
                            [mfx_cb commit];
                            SENT(mfx_cb);
                            st_extra_cbs++;
                            // Copy / sharpen / RGB9E5-pack MetalFX output into the title's destination texture.
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                ERR_AUX_COMPUTE("aux:mfx-finish");
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Snapshot exact depth (as R32Float) and motion vectors for live
                // MetalFX Frame Interpolation (`MACBOX_METALFX_FG=1`) before later
                // passes can reuse or clear those transient textures. Keep the largest
                // viewport snapshot per frame so smaller secondary passes don't clobber it.
                // The snapshot has the textures' size; only the part the title rendered
                // (its dynamic resolution) is copied and, where `mfx_fg_content_ok`,
                // interpolated from: the rest is another frame's or never written, and
                // taken whole the motion would be stretched against the picture.
                int fg_on = mfx_fg_enabled && mfx_fg_ok;
                if (fg_on) fg_upscales_seen = 1;
                if (fg_on && (!depth_tex || !motion_tex)) {
                    fg_idle(FG_IDLE_MISSING, "an upscale came with no %s texture", depth_tex ? "motion" : motion_tex ? "depth" : "depth or motion");
                } else if (fg_on && (depth_tex.width != motion_tex.width || depth_tex.height != motion_tex.height)) {
                    fg_idle(FG_IDLE_SIZES, "an upscale's depth is %lux%lu and its motion %lux%lu",
                            (unsigned long)depth_tex.width, (unsigned long)depth_tex.height, (unsigned long)motion_tex.width, (unsigned long)motion_tex.height);
                } else if (fg_on && (depth_tex.width < 64 || depth_tex.height < 64)) {
                    fg_idle(FG_IDLE_SMALL, "an upscale's depth and motion are only %lux%lu", (unsigned long)depth_tex.width, (unsigned long)depth_tex.height);
                } else if (fg_on) {
                    NSUInteger sw = depth_tex.width, sh = depth_tex.height;
                    NSUInteger cw = sw, ch = sh;
                    // Motion at the size shown (flag 2) covers its whole texture. The
                    // interpolator takes one size for both, so such a title's depth
                    // is read whole too, as before, though it may cover only a part.
                    if (mfx_fg_content_ok() && in_w && in_h && !(uflags & 0x2)) {
                        cw = MIN((NSUInteger)in_w, sw);
                        ch = MIN((NSUInteger)in_h, sh);
                    }
                    int snap_active = atomic_load_explicit(&fg_snap_valid, memory_order_acquire);
                    if (!snap_active || (u64)cw * (u64)ch >= (u64)fg_snap_cw * (u64)fg_snap_ch) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> snap_d = mfx_ensure_private_tex(
                            &fg_depth_r32f, &fg_depth_w, &fg_depth_h, &fg_depth_fmt, &fg_depth_usage,
                            sw, sh, MTLPixelFormatR32Float,
                            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, cb_retain);
                        id<MTLTexture> snap_m = mfx_ensure_private_tex(
                            &fg_motion_snap, &fg_mv_w, &fg_mv_h, &fg_mv_fmt, &fg_mv_usage,
                            sw, sh, motion_tex.pixelFormat, MTLTextureUsageShaderRead, cb_retain);
                        if (snap_d && snap_m) {
                            int d_ok = 0;
                            if (depth_tex.pixelFormat == MTLPixelFormatR32Float) {
                                BLIT
                                [blit copyFromTexture:depth_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                            toTexture:snap_d destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                d_ok = 1;
                            } else if ((depth_tex.usage & MTLTextureUsageShaderRead) != 0
                                       && mfx_is_depth_format(depth_tex.pixelFormat)) {
                                id<MTLComputePipelineState> dpso = mfx_depth_r32f_pipeline();
                                if (dpso) {
                                    ERR_AUX_COMPUTE("aux:mfx-depth");
                                    COMPUTE
                                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                                    [compute setComputePipelineState:dpso];
                                    RESET_COMPUTE_CACHE();
                                    [compute setTexture:depth_tex atIndex:0];
                                    [compute setTexture:snap_d atIndex:1];
                                    [compute dispatchThreadgroups:MTLSizeMake((cw + 15) / 16, (ch + 15) / 16, 1)
                                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                    compute_dirty = 1;
                                    d_ok = 1;
                                }
                            }
                            if (d_ok) {
                                BLIT
                                [blit copyFromTexture:motion_tex sourceSlice:0 sourceLevel:0
                                         sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                            toTexture:snap_m destinationSlice:0 destinationLevel:0
                                    destinationOrigin:MTLOriginMake(0, 0, 0)];
                                fg_snap_w = sw;
                                fg_snap_h = sh;
                                fg_snap_cw = cw;
                                fg_snap_ch = ch;
                                fg_snap_mv_sx = (isfinite(mvx) ? mvx : 1.0f) * env_mv_sign_x;
                                fg_snap_mv_sy = (isfinite(mvy) ? mvy : 1.0f) * env_mv_sign_y;
                                fg_snap_depth_rev = (uflags & 0x8ull) != 0 ? 1 : 0;
                                fg_snap_reset = reset ? 1 : 0;
                                atomic_store_explicit(&fg_snap_valid, 1, memory_order_release);
                            } else {
                                fg_idle(FG_IDLE_FORMAT, "an upscale's depth (format %lu, usage %#lx) cannot be read",
                                        (unsigned long)depth_tex.pixelFormat, (unsigned long)depth_tex.usage);
                            }
                        } else {
                            fg_idle(FG_IDLE_TEXTURES, "no memory for its copies of depth and motion (%lux%lu)", (unsigned long)sw, (unsigned long)sh);
                        }
                    }
                }
                // MetalFX Spatial fallback (when mode == 1 or temporal unavailable/unsupported).
                if (!did_mfx && umode != 2 && [MTLFXSpatialScalerDescriptor supportsDevice:device]) {
                    MTLFXSpatialScalerColorProcessingMode cm = (uflags & 1ull)
                        ? MTLFXSpatialScalerColorProcessingModeHDR
                        : MTLFXSpatialScalerColorProcessingModePerceptual;
                    struct mfx_spatial_key want;
                    memset(&want, 0, sizeof(want));
                    want.color_fmt = color_view.pixelFormat;
                    want.in_w = color_view.width;
                    want.in_h = color_view.height;
                    want.out_w = out_w;
                    want.out_h = out_h;
                    want.mode = cm;
                    if (!mfx_spatial || memcmp(&mfx_spatial_k, &want, sizeof(want)) != 0) {
                        if (mfx_spatial) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:mfx_spatial];
                            mfx_spatial = nil;
                        }
                        MTLFXSpatialScalerDescriptor *sd = [MTLFXSpatialScalerDescriptor new];
                        sd.colorTextureFormat = want.color_fmt;
                        sd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                        sd.inputWidth = want.in_w;
                        sd.inputHeight = want.in_h;
                        sd.outputWidth = want.out_w;
                        sd.outputHeight = want.out_h;
                        sd.colorProcessingMode = want.mode;
                        mfx_spatial = [sd newSpatialScalerWithDevice:device];
                        if (mfx_spatial) mfx_spatial_k = want;
                    }
                    if (mfx_spatial && (color_view.usage & mfx_spatial.colorTextureUsage) == mfx_spatial.colorTextureUsage) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        id<MTLTexture> out_tex = ensure_mfx_out(out_w, out_h, mfx_spatial.outputTextureUsage, cb_retain);
                        if (out_tex) {
                            FLUSH_PRE_MFX();
                            mfx_spatial.colorTexture = color_view;
                            mfx_spatial.outputTexture = out_tex;
                            mfx_spatial.inputContentWidth = in_w;
                            mfx_spatial.inputContentHeight = in_h;
                            mfx_spatial.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-spatial");
                            [mfx_spatial encodeToCommandBuffer:mfx_cb];
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 mfx_sp_err_said;
                                    if (atomic_fetch_add(&mfx_sp_err_said, 1) < 8) {
                                        say_memory("a MetalFX spatial GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX spatial command buffer failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                }
                            }];
                            attach_residency(mfx_cb);
                            watch_gpu_gap(mfx_cb, 0, last_serial + 1);
                            [mfx_cb commit];
                            SENT(mfx_cb);
                            st_extra_cbs++;
                            id<MTLComputePipelineState> fp = mfx_finish_pipeline(dst_rgb9e5 ? 1 : 0);
                            if (fp) {
                                struct mfx_finish_args fa = { out_w, out_h, use_sharp, 0.0f };
                                ERR_AUX_COMPUTE("aux:mfx-finish");
                                COMPUTE
                                [compute setComputePipelineState:fp];
                                RESET_COMPUTE_CACHE();
                                [compute setTexture:out_tex atIndex:0];
                                [compute setTexture:dst_tex atIndex:1];
                                [compute setBytes:&fa length:sizeof(fa) atIndex:0];
                                [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                                        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                                [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                                GPROF_TAG(4);
                                compute_dirty = 0;
                                did_mfx = 1;
                            }
                        }
                    }
                }
                // Bilinear fallback if MetalFX could not run.
                if (!did_mfx) {
                    id<MTLComputePipelineState> pipeline = spatial_upscale_pipeline(dst_rgb9e5);
                    if (!pipeline) { ok = 0; break; }
                    uint32_t sizes[] = { in_w, in_h, out_w, out_h };
                    ERR_AUX_COMPUTE("aux:mfx-fallback");
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:pipeline];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:color_view atIndex:0];
                    [compute setTexture:dst_tex atIndex:1];
                    [compute setBytes:sizes length:sizeof(sizes) atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake((out_w + 7) / 8, (out_h + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [compute memoryBarrierWithScope:MTLBarrierScopeTextures];
                    GPROF_TAG(4);
                    compute_dirty = 0;
                }
                break;
            }
            case K_METALFX_INTERPOLATE: {
                if (len != 14) { ok = 0; break; }
                id<MTLTexture> color_t = o[1] ? OBJ(o[1]) : nil;
                id<MTLTexture> out_t = o[6] ? OBJ(o[6]) : nil;
                if (!color_t || !out_t) { ok = 0; break; }
                int encoded = 0;
#if MACBOX_HAVE_MFX_FG
                if (@available(macOS 26.0, *)) {
                    u64 fg_flags = o[0];
                    int reset_hist = (fg_flags & 1u) != 0;
                    int depth_rev = ((fg_flags >> 1) & 1u) != 0;
                    int ui_comp = ((fg_flags >> 2) & 1u) != 0;
                    id<MTLTexture> prev_t = o[2] ? OBJ(o[2]) : nil;
                    id<MTLTexture> depth_t = o[3] ? OBJ(o[3]) : nil;
                    id<MTLTexture> motion_t = o[4] ? OBJ(o[4]) : nil;
                    id<MTLTexture> ui_t = o[5] ? OBJ(o[5]) : nil;
                    if (mfx_fg_ok && prev_t && depth_t && motion_t
                        && prev_t.width == color_t.width && prev_t.height == color_t.height
                        && prev_t.pixelFormat == color_t.pixelFormat
                        && motion_t.width == depth_t.width && motion_t.height == depth_t.height
                        && out_t.storageMode == MTLStorageModePrivate) {
                        MTLPixelFormat uifmt = ui_t ? ui_t.pixelFormat : MTLPixelFormatInvalid;
                        id<MTLFXFrameInterpolator> fg = mfx_get_frame_interpolator(
                            color_t.pixelFormat, depth_t.pixelFormat, motion_t.pixelFormat,
                            uifmt, out_t.pixelFormat,
                            depth_t.width, depth_t.height, out_t.width, out_t.height);
                        if (fg
                            && (color_t.usage & fg.colorTextureUsage) == fg.colorTextureUsage
                            && (depth_t.usage & fg.depthTextureUsage) == fg.depthTextureUsage
                            && (motion_t.usage & fg.motionTextureUsage) == fg.motionTextureUsage
                            && (out_t.usage & fg.outputTextureUsage) == fg.outputTextureUsage
                            && (!ui_t || (ui_t.usage & fg.uiTextureUsage) == fg.uiTextureUsage)) {
                            FLUSH_PRE_MFX();
                            fg.colorTexture = color_t;
                            fg.prevColorTexture = prev_t;
                            fg.depthTexture = depth_t;
                            fg.motionTexture = motion_t;
                            if (ui_t) {
                                fg.uiTexture = ui_t;
                                fg.uiTextureComposited = ui_comp ? YES : NO;
                            } else {
                                fg.uiTexture = nil;
                                fg.uiTextureComposited = NO;
                            }
                            fg.outputTexture = out_t;
                            fg.motionVectorScaleX = as_float(o[7] & 0xffffffffu);
                            fg.motionVectorScaleY = as_float(o[7] >> 32);
                            fg.jitterOffsetX = as_float(o[8] & 0xffffffffu);
                            fg.jitterOffsetY = as_float(o[8] >> 32);
                            float dt = as_float(o[9] & 0xffffffffu);
                            float near_p = as_float(o[9] >> 32);
                            float far_p = as_float(o[10] & 0xffffffffu);
                            float fov = as_float(o[10] >> 32);
                            float aspect = as_float(o[11] & 0xffffffffu);
                            fg.deltaTime = dt > 0.0f ? dt : (1.0f / 30.0f);
                            fg.nearPlane = near_p > 0.0f ? near_p : 0.1f;
                            fg.farPlane = far_p > 0.0f ? far_p : 1000.0f;
                            fg.fieldOfView = fov > 0.0f ? fov : 60.0f;
                            fg.aspectRatio = aspect > 0.0f ? aspect : ((float)out_t.width / (float)out_t.height);
                            fg.shouldResetHistory = reset_hist ? YES : NO;
                            fg.depthReversed = depth_rev ? YES : NO;
                            fg.fence = fence;
                            id<MTLCommandBuffer> mfx_cb = new_command_buffer(queue, 1, @"mfx-interpolate");
                            [fg encodeToCommandBuffer:mfx_cb];
                            fg.colorTexture = nil;
                            fg.prevColorTexture = nil;
                            fg.depthTexture = nil;
                            fg.motionTexture = nil;
                            fg.uiTexture = nil;
                            fg.outputTexture = nil;
                            [mfx_cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                                (void)fg;
                                if (done.status == MTLCommandBufferStatusError) {
                                    if (error_word) atomic_fetch_add(error_word, 1);
                                    static _Atomic u64 fg_err_said;
                                    if (atomic_fetch_add(&fg_err_said, 1) < 8) {
                                        say_memory("a MetalFX frame interpolator GPU error");
                                        fprintf(stderr, "macbox_metal: MetalFX frame interpolator failed: code %ld, %s\n",
                                                (long)done.error.code, done.error.localizedDescription.UTF8String ?: "?");
                                        log_encoder_infos(done.error);
                                    }
                                } else if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                                           && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                                    u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                                    atomic_fetch_add(gpu_word, cb_ns);
                                    if (gprof_sb) {
                                        atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                                        atomic_fetch_add(&gprof_accum[GPROF_MFX_WALL_NS], cb_ns);
                                    }
                                }
                            }];
                            attach_residency(mfx_cb);
                            watch_gpu_gap(mfx_cb, 0, last_serial + 1);
                            [mfx_cb commit];
                            SENT(mfx_cb);
                            st_extra_cbs++;
                            encoded = 1;
                        }
                    }
                }
#endif
                if (!encoded) {
                    if (color_t.pixelFormat == out_t.pixelFormat
                        && color_t.width == out_t.width && color_t.height == out_t.height) {
                        BLIT
                        [blit copyFromTexture:color_t sourceSlice:0 sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(color_t.width, color_t.height, 1)
                                    toTexture:out_t destinationSlice:0 destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                    } else {
                        ok = 0;
                    }
                }
                break;
            }
            case K_CLEAR_UAV: {
                if (len != 8) { ok = 0; break; }
                u64 mode = o[0];
                __unsafe_unretained id<MTLComputePipelineState> cp = clear_uav_pipeline(mode);
                if (!cp || !o[1]) break;
                st_cuav++;
                struct clear_uav_args ca = {
                    .v = { (uint32_t)o[5], (uint32_t)(o[5] >> 32), (uint32_t)o[6], (uint32_t)(o[6] >> 32) },
                    .x0 = (uint32_t)o[2],
                    .y0 = (uint32_t)(o[2] >> 32),
                    .w = (uint32_t)o[3],
                    .h = (uint32_t)(o[3] >> 32),
                    .slices = (uint32_t)o[4],
                    .channels = (uint32_t)(o[3] >> 32),
                    .z0 = (uint32_t)(o[4] >> 32),
                    ._pad = 0,
                };
                if (mode == 0) {
                    if (!ca.w) break;
                    ERR_AUX_COMPUTE("aux:clear-uav-buffer");
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setBuffer:OBJ(o[1]) offset:o[2] atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:1];
                    [compute dispatchThreadgroups:MTLSizeMake((ca.w + 63) / 64, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                } else if (mode <= 10) {
                    if (!ca.w || !ca.h) break;
                    u64 z = (mode >= 4) ? (ca.slices ? ca.slices : 1) : 1;
                    ERR_AUX_COMPUTE("aux:clear-uav-texture");
                    COMPUTE
                    if (compute_dirty) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    RESET_COMPUTE_CACHE();
                    [compute setTexture:OBJ(o[1]) atIndex:0];
                    [compute setBytes:&ca length:sizeof(ca) atIndex:0];
                    if (mode <= 3) {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, 1)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    } else {
                        [compute dispatchThreadgroups:MTLSizeMake((ca.w + 7) / 8, (ca.h + 7) / 8, z)
                                threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    }
                    GPROF_TAG(4);
                    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    compute_dirty = 0;
                }
                break;
            }
            case K_EXPAND_RECTS_INDIRECT: {
                if (len < 9 || !render) { ok = 0; break; }
                if (rect_scratch && rect_offs && rect_seen < rect_expands) {
                    u64 rslot = o[0] & 0xffffffffu;
                    if (rslot < 32) cur_vb_set[rslot] = 0;
                    [render setVertexBuffer:rect_scratch
                                     offset:rect_offs[rect_seen++]
                            attributeStride:(o[3] & 0xffffffffu)
                                    atIndex:6 + rslot];
                    rect_expanded_next = 1;
                }
                break;
            }
            case K_CLEAR_RECT: {
                if (len < 9 || (len - 7) % 2 || !o[1] || o[0] > 7 || o[0] == 3 || o[0] == 4) { ok = 0; break; }
                id<MTLTexture> t = OBJ(o[1]);
                NSUInteger level = (NSUInteger)(o[2] & 0xffff), first = (NSUInteger)(o[2] >> 16 & 0xffff);
                int three = t.textureType == MTLTextureType3D;
                NSUInteger most = three ? MAX(t.depth >> level, 1) : t.arrayLength;
                if (level >= t.mipmapLevelCount || first >= most) break;
                NSUInteger count = MIN((NSUInteger)o[3], most - first);
                const u64 *rects = o + 6;
                u64 n_rects = (len - 7) / 2;
                // The pass is as large as what it clears needs: it sweeps no
                // tiles past the last rectangle.
                NSUInteger w = 0, h = 0;
                for (u64 i = 0; i < n_rects; i++) {
                    const u64 *x = rects + 2 * i;
                    w = MAX(w, (x[0] & 0xffffffff) + (x[1] & 0xffffffff));
                    h = MAX(h, (x[0] >> 32) + (x[1] >> 32));
                }
                if (!w || !h || w > MAX(t.width >> level, 1) || h > MAX(t.height >> level, 1)) { ok = 0; break; }
                id<MTLRenderPipelineState> fill = clear_rect_pipeline(o[0], t.pixelFormat, t.sampleCount);
                if (!fill) break;
                END_COMPUTE
                END_BLIT
                END_ACCEL
                END_RENDER
                // A pass a slice that loads it, so that what lies outside the
                // rectangles stays, and draws them all.
                for (NSUInteger slice = first; slice < first + count; slice++) {
                    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                    if (o[0] & 4) {
                        rpd.depthAttachment.texture = t;
                        rpd.depthAttachment.level = level;
                        rpd.depthAttachment.slice = slice;
                        rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                        rpd.depthAttachment.storeAction = MTLStoreActionStore;
                        if (has_stencil_plane(t.pixelFormat)) {
                            rpd.stencilAttachment.texture = t;
                            rpd.stencilAttachment.level = level;
                            rpd.stencilAttachment.slice = slice;
                            rpd.stencilAttachment.loadAction = MTLLoadActionLoad;
                            rpd.stencilAttachment.storeAction = MTLStoreActionStore;
                        }
                    } else {
                        rpd.colorAttachments[0].texture = t;
                        rpd.colorAttachments[0].level = level;
                        if (three) rpd.colorAttachments[0].depthPlane = slice;
                        else rpd.colorAttachments[0].slice = slice;
                        rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
                    }
                    rpd.renderTargetWidth = w;
                    rpd.renderTargetHeight = h;
                    rpd.defaultRasterSampleCount = t.sampleCount;
                    if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                        rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                        rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                        rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                        rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                        rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                        gprof_recs[gprof_rc++] = (struct gprof_rec){
                            .kind = 1, .flags = (uint16_t)(o[0] >> 2 & 1),
                            .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                            .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                            .rw = (uint16_t)w, .rh = (uint16_t)h,
                        };
                        gprof_nsamp += 4;
                    } else if (gprof_sb) {
                        atomic_fetch_add(&gprof_dropped, 1);
                    }
                    render = [commands renderCommandEncoderWithDescriptor:rpd];
                    if (!render) { ok = 0; break; }
                    if (__builtin_expect(err_info > 0, 0)) {
                        render.label = [NSString stringWithFormat:@"clear-rects(%llux%llu)", (unsigned long long)w, (unsigned long long)h];
                    }
                    st_renc++;
                    cb_encoded = 1;
                    [render waitForFence:fence beforeStages:ALL_RENDER];
                    // The vertex stage reads nothing, so it may overlap the
                    // pass before; a barrier still pending stays so.
                    if (rfence_armed) [render waitForFence:rfence beforeStages:MTLRenderStageFragment];
                    [render setRenderPipelineState:fill];
                    if (o[0] & 4) {
                        [render setDepthStencilState:clear_rect_planes(o[0] & 3)];
                        [render setStencilReferenceValue:(uint32_t)(o[4] >> 32) & 0xff];
                    }
                    [render setFragmentBytes:o + 4 length:16 atIndex:0];
                    for (u64 i = 0; i < n_rects; i++) {
                        const u64 *x = rects + 2 * i;
                        [render setScissorRect:(MTLScissorRect){ x[0] & 0xffffffff, x[0] >> 32, x[1] & 0xffffffff, x[1] >> 32 }];
                        [render drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    END_RENDER
                }
                break;
            }
            case K_RESOLVE: {
                if (len != 7) { ok = 0; break; }
                if (!o[0] || !o[2]) break;
                END_COMPUTE
                END_BLIT
                END_ACCEL
                END_RENDER
                id<MTLTexture> src_t = OBJ(o[0]);
                id<MTLTexture> dst_t = OBJ(o[2]);
                NSUInteger slvl = (NSUInteger)(o[1] & 0xffff), sslc = (NSUInteger)((o[1] >> 16) & 0xffff);
                NSUInteger dlvl = (NSUInteger)(o[3] & 0xffff), dslc = (NSUInteger)((o[3] >> 16) & 0xffff);
                if (slvl >= src_t.mipmapLevelCount || sslc >= src_t.arrayLength
                    || dlvl >= dst_t.mipmapLevelCount || dslc >= dst_t.arrayLength) break;
                NSUInteger sw = src_t.width >> slvl; if (!sw) sw = 1;
                NSUInteger sh = src_t.height >> slvl; if (!sh) sh = 1;
                NSUInteger dw = dst_t.width >> dlvl; if (!dw) dw = 1;
                NSUInteger dh = dst_t.height >> dlvl; if (!dh) dh = 1;
                if (src_t.sampleCount <= 1) {
                    id<MTLTexture> copy_src = src_t;
                    if (src_t.pixelFormat != dst_t.pixelFormat) {
                        if (src_t.usage & MTLTextureUsagePixelFormatView) {
                            id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                            if (!v) break;
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            copy_src = v;
                        } else {
                            break;
                        }
                    }
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:copy_src sourceSlice:sslc sourceLevel:slvl
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                    break;
                }
                if (dst_t.sampleCount != 1 || !(src_t.usage & MTLTextureUsageRenderTarget)) break;
                MTLPixelFormat fmt = o[4] ? (MTLPixelFormat)o[4] : src_t.pixelFormat;
                id<MTLTexture> src_v = src_t;
                if (src_t.pixelFormat != fmt && (src_t.usage & MTLTextureUsagePixelFormatView)) {
                    id<MTLTexture> v = [src_t newTextureViewWithPixelFormat:fmt];
                    if (v) {
                        if (!cb_retain) cb_retain = [NSMutableArray new];
                        [cb_retain addObject:v];
                        src_v = v;
                    } else {
                        fmt = src_t.pixelFormat;
                    }
                } else {
                    fmt = src_t.pixelFormat;
                }
                id<MTLTexture> tmp_t = nil;
                id<MTLTexture> blit_src = nil;
                id<MTLTexture> target_dst = dst_t;
                NSUInteger target_lvl = dlvl, target_slc = dslc;
                int direct_ok = ((dst_t.usage & MTLTextureUsageRenderTarget) != 0) && (sw == dw && sh == dh);
                if (direct_ok && dst_t.pixelFormat != fmt) {
                    if (dst_t.usage & MTLTextureUsagePixelFormatView) {
                        id<MTLTexture> v = [dst_t newTextureViewWithPixelFormat:fmt];
                        if (v) {
                            if (!cb_retain) cb_retain = [NSMutableArray new];
                            [cb_retain addObject:v];
                            target_dst = v;
                        } else {
                            direct_ok = 0;
                        }
                    } else {
                        direct_ok = 0;
                    }
                }
                if (!direct_ok) {
                    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                                  width:sw height:sh mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead
                        | (dst_t.pixelFormat != fmt ? MTLTextureUsagePixelFormatView : 0);
                    td.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    tmp_t = [device newTextureWithDescriptor:td];
                    if (!tmp_t) break;
                    blit_src = tmp_t;
                    if (dst_t.pixelFormat != fmt) {
                        id<MTLTexture> v = [tmp_t newTextureViewWithPixelFormat:dst_t.pixelFormat];
                        if (!v) break;
                        blit_src = v;
                    }
                    if (!cb_retain) cb_retain = [NSMutableArray new];
                    [cb_retain addObject:tmp_t];
                    if (blit_src != tmp_t) [cb_retain addObject:blit_src];
                    target_dst = tmp_t;
                    target_lvl = 0;
                    target_slc = 0;
                }
                MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
                if (o[5] & 1) {
                    rpd.depthAttachment.texture = src_v;
                    rpd.depthAttachment.level = slvl;
                    rpd.depthAttachment.slice = sslc;
                    rpd.depthAttachment.loadAction = MTLLoadActionLoad;
                    rpd.depthAttachment.resolveTexture = target_dst;
                    rpd.depthAttachment.resolveLevel = target_lvl;
                    rpd.depthAttachment.resolveSlice = target_slc;
                    rpd.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
                    rpd.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                } else {
                    rpd.colorAttachments[0].texture = src_v;
                    rpd.colorAttachments[0].level = slvl;
                    rpd.colorAttachments[0].slice = sslc;
                    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
                    rpd.colorAttachments[0].resolveTexture = target_dst;
                    rpd.colorAttachments[0].resolveLevel = target_lvl;
                    rpd.colorAttachments[0].resolveSlice = target_slc;
                    rpd.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
                }
                if (gprof_sb && gprof_nsamp + 4 <= gprof_sb_cap && gprof_rc < GPROF_MAX_RECS) {
                    rpd.sampleBufferAttachments[0].sampleBuffer = gprof_sb;
                    rpd.sampleBufferAttachments[0].startOfVertexSampleIndex = (NSUInteger)gprof_nsamp;
                    rpd.sampleBufferAttachments[0].endOfVertexSampleIndex = (NSUInteger)(gprof_nsamp + 1);
                    rpd.sampleBufferAttachments[0].startOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 2);
                    rpd.sampleBufferAttachments[0].endOfFragmentSampleIndex = (NSUInteger)(gprof_nsamp + 3);
                    gprof_recs[gprof_rc++] = (struct gprof_rec){
                        .kind = 1, .flags = (uint16_t)(o[5] & 1),
                        .s0 = (uint16_t)gprof_nsamp, .s1 = (uint16_t)(gprof_nsamp + 1),
                        .s2 = (uint16_t)(gprof_nsamp + 2), .s3 = (uint16_t)(gprof_nsamp + 3),
                        .rw = (uint16_t)sw, .rh = (uint16_t)sh,
                    };
                    gprof_nsamp += 4;
                } else if (gprof_sb) {
                    atomic_fetch_add(&gprof_dropped, 1);
                }
                id<MTLRenderCommandEncoder> renc = [commands renderCommandEncoderWithDescriptor:rpd];
                if (!renc) { ok = 0; break; }
                if (__builtin_expect(err_info > 0, 0)) {
                    renc.label = [NSString stringWithFormat:@"resolve(%llux%llu)", (unsigned long long)sw, (unsigned long long)sh];
                }
                [renc waitForFence:fence beforeStages:ALL_RENDER];
                if (rfence_armed) [renc waitForFence:rfence beforeStages:ALL_RENDER];
                [renc updateFence:fence afterStages:ALL_RENDER];
                [renc endEncoding];
                rfence_armed = 0;
                render_barrier_pending = 0;
                st_renc++;
                cb_encoded = 1;
                if (blit_src) {
                    NSUInteger cw = sw < dw ? sw : dw, ch = sh < dh ? sh : dh;
                    BLIT
                    [blit copyFromTexture:blit_src sourceSlice:0 sourceLevel:0
                             sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(cw, ch, 1)
                                toTexture:dst_t destinationSlice:dslc destinationLevel:dlvl
                        destinationOrigin:MTLOriginMake(0, 0, 0)];
                    GPROF_TAG(2);
                }
                break;
            }
            case K_RAY_KERNELS: {
                if (len < 5 || (len - 5) % 2) { ok = 0; break; }
                ERR_AUX_COMPUTE("aux:ray-structures");
                COMPUTE
                [compute setBuffer:OBJ(o[0]) offset:o[1] atIndex:0];
                for (const u64 *x = o + 4; x < o + len - 1; x += 2) {
                    u64 k = x[0] & 0xff;
                    __unsafe_unretained id<MTLComputePipelineState> cp = k < RAY_KERNELS + RAY_TESTS ? ray_pipelines[k] : nil;
                    if (!cp) { ok = 0; break; }
                    if ((x[0] >> 8 & 1) || (x == o + 4 && compute_dirty))
                        [compute memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
                    [compute setComputePipelineState:cp];
                    if (x[0] >> 9 & 1) {
                        [compute dispatchThreadgroupsWithIndirectBuffer:OBJ(o[2]) indirectBufferOffset:o[3]
                                                  threadsPerThreadgroup:MTLSizeMake(RAY_WALK_THREADS, 1, 1)];
                    } else if (x[1]) {
                        [compute dispatchThreads:MTLSizeMake(x[1], 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)64, cp.maxTotalThreadsPerThreadgroup), 1, 1)];
                    }
                }
                RESET_COMPUTE_CACHE();
                GPROF_TAG(4 | 8);
                compute_dirty = 1;
                compute_wrote_since_enc = 1;
                break;
            }
            case K_RAY_BOTTOMS:
                if (len < 7 || (len - 3) % 4) { ok = 0; break; }
                ACCEL
                for (const u64 *x = o + 2; x < o + len - 1; x += 4)
                    [accel buildAccelerationStructure:OBJ(x[0]) descriptor:ray_bottom(OBJ(o[0]), x[2], x[1])
                                        scratchBuffer:OBJ(o[1]) scratchBufferOffset:x[3]];
                break;
            case K_RAY_TOP:
                if (len != 9) { ok = 0; break; }
                ACCEL
                [accel buildAccelerationStructure:OBJ(o[0]) descriptor:ray_top(OBJ(o[2]), o[3], o[1], OBJ(o[4]), o[5])
                                    scratchBuffer:OBJ(o[6]) scratchBufferOffset:o[7]];
                break;
            case K_COMMIT:
                FLUSH_PRE_MFX();
                break;
            default:
                ok = 0;
            }
            if (!ok) break;
            at += len;
        }
        END_COMPUTE
        END_BLIT
        END_ACCEL
        END_RENDER
        free(clamped_at);
        free(rect_offs);
#undef ERR_AUX_COMPUTE
#undef ERR_CPIPE
#undef GPROF_SPLIT_COMPUTE
#undef GPROF_CPIPE
#undef GPROF_DISP
#undef GPROF_TAG
#undef RESET_COMPUTE_CACHE
#undef RESET_RENDER_CACHE
#undef END_COMPUTE
#undef END_BLIT
#undef END_RENDER
#undef END_ACCEL
#undef FLUSH_PRE_MFX
#undef SENT
#undef FLUSH_RESIDENCY
#undef COMPUTE
#undef BLIT
#undef ACCEL
#undef TIME_COMPUTE
#undef TIMED_NUMBER
        if (!ok) {
            if (!sent) {
                rfence_armed = saved_rfence_armed;
                render_barrier_pending = saved_render_barrier;
            } else {
                // The part committed already has no serial to wait for: the
                // caller takes all of it as done, and the next submission its
                // scratch and argument buffers. Those of no ring, and what
                // `cb_retain` holds, live until the GPU is done with them too.
                if (!cb_retain) cb_retain = [NSMutableArray new];
                id<MTLBuffer> used[] = { scratch, tlab, rect_scratch, depth_scratch };
                for (int i = 0; i < 4; i++) if (used[i]) [cb_retain addObject:used[i]];
                for (id<MTLCommandBuffer> cb in sent) [cb waitUntilCompleted];
                [cb_retain removeAllObjects];
            }
            free(gprof_recs);
            if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            if (timed) atomic_store(&timed->busy, 0);
            a->bad = at;
            pthread_mutex_unlock(&submit_lock);
            return 0;
        }
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) {
            u64 r0 = st_on ? now_ns() : 0;
            [residency commit];
            if (st_on) st_rcom_ns += now_ns() - r0;
            residency_added = 0;
            residency_removed = 0;
            st_rcom++;
        }
        os_unfair_lock_unlock(&residency_lock);
        if (st_on) {
            gstats.cbs += 1 + st_extra_cbs;
            gstats.words += a->words;
            gstats.tlab_bytes += tlab_used;
            gstats.compute_enc += st_cenc;
            gstats.render_enc += st_renc;
            gstats.render_pipelined += st_rpipe;
            gstats.blit_enc += st_benc;
            gstats.dispatches += st_disp;
            gstats.draws += st_draw;
            gstats.mesh_draws += st_mesh;
            gstats.ind_c_batches += st_icb;
            gstats.ind_c_calls += st_icc;
            gstats.ind_c_u1 += st_icu1;
            gstats.ind_r_batches += st_irb;
            gstats.ind_r_calls += st_irc;
            gstats.ind_r_unclamped += st_irun;
            gstats.barriers_c += st_bc;
            gstats.barriers_c_imp += st_bc_imp;
            gstats.barriers_r += st_br;
            gstats.address_waits += st_bw;
            gstats.sync_depth += st_sdepth;
            gstats.clear_uav += st_cuav;
            gstats.res_commits += st_rcom;
            gstats.res_commit_ns += st_rcom_ns;
            gstats.enc_cpu_ns += now_ns() - st_enc_t0;
        }
        u64 serial = ++last_serial;
        if (scratch_slot >= 0) scratch_serial[scratch_slot] = serial;
        int held_slot = timed && timed->indirects ? scratch_slot : -1;
        if (held_slot >= 0) atomic_store(&scratch_held[held_slot], 1);
        if (tlab_slot >= 0) tlab_serial[tlab_slot] = serial;
        if (rect_slot >= 0) rect_ring_serial[rect_slot] = serial;
        if (depth_slot >= 0) depth_ring_serial[depth_slot] = serial;
        struct gprof_rec *recs_heap = NULL;
        if (gprof_sb && gprof_rc > 0 && gprof_nsamp > 0) {
            recs_heap = gprof_recs;
            gprof_recs = NULL;
        }
        free(gprof_recs);
        if (gprof_slot >= 0 && !recs_heap) {
            atomic_store(&gprof_ring_busy[gprof_slot], 0);
            gprof_slot = -1;
            gprof_sb = nil;
        }
        u64 recs_count = recs_heap ? gprof_rc : 0;
        u64 nsamp_cap = recs_heap ? gprof_nsamp : 0;
        double committed = CACurrentMediaTime(), prev_committed = last_commit_at;
        last_commit_at = committed;
        [commands encodeSignalEvent:event value:serial];
        [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
            // Keep pooled scratch, TLAB, rect-expand, depth-sync, and transient view objects alive until the GPU finishes.
            (void)scratch;
            (void)tlab;
            (void)rect_scratch;
            (void)depth_scratch;
            (void)cb_retain;
            // Before an error counts as the end of it.
            if (timed) {
                timed_done(timed, done.status == MTLCommandBufferStatusCompleted, scratch, recs_heap ? gprof_sb : nil);
                if (held_slot >= 0) atomic_store(&scratch_held[held_slot], 0);
            }
            if (done.status == MTLCommandBufferStatusError) {
                fail_serial(event, error_word, serial);
                report_error(done, serial);
            }
            if (gpu_word && done.status == MTLCommandBufferStatusCompleted
                && done.GPUEndTime > done.GPUStartTime && (done.GPUEndTime - done.GPUStartTime) < 60.0) {
                u64 cb_ns = (u64)((done.GPUEndTime - done.GPUStartTime) * 1e9);
                atomic_fetch_add(gpu_word, cb_ns);
                if (gprof_sb && recs_heap) atomic_fetch_add(&gprof_accum[GPROF_CB_WALL_NS], cb_ns);
                if (st_on || atomic_load(&gpu_gaps_wanted)) note_gpu_gap(done, 0, serial, committed, prev_committed);
            }
            if (gprof_sb && recs_heap) {
                if (done.status == MTLCommandBufferStatusCompleted && nsamp_cap > 0) {
                    NSData *resolved = [gprof_sb resolveCounterRange:NSMakeRange(0, (NSUInteger)nsamp_cap)];
                    if (resolved && resolved.length >= nsamp_cap * sizeof(MTLCounterResultTimestamp)) {
                        const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)resolved.bytes;
                        u64 loc[GPROF_BUCKETS] = {0};
                        struct gprof_chot lchot[GPROF_LCHOT_MAX];
                        struct gprof_rhot lrhot[GPROF_LRHOT_MAX];
                        u64 over = 0;
                        u64 lcn = 0, lrn = 0;
                        for (u64 ri = 0; ri < recs_count; ri++) {
                            struct gprof_rec rec = recs_heap[ri];
                            if (rec.kind == 0) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    u64 dt = a1 - a0;
                                    int b = GPROF_COMP_AUX;
                                    if ((rec.flags & 3) == 3) b = GPROF_COMP_MIX;
                                    else if (rec.flags & 1) b = GPROF_COMP_TITLE;
                                    else if (rec.flags & 2) b = GPROF_COMP_CLAMP;
                                    else if (rec.flags & 8) b = GPROF_RAYS_KERNELS;
                                    loc[b] += dt;
                                    if (rec.cpipe) {
                                        u64 found = lcn;
                                        for (u64 ci = 0; ci < lcn; ci++) if (lchot[ci].cpipe == rec.cpipe) { found = ci; break; }
                                        if (found < lcn) { lchot[found].ticks += dt; lchot[found].encs++; lchot[found].disps += rec.disps; }
                                        else if (lcn < GPROF_LCHOT_MAX) lchot[lcn++] = (struct gprof_chot){ rec.cpipe, dt, 1, rec.disps };
                                        else over++;
                                    }
                                }
                            } else if (rec.kind == 1) {
                                u64 v0 = ts[rec.s0].timestamp, v1 = ts[rec.s1].timestamp;
                                u64 f0 = ts[rec.s2].timestamp, f1 = ts[rec.s3].timestamp;
                                int v_ok = (v0 != 0 && v1 != 0 && v0 != MTLCounterErrorValue && v1 != MTLCounterErrorValue
                                            && v0 >= gprof_min_ts && v1 >= v0);
                                int f_ok = (f0 != 0 && f1 != 0 && f0 != MTLCounterErrorValue && f1 != MTLCounterErrorValue
                                            && f0 >= gprof_min_ts && f1 >= f0);
                                if (v_ok) loc[GPROF_REND_VTX] += (v1 - v0);
                                if (f_ok) loc[GPROF_REND_FRAG] += (f1 - f0);
                                u64 span = 0;
                                if (v_ok && f_ok) {
                                    u64 lo = v0 < f0 ? v0 : f0;
                                    u64 hi = v1 > f1 ? v1 : f1;
                                    if (hi >= lo) span = hi - lo;
                                } else if (v_ok) span = v1 - v0;
                                else if (f_ok) span = f1 - f0;
                                uint16_t d_only = (uint16_t)(rec.flags & 1);
                                loc[d_only ? GPROF_REND_DEPTH : GPROF_REND_COLOR] += span;
                                if (span && rec.rw && rec.rh) {
                                    u64 found = lrn;
                                    for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                        if (lrhot[ri2].w == rec.rw && lrhot[ri2].h == rec.rh && lrhot[ri2].depth_only == d_only) {
                                            found = ri2; break;
                                        }
                                    }
                                    if (found < lrn) { lrhot[found].ticks += span; lrhot[found].encs++; }
                                    else if (lrn < GPROF_LRHOT_MAX) lrhot[lrn++] = (struct gprof_rhot){ rec.rw, rec.rh, d_only, span, 1 };
                                    else over++;
                                }
                            } else if (rec.kind >= 2) {
                                u64 a0 = ts[rec.s0].timestamp, a1 = ts[rec.s1].timestamp;
                                if (a0 != 0 && a1 != 0 && a0 != MTLCounterErrorValue && a1 != MTLCounterErrorValue
                                    && a0 >= gprof_min_ts && a1 >= a0) {
                                    loc[rec.kind == 3 ? GPROF_RAYS_BUILDS : (rec.flags & 1) ? GPROF_BLIT_SDEPTH : GPROF_BLIT_OTHER] += (a1 - a0);
                                }
                            }
                        }
                        for (int b = 0; b < GPROF_CB_WALL_NS; b++) {
                            if (loc[b]) atomic_fetch_add(&gprof_accum[b], loc[b]);
                        }
                        if (lcn || lrn) {
                            os_unfair_lock_lock(&gprof_hot_lock);
                            for (u64 ci = 0; ci < lcn; ci++) {
                                u64 f2 = gprof_chot_n;
                                for (u64 g = 0; g < gprof_chot_n; g++) if (gprof_chot_tab[g].cpipe == lchot[ci].cpipe) { f2 = g; break; }
                                if (f2 < gprof_chot_n) {
                                    gprof_chot_tab[f2].ticks += lchot[ci].ticks;
                                    gprof_chot_tab[f2].encs += lchot[ci].encs;
                                    gprof_chot_tab[f2].disps += lchot[ci].disps;
                                } else if (gprof_chot_n < GPROF_CHOT_MAX) gprof_chot_tab[gprof_chot_n++] = lchot[ci];
                                else over += lchot[ci].encs;
                            }
                            for (u64 ri2 = 0; ri2 < lrn; ri2++) {
                                u64 f2 = gprof_rhot_n;
                                for (u64 g = 0; g < gprof_rhot_n; g++) {
                                    if (gprof_rhot_tab[g].w == lrhot[ri2].w && gprof_rhot_tab[g].h == lrhot[ri2].h && gprof_rhot_tab[g].depth_only == lrhot[ri2].depth_only) {
                                        f2 = g; break;
                                    }
                                }
                                if (f2 < gprof_rhot_n) { gprof_rhot_tab[f2].ticks += lrhot[ri2].ticks; gprof_rhot_tab[f2].encs += lrhot[ri2].encs; }
                                else if (gprof_rhot_n < GPROF_RHOT_MAX) gprof_rhot_tab[gprof_rhot_n++] = lrhot[ri2];
                                else over += lrhot[ri2].encs;
                            }
                            os_unfair_lock_unlock(&gprof_hot_lock);
                        }
                        if (over) atomic_fetch_add(&gprof_hot_over, over);
                    }
                }
                free(recs_heap);
                if (gprof_slot >= 0) atomic_store(&gprof_ring_busy[gprof_slot], 0);
            }
            if (!completion_word) return;
            u64 seen = atomic_load(completion_word);
            while (seen < serial && !atomic_compare_exchange_weak(completion_word, &seen, serial)) {}
        }];
        attach_residency(commands);
        [commands commit];
        pthread_mutex_unlock(&submit_lock);
        a->serial = serial;
        a->ok = 1;
    }
    return 0;
}

// 8: waits until the GPU has finished serial `serial` or `timeout_ms` passed;
// `done` is the last serial finished.
//
// The GPU signals the event before Metal runs the command buffer's completed
// handler, which raises the completion word as its last act. The completion
// thread pays by that word, so a wait that ended on the event alone had it
// find nothing to pay and wait again at once, round and round until the
// handler was through. The rest of the wait sleeps until the word is there
// too, inside the same time limit. The word is not raised here: the handler
// also holds what the command buffer used until then.
// Fences are paid after this wait, so its steps are short: the word mostly
// comes some tens of microseconds after the event.
enum { WAIT_WORD_STEP_US = 5 };
struct wait_args { u64 serial, timeout_ms, done; };
static NTSTATUS wait_serial(void *p)
{
    struct wait_args *a = p;
    @autoreleasepool {
        u64 start = now_ns(), limit = a->timeout_ms > UINT64_MAX / 1000000ull ? UINT64_MAX : a->timeout_ms * 1000000ull;
        if ([event waitUntilSignaledValue:a->serial timeoutMS:a->timeout_ms] && completion_word)
            while (atomic_load(completion_word) < a->serial && now_ns() - start < limit) usleep(WAIT_WORD_STEP_US);
        a->done = event.signaledValue;
    }
    return 0;
}

// Private texture heap pools: separate long-lived render/depth targets (64 MiB
// heaps) from streamed CPU-fed textures (32 MiB heaps) so transient loading
// textures never pin render-target heaps and empty heaps reclaim cleanly.
static NSMutableArray<id<MTLHeap>> *tex_heaps;
static NSMutableArray<id<MTLHeap>> *rt_heaps;
static NSMutableArray<id<MTLHeap>> *buf_heaps;
static os_unfair_lock tex_heap_lock = OS_UNFAIR_LOCK_INIT;
static os_unfair_lock buf_heap_lock = OS_UNFAIR_LOCK_INIT;
static const NSUInteger TEX_HEAP_BYTES = 32ull << 20;
static const NSUInteger RT_HEAP_BYTES = 64ull << 20;
static const NSUInteger TEX_HEAP_MAX_ALLOC = 64ull << 20;

// Takes empty heaps past the first `keep` out of `pool` into `gone`, for the
// caller to let go once it has unlocked: freeing one gives tens of megabytes
// back, and every thread making a texture waits for the lock.
static void prune_heap_pool_locked(NSMutableArray<id<MTLHeap>> *pool, NSUInteger keep, _Atomic u64 *cnt_p, _Atomic u64 *bytes_p,
                                   NSMutableArray *gone)
{
    if (!pool || pool.count <= keep) return;
    for (NSInteger k = (NSInteger)pool.count - 1; k >= 0 && pool.count > keep; k--) {
        id<MTLHeap> eh = pool[(NSUInteger)k];
        if (eh.usedSize == 0) {
            u64 sz = (u64)eh.allocatedSize;
            atomic_fetch_sub(cnt_p, 1);
            atomic_fetch_sub(bytes_p, sz);
            note_churn(eh, 1);
            os_unfair_lock_lock(&residency_lock);
            [residency removeAllocation:eh];
            residency_removed++;
            os_unfair_lock_unlock(&residency_lock);
            [gone addObject:eh];
            [pool removeObjectAtIndex:(NSUInteger)k];
        }
    }
}

static void heap_pool_usage(u64 used[3], u64 size[3])
{
    NSMutableArray<id<MTLHeap>> *pools[3];
    for (int k = 0; k < 3; k++) used[k] = size[k] = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    pools[0] = tex_heaps;
    pools[1] = rt_heaps;
    for (int k = 0; k < 2; k++)
        for (id<MTLHeap> h in pools[k]) {
            used[k] += (u64)h.usedSize;
            size[k] += (u64)h.allocatedSize;
        }
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    for (id<MTLHeap> h in buf_heaps) {
        used[2] += (u64)h.usedSize;
        size[2] += (u64)h.allocatedSize;
    }
    os_unfair_lock_unlock(&buf_heap_lock);
}

static void prune_empty_tex_heaps(void)
{
    NSMutableArray *gone = [NSMutableArray new];
    os_unfair_lock_lock(&tex_heap_lock);
    prune_heap_pool_locked(tex_heaps, 2, &res_th_cnt, &res_th_bytes, gone);
    prune_heap_pool_locked(rt_heaps, 1, &res_rh_cnt, &res_rh_bytes, gone);
    os_unfair_lock_unlock(&tex_heap_lock);
    os_unfair_lock_lock(&buf_heap_lock);
    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes, gone);
    os_unfair_lock_unlock(&buf_heap_lock);
    os_unfair_lock_lock(&ray_heap_lock);
    prune_heap_pool_locked(ray_heaps, 1, &res_ah_cnt, &res_ah_bytes, gone);
    os_unfair_lock_unlock(&ray_heap_lock);
    [gone removeAllObjects];
}

static id<MTLTexture> alloc_private_texture(MTLTextureDescriptor *d)
{
    MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:d];
    if (sa.size == 0 || sa.size > TEX_HEAP_MAX_ALLOC) return nil;
    int is_rt = (d.usage & MTLTextureUsageRenderTarget) != 0;
    NSMutableArray *gone = nil;
    int st = stats_enabled();
    u64 asked = 0, since = st ? now_ns() : 0, found = 0;
    os_unfair_lock_lock(&tex_heap_lock);
    if (!tex_heaps) tex_heaps = [NSMutableArray new];
    if (!rt_heaps) rt_heaps = [NSMutableArray new];
    NSMutableArray<id<MTLHeap>> *pool = is_rt ? rt_heaps : tex_heaps;
    NSUInteger heap_bytes = is_rt ? RT_HEAP_BYTES : TEX_HEAP_BYTES;
    id<MTLTexture> t = nil;
    NSUInteger count = pool.count;
    // First-fit from oldest heap so long-lived textures pack into early heaps
    // and newer heaps empty out cleanly after loading bursts. A heap answers
    // in about 20 ns: with 370 full ones a search takes some 7 us
    // (crates/gdk-gpu/src/heap_bench.rs), so none is remembered as full.
    for (NSUInteger k = 0; k < count; k++) {
        id<MTLHeap> h = pool[k];
        asked++;
        if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
            if (st) found = now_ns();
            t = [h newTextureWithDescriptor:d];
            if (t) break;
        }
    }
    if (!t) {
        if (st) found = now_ns();
        gone = [NSMutableArray new];
        prune_heap_pool_locked(pool, is_rt ? 1 : 2, is_rt ? &res_rh_cnt : &res_th_cnt, is_rt ? &res_rh_bytes : &res_th_bytes, gone);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypeAutomatic;
        hd.storageMode = MTLStorageModePrivate;
        hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = sa.size > heap_bytes ? sa.size : heap_bytes;
        id<MTLHeap> h = [device newHeapWithDescriptor:hd];
        if (h) {
            make_resident(h);
            if (is_rt) {
                atomic_fetch_add(&res_rh_cnt, 1);
                atomic_fetch_add(&res_rh_bytes, (u64)h.allocatedSize);
            } else {
                atomic_fetch_add(&res_th_cnt, 1);
                atomic_fetch_add(&res_th_bytes, (u64)h.allocatedSize);
            }
            [pool addObject:h];
            t = [h newTextureWithDescriptor:d];
        }
    }
    os_unfair_lock_unlock(&tex_heap_lock);
    if (st) note_room(asked, found - since, now_ns() - since);
    [gone removeAllObjects];
    return t;
}

// 9: a texture, made resident. `usage` and `storage` are MTLTextureUsage and
// MTLStorageMode values; `resource_id` is its gpuResourceID for heap entries.
struct texture_args { u64 type, format, width, height, depth, layers, levels, samples, usage, storage, ok, handle, resource_id, bytes; };

static NTSTATUS make_texture(void *p)
{
    struct texture_args *a = p;
    @autoreleasepool {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = (MTLTextureType)a->type;
        d.pixelFormat = (MTLPixelFormat)a->format;
        d.width = a->width;
        d.height = a->height;
        d.depth = a->depth ? a->depth : 1;
        d.arrayLength = a->layers ? a->layers : 1;
        d.mipmapLevelCount = a->levels ? a->levels : 1;
        d.sampleCount = a->samples ? a->samples : 1;
        MTLTextureUsage usage = (MTLTextureUsage)a->usage;
        // MTLTextureUsageShaderAtomic (MACBOX_METAL_ATOMIC_USAGE,
        // MACBOX_NATIVE_IMAGE_MINMAX): Metal asserts, always, on a texture
        // of a format it takes no texture atomics on, so only single-sample
        // R32Uint and R32Sint textures keep it, and from Apple family 9
        // RG32Uint ones (not RG32Sint); another's is dropped and logged.
        int atomics = a->format == MTLPixelFormatR32Uint || a->format == MTLPixelFormatR32Sint
            || (gpu_family >= 1009 && a->format == MTLPixelFormatRG32Uint);
        if ((usage & MTLTextureUsageShaderAtomic)
            && !(atomics && (a->samples ? a->samples : 1) == 1 && a->type != MTLTextureTypeTextureBuffer)) {
            static _Atomic int warned;
            if (atomic_fetch_add(&warned, 1) < 4)
                fprintf(stderr, "macbox_metal: shader atomic usage dropped from a texture of format %llu\n", (unsigned long long)a->format);
            usage &= ~MTLTextureUsageShaderAtomic;
        }
        d.usage = usage;
        d.storageMode = (MTLStorageMode)a->storage;
        d.cpuCacheMode = MTLCPUCacheModeDefaultCache;
        d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        id<MTLTexture> t = nil;
        int pooled = 0;
        for (int tries = 0; !t && tries < 2; tries++) {
            if (tries) {
                // A texture refused with the atomic usage: once more without.
                if (!(d.usage & MTLTextureUsageShaderAtomic)) break;
                static _Atomic int refused;
                if (atomic_fetch_add(&refused, 1) < 4)
                    fprintf(stderr, "macbox_metal: a texture with shader atomic usage was refused; made without it\n");
                d.usage &= ~MTLTextureUsageShaderAtomic;
            }
            if (a->storage == MTLStorageModePrivate) {
                t = alloc_private_texture(d);
                pooled = (t != nil);
            }
            if (!t) t = [device newTextureWithDescriptor:d];
        }
        if (!t) return 0;
        if (!pooled) {
            make_resident(t);
            atomic_fetch_add(&res_stex_cnt, 1);
            atomic_fetch_add(&res_stex_bytes, (u64)t.allocatedSize);
        }
        a->bytes = (u64)t.allocatedSize;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// 10: a sampler that heaps can hold. Filters, address modes and the compare
// function are MTLSampler* values; LOD clamps and bias are float bits.
struct sampler_args { u64 min, mag, mip, u, v, w, compare, anisotropy, lod_min, lod_max, border, normalized, ok, handle, resource_id, reduction, lod_bias; };
static NTSTATUS make_sampler(void *p)
{
    struct sampler_args *a = p;
    @autoreleasepool {
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)a->min;
        d.magFilter = (MTLSamplerMinMagFilter)a->mag;
        d.mipFilter = (MTLSamplerMipFilter)a->mip;
        d.sAddressMode = (MTLSamplerAddressMode)a->u;
        d.tAddressMode = (MTLSamplerAddressMode)a->v;
        d.rAddressMode = (MTLSamplerAddressMode)a->w;
        d.compareFunction = (MTLCompareFunction)a->compare;
        d.maxAnisotropy = a->anisotropy ? a->anisotropy : 1;
        float lod_min, lod_max;
        uint32_t bits = (uint32_t)a->lod_min;
        memcpy(&lod_min, &bits, 4);
        bits = (uint32_t)a->lod_max;
        memcpy(&lod_max, &bits, 4);
        d.lodMinClamp = lod_min;
        d.lodMaxClamp = lod_max;
        d.borderColor = (MTLSamplerBorderColor)a->border;
        d.normalizedCoordinates = a->normalized != 0;
        d.supportArgumentBuffers = YES;
        // Min/max filtering (macOS 26 and later); Apple documents it for
        // linear min, mag and mip filters only.
        if (a->reduction) {
            if (@available(macOS 26.0, *)) d.reductionMode = (MTLSamplerReductionMode)a->reduction;
        }
        // Only where `init` said the sampler carries it (`native_lod_bias`).
        if (a->lod_bias) {
            bits = (uint32_t)a->lod_bias;
            float lod_bias;
            memcpy(&lod_bias, &bits, 4);
            if (@available(macOS 26.0, *)) d.lodBias = lod_bias;
        }
        id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:d];
        if (!s) return 0;
        a->resource_id = s.gpuResourceID._impl;
        a->handle = hand_out(s);
        a->ok = 1;
    }
    return 0;
}

// 11: copies bytes between PE memory and a region of a shared texture on the
// CPU: `write` 1 uploads from `memory`, 0 reads into it. For tests and shots;
// the GPU must not be using the texture.
struct region_args { u64 texture, write, level, slice, x, y, z, width, height, depth, memory, row_bytes, image_bytes, ok; };
static NTSTATUS texture_region(void *p)
{
    struct region_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLRegion r = MTLRegionMake3D(a->x, a->y, a->z, a->width, a->height, a->depth ? a->depth : 1);
        if (a->write)
            [t replaceRegion:r mipmapLevel:a->level slice:a->slice withBytes:(const void *)(uintptr_t)a->memory
                 bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes];
        else
            [t getBytes:(void *)(uintptr_t)a->memory bytesPerRow:a->row_bytes bytesPerImage:a->image_bytes
                fromRegion:r mipmapLevel:a->level slice:a->slice];
        a->ok = 1;
    }
    return 0;
}

// 14: a view of a texture in another format, type, range of levels and
// slices, or channel order (`swizzle`: MTLTextureSwizzle red, green, blue,
// alpha in bytes 0-3; 0 keeps the identity).
struct view_args { u64 texture, format, type, level, levels, slice, slices, swizzle, ok, handle, resource_id; };
static NTSTATUS make_view(void *p)
{
    struct view_args *a = p;
    @autoreleasepool {
        id<MTLTexture> t = OBJ(a->texture);
        MTLTextureSwizzleChannels s = MTLTextureSwizzleChannelsDefault;
        if (a->swizzle)
            s = MTLTextureSwizzleChannelsMake(a->swizzle & 0xff, a->swizzle >> 8 & 0xff, a->swizzle >> 16 & 0xff, a->swizzle >> 24 & 0xff);
        id<MTLTexture> v = [t newTextureViewWithPixelFormat:(MTLPixelFormat)a->format textureType:(MTLTextureType)a->type
                                                     levels:NSMakeRange(a->level, a->levels)
                                                     slices:NSMakeRange(a->slice, a->slices)
                                                    swizzle:s];
        if (!v) return 0;
        a->resource_id = v.gpuResourceID._impl;
        a->handle = hand_out(v);
        a->ok = 1;
    }
    return 0;
}

// 15: a typed buffer view: a texture buffer of `width` texels of `format`
// over `buffer` from byte `offset` (16-byte aligned), read and written by
// shaders. The converter takes a typed view's heap entry as {address,
// the texture buffer's resource id, length}; it applies no element offset
// of its own, so the view starts where the title's does.
struct buffer_view_args { u64 buffer, offset, width, format, bytes_per_texel, ok, handle, resource_id; };
static NTSTATUS make_buffer_view(void *p)
{
    struct buffer_view_args *a = p;
    @autoreleasepool {
        id<MTLBuffer> b = OBJ(a->buffer);
        MTLTextureUsage usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        switch (a->format) {
        // Non-writable Metal pixel formats (A8, sRGB, packed 16-bit, RGB9E5):
        // requesting ShaderWrite makes newTextureWithDescriptor return nil.
        case 1: case 11: case 31: case 40: case 41: case 42: case 43: case 71: case 81: case 93:
            usage = MTLTextureUsageShaderRead;
            break;
        default:
            break;
        }
        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:(MTLPixelFormat)a->format
                                                                                         width:a->width
                                                                               resourceOptions:b.resourceOptions
                                                                                         usage:usage];
        id<MTLTexture> t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        if (!t && (usage & MTLTextureUsageShaderWrite)) {
            d.usage = MTLTextureUsageShaderRead;
            t = [b newTextureWithDescriptor:d offset:a->offset bytesPerRow:a->width * a->bytes_per_texel];
        }
        if (!t) return 0;
        a->resource_id = t.gpuResourceID._impl;
        a->handle = hand_out(t);
        a->ok = 1;
    }
    return 0;
}

// Shared buffer heap pool for PhysicalHeap sections <= 32 MiB (64 KiB aligned),
// keeping the residency set small even when the title allocates many small
// physical-page sections.
static const NSUInteger BUF_HEAP_BYTES = 256ull << 20;
static const NSUInteger BUF_HEAP_MAX_ALLOC = 32ull << 20;

// 16: allocates a shared, untracked Metal buffer of `len` bytes (zeroed unless
// `flags & 1`, for overwrite-only staging/copy buffers) for backing a
// physical-page section or staging chunk, made resident (directly or via its heap).
struct new_buffer_args { u64 len, flags, ok, handle, gpu, cpu; };
static NTSTATUS make_buffer(void *p)
{
    struct new_buffer_args *a = p;
    @autoreleasepool {
        if (a->len == 0) return 0;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b = nil;
        int pooled = 0;
        NSMutableArray *gone = nil;
        // Suballocate 64 KiB-multiple sections up to 32 MiB from 256 MiB shared
        // heaps; verify 16 KiB page alignment required by mach_vm_remap.
        if (a->len <= BUF_HEAP_MAX_ALLOC && (a->len & 0xffffull) == 0) {
            MTLSizeAndAlign sa = [device heapBufferSizeAndAlignWithLength:a->len options:opts];
            if (sa.size > 0 && sa.size <= BUF_HEAP_BYTES) {
                os_unfair_lock_lock(&buf_heap_lock);
                if (!buf_heaps) buf_heaps = [NSMutableArray new];
                NSUInteger count = buf_heaps.count;
                for (NSUInteger k = 0; k < count; k++) {
                    id<MTLHeap> h = buf_heaps[k];
                    if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                            break;
                        }
                    }
                }
                if (!b) {
                    gone = [NSMutableArray new];
                    prune_heap_pool_locked(buf_heaps, 1, &res_bh_cnt, &res_bh_bytes, gone);
                    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
                    hd.type = MTLHeapTypeAutomatic;
                    hd.storageMode = MTLStorageModeShared;
                    hd.cpuCacheMode = MTLCPUCacheModeDefaultCache;
                    hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
                    hd.size = BUF_HEAP_BYTES;
                    id<MTLHeap> h = [device newHeapWithDescriptor:hd];
                    if (h) {
                        make_resident(h);
                        atomic_fetch_add(&res_bh_cnt, 1);
                        atomic_fetch_add(&res_bh_bytes, (u64)h.allocatedSize);
                        [buf_heaps addObject:h];
                        id<MTLBuffer> cand = [h newBufferWithLength:a->len options:opts];
                        if (cand && ((uintptr_t)cand.contents & 0x3fffull) == 0) {
                            b = cand;
                            pooled = 1;
                        }
                    }
                }
                os_unfair_lock_unlock(&buf_heap_lock);
                [gone removeAllObjects];
            }
        }
        if (pooled) {
            // Reused heap regions are not guaranteed zeroed by Metal; skip
            // zero-fill when the caller will overwrite all bytes (`flags & 1`).
            if ((a->flags & 1) == 0) {
                memset(b.contents, 0, a->len);
            }
        } else {
            b = [device newBufferWithLength:a->len options:opts];
            if (!b) return 0;
            make_resident(b);
            atomic_fetch_add(&res_sbuf_cnt, 1);
            atomic_fetch_add(&res_sbuf_bytes, (u64)b.allocatedSize);
        }
        a->handle = hand_out(b);
        a->gpu = b.gpuAddress;
        a->cpu = (u64)(uintptr_t)b.contents;
        a->ok = 1;
    }
    return 0;
}

// 17: the pipeline archive's counters; with `flush`, first waits for queued
// registrations and writes a shard for each kind with that many or more.
struct archive_stats_args { u64 flush, enabled, hits, misses, shards_loaded, shards_written, add_failures, save_failures, rename_failures; };
static NTSTATUS archive_stats(void *p)
{
    struct archive_stats_args *a = p;
    if (a->flush && archive_save_queue) {
        dispatch_sync(archive_save_queue, ^{
            @autoreleasepool {
                for (int kind = 0; kind < ARCHIVE_KINDS; kind++) {
                    if (atomic_load(&archive_dirty_count[kind]) >= a->flush) save_archive_kind_on_queue(kind);
                }
            }
        });
    }
    a->enabled = archive_write_enabled();
    a->hits = atomic_load(&archive_hits);
    a->misses = atomic_load(&archive_misses);
    a->shards_loaded = atomic_load(&archive_shards_loaded);
    a->shards_written = atomic_load(&archive_shards_written);
    a->add_failures = atomic_load(&archive_add_failures);
    a->save_failures = atomic_load(&archive_save_failures);
    a->rename_failures = atomic_load(&archive_rename_failures);
    return 0;
}

// 18: the converter flags for `family` at MACBOX_METAL_FAST_IR level `fast`
// with MACBOX_METAL_IR_FLAGS `whole` (the address of NUL-terminated text, or
// 0 for unset); and the device's family, the flags this process converts
// with, and whether the device is of a later family than LAST_FAMILY.
struct ir_flags_args { u64 family, fast, whole, flags, device_family, live, later; };
static NTSTATUS ir_flags(void *p)
{
    struct ir_flags_args *a = p;
    a->flags = compat_flags_for((int)a->family, (int)(int64_t)a->fast, (const char *)(uintptr_t)a->whole);
    a->device_family = (u64)gpu_family;
    a->live = ir_compat_flags();
    a->later = [device supportsFamily:(MTLGPUFamily)(LAST_FAMILY + 1)];
    return 0;
}

// 19: settles failed submits `first` and then `second` as their completion
// handlers do, on an event and a count of its own: the event's value after
// each, whether a wait for `first` begun before them ended signalled, and
// how many failures were counted.
struct fail_serials_args { u64 first, second, after_first, after_second, woke, counted; };
static NTSTATUS fail_serials(void *p)
{
    struct fail_serials_args *a = p;
    @autoreleasepool {
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!ev) return 0;
        _Atomic u64 counted = 0;
        __block BOOL woke = NO;
        u64 first = a->first;
        dispatch_semaphore_t started = dispatch_semaphore_create(0);
        dispatch_group_t waiter = dispatch_group_create();
        dispatch_group_async(waiter, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            dispatch_semaphore_signal(started);
            woke = [ev waitUntilSignaledValue:first timeoutMS:5000];
        });
        dispatch_semaphore_wait(started, DISPATCH_TIME_FOREVER);
        fail_serial(ev, &counted, a->first);
        a->after_first = ev.signaledValue;
        fail_serial(ev, &counted, a->second);
        a->after_second = ev.signaledValue;
        dispatch_group_wait(waiter, DISPATCH_TIME_FOREVER);
        a->woke = woke;
        a->counted = atomic_load(&counted);
    }
    return 0;
}

// An encoder's state as a failed command buffer gives it, made up for the
// `error_info` entry.
@interface MacboxEncoderInfo : NSObject <MTLCommandBufferEncoderInfo>
@property (nonatomic) NSString *label;
@property (nonatomic) NSArray<NSString *> *debugSignposts;
@property (nonatomic) MTLCommandEncoderErrorState errorState;
@end
@implementation MacboxEncoderInfo
@end

// 20: sets the MACBOX_METAL_ERROR_INFO level to `level` (unless ~0) for
// command buffers made from now on, and gives the level before and the last
// GPU error report, which it clears. With `made_up`, the report is first
// made for a failed command buffer of made-up encoders: one completed, one
// affected, then one faulted with 30 signposts.
struct error_info_args { u64 level, previous, made_up, len; char report[2048]; };
static NTSTATUS error_info_entry(void *p)
{
    struct error_info_args *a = p;
    a->previous = (u64)error_info_level();
    if (a->level != ~0ull) atomic_store(&error_info, (int)a->level);
    if (a->made_up) @autoreleasepool {
        MTLCommandEncoderErrorState states[] = {
            MTLCommandEncoderErrorStateCompleted, MTLCommandEncoderErrorStateAffected, MTLCommandEncoderErrorStateFaulted,
        };
        NSArray<NSString *> *labels = @[ @"compute#1", @"render#2(64x64)", @"compute#3" ];
        NSMutableArray *signposts = [NSMutableArray array];
        for (int i = 0; i < 30; i++) [signposts addObject:[NSString stringWithFormat:@"disp:%d", i]];
        NSMutableArray *infos = [NSMutableArray array];
        for (int i = 0; i < 3; i++) {
            MacboxEncoderInfo *info = [MacboxEncoderInfo new];
            info.label = labels[i];
            info.errorState = states[i];
            info.debugSignposts = i == 2 ? signposts : @[];
            [infos addObject:info];
        }
        NSError *e = [NSError errorWithDomain:MTLCommandBufferErrorDomain code:MTLCommandBufferErrorPageFault
                                     userInfo:@{ MTLCommandBufferEncoderInfoErrorKey: infos }];
        fault_line(1, "macbox_metal: command buffer 0 (made up) failed: code %ld\n", (long)e.code);
        log_encoder_infos(e);
    }
    os_unfair_lock_lock(&fault_report_lock);
    memcpy(a->report, fault_report, fault_report_len + 1);
    a->len = fault_report_len;
    fault_report_len = 0;
    fault_report[0] = 0;
    os_unfair_lock_unlock(&fault_report_lock);
    return 0;
}

// 21: the displays' extended dynamic range, for the HDR decision
// (`crate::hdr`): how many, the first one's and the largest potential EDR
// headroom (double bits; 1: none). `ok` 0: winemac is not loaded, so AppKit
// is not asked.
struct display_args { u64 ok, screens, first_headroom, max_headroom; };
static NTSTATUS display_info(void *p)
{
    struct display_args *a = p;
    @autoreleasepool {
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) return 0;
        __block u64 screens = 0;
        __block double first = 1.0, most = 1.0;
        macdrv->on_main_thread(^{
            NSArray<NSScreen *> *all = NSScreen.screens;
            screens = all.count;
            for (NSScreen *screen in all) {
                double h = screen.maximumPotentialExtendedDynamicRangeColorComponentValue;
                if (screen == all.firstObject) first = h;
                if (h > most) most = h;
            }
        });
        a->screens = screens;
        a->first_headroom = bits_double(first);
        a->max_headroom = bits_double(most);
        a->ok = 1;
    }
    return 0;
}

// 22 (tests): the present pass drawn into texture `target` in place of a
// drawable, as `present` draws the planes (`draw_planes`; no HUD), with HDR
// output on (`hdr`, sRGB planes at `paper_white` nits, double bits) or off,
// and waited for. Without HDR the target must be BGRA8, as a drawable is.
struct present_into_args { u64 target, texture, overlay, flags, hdr, paper_white, ok; };
static NTSTATUS present_into(void *p)
{
    struct present_into_args *a = p;
    @autoreleasepool {
        id<MTLTexture> target = a->target ? OBJ(a->target) : nil, src = a->texture ? OBJ(a->texture) : nil;
        if (!device || !target || !src || (!a->hdr && target.pixelFormat != MTLPixelFormatBGRA8Unorm)) return 0;
        os_unfair_lock_lock(&residency_lock);
        if (residency_added) {
            [residency commit];
            residency_added = 0;
            residency_removed = 0;
        }
        os_unfair_lock_unlock(&residency_lock);
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> commands = new_command_buffer(queue, 1, @"present-into");
        id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
        int drawn = draw_planes(encoder, target.pixelFormat, src, a->overlay ? OBJ(a->overlay) : nil, a->flags,
                                (int)a->hdr, double_bits(a->paper_white));
        [encoder endEncoding];
        attach_residency(commands);
        [commands commit];
        [commands waitUntilCompleted];
        a->ok = drawn && commands.status == MTLCommandBufferStatusCompleted;
    }
    return 0;
}

// 23: tells macOS that the player just did something, as a key press does:
// the display's and the sleep timers start again, and nothing is held once
// the calls stop. Given the same assertion each call renews it, so there is
// only ever one. `code` is the IOReturn.
struct activity_args { u64 ok, code; };
static NTSTATUS user_activity(void *p)
{
    struct activity_args *a = p;
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    static IOPMAssertionID assertion = kIOPMNullAssertionID;
    pthread_mutex_lock(&lock);
    IOReturn code = IOPMAssertionDeclareUserActivity(CFSTR("MacBox game controller input"), kIOPMUserActiveLocal, &assertion);
    pthread_mutex_unlock(&lock);
    a->code = (uint32_t)code;
    a->ok = code == kIOReturnSuccess;
    return 0;
}

// 24: the calling thread does `job` (1: submits, 2: presents) for the title,
// so the thread times of MACBOX_METAL_STATS name it; 0: nothing to note. Gives
// the CPU time the thread has had (not by CLOCK_THREAD_CPUTIME_ID: under
// Rosetta it counts ticks as ns).
struct thread_args { u64 job, ok, cpu_ns; };
static NTSTATUS note_thread(void *p)
{
    struct thread_args *a = p;
    thread_extended_info_data_t ext;
    mach_msg_type_number_t ext_n = THREAD_EXTENDED_INFO_COUNT;
    a->cpu_ns = thread_info(pthread_mach_thread_np(pthread_self()), THREAD_EXTENDED_INFO, (thread_info_t)&ext, &ext_n)
        == KERN_SUCCESS ? ext.pth_user_time + ext.pth_system_time : 0;
    if (!a->job) {
        a->ok = a->cpu_ns != 0;
        return 0;
    }
    u64 tid = 0;
    pthread_threadid_np(NULL, &tid);
    os_unfair_lock_lock(&jobs_lock);
    int i = 0;
    while (i < thread_jobs_n && thread_jobs[i].tid != tid) i++;
    if (i < (int)(sizeof(thread_jobs) / sizeof(thread_jobs[0]))) {
        if (i == thread_jobs_n) thread_jobs_n++;
        thread_jobs[i].tid = tid;
        thread_jobs[i].jobs |= a->job & 3;
        a->ok = 1;
    }
    os_unfair_lock_unlock(&jobs_lock);
    return 0;
}

// 27: the gaps noted since the last call (`note_gpu_gap`), oldest first, at
// most `room` of them at `out`; `n` how many. `now` is the clock they are in.
// They are noted from the first call on, or with MACBOX_METAL_STATS.
struct gaps_args { u64 out, room, n, now; };
static NTSTATUS gpu_gaps(void *p)
{
    struct gaps_args *a = p;
    struct gpu_gap *out = (struct gpu_gap *)(uintptr_t)a->out;
    a->n = 0;
    atomic_store(&gpu_gaps_wanted, 1);
    os_unfair_lock_lock(&gstats_gap_lock);
    if (gpu_gap_n - gpu_gap_given > GPU_GAPS) gpu_gap_given = gpu_gap_n - GPU_GAPS;
    while (a->n < a->room && gpu_gap_given < gpu_gap_n) out[a->n++] = gpu_gap_ring[gpu_gap_given++ % GPU_GAPS];
    os_unfair_lock_unlock(&gstats_gap_lock);
    a->now = now_ns();
    return 0;
}

__attribute__((visibility("default"))) const void *__wine_unix_call_funcs[] = {
    init,
    nop,
    make_layer,
    present,
    wrap,
    release_handle,
    make_pipeline,
    submit,
    wait_serial,
    make_texture,
    make_sampler,
    texture_region,
    make_graphics,
    make_depth,
    make_view,
    make_buffer_view,
    make_buffer,
    archive_stats,
    ir_flags,
    fail_serials,
    error_info_entry,
    display_info,
    present_into,
    user_activity,
    note_thread,
    rays_init,
    ray_structure,
    gpu_gaps,
};
OBJC
codesign -s - -f "$so_tmp" 2>/dev/null

"$cc" -O2 -shared -o "$dll_tmp" -x c - <<'C'
/* The PE side of the Metal bridge: nothing but a module for Wine to bind
   macbox_metal.so to. MacBox finds the library's calls through ntdll. */
#include <windows.h>
BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    (void)instance; (void)reason; (void)reserved;
    return TRUE;
}
C
# Wine treats a PE file as builtin when "Wine builtin DLL" and a NUL are at
# offset 0x40 (server/mapping.c). That is in the DOS stub, before the PE
# header (its offset is the 32-bit word at 0x3c), which must start at 0x60
# or later for the 32 bytes to fit.
pe=$(od -An -t u4 -j 60 -N 4 "$dll_tmp" | tr -d ' ')
[ "$pe" -ge 96 ] || { echo "$dll: PE header at $pe, inside the builtin mark" >&2; exit 1; }
{ printf 'Wine builtin DLL'; head -c 16 /dev/zero; } | dd of="$dll_tmp" bs=1 seek=64 conv=notrunc 2>/dev/null
nm -gU "$so_tmp" | grep -q ___wine_unix_call_funcs || { echo "$so: no __wine_unix_call_funcs" >&2; exit 1; }
rm -rf "$so.dSYM"
mv "$so_tmp.dSYM" "$so.dSYM"
mv -f "$so_tmp" "$so"
mv -f "$dll_tmp" "$dll"
