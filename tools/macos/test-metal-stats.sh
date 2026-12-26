#!/bin/sh
# Checks the Metal bridge's MACBOX_METAL_STATS report without Wine or a
# window: builds the bridge's unix-side source with a small driver that
# submits a synthetic stream through submit() and prints reports.
#   tools/macos/test-metal-stats.sh
# The stream alternates two compute pipelines with a UAV clear (a helper)
# between them. At MACBOX_METAL_STATS=3 each pipeline must be ranked on its
# own (no `multi` entry) with its encoders and dispatches; past one command
# buffer's timestamps the untimed work must be counted, not lost silently.
# Results must match at levels 0 and 3. The Mac's thermal state must be named in
# the first report and when it changes. The driver is kept here because the
# repository's asset policy allows shell scripts but not Objective-C files.
set -eu
cd "$(dirname "$0")/../.."
out=target/metal-stats
mkdir -p "$out"
awk '/<<.OBJC.$/{on=1; next} /^OBJC$/{on=0} on' tools/macos/metal-bridge.sh > "$out/bridge.m"
/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -o "$out/stats-check" -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore \
    -framework Foundation -framework AppKit -framework IOKit <<'OBJC'
#include "target/metal-stats/bridge.m"

static u64 make_pipe(id<MTLLibrary> lib, NSString *name, uint8_t fill)
{
    NSError *e = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
    if (!p) { fprintf(stderr, "pipeline: %s\n", e.localizedDescription.UTF8String); exit(1); }
    u64 h = hand_out(p);
    // Stands in for the DXIL container the profiler names a pipeline by.
    uint8_t container[64];
    memset(container, fill, sizeof(container));
    gprof_note_cpipe(h, container, sizeof(container), 64, 1, 1);
    return h;
}

static NSProcessInfoThermalState thermal;
static NSProcessInfoThermalState thermal_state(id info, SEL sel) { return thermal; }

// A report as after 5 s of one frame.
static void report(NSProcessInfoThermalState state)
{
    thermal = state;
    pthread_mutex_lock(&submit_lock);
    gstats.frames = 0;
    gstats.last_report_ns = now_ns() - 6000000000ull;
    stats_maybe_report_locked();
    pthread_mutex_unlock(&submit_lock);
}

int main(int argc, char **argv)
{
    int rounds = argc > 1 ? atoi(argv[1]) : 600;
    static _Atomic u64 completion, errors, gpu_ns;
    struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&completion,
                            .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
    init(&ia);
    if (!ia.ok) { fprintf(stderr, "init: %s\n", ia.err); return 1; }
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void add1(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] += 1; }\n"
         "kernel void add2(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] += 2; }\n"
        options:nil error:&e];
    if (!lib) { fprintf(stderr, "library: %s\n", e.localizedDescription.UTF8String); return 1; }
    u64 pa = make_pipe(lib, @"add1", 0xa1), pb = make_pipe(lib, @"add2", 0xb2);
    const u64 n = 4096;
    id<MTLBuffer> bufs[3];
    u64 hb[3];
    for (int i = 0; i < 3; i++) {
        bufs[i] = [device newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        memset(bufs[i].contents, 0, n * 4);
        make_resident(bufs[i]);
        hb[i] = hand_out(bufs[i]);
    }
    u64 *w = calloc((size_t)rounds * 32, sizeof(u64)), at = 0;
#define HDR(k, l) ((u64)(k) | ((u64)(l) << 16))
    for (int r = 0; r < rounds; r++) {
        u64 d1[12] = { HDR(K_DISPATCH, 12), pa, hb[0], 0, 0, 0, n / 64, 1, 1, 64, 1, 1 };
        // mode 0 (buffer), handle, offset, width, slices, v0|v1, v2|v3
        u64 cl[8] = { HDR(K_CLEAR_UAV, 8), 0, hb[2], 0, n, 1, (u64)r, 0 };
        u64 d2[12] = { HDR(K_DISPATCH, 12), pb, hb[1], 0, 0, 0, n / 64, 1, 1, 64, 1, 1 };
        memcpy(w + at, d1, sizeof(d1)); at += 12;
        memcpy(w + at, cl, sizeof(cl)); at += 8;
        memcpy(w + at, d2, sizeof(d2)); at += 12;
    }
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = at };
    submit(&sa);
    if (!sa.ok) { fprintf(stderr, "submit refused at word %llu\n", sa.bad); return 1; }
    while (atomic_load(&completion) < sa.serial) usleep(1000);
    const uint32_t *a0 = bufs[0].contents, *a1 = bufs[1].contents, *a2 = bufs[2].contents;
    int good = atomic_load(&errors) == 0;
    for (u64 i = 0; i < n; i++)
        if (a0[i] != (uint32_t)rounds || a1[i] != 2u * (uint32_t)rounds || a2[i] != (uint32_t)(rounds - 1)) good = 0;
    printf("results %s\n", good ? "ok" : "wrong");
    fflush(stdout);
    // Thread times: this thread presents and then runs for 300 ms of its
    // own CPU time; the one named "idle" sleeps meanwhile.
    struct thread_args ta = { .job = 2 };
    note_thread(&ta);
    dispatch_semaphore_t up = dispatch_semaphore_create(0);
    [NSThread detachNewThreadWithBlock:^{
        pthread_setname_np("idle");
        dispatch_semaphore_signal(up);
        sleep(60);
    }];
    dispatch_semaphore_wait(up, DISPATCH_TIME_FOREVER);
    report_threads(0, 0);
    // Not by CLOCK_THREAD_CPUTIME_ID: under Rosetta it counts ticks as ns.
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#define RAN_MS ((ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1e3 + (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-3)
    double from = RAN_MS;
    while (RAN_MS - from < 300) getrusage(RUSAGE_SELF, &ru);
    // Three textures that share a heap of their own: the second and third
    // find room in the first one asked.
    for (int i = 0; i < 3; i++) {
        struct texture_args t = { .type = MTLTextureType2D, .format = MTLPixelFormatRGBA8Unorm, .width = 64, .height = 64,
                                  .usage = MTLTextureUsageShaderRead, .storage = MTLStorageModePrivate };
        make_texture(&t);
        if (!t.ok) { fprintf(stderr, "no texture\n"); return 1; }
    }
    method_setImplementation(class_getInstanceMethod(object_getClass(NSProcessInfo.processInfo), @selector(thermalState)), (IMP)thermal_state);
    report(NSProcessInfoThermalStateFair);
    // More without the GPU's part, which is checked in the first.
    if (metal_stats) metal_stats = 1;
    report(NSProcessInfoThermalStateFair);
    report(NSProcessInfoThermalStateSerious);
    report(NSProcessInfoThermalStateSerious);
    return good ? 0 : 2;
}
OBJC

fail() { echo "test-metal-stats: $1" >&2; cat "$out/log" >&2; exit 1; }
MACBOX_METAL_STATS=0 "$out/stats-check" 600 > "$out/log" 2>&1 || fail "wrong results at level 0"
MACBOX_METAL_STATS=3 "$out/stats-check" 600 > "$out/log" 2>&1 || fail "wrong results at level 3"
cat "$out/log"
hot=$(grep 'gpu_hot/frame' "$out/log") || fail "no gpu_hot line"
case "$hot" in *multi*) fail "a pipeline shares an encoder with another or a helper" ;; esac
case "$hot" in *'uniq_c=2 '*'drop=0e/0d '*) ;; *) fail "expected two compute entries and nothing dropped" ;; esac
[ "$(printf '%s\n' "$hot" | grep -o '600\.0e/600\.0d' | wc -l)" -eq 2 ] || fail "expected 600 encoders and dispatches per pipeline"
# Of a frame of 6 s, the presenting thread ran 300 ms or little more.
threads=$(grep 'threads/frame' "$out/log") || fail "no threads line"
printf '%s\n' "$threads" | grep -Eq ' \[presents\] #[0-9]+ 3[0-4][0-9]\.[0-9]+ms [56]%' || fail "expected 300 ms on the presenting thread"
case "$threads" in *'idle #'*) fail "a thread that slept is listed as busy" ;; esac
grep -q 'residency churn.*added wrap=0/0M buf=3/' "$out/log" || fail "expected three buffers added in the churn line"
grep -Eq 'added .* heap=1/32M;.*texture heap search n=3 asked=2 search=[0-9.]+ms all=[0-9.]+ms max=' "$out/log" \
    || fail "expected three textures in one new heap in the churn line"
states=$(grep 'stats/frame' "$out/log" | sed 's/.*arch_fail([^)]*)//' | tr '\n' ';')
[ "$states" = ' thermal=fair;; thermal=serious;;' ] || fail "expected the thermal state at first and when it changed, not '$states'"
# Past one command buffer's timestamps (8192 or 4096 samples, two per
# compute encoder): the rest is counted as dropped.
MACBOX_METAL_STATS=3 "$out/stats-check" 3000 > "$out/log" 2>&1 || fail "wrong results past the sample cap"
grep 'gpu_hot/frame' "$out/log"
grep -q 'gpu_ms/frame.*\[SAMPLES_CAPPED\]' "$out/log" || fail "no [SAMPLES_CAPPED] past the sample cap"
grep -Eq 'gpu_hot/frame .*drop=[1-9][0-9]*e/[1-9][0-9]*d ' "$out/log" || fail "no dropped work counted past the sample cap"
echo "test-metal-stats: ok"
