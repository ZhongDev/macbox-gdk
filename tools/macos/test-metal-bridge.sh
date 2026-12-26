#!/bin/sh
# Checks parts of the Metal bridge that no title or Wine test reaches: builds
# the bridge's unix-side source with a small driver and runs one check a
# process, since the bridge keeps its state for the process's life.
#   tools/macos/test-metal-bridge.sh [CHECK...]
# The driver is kept here because the repository's asset policy allows shell
# scripts but not Objective-C files.
set -eu
cd "$(dirname "$0")/../.."
out=target/metal-bridge-checks
mkdir -p "$out"
awk '/<<.OBJC.$/{on=1; next} /^OBJC$/{on=0} on' tools/macos/metal-bridge.sh > "$out/bridge.m"
/usr/bin/clang -arch x86_64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -o "$out/checks" -x objective-c - -framework Metal -framework MetalFX -framework QuartzCore \
    -framework Foundation -framework AppKit -framework IOKit <<'OBJC'
#include "target/metal-bridge-checks/bridge.m"

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; fprintf(stderr, "FAILED: " __VA_ARGS__); fputc('\n', stderr); } } while (0)

static _Atomic u64 completion, errors, gpu_ns;

static void start(const char *cache)
{
    static struct init_args ia;
    ia = (struct init_args){ .abi = ABI, .completion = (u64)(uintptr_t)&completion,
                             .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
    snprintf(ia.cache, sizeof(ia.cache), "%s", cache ? cache : "");
    init(&ia);
    if (!ia.ok) { fprintf(stderr, "init: %s\n", ia.err); exit(1); }
}

static double wait_ms(u64 serial, u64 timeout_ms, u64 *done)
{
    struct wait_args a = { .serial = serial, .timeout_ms = timeout_ms };
    u64 t0 = now_ns();
    wait_serial(&a);
    *done = a.done;
    return (double)(now_ns() - t0) / 1e6;
}

// A barrier recorded inside a render pass also stands between that pass and
// the next: the next waits with its vertices, not only its fragments, whether
// the pass was the first after compute work or followed another pass. Without
// a barrier the vertices may overlap the pass before.
static u64 passes_overlapped(int compute_first, int barrier_in, int barrier_after, int only_clear)
{
    static u64 pipe, tex, comp, buf;
    if (!pipe) {
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal;\n"
             "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
             "fragment float4 f() { return 1; }\n"
             "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i] += 1; }\n"
            options:nil error:&e];
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"v"];
        d.fragmentFunction = [lib newFunctionWithName:@"f"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        pipe = hand_out([device newRenderPipelineStateWithDescriptor:d error:&e]);
        comp = hand_out([device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e]);
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:16 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> t = [device newTextureWithDescriptor:td];
        make_resident(t);
        tex = hand_out(t);
        id<MTLBuffer> b = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        make_resident(b);
        buf = hand_out(b);
    }
    u64 w[256] = {0}, at = 0;
#define PUT(k, l) (w[at] = (u64)(k) | ((u64)(l) << 16), at += (l), w + at - (l) + 1)
    if (compute_first) {
        u64 d[11] = { comp, buf, 0, 0, 0, 1, 1, 1, 64, 1, 1 };
        memcpy(PUT(K_DISPATCH, 12), d, sizeof(d));
    } else {
        // A pass before, with a barrier after it as by default.
        u64 *o = PUT(K_PASS, 53);
        o[0] = tex; o[48] = o[49] = 16;
        PUT(K_END_PASS, 1);
        PUT(K_BARRIER, 1);
    }
    for (int i = 0; i < 2; i++) {
        u64 *o = PUT(K_PASS, 53);
        o[0] = tex; o[48] = o[49] = 16;
        if (i == 0 && only_clear) {
            o[2] = 1; // load action: clear
        } else {
            PUT(K_RENDER_PIPELINE, 3)[0] = pipe;
            o = PUT(K_DRAW, 6);
            o[0] = MTLPrimitiveTypeTriangle; o[2] = 3; o[3] = 1;
        }
        if (i == 0 && barrier_in) PUT(K_BARRIER, 1);
        PUT(K_END_PASS, 1);
        if (i == 0 && barrier_after) PUT(K_BARRIER, 1);
    }
    u64 before = gstats.render_pipelined;
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = at };
    submit(&sa);
    CHECK(sa.ok, "refused at word %llu", sa.bad);
    u64 done = 0;
    wait_ms(sa.serial, 5000, &done);
    CHECK(done >= sa.serial && !atomic_load(&errors), "done %llu of %llu, %llu errors", done, sa.serial, (u64)atomic_load(&errors));
    return gstats.render_pipelined - before;
}

static void check_barrier(void)
{
    setenv("MACBOX_METAL_STATS", "1", 1);
    start(NULL);
    for (int first = 0; first < 2; first++) {
        u64 n = passes_overlapped(first, 0, 0, 0);
        CHECK(n == 1, "no barrier (compute first: %d): %llu passes overlap, not 1", first, n);
        n = passes_overlapped(first, 1, 0, 0);
        CHECK(n == 0, "a barrier in the pass (compute first: %d): %llu passes overlap", first, n);
        n = passes_overlapped(first, 0, 1, 0);
        CHECK(n == 0, "a barrier after the pass (compute first: %d): %llu passes overlap", first, n);
        n = passes_overlapped(first, 1, 0, 1);
        CHECK(n == 0, "a barrier in a pass that only clears (compute first: %d): %llu passes overlap", first, n);
    }
}

// The GPU's event is at the serial and the completion word lags: the wait
// ends when the word gets there, or at the time limit it was given, and says
// what the event said either way.
static void check_wait(void)
{
    start(NULL);
    u64 done = 0;
    event.signaledValue = 5;
    double ms = wait_ms(5, 60, &done);
    CHECK(ms >= 55 && ms < 1000 && done == 5, "a word that never moves: %.1f ms, done %llu", ms, done);
    ms = wait_ms(6, 60, &done);
    CHECK(ms >= 55 && ms < 1000 && done == 5, "a serial that never comes: %.1f ms, done %llu", ms, done);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        atomic_store(&completion, 5);
    });
    ms = wait_ms(5, 5000, &done);
    CHECK(ms >= 20 && ms < 2000 && done == 5, "a word 30 ms late: %.1f ms, done %llu", ms, done);
    ms = 1e9;
    for (int i = 0; i < 20; i++) ms = fmin(ms, wait_ms(5, 5000, &done));
    CHECK(ms < 1, "work complete already: %.2f ms", ms);
    ms = wait_ms(5, 0, &done);
    CHECK(ms < 50, "no time given: %.2f ms", ms);
}

static NSString *scratch;

static NSString *put(NSString *path, NSString *text)
{
    NSString *at = [scratch stringByAppendingPathComponent:path];
    [[NSFileManager defaultManager] createDirectoryAtPath:at.stringByDeletingLastPathComponent
                              withIntermediateDirectories:YES attributes:nil error:nil];
    [text writeToFile:at atomically:YES encoding:NSUTF8StringEncoding error:nil];
    return at;
}

static BOOL there(NSString *path) { return [[NSFileManager defaultManager] fileExistsAtPath:path]; }

// The cache folder names the converter, and one made before it did is taken
// over by renaming it.
static void check_cache(void)
{
    start(NULL);
    NSString *plist = @"<plist version=\"1.0\"><dict><key>CFBundleVersion</key><string>%@</string></dict></plist>";
    NSString *a = put(@"a/lib.dylib", @"converter"), *b = put(@"b/lib.dylib", @"converter");
    NSString *c = put(@"c/lib.dylib", @"converter"), *d = put(@"d/lib.dylib", @"another converter");
    NSString *bare = put(@"bare/lib.dylib", @"converter");
    put(@"a/Info.plist", [NSString stringWithFormat:plist, @"1.0 b/1"]);
    put(@"b/Info.plist", [NSString stringWithFormat:plist, @"1.0 b/1"]);
    put(@"c/Info.plist", [NSString stringWithFormat:plist, @"2.0"]);
    put(@"d/Info.plist", [NSString stringWithFormat:plist, @"1.0 b/1"]);
    NSDictionary *long_ago = @{ NSFileModificationDate: [NSDate dateWithTimeIntervalSince1970:1000000000] };
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm setAttributes:long_ago ofItemAtPath:b error:nil];
    NSString *(^named)(NSString *, NSString *) = ^(NSString *lib, NSString *base) {
        if (lib) setenv("MACBOX_MSC_LIB", lib.UTF8String, 1);
        else unsetenv("MACBOX_MSC_LIB");
        return choose_cache_root([scratch stringByAppendingPathComponent:base]).lastPathComponent;
    };
    NSString *old = named(nil, @"empty"), *of_a = named(a, @"empty");
    CHECK([old hasPrefix:@"metal-cache-v2-f"] && ![old containsString:@"-m"], "no converter: %s", old.UTF8String);
    CHECK([of_a isEqualToString:[old stringByAppendingString:@"-m9-v1.0_b_1"]], "named %s", of_a.UTF8String);
    CHECK([named(b, @"empty") isEqualToString:of_a], "the same toolkit installed again has another folder");
    CHECK(![named(c, @"empty") isEqualToString:of_a], "another version shares the folder");
    CHECK(![named(d, @"empty") isEqualToString:of_a], "another size shares the folder");
    NSString *before = named(bare, @"empty");
    [fm setAttributes:long_ago ofItemAtPath:bare error:nil];
    CHECK(![named(bare, @"empty") isEqualToString:before], "with no version the time must count");

    // Taken over with what it holds, once; the next converter starts afresh.
    NSString *(^in)(NSString *, NSString *) = ^(NSString *base, NSString *name) {
        return [[scratch stringByAppendingPathComponent:base] stringByAppendingPathComponent:name];
    };
    put([@"one" stringByAppendingPathComponent:[old stringByAppendingPathComponent:@"ir/x.ir"]], @"program");
    CHECK([named(a, @"one") isEqualToString:of_a], "not the new name");
    CHECK(!there(in(@"one", old)) && there([in(@"one", of_a) stringByAppendingPathComponent:@"ir/x.ir"]), "the old folder was not taken over");
    CHECK([named(a, @"one") isEqualToString:of_a] && there([in(@"one", of_a) stringByAppendingPathComponent:@"ir/x.ir"]), "the second start");
    NSString *of_c = named(c, @"one");
    CHECK(![of_c isEqualToString:of_a] && there(in(@"one", of_a)) && !there(in(@"one", of_c)), "a new converter took the old one's folder");
    // An older build made the old name again: both stay.
    put([@"one" stringByAppendingPathComponent:[old stringByAppendingPathComponent:@"ir/y.ir"]], @"program");
    CHECK([named(a, @"one") isEqualToString:of_a] && there(in(@"one", old)), "a second old folder was touched");
    // Nor does a new converter take an old folder an earlier one may have made.
    CHECK([named(c, @"one") isEqualToString:of_c] && there(in(@"one", old)) && !there(in(@"one", of_c)), "an old folder of unknown make was taken over");

    // A rename that fails: the old folder serves this run.
    put([@"shut" stringByAppendingPathComponent:[old stringByAppendingPathComponent:@"ir/x.ir"]], @"program");
    NSString *shut = [scratch stringByAppendingPathComponent:@"shut"];
    chmod(shut.UTF8String, 0555);
    NSString *got = named(a, @"shut");
    chmod(shut.UTF8String, 0755);
    CHECK([got isEqualToString:old] && there(in(@"shut", old)), "after a failed rename: %s", got.UTF8String);

    // Several starts at once: one renames, all end in the new folder.
    setenv("MACBOX_MSC_LIB", a.UTF8String, 1);
    static _Atomic int astray;
    for (int round = 0; round < 100; round++) {
        NSString *base = [NSString stringWithFormat:@"race-%d", round];
        put([base stringByAppendingPathComponent:[old stringByAppendingPathComponent:@"ir/x.ir"]], @"program");
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            NSString *root = choose_cache_root([scratch stringByAppendingPathComponent:base]);
            [[NSFileManager defaultManager] createDirectoryAtPath:[root stringByAppendingPathComponent:@"ir"]
                                      withIntermediateDirectories:YES attributes:nil error:nil];
            if (![root.lastPathComponent isEqualToString:of_a] || !there([root stringByAppendingPathComponent:@"ir/x.ir"])) atomic_fetch_add(&astray, 1);
        });
        if (there(in(base, old))) atomic_fetch_add(&astray, 1);
    }
    CHECK(!astray, "%d of 800 starts at once went astray", astray);
}

static float from_bits(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t to_bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

// RGB9E5 as D3D defines the conversion, in doubles; what is no finite number
// above 0 counts as 0.
static uint32_t model_rgb9e5(const float v[3])
{
    double c[3], top = 0;
    for (int i = 0; i < 3; i++) {
        c[i] = isfinite(v[i]) && v[i] > 0 ? fmin(v[i], 65408.0) : 0;
        top = fmax(top, c[i]);
    }
    int e = top > 0 ? (int)fmax(-16, ilogb(top)) + 16 : 0;
    if (floor(ldexp(top, 24 - e) + 0.5) == 512) e++;
    uint32_t m[3];
    for (int i = 0; i < 3; i++) m[i] = (uint32_t)floor(ldexp(c[i], 24 - e) + 0.5);
    return m[0] | m[1] << 9 | m[2] << 18 | (uint32_t)e << 27;
}

// Runs `pipe` over `in` (RGBA32F, one read a pixel) into a texture of `out_format`.
static void run_texels(id<MTLComputePipelineState> pipe, const float *in, uint32_t w, uint32_t h, MTLPixelFormat out_format, NSUInteger out_texel, void *out)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> src = [device newTextureWithDescriptor:d];
    d.pixelFormat = out_format;
    d.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [device newTextureWithDescriptor:d];
    [src replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:in bytesPerRow:w * 16];
    id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    struct mfx_finish_args args = { w, h, 0, 0 };
    [enc setComputePipelineState:pipe];
    [enc setTexture:src atIndex:0];
    [enc setTexture:dst atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:mfx_odd() offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "the GPU refused the texels");
    [dst getBytes:out bytesPerRow:w * out_texel fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
}

// The shared-exponent packer on every edge and a million values between, and
// the kernels' tests for what is not a number.
static void check_pack(void)
{
    start(NULL);
    id<MTLComputePipelineState> finish = mfx_finish_pipeline(1), exposure = mfx_finish_pipeline(2);
    CHECK(finish && exposure && spatial_upscale_pipeline(0) && spatial_upscale_pipeline(1), "a pipeline is missing");
    if (failures) return;
    static float edge[4096];
    int n = 0;
    const uint32_t odd[] = { 0, 0x80000000u, 1, 0x007fffff, 0x80000001u, 0x00800000, 0x7f7fffff, 0x7f800000, 0xff800000u,
                             0x7fc00000, 0xffc00000u, 0x7f800001, 0x7fffffff, 0xbf800000u, 0x477f8000 /* 65408 */ };
    for (size_t i = 0; i < sizeof(odd) / sizeof(*odd); i++)
        for (int by = -1; by <= 1; by++) edge[n++] = from_bits(odd[i] + (uint32_t)by);
    // Each power of two, and where its first, middle and last mantissas round.
    for (int e = -28; e <= 17; e++) {
        const double at[] = { 1, 256.5 / 256, 257.5 / 256, 384.5 / 256, 510.5 / 256, 511.5 / 256 };
        for (int i = 0; i < 6; i++)
            for (int by = -1; by <= 1; by++) edge[n++] = from_bits(to_bits((float)ldexp(at[i], e)) + (uint32_t)by);
    }
    const uint32_t w = 2048, h = 1024;
    float *in = calloc((size_t)w * h, 16);
    uint32_t *out = calloc((size_t)w * h, 4);
    srandom(1);
    u64 at = 0;
#define TEXEL(r, g, b) do { float *t = in + 4 * at++; t[0] = (r); t[1] = (g); t[2] = (b); t[3] = 1; } while (0)
    for (int i = 0; i < n; i++) {
        TEXEL(edge[i], 0, 0); TEXEL(0, edge[i], 0); TEXEL(0, 0, edge[i]);
        for (int j = 0; j < n; j++) TEXEL(edge[i], edge[j], edge[(i * 31 + j * 17) % n]);
    }
    while (at < (u64)w * h) {
        float v[3];
        int near = (int)(random() % 34) - 18;
        for (int i = 0; i < 3; i++) v[i] = (float)ldexp(1 + (double)random() / 2147483648.0, near - (int)(random() % 12));
        TEXEL(v[0], v[1], v[2]);
    }
    run_texels(finish, in, w, h, MTLPixelFormatR32Uint, 4, out);
    u64 wrong = 0;
    for (u64 i = 0; i < (u64)w * h; i++) {
        uint32_t want = model_rgb9e5(in + 4 * i);
        if (out[i] == want) continue;
        if (wrong++ < 8)
            fprintf(stderr, "(%a, %a, %a) packs to %08x, not %08x\n", in[4 * i], in[4 * i + 1], in[4 * i + 2], out[i], want);
    }
    CHECK(!wrong, "%llu of %u texels pack wrong (%d edge values)", wrong, w * h, n);
    const uint32_t exposures[][2] = { { 0x40000000, 0x4000 }, { 0, 0x3c00 }, { 0x80000000u, 0x3c00 }, { 0xc0000000u, 0x3c00 }, { 0x7f800000, 0x3c00 },
                                      { 0xff800000u, 0x3c00 }, { 0x7fc00000, 0x3c00 }, { 0x7f800001, 0x3c00 }, { 0x7f7fffff, 0x7bff } };
    for (size_t i = 0; i < sizeof(exposures) / sizeof(*exposures); i++) {
        float one[4] = { from_bits(exposures[i][0]) };
        uint16_t got = 0;
        run_texels(exposure, one, 1, 1, MTLPixelFormatR16Float, 2, &got);
        CHECK(got == exposures[i][1], "exposure %08x became %04x, not %04x", exposures[i][0], got, exposures[i][1]);
    }
    // An exposure held at a number (MACBOX_METALFX_EXPOSURE) in halves, as the
    // GPU writes it; the last rounds up into the next power of two.
    const float held[] = { 0.01f, 0.03f, 0.3333f, 1, 1.5f, 65.53f, 100, 0.99999f };
    for (size_t i = 0; i < sizeof(held) / sizeof(*held); i++) {
        float one[4] = { held[i] };
        uint16_t got = 0;
        run_texels(exposure, one, 1, 1, MTLPixelFormatR16Float, 2, &got);
        CHECK(got == half_bits(held[i]), "%g is %04x, not %04x", held[i], got, half_bits(held[i]));
    }
    free(in);
    free(out);
}

// The upscaler's colour with MACBOX_METALFX_CLAMP=1: channels below 0 and not
// finite are 0, the rest keep their bits, and the texels with either are
// counted, by the kernel that only counts too.
static void check_clean(void)
{
    setenv("MACBOX_METAL_STATS", "2", 1); // the count without the switch
    start(NULL);
    id<MTLComputePipelineState> clean = mfx_finish_pipeline(3), count = mfx_finish_pipeline(4);
    CHECK(clean && count, "a pipeline is missing");
    if (failures) return;
    // The value, what it becomes, and whether it is below 0 or not finite.
    const uint32_t is[][4] = { { 0, 0 }, { 0x80000000u, 0 }, { 0x3f800000, 0x3f800000 }, { 0x33800000, 0x33800000 }, { 0x477fe000, 0x477fe000 },
                               { 0x47c35000 /* 100000 */, 0x477fe000 }, { 0xbf800000u, 0, 1 }, { 0x80800000u, 0, 1 }, { 0xff7fffffu, 0, 1 },
                               { 0x7f800000, 0, 0, 1 }, { 0xff800000u, 0, 0, 1 }, { 0x7fc00000, 0, 0, 1 }, { 0xffc00000u, 0, 0, 1 }, { 0x7f800001, 0, 0, 1 } };
    enum { KINDS = sizeof(is) / sizeof(*is), W = KINDS * 3, H = 40 };
    static float in[W * H * 4], out[W * H * 4];
    u64 want[2] = { 0, 0 }, got[2];
    for (int i = 0; i < W * H; i++) {
        const uint32_t *k = is[i % W / 3];
        for (int c = 0; c < 4; c++) in[4 * i + c] = 0.25f;
        in[4 * i + i % 3] = from_bits(k[0]);
        want[0] += k[2];
        want[1] += k[3];
    }
    for (int only = 0; only < 2; only++) {
        run_texels(only ? count : clean, in, W, H, MTLPixelFormatRGBA32Float, 16, out);
        mfx_odd_inputs = 1;
        CHECK(mfx_odd_texels(got) == 1 && got[0] == want[0] && got[1] == want[1], "%s: %llu texels below 0 and %llu not finite, not %llu and %llu",
              only ? "counting" : "cleaning", got[0], got[1], want[0], want[1]);
        for (int i = 0; i < W * H && !only; i++)
            for (int c = 0; c < 4; c++) {
                uint32_t to = c == i % 3 ? is[i % W / 3][1] : 0x3e800000;
                CHECK(to_bits(out[4 * i + c]) == to, "%08x became %08x, not %08x", to_bits(in[4 * i + c]), to_bits(out[4 * i + c]), to);
            }
    }
    CHECK(mfx_odd_texels(got) == 0, "an input counted twice");
}

// A layer that gives out `give` drawables and then none, and keeps the last.
static int give;
static id<CAMetalDrawable> given;
@interface ShortLayer : CAMetalLayer
@end
@implementation ShortLayer
- (id<CAMetalDrawable>)nextDrawable
{
    if (give <= 0) return nil;
    give--;
    given = [super nextDrawable];
    return given;
}
@end

// A resident texture of `w` x `h` texels of `bytes` each, filled from `fill`.
static id<MTLTexture> texture_of(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger bytes, void (^fill)(NSUInteger x, NSUInteger y, void *texel))
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    uint8_t *texels = calloc(w * h, bytes);
    for (NSUInteger y = 0; y < h; y++)
        for (NSUInteger x = 0; x < w; x++) fill(x, y, texels + (y * w + x) * bytes);
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:texels bytesPerRow:w * bytes];
    free(texels);
    make_resident(t);
    return t;
}

static void start_fg(void)
{
    setenv("MACBOX_METALFX_FG", "1", 1);
    setenv("MACBOX_METAL_FPS_OVERLAY", "0", 1);
    start(NULL);
    if (!mfx_fg_enabled) { fprintf(stderr, "no frame interpolator on this Mac\n"); exit(3); }
    ShortLayer *l = [ShortLayer new];
    l.device = device;
    l.pixelFormat = MTLPixelFormatBGRA8Unorm;
    l.framebufferOnly = NO;
    l.drawableSize = CGSizeMake(256, 256);
    layer = l;
}

static id<MTLTexture> plain(uint32_t rgba)
{
    return texture_of(MTLPixelFormatRGBA8Unorm, 256, 256, 4, ^(NSUInteger x, NSUInteger y, void *texel) { memcpy(texel, &rgba, 4); });
}

static struct present_args show(id<MTLTexture> picture, int drawables)
{
    static u64 frame;
    struct present_args a = { .frame = ++frame, .texture = (u64)(uintptr_t)(__bridge void *)picture };
    give = drawables;
    given = nil;
    present(&a);
    // Everything before this on the queue has run once this has.
    id<MTLCommandBuffer> last = [queue commandBuffer];
    [last commit];
    [last waitUntilCompleted];
    return a;
}

// Only one drawable to be had with frame generation on: it shows the title's
// frame, not nothing, and the history starts again from that frame.
static void check_drawable(void)
{
    start_fg();
    id<MTLTexture> red = plain(0xff0000ffu), green = plain(0xff00ff00u);
    CHECK(show(red, 2).ok, "a plain present");
    for (int given_out = 0; given_out <= 2; given_out++) {
        fg_prev_color = green;
        fg_prev_ready = 1;
        fg_snap_valid = 1;
        struct present_args a = show(red, given_out);
        CHECK(a.ok == (given_out > 0), "%d drawables: presented %llu", given_out, a.ok);
        if (!given_out) continue;
        CHECK(a.width == 256 && give == 0, "%d drawables: %llu wide, %d left", given_out, a.width, give);
        uint32_t texel = 0;
        [given.texture getBytes:&texel bytesPerRow:4 fromRegion:MTLRegionMake2D(128, 128, 1, 1) mipmapLevel:0];
        CHECK(texel == 0xffff0000u, "%d drawables: the last shows %08x", given_out, texel);
    }
}

static float as_shown(double x, double y)
{
    return (float)(0.5 + 0.16 * sin(x * 0.11) * cos(y * 0.07) + 0.16 * sin(x * 0.043 + y * 0.061) + 0.12 * cos(x * 0.19 - y * 0.13));
}

// The title's upscale command for pictures of `in` x `in` rendered into the
// corner of these textures (mode 2: no scaler is needed for the snapshot).
static u64 upscale_flags = 8;
#define H_OF(t) (u64)(uintptr_t)(__bridge void *)(t)
static void upscale(id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion, id<MTLTexture> dst, uint32_t in_w, uint32_t in_h)
{
    u64 w[15] = { (u64)K_TEMPORAL_UPSCALE | 15ull << 16, H_OF(color), H_OF(depth), H_OF(motion), 0, 0, H_OF(dst),
                  in_w | (u64)in_h << 32, 256 | 256ull << 32, 0, 0, to_bits(1) | (u64)to_bits(1) << 32, to_bits(1), 2ull << 18 | upscale_flags, 0 };
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = 15 };
    submit(&sa);
    CHECK(sa.ok, "the upscale was refused at word %llu", sa.bad);
}

// The real temporal scaler over the corner of `in_w` x `in_h` of these, waited for: its serial.
static u64 upscale_temporal(id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> motion, id<MTLTexture> dst, uint32_t in_w, uint32_t in_h, u64 flags)
{
    u64 w[15] = { (u64)K_TEMPORAL_UPSCALE | 15ull << 16, H_OF(color), H_OF(depth), H_OF(motion), 0, 0, H_OF(dst), in_w | (u64)in_h << 32,
                  dst.width | (u64)dst.height << 32, 0, 0, to_bits(1) | (u64)to_bits(1) << 32, to_bits(1), 0x28 | flags, 0 };
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = 15 };
    submit(&sa);
    u64 done = 0;
    wait_ms(sa.serial, 20000, &done);
    CHECK(sa.ok && done >= sa.serial && mfx_temporal, "the upscale did not run: ok %llu, done %llu of %llu", sa.ok, done, sa.serial);
    return sa.serial;
}

// Under dynamic resolution the count is of the part MetalFX is told to read:
// beside it lies what another frame left, here nothing finite. The real
// scaler, with the clean copy and with the count alone.
static void check_clean_part(void)
{
    enum { W = 256, H = 192 };
    const uint32_t in_w = 160, in_h = 112;
    void (^zero)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 4); };
    id<MTLTexture> depth = texture_of(MTLPixelFormatR32Float, W, H, 4, zero), motion = texture_of(MTLPixelFormatRG16Float, W, H, 4, zero);
    id<MTLTexture> dst = texture_of(MTLPixelFormatRGBA16Float, 512, 384, 8, ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 8); });
    id<MTLTexture> color = texture_of(MTLPixelFormatRGBA16Float, W, H, 8, ^(NSUInteger x, NSUInteger y, void *t) {
        _Float16 v = x >= in_w ? (_Float16)NAN : y >= in_h ? (_Float16)-1 : (_Float16)0.5, four[4] = { v, v, v, 1 };
        // Three in the part, in its last row and column.
        if (y == in_h - 1 && x < 2) four[x] = x ? (_Float16)INFINITY : (_Float16)-2;
        if (x == in_w - 1 && y == 0) four[2] = (_Float16)-2;
        memcpy(t, four, 8);
    });
    for (int only = 0; only < 2; only++) {
        u64 got[2];
        upscale_temporal(color, depth, motion, dst, in_w, in_h, only ? 0 : 1ull << 20);
        CHECK(mfx_odd_texels(got) == 1 && got[0] == 2 && got[1] == 1, "%s a part: %llu texels below 0 and %llu not finite, not 2 and 1",
              only ? "counting" : "cleaning", got[0], got[1]);
    }
}

// What rendered the picture of one frame: the part of the textures in use.
struct part { uint32_t w, h; };

// A picture moving 12 pixels right and 6 down a frame, rendered into a part of
// textures of `size` and shown at 256x256: the mean error of the last made
// frame against the picture halfway between, away from the edges. With
// `shown` the motion is of the size shown, as with flag 2: over the whole of
// its texture and in pixels of the picture.
static double interpolate(struct part size, const struct part *parts, int frames, int shown)
{
    upscale_flags = shown ? 8 | 2 : 8;
    const double dx = 12, dy = 6;
    id<MTLTexture> color = plain(0xff000000u), dst = plain(0);
    for (int k = 0; k < frames; k++) {
        struct part in = parts[k];
        // Outside the part: what another frame left there.
        id<MTLTexture> depth = texture_of(MTLPixelFormatR32Float, size.w, size.h, 4, ^(NSUInteger x, NSUInteger y, void *t) {
            *(float *)t = x < in.w && y < in.h ? 0.5f : 1.0f;
        });
        id<MTLTexture> motion = texture_of(MTLPixelFormatRG16Float, size.w, size.h, 4, ^(NSUInteger x, NSUInteger y, void *t) {
            int rendered = shown || (x < in.w && y < in.h);
            ((_Float16 *)t)[0] = rendered ? (_Float16)(-dx * (shown ? size.w : in.w) / 256) : (_Float16)30;
            ((_Float16 *)t)[1] = rendered ? (_Float16)(-dy * (shown ? size.h : in.h) / 256) : (_Float16)-30;
        });
        upscale(color, depth, motion, dst, in.w, in.h);
        show(texture_of(MTLPixelFormatRGBA16Float, 256, 256, 8, ^(NSUInteger x, NSUInteger y, void *t) {
            _Float16 v = (_Float16)as_shown((double)x - dx * k, (double)y - dy * k), four[4] = { v, v, v, 1 };
            memcpy(t, four, 8);
        }), 2);
    }
    id<MTLBuffer> back = [device newBufferWithLength:256 * 256 * 8 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    attach_residency(cb);
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:fg_interp_out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(256, 256, 1)
                 toBuffer:back destinationOffset:0 destinationBytesPerRow:256 * 8 destinationBytesPerImage:256 * 256 * 8];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const _Float16 *got = back.contents;
    double sum = 0;
    u64 n = 0;
    for (int y = 48; y < 208; y++)
        for (int x = 48; x < 208; x++, n++)
            sum += fabs((double)got[(y * 256 + x) * 4] - as_shown(x - dx * (frames - 1.5), y - dy * (frames - 1.5)));
    return sum / (double)n;
}

static int interpolators(void)
{
    int n = 0;
    for (int i = 0; i < MFX_FG_CACHE_CAP; i++) n += mfx_fg_cache[i].used;
    return n;
}

// Dynamic resolution with frame generation: a made frame is as good from a
// part of the textures as from textures of that size, and no interpolator is
// made for another part.
static void check_content(void)
{
    start_fg();
    if (!mfx_fg_content_ok()) { fprintf(stderr, "not run: this macOS takes no part of the input\n"); return; }
    enum { FRAMES = 6 };
    const struct part size = { 256, 192 };
    struct part exact[FRAMES], same[FRAMES], moving[FRAMES], whole[FRAMES];
    for (int k = 0; k < FRAMES; k++) {
        exact[k] = same[k] = (struct part){ 160, 112 };
        moving[k] = (struct part){ 240 - 16 * (uint32_t)k, 180 - 12 * (uint32_t)k };
        whole[k] = size;
    }
    double of_exact = interpolate(exact[0], exact, FRAMES, 0), of_whole = interpolate(size, whole, FRAMES, 0);
    int made = interpolators();
    double of_same = interpolate(size, same, FRAMES, 0), of_moving = interpolate(size, moving, FRAMES, 0);
    fprintf(stderr, "mean error: textures of the size %.4f, whole textures %.4f, a part %.4f, a changing part %.4f\n", of_exact, of_whole, of_same, of_moving);
    // Good ones are near 0.0001; with the part not told to the interpolator
    // they were 0.0005 and more.
    const double good = 0.0003;
    CHECK(of_exact < good && of_whole < good, "the interpolator itself is off");
    CHECK(of_same < good, "a part of the textures");
    CHECK(of_moving < good, "a part that changes every frame");
    CHECK(interpolators() == made, "%d interpolators became %d", made, interpolators());
    // Motion of the size shown is all in use, whatever was rendered.
    const struct part full = { 256, 256 };
    struct part half[FRAMES];
    for (int k = 0; k < FRAMES; k++) half[k] = (struct part){ 128, 128 };
    double of_shown = interpolate(full, half, FRAMES, 1);
    upscale_flags = 8;
    fprintf(stderr, "mean error with motion of the size shown %.4f\n", of_shown);
    CHECK(of_shown < good, "motion of the size shown was cut to the part rendered");
    // The largest part rendered in a frame wins, not the largest texture.
    id<MTLTexture> color = plain(0xff000000u), dst = plain(0);
    void (^zero)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 4); };
    id<MTLTexture> large_d = texture_of(MTLPixelFormatR32Float, 256, 256, 4, zero), large_m = texture_of(MTLPixelFormatRG16Float, 256, 256, 4, zero);
    id<MTLTexture> small_d = texture_of(MTLPixelFormatR32Float, 192, 192, 4, zero), small_m = texture_of(MTLPixelFormatRG16Float, 192, 192, 4, zero);
    upscale(color, small_d, small_m, dst, 192, 192);
    upscale(color, large_d, large_m, dst, 96, 96);
    CHECK(fg_snap_w == 192 && fg_snap_cw == 192 && fg_snap_ch == 192, "a small part of a large texture replaced the frame's: %lu of %lu", (unsigned long)fg_snap_cw, (unsigned long)fg_snap_w);
}

// The gap noted since the last call that is before submission or frame `serial`.
static struct gpu_gap gap_before(u64 kind, u64 serial)
{
    static struct gpu_gap got[GPU_GAPS];
    struct gaps_args a = { .out = (u64)(uintptr_t)got, .room = GPU_GAPS };
    gpu_gaps(&a);
    struct gpu_gap found = {0};
    for (u64 i = 0; i < a.n; i++) if (got[i].kind == kind && got[i].serial == serial) found = got[i];
    return found;
}

// The GPU's gap before a MetalFX command buffer is noted, with that buffer's
// own commit: before an upscale, the first of its submission here, and before
// a made frame, the first of its present.
static void check_gaps(void)
{
    setenv("MACBOX_METAL_STATS", "1", 1);
    start_fg();
    enum { LATE_US = 8000, ROUNDS = 4 };
    void (^zero)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 4); };
    void (^black)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 8); };
    id<MTLTexture> depth = texture_of(MTLPixelFormatR32Float, 128, 128, 4, zero), motion = texture_of(MTLPixelFormatRG16Float, 128, 128, 4, zero);
    id<MTLTexture> color = texture_of(MTLPixelFormatRGBA16Float, 128, 128, 8, black), dst = texture_of(MTLPixelFormatRGBA16Float, 256, 256, 8, black);
    for (int i = 0; i < 2 * ROUNDS; i++) {
        int shows = i >= ROUNDS;
        u64 serial = 0, made = fg_interp_count;
        if (shows) upscale_temporal(color, depth, motion, dst, 128, 128, 0);
        usleep(LATE_US);
        gap_before(0, 0); // only what comes now
        if (shows) serial = show(texture_of(MTLPixelFormatRGBA16Float, 256, 256, 8, black), 2).frame;
        else serial = upscale_temporal(color, depth, motion, dst, 128, 128, 0);
        u64 last = (u64)(last_commit_at * 1e9);
        usleep(LATE_US); // the handlers
        // No GPU work before the first, and no history for a made frame.
        if (i % ROUNDS < 2) continue;
        CHECK(!shows || fg_interp_count == made + 1, "no frame was made");
        struct gpu_gap g = gap_before((u64)shows, serial);
        CHECK(g.start - g.from >= LATE_US * 1000 / 2 && g.commit < last, "%s: a gap of %llu us, of a buffer committed %lld us before the last",
              shows ? "a made frame" : "an upscale", (g.start - g.from) / 1000, g.commit ? ((long long)last - (long long)g.commit) / 1000 : -1ll);
    }
}

// What keeps frame generation from making frames, each twice: the log says
// each once (counted by the script).
static void check_idle(void)
{
    start_fg();
    id<MTLTexture> color = plain(0xff000000u), dst = plain(0);
    void (^zero)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 4); };
    id<MTLTexture> (^of)(MTLPixelFormat, NSUInteger) = ^(MTLPixelFormat format, NSUInteger side) { return texture_of(format, side, side, 4, zero); };
    const MTLPixelFormat d = MTLPixelFormatR32Float, m = MTLPixelFormatRG16Float;
    id<MTLTexture> depth = of(d, 128), motion = of(m, 128);
    for (int i = 0; i < FG_IDLE_FRAMES + 10; i++) show(color, 1);
    for (int i = 0; i < 2; i++) {
        upscale(color, nil, motion, dst, 128, 128);
        upscale(color, depth, nil, dst, 128, 128);
        upscale(color, depth, of(m, 256), dst, 128, 128);
        upscale(color, of(d, 32), of(m, 32), dst, 32, 32);
        upscale(color, of(MTLPixelFormatR32Uint, 128), motion, dst, 128, 128);
        CHECK(!fg_snap_valid, "a snapshot was taken of what cannot be used");
    }
    upscale(color, depth, motion, dst, 128, 128);
    CHECK(fg_snap_valid, "no snapshot of a whole upscale");
}

// What the caller is told of marked dispatches: the time, and that the GPU
// gave up on a command buffer, which none of ours does by itself.
static void check_timed(void)
{
    static struct timed_ring ring;
    start(NULL);
    static struct rays_init_args ra;
    ra.times = (u64)(uintptr_t)&ring;
    rays_init(&ra);
    CHECK(ra.ok, "rays_init: %s", ra.err);
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void k(device uint *b [[buffer(0)]], uint i [[thread_position_in_grid]]) { b[i % 64] += 1; }\n"
        options:nil error:&e];
    u64 pipe = hand_out([device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e]);
    id<MTLBuffer> b = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    make_resident(b);
    u64 w[12] = { K_DISPATCH | 12ull << 16 | K_TIMED | 7ull << 33, pipe, hand_out(b), 0, 0, 0, 100, 2, 1, 64, 1, 1 };
    atomic_store(&ring.tag, 5);
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = 12 };
    submit(&sa);
    CHECK(sa.ok, "refused at word %llu", sa.bad);
    u64 done = 0;
    wait_ms(sa.serial, 5000, &done);
    for (int i = 0; i < 1000 && !atomic_load(&ring.written); i++) usleep(1000);
    struct timed_entry *t = &ring.entries[0];
    CHECK(atomic_load(&t->seq) == 1 && t->tag == 5 && t->number == 7 && t->groups == 200 && t->ns && t->ns < 1000000000ull,
          "seq %llu tag %llu number %llu groups %llu ns %llu", (u64)atomic_load(&t->seq), t->tag, t->number, t->groups, t->ns);
    // As if the next one had ended in an error, one of its two encoders
    // without a number.
    struct timed_cb *cb = &timed_cbs[1];
    cb->tag = 6; cb->n = 2; cb->indirects = 0;
    cb->recs[0] = (struct timed_rec){ .number = 9, .groups = 3 };
    cb->recs[1] = (struct timed_rec){ .number = -1 };
    atomic_store(&cb->busy, 1);
    timed_done(cb, 0, nil, nil);
    t = &ring.entries[1];
    CHECK(atomic_load(&t->seq) == 2 && t->tag == 6 && t->number == 9 && t->groups == 3 && t->ns == TIMED_GAVE_UP,
          "gave up: seq %llu tag %llu number %llu groups %llu ns %llu", (u64)atomic_load(&t->seq), t->tag, t->number, t->groups, t->ns);
    CHECK(atomic_load(&ring.written) == 2 && atomic_load(&ring.lost) == 1 && !atomic_load(&cb->busy), "written %llu, lost %llu",
          (u64)atomic_load(&ring.written), (u64)atomic_load(&ring.lost));
}

static int no_dispatch;
static void (*dispatch_groups)(id, SEL, MTLSize, MTLSize);
static void dispatch_groups_unless(id enc, SEL sel, MTLSize groups, MTLSize threads)
{
    if (!no_dispatch) dispatch_groups(enc, sel, groups, threads);
}

// An indirect dispatch whose clamp the GPU never ran, as after a reset in the
// middle of a submission, does nothing: the buffer its clamped records go to
// is used again and still holds the submission's before.
static void check_counts(void)
{
    start(NULL);
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void k(device atomic_uint *b [[buffer(0)]]) { atomic_fetch_add_explicit(b, 1, memory_order_relaxed); }\n"
        options:nil error:&e];
    u64 pipe = hand_out([device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e]);
    id<MTLBuffer> count = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    id<MTLBuffer> records = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    make_resident(count);
    make_resident(records);
    const uint32_t groups[6] = { 3, 1, 1, 4, 1, 1 };
    memcpy(records.contents, groups, sizeof(groups));
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    Method m = class_getInstanceMethod(object_getClass(enc), @selector(dispatchThreadgroups:threadsPerThreadgroup:));
    dispatch_groups = (void *)method_setImplementation(m, (IMP)dispatch_groups_unless);
    [enc endEncoding];
    // Two records of 12 bytes, no count buffer, one thread a group.
    u64 w[17] = { K_INDIRECT | 17ull << 16, 2, hand_out(records), 0, 12, 2, 0, 0, 64, pipe, hand_out(count), 0, 0, 0, 1, 1, 1 };
    for (int i = 0; i < 2; i++) {
        no_dispatch = i;
        struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = 17 };
        submit(&sa);
        CHECK(sa.ok, "refused at word %llu", sa.bad);
        u64 done = 0;
        wait_ms(sa.serial, 5000, &done);
        uint32_t ran = *(const uint32_t *)count.contents;
        CHECK(done >= sa.serial && ran == 7, "%s: %u groups ran in all, not 7", i ? "no clamp" : "clamped", ran);
    }
}

// A stream refused after part of it went to the GPU: that part still reads
// its own arguments, not those of the submission after it, and is done once
// the refusal is known.
static void check_refused(void)
{
    start(NULL);
    NSError *e = nil;
    // The loop is there to take time, and its result (0) to keep the argument
    // from being read before it ends.
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void k(device uint *b [[buffer(0)]], device const uint *a [[buffer(2)]]) {\n"
         "    uint x = b[0];\n"
         "    for (uint i = 0; i < a[1]; i++) x = x * 1664525u + (x >> 7);\n"
         "    b[a[0]] = a[x] + 100;\n"
         "}\n"
        options:nil error:&e];
    u64 pipe = hand_out([device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e]);
    id<MTLBuffer> out = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    make_resident(out);
    const uint32_t *got = out.contents;
    uint32_t args[2][2] = { { 1, 2000000 }, { 2, 0 } };
    u64 w[14] = { K_DISPATCH | 12ull << 16, pipe, hand_out(out), 0, (u64)(uintptr_t)args[0], sizeof(args[0]), 1, 1, 1, 1, 1, 1,
                  K_COMMIT | 1ull << 16, 0xffff | 1ull << 16 };
    struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = 14 };
    submit(&sa);
    CHECK(!sa.ok && sa.bad == 13, "not refused at word 13 (ok %llu, word %llu)", sa.ok, sa.bad);
    uint32_t at_return = got[1];
    w[4] = (u64)(uintptr_t)args[1];
    sa = (struct submit_args){ .stream = (u64)(uintptr_t)w, .words = 12 };
    submit(&sa);
    CHECK(sa.ok, "the next one refused at word %llu", sa.bad);
    u64 done = 0;
    wait_ms(sa.serial, 10000, &done);
    CHECK(done >= sa.serial && !atomic_load(&errors), "done %llu of %llu, %llu errors", done, sa.serial, (u64)atomic_load(&errors));
    CHECK(at_return == 101, "still running when the refusal was known (%u)", at_return);
    CHECK(got[1] == 101 && got[2] == 102, "the dispatches wrote %u and %u, not 101 and 102", got[1], got[2]);
}

// A command buffer that failed, as far as a report looks at one.
@interface FailedBuffer : NSObject
@property (nonatomic) NSString *label;
@property (nonatomic) NSError *error;
@end
@implementation FailedBuffer
@end

static id failed_buffer(NSInteger code)
{
    FailedBuffer *failed = [FailedBuffer new];
    failed.error = [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:nil];
    return failed;
}

// Command buffers refused after macOS took the GPU away leave room in the log
// for faults (the script counts the lines).
static void check_errors(void)
{
    start(NULL);
    for (u64 i = 0; i < 102; i++)
        report_error(failed_buffer(i % 101 ? MTLCommandBufferErrorAccessRevoked : MTLCommandBufferErrorPageFault), i);
}

// The command buffers MetalFX encodes into fail with `mfx_error`, if that is
// set, as their handlers see it.
static NSInteger mfx_error;
static int mfx_encoded;
static id<MTLCommandBuffer> mfx_last;
static char mfx_failed_key;
static void (*mfx_encode)(id, SEL, id);
static MTLCommandBufferStatus (*cb_status)(id, SEL);
static NSError *(*cb_error)(id, SEL);
static void encode_failing(id scaler, SEL sel, id cb)
{
    mfx_encoded++;
    mfx_last = cb;
    if (mfx_error)
        objc_setAssociatedObject(cb, &mfx_failed_key,
                                 [NSError errorWithDomain:MTLCommandBufferErrorDomain code:mfx_error userInfo:@{
                                     // Metal's words for a victim of another command buffer's fault.
                                     NSLocalizedDescriptionKey: mfx_error == MTLCommandBufferErrorInternal
                                         ? @"Innocent Victim (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)" : @"failed" }],
                                 OBJC_ASSOCIATION_RETAIN);
    mfx_encode(scaler, sel, cb);
}
static NSError *failed_error(id cb, SEL sel) { return objc_getAssociatedObject(cb, &mfx_failed_key) ?: cb_error(cb, sel); }
static MTLCommandBufferStatus failed_status(id cb, SEL sel)
{
    return objc_getAssociatedObject(cb, &mfx_failed_key) ? MTLCommandBufferStatusError : cb_status(cb, sel);
}

static void *replace(id object, SEL sel, void *with)
{
    return (void *)method_setImplementation(class_getInstanceMethod(object_getClass(object), sel), (IMP)with);
}

// The temporal scaler gets no more work after its second GPU error, or the
// first once macOS took the GPU away, or none if the title's own work was
// refused so before: the spatial one takes over after `want` more. It goes on
// (`want` 4, all of them) after errors that are another command buffer's.
static void check_temporal(NSInteger code, int title_first, int want)
{
    start(NULL);
    void (^zero)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 4); };
    void (^black)(NSUInteger, NSUInteger, void *) = ^(NSUInteger x, NSUInteger y, void *t) { memset(t, 0, 8); };
    id<MTLTexture> depth = texture_of(MTLPixelFormatR32Float, 128, 128, 4, zero), motion = texture_of(MTLPixelFormatRG16Float, 128, 128, 4, zero);
    id<MTLTexture> color = texture_of(MTLPixelFormatRGBA16Float, 128, 128, 8, black), dst = texture_of(MTLPixelFormatRGBA16Float, 256, 256, 8, black);
    upscale_temporal(color, depth, motion, dst, 128, 128, 0);
    if (failures) return;
    CHECK(!mfx_spatial, "the spatial scaler ran before any error");
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    mfx_encode = replace(mfx_temporal, @selector(encodeToCommandBuffer:), encode_failing);
    cb_status = replace(cb, @selector(status), failed_status);
    cb_error = replace(cb, @selector(error), failed_error);
    mfx_error = code;
    if (title_first) report_error(failed_buffer(code), 1);
    for (int i = 0; i < 4; i++) {
        upscale_temporal(color, depth, motion, dst, 128, 128, 0);
        [mfx_last waitUntilCompleted]; // its handlers too
    }
    CHECK(mfx_encoded == want && !mfx_spatial == (want == 4), "the temporal scaler ran %d times, not %d, with errors", mfx_encoded, want);
}

static NSUInteger tile_of_pass;
static id (*open_pass)(id, SEL, MTLRenderPassDescriptor *);
static id open_pass_noting_tile(id cb, SEL sel, MTLRenderPassDescriptor *d)
{
    CHECK(d.tileWidth == d.tileHeight, "a tile of %lux%lu", (unsigned long)d.tileWidth, (unsigned long)d.tileHeight);
    tile_of_pass = d.tileWidth;
    return open_pass(cb, sel, d);
}

// MACBOX_METAL_SMALL_TILES=1 gives small passes without targets, and no
// others, tiles of 16x16, and the same pixels are drawn as without it.
static void check_tiles(void)
{
    start(NULL);
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct V { float4 at [[position]]; uint shape [[flat]]; };\n"
         "vertex V v(uint i [[vertex_id]]) {\n"
         "    uint n = i * 2654435761u; n ^= n >> 15; n *= 2246822519u; n ^= n >> 13;\n"
         "    return { float4(float2(n & 0xffff, n >> 16) / 32768 - 1, 0, 1), i / 3 };\n"
         "}\n"
         "fragment void f(V in [[stage_in]], uint s [[sample_id]], device atomic_uint *b [[buffer(0)]]) {\n"
         "    uint2 p = uint2(in.at.xy);\n"
         "    atomic_fetch_add_explicit(b + p.x + 256 * p.y, (in.shape + 1) << (4 * s), memory_order_relaxed);\n"
         "}\n"
        options:nil error:&e];
    CHECK(lib, "shader: %s", e.localizedDescription.UTF8String ?: "?");
    id<MTLBuffer> marks = [device newBufferWithLength:256 * 256 * 4 options:MTLResourceStorageModeShared];
    make_resident(marks);
    u64 marks_handle = hand_out(marks);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    Method m = class_getInstanceMethod(object_getClass(cb), @selector(renderCommandEncoderWithDescriptor:));
    open_pass = (void *)method_setImplementation(m, (IMP)open_pass_noting_tile);
    static const struct { MTLPixelFormat color, depth; u64 w, h, samples, layers; int small; } passes[] = {
        { 0, 0, 40, 23, 1, 1, 1 }, { 0, 0, 256, 256, 1, 1, 1 }, { 0, 0, 40, 23, 4, 1, 1 }, { 0, 0, 40, 23, 1, 8, 1 },
        { 0, 0, 257, 23, 1, 1, 0 }, { 0, 0, 40, 257, 1, 1, 0 },
        { MTLPixelFormatRGBA8Unorm, 0, 40, 23, 1, 1, 0 }, { 0, MTLPixelFormatDepth32Float, 40, 23, 1, 1, 0 },
    };
    for (size_t n = 0; n < sizeof(passes) / sizeof(passes[0]); n++) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"v"];
        d.fragmentFunction = [lib newFunctionWithName:@"f"];
        d.rasterSampleCount = passes[n].samples;
        d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        d.colorAttachments[0].pixelFormat = passes[n].color;
        d.depthAttachmentPixelFormat = passes[n].depth;
        u64 pipe = hand_out([device newRenderPipelineStateWithDescriptor:d error:&e]), target = 0;
        CHECK(pipe, "pipeline: %s", e.localizedDescription.UTF8String ?: "?");
        if (passes[n].color || passes[n].depth) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:passes[n].color ?: passes[n].depth
                                                                                          width:passes[n].w height:passes[n].h mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModePrivate;
            id<MTLTexture> t = [device newTextureWithDescriptor:td];
            make_resident(t);
            target = hand_out(t);
        }
        NSData *drawn[2];
        for (int on = 0; on < 2; on++) {
            // Unset, the switch is off.
            small_tiles = on ? 1 : -1;
            memset(marks.contents, 0, marks.length);
            u64 w[80] = {0}, at = 0;
            u64 *o = PUT(K_PASS, 53);
            o[passes[n].depth ? 40 : 0] = target;
            o[48] = passes[n].w; o[49] = passes[n].h; o[50] = passes[n].samples; o[51] = passes[n].layers;
            PUT(K_RENDER_PIPELINE, 3)[0] = pipe;
            o = PUT(K_ARGS, 6);
            o[0] = 1; o[3] = marks_handle;
            o = PUT(K_DRAW, 6);
            o[0] = MTLPrimitiveTypeTriangle; o[2] = 3 * 14; o[3] = 1;
            PUT(K_END_PASS, 1);
            struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = at };
            submit(&sa);
            CHECK(sa.ok, "pass %zu refused at word %llu", n, sa.bad);
            u64 done = 0;
            wait_ms(sa.serial, 5000, &done);
            CHECK(done >= sa.serial && !atomic_load(&errors), "done %llu of %llu, %llu errors", done, sa.serial, (u64)atomic_load(&errors));
            CHECK(tile_of_pass == (on && passes[n].small ? 16 : 0), "pass %zu, switch %d: tiles of %lu", n, on, (unsigned long)tile_of_pass);
            drawn[on] = [NSData dataWithBytes:marks.contents length:marks.length];
        }
        CHECK([drawn[0] isEqual:drawn[1]], "pass %zu: other pixels with small tiles", n);
        CHECK(![drawn[0] isEqual:[NSMutableData dataWithLength:marks.length]], "pass %zu: nothing drawn", n);
    }
}

// `passes` render passes in a row with `draws` indirect draws each: of the
// buffer's record at `from` on, 16 bytes each.
static u64 put_indirect_passes(u64 *w, u64 at, int passes, int draws, u64 pipe, u64 records, u64 from, u64 marks)
{
    for (int p = 0; p < passes; p++) {
        u64 *o = PUT(K_PASS, 53);
        o[48] = o[49] = 16;
        PUT(K_RENDER_PIPELINE, 3)[0] = pipe;
        o = PUT(K_ARGS, 6);
        o[0] = 0; o[3] = marks;
        for (int d = 0; d < draws; d++) {
            // Commands a draw may have between it and the last.
            PUT(K_RASTER, 8);
            PUT(K_BLEND_COLOR, 3);
            PUT(K_STENCIL_REF, 3);
            o = PUT(K_INDIRECT, 17);
            o[1] = records; o[2] = from + 16 * (u64)(p * draws + d); o[3] = 16; o[4] = 1; o[7] = ~0u;
            o[8] = MTLPrimitiveTypeTriangle;
        }
        PUT(K_END_PASS, 1);
    }
    return at;
}

// One search for draws to clamp a barrier-free run of passes finds them all,
// and those behind a barrier are clamped from what was written before it. And
// what the searches cost the submitting thread, one a run or one a pass.
static void check_clamps(void)
{
    enum { PASSES = 60, DRAWS = 34, RUN = PASSES * DRAWS };
    setenv("MACBOX_METAL_STATS", "1", 1);
    start(NULL);
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "vertex void v(uint n [[base_instance]], device atomic_uint *b [[buffer(0)]]) {\n"
         "    atomic_fetch_add_explicit(b + n, 1, memory_order_relaxed);\n"
         "}\n"
         "kernel void k(device uint4 *r [[buffer(0)]], uint i [[thread_position_in_grid]]) { r[i].y = 1; }\n"
        options:nil error:&e];
    MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [lib newFunctionWithName:@"v"];
    rd.rasterizationEnabled = NO;
    u64 draw = hand_out([device newRenderPipelineStateWithDescriptor:rd error:&e]);
    CHECK(draw, "pipeline: %s", e.localizedDescription.UTF8String ?: "?");
    u64 fill = hand_out([device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&e]);
    id<MTLBuffer> records = [device newBufferWithLength:2 * RUN * 16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> marks = [device newBufferWithLength:2 * RUN * 4 options:MTLResourceStorageModeShared];
    make_resident(records);
    make_resident(marks);
    u64 r = hand_out(records), m = hand_out(marks);
    u64 *w = calloc(200000, sizeof(u64)), at = put_indirect_passes(w, 0, PASSES, DRAWS, draw, r, 0, m);
    // The second run's records ask for no instance until this has run.
    PUT(K_BARRIER, 1);
    u64 d[11] = { fill, r, 0, 0, 0, 2 * RUN / 8, 1, 1, 8, 1, 1 };
    memcpy(PUT(K_DISPATCH, 12), d, sizeof(d));
    PUT(K_BARRIER, 1);
    at = put_indirect_passes(w, at, PASSES, DRAWS, draw, r, 16 * RUN, m);
    double best[2] = { 1e9, 1e9 };
    for (int round = 0; round < 20; round++) {
        int once = round & 1;
        clamp_scan_once = once;
        for (uint32_t i = 0; i < 2 * RUN; i++) memcpy((uint32_t *)records.contents + 4 * i, (uint32_t[4]){ 3, i < RUN, 0, i }, 16);
        memset(marks.contents, 0, marks.length);
        u64 unclamped = gstats.ind_r_unclamped, t = now_ns();
        struct submit_args sa = { .stream = (u64)(uintptr_t)w, .words = at };
        submit(&sa);
        best[once] = MIN(best[once], (double)(now_ns() - t) / 1e6);
        CHECK(sa.ok, "refused at word %llu", sa.bad);
        u64 done = 0;
        wait_ms(sa.serial, 10000, &done);
        CHECK(done >= sa.serial && !atomic_load(&errors), "done %llu of %llu, %llu errors", done, sa.serial, (u64)atomic_load(&errors));
        CHECK(gstats.ind_r_unclamped == unclamped, "once %d: %llu draws had no clamped records", once, gstats.ind_r_unclamped - unclamped);
        int missing = 0;
        for (int i = 0; i < 2 * RUN; i++) missing += ((const uint32_t *)marks.contents)[i] != 3;
        CHECK(!missing, "once %d: %d of %d draws did not run as asked", once, missing, 2 * RUN);
    }
    printf("submission of two runs of %d passes with %d indirect draws: a search each pass %.2f ms, each run %.2f ms\n",
           PASSES, RUN, best[0], best[1]);
    free(w);
}

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "";
    @autoreleasepool {
        if (argc > 2) scratch = [NSString stringWithUTF8String:argv[2]];
        if (!strcmp(what, "wait")) check_wait();
        else if (!strcmp(what, "cache")) check_cache();
        else if (!strcmp(what, "pack")) check_pack();
        else if (!strcmp(what, "clean")) { check_clean(); check_clean_part(); }
        else if (!strcmp(what, "drawable")) check_drawable();
        else if (!strcmp(what, "content")) check_content();
        else if (!strcmp(what, "idle")) check_idle();
        else if (!strcmp(what, "gaps")) check_gaps();
        else if (!strcmp(what, "barrier")) check_barrier();
        else if (!strcmp(what, "timed")) check_timed();
        else if (!strcmp(what, "counts")) check_counts();
        else if (!strcmp(what, "refused")) check_refused();
        else if (!strcmp(what, "errors")) check_errors();
        else if (!strcmp(what, "temporal")) check_temporal(MTLCommandBufferErrorTimeout, 0, 2);
        else if (!strcmp(what, "revoked")) check_temporal(MTLCommandBufferErrorAccessRevoked, 0, 1);
        else if (!strcmp(what, "taken")) check_temporal(MTLCommandBufferErrorAccessRevoked, 1, 0);
        else if (!strcmp(what, "victims")) check_temporal(MTLCommandBufferErrorInternal, 0, 4);
        else if (!strcmp(what, "tiles")) check_tiles();
        else if (!strcmp(what, "clamps")) check_clamps();
        else { fprintf(stderr, "no check %s\n", what); return 2; }
    }
    return failures ? 1 : 0;
}
OBJC

# The bridge gives the temporal scaler only to a process with a signature.
codesign -f -s - "$out/checks" 2> /dev/null || { echo "test-metal-bridge: codesign failed" >&2; exit 1; }

run() {
    name=$1
    shift
    "$out/checks" "$@" > "$out/log" 2>&1 || { echo "test-metal-bridge: $name" >&2; cat "$out/log" >&2; exit 1; }
}

# Outside the repository, where the bridge keeps no cache.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
checks=${*:-wait cache pack clean drawable content idle gaps barrier timed counts refused errors temporal revoked taken victims tiles clamps}
for check in $checks; do
    case $check in
    cache) run "$check" "$check" "$scratch/cache" ;;
    errors)
        run "$check" "$check"
        for want in '2 failed: code 3' '4 failed: code 4' '1 macOS took the GPU away'; do
            [ "$(grep -c "${want#* }" "$out/log")" -eq "${want%% *}" ] || { echo "test-metal-bridge: errors: not $want" >&2; cat "$out/log" >&2; exit 1; }
        done ;;
    idle)
        run "$check" "$check"
        for why in 'run no temporal upscale' 'no depth texture' 'motion 256x256' 'only 32x32' 'cannot be read'; do
            [ "$(grep 'generation idle' "$out/log" | grep -c "$why")" -eq 1 ] || { echo "test-metal-bridge: idle: not once: $why" >&2; cat "$out/log" >&2; exit 1; }
        done
        [ "$(grep -c 'generation idle' "$out/log")" -eq 5 ] || { echo "test-metal-bridge: idle: other reasons" >&2; cat "$out/log" >&2; exit 1; } ;;
    *) run "$check" "$check" ;;
    esac
    echo "test-metal-bridge: $check ok"
done
