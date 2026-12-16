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

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "";
    @autoreleasepool {
        if (argc > 2) scratch = [NSString stringWithUTF8String:argv[2]];
        if (!strcmp(what, "wait")) check_wait();
        else if (!strcmp(what, "cache")) check_cache();
        else { fprintf(stderr, "no check %s\n", what); return 2; }
    }
    return failures ? 1 : 0;
}
OBJC

run() {
    name=$1
    shift
    "$out/checks" "$@" > "$out/log" 2>&1 || { echo "test-metal-bridge: $name" >&2; cat "$out/log" >&2; exit 1; }
}

# Outside the repository, where the bridge keeps no cache.
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
checks=${*:-wait cache}
for check in $checks; do
    case $check in
    cache) run "$check" "$check" "$scratch/cache" ;;
    *) run "$check" "$check" ;;
    esac
    echo "test-metal-bridge: $check ok"
done
