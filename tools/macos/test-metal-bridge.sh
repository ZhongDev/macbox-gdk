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

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "";
    @autoreleasepool {
        if (!strcmp(what, "wait")) check_wait();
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

checks=${*:-wait}
for check in $checks; do
    case $check in
    *) run "$check" "$check" ;;
    esac
    echo "test-metal-bridge: $check ok"
done
