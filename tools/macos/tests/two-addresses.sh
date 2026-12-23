#!/bin/sh
# Reports when the GPU sees, at one address, what it wrote to the same memory
# at another. Usage: tools/macos/tests/two-addresses.sh [ROUNDS]   (40 by
# default, some seconds)
#
# What it models: title memory that two Metal buffers lie over, as the Metal
# backend makes them (no copy, shared, untracked): a wrap of the whole region
# and a span over two of them. A kernel writes the range at one address, then
# another reads it at the other, with each way Metal has to order the two in
# between. Hazards are ours to order either way, so the question is only
# whether the caches, which go by address, are written back and dropped.
#
# What it does not model: a title. It runs natively, one range at a time, and
# nothing else on the queue: with more work between the two, more of the range
# has left the caches by itself. The second table has another queue at work
# that touches next to no memory, so that the GPU hardly ever comes to rest;
# the last line says for how much of the time that queue had work.
#
# What it gave on an M5 Max with macOS 27.2, in 900 rounds a column of each
# table, the other queue at work 99% of the time: every barrier, fence and
# event of Metal 3 leaves half to all of the words old (half where 4 MiB are
# read in another command buffer and the GPU has no other work), and so do
# 2.6 ms of other work. None is old once the GPU has waited for a shared event,
# whether it had other work or not (0.14 to 0.23 ms from idle, 0.05 to 0.07 ms
# beside other work, and it splits the command buffer), after a copy of 16 MiB
# (0.03 to 0.07 ms; 8 MiB left a few old in 6 of 10800 rounds), after a wait of
# the CPU, and behind Metal 4's barrier for resource aliases.
#
# How to read it: the share of words that were still the old ones, and in how
# many rounds there was any; "read before" also reads the range at the second
# address before the write, so that the old words are in the caches there. The
# time is from the GPU's start on the round to its end, median, gaps between
# command buffers included, 0 where Metal does not tell. It documents the
# hardware and never fails for what it finds: a way with 0.0 % in every
# column is one that could order two addresses.
set -eu
cd "$(dirname "$0")/../../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/macbox-two-addresses.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
xcrun clang -fobjc-arc -O2 -Wall -Wextra -Wno-unguarded-availability-new -x objective-c - \
    -framework Foundation -framework Metal -o "$tmp/two-addresses" <<'EOC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <unistd.h>

static NSString *const SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void put(device uint *to [[buffer(0)]], constant uint &round [[buffer(1)]], uint i [[thread_position_in_grid]]) { to[i] = round; }\n"
    "kernel void get(device const uint *from [[buffer(0)]], device uint *to [[buffer(1)]], uint i [[thread_position_in_grid]]) { to[i] = from[i]; }\n"
    "kernel void spin(device uint *to [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint x = i + to[i];\n"
    "    for (uint k = 0; k < 200000; k++) x = x * 1664525 + 1013904223;\n"
    "    to[i] = x;\n"
    "}\n";

enum way {
    SAME, SCOPE, RESOURCES, FENCE, STAGES, BLIT, BUFFERS, EVENT, SHARED_EVENT, SHARED_SIGNAL, SHARED_WITHIN, LONG, COPY_8, COPY_16, COPY_32, CPU,
    METAL4_DEVICE, METAL4_ALIAS, WAYS
};
static const char *const NAMES[WAYS] = {
    "one address, memoryBarrierWithScope",
    "memoryBarrierWithScope",
    "memoryBarrierWithResources, both buffers",
    "a new encoder after a fence",
    "barrierAfterQueueStages in a new encoder",
    "a blit of 16 bytes at each address, fences",
    "another command buffer",
    "another command buffer after an event",
    "another command buffer after a shared event",
    "as above, signalled but not waited for",
    "a shared event inside one command buffer",
    "longer work that touches no memory",
    "a copy of 8 MiB of other memory",
    "a copy of 16 MiB of other memory",
    "a copy of 32 MiB of other memory",
    "the CPU waits for the write",
    "Metal 4: barrier, visibility device",
    "Metal 4: barrier, visibility resource alias",
};
enum { MIB = 1 << 20, OTHER = 64 * MIB };

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> put, get, spin;
static id<MTLBuffer> one, two, out, before, other;
static id<MTL4CommandQueue> queue4;
static id<MTL4CommandAllocator> allocator4;
static id<MTLSharedEvent> done4;

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void write_range(id<MTLComputeCommandEncoder> e, id<MTLBuffer> to, uint32_t round, size_t words)
{
    [e setComputePipelineState:put];
    [e setBuffer:to offset:0 atIndex:0];
    [e setBytes:&round length:4 atIndex:1];
    [e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void read_range(id<MTLComputeCommandEncoder> e, id<MTLBuffer> from, id<MTLBuffer> to, size_t words)
{
    [e setComputePipelineState:get];
    [e setBuffer:from offset:0 atIndex:0];
    [e setBuffer:to offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void copy(id<MTLCommandBuffer> c, id<MTLFence> fence, id<MTLBuffer> from, size_t length)
{
    id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
    [b waitForFence:fence];
    if (from) {
        for (int i = 0; i < 2; i++)
            [b copyFromBuffer:i ? two : one sourceOffset:0 toBuffer:other destinationOffset:16 * (NSUInteger)i size:16];
    } else {
        [b copyFromBuffer:other sourceOffset:0 toBuffer:other destinationOffset:OTHER / 2 size:length];
    }
    [b updateFence:fence];
    [b endEncoding];
}

static void work_long(id<MTLComputeCommandEncoder> e, id<MTLBuffer> to)
{
    [e setComputePipelineState:spin];
    [e setBuffer:to offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// One round with Metal 3: the GPU's time in us.
static double round3(enum way way, uint32_t round, size_t words, int read_before)
{
    id<MTLCommandBuffer> c = [queue commandBuffer], first = nil;
    id<MTLFence> fence = [device newFence];
    id<MTLBuffer> to = way == SAME ? two : one;
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (read_before) {
        read_range(e, two, before, words);
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    write_range(e, to, round, words);
    if (way == SAME || way == SCOPE || way == LONG) {
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (way == LONG) {
            work_long(e, other);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    } else if (way == RESOURCES) {
        id<MTLResource> both[2] = { one, two };
        [e memoryBarrierWithResources:both count:2];
    } else {
        [e updateFence:fence];
        [e endEncoding];
        if (way == BLIT) copy(c, fence, one, 16);
        if (way == COPY_8) copy(c, fence, nil, 8 * MIB);
        if (way == COPY_16) copy(c, fence, nil, 16 * MIB);
        if (way == COPY_32) copy(c, fence, nil, 32 * MIB);
        id<MTLEvent> event = way == EVENT ? [device newEvent] : way >= SHARED_EVENT && way <= SHARED_WITHIN ? [device newSharedEvent] : nil;
        if (event) [c encodeSignalEvent:event value:1];
        if (way == BUFFERS || way == CPU || (event && way != SHARED_WITHIN)) {
            [c commit];
            if (way == CPU) [c waitUntilCompleted];
            first = c;
            c = [queue commandBuffer];
        }
        if (event && way != SHARED_SIGNAL) [c encodeWaitForEvent:event value:1];
        e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (way == STAGES)
            [e barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll];
        else
            [e waitForFence:fence];
    }
    read_range(e, two, out, words);
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    if (c.error) fprintf(stderr, "%s: %s\n", NAMES[way], c.error.description.UTF8String);
    return (c.GPUEndTime - (first ?: c).GPUStartTime) * 1e6;
}

static void dispatch4(id<MTL4ComputeCommandEncoder> e, id<MTLComputePipelineState> p, uint64_t zero, uint64_t one_at, size_t words)
{
    MTL4ArgumentTableDescriptor *d = [MTL4ArgumentTableDescriptor new];
    d.maxBufferBindCount = 2;
    id<MTL4ArgumentTable> t = [device newArgumentTableWithDescriptor:d error:nil];
    [t setAddress:zero atIndex:0];
    [t setAddress:one_at atIndex:1];
    [e setArgumentTable:t];
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// One round with Metal 4, whose barriers can name other addresses of the
// same memory.
static void round4(enum way way, uint32_t round, size_t words, int read_before)
{
    *(uint32_t *)other.contents = round;
    id<MTL4CommandBuffer> c = [device newCommandBuffer];
    [allocator4 reset];
    [c beginCommandBufferWithAllocator:allocator4];
    id<MTL4ComputeCommandEncoder> e = [c computeCommandEncoder];
    MTL4VisibilityOptions sees = way == METAL4_ALIAS ? MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias : MTL4VisibilityOptionDevice;
    if (read_before) {
        dispatch4(e, get, two.gpuAddress, before.gpuAddress, words);
        [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
    }
    dispatch4(e, put, one.gpuAddress, other.gpuAddress, words);
    [e barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:sees];
    dispatch4(e, get, two.gpuAddress, out.gpuAddress, words);
    [e endEncoding];
    [c endCommandBuffer];
    [queue4 commit:&c count:1];
    static uint64_t value;
    [queue4 signalEvent:done4 value:++value];
    if (![done4 waitUntilSignaledValue:value timeoutMS:10000]) fprintf(stderr, "%s: not done in 10 s\n", NAMES[way]);
}

// Keeps a queue of its own at work, on few threads, until `resting` is set.
static _Atomic int resting, spinning, ran;
// When its work began and last ended, and how long it had none between, in s.
static double began, ended, none;
static void keep_busy(id<MTLCommandQueue> q, id<MTLBuffer> to)
{
    id<MTLCommandBuffer> c = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    work_long(e, to);
    [e endEncoding];
    [c addCompletedHandler:^(id<MTLCommandBuffer> d) {
        if (!resting) keep_busy(q, to);
        @synchronized (q) {
            if (!began) began = ended = d.GPUStartTime;
            if (d.GPUStartTime > ended) none += d.GPUStartTime - ended;
            if (d.GPUEndTime > ended) ended = d.GPUEndTime;
        }
        ran++;
        spinning--;
    }];
    spinning++;
    [c commit];
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int rounds = argc > 1 ? atoi(argv[1]) : 40;
        if (rounds < 1) rounds = 1;
        NSError *error = nil;
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        id<MTLLibrary> library = [device newLibraryWithSource:SOURCE options:nil error:&error];
        put = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"put"] error:&error] : nil;
        get = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"get"] error:&error] : nil;
        size_t largest = 4 * MIB;
        uint32_t *memory = mmap(NULL, largest, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        MTLResourceOptions options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        if (memory != MAP_FAILED) {
            one = [device newBufferWithBytesNoCopy:memory length:largest options:options deallocator:nil];
            two = [device newBufferWithBytesNoCopy:memory length:largest options:options deallocator:nil];
        }
        out = [device newBufferWithLength:largest options:options];
        before = [device newBufferWithLength:largest options:options];
        other = [device newBufferWithLength:OTHER options:options];
        spin = library ? [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"spin"] error:&error] : nil;
        if (!put || !get || !spin || !one || !two || !out || !before || !other) {
            fprintf(stderr, "Metal made not all of it: %s\n", error.description.UTF8String ?: "a buffer");
            return 1;
        }
        printf("%s, macOS %s: two buffers over one memory at %#llx and %#llx, %d rounds\n", device.name.UTF8String,
               NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, (unsigned long long)one.gpuAddress, (unsigned long long)two.gpuAddress, rounds);
        int stages = 0;
        if (@available(macOS 26.0, *)) {
            stages = 1;
            MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
            id<MTLResidencySet> set = [device newResidencySetWithDescriptor:d error:nil];
            for (id<MTLBuffer> b in @[ one, two, out, before, other ]) [set addAllocation:b];
            [set commit];
            queue4 = [device newMTL4CommandQueue];
            [queue4 addResidencySet:set];
            allocator4 = [device newCommandAllocator];
            done4 = [device newSharedEvent];
        }
        static const size_t sizes[] = { 16 << 10, 256 << 10, 4 * MIB };
        double *us = calloc((size_t)rounds, sizeof(double));
        uint32_t value = 0;
        for (int busy = 0; busy < 2; busy++) {
            printf("%s\n%-46s", busy ? "\nwith another queue at work" : "", "old words (rounds with any), us");
            for (int s = 0; s < 3; s++) printf("%15zu KiB%21s", sizes[s] >> 10, "read before");
            printf("\n");
            id<MTLCommandQueue> beside = [device newCommandQueue];
            resting = 0;
            // They all write one buffer, tracked, so they run one after the
            // other: when one ends, the next is there already.
            id<MTLBuffer> its = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            for (int i = 0; busy && i < 3; i++) keep_busy(beside, its);
            for (int way = 0; way < WAYS; way++) {
                if ((way == STAGES && !stages) || (way >= METAL4_DEVICE && !(queue4 && allocator4 && done4))) {
                    printf("%-46s  not on this Mac\n", NAMES[way]);
                    continue;
                }
                printf("%-46s", NAMES[way]);
                for (int s = 0; s < 6; s++) {
                    size_t words = sizes[s / 2] / 4, old = 0;
                    int any = 0;
                    for (int r = 0; r < rounds; r++) {
                        @autoreleasepool {
                            // The GPU is done with the range: the old words,
                            // from the CPU.
                            value++;
                            for (size_t i = 0; i < words; i++) memory[i] = value - 1;
                            us[r] = 0;
                            if (way >= METAL4_DEVICE)
                                round4(way, value, words, s % 2);
                            else
                                us[r] = round3(way, value, words, s % 2);
                            const uint32_t *got = out.contents;
                            size_t missed = 0;
                            for (size_t i = 0; i < words; i++) missed += got[i] != value;
                            old += missed;
                            any += missed != 0;
                        }
                    }
                    qsort(us, (size_t)rounds, sizeof(double), by_value);
                    printf("  %5.1f%% (%3d) %5.0f", 100.0 * (double)old / ((double)words * rounds), any, us[rounds / 2]);
                }
                printf("\n");
                fflush(stdout);
            }
            resting = 1;
            while (spinning) usleep(1000);
            if (busy) printf("the other queue ran %d command buffers and was at work %.1f%% of the time\n", ran, 100 * (1 - none / (ended - began)));
        }
        free(us);
    }
    return 0;
}
EOC
"$tmp/two-addresses" "${1:-40}"
