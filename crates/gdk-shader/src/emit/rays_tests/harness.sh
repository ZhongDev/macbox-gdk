#!/bin/sh
# Builds the program `metal.rs` runs translated compute programs with (its
# source is below) as the file named.
set -eu
source=$(mktemp -d)
trap 'rm -rf "$source"' EXIT
cat > "$source/harness.mm" <<'EOF'
// Runs translated compute programs on this Mac's GPU for `metal.rs`: Metal
// structures over given triangles, buffers and dispatches from a script, the
// converter set as `configure` in tools/macos/metal-bridge.sh sets it. Apart
// from the bridge and from Wine.
//
//   <this> <libmetalirconverter.dylib> <script> <blob>
//
// A line of the script each (numbers count from 0 in the order made; `at`
// and `len` are bytes of the blob):
//   buffer <bytes> <at> <len>                a buffer, its start from the blob
//   blas <at> <triangles>                    9 floats a triangle
//   tlas <at> <instances>                    56 bytes each: blas, mask, then
//                                            object to world, 4 columns of 3
//   address <buffer> <byte> b|s <n> <add>    an address (of a buffer, or a
//                                            top level's descriptor)
//   size <buffer> <byte> <value>             a 64-bit number
//   pipeline <container> <threads a group> [bounds]
//                                            prints the milliseconds in the
//                                            converter and in Metal, and how
//                                            many threads a group may have
//   run <pipeline> <heap> <arguments> <bytes> <groups> <times> <out> <file> [<byte> <value>]
//                                            clears `out` (but for a dword of
//                                            it), writes it to the file;
//                                            prints the GPU's times
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <algorithm>
#include <string>
#include <vector>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLResidencySet> resident;

[[noreturn]] static void stop(NSString *why)
{
    printf("STOP %s\n", why.UTF8String);
    fflush(stdout);
    _exit(2);
}

static id<MTLBuffer> memory(size_t bytes)
{
    id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared];
    if (!b) stop(@"no buffer");
    memset(b.contents, 0, b.length);
    [resident addAllocation:b];
    return b;
}

static double submit(void (^record)(id<MTLCommandBuffer>))
{
    @autoreleasepool {
        [resident commit];
        id<MTLCommandBuffer> c = [queue commandBuffer];
        record(c);
        [c commit];
        [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) stop([NSString stringWithFormat:@"a command buffer: %@", c.error]);
        return (c.GPUEndTime - c.GPUStartTime) * 1e3;
    }
}

typedef void *P;
static NSData *convert(P lib, NSData *dxil, bool bounds, NSString **why)
{
#define F(result, name, symbol, ...) \
    auto name = (result(*)(__VA_ARGS__))dlsym(lib, symbol); \
    if (!name) stop(@"the converter has no " symbol);
    F(P, create, "IRCompilerCreate")
    F(P, object, "IRObjectCreateFromDXIL", const void *, size_t, int)
    F(P, link, "IRCompilerAllocCompileAndLink", P, const char *, P, P *)
    F(int, stage, "IRObjectGetMetalIRShaderStage", P)
    F(P, binary, "IRMetalLibBinaryCreate")
    F(bool, get, "IRObjectGetMetalLibBinary", P, int, P)
    F(size_t, size, "IRMetalLibGetBytecodeSize", P)
    F(size_t, bytes, "IRMetalLibGetBytecode", P, uint8_t *)
    F(uint32_t, code, "IRErrorGetCode", P)
    F(void, flags, "IRCompilerSetCompatibilityFlags", P, uint64_t)
    F(void, family, "IRCompilerSetMinimumGPUFamily", P, int)
    int least = [device supportsFamily:(MTLGPUFamily)1010] ? 1010 : [device supportsFamily:MTLGPUFamilyApple9] ? 1009 : 1008;
    P k = create(), error = nullptr;
    flags(k, 0x696 | (bounds ? 1 : 0) | (least < 1010 ? 40 : 0));
    family(k, least);
#define SET(symbol, type, value) \
    if (auto f = (void (*)(P, type))dlsym(lib, symbol)) f(k, value);
    SET("_Z33IRCompilerSupportGloballyCoherentP10IRCompilerb", bool, true)
    SET("_Z29IRCompilerEnableFP64EmulationP10IRCompilerb", bool, true)
    SET("_Z27IRCompilerPatchFloatToUnormP10IRCompilerb", bool, true)
    SET("_Z32IRCompilerEnableGOSPayloadReadWAP10IRCompilerb", bool, true)
    SET("_Z31IRCompilerEnableShaderDetectionP10IRCompilerb", bool, true)
    P made = link(k, nullptr, object(dxil.bytes, dxil.length, 0), &error);
    P out = binary();
    if (!made || !get(made, stage(made), out)) {
        *why = [NSString stringWithFormat:@"the converter refused it (error %u)", error ? code(error) : 0];
        return nil;
    }
    NSMutableData *d = [NSMutableData dataWithLength:size(out)];
    bytes(out, (uint8_t *)d.mutableBytes);
    return d;
}

struct Instance { uint32_t blas, mask; float columns[4][3]; };

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 4) return 1;
        P converter = dlopen(argv[1], RTLD_NOW);
        if (!converter) stop(@(dlerror()));
        device = MTLCreateSystemDefaultDevice();
        if (!device.supportsRaytracing) { puts("NONE"); return 0; }
        queue = [device newCommandQueue];
        NSError *error = nil;
        resident = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        if (!resident) stop(error.description);
        [queue addResidencySet:resident];
        NSData *blob = [NSData dataWithContentsOfFile:@(argv[3])];
        const char *from = (const char *)blob.bytes;
        std::vector<id<MTLBuffer>> buffers, headers;
        NSMutableArray<id<MTLAccelerationStructure>> *bottoms = [NSMutableArray new];
        std::vector<id<MTLComputePipelineState>> pipelines;
        std::vector<size_t> threads;
        id<MTLBuffer> contributions = memory(65536 * 4);
        auto structure = [&](MTLAccelerationStructureDescriptor *d) {
            auto z = [device accelerationStructureSizesWithDescriptor:d];
            id<MTLAccelerationStructure> s = [device newAccelerationStructureWithSize:z.accelerationStructureSize];
            if (!s) stop(@"no structure");
            [resident addAllocation:s];
            id<MTLBuffer> scratch = memory(z.buildScratchBufferSize);
            submit(^(id<MTLCommandBuffer> c) {
                id<MTLAccelerationStructureCommandEncoder> e = [c accelerationStructureCommandEncoder];
                [e buildAccelerationStructure:s descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
                [e endEncoding];
            });
            [resident removeAllocation:scratch];
            return s;
        };
        NSString *script = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&error];
        for (NSString *line in [script componentsSeparatedByString:@"\n"]) @autoreleasepool {
            NSArray<NSString *> *w = [line componentsSeparatedByString:@" "];
            auto n = [&](NSUInteger i) { return (size_t)w[i].longLongValue; };
            NSString *what = w[0];
            if ([what isEqual:@"buffer"]) {
                id<MTLBuffer> b = memory(n(1));
                memcpy(b.contents, from + n(2), n(3));
                buffers.push_back(b);
            } else if ([what isEqual:@"blas"]) {
                id<MTLBuffer> v = memory(n(2) * 36);
                memcpy(v.contents, from + n(1), n(2) * 36);
                auto *g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                g.vertexBuffer = v;
                g.vertexStride = 12;
                g.vertexFormat = MTLAttributeFormatFloat3;
                g.triangleCount = n(2);
                g.opaque = NO;
                auto *d = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                d.geometryDescriptors = @[ g ];
                d.usage = MTLAccelerationStructureUsagePreferFastBuild;
                [bottoms addObject:structure(d)];
            } else if ([what isEqual:@"tlas"]) {
                auto *in = (const Instance *)(from + n(1));
                id<MTLBuffer> list = memory(n(2) * sizeof(MTLAccelerationStructureInstanceDescriptor));
                auto *out = (MTLAccelerationStructureInstanceDescriptor *)list.contents;
                for (size_t i = 0; i < n(2); i++) {
                    out[i].mask = in[i].mask;
                    out[i].accelerationStructureIndex = in[i].blas;
                    for (int c = 0; c < 4; c++)
                        out[i].transformationMatrix.columns[c] = MTLPackedFloat3Make(in[i].columns[c][0], in[i].columns[c][1], in[i].columns[c][2]);
                }
                auto *d = [MTLInstanceAccelerationStructureDescriptor descriptor];
                d.instancedAccelerationStructures = bottoms;
                d.instanceCount = n(2);
                d.instanceDescriptorBuffer = list;
                id<MTLAccelerationStructure> s = structure(d);
                id<MTLBuffer> h = memory(64);
                ((uint64_t *)h.contents)[0] = s.gpuResourceID._impl;
                ((uint64_t *)h.contents)[1] = contributions.gpuAddress;
                headers.push_back(h);
            } else if ([what isEqual:@"address"]) {
                uint64_t a = ([w[3] isEqual:@"b"] ? buffers[n(4)] : headers[n(4)]).gpuAddress + n(5);
                memcpy((char *)buffers[n(1)].contents + n(2), &a, 8);
            } else if ([what isEqual:@"size"]) {
                uint64_t x = n(3);
                memcpy((char *)buffers[n(1)].contents + n(2), &x, 8);
            } else if ([what isEqual:@"pipeline"]) {
                NSString *why = @"";
                double start = CFAbsoluteTimeGetCurrent();
                NSData *lib = convert(converter, [NSData dataWithContentsOfFile:w[1]], w.count > 3, &why);
                id<MTLComputePipelineState> p = nil;
                double mid = CFAbsoluteTimeGetCurrent();
                if (lib) {
                    dispatch_data_t data = dispatch_data_create(lib.bytes, lib.length, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                    id<MTLLibrary> l = [device newLibraryWithData:data error:&error];
                    if (!l) stop(error.description);
                    auto *d = [MTLComputePipelineDescriptor new];
                    d.computeFunction = [l newFunctionWithName:l.functionNames[0]];
                    d.maxTotalThreadsPerThreadgroup = n(2);
                    d.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                    p = [device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&error];
                    if (!p) why = error.localizedDescription;
                }
                if (!p) stop([NSString stringWithFormat:@"%@: %@", w[1], why]);
                printf("made %.1f %.1f %lu\n", (mid - start) * 1e3, (CFAbsoluteTimeGetCurrent() - mid) * 1e3, (unsigned long)p.maxTotalThreadsPerThreadgroup);
                pipelines.push_back(p);
                threads.push_back(n(2));
            } else if ([what isEqual:@"run"]) {
                id<MTLBuffer> out = buffers[n(7)];
                printf("ran");
                for (size_t k = 0; k < n(6); k++) {
                    memset(out.contents, 0, out.length);
                    if (w.count > 10) *(uint32_t *)((char *)out.contents + n(9)) = (uint32_t)n(10);
                    printf(" %.4f", submit(^(id<MTLCommandBuffer> c) {
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:pipelines[n(1)]];
                        [e setBuffer:buffers[n(2)] offset:0 atIndex:0];
                        [e setBytes:buffers[n(3)].contents length:n(4) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(n(5), 1, 1) threadsPerThreadgroup:MTLSizeMake(threads[n(1)], 1, 1)];
                        [e endEncoding];
                    }));
                }
                puts("");
                if (![[NSData dataWithBytesNoCopy:out.contents length:out.length freeWhenDone:NO] writeToFile:w[8] atomically:NO]) stop(@"no results written");
            } else if (what.length) {
                stop([@"what is " stringByAppendingString:what]);
            }
        }
        puts("DONE");
        return 0;
    }
}
EOF
exec xcrun clang++ -arch arm64 -std=c++20 -O1 -fobjc-arc -Wno-deprecated-declarations "$source/harness.mm" \
    -framework Foundation -framework Metal -framework CoreGraphics -o "$1"
