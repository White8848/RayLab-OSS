#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {
constexpr uint32_t buffersCount = 16;
constexpr uint32_t firstOutput = 12;
// Bound each submission, but avoid eight CPU/GPU round trips per million rays.
constexpr uint32_t batchSize = 1u << 20;
constexpr uint32_t interactiveBatchSize = 1u << 16;
using Checkpoint = int (*)(uint32_t);
constexpr uint64_t reusableBytes = 1u << 20;  // At most 16 MiB across all slots.

struct Pipeline {
    NSString *path;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> state;
    id<MTLBuffer> buffers[buffersCount];
};

// Serialize traces to bound peak memory when multiple Python workers run.
std::mutex gpuLock;
Pipeline cached{};

NSString *prepare(const char *metallib) {
    NSString *path = metallib ? [NSString stringWithUTF8String:metallib] : nil;
    if (!path.length) return @"Missing Metal library path";
    if ([cached.path isEqualToString:path]) return nil;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) return @"No Metal device available";
    NSError *error = nil;
    id<MTLLibrary> library;
    if ([path.pathExtension isEqualToString:@"metal"]) {
        // Local builds without the optional offline Xcode Metal toolchain.
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding
                                                       error:&error];
        if (!source) return error.localizedDescription ?: @"Cannot read Metal source";
        MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
        options.languageVersion = MTLLanguageVersion3_1;
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            options.fastMathEnabled = NO;
        }
        library = [device newLibraryWithSource:source options:options error:&error];
    } else {
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    }
    if (!library) return error.localizedDescription ?: @"Cannot load Metal library";
    id<MTLFunction> function = [library newFunctionWithName:@"rl_metal_ray_v3"];
    if (!function) return @"Metal library lacks rl_metal_ray_v3";
    id<MTLComputePipelineState> state =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!state) return error.localizedDescription ?: @"Cannot create Metal pipeline";
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!queue) return @"Cannot create Metal command queue";
    cached = {path, device, queue, state, {}};
    return nil;
}

NSString *trace(void **buffers, const uint64_t *sizes, uint32_t count, uint32_t rays,
                Checkpoint checkpoint, bool &cancelled) {
    if (count != buffersCount || !buffers || !sizes || sizes[0] != 216 || !rays)
        return @"Invalid Metal dispatch arguments";
    id<MTLBuffer> data[buffersCount] = {};
    for (uint32_t i = 0; i < count; ++i) {
        if (!buffers[i] || !sizes[i] || sizes[i] % 4 || sizes[i] > cached.device.maxBufferLength)
            return [NSString stringWithFormat:@"Invalid or oversized Metal buffer %u", i];
        // gpuLock covers submission through readback. Reuse only the allocation,
        // always refreshing the contents, including zero counters and NaN paths.
        data[i] = cached.buffers[i];
        if (!data[i] || data[i].length < sizes[i]) {
            data[i] = [cached.device newBufferWithLength:sizes[i]
                                                options:MTLResourceStorageModeShared];
            if (sizes[i] <= reusableBytes) cached.buffers[i] = data[i];
        }
        if (!data[i] || !data[i].contents)
            return [NSString stringWithFormat:@"Cannot allocate Metal buffer %u", i];
        std::memcpy(data[i].contents, buffers[i], sizes[i]);
    }

    const NSUInteger width = std::min<NSUInteger>(cached.state.maxTotalThreadsPerThreadgroup, 128);
    const uint32_t limit = checkpoint ? interactiveBatchSize : batchSize;
    for (uint32_t start = 0;;) {
        // Report only completed commands. A stop at the final checkpoint also
        // discards the device buffers, leaving every caller-owned array intact.
        if (checkpoint && checkpoint(start)) {
            cancelled = true;
            return @"Metal trace cancelled";
        }
        if (start == rays) break;
        @autoreleasepool {
            const uint32_t batch = std::min(limit, rays - start);
            id<MTLCommandBuffer> commands = [cached.queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            if (!encoder) return @"Cannot create Metal command encoder";
            [encoder setComputePipelineState:cached.state];
            for (uint32_t i = 0; i < count; ++i)
                [encoder setBuffer:data[i] offset:0 atIndex:i];
            [encoder setBytes:&start length:sizeof(start) atIndex:buffersCount];
            [encoder setBytes:&batch length:sizeof(batch) atIndex:buffersCount+1];
            // The last group is padded and guarded by the shader. This also
            // works on virtual Metal devices without nonuniform threadgroups.
            [encoder dispatchThreadgroups:MTLSizeMake((batch+width-1)/width, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [encoder endEncoding];
            [commands commit];
            [commands waitUntilCompleted];
            if (commands.status != MTLCommandBufferStatusCompleted)
                return commands.error.localizedDescription ?: @"Metal dispatch did not complete";
            start += batch;
        }
    }
    // Keep the caller's arrays intact until all batches have completed.
    for (uint32_t i = firstOutput; i < count; ++i)
        std::memcpy(buffers[i], data[i].contents, sizes[i]);
    return nil;
}

template<class Action>
int execute(const char *metallib, char *msg, uint32_t len, Action action) {
    @autoreleasepool {
        @try {
            std::lock_guard<std::mutex> lock(gpuLock);
            NSString *error = prepare(metallib) ?: action();
            if (msg && len) std::snprintf(msg, len, "%s", (error ?: cached.device.name).UTF8String);
            return error ? 1 : 0;
        } @catch (NSException *exception) {
            if (msg && len) std::snprintf(msg, len, "%s", (exception.reason ?: exception.name).UTF8String);
            return 1;
        }
    }
}
} // namespace

extern "C" int rl_metal_probe(const char *metallib, char *msg, uint32_t len) {
    return execute(metallib, msg, len, []() -> NSString * { return nil; });
}

extern "C" int rl_metal_trace_v4(const char *metallib, void **buffers, const uint64_t *sizes,
                                uint32_t count, uint32_t rays, Checkpoint checkpoint,
                                char *msg, uint32_t len) {
    bool cancelled = false;
    int status = execute(metallib, msg, len, [&] {
        return trace(buffers, sizes, count, rays, checkpoint, cancelled);
    });
    return cancelled ? 2 : status;
}

extern "C" int rl_metal_trace_v3(const char *metallib, void **buffers, const uint64_t *sizes,
                                uint32_t count, uint32_t rays, char *msg, uint32_t len) {
    return rl_metal_trace_v4(metallib, buffers, sizes, count, rays, nullptr, msg, len);
}
