#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_context.hpp"

#include <stdexcept>
#include <string>

namespace fa {

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> fp32 = nil;
    id<MTLComputePipelineState> fp16 = nil;
};

MetalContext::MetalContext() : impl_(std::make_unique<Impl>()) {
    impl_->device = MTLCreateSystemDefaultDevice();

    if (!impl_->device) {
        throw std::runtime_error("Metal device unavailable");
    }

    impl_->queue = [impl_->device newCommandQueue];

    if (!impl_->queue) {
        throw std::runtime_error("Cannot create Metal command queue");
    }

    NSString* path = @FA_SHADER_PATH;
    NSError* error = nil;

    NSString* source = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&error];

    if (!source) {
        throw std::runtime_error(
            "Cannot load Metal shader source: " +
            std::string(error.localizedDescription.UTF8String)
        );
    }

    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];

    impl_->library = [impl_->device
        newLibraryWithSource:source
                     options:options
                       error:&error];

    if (!impl_->library) {
        throw std::runtime_error(
            "Metal shader compilation failed: " +
            std::string(error.localizedDescription.UTF8String)
        );
    }

    id<MTLFunction> f32 =
        [impl_->library newFunctionWithName:@"flash_attention_fp32"];

    id<MTLFunction> f16 =
        [impl_->library newFunctionWithName:@"flash_attention_fp16"];

    impl_->fp32 = [impl_->device
        newComputePipelineStateWithFunction:f32 error:&error];

    if (!impl_->fp32) {
        throw std::runtime_error("FP32 pipeline creation failed");
    }

    impl_->fp16 = [impl_->device
        newComputePipelineStateWithFunction:f16 error:&error];

    if (!impl_->fp16) {
        throw std::runtime_error("FP16 pipeline creation failed");
    }
}

MetalContext::~MetalContext() = default;

void* MetalContext::device() const {
    return (__bridge void*)impl_->device;
}

void* MetalContext::queue() const {
    return (__bridge void*)impl_->queue;
}

void* MetalContext::pipeline(const std::string& name) const {
    if (name == "fp16")
        return (__bridge void*)impl_->fp16;

    return (__bridge void*)impl_->fp32;
}

} // namespace fa
