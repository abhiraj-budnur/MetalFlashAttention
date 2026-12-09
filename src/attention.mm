#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "attention.hpp"
#include "metal_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fa {

static uint16_t float_to_half(float value) {
    __fp16 h = (__fp16)value;
    uint16_t result;
    std::memcpy(&result, &h, sizeof(result));
    return result;
}

struct AttentionParams {
    uint32_t batch;
    uint32_t heads;
    uint32_t sequence;
    uint32_t dimension;
    uint32_t causal;
    float scale;
};

Tensor flash_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const AttentionConfig& config
) {
    Q.validate();
    K.validate();
    V.validate();

    if (Q.batch != K.batch || Q.batch != V.batch ||
        Q.heads != K.heads || Q.heads != V.heads ||
        Q.sequence != K.sequence || Q.sequence != V.sequence ||
        Q.dimension != K.dimension || Q.dimension != V.dimension) {
        throw std::invalid_argument("Q/K/V shape mismatch");
    }

    if (Q.dimension > 128) {
        throw std::invalid_argument("Head dimension exceeds 128");
    }

    if (config.scale != 0.0f &&
        (!std::isfinite(config.scale) || config.scale <= 0.0f)) {
        throw std::invalid_argument("Invalid attention scale");
    }

    for (const Tensor* t : {&Q, &K, &V}) {
        for (float x : t->data) {
            if (!std::isfinite(x)) {
                throw std::invalid_argument("Non-finite input tensor");
            }
        }
    }

    static MetalContext context;

    id<MTLDevice> device =
        (__bridge id<MTLDevice>)context.device();

    id<MTLCommandQueue> queue =
        (__bridge id<MTLCommandQueue>)context.queue();

    const bool use_fp16 = config.precision == Precision::FP16;

    id<MTLComputePipelineState> pipeline =
        (__bridge id<MTLComputePipelineState>)
        context.pipeline(use_fp16 ? "fp16" : "fp32");

    std::vector<uint16_t> q16, k16, v16;

    const void* q_data = Q.data.data();
    const void* k_data = K.data.data();
    const void* v_data = V.data.data();

    size_t input_bytes = Q.size() * sizeof(float);

    if (use_fp16) {
        q16.resize(Q.size());
        k16.resize(K.size());
        v16.resize(V.size());

        for (size_t i = 0; i < Q.size(); ++i) {
            q16[i] = float_to_half(Q.data[i]);
            k16[i] = float_to_half(K.data[i]);
            v16[i] = float_to_half(V.data[i]);
        }

        q_data = q16.data();
        k_data = k16.data();
        v_data = v16.data();

        input_bytes = Q.size() * sizeof(uint16_t);
    }

    id<MTLBuffer> qb = [device
        newBufferWithBytes:q_data
                   length:input_bytes
                  options:MTLResourceStorageModeShared];

    id<MTLBuffer> kb = [device
        newBufferWithBytes:k_data
                   length:input_bytes
                  options:MTLResourceStorageModeShared];

    id<MTLBuffer> vb = [device
        newBufferWithBytes:v_data
                   length:input_bytes
                  options:MTLResourceStorageModeShared];

    id<MTLBuffer> ob = [device
        newBufferWithLength:Q.size() * sizeof(float)
                    options:MTLResourceStorageModeShared];

    if (!qb || !kb || !vb || !ob) {
        throw std::runtime_error("Metal buffer allocation failed");
    }

    AttentionParams params {
        static_cast<uint32_t>(Q.batch),
        static_cast<uint32_t>(Q.heads),
        static_cast<uint32_t>(Q.sequence),
        static_cast<uint32_t>(Q.dimension),
        config.causal ? 1u : 0u,
        config.scale == 0.0f
            ? 1.0f / std::sqrt(float(Q.dimension))
            : config.scale
    };

    id<MTLCommandBuffer> command = [queue commandBuffer];

    id<MTLComputeCommandEncoder> encoder =
        [command computeCommandEncoder];

    [encoder setComputePipelineState:pipeline];

    [encoder setBuffer:qb offset:0 atIndex:0];
    [encoder setBuffer:kb offset:0 atIndex:1];
    [encoder setBuffer:vb offset:0 atIndex:2];
    [encoder setBuffer:ob offset:0 atIndex:3];

    [encoder setBytes:&params
               length:sizeof(params)
              atIndex:4];

    const NSUInteger total = Q.batch * Q.heads * Q.sequence;

    const NSUInteger threads = 32;

    [encoder dispatchThreads:MTLSizeMake(total, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];

    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.status == MTLCommandBufferStatusError) {
        throw std::runtime_error(
            command.error.localizedDescription.UTF8String
        );
    }

    Tensor output(
        Q.batch, Q.heads, Q.sequence, Q.dimension
    );

    std::memcpy(
        output.data.data(),
        ob.contents,
        output.size() * sizeof(float)
    );

    return output;
}

} // namespace fa
