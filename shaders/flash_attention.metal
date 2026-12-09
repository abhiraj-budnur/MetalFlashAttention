#include <metal_stdlib>
using namespace metal;

struct AttentionParams {
    uint batch;
    uint heads;
    uint sequence;
    uint dimension;
    uint causal;
    float scale;
};

#define DEFINE_ATTENTION_KERNEL(NAME, TYPE)                         \
kernel void NAME(                                                   \
    device const TYPE* Q [[buffer(0)]],                              \
    device const TYPE* K [[buffer(1)]],                              \
    device const TYPE* V [[buffer(2)]],                              \
    device float* O [[buffer(3)]],                                   \
    constant AttentionParams& P [[buffer(4)]],                       \
    uint gid [[thread_position_in_grid]]) {                          \
                                                                     \
    const uint N = P.sequence;                                       \
    const uint D = P.dimension;                                      \
    const uint total = P.batch * P.heads * N;                        \
                                                                     \
    if (gid >= total || D > 128) return;                             \
                                                                     \
    const uint row = gid % N;                                        \
    const uint bh = gid / N;                                         \
    const uint base = bh * N * D + row * D;                          \
                                                                     \
    float q[128];                                                     \
    float acc[128];                                                   \
                                                                     \
    for (uint d = 0; d < D; ++d) {                                   \
        q[d] = float(Q[base + d]);                                    \
        acc[d] = 0.0f;                                                \
    }                                                                \
                                                                     \
    float m = -INFINITY;                                              \
    float l = 0.0f;                                                   \
                                                                     \
    const uint key_count = P.causal ? row + 1 : N;                    \
                                                                     \
    for (uint j = 0; j < key_count; ++j) {                            \
        const uint key_base = bh * N * D + j * D;                     \
                                                                     \
        float score = 0.0f;                                           \
                                                                     \
        for (uint d = 0; d < D; ++d) {                               \
            score = fma(q[d], float(K[key_base + d]), score);        \
        }                                                            \
                                                                     \
        score *= P.scale;                                             \
                                                                     \
        const float new_m = max(m, score);                            \
        const float alpha = exp(m - new_m);                           \
        const float p = exp(score - new_m);                           \
                                                                     \
        l = l * alpha + p;                                            \
                                                                     \
        for (uint d = 0; d < D; ++d) {                               \
            const float value = float(V[key_base + d]);               \
            acc[d] = acc[d] * alpha + p * value;                      \
        }                                                            \
                                                                     \
        m = new_m;                                                    \
    }                                                                \
                                                                     \
    for (uint d = 0; d < D; ++d) {                                   \
        O[base + d] = acc[d] / l;                                    \
    }                                                                \
}

DEFINE_ATTENTION_KERNEL(flash_attention_fp32, float)
DEFINE_ATTENTION_KERNEL(flash_attention_fp16, half)
