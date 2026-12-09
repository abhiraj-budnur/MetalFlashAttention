#pragma once

#include "tensor.hpp"

namespace fa {

struct AttentionConfig {
    bool causal = false;
    Precision precision = Precision::FP32;

    // Zero means use 1 / sqrt(head dimension).
    float scale = 0.0f;
};

Tensor flash_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const AttentionConfig& config = {}
);

} // namespace fa
