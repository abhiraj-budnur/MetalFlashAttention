#pragma once

#include "tensor.hpp"

namespace fa {

Tensor reference_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    bool causal,
    float scale = 0.0f
);

} // namespace fa
