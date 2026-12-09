#pragma once

#include "attention.hpp"

#include <string>

namespace fa {

struct BenchmarkResult {
    std::string name;
    double average_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double tflops = 0.0;
};

BenchmarkResult benchmark_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const AttentionConfig& config,
    int warmup = 5,
    int iterations = 20
);

void print_benchmark(const BenchmarkResult& result);

} // namespace fa
