#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace fa {

BenchmarkResult benchmark_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const AttentionConfig& config,
    int warmup,
    int iterations
) {
    if (warmup < 0 || iterations <= 0)
        throw std::invalid_argument("Invalid iteration count");

    for (int i = 0; i < warmup; ++i)
        (void)flash_attention(Q,K,V,config);

    std::vector<double> times;
    times.reserve(iterations);

    for (int i = 0; i < iterations; ++i) {
        auto start = std::chrono::steady_clock::now();

        (void)flash_attention(Q,K,V,config);

        auto end = std::chrono::steady_clock::now();

        double ms =
            std::chrono::duration<double,std::milli>(
                end - start
            ).count();

        times.push_back(ms);
    }

    std::sort(times.begin(), times.end());

    double average =
        std::accumulate(
            times.begin(), times.end(), 0.0
        ) / times.size();

    double n = double(Q.sequence);
    double d = double(Q.dimension);
    double b = double(Q.batch);
    double h = double(Q.heads);

    double flops = 4.0 * b * h * n * n * d;

    if (config.causal)
        flops *= 0.5;

    double tflops = flops / (average * 1.0e9);

    return {
        config.precision == Precision::FP16
            ? "Metal FlashAttention FP16"
            : "Metal FlashAttention FP32",
        average,
        times.front(),
        times.back(),
        tflops
    };
}

void print_benchmark(const BenchmarkResult& r) {
    std::cout
        << "\n" << r.name
        << "\nAverage: " << r.average_ms << " ms"
        << "\nMinimum: " << r.min_ms << " ms"
        << "\nMaximum: " << r.max_ms << " ms"
        << "\nTFLOPS:  " << r.tflops
        << "\n";
}

} // namespace fa