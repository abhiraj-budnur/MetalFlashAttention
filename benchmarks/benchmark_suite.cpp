#include "benchmark.hpp"

#include <iostream>
#include <random>

using namespace fa;

static Tensor make_tensor(
    size_t b, size_t h, size_t n, size_t d,
    std::mt19937& rng
) {
    Tensor t(b,h,n,d);
    std::normal_distribution<float> dist(0.0f,0.25f);

    for (float& x : t.data)
        x = dist(rng);

    return t;
}

int main() {
    std::mt19937 rng(42);

    const size_t lengths[] = {
        128, 256, 512, 1024, 2048, 4096
    };

    const size_t dimensions[] = {
        32, 64, 96, 128
    };

    for (size_t n : lengths) {
        for (size_t d : dimensions) {
            Tensor Q = make_tensor(1,4,n,d,rng);
            Tensor K = make_tensor(1,4,n,d,rng);
            Tensor V = make_tensor(1,4,n,d,rng);

            for (Precision precision :
                 {Precision::FP32, Precision::FP16}) {

                for (bool causal : {false,true}) {
                    AttentionConfig cfg;
                    cfg.precision = precision;
                    cfg.causal = causal;

                    auto result = benchmark_attention(
                        Q,K,V,cfg,3,10
                    );

                    std::cout
                        << "N=" << n
                        << " D=" << d
                        << " causal=" << causal;

                    print_benchmark(result);
                }
            }
        }
    }
}