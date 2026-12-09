#include "attention.hpp"
#include "reference_attention.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace fa;

static Tensor random_tensor(
    size_t b, size_t h, size_t n, size_t d
) {
    Tensor t(b,h,n,d);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    for (auto& x : t.data)
        x = dist(rng);

    return t;
}

static float max_error(
    const Tensor& a,
    const Tensor& b
) {
    float error = 0.0f;

    for (size_t i = 0; i < a.size(); ++i) {
        error = std::max(
            error,
            std::abs(a.data[i] - b.data[i])
        );
    }

    return error;
}

int main() {
    try {
        constexpr size_t B = 1;
        constexpr size_t H = 4;
        constexpr size_t N = 128;
        constexpr size_t D = 64;

        Tensor Q = random_tensor(B,H,N,D);
        Tensor K = random_tensor(B,H,N,D);
        Tensor V = random_tensor(B,H,N,D);

        for (bool causal : {false, true}) {
            Tensor ref = reference_attention(
                Q,K,V,causal
            );

            for (Precision precision :
                 {Precision::FP32, Precision::FP16}) {

                AttentionConfig cfg;
                cfg.causal = causal;
                cfg.precision = precision;

                Tensor output = flash_attention(
                    Q,K,V,cfg
                );

                const float error = max_error(
                    output, ref
                );

                const float tolerance =
                    precision == Precision::FP16
                    ? 0.015f : 0.0005f;

                std::cout
                    << "causal=" << causal
                    << " precision="
                    << (precision == Precision::FP16
                        ? "FP16" : "FP32")
                    << " max_error=" << error
                    << '\n';

                if (!std::isfinite(error) ||
                    error > tolerance) {
                    throw std::runtime_error(
                        "Numerical correctness test failed"
                    );
                }
            }
        }

        std::cout << "All correctness tests passed.\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "TEST FAILURE: "
                  << e.what() << '\n';
        return 1;
    }
}