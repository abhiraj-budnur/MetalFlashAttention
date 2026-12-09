#include "attention.hpp"
#include "reference_attention.hpp"
#include "benchmark.hpp"

#include <cmath>
#include <iostream>
#include <random>

using namespace fa;

int main() {
    try {
        constexpr size_t B = 1;
        constexpr size_t H = 4;
        constexpr size_t N = 1024;
        constexpr size_t D = 64;

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f,0.25f);

        Tensor Q(B,H,N,D);
        Tensor K(B,H,N,D);
        Tensor V(B,H,N,D);

        for (auto* t : {&Q,&K,&V}) {
            for (float& x : t->data)
                x = dist(rng);
        }

        std::cout << "Metal FlashAttention\n";
        std::cout << "Sequence: " << N << '\n';
        std::cout << "Heads: " << H << '\n';
        std::cout << "Dimension: " << D << '\n';

        for (bool causal : {false,true}) {
            for (Precision precision :
                 {Precision::FP32,Precision::FP16}) {

                AttentionConfig config;
                config.causal = causal;
                config.precision = precision;

                Tensor output = flash_attention(
                    Q,K,V,config
                );

                Tensor reference = reference_attention(
                    Q,K,V,causal
                );

                float error = 0.0f;

                for (size_t i = 0; i < output.size(); ++i) {
                    error = std::max(
                        error,
                        std::abs(
                            output.data[i] -
                            reference.data[i]
                        )
                    );
                }

                std::cout
                    << "\nMode: "
                    << (causal ? "Causal" : "Non-causal")
                    << "\nPrecision: "
                    << (precision == Precision::FP16
                        ? "FP16" : "FP32")
                    << "\nMaximum error: "
                    << error << '\n';

                auto result = benchmark_attention(
                    Q,K,V,config,5,20
                );

                print_benchmark(result);
            }
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
