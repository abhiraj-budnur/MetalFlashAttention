#include "attention.hpp"
#include "reference_attention.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace fa;

int main() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const size_t lengths[] = {
        1, 7, 31, 64, 127, 256, 511
    };

    const size_t dimensions[] = {
        32, 64, 96, 128
    };

    for (size_t n : lengths) {
        for (size_t d : dimensions) {
            Tensor Q(1,2,n,d);
            Tensor K(1,2,n,d);
            Tensor V(1,2,n,d);

            for (auto* t : {&Q,&K,&V}) {
                for (float& x : t->data)
                    x = dist(rng) * 0.25f;
            }

            for (bool causal : {false,true}) {
                AttentionConfig cfg;
                cfg.causal = causal;
                cfg.precision = Precision::FP32;

                Tensor actual = flash_attention(
                    Q,K,V,cfg
                );

                Tensor expected = reference_attention(
                    Q,K,V,causal
                );

                float max_error = 0.0f;

                for (size_t i = 0; i < actual.size(); ++i) {
                    max_error = std::max(
                        max_error,
                        std::abs(
                            actual.data[i] -
                            expected.data[i]
                        )
                    );
                }

                if (!std::isfinite(max_error) ||
                    max_error > 0.001f) {
                    throw std::runtime_error(
                        "Numerical stress test failed"
                    );
                }

                std::cout
                    << "N=" << n
                    << " D=" << d
                    << " causal=" << causal
                    << " error=" << max_error
                    << '\n';
            }
        }
    }

    std::cout << "Numerical tests passed.\n";
}