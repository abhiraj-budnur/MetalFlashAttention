#include "reference_attention.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace fa {

Tensor reference_attention(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    bool causal,
    float scale
) {
    Q.validate();
    K.validate();
    V.validate();

    if (Q.batch != K.batch || Q.batch != V.batch ||
        Q.heads != K.heads || Q.heads != V.heads ||
        Q.sequence != K.sequence || Q.sequence != V.sequence ||
        Q.dimension != K.dimension || Q.dimension != V.dimension) {
        throw std::invalid_argument("Shape mismatch");
    }

    const size_t B = Q.batch;
    const size_t H = Q.heads;
    const size_t N = Q.sequence;
    const size_t D = Q.dimension;

    if (scale == 0.0f)
        scale = 1.0f / std::sqrt(float(D));

    Tensor O(B, H, N, D);

    std::vector<float> scores(N);

    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < H; ++h) {
            for (size_t i = 0; i < N; ++i) {

                const size_t count = causal ? i + 1 : N;

                float max_score = -INFINITY;

                for (size_t j = 0; j < count; ++j) {
                    float dot = 0.0f;

                    for (size_t d = 0; d < D; ++d) {
                        dot += Q.at(b,h,i,d) *
                               K.at(b,h,j,d);
                    }

                    scores[j] = dot * scale;
                    max_score = std::max(max_score, scores[j]);
                }

                float denominator = 0.0f;

                for (size_t j = 0; j < count; ++j) {
                    scores[j] = std::exp(
                        scores[j] - max_score
                    );

                    denominator += scores[j];
                }

                for (size_t d = 0; d < D; ++d) {
                    float result = 0.0f;

                    for (size_t j = 0; j < count; ++j) {
                        result += scores[j] *
                                  V.at(b,h,j,d);
                    }

                    O.at(b,h,i,d) = result / denominator;
                }
            }
        }
    }

    return O;
}

} // namespace fa