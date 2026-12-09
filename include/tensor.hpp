#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace fa {

enum class Precision {
    FP32,
    FP16
};

struct Tensor {
    size_t batch = 1;
    size_t heads = 1;
    size_t sequence = 1;
    size_t dimension = 64;

    // Host-side canonical representation.
    std::vector<float> data;

    Tensor() = default;

    Tensor(size_t b, size_t h, size_t n, size_t d)
        : batch(b), heads(h), sequence(n), dimension(d),
          data(b * h * n * d, 0.0f) {}

    size_t size() const {
        return batch * heads * sequence * dimension;
    }

    size_t offset(
        size_t b, size_t h, size_t n, size_t d
    ) const {
        return ((b * heads + h) * sequence + n)
               * dimension + d;
    }

    float& at(size_t b, size_t h, size_t n, size_t d) {
        return data.at(offset(b, h, n, d));
    }

    const float& at(
        size_t b, size_t h, size_t n, size_t d
    ) const {
        return data.at(offset(b, h, n, d));
    }

    void validate() const {
        if (batch == 0 || heads == 0 ||
            sequence == 0 || dimension == 0) {
            throw std::invalid_argument("Invalid tensor shape");
        }

        if (data.size() != size()) {
            throw std::invalid_argument("Invalid tensor storage");
        }
    }
};

} // namespace fa
