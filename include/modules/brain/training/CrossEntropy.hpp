#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>

class CrossEntropy {
public:
    CrossEntropy() = default;

    [[nodiscard]]
    float forward(
        const Tensor& logits, 
        const Tensor& targets
    );

    [[nodiscard]]
    Tensor backward(
        const Tensor& logits, 
        const Tensor& targets
    );

private:
    [[nodiscard]]
    float logSumExp(
        const float* values,
        std::size_t size
    ) const;
};
