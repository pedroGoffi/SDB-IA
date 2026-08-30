#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>
#include <optional>

class LayerNorm {
public:
    explicit LayerNorm(
        std::size_t dimension
    );

    [[nodiscard]]
    auto dimension() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto forward(
        const Tensor& input
    ) -> Tensor;

    [[nodiscard]]
    auto backward(
        const Tensor& gradient
    ) -> Tensor;

    [[nodiscard]]
    auto parameters() noexcept
        -> std::vector<Tensor*>;

    [[nodiscard]]
    auto gradients() noexcept
        -> std::vector<Tensor*>;

private:
    std::size_t dimension_;

    Tensor gamma_;
    Tensor beta_;

    Tensor gammaGradients_;
    Tensor betaGradients_;

    std::optional<Tensor> inputState_;
    std::optional<Tensor> normalizedState_;
};