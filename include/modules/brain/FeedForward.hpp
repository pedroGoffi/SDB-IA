#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>
#include <optional>
#include <vector>

class FeedForward {
public:
    FeedForward(
        std::size_t dimension,
        std::size_t hiddenDimension
    );

    [[nodiscard]]
    auto dimension() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto hiddenDimension() const noexcept
        -> std::size_t;

    // NOVO: Configura dropout na camada feed-forward (aplicado após ativação)
    void setDropout(float probability) noexcept;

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
    std::size_t hiddenDimension_;

    Tensor inputWeights_;
    Tensor outputWeights_;

    Tensor inputBias_;
    Tensor outputBias_;

    Tensor inputWeightGradients_;
    Tensor outputWeightGradients_;

    Tensor inputBiasGradients_;
    Tensor outputBiasGradients_;

    std::optional<Tensor> inputState_;
    std::optional<Tensor> hiddenState_;

    float dropoutProbability_ = 0.0f;
};