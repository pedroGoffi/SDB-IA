#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>
#include <optional>
#include <vector>

class CausalSelfAttention {
public:
    CausalSelfAttention(
        std::size_t dimension,
        std::size_t numberOfHeads
    );

    [[nodiscard]]
    auto dimension() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto numberOfHeads() const noexcept
        -> std::size_t;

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
    std::size_t numberOfHeads_;

    Tensor queryWeights_;
    Tensor keyWeights_;
    Tensor valueWeights_;
    Tensor outputWeights_;

    Tensor queryGradients_;
    Tensor keyGradients_;
    Tensor valueGradients_;
    Tensor outputGradients_;

    // Estados para backward
    std::optional<Tensor> inputState_;
    std::optional<Tensor> qState_;
    std::optional<Tensor> kState_;
    std::optional<Tensor> vState_;
    std::optional<Tensor> attentionOutputState_;
    std::vector<Tensor> scoresPerHead_;

    float dropoutProbability_ = 0.0f;
};