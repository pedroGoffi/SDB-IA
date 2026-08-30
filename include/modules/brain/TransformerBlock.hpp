#pragma once

#include "backend/math/Tensor.hpp"
#include "modules/brain/CausalSelfAttention.hpp"
#include "modules/brain/FeedForward.hpp"
#include "modules/brain/LayerNorm.hpp"

#include <cstddef>
#include <optional>

class TransformerBlock {
public:
    TransformerBlock(
        std::size_t dimension,
        std::size_t hiddenDimension,
        std::size_t numberOfHeads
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

    // NOVO: Propaga a probabilidade de dropout para attention e feed-forward
    void setDropout(float probability) noexcept;

    [[nodiscard]]
    auto parameters() noexcept
        -> std::vector<Tensor*>;

    [[nodiscard]]
    auto gradients() noexcept
        -> std::vector<Tensor*>;

private:
    std::size_t dimension_;

    LayerNorm attentionNorm_;
    CausalSelfAttention attention_;

    LayerNorm feedForwardNorm_;
    FeedForward feedForward_;

    std::optional<Tensor> attentionInput_;
    std::optional<Tensor> attentionOutput_;

    std::optional<Tensor> feedForwardInput_;
    std::optional<Tensor> feedForwardOutput_;
};