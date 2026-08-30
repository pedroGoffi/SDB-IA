#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>

class Embedding {
public:
    Embedding(
        std::size_t vocabularySize,
        std::size_t embeddingDimension
    );

    [[nodiscard]]
    auto vocabularySize() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto embeddingDimension() const noexcept
        -> std::size_t;

    // NOVO: Configura dropout nos embeddings (aplicado durante forward no treino)
    void setDropout(float probability) noexcept;

    [[nodiscard]]
    auto forward(
        const Tensor& tokens
    ) const -> Tensor;

    void backward(
        const Tensor& gradient
    );

    [[nodiscard]]
    auto weights() noexcept
        -> Tensor&;

    [[nodiscard]]
    auto weights() const noexcept
        -> const Tensor&;

    [[nodiscard]]
    std::vector<Tensor*> parameters();

    [[nodiscard]]
    std::vector<Tensor*> gradients();

    [[nodiscard]]
    auto gradients() const noexcept
        -> const Tensor&;

private:
    std::size_t vocabularySize_;
    std::size_t embeddingDimension_;

    Tensor weights_;
    Tensor gradients_;

    float dropoutProbability_ = 0.0f;
};