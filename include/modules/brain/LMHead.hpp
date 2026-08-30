#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>
#include <optional>

class LMHead {
public:
    LMHead(
        std::size_t dimension,
        std::size_t vocabularySize
    );

    [[nodiscard]]
    auto dimension() const noexcept
        -> std::size_t;

    [[nodiscard]]
    auto vocabularySize() const noexcept
        -> std::size_t;

    // NOVO: Compartilha pesos com o embedding (weight tying).
    // Passa um ponteiro para os pesos do embedding. Se != nullptr,
    // os pesos desta camada são ignorados e usados os do embedding.
    void tieWeights(const Tensor* embeddingWeights) noexcept;

    [[nodiscard]]
    bool hasTiedWeights() const noexcept;

    [[nodiscard]]
    auto forward(
        const Tensor& input
    ) -> Tensor;

    [[nodiscard]]
    auto backward(
        const Tensor& gradient
    ) -> Tensor;

    [[nodiscard]]
    auto weights() noexcept
        -> Tensor&;

    [[nodiscard]]
    auto weights() const noexcept
        -> const Tensor&;

    [[nodiscard]]
    auto gradients() noexcept
        -> Tensor&;

    [[nodiscard]]
    auto gradients() const noexcept
        -> const Tensor&;

private:
    std::size_t dimension_;
    std::size_t vocabularySize_;

    Tensor weights_;
    Tensor gradients_;

    std::optional<Tensor> inputState_;

    const Tensor* tiedWeights_ = nullptr;
};