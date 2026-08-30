#pragma once

#include "backend/math/Tensor.hpp"

#include "modules/brain/Embedding.hpp"
#include "modules/brain/TransformerBlock.hpp"
#include "modules/brain/LMHead.hpp"

#include <cstddef>
#include <optional>
#include <vector>

class Brain {
public:
    Brain(
        std::size_t vocabularySize,
        std::size_t embeddingDimension,
        std::size_t hiddenDimension,
        std::size_t numberOfLayers,
        std::size_t numberOfHeads
    );

    [[nodiscard]]
    Tensor forward(
        const Tensor& tokens
    );

    void backward(
        const Tensor& gradient
    );

    // NOVO: Conta o número total de parâmetros treináveis
    [[nodiscard]]
    std::size_t parameterCount() const noexcept;

    // NOVO: Ativa/desativa dropout em todas as camadas (0.0 = desligado, 0.1 = 10%)
    void setDropout(float probability) noexcept;

    // NOVO: Define modo treino (afeta dropout, layer norm stats, etc)
    void setTrainingMode(bool training) noexcept;

    [[nodiscard]]
    bool isTraining() const noexcept;

    [[nodiscard]]
    std::size_t vocabularySize() const noexcept;

    [[nodiscard]]
    std::size_t embeddingDimension() const noexcept;

    [[nodiscard]]
    std::size_t hiddenDimension() const noexcept;

    [[nodiscard]]
    std::size_t numberOfLayers() const noexcept;

    [[nodiscard]]
    std::size_t numberOfHeads() const noexcept;

    [[nodiscard]]
    std::vector<Tensor*> parameters();

    [[nodiscard]]
    std::vector<Tensor*> gradients();

    // NOVO: Geração com temperature e top-k/top-p sampling
    [[nodiscard]]
    Tensor generate(
        const Tensor& input,
        std::size_t maxNewTokens,
        float temperature = 1.0f,
        std::size_t topK = 0,
        float topP = 1.0f
    );

private:
    std::size_t vocabularySize_;
    std::size_t embeddingDimension_;
    std::size_t hiddenDimension_;
    std::size_t numberOfLayers_;
    std::size_t numberOfHeads_;

    Embedding embedding_;
    std::vector<TransformerBlock> layers_;
    LMHead lmHead_;

    std::optional<Tensor> state_;
    bool trainingMode_ = true;
};