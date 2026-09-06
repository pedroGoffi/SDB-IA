#pragma once

#include "backend/math/Tensor.hpp"

#include "modules/brain/Embedding.hpp"
#include "modules/brain/TransformerBlock.hpp"
#include "modules/brain/LMHead.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

struct TrainingConfig {
    // ============================
    // MODEL
    // ============================

    static constexpr std::size_t vocabularySize     = 4'000;

    static constexpr std::size_t embeddingDimension = 128;
    static constexpr std::size_t hiddenDimension    = embeddingDimension * 4;

    static constexpr std::size_t numberOfLayers     = 100;
    static constexpr std::size_t numberOfHeads      = 8;

    static constexpr std::size_t sequenceLength     = 32;


    // ============================
    // TRAINING
    // ============================

    static constexpr std::size_t epochs             = 3;
    static constexpr std::size_t batchSize          = 32;
    static constexpr std::size_t maxSamples         = 30'000;


    // ============================
    // GENERATION
    // ============================
    static constexpr std::size_t generationLength   = 50;
    static constexpr std::size_t testInterval       = batchSize * 10;

    static constexpr float temperature              = 0.8f;
    static constexpr std::size_t topK               = 50;
    static constexpr float topP                     = 0.92f;


    // ============================
    // OPTIMIZATION
    // ============================

    float learningRate             = 1.5e-4f;
    float maxGradientNorm          = 1.0f;
};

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

    [[nodiscard]]
    std::size_t parameterCount() const noexcept;

    void setDropout(float probability) noexcept;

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