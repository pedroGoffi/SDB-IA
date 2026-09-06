#pragma once

#include "backend/math/Tensor.hpp"

#include <cstddef>
#include <vector>

class AdamW {
public:
    AdamW(
        float learningRate = 0.001f,
        float beta1 = 0.9f,
        float beta2 = 0.999f,
        float epsilon = 1e-8f,
        float weightDecay = 0.01f
    );

    void step(
        const std::vector<Tensor*>& parameters,
        const std::vector<Tensor*>& gradients
    );

    void reset();

    // NOVO: Permite ajustar o learning rate em tempo de execução (LR scheduler)
    void setLearningRate(float learningRate) noexcept;

    [[nodiscard]]
    auto learningRate() const noexcept
        -> float;

    [[nodiscard]]
    auto stepCount() const noexcept
        -> std::size_t;

private:
    float learningRate_;
    float beta1_;
    float beta2_;
    float epsilon_;
    float weightDecay_;

    std::size_t stepCount_;

    std::vector<Tensor> firstMoments_;
    std::vector<Tensor> secondMoments_;
};