#include "modules/brain/AdamW.hpp"
#include "backend/Backend.hpp"

#include <cmath>

AdamW::AdamW(
    float learningRate,
    float beta1,
    float beta2,
    float epsilon,
    float weightDecay
)
    : learningRate_(learningRate)
    , beta1_(beta1)
    , beta2_(beta2)
    , epsilon_(epsilon)
    , weightDecay_(weightDecay)
    , stepCount_(0)
{}

void AdamW::step(Tensor& parameters, const Tensor& gradients)
{
    const std::size_t count = parameters.size();

    // Inicializa momentos na primeira chamada
    if (firstMoments_.empty()) {
        firstMoments_.emplace_back(parameters.shape());
        firstMoments_.back().fill(0.0f);

        secondMoments_.emplace_back(parameters.shape());
        secondMoments_.back().fill(0.0f);
    }

    Tensor& m = firstMoments_.back();
    Tensor& v = secondMoments_.back();

    ++stepCount_;

    // Delega TUDO para a GPU via Backend
    Backend::instance().adamwStep(
        parameters.data(),
        gradients.data(),
        m.data(),
        v.data(),
        count,
        learningRate_,
        beta1_,
        beta2_,
        epsilon_,
        weightDecay_,
        stepCount_
    );
}

void AdamW::reset()
{
    stepCount_ = 0;
    firstMoments_.clear();
    secondMoments_.clear();
}

void AdamW::setLearningRate(float learningRate) noexcept
{
    learningRate_ = learningRate;
}

float AdamW::learningRate() const noexcept
{
    return learningRate_;
}

std::size_t AdamW::stepCount() const noexcept
{
    return stepCount_;
}