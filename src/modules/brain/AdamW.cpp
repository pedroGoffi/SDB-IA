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

void AdamW::step(
    const std::vector<Tensor*>& parameters,
    const std::vector<Tensor*>& gradients
)
{
    if (parameters.size() != gradients.size()) {
        throw std::invalid_argument(
            "AdamW parameter/gradient count mismatch"
        );
    }

    if (firstMoments_.size() != parameters.size()) {
        firstMoments_.clear();
        secondMoments_.clear();

        firstMoments_.reserve(parameters.size());
        secondMoments_.reserve(parameters.size());

        for (const auto* parameter : parameters) {
            if (parameter == nullptr) {
                throw std::invalid_argument(
                    "AdamW received null parameter"
                );
            }

            firstMoments_.emplace_back(parameter->shape());
            firstMoments_.back().fill(0.0f);

            secondMoments_.emplace_back(parameter->shape());
            secondMoments_.back().fill(0.0f);
        }
    }

    ++stepCount_;

    for (std::size_t i = 0; i < parameters.size(); ++i) {
        if (parameters[i] == nullptr ||
            gradients[i] == nullptr) {

            throw std::invalid_argument(
                "AdamW received null parameter or gradient"
            );
        }

        if (parameters[i]->size() != gradients[i]->size()) {
            throw std::invalid_argument(
                "AdamW parameter/gradient size mismatch"
            );
        }

        if (parameters[i]->size() != firstMoments_[i].size()) {
            throw std::invalid_argument(
                "AdamW parameter/moment size mismatch"
            );
        }

        Backend::instance().adamwStep(
            parameters[i]->data(),
            gradients[i]->data(),
            firstMoments_[i].data(),
            secondMoments_[i].data(),
            parameters[i]->size(),
            learningRate_,
            beta1_,
            beta2_,
            epsilon_,
            weightDecay_,
            stepCount_
        );
    }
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