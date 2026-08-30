#include "modules/brain/LayerNorm.hpp"
#include "backend/Backend.hpp"

LayerNorm::LayerNorm(std::size_t dimension)
    : dimension_(dimension)
    , gamma_({dimension})
    , beta_({dimension})
    , gammaGradients_({dimension})
    , betaGradients_({dimension})
{
    gamma_.fill(1.0f);
    beta_.fill(0.0f);
    gammaGradients_.fill(0.0f);
    betaGradients_.fill(0.0f);
}

std::size_t LayerNorm::dimension() const noexcept
{
    return dimension_;
}

Tensor LayerNorm::forward(const Tensor& input)
{
    const std::size_t seqLen = input.shape()[0];
    Tensor output({seqLen, dimension_});

    inputState_ = input;

    Backend::instance().layerNormForward(
        input.data(),
        output.data(),
        gamma_.data(),
        beta_.data(),
        seqLen,
        dimension_
    );

    return output;
}

Tensor LayerNorm::backward(const Tensor& gradient)
{
    const std::size_t seqLen = gradient.shape()[0];
    const Tensor& input = inputState_.value();

    Tensor gradInput({seqLen, dimension_});

    Backend::instance().layerNormBackward(
        input.data(),
        gradient.data(),
        gradInput.data(),
        gammaGradients_.data(),
        betaGradients_.data(),
        gamma_.data(),
        seqLen,
        dimension_
    );

    return gradInput;
}

std::vector<Tensor*> LayerNorm::parameters() noexcept
{
    return { &gamma_, &beta_ };
}

std::vector<Tensor*> LayerNorm::gradients() noexcept
{
    return { &gammaGradients_, &betaGradients_ };
}