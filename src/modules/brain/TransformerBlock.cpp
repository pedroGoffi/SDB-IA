#include "modules/brain/TransformerBlock.hpp"
#include "backend/Backend.hpp"
#include <print>

TransformerBlock::TransformerBlock(
    std::size_t dimension,
    std::size_t hiddenDimension,
    std::size_t numberOfHeads
)
    : dimension_(dimension)
    , attentionNorm_(dimension)
    , attention_(dimension, numberOfHeads)
    , feedForwardNorm_(dimension)
    , feedForward_(dimension, hiddenDimension)
{}

std::size_t TransformerBlock::dimension() const noexcept
{
    return dimension_;
}

void TransformerBlock::setDropout(float probability) noexcept
{
    attention_.setDropout(probability);
    feedForward_.setDropout(probability);
}

Tensor TransformerBlock::forward(const Tensor& input)
{    
    Tensor normed = attentionNorm_.forward(input);
    attentionInput_ = input;

    Tensor attnOut = attention_.forward(normed);
    Tensor afterAttention({
        input.shape()[0],
        dimension_
    });

    Backend::instance().add(
        afterAttention.data(),
        input.data(),
        attnOut.data(),
        input.size()
    );

    attentionOutput_ = afterAttention;

    Tensor normed2 =
        feedForwardNorm_.forward(afterAttention);

    feedForwardInput_ = afterAttention;

    Tensor ffOut =
        feedForward_.forward(normed2);

    Tensor output({
        input.shape()[0],
        dimension_
    });

    Backend::instance().add(
        output.data(),
        afterAttention.data(),
        ffOut.data(),
        afterAttention.size()
    );

    feedForwardOutput_ = output;

    return output;
}
Tensor TransformerBlock::backward(const Tensor& gradient)
{
    // Backprop through residual: output = afterAttention + ffOut
    // dAfterAttention = gradient + dFF
    Tensor dFF = feedForward_.backward(feedForwardNorm_.backward(gradient));

    Tensor dAfterAttention({gradient.shape()[0], dimension_});
    Backend::instance().add(
        dAfterAttention.data(),
        gradient.data(),
        dFF.data(),
        gradient.size()
    );

    // Backprop through attention residual: afterAttention = input + attnOut
    Tensor dAttn = attention_.backward(attentionNorm_.backward(dAfterAttention));

    Tensor dInput({gradient.shape()[0], dimension_});
    Backend::instance().add(
        dInput.data(),
        dAfterAttention.data(),
        dAttn.data(),
        gradient.size()
    );

    return dInput;
}

std::vector<Tensor*> TransformerBlock::parameters() noexcept
{
    auto params = attentionNorm_.parameters();
    auto attnParams = attention_.parameters();
    auto ffNormParams = feedForwardNorm_.parameters();
    auto ffParams = feedForward_.parameters();

    params.insert(params.end(), attnParams.begin(), attnParams.end());
    params.insert(params.end(), ffNormParams.begin(), ffNormParams.end());
    params.insert(params.end(), ffParams.begin(), ffParams.end());

    return params;
}

std::vector<Tensor*> TransformerBlock::gradients() noexcept
{
    auto grads = attentionNorm_.gradients();
    auto attnGrads = attention_.gradients();
    auto ffNormGrads = feedForwardNorm_.gradients();
    auto ffGrads = feedForward_.gradients();

    grads.insert(grads.end(), attnGrads.begin(), attnGrads.end());
    grads.insert(grads.end(), ffNormGrads.begin(), ffNormGrads.end());
    grads.insert(grads.end(), ffGrads.begin(), ffGrads.end());

    return grads;
}