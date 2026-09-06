#include "modules/brain/LMHead.hpp"
#include "backend/Backend.hpp"

#include <cmath>
#include <random>

LMHead::LMHead(
    std::size_t dimension,
    std::size_t vocabularySize
)
    : dimension_(dimension)
    , vocabularySize_(vocabularySize)
    , weights_({dimension, vocabularySize})
    , gradients_({dimension, vocabularySize})
{
    const float scale = std::sqrt(2.0f / static_cast<float>(dimension + vocabularySize));
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, scale);

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] = dist(gen);
    }

    gradients_.fill(0.0f);
}

std::size_t LMHead::dimension() const noexcept
{
    return dimension_;
}

std::size_t LMHead::vocabularySize() const noexcept
{
    return vocabularySize_;
}

void LMHead::tieWeights(const Tensor* embeddingWeights) noexcept
{
    tiedWeights_ = embeddingWeights;
}

bool LMHead::hasTiedWeights() const noexcept
{
    return tiedWeights_ != nullptr;
}

Tensor LMHead::forward(const Tensor& input)
{
    const std::size_t seqLen = input.shape()[0];
    Tensor output({seqLen, vocabularySize_});

    const bool tied = (tiedWeights_ != nullptr);
    const Tensor& W = tied ? *tiedWeights_ : weights_;

    Backend& gpu = Backend::instance();

    Tensor& inputRef = const_cast<Tensor&>(input);
    Tensor& weightsRef = const_cast<Tensor&>(W);

    gpu.ensureDevice(inputRef);
    gpu.ensureDevice(weightsRef);
    gpu.ensureDevice(output);

    gpu.upload(inputRef);
    gpu.upload(weightsRef);

    // Pesos amarrados vêm no layout do Embedding [vocab x dim]; pesos
    // próprios do LMHead vêm em [dim x vocab]. transB escolhe a
    // interpretação certa para cada caso.
    gpu.gemm(
        inputRef.deviceData(), weightsRef.deviceData(), output.deviceData(),
        seqLen, vocabularySize_, dimension_,
        1.0f, 0.0f,
        false, tied
    );

    gpu.download(output);

    inputState_ = input;
    return output;
}

Tensor LMHead::backward(const Tensor& gradient)
{
    const std::size_t seqLen = gradient.shape()[0];
    const Tensor& input = inputState_.value();
    const bool tied = (tiedWeights_ != nullptr);
    const Tensor& W = tied ? *tiedWeights_ : weights_;
    Backend& gpu = Backend::instance();

    Tensor& inputRef = const_cast<Tensor&>(input);
    Tensor& gradientRef = const_cast<Tensor&>(gradient);
    Tensor& weightsRef = const_cast<Tensor&>(W);

    gpu.ensureDevice(inputRef);
    gpu.ensureDevice(gradientRef);
    gpu.ensureDevice(weightsRef);
    gpu.ensureDevice(gradients_);

    gpu.upload(inputRef);
    gpu.upload(gradientRef);
    gpu.upload(weightsRef);
    gpu.upload(gradients_);

    // gradients_ fica sempre no layout próprio do LMHead [dim x vocab],
    // amarrado ou não — Brain::backward() transpõe e soma no embedding
    // depois, quando amarrado.
    gpu.gemm(
        inputRef.deviceData(), gradientRef.deviceData(), gradients_.deviceData(),
        dimension_, vocabularySize_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    gpu.download(gradients_);

    // dInput = gradient @ W^T. O buffer amarrado já está em [vocab x dim]
    // (exatamente a forma [K x N] que este GEMM precisa) — não pode ser
    // tratado como transposto. O buffer próprio [dim x vocab] precisa.
    Tensor dInput({seqLen, dimension_});
    gpu.ensureDevice(dInput);

    gpu.gemm(
        gradientRef.deviceData(), weightsRef.deviceData(), dInput.deviceData(),
        seqLen, dimension_, vocabularySize_,
        1.0f, 0.0f,
        false, !tied
    );

    gpu.download(dInput);

    return dInput;
}

Tensor& LMHead::weights() noexcept
{
    return weights_;
}

const Tensor& LMHead::weights() const noexcept
{
    return weights_;
}

Tensor& LMHead::gradients() noexcept
{
    return gradients_;
}

const Tensor& LMHead::gradients() const noexcept
{
    return gradients_;
}