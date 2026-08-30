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

    const Tensor& W = (tiedWeights_ != nullptr) ? *tiedWeights_ : weights_;

    Backend& gpu = Backend::instance();

    // NUNCA faca (cl_mem)tensor.data() - data() retorna um float* de
    // host (ponteiro para o std::vector interno), e cl_mem e um handle
    // opaco do driver OpenCL. Reinterpretar um como o outro e undefined
    // behavior e derruba o processo assim que o CLBlast tenta usar o
    // "buffer". O caminho correto e: garantir um buffer real de device
    // (ensureDevice), sincronizar os dados atuais do host para ele
    // (upload) e so entao usar deviceData() nas chamadas de GPU.
    Tensor& inputRef = const_cast<Tensor&>(input);
    Tensor& weightsRef = const_cast<Tensor&>(W);

    gpu.ensureDevice(inputRef);
    gpu.ensureDevice(weightsRef);
    gpu.ensureDevice(output);

    gpu.upload(inputRef);
    gpu.upload(weightsRef);

    // output = input @ W
    // input: [seqLen x dim], W: [dim x vocab]
    gpu.gemm(
        inputRef.deviceData(), weightsRef.deviceData(), output.deviceData(),
        seqLen, vocabularySize_, dimension_
    );

    // CrossEntropy e o restante do pipeline leem o resultado via
    // output.data() (lado do host), entao precisamos trazer de volta.
    gpu.download(output);

    inputState_ = input;
    return output;
}

Tensor LMHead::backward(const Tensor& gradient)
{
    const std::size_t seqLen = gradient.shape()[0];
    const Tensor& input = inputState_.value();
    const Tensor& W = (tiedWeights_ != nullptr) ? *tiedWeights_ : weights_;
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

    // dW = input^T @ gradient  [dim x vocab]  (beta = 1.0 -> acumula)
    // Como e um acumulo (C = alpha*A^T@B + beta*C), o buffer de device
    // de gradients_ precisa refletir o valor atual do host ANTES do
    // GEMM, senao acumulamos em cima de lixo do device.
    gpu.upload(gradients_);

    gpu.gemm(
        inputRef.deviceData(), gradientRef.deviceData(), gradients_.deviceData(),
        dimension_, vocabularySize_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    // AdamW le/atualiza os gradientes via gradients_.data() (host),
    // entao o resultado do acumulo precisa voltar para o host.
    gpu.download(gradients_);

    // dInput = gradient @ W^T  [seqLen x dim]
    Tensor dInput({seqLen, dimension_});
    gpu.ensureDevice(dInput);

    gpu.gemm(
        gradientRef.deviceData(), weightsRef.deviceData(), dInput.deviceData(),
        seqLen, dimension_, vocabularySize_,
        1.0f, 0.0f,
        false, true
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