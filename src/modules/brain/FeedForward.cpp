#include "modules/brain/FeedForward.hpp"
#include "backend/Backend.hpp"
#include "utils/RandomSeed.hpp"

#include <cmath>
#include <print>
#include <random>

FeedForward::FeedForward(
    std::size_t dimension,
    std::size_t hiddenDimension
)
    : dimension_(dimension)
    , hiddenDimension_(hiddenDimension)
    , inputWeights_({dimension, hiddenDimension})
    , outputWeights_({hiddenDimension, dimension})
    , inputBias_({hiddenDimension})
    , outputBias_({dimension})
    , inputWeightGradients_({dimension, hiddenDimension})
    , outputWeightGradients_({hiddenDimension, dimension})
    , inputBiasGradients_({hiddenDimension})
    , outputBiasGradients_({dimension})
{
    // Xavier initialization (CPU, uma vez)
    float inScale = std::sqrt(2.0f / static_cast<float>(dimension));
    float outScale = std::sqrt(2.0f / static_cast<float>(hiddenDimension));

    std::mt19937 gen = makeGenerator();
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (std::size_t i = 0; i < inputWeights_.size(); ++i) {
        inputWeights_[i] = dist(gen) * inScale;
    }
    for (std::size_t i = 0; i < outputWeights_.size(); ++i) {
        outputWeights_[i] = dist(gen) * outScale;
    }

    inputBias_.fill(0.0f);
    outputBias_.fill(0.0f);

    inputWeightGradients_.fill(0.0f);
    outputWeightGradients_.fill(0.0f);
    inputBiasGradients_.fill(0.0f);
    outputBiasGradients_.fill(0.0f);
}

std::size_t FeedForward::dimension() const noexcept
{
    return dimension_;
}

std::size_t FeedForward::hiddenDimension() const noexcept
{
    return hiddenDimension_;
}

void FeedForward::setDropout(float probability) noexcept
{
    dropoutProbability_ = probability;
}

Tensor FeedForward::forward(const Tensor& input)
{
    const std::size_t seqLen = input.shape()[0];
    Backend& gpu = Backend::instance();

    // 1. hidden = input @ inputWeights + inputBias
    Tensor hidden({seqLen, hiddenDimension_});
    gpu.matmulBias(
        input.data(),
        inputWeights_.data(),
        inputBias_.data(),
        hidden.data(),
        seqLen, hiddenDimension_, dimension_
    );

    // 2. hidden = GELU(hidden)
    gpu.gelu(hidden.data(), hidden.size());

    inputState_ = input;
    hiddenState_ = hidden;

    // 3. Dropout on hidden
    if (dropoutProbability_ > 0.0f && dropoutProbability_ < 1.0f) {
        static thread_local unsigned int seed = 0;
        gpu.dropout(hidden.data(), hidden.size(), dropoutProbability_, seed++);
    }

    // 4. output = hidden @ outputWeights + outputBias
    Tensor output({seqLen, dimension_});
    gpu.matmulBias(
        hidden.data(),
        outputWeights_.data(),
        outputBias_.data(),
        output.data(),
        seqLen, dimension_, hiddenDimension_
    );

    return output;
}

Tensor FeedForward::backward(const Tensor& gradient)
{
    const std::size_t seqLen = gradient.shape()[0];

    // NUNCA (cl_mem)tensor.data(): data() e um float* de host, cl_mem e um
    // handle opaco do driver OpenCL. Reinterpretar um como o outro e undefined
    // behavior (segfault na certa assim que o CLBlast tentar usar o "buffer").
    // O caminho correto: ensureDevice() para garantir um buffer real de
    // device, upload() para sincronizar os dados atuais do host nele, usar
    // deviceData() nas chamadas de GPU, e download() para trazer o resultado
    // de volta ao host sempre que o codigo seguinte ler via .data()/operator[].
    //
    // Importante aqui: o backward intercala GEMMs (GPU) com operacoes em
    // host (soma dos bias, GELU derivative, elementwise mul), entao o dado
    // "correto" de cada tensor muda de dono (host <-> device) varias vezes.
    // Por isso re-sincronizamos (upload/download) antes/depois de cada GEMM,
    // mesmo que pareca redundante.

    Tensor& input = const_cast<Tensor&>(inputState_.value());
    Tensor& hidden = const_cast<Tensor&>(hiddenState_.value());
    Tensor& gradientRef = const_cast<Tensor&>(gradient);

    Backend& gpu = Backend::instance();

    // ------------------------------------------------------------
    // 1. dOutputWeights = hidden^T @ dOutput  [hiddenDim x dim]
    //    GEMM: A=hidden[seqLen x hiddenDim], B=gradient[seqLen x dim]
    //    C = A^T @ B  -> transA=true  (beta=1 -> acumula)
    // ------------------------------------------------------------
    gpu.ensureDevice(hidden);
    gpu.ensureDevice(gradientRef);
    gpu.ensureDevice(outputWeightGradients_);

    gpu.upload(hidden);
    gpu.upload(gradientRef);
    gpu.upload(outputWeightGradients_); // preserva o acumulado atual antes do beta=1

    gpu.gemm(
        hidden.deviceData(),
        gradientRef.deviceData(),
        outputWeightGradients_.deviceData(),
        hiddenDimension_, dimension_, seqLen,
        1.0f, 1.0f,  // accumulate
        true, false
    );

    gpu.download(outputWeightGradients_); // AdamW le isso via .data() (host)

    // 2. dOutputBias = sum(gradient, axis=0)  -- puramente host, nao mexe
    //    nos buffers de device, pode rodar em qualquer ordem em relacao ao GEMM.
    for (std::size_t d = 0; d < dimension_; ++d) {
        float sum = 0.0f;
        for (std::size_t s = 0; s < seqLen; ++s) {
            sum += gradientRef[s * dimension_ + d];
        }
        outputBiasGradients_[d] += sum;
    }

    // ------------------------------------------------------------
    // 3. dHidden = gradient @ outputWeights^T  [seqLen x hiddenDim]
    // ------------------------------------------------------------
    Tensor dHidden({seqLen, hiddenDimension_});
    gpu.ensureDevice(dHidden);
    gpu.ensureDevice(outputWeights_);
    gpu.upload(outputWeights_);
    // gradientRef.deviceData() ja esta atualizado (upload feito no passo 1
    // e o host nao mudou desde entao).

    gpu.gemm(
        gradientRef.deviceData(), outputWeights_.deviceData(), dHidden.deviceData(),
        seqLen, hiddenDimension_, dimension_,
        1.0f, 0.0f,
        false, true
    );

    // dHidden precisa estar correto no HOST antes dos passos 4 (que usam os
    // overloads float* de gelu/elementwiseMul, os quais partem do host).
    gpu.download(dHidden);

    // ------------------------------------------------------------
    // 4. Backprop through GELU: dHidden *= gelu'(hidden)
    //    Copiamos hidden para um temp, aplicamos gelu_derivative, depois mul
    // ------------------------------------------------------------
    Tensor geluDeriv = hidden;
    gpu.geluDerivative(geluDeriv.data(), geluDeriv.size());
    gpu.elementwiseMul(dHidden.data(), dHidden.data(), geluDeriv.data(), dHidden.size());

    // ------------------------------------------------------------
    // 5. dInputWeights = input^T @ dHidden  [dim x hiddenDim]
    // ------------------------------------------------------------
    gpu.ensureDevice(input);
    gpu.ensureDevice(inputWeightGradients_);

    gpu.upload(input);
    gpu.upload(dHidden); // passo 4 mudou dHidden no host - o buffer de device dele esta desatualizado
    gpu.upload(inputWeightGradients_); // preserva o acumulado atual antes do beta=1

    gpu.gemm(
        input.deviceData(), dHidden.deviceData(), inputWeightGradients_.deviceData(),
        dimension_, hiddenDimension_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    gpu.download(inputWeightGradients_); // AdamW le isso via .data() (host)

    // 6. dInputBias = sum(dHidden, axis=0) -- host, usa o dHidden atualizado no passo 4
    for (std::size_t h = 0; h < hiddenDimension_; ++h) {
        float sum = 0.0f;
        for (std::size_t s = 0; s < seqLen; ++s) {
            sum += dHidden[s * hiddenDimension_ + h];
        }
        inputBiasGradients_[h] += sum;
    }

    // ------------------------------------------------------------
    // 7. dInput = dHidden @ inputWeights^T  [seqLen x dim]
    // ------------------------------------------------------------
    Tensor dInput({seqLen, dimension_});
    gpu.ensureDevice(dInput);
    gpu.ensureDevice(inputWeights_);
    gpu.upload(inputWeights_);
    // dHidden.deviceData() ja esta atualizado pelo upload feito no passo 5.

    gpu.gemm(
        dHidden.deviceData(), inputWeights_.deviceData(), dInput.deviceData(),
        seqLen, dimension_, hiddenDimension_,
        1.0f, 0.0f,
        false, true
    );

    gpu.download(dInput); // TransformerBlock soma isso via Backend::add(float*...) (host)

    return dInput;
}

std::vector<Tensor*> FeedForward::parameters() noexcept
{
    return { &inputWeights_, &outputWeights_, &inputBias_, &outputBias_ };
}

std::vector<Tensor*> FeedForward::gradients() noexcept
{
    return { &inputWeightGradients_, &outputWeightGradients_, &inputBiasGradients_, &outputBiasGradients_ };
}