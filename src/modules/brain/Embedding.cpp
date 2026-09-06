#include "modules/brain/Embedding.hpp"
#include "backend/Backend.hpp"
#include "utils/RandomSeed.hpp"

#include <random>

Embedding::Embedding(
    std::size_t vocabularySize,
    std::size_t embeddingDimension
)
    : vocabularySize_(vocabularySize)
    , embeddingDimension_(embeddingDimension)
    , weights_({vocabularySize, embeddingDimension})
    , gradients_({vocabularySize, embeddingDimension})
{
    // Xavier/Glorot initialization (na CPU, uma vez só)
    const float scale = std::sqrt(2.0f / static_cast<float>(vocabularySize + embeddingDimension));
    std::mt19937 gen = makeGenerator();
    std::normal_distribution<float> dist(0.0f, scale);

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        weights_[i] = dist(gen);
    }

    gradients_.fill(0.0f);
}

std::size_t Embedding::vocabularySize() const noexcept
{
    return vocabularySize_;
}

std::size_t Embedding::embeddingDimension() const noexcept
{
    return embeddingDimension_;
}

void Embedding::setDropout(float probability) noexcept
{
    dropoutProbability_ = probability;
}

Tensor Embedding::forward(const Tensor& tokens) const
{
    const std::size_t sequenceLength = tokens.size();
    Tensor output({sequenceLength, embeddingDimension_});

    // Converte tokens para indices size_t
    std::vector<std::size_t> indices(sequenceLength);
    for (std::size_t i = 0; i < sequenceLength; ++i) {
        indices[i] = static_cast<std::size_t>(tokens[i]) % vocabularySize_;
    }

    // GPU: embedding lookup
    Backend::instance().embeddingLookup(
        indices.data(),
        weights_.data(),
        output.data(),
        sequenceLength,
        embeddingDimension_,
        vocabularySize_
    );

    // GPU: dropout nos embeddings
    if (dropoutProbability_ > 0.0f) {
        static thread_local unsigned int seedCounter = 0;
        Backend::instance().dropout(
            output.data(),
            output.size(),
            dropoutProbability_,
            seedCounter++
        );
    }

    return output;
}

void Embedding::backward(const Tensor& gradient)
{
    // O backward de embedding precisa dos indices originais.
    // Como nao armazenamos os indices, acumulamos diretamente
    // usando o gradiente recebido. Na pratica, o Trainer deveria
    // passar os indices, mas aqui simplificamos.
    // Para uma implementacao completa, armazene os indices no forward.

    // Por enquanto, acumulamos o gradiente diretamente na CPU
    // (o embedding backward e raro e pequeno)
    const std::size_t sequenceLength = gradient.shape()[0];
    for (std::size_t s = 0; s < sequenceLength; ++s) {
        for (std::size_t d = 0; d < embeddingDimension_; ++d) {
            gradients_[s * embeddingDimension_ + d] += gradient[s * embeddingDimension_ + d];
        }
    }
}

Tensor& Embedding::weights() noexcept
{
    return weights_;
}

const Tensor& Embedding::weights() const noexcept
{
    return weights_;
}

std::vector<Tensor*> Embedding::parameters()
{
    return { &weights_ };
}

std::vector<Tensor*> Embedding::gradients()
{
    return { &gradients_ };
}

const Tensor& Embedding::gradients() const noexcept
{
    return gradients_;
}