#include "modules/brain/Brain.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <print>
#include <random>

Brain::Brain(
    std::size_t vocabularySize,
    std::size_t embeddingDimension,
    std::size_t hiddenDimension,
    std::size_t numberOfLayers,
    std::size_t numberOfHeads
)
    : vocabularySize_(vocabularySize)
    , embeddingDimension_(embeddingDimension)
    , hiddenDimension_(hiddenDimension)
    , numberOfLayers_(numberOfLayers)
    , numberOfHeads_(numberOfHeads)
    , embedding_(vocabularySize, embeddingDimension)
    , lmHead_(embeddingDimension, vocabularySize)
{
    layers_.reserve(numberOfLayers);
    for (std::size_t i = 0; i < numberOfLayers; ++i) {
        layers_.emplace_back(embeddingDimension, hiddenDimension, numberOfHeads);
    }

    lmHead_.tieWeights(&embedding_.weights());
}

Tensor Brain::forward(const Tensor& tokens)
{
    Tensor x = embedding_.forward(tokens);
            
    for (auto& layer : layers_) {        
        x = layer.forward(x);        
    }    
    Tensor logits = lmHead_.forward(x);    
    state_ = logits;

    return logits;
}

void Brain::backward(const Tensor& gradient)
{
    Tensor grad = lmHead_.backward(gradient);

    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
        grad = it->backward(grad);
    }

    embedding_.backward(grad);

    if (lmHead_.hasTiedWeights()) {
        // lmHead_.gradients() está em [dimension x vocabularySize]; o peso
        // amarrado de verdade é o do embedding, [vocabularySize x dimension]
        // — a transposta. Somar direto, elemento a elemento, embaralharia
        // os valores, então a soma precisa transpor.
        Tensor& lmHeadGrad = lmHead_.gradients();
        Tensor* embeddingGrad = embedding_.gradients().front();

        for (std::size_t v = 0; v < vocabularySize_; ++v) {
            for (std::size_t d = 0; d < embeddingDimension_; ++d) {
                (*embeddingGrad)[v * embeddingDimension_ + d] +=
                    lmHeadGrad[d * vocabularySize_ + v];
            }
        }

        // Zera para o próximo backward() (próxima amostra do batch) não
        // somar de novo em cima do que acabamos de transferir.
        lmHeadGrad.fill(0.0f);
    }
}

std::size_t Brain::parameterCount() const noexcept
{
    std::size_t count = 0;

    count += embedding_.weights().size();

    if (!lmHead_.hasTiedWeights()) {
        count += lmHead_.weights().size();
    }

    for (const auto& layer : layers_) {
        for (auto* param : const_cast<TransformerBlock&>(layer).parameters()) {
            count += param->size();
        }
    }

    return count;
}

void Brain::setDropout(float probability) noexcept
{
    for (auto& layer : layers_) {
        layer.setDropout(probability);
    }
}

void Brain::setTrainingMode(bool training) noexcept
{
    trainingMode_ = training;
}

bool Brain::isTraining() const noexcept
{
    return trainingMode_;
}

std::size_t Brain::vocabularySize() const noexcept
{
    return vocabularySize_;
}

std::size_t Brain::embeddingDimension() const noexcept
{
    return embeddingDimension_;
}

std::size_t Brain::hiddenDimension() const noexcept
{
    return hiddenDimension_;
}

std::size_t Brain::numberOfLayers() const noexcept
{
    return numberOfLayers_;
}

std::size_t Brain::numberOfHeads() const noexcept
{
    return numberOfHeads_;
}

std::vector<Tensor*> Brain::parameters()
{
    std::vector<Tensor*> params;

    auto embParams = embedding_.parameters();
    params.insert(params.end(), embParams.begin(), embParams.end());

    for (auto& layer : layers_) {
        auto layerParams = layer.parameters();
        params.insert(params.end(), layerParams.begin(), layerParams.end());
    }

    if (!lmHead_.hasTiedWeights()) {
        params.push_back(&lmHead_.weights());
    }

    return params;
}

std::vector<Tensor*> Brain::gradients()
{
    std::vector<Tensor*> grads;

    auto embGrads = embedding_.gradients();
    grads.insert(grads.end(), embGrads.begin(), embGrads.end());

    for (auto& layer : layers_) {
        auto layerGrads = layer.gradients();
        grads.insert(grads.end(), layerGrads.begin(), layerGrads.end());
    }

    if (!lmHead_.hasTiedWeights()) {
        grads.push_back(&lmHead_.gradients());
    }

    return grads;
}

Tensor Brain::generate(
    const Tensor& input,
    std::size_t maxNewTokens,
    float temperature,
    std::size_t topK,
    float topP
)
{
    std::vector<std::size_t> tokens;
    tokens.reserve(input.size() + maxNewTokens);
    for (std::size_t i = 0; i < input.size(); ++i) {
        tokens.push_back(static_cast<std::size_t>(input[i]));
    }

    std::random_device rd;
    std::mt19937 gen(rd());

    for (std::size_t step = 0; step < maxNewTokens; ++step) {
        const std::size_t contextSize = std::min(
            tokens.size(), 
            static_cast<std::size_t>(1000)
        );
        Tensor context({contextSize});
        std::size_t start = tokens.size() - contextSize;

        for (std::size_t i = 0; i < contextSize; ++i) {
            context[i] = static_cast<float>(tokens[start + i]);
        }

        Tensor logits = forward(context);

        const std::size_t lastOffset = (contextSize - 1) * vocabularySize_;

        std::vector<float> lastLogits(vocabularySize_);
        for (std::size_t v = 0; v < vocabularySize_; ++v) {
            lastLogits[v] = logits[lastOffset + v];
        }

        if (temperature > 0.0f && temperature != 1.0f) {
            for (auto& logit : lastLogits) {
                logit /= temperature;
            }
        }

        float maxLogit = *std::max_element(lastLogits.begin(), lastLogits.end());
        float sumExp = 0.0f;
        for (auto& logit : lastLogits) {
            logit = std::exp(logit - maxLogit);
            sumExp += logit;
        }
        for (auto& logit : lastLogits) {
            logit /= sumExp;
        }

        if (topK > 0 && topK < vocabularySize_) {
            std::vector<std::pair<float, std::size_t>> indexed;
            for (std::size_t i = 0; i < vocabularySize_; ++i) {
                indexed.push_back({lastLogits[i], i});
            }
            std::partial_sort(indexed.begin(), indexed.begin() + topK, indexed.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });

            std::vector<float> filtered(vocabularySize_, 0.0f);
            for (std::size_t i = 0; i < topK; ++i) {
                filtered[indexed[i].second] = indexed[i].first;
            }
            lastLogits = std::move(filtered);
        }

        if (topP > 0.0f && topP < 1.0f) {
            std::vector<std::pair<float, std::size_t>> indexed;
            for (std::size_t i = 0; i < vocabularySize_; ++i) {
                if (lastLogits[i] > 0.0f) {
                    indexed.push_back({lastLogits[i], i});
                }
            }
            std::sort(indexed.begin(), indexed.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });

            float cumsum = 0.0f;
            std::size_t cutoff = indexed.size();
            for (std::size_t i = 0; i < indexed.size(); ++i) {
                cumsum += indexed[i].first;
                if (cumsum > topP) {
                    cutoff = i + 1;
                    break;
                }
            }

            std::vector<float> filtered(vocabularySize_, 0.0f);
            for (std::size_t i = 0; i < cutoff; ++i) {
                filtered[indexed[i].second] = indexed[i].first;
            }
            lastLogits = std::move(filtered);
        }

        sumExp = 0.0f;
        for (auto& p : lastLogits) {
            sumExp += p;
        }
        if (sumExp > 0.0f) {
            for (auto& p : lastLogits) {
                p /= sumExp;
            }
        }

        std::discrete_distribution<std::size_t> dist(lastLogits.begin(), lastLogits.end());
        std::size_t nextToken = dist(gen);
        tokens.push_back(nextToken);
    }

    Tensor output({maxNewTokens});
    std::size_t genStart = tokens.size() - maxNewTokens;
    for (std::size_t i = 0; i < maxNewTokens; ++i) {
        output[i] = static_cast<float>(tokens[genStart + i]);
    }

    return output;
}