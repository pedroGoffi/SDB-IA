#include "modules/brain/training/Trainer.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

Trainer::Trainer(
    Brain& brain,
    TrainingDataset& dataset,
    CrossEntropy& lossFunction,
    AdamW& optimizer,
    Tokenizer& tokenizer,
    const TrainingConfig& config
)
    : brain_(brain)
    , dataset_(dataset)
    , lossFunction_(lossFunction)
    , optimizer_(optimizer)
    , tokenizer_(tokenizer)
    , config_(config)
{
}

void Trainer::clipGradients(std::vector<Tensor*>& gradients, float maxNorm)
{
    double totalNormSq = 0.0;
    for (auto* g : gradients) {
        const float* data = g->data();
        for (std::size_t i = 0; i < g->size(); ++i) {
            totalNormSq += static_cast<double>(data[i]) * static_cast<double>(data[i]);
        }
    }

    const float totalNorm = static_cast<float>(std::sqrt(totalNormSq));
    if (totalNorm > maxNorm && totalNorm > 1e-8f) {
        const float scale = maxNorm / totalNorm;
        for (auto* g : gradients) {
            float* data = g->data();
            for (std::size_t i = 0; i < g->size(); ++i) {
                data[i] *= scale;
            }
        }
    }
}

void Trainer::runGenerationTest(std::size_t sampleIndex)
{
    const auto& sample = dataset_.sample(sampleIndex);

    Tensor generated = brain_.generate(
        sample.input,
        config_.generationLength,
        config_.temperature,
        config_.topK,
        config_.topP
    );

    std::vector<std::size_t> tokenIds(generated.size());
    for (std::size_t i = 0; i < generated.size(); ++i) {
        tokenIds[i] = static_cast<std::size_t>(generated[i]);
    }

    std::cout << "\n--- Generation sample ---\n"
               << tokenizer_.decode(tokenIds)
               << "\n--------------------------\n\n";
}

void Trainer::train()
{
    if (config_.epochs == 0) {
        throw std::invalid_argument("Trainer epochs must be greater than zero");
    }
    if (dataset_.empty()) {
        throw std::invalid_argument("Trainer dataset cannot be empty");
    }

    const std::size_t samplesPerEpoch = config_.maxSamples == 0
        ? dataset_.size()
        : std::min(config_.maxSamples, dataset_.size());

    const std::size_t batchSize = std::max<std::size_t>(1, config_.batchSize);
    std::size_t stepsSinceLastTest = 0;

    for (std::size_t epoch = 0; epoch < config_.epochs; ++epoch) {
        float epochLoss = 0.0f;
        std::size_t samplesSeen = 0;

        std::cout << "Epoch " << (epoch + 1) << "/" << config_.epochs << "\n";

        for (std::size_t base = 0; base < samplesPerEpoch; base += batchSize) {
            const std::size_t currentBatchSize = std::min(batchSize, samplesPerEpoch - base);

            // Zera gradientes ANTES de acumular este batch — ver nota acima.
            auto gradients = brain_.gradients();
            for (auto* g : gradients) {
                g->zero();
            }

            float batchLoss = 0.0f;

            for (std::size_t i = 0; i < currentBatchSize; ++i) {
                const auto& sample = dataset_.sample(base + i);

                Tensor logits = brain_.forward(sample.input);
                batchLoss += lossFunction_.forward(logits, sample.target);

                Tensor lossGradient = lossFunction_.backward(logits, sample.target);
                brain_.backward(lossGradient);
            }

            // Média do gradiente acumulado no batch, senão a magnitude do
            // gradiente escala com batchSize e o learningRate fica errado.
            const float invBatch = 1.0f / static_cast<float>(currentBatchSize);
            for (auto* g : gradients) {
                float* data = g->data();
                for (std::size_t j = 0; j < g->size(); ++j) {
                    data[j] *= invBatch;
                }
            }

            clipGradients(gradients, config_.maxGradientNorm);

            auto parameters = brain_.parameters();
            if (parameters.size() != gradients.size()) {
                throw std::runtime_error("Brain parameter/gradient count mismatch");
            }
            optimizer_.step(parameters, gradients);

            epochLoss += batchLoss;
            samplesSeen += currentBatchSize;
            stepsSinceLastTest += currentBatchSize;

            std::cout << "Samples " << samplesSeen << "/" << samplesPerEpoch
                       << " | Batch avg loss: " << (batchLoss / static_cast<float>(currentBatchSize))
                       << " | Running avg: " << (epochLoss / static_cast<float>(samplesSeen)) << "\n";

            if (config_.testInterval > 0 && stepsSinceLastTest >= config_.testInterval) {
                runGenerationTest(base);
                stepsSinceLastTest = 0;
            }
        }

        std::cout << "Epoch " << (epoch + 1) << " completed | Average loss: "
                   << (epochLoss / static_cast<float>(samplesSeen)) << "\n\n";
    }
}