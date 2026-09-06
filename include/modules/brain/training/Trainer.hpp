#pragma once

#include "modules/brain/Brain.hpp"
#include "modules/brain/training/TrainingDataset.hpp"
#include "modules/brain/training/CrossEntropy.hpp"
#include "modules/brain/AdamW.hpp"
#include "modules/brain/tokenizer/Tokenizer.hpp"

#include <cstddef>
#include <vector>

class Trainer {
public:
    Trainer(
        Brain& brain,
        TrainingDataset& dataset,
        CrossEntropy& lossFunction,
        AdamW& optimizer,
        Tokenizer& tokenizer,
        const TrainingConfig& config
    );

    void train();

private:
    void clipGradients(std::vector<Tensor*>& gradients, float maxNorm);
    void runGenerationTest(std::size_t sampleIndex);

    Brain& brain_;
    TrainingDataset& dataset_;
    CrossEntropy& lossFunction_;
    AdamW& optimizer_;
    Tokenizer& tokenizer_;
    const TrainingConfig& config_;
};