#pragma once

#include "modules/brain/Brain.hpp"
#include "modules/brain/AdamW.hpp"
#include "modules/brain/training/CrossEntropy.hpp"
#include "modules/brain/training/TrainingDataset.hpp"

#include <cstddef>

class Trainer {
public:
    Trainer(
        Brain& brain,
        TrainingDataset& dataset,
        CrossEntropy& lossFunction,
        AdamW& optimizer
    );

    void train(
        std::size_t epochs,
        std::size_t maxSamples = 0
    );

private:
    Brain& brain_;
    TrainingDataset& dataset_;
    CrossEntropy& lossFunction_;
    AdamW& optimizer_;
};