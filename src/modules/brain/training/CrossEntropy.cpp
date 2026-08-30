#include "modules/brain/training/CrossEntropy.hpp"
#include "backend/Backend.hpp"

float CrossEntropy::forward(const Tensor& logits, const Tensor& targets) {
    std::size_t batchSize = logits.shape()[0];
    std::size_t vocabSize = logits.shape()[1];

    std::vector<std::size_t> targetIndices(batchSize);
    for (std::size_t i = 0; i < batchSize; ++i) {
        targetIndices[i] = static_cast<std::size_t>(targets[i]);
    }

    return Backend::instance().crossEntropyForward(
        logits.data(),
        targetIndices.data(),
        batchSize,
        vocabSize
    );
}


Tensor CrossEntropy::backward(const Tensor& logits, const Tensor& targets) {
    std::size_t batchSize = logits.shape()[0];
    std::size_t vocabSize = logits.shape()[1];

    std::vector<std::size_t> targetIndices(batchSize);
    for (std::size_t i = 0; i < batchSize; ++i) {
        targetIndices[i] = static_cast<std::size_t>(targets[i]);
    }

    Tensor grad({batchSize, vocabSize});
    Backend::instance().crossEntropyBackward(
        logits.data(),
        targetIndices.data(),
        grad.data(),
        batchSize,
        vocabSize
    );

    return grad;
}
