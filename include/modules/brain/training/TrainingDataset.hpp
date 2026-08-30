#pragma once

#include "backend/math/Tensor.hpp"
#include "modules/brain/tokenizer/Tokenizer.hpp"

#include <cstddef>
#include <string>
#include <vector>

class TrainingDataset {
public:
    struct Sample {
        Tensor input;
        Tensor target;
    };

public:
    TrainingDataset(
        const std::string& filePath,
        Tokenizer& tokenizer,
        std::size_t sequenceLength
    );

    [[nodiscard]]
    std::size_t size() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

    [[nodiscard]]
    Sample sample(
        std::size_t index
    ) const;

private:
    std::vector<std::size_t> tokens_;
    std::size_t sequenceLength_;
};