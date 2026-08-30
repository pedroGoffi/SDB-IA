#include "modules/brain/training/TrainingDataset.hpp"

#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

TrainingDataset::TrainingDataset(
    const std::string& filePath,
    Tokenizer& tokenizer,
    std::size_t sequenceLength
)
    : tokens_(),
      sequenceLength_(sequenceLength)
{
    if (sequenceLength_ == 0) {
        throw std::invalid_argument(
            "TrainingDataset sequence length "
            "must be greater than zero"
        );
    }

    std::ifstream file(
        filePath,
        std::ios::in
    );

    if (!file.is_open()) {
        throw std::runtime_error(
            "Could not open training dataset: " +
            filePath
        );
    }

    /*
     * ----------------------------------------
     * Read entire file
     * ----------------------------------------
     */

    std::string text;

    file.seekg(
        0,
        std::ios::end
    );

    const std::streampos fileSize =
        file.tellg();

    if (fileSize <= 0) {
        throw std::runtime_error(
            "Training dataset file is empty: " +
            filePath
        );
    }

    text.resize(
        static_cast<std::size_t>(
            fileSize
        )
    );

    file.seekg(
        0,
        std::ios::beg
    );

    file.read(
        text.data(),
        static_cast<std::streamsize>(
            text.size()
        )
    );

    if (!file) {
        throw std::runtime_error(
            "Failed to read training dataset: " +
            filePath
        );
    }

    file.close();

    /*
     * ----------------------------------------
     * Text → Token IDs
     * ----------------------------------------
     */

    this->tokens_ =
        tokenizer.encode(text);

    if (this->tokens_.size() <=
        this->sequenceLength_) {

        throw std::runtime_error(
            "Training dataset does not contain "
            "enough tokens for the requested "
            "sequence length"
        );
    }
}

std::size_t TrainingDataset::size() const noexcept
{
    if (this->tokens_.size() <=
        this->sequenceLength_) {

        return 0;
    }

    /*
     * Example:
     *
     * tokens = 100
     * sequence = 32
     *
     * samples = 100 - 32 = 68
     */

    return this->tokens_.size()
        - this->sequenceLength_;
}

bool TrainingDataset::empty() const noexcept
{
    return this->size() == 0;
}

TrainingDataset::Sample
TrainingDataset::sample(
    std::size_t index
) const
{
    if (index >= this->size()) {
        throw std::out_of_range(
            "TrainingDataset sample index "
            "out of range"
        );
    }

    Tensor input({
        this->sequenceLength_
    });

    Tensor target({
        this->sequenceLength_
    });

    /*
     * ----------------------------------------
     * Next-token prediction
     * ----------------------------------------
     *
     * tokens:
     *
     * [10 20 30 40 50]
     *
     * input:
     *
     * [10 20 30 40]
     *
     * target:
     *
     * [20 30 40 50]
     */

    for (std::size_t i = 0;
         i < this->sequenceLength_;
         ++i) {

        input[i] =
            static_cast<float>(
                this->tokens_[index + i]
            );

        target[i] =
            static_cast<float>(
                this->tokens_[index + i + 1]
            );
    }

    return Sample{
        std::move(input),
        std::move(target)
    };
}