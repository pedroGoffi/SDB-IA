#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    Tokenizer() = default;

    explicit Tokenizer(
        std::size_t vocabularySize
    );

    void train(
        const std::string& text
    );

    [[nodiscard]]
    std::vector<std::size_t> encode(
        const std::string& text,
        bool addSpecialTokens = true
    ) const;

    [[nodiscard]]
    std::string decode(
        const std::vector<std::size_t>& tokens
    ) const;

    [[nodiscard]]
    std::size_t vocabularySize() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

private:
    std::size_t vocabularySize_ = 0;

    std::unordered_map<
        std::string,
        std::size_t
    > tokenToId_;

    std::vector<std::string> idToToken_;
};