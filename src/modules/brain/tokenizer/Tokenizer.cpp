
#include "modules/brain/tokenizer/Tokenizer.hpp"
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::string> splitText(
    const std::string& text
)
{
    std::vector<std::string> tokens;

    std::string current;

    for (char character : text) {

        const unsigned char c =
            static_cast<unsigned char>(
                character
            );

        if (std::isspace(c)) {

            if (!current.empty()) {
                tokens.push_back(
                    current
                );

                current.clear();
            }

            continue;
        }

        /*
         * Pontuação vira token separado.
         *
         * Exemplo:
         *
         * "No princípio,"
         *
         * vira:
         *
         * ["No", "princípio", ","]
         */

        if (std::ispunct(c)) {

            if (!current.empty()) {
                tokens.push_back(
                    current
                );

                current.clear();
            }

            tokens.emplace_back(
                1,
                character
            );

            continue;
        }

        current += character;
    }

    if (!current.empty()) {
        tokens.push_back(
            current
        );
    }

    return tokens;
}

} // namespace

Tokenizer::Tokenizer(
    std::size_t vocabularySize
)
    : vocabularySize_(
          vocabularySize
      )
{
    if (vocabularySize == 0) {
        throw std::invalid_argument(
            "Tokenizer vocabulary size "
            "must be greater than zero"
        );
    }
}

void Tokenizer::train(
    const std::string& text
)
{
    if (text.empty()) {
        throw std::invalid_argument(
            "Tokenizer training text "
            "cannot be empty"
        );
    }

    if (this->vocabularySize_ == 0) {
        throw std::invalid_argument(
            "Tokenizer vocabulary size "
            "must be configured before training"
        );
    }

    this->tokenToId_.clear();
    this->idToToken_.clear();

    /*
     * IDs especiais.
     */

    constexpr std::size_t UNK = 0;
    constexpr std::size_t BOS = 1;
    constexpr std::size_t EOS = 2;

    this->tokenToId_["<UNK>"] = UNK;
    this->tokenToId_["<BOS>"] = BOS;
    this->tokenToId_["<EOS>"] = EOS;

    this->idToToken_.push_back("<UNK>");
    this->idToToken_.push_back("<BOS>");
    this->idToToken_.push_back("<EOS>");

    const auto tokens =
        splitText(text);

    for (const std::string& token : tokens) {

        if (this->tokenToId_.contains(token)) {
            continue;
        }

        if (this->idToToken_.size() >=
            this->vocabularySize_) {

            break;
        }

        const std::size_t id =
            this->idToToken_.size();

        this->tokenToId_[token] =
            id;

        this->idToToken_.push_back(
            token
        );
    }
}

std::vector<std::size_t>
Tokenizer::encode(
    const std::string& text,
    bool addSpecialTokens
) const
{
    if (this->empty()) {
        throw std::runtime_error(
            "Tokenizer has not been trained"
        );
    }

    const auto tokens = splitText(text);

    std::vector<std::size_t> result;

    result.reserve(
        tokens.size() + (addSpecialTokens ? 2 : 0)
    );

    if (addSpecialTokens) {
        result.push_back(1); // BOS
    }

    for (const std::string& token : tokens) {

        const auto iterator =
            this->tokenToId_.find(token);

        if (iterator == this->tokenToId_.end()) {
            result.push_back(0); // UNK
        } else {
            result.push_back(iterator->second);
        }
    }

    if (addSpecialTokens) {
        result.push_back(2); // EOS
    }

    return result;
}

std::string Tokenizer::decode(
    const std::vector<std::size_t>& tokens
) const
{
    if (this->empty()) {
        throw std::runtime_error(
            "Tokenizer has not been trained"
        );
    }

    std::string result;

    for (std::size_t id : tokens) {

        if (id >= this->idToToken_.size()) {
            result += "<UNK>";
        } else {

            const std::string& token =
                this->idToToken_[id];

            if (token == "<BOS>" ||
                token == "<EOS>") {

                continue;
            }

            if (!result.empty() &&
                token != "," &&
                token != "." &&
                token != ";" &&
                token != ":" &&
                token != "!" &&
                token != "?" &&
                token != ")") {

                result += ' ';
            }

            result += token;
        }
    }

    return result;
}

std::size_t Tokenizer::vocabularySize()
    const noexcept
{
    return this->vocabularySize_;
}

bool Tokenizer::empty() const noexcept
{
    return this->tokenToId_.empty();
}