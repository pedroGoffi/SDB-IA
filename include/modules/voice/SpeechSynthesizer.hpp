#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace Audio {

class SpeechSynthesizer {
public:
    virtual ~SpeechSynthesizer() = default;

    [[nodiscard]]
    virtual auto synthesize(
        const std::string& text
    ) -> std::vector<float> = 0;

    virtual void speak(
        const std::string& text
    ) = 0;

    [[nodiscard]]
    virtual auto sampleRate() const noexcept
        -> std::size_t = 0;
};

}