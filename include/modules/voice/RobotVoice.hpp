#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace Audio {

class   RobotVoice {
public:
    RobotVoice();

    explicit RobotVoice(
        std::size_t sampleRate
    );

    ~RobotVoice();

    RobotVoice(const RobotVoice&) = delete;
    RobotVoice& operator=(const RobotVoice&) = delete;

    [[nodiscard]]
    auto sampleRate() const noexcept
        -> std::size_t;

    void speak(
        const std::string& text
    );

private:
    void initialize();

    void shutdown();

    void play(
        const std::vector<float>& audio
    ) const;

    [[nodiscard]]
    auto synthesize(
        const std::string& text
    ) -> std::vector<float>;

private:
    std::size_t sampleRate_;
    bool initialized_;
};

}