#include "modules/voice/RobotVoice.hpp"

#include <alsa/asoundlib.h>
#include <espeak-ng/speak_lib.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <cerrno>

namespace Audio {

RobotVoice::RobotVoice()
    : sampleRate_(22050),
      initialized_(false)
{
    this->initialize();
}

RobotVoice::RobotVoice(
    std::size_t sampleRate
)
    : sampleRate_(sampleRate),
      initialized_(false)
{
    if (this->sampleRate_ == 0) {
        throw std::invalid_argument(
            "Sample rate must be greater than zero"
        );
    }

    this->initialize();
}

RobotVoice::~RobotVoice()
{
    this->shutdown();
}

auto RobotVoice::sampleRate() const noexcept
    -> std::size_t
{
    return this->sampleRate_;
}

void RobotVoice::initialize()
{
    const int result =
        espeak_Initialize(
            AUDIO_OUTPUT_RETRIEVAL,
            0,
            nullptr,
            0
        );

    if (result <= 0) {
        throw std::runtime_error(
            "Failed to initialize eSpeak NG"
        );
    }

    this->sampleRate_ =
        static_cast<std::size_t>(result);
    
    const espeak_ERROR voiceResult =
        espeak_SetVoiceByName("pt-br");

    if (voiceResult != EE_OK) {
        espeak_Terminate();

        throw std::runtime_error(
            "Failed to select pt-br eSpeak voice"
        );
    }

    this->initialized_ = true;
}

void RobotVoice::shutdown()
{
    if (!this->initialized_) {
        return;
    }

    espeak_Synchronize();
    espeak_Terminate();

    this->initialized_ = false;
}

void RobotVoice::speak(
    const std::string& text
)
{
    if (text.empty()) {
        return;
    }

    const std::vector<float> audio =
        this->synthesize(text);

    this->play(audio);
}

auto RobotVoice::synthesize(
    const std::string& text
) -> std::vector<float>
{
    if (!this->initialized_) {
        throw std::runtime_error(
            "RobotVoice is not initialized"
        );
    }

    /*
     * Para recuperar o PCM precisamos usar
     * o callback de síntese do eSpeak.
     *
     * A implementação abaixo usa um buffer
     * temporário e o callback global do eSpeak.
     */

    std::vector<float> audio;

    struct AudioBuffer {
        std::vector<float>* samples;
    };

    AudioBuffer buffer{
        &audio
    };

    auto callback =
        [](
            short* samples,
            int numberOfSamples,
            espeak_EVENT* events
        ) -> int {

            if (samples == nullptr ||
                numberOfSamples <= 0 ||
                events == nullptr) {
                return 0;
            }

            auto* buffer =
                static_cast<AudioBuffer*>(
                    events[0].user_data
                );

            if (buffer == nullptr ||
                buffer->samples == nullptr) {
                return 0;
            }

            buffer->samples->reserve(
                buffer->samples->size() +
                static_cast<std::size_t>(
                    numberOfSamples
                )
            );

            for (int i = 0;
                 i < numberOfSamples;
                 ++i) {

                buffer->samples->push_back(
                    static_cast<float>(
                        samples[i]
                    ) /
                    32768.0f
                );
            }

            return 0;
        };

    espeak_SetSynthCallback(callback);

    unsigned int identifier = 0;

    const espeak_ERROR result =
        espeak_Synth(
            text.c_str(),
            text.size() + 1,
            0,
            POS_CHARACTER,
            0,
            espeakCHARS_UTF8,
            &identifier,
            &buffer
        );

    if (result != EE_OK) {
        espeak_SetSynthCallback(nullptr);

        throw std::runtime_error(
            "eSpeak synthesis failed"
        );
    }

    const espeak_ERROR syncResult =
        espeak_Synchronize();

    espeak_SetSynthCallback(nullptr);

    if (syncResult != EE_OK) {
        throw std::runtime_error(
            "eSpeak synchronization failed"
        );
    }

    return audio;
}

void RobotVoice::play(
    const std::vector<float>& audio
) const
{
    if (audio.empty()) {
        return;
    }

    snd_pcm_t* handle = nullptr;

    const int openResult =
        snd_pcm_open(
            &handle,
            "default",
            SND_PCM_STREAM_PLAYBACK,
            0
        );

    if (openResult < 0) {
        throw std::runtime_error(
            "Failed to open ALSA playback device: " +
            std::string(
                snd_strerror(openResult)
            )
        );
    }

    const int result =
        snd_pcm_set_params(
            handle,
            SND_PCM_FORMAT_FLOAT_LE,
            SND_PCM_ACCESS_RW_INTERLEAVED,
            1,
            static_cast<unsigned int>(
                this->sampleRate_
            ),
            1,
            500000
        );

    if (result < 0) {
        snd_pcm_close(handle);

        throw std::runtime_error(
            "Failed to configure ALSA: " +
            std::string(
                snd_strerror(result)
            )
        );
    }

    std::size_t offset = 0;

    while (offset < audio.size()) {

        const snd_pcm_sframes_t frames =
            snd_pcm_writei(
                handle,
                audio.data() + offset,
                audio.size() - offset
            );

        if (frames > 0) {
            offset +=
                static_cast<std::size_t>(
                    frames
                );

            continue;
        }

        if (frames == -EPIPE) {

            snd_pcm_prepare(handle);

            continue;
        }

        if (frames < 0) {

            const int recoverResult =
                snd_pcm_recover(
                    handle,
                    static_cast<int>(frames),
                    1
                );

            if (recoverResult < 0) {

                snd_pcm_close(handle);

                throw std::runtime_error(
                    "ALSA playback failed: " +
                    std::string(
                        snd_strerror(
                            recoverResult
                        )
                    )
                );
            }
        }
    }

    snd_pcm_drain(handle);
    snd_pcm_close(handle);
}

}