#pragma once
#include "modules/brain/tokenizer/Tokenizer.hpp"
#include <opencv2/opencv.hpp>

#include <atomic>
#include <thread>
#include <string>
#include <functional>

// Forward declarations das dependências
namespace Vision {
    class Camera;
    class Vision;
}
namespace Audio {
    class RobotVoice;
    class RobotHearing;
}
class Brain;

// Inclui a fila segura
#include "utils/ThreadSafeQueue.hpp"

// Estruturas de contexto (opcional, podem ficar no .cpp)
struct VisionContext {
    std::vector<float> features;
    bool faceDetected = false;
};

/**
 * SDBHead – Serial Designation B Head
 *
 * Gerencia todos os subsistemas da cabeça:
 *   - Câmera (captura de frames)
 *   - Visão (detecção facial e extração de features)
 *   - Cérebro (geração de texto a partir das features)
 *   - Voz (TTS – fala)
 *   - Audição (STT – escuta)
 *
 * Use como um plugin/attachment: inicie com start(), pare com stop().
 * Pode definir callbacks para eventos (ex: quando algo é ouvido).
 */
class SDBHead {
public:
    // Callback para quando um texto é gerado pelo cérebro
    using OnSpeechCallback = std::function<void(const std::string& text)>;
    // Callback para quando um texto é reconhecido pela audição
    using OnHearingCallback = std::function<void(const std::string& text)>;

    SDBHead();
    ~SDBHead();

    // Inicia todas as threads (câmera, visão, cérebro, voz, audição)
    void start();

    // Para todas as threads de forma limpa
    void stop();

    // Verifica se está rodando
    bool isRunning() const { return running_.load(); }

    // Configura callbacks
    void setOnSpeech(OnSpeechCallback cb) { onSpeech_ = std::move(cb); }
    void setOnHearing(OnHearingCallback cb) { onHearing_ = std::move(cb); }

    // Envia um texto para ser falado (fila de fala)
    void speak(const std::string& text);

    // Obtém o próximo texto reconhecido (não bloqueante, retorna string vazia se nada)
    std::string getTranscript();

private:
    // Componentes
    std::unique_ptr<Vision::Camera> camera_;
    std::unique_ptr<Vision::Vision> vision_;
    std::unique_ptr<Brain> brain_;
    std::unique_ptr<Audio::RobotVoice> voice_;
    //std::unique_ptr<Audio::RobotHearing> hearing_;

    // Filas (thread‑safe)
    ThreadSafeQueue<cv::Mat> frameQueue_;
    ThreadSafeQueue<VisionContext> contextQueue_;
    ThreadSafeQueue<std::string> speechQueue_;
    ThreadSafeQueue<std::string> transcriptQueue_;

    // Threads
    std::thread cameraThread_;
    std::thread visionThread_;
    std::thread brainThread_;
    std::thread voiceThread_;
    std::thread hearingThread_;
    std::thread processTranscriptThread_;

    // Controle
    std::atomic<bool> running_{false};

    // Callbacks
    OnSpeechCallback onSpeech_;
    OnHearingCallback onHearing_;
    Tokenizer tokenizer_;

    // Métodos internos (loop das threads)
    void cameraLoop();
    void visionLoop();
    void brainLoop();
    void voiceLoop();
    void hearingLoop();
    void processTranscriptLoop();

    // Inicialização do Brain (configuração)
    void initializeBrain();

    std::string generateTextFromPrompt(
        const std::string& prompt,
        std::size_t maxTokens
    );
};