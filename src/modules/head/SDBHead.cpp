
#include "modules/head/SDBHead.hpp"
#include "modules/vision/Camera.hpp"
#include "modules/vision/Vision.hpp"
#include "modules/brain/Brain.hpp"
#include "modules/brain/tokenizer/Tokenizer.hpp"
#include "modules/voice/RobotVoice.hpp"
#include "backend/Backend.hpp"

#include <iterator>
#include <opencv2/opencv.hpp>
#include <fstream>
#include <ranges>
#include <sstream>
#include <iostream>

// ============================================================
// Projeção de features (mesma do main antigo)
// ============================================================
static std::vector<float> projectFeatures(
    const std::vector<float>& features,
    std::size_t embeddingDimension
) {
    std::vector<float> projected(embeddingDimension, 0.0f);
    if (features.empty()) return projected;

    const std::size_t chunk = std::max<std::size_t>(1, features.size() / embeddingDimension);

    for (std::size_t d = 0; d < embeddingDimension; ++d) {
        std::size_t start = d * chunk;
        std::size_t end = std::min(features.size(), start + chunk);
        if (start >= features.size()) break;

        float sum = 0.0f;
        for (std::size_t i = start; i < end; ++i) sum += features[i];
        projected[d] = sum / static_cast<float>(end - start);
    }
    return projected;
}

// ============================================================
// Construtor / Destrutor
// ============================================================
SDBHead::SDBHead()
    : camera_(std::make_unique<Vision::Camera>(0))
    , vision_(std::make_unique<Vision::Vision>())
    , voice_(std::make_unique<Audio::RobotVoice>())
    , tokenizer_(Tokenizer(TrainingConfig::vocabularySize))
{
    TrainingConfig cfg;
    tokenizer_ = Tokenizer(cfg.vocabularySize);
    initializeBrain();
}

SDBHead::~SDBHead() {
    stop();
}

// ============================================================
// Inicialização do Brain
// ============================================================
void SDBHead::initializeBrain() {
    {
        std::ifstream corpusFile("datasets/biblia.txt");
        if (!corpusFile.is_open()) {
            throw std::runtime_error("Failed to open datasets/biblia.txt");
        }
        std::stringstream ss;
        ss << corpusFile.rdbuf();
        tokenizer_.train(ss.str());
    }

    brain_ = std::make_unique<Brain>(
        TrainingConfig::vocabularySize,
        TrainingConfig::embeddingDimension,
        TrainingConfig::hiddenDimension,
        TrainingConfig::numberOfLayers,
        TrainingConfig::numberOfHeads
    );
    brain_->setTrainingMode(false);
    brain_->setDropout(0.0f);
}

// ============================================================
// Controle de execução
// ============================================================
void SDBHead::start() {
    if (running_) return;

    if (!Backend::instance().initialize()) {
        throw std::runtime_error("Failed to initialize GPU backend");
    }

    running_ = true;

    // Inicia todas as threads
    cameraThread_ = std::thread(&SDBHead::cameraLoop, this);
    visionThread_ = std::thread(&SDBHead::visionLoop, this);
    brainThread_  = std::thread(&SDBHead::brainLoop, this);
    voiceThread_  = std::thread(&SDBHead::voiceLoop, this);
    hearingThread_ = std::thread(&SDBHead::hearingLoop, this);
    processTranscriptThread_ = std::thread(&SDBHead::processTranscriptLoop, this);
}

void SDBHead::stop() {
    if (!running_) return;

    running_ = false;

    // Acorda as filas para que as threads possam sair
    frameQueue_.stop();
    contextQueue_.stop();
    speechQueue_.stop();
    transcriptQueue_.stop();

    // Aguarda todas as threads terminarem
    if (cameraThread_.joinable()) cameraThread_.join();
    if (visionThread_.joinable()) visionThread_.join();
    if (brainThread_.joinable())  brainThread_.join();
    if (voiceThread_.joinable())  voiceThread_.join();
    if (hearingThread_.joinable()) hearingThread_.join();
    if (processTranscriptThread_.joinable()) processTranscriptThread_.join();

    // Fecha recursos
    camera_->close();
    Backend::instance().shutdown();

    std::cout << "[SDBHead] Stopped.\n";
}

// ============================================================
// Loops das threads
// ============================================================

// --- Câmera ---
void SDBHead::cameraLoop() {
    try {
        camera_->open();
        camera_->setResolution(640, 480);

        while (running_) {
            cv::Mat frame = camera_->capture();
            if (!frame.empty()) {
                frameQueue_.pushLatestOnly(frame);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "[SDBHead::Camera] " << e.what() << "\n";
        running_ = false;
    }
}

// --- Visão ---
void SDBHead::visionLoop() {
    while (running_) {
        auto frameOpt = frameQueue_.pop();
        if (!frameOpt) break;

        try {
            cv::Mat frame = *frameOpt;
            auto faces = vision_->detectFaces(frame);
            auto features = vision_->extractFeatures(frame);

            contextQueue_.pushLatestOnly(VisionContext{
                std::move(features),
                !faces.empty()
            });
        } catch (const std::exception& e) {
            std::cerr << "[SDBHead::Vision] " << e.what() << "\n";
        }
    }
}

// --- Cérebro ---
void SDBHead::brainLoop() {
    while (running_) {
        std::string prompt = "jesus";
        auto generated = generateTextFromPrompt(prompt, TrainingConfig::maxSamples);
        speechQueue_.push(generated);
        //const VisionContext& context = *contextOpt;
        // Exemplo simples: se detectar rosto, gera uma fala
        //if (context.faceDetected) {
        //    std::vector<float> visualEmbedding = projectFeatures(
        //        context.features,
        //        embeddingDimension
        //    );
        //
        //    // Pseudo‑token a partir do embedding
        //    std::size_t seedToken = 0;
        //    for (float v : visualEmbedding) {
        //        seedToken = (seedToken * 31 + static_cast<std::size_t>(v * 1000.0f)) % vocabularySize;
        //    }
        //
        //    Tensor input({1});
        //    input[0] = static_cast<float>(seedToken);
        //
        //    Tensor generated = brain_->generate(
        //        input,
        //        /* maxNewTokens */ 30,
        //        /* temperature */ 0.8f,
        //        /* topK */ 50,
        //        /* topP */ 0.92f
        //    );
        //
        //    // Decodifica para texto (aqui precisamos do tokenizer, mas para simplificar, faremos apenas uma mensagem fixa)
        //    // Na prática, você deve ter o tokenizer disponível ou guardá-lo na classe.
        //    // Vou usar um placeholder:
        //    std::string text = "Rosto detectado!";
        //    speechQueue_.push(text);
        //}
    }
}

// --- fala (PTT) ---
std::string SDBHead::generateTextFromPrompt(
    const std::string& prompt,
    std::size_t maxTokens
){
    auto inputTokens = tokenizer_.encode(prompt);

    if(inputTokens.empty()){
        return "";
    }

    auto f32Tokens = inputTokens
        | std::views::transform([](std::size_t t){ return static_cast<float>(t); })
        | std::ranges::to<std::vector<float>>();
        
    Tensor input({inputTokens.size()}, std::move(f32Tokens));

    Tensor generated = brain_->generate(
        input,
        maxTokens,
        TrainingConfig::temperature,
        TrainingConfig::topK,
        TrainingConfig::topP
    );

    std::vector<std::size_t> allTokens;
    allTokens.reserve(inputTokens.size() + generated.size());
    
    std::ranges::copy(inputTokens, std::back_inserter(allTokens));

    auto generatedTokens = 
        std::views::iota(0ULL, generated.size())
        | std::views::transform([&](std::size_t i){
            return static_cast<std::size_t>(generated[i]);
        });

    std::ranges::copy(
        generatedTokens,
        std::back_inserter(allTokens)
    );

    return tokenizer_.decode(allTokens);
}

// --- Voz (TTS) ---
void SDBHead::voiceLoop() {
    while (running_) {
        auto textOpt = speechQueue_.pop();
        if (!textOpt) break;

        try {
            voice_->speak(*textOpt);  // não bloqueia
            if (onSpeech_) onSpeech_(*textOpt);
        } catch (const std::exception& e) {
            std::cerr << "[SDBHead::Voice] " << e.what() << "\n";
        }
    }
}

// --- Audição (STT) ---
void SDBHead::hearingLoop() {
    try {
        std::cout << "TODO: hearing LOOP\n";
        //hearing_->startListening(); // bloqueia até stop() ser chamado
    } catch (const std::exception& e) {
        std::cerr << "[SDBHead::Hearing] " << e.what() << "\n";
    }
}

// --- Processamento de transcrições ---
void SDBHead::processTranscriptLoop() {
    while (running_) {
        auto textOpt = transcriptQueue_.pop();
        if (!textOpt) break;

        std::string text = *textOpt;
        if (!text.empty()) {
            if (onHearing_) onHearing_(text);
            // Opcional: ecoar o que ouviu
            // speechQueue_.push(text);
        }
    }
}

// ============================================================
// Métodos públicos
// ============================================================
void SDBHead::speak(const std::string& text) {
    speechQueue_.push(text);
}

std::string SDBHead::getTranscript() {
    auto opt = transcriptQueue_.pop(); // bloqueia se vazio
    return opt ? *opt : "";
}