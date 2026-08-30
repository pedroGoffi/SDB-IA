#include "modules/vision/Camera.hpp"
#include "modules/vision/Vision.hpp"
#include <iostream>

#include <opencv2/objdetect.hpp>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>
#include <vector>

void drawFaceDetection(
    cv::Mat& frame,
    cv::CascadeClassifier& faceCascade
)
{
    if (frame.empty()) {
        return;
    }

    cv::Mat gray;

    cv::cvtColor(
        frame,
        gray,
        cv::COLOR_BGR2GRAY
    );

    cv::equalizeHist(
        gray,
        gray
    );

    std::vector<cv::Rect> faces;

    faceCascade.detectMultiScale(
        gray,
        faces,
        1.1,
        5,
        0,
        cv::Size(80, 80)
    );

    for (const cv::Rect& face : faces) {

        // Caixa do rosto
        cv::rectangle(
            frame,
            face,
            cv::Scalar(0, 255, 0),
            2
        );

        // Centro do rosto
        const cv::Point center(
            face.x + face.width / 2,
            face.y + face.height / 2
        );

        cv::circle(
            frame,
            center,
            3,
            cv::Scalar(0, 0, 255),
            -1
        );

        // Linhas de referência
        cv::line(
            frame,
            cv::Point(face.x, center.y),
            cv::Point(
                face.x + face.width,
                center.y
            ),
            cv::Scalar(255, 0, 0),
            1
        );

        cv::line(
            frame,
            cv::Point(center.x, face.y),
            cv::Point(
                center.x,
                face.y + face.height
            ),
            cv::Scalar(255, 0, 0),
            1
        );
    }
}

int main()
{
    Vision::Camera camera;

    camera.open();
    camera.setResolution(640, 480);

    Vision::Vision vision;
    
    
    
    while (true) {
        cv::Mat frame =
            camera.capture();

    
        cv::Mat processed =
            vision.preprocess(frame);
            
        cv::imshow(
            "ELO Vision",
            processed
        );

        if (cv::waitKey(1) == 27) {
            break;
        }
    }

    camera.close();

    return 0;
}

#if 0
#include "backend/math/Tensor.hpp"
#include "modules/brain/Brain.hpp"
#include "modules/brain/AdamW.hpp"
#include "modules/brain/training/CrossEntropy.hpp"
#include "modules/brain/training/TrainingDataset.hpp"
#include "modules/brain/tokenizer/Tokenizer.hpp"
#include "backend/Backend.hpp"
#include "modules/voice/RobotVoice.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================
// CONFIG
// ============================================================
struct TrainingConfig {
    // ============================
    // MODEL
    // ============================

    std::size_t vocabularySize     = 16'000;

    std::size_t embeddingDimension = 256;
    std::size_t hiddenDimension    = embeddingDimension * 5;

    std::size_t numberOfLayers     = 6;
    std::size_t numberOfHeads      = 8;

    std::size_t sequenceLength     = 64;


    // ============================
    // TRAINING
    // ============================

    std::size_t epochs             = 8;
    std::size_t batchSize          = 16;
    std::size_t maxSamples         = 10'000;


    // ============================
    // GENERATION
    // ============================
    std::size_t generationLength   = 50;
    std::size_t testInterval       = batchSize * 10;

    float temperature              = 0.75f;
    std::size_t topK               = 50;
    float topP                     = 0.92f;


    // ============================
    // OPTIMIZATION
    // ============================

    float learningRate             = 3e-4f;
    float maxGradientNorm          = 1.0f;
};

Audio::RobotVoice voice;
// ============================================================
// LEARNING RATE
// ============================================================

float computeLearningRate(
    std::size_t step,
    std::size_t warmupSteps,
    std::size_t totalSteps,
    float baseLR,
    float minLR = 1e-5f
)
{
    if (warmupSteps == 0) {
        return baseLR;
    }

    if (step < warmupSteps) {

        return baseLR *
               static_cast<float>(step) /
               static_cast<float>(warmupSteps);
    }

    if (totalSteps <= warmupSteps) {
        return baseLR;
    }

    float progress =
        static_cast<float>(step - warmupSteps) /
        static_cast<float>(totalSteps - warmupSteps);

    progress =
        std::min(progress, 1.0f);

    constexpr float pi =
        3.14159265f;

    const float cosine =
        0.5f *
        (1.0f + std::cos(pi * progress));

    return minLR +
           (baseLR - minLR) * cosine;
}


// ============================================================
// LOAD TEXT
// ============================================================

std::string loadText(
    const std::string& path
)
{
    std::ifstream file(path);

    if (!file) {

        throw std::runtime_error(
            "Could not open dataset: " + path
        );
    }

    std::string text{
        std::istreambuf_iterator<char>(file),
        std::istreambuf_iterator<char>()
    };

    if (text.empty()) {

        throw std::runtime_error(
            "Dataset is empty: " + path
        );
    }

    return text;
}


// ============================================================
// LOAD ALL DATASETS
// ============================================================

std::string loadAllDatasets(
    const std::vector<std::string>& paths
)
{
    if (paths.empty()) {

        throw std::runtime_error(
            "No datasets configured"
        );
    }

    std::string text;

    for (const auto& path : paths) {

        const std::string dataset =
            loadText(path);

        if (!text.empty()) {
            text += "\n";
        }

        text += dataset;
    }

    return text;
}


// ============================================================
// CREATE INPUT TENSOR
// ============================================================

Tensor createTensor(
    const std::vector<std::size_t>& tokens
)
{
    if (tokens.empty()) {

        throw std::runtime_error(
            "Cannot create tensor from empty token list"
        );
    }

    Tensor tensor({
        tokens.size()
    });

    for (
        std::size_t i = 0;
        i < tokens.size();
        ++i
    )
    {
        tensor[i] =
            static_cast<float>(tokens[i]);
    }

    return tensor;
}


// ============================================================
// GRADIENT NORM
// ============================================================

float computeGradientNorm(
    const std::vector<Tensor*>& gradients
)
{
    float sumSquared = 0.0f;

    for (const auto* gradient : gradients) {

        if (gradient == nullptr) {
            continue;
        }

        for (
            std::size_t i = 0;
            i < gradient->size();
            ++i
        )
        {
            const float value =
                (*gradient)[i];

            sumSquared +=
                value * value;
        }
    }

    return std::sqrt(sumSquared);
}


// ============================================================
// GRADIENT CLIPPING
// ============================================================

void clipGradients(
    std::vector<Tensor*>& gradients,
    float maxNorm
)
{
    const float norm =
        computeGradientNorm(gradients);

    if (
        norm <= maxNorm ||
        norm == 0.0f
    ) {
        return;
    }

    const float scale =
        maxNorm / norm;

    for (auto* gradient : gradients) {

        if (gradient == nullptr) {
            continue;
        }

        Backend::instance().scale(
            gradient->data(),
            scale,
            gradient->size()
        );
    }
}


// ============================================================
// ZERO GRADIENTS
// ============================================================

void zeroGradients(
    const std::vector<Tensor*>& gradients
)
{
    for (auto* gradient : gradients) {

        if (gradient == nullptr) {
            continue;
        }

        Backend::instance().fill(
            gradient->data(),
            0.0f,
            gradient->size()
        );
    }
}


// ============================================================
// TRAIN ONE SAMPLE
// ============================================================

float trainSample(
    Brain& brain,
    CrossEntropy& lossFunction,
    const TrainingDataset::Sample& sample
)
{
    if (
        sample.input.empty() ||
        sample.target.empty()
    ) {
        throw std::runtime_error(
            "Training sample contains empty input or target"
        );
    }

    Tensor input = Tensor(sample.input);

    Tensor target = Tensor(sample.target);

    Tensor logits =
        brain.forward(input);

    const float loss =
        lossFunction.forward(
            logits,
            target
        );

    Tensor gradient =
        lossFunction.backward(
            logits,
            target
        );

    brain.backward(gradient);

    return loss;
}


// ============================================================
// OPTIMIZER STEP
// ============================================================

void updateParameters(
    Brain& brain,
    AdamW& optimizer
)
{
    auto gradients =
        brain.gradients();

    auto parameters =
        brain.parameters();

    if (
        parameters.size() !=
        gradients.size()
    ) {
        throw std::runtime_error(
            "Parameter/gradient count mismatch"
        );
    }

    for (
        std::size_t i = 0;
        i < parameters.size();
        ++i
    )
    {
        if (
            parameters[i] == nullptr ||
            gradients[i] == nullptr
        ) {
            throw std::runtime_error(
                "Null parameter or gradient"
            );
        }

        optimizer.step(
            *parameters[i],
            *gradients[i]
        );
    }

    zeroGradients(gradients);
}


// ============================================================
// GENERATE TEXT
// ============================================================

std::string generateText(
    Brain& brain,
    Tokenizer& tokenizer,
    const std::string& prompt,
    std::size_t generationLength,
    float temperature,
    std::size_t topK,
    float topP
)
{
    if (prompt.empty()) {

        throw std::runtime_error(
            "Prompt cannot be empty"
        );
    }

    const auto promptTokens =
        tokenizer.encode(prompt);

    if (promptTokens.empty()) {

        throw std::runtime_error(
            "Prompt generated no tokens"
        );
    }

    Tensor context =
        createTensor(promptTokens);

    Tensor generated =
        brain.generate(
            context,
            generationLength,
            temperature,
            topK,
            topP
        );

    std::vector<std::size_t> tokens;

    tokens.reserve(
        generated.size()
    );

    for (
        std::size_t i = 0;
        i < generated.size();
        ++i
    )
    {
        tokens.push_back(
            static_cast<std::size_t>(
                generated[i]
            )
        );
    }

    return tokenizer.decode(tokens);
}


// ============================================================
// TEST GENERATION
// ============================================================

void testGeneration(
    Brain& brain,
    Tokenizer& tokenizer,
    const TrainingConfig& config,
    const std::string& prompt,
    std::size_t sampleNumber
)
{
    if (prompt.empty()) {
        return;
    }
    
    const std::string generated =
        generateText(
            brain,
            tokenizer,
            prompt,
            config.generationLength,
            config.temperature,
            config.topK,
            config.topP
        );

    std::cout
        << "\n"
        << "========================================\n"
        << "           GENERATION TEST\n"
        << "========================================\n"
        << "Training sample: "
        << sampleNumber
        << "\n"
        << "Temperature:     "
        << config.temperature
        << "\n"
        << "Top-K:           "
        << config.topK
        << "\n"
        << "Top-P:           "
        << config.topP
        << "\n"
        << "Length:          "
        << config.generationLength
        << "\n"
        << "----------------------------------------\n"
        << "PROMPT\n"
        << "----------------------------------------\n"
        << prompt
        << "\n"
        << "----------------------------------------\n"
        << "GENERATED\n"
        << "----------------------------------------\n"
        << generated
        << "\n"
        << "========================================\n\n";    
}


// ============================================================
// CHAT
// ============================================================

void runChat(
    Brain& brain,
    Tokenizer& tokenizer,
    const TrainingConfig& config
)
{
    brain.setDropout(0.0f);
    brain.setTrainingMode(false);

    std::cout
        << "\n========================================\n"
        << "              SDA CHAT\n"
        << "========================================\n"
        << "Type /exit to quit.\n"
        << "========================================\n\n";

    std::string prompt;

    while (true) {

        std::cout << "You: ";

        if (!std::getline(
                std::cin,
                prompt
            ))
        {
            break;
        }

        if (prompt == "/exit") {
            break;
        }

        if (prompt.empty()) {
            continue;
        }

        try {

            const std::string generated =
                generateText(
                    brain,
                    tokenizer,
                    prompt,
                    config.generationLength,
                    config.temperature,
                    config.topK,
                    config.topP
                );

            std::cout
                << "\nSDA: "
                << generated
                << "\n\n";

        }
        catch (
            const std::exception& exception
        )
        {
            std::cerr
                << "Generation error: "
                << exception.what()
                << "\n";
        }
    }
}


// ============================================================
// TRAINING LOOP
//
// Cada dataset é treinado separadamente.
//
// Epoch 1
//   Dataset 1 -> samples
//   Dataset 2 -> samples
//   Dataset 3 -> samples
//
// Epoch 2
//   Dataset 1 -> samples
//   Dataset 2 -> samples
//   Dataset 3 -> samples
// ============================================================

void train(
    Brain& brain,
    Tokenizer& tokenizer,
    std::vector<TrainingDataset>& datasets,
    const TrainingConfig& config
)
{
    if (datasets.empty()) {

        throw std::runtime_error(
            "No training datasets available"
        );
    }

    CrossEntropy lossFunction;

    AdamW optimizer(
        config.learningRate,
        0.9f,
        0.999f,
        1e-8f,
        0.01f
    );


    // ========================================================
    // CALCULATE TRAINING SIZE
    //
    // maxSamples é por dataset.
    // ========================================================

    std::size_t totalSamplesPerEpoch = 0;

    std::vector<std::size_t> samplesPerDataset;

    samplesPerDataset.reserve(
        datasets.size()
    );

    for (
        const auto& dataset : datasets
    )
    {
        const std::size_t samples =
            std::min(
                config.maxSamples,
                dataset.size()
            );

        samplesPerDataset.push_back(
            samples
        );

        totalSamplesPerEpoch +=
            samples;
    }

    if (totalSamplesPerEpoch == 0) {

        throw std::runtime_error(
            "No samples available for training"
        );
    }


    // ========================================================
    // STEPS
    // ========================================================

    std::size_t stepsPerEpoch = 0;

    for (
        const std::size_t samples :
        samplesPerDataset
    )
    {
        stepsPerEpoch +=
            (
                samples +
                config.batchSize -
                1
            ) /
            config.batchSize;
    }

    const std::size_t totalSteps =
        stepsPerEpoch *
        config.epochs;

    const std::size_t totalSamples =
        totalSamplesPerEpoch *
        config.epochs;

    const std::size_t warmupSteps =
        std::max<std::size_t>(
            1,
            totalSteps / 10
        );


    // ========================================================
    // GLOBAL STATE
    // ========================================================

    std::size_t globalSample = 0;
    std::size_t globalStep = 0;

    float bestLoss = 1e9f;


    // ========================================================
    // TRAINING INFO
    // ========================================================
    voice.speak("Iniciando treinamento");
    std::cout
        << "\n========================================\n"
        << "           TRAINING STARTED\n"
        << "========================================\n"
        << "Datasets:        "
        << datasets.size()
        << "\n"
        << "Epochs:          "
        << config.epochs
        << "\n"
        << "Samples/Epoch:   "
        << totalSamplesPerEpoch
        << "\n"
        << "Total Samples:   "
        << totalSamples
        << "\n"
        << "Batch Size:      "
        << config.batchSize
        << "\n"
        << "Steps/Epoch:     "
        << stepsPerEpoch
        << "\n"
        << "Total Steps:     "
        << totalSteps
        << "\n"
        << "Warmup Steps:    "
        << warmupSteps
        << "\n"
        << "========================================\n";


    // ========================================================
    // EPOCH
    // ========================================================

    for (
        std::size_t epoch = 0;
        epoch < config.epochs;
        ++epoch
    )
    {
        float epochLoss = 0.0f;

        std::size_t epochSamples = 0;


        const std::size_t epochsRemaining =
            config.epochs -
            epoch -
            1;


        voice.speak(std::format("Na geração {}", epoch + 1));
        std::cout
            << "\n========================================\n"
            << "EPOCH "
            << (epoch + 1)
            << "/"
            << config.epochs
            << "\n"
            << "========================================\n"
            << "Epochs remaining: "
            << epochsRemaining
            << "\n"
            << "Samples this epoch: "
            << totalSamplesPerEpoch
            << "\n"
            << "Samples remaining after epoch: "
            << (
                epochsRemaining *
                totalSamplesPerEpoch
            )
            << "\n"
            << "========================================\n";


        // ====================================================
        // DATASETS
        // ====================================================

        for (
            std::size_t datasetIndex = 0;
            datasetIndex < datasets.size();
            ++datasetIndex
        )
        {
            auto& dataset =
                datasets[datasetIndex];

            const std::size_t samplesThisDataset =
                samplesPerDataset[datasetIndex];

            if (samplesThisDataset == 0) {
                continue;
            }


            std::cout
                << "\n----------------------------------------\n"
                << "DATASET "
                << (datasetIndex + 1)
                << "/"
                << datasets.size()
                << "\n"
                << "Samples: "
                << samplesThisDataset
                << "\n"
                << "----------------------------------------\n";


            // =================================================
            // BATCHES
            // =================================================

            for (
                std::size_t start = 0;
                start < samplesThisDataset;
                start += config.batchSize
            )
            {
                const std::size_t currentBatchSize =
                    std::min(
                        config.batchSize,
                        samplesThisDataset - start
                    );

                float batchLoss = 0.0f;


                // =============================================
                // SAMPLES
                // =============================================

                for (
                    std::size_t b = 0;
                    b < currentBatchSize;
                    ++b
                )
                {
                    const std::size_t index =
                        start + b;

                    const auto sample =
                        dataset.sample(index);

                    const float loss =
                        trainSample(
                            brain,
                            lossFunction,
                            sample
                        );

                    batchLoss += loss;
                    epochLoss += loss;

                    ++epochSamples;
                    ++globalSample;
                }


                // =============================================
                // GRADIENT CLIPPING
                // =============================================

                auto gradients =
                    brain.gradients();

                clipGradients(
                    gradients,
                    config.maxGradientNorm
                );


                // =============================================
                // LEARNING RATE
                // =============================================

                const std::size_t currentStep =
                    globalStep + 1;

                const float lr =
                    computeLearningRate(
                        currentStep,
                        warmupSteps,
                        totalSteps,
                        config.learningRate
                    );

                optimizer.setLearningRate(lr);


                // =============================================
                // UPDATE
                // =============================================

                updateParameters(
                    brain,
                    optimizer
                );

                ++globalStep;


                // =============================================
                // METRICS
                // =============================================

                const float averageBatchLoss =
                    batchLoss /
                    static_cast<float>(
                        currentBatchSize
                    );

                const std::size_t samplesRemaining =
                    totalSamples -
                    globalSample;

                const std::size_t samplesRemainingEpoch =
                    totalSamplesPerEpoch -
                    epochSamples;

                const double progress =
                    (
                        static_cast<double>(
                            globalSample
                        ) /
                        static_cast<double>(
                            totalSamples
                        )
                    ) *
                    100.0;


                // =============================================
                // LOG
                // =============================================

                std::cout
                    << "\n"
                    << "[TRAINING] "

                    << "Epoch "
                    << (epoch + 1)
                    << "/"
                    << config.epochs

                    << " | Epochs remaining: "
                    << epochsRemaining

                    << " | Dataset "
                    << (datasetIndex + 1)
                    << "/"
                    << datasets.size()

                    << " | Sample "
                    << globalSample
                    << "/"
                    << totalSamples

                    << " | Remaining: "
                    << samplesRemaining

                    << " | Epoch remaining: "
                    << samplesRemainingEpoch

                    << " | Step "
                    << globalStep
                    << "/"
                    << totalSteps

                    << " | Progress: "
                    << progress
                    << "%"

                    << " | Loss: "
                    << averageBatchLoss

                    << " | LR: "
                    << lr

                    << "\n";


                // =============================================
                // GENERATION TEST
                //
                // O update já aconteceu.
                // =============================================

                if (
                    config.testInterval > 0 &&
                    globalSample %
                    config.testInterval == 0
                )
                {
                    brain.setDropout(0.0f);
                    brain.setTrainingMode(false);

                    testGeneration(
                        brain,
                        tokenizer,
                        config,
                        "Esta edição da Bíblia Sagrada ",
                        globalSample
                    );

                    brain.setTrainingMode(true);
                }
            }
        }


        // ====================================================
        // EPOCH RESULT
        // ====================================================

        if (epochSamples == 0) {
            continue;
        }

        const float averageLoss =
            epochLoss /
            static_cast<float>(
                epochSamples
            );


        std::cout
            << "\n========================================\n"
            << "EPOCH "
            << (epoch + 1)
            << " COMPLETED\n"
            << "========================================\n"
            << "Epoch Loss:        "
            << averageLoss
            << "\n"
            << "Samples Processed: "
            << epochSamples
            << "\n"
            << "Samples Remaining: "
            << (
                totalSamples -
                globalSample
            )
            << "\n"
            << "Epochs Remaining:  "
            << epochsRemaining
            << "\n"
            << "Global Progress:   "
            << (
                static_cast<double>(
                    globalSample
                ) /
                static_cast<double>(
                    totalSamples
                ) *
                100.0
            )
            << "%\n";


        if (averageLoss < bestLoss) {

            bestLoss =
                averageLoss;

            std::cout
                << "New Best Loss:     "
                << bestLoss
                << "\n";
        }

        std::cout
            << "========================================\n";
    }


    // ========================================================
    // TRAINING COMPLETED
    // ========================================================

    std::cout
        << "\n========================================\n"
        << "       TRAINING COMPLETED\n"
        << "========================================\n"
        << "Total Samples: "
        << globalSample
        << "/"
        << totalSamples
        << "\n"
        << "Total Steps:   "
        << globalStep
        << "/"
        << totalSteps
        << "\n"
        << "Best Loss:     "
        << bestLoss
        << "\n"
        << "========================================\n";
}


// ============================================================
// MAIN
// ============================================================

int main(
    int argc,
    char* argv[]
)
{
    try {

        // ====================================================
        // CONFIG
        // ====================================================

        const TrainingConfig config;


        // ====================================================
        // DATASETS
        // ====================================================

        const std::vector<std::string> datasetPaths{
            "datasets/biblia.txt",
            
        };


        // ====================================================
        // CLI
        // ====================================================

        bool chatMode = false;

        std::string cliPrompt;

        if (argc >= 2) {

            const std::string command =
                argv[1];

            if (command == "runchat") {

                chatMode = true;
            }
            else {

                std::cout
                    << "Usage:\n"
                    << "  ./sda\n"
                    << "  ./sda runchat\n"
                    << "  ./sda runchat \"your prompt\"\n";

                return 1;
            }
        }


        if (argc >= 3 && chatMode) {

            for (
                int i = 2;
                i < argc;
                ++i
            )
            {
                if (!cliPrompt.empty()) {
                    cliPrompt += " ";
                }

                cliPrompt += argv[i];
            }
        }


        // ====================================================
        // HEADER
        // ====================================================

        std::cout
            << "========================================\n"
            << "              SDA TRAINING\n"
            << "========================================\n\n";


        // ====================================================
        // GPU
        // ====================================================

        std::cout
            << "[1/5] Initializing GPU...\n";

        if (
            !Backend::instance().initialize()
        )
        {
            throw std::runtime_error(
                "Failed to initialize GPU/OpenCL"
            );
        }


        // ====================================================
        // LOAD DATASETS
        // ====================================================

        std::cout
            << "\n[2/5] Loading datasets...\n";

        for (
            std::size_t i = 0;
            i < datasetPaths.size();
            ++i
        )
        {
            std::cout
                << "Dataset "
                << (i + 1)
                << ": "
                << datasetPaths[i]
                << "\n";
        }

        const std::string allText =
            loadAllDatasets(
                datasetPaths
            );

        std::cout
            << "Total characters: "
            << allText.size()
            << "\n";


        // ====================================================
        // TOKENIZER
        // ====================================================

        std::cout
            << "\n[3/5] Training tokenizer...\n";

        Tokenizer tokenizer(
            config.vocabularySize
        );

        tokenizer.train(
            allText
        );

        std::cout
            << "Vocabulary: "
            << tokenizer.vocabularySize()
            << "\n";


        // ====================================================
        // TRAINING DATASETS
        // ====================================================

        std::vector<TrainingDataset> datasets;

        datasets.reserve(
            datasetPaths.size()
        );

        for (
            const auto& path :
            datasetPaths
        )
        {
            std::cout
                << "Preparing: "
                << path
                << "\n";

            datasets.emplace_back(
                path,
                tokenizer,
                config.sequenceLength
            );
        }


        std::size_t totalDatasetSamples = 0;

        for (
            std::size_t i = 0;
            i < datasets.size();
            ++i
        )
        {
            std::cout
                << "Dataset "
                << (i + 1)
                << " samples: "
                << datasets[i].size()
                << "\n";

            totalDatasetSamples +=
                datasets[i].size();
        }

        if (
            totalDatasetSamples == 0
        )
        {
            throw std::runtime_error(
                "Training datasets are empty"
            );
        }


        // ====================================================
        // BRAIN
        // ====================================================

        std::cout
            << "\n[4/5] Creating SDA Brain...\n";

        Brain brain(
            tokenizer.vocabularySize(),
            config.embeddingDimension,
            config.hiddenDimension,
            config.numberOfLayers,
            config.numberOfHeads
        );

        brain.setDropout(
            0.1f
        );

        brain.setTrainingMode(
            true
        );

        std::cout
            << "Parameters: "
            << brain.parameterCount()
            << "\n";


        // ====================================================
        // TRAIN
        // ====================================================

        std::cout
            << "\n[5/5] Starting training...\n";

        train(
            brain,
            tokenizer,
            datasets,
            config
        );


        // ====================================================
        // INFERENCE MODE
        // ====================================================

        brain.setDropout(
            0.0f
        );

        brain.setTrainingMode(
            false
        );


        // ====================================================
        // CHAT MODE
        // ====================================================

        if (chatMode) {

            if (!cliPrompt.empty()) {

                testGeneration(
                    brain,
                    tokenizer,
                    config,
                    cliPrompt,
                    0
                );

            }
            else {

                runChat(
                    brain,
                    tokenizer,
                    config
                );
            }
        }


        // ====================================================
        // FINAL GENERATION
        // ====================================================

        else {

            std::cout
                << "\n========================================\n"
                << "       FINAL GENERATION\n"
                << "========================================\n";

            testGeneration(
                brain,
                tokenizer,
                config,
                "A causa unica do movimento",
                config.maxSamples
            );
        }


        // ====================================================
        // SHUTDOWN
        // ====================================================

        Backend::instance().shutdown();

        std::cout
            << "\nSDA completed successfully.\n";

        return 0;
    }
    catch (
        const std::exception& exception
    )
    {
        std::cerr
            << "\nSDA error: "
            << exception.what()
            << "\n";

        Backend::instance().shutdown();

        return 1;
    }
}
#endif