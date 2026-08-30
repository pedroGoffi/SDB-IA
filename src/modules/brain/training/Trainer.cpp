#include "modules/brain/training/Trainer.hpp"

#include <iostream>
#include <stdexcept>

Trainer::Trainer(
    Brain& brain,
    TrainingDataset& dataset,
    CrossEntropy& lossFunction,
    AdamW& optimizer
)
    : brain_(brain),
      dataset_(dataset),
      lossFunction_(lossFunction),
      optimizer_(optimizer)
{
}

void Trainer::train(
    std::size_t epochs,
    std::size_t maxSamples
)
{
    if (epochs == 0) {
        throw std::invalid_argument(
            "Trainer epochs must be greater than zero"
        );
    }

    if (dataset_.empty()) {
        throw std::invalid_argument(
            "Trainer dataset cannot be empty"
        );
    }

    const std::size_t samplesPerEpoch =
        maxSamples == 0
            ? dataset_.size()
            : std::min(
                maxSamples,
                dataset_.size()
            );

    for (std::size_t epoch = 0;
         epoch < epochs;
         ++epoch) {

        float totalLoss = 0.0f;

        std::cout
            << "Epoch "
            << (epoch + 1)
            << "/"
            << epochs
            << "\n";

        for (std::size_t i = 0;
             i < samplesPerEpoch;
             ++i) {

            const auto& sample =
                dataset_.sample(i);

            /*
             * ----------------------------------------
             * Forward
             * ----------------------------------------
             */

            Tensor logits =
                brain_.forward(
                    sample.input
                );

            /*
             * ----------------------------------------
             * Loss
             * ----------------------------------------
             */

            const float loss =
                lossFunction_.forward(
                    logits,
                    sample.target
                );

            totalLoss += loss;

            /*
             * ----------------------------------------
             * Loss backward
             * ----------------------------------------
             */

            Tensor lossGradient =
                lossFunction_.backward(
                    logits,
                    sample.target
                );

            /*
             * ----------------------------------------
             * Brain backward
             * ----------------------------------------
             */

            brain_.backward(
                lossGradient
            );

            /*
             * ----------------------------------------
             * Optimizer
             * ----------------------------------------
             */

            auto parameters =
                brain_.parameters();

            auto gradients =
                brain_.gradients();

            if (parameters.size() !=
                gradients.size()) {

                throw std::runtime_error(
                    "Brain parameter/gradient count mismatch"
                );
            }

            for (std::size_t parameterIndex = 0;
                 parameterIndex < parameters.size();
                 ++parameterIndex) {

                if (parameters[parameterIndex] == nullptr ||
                    gradients[parameterIndex] == nullptr) {

                    throw std::runtime_error(
                        "Null parameter or gradient"
                    );
                }

                optimizer_.step(
                    *parameters[parameterIndex],
                    *gradients[parameterIndex]
                );
            }

            /*
             * ----------------------------------------
             * Progress
             * ----------------------------------------
             */

            if (true) {

                const float averageLoss =
                    totalLoss /
                    static_cast<float>(i + 1);

                std::cout
                    << "Sample "
                    << (i + 1)
                    << "/"
                    << samplesPerEpoch
                    << " | Loss: "
                    << loss
                    << " | Avg: "
                    << averageLoss
                    << "\n";
            }
        }

        const float averageLoss =
            totalLoss /
            static_cast<float>(samplesPerEpoch);

        std::cout
            << "Epoch "
            << (epoch + 1)
            << " completed"
            << " | Average loss: "
            << averageLoss
            << "\n\n";
    }
}