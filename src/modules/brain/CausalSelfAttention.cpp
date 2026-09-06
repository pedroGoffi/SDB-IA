#include "modules/brain/CausalSelfAttention.hpp"
#include "backend/Backend.hpp"
#include "utils/RandomSeed.hpp"

#include <CL/cl.h>
#include <cmath>
#include <print>
#include <random>

CausalSelfAttention::CausalSelfAttention(
    std::size_t dimension,
    std::size_t numberOfHeads
)
    : dimension_(dimension)
    , numberOfHeads_(numberOfHeads)
    , queryWeights_({dimension, dimension})
    , keyWeights_({dimension, dimension})
    , valueWeights_({dimension, dimension})
    , outputWeights_({dimension, dimension})
    , queryGradients_({dimension, dimension})
    , keyGradients_({dimension, dimension})
    , valueGradients_({dimension, dimension})
    , outputGradients_({dimension, dimension})
{
    const float scale = std::sqrt(2.0f / static_cast<float>(dimension));
    std::mt19937 gen = makeGenerator();
    std::normal_distribution<float> dist(0.0f, scale);

    for (std::size_t i = 0; i < queryWeights_.size(); ++i) queryWeights_[i] = dist(gen);
    for (std::size_t i = 0; i < keyWeights_.size(); ++i)   keyWeights_[i]   = dist(gen);
    for (std::size_t i = 0; i < valueWeights_.size(); ++i) valueWeights_[i] = dist(gen);
    for (std::size_t i = 0; i < outputWeights_.size(); ++i) outputWeights_[i] = dist(gen);

    queryGradients_.fill(0.0f);
    keyGradients_.fill(0.0f);
    valueGradients_.fill(0.0f);
    outputGradients_.fill(0.0f);
}

std::size_t CausalSelfAttention::dimension() const noexcept
{
    return dimension_;
}

std::size_t CausalSelfAttention::numberOfHeads() const noexcept
{
    return numberOfHeads_;
}

void CausalSelfAttention::setDropout(float probability) noexcept
{
    dropoutProbability_ = probability;
}

// ============================================================
// FORWARD - armazena Q, K, V e scores para backward
// ============================================================
Tensor CausalSelfAttention::forward(const Tensor& input)
{
    const std::size_t seqLen = input.shape()[0];
    const std::size_t headDim = dimension_ / numberOfHeads_;
    Backend& gpu = Backend::instance();
    
    
    gpu.ensureDevice(const_cast<Tensor&>(input));    
    gpu.ensureDevice(queryWeights_);
    gpu.ensureDevice(keyWeights_);
    gpu.ensureDevice(valueWeights_);
    gpu.ensureDevice(outputWeights_);
    
    // 1. Q, K, V projections via GEMM (na GPU)
    Tensor Q({
        seqLen, 
        dimension_    
    });

    Tensor K({
        seqLen, 
        dimension_
    });

    Tensor V({
        seqLen, 
        dimension_
    });

    gpu.ensureDevice(Q);
    gpu.ensureDevice(K);
    gpu.ensureDevice(V);
    
        
    gpu.gemm(input.deviceData(), queryWeights_.deviceData(), Q.deviceData(), seqLen, dimension_, dimension_);
    gpu.gemm(input.deviceData(), keyWeights_.deviceData(),   K.deviceData(), seqLen, dimension_, dimension_);
    gpu.gemm(input.deviceData(), valueWeights_.deviceData(),  V.deviceData(), seqLen, dimension_, dimension_);

    // 2. Multi-head attention: processa cada head
    Tensor attentionOutput({seqLen, dimension_});
    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));

    // Armazena scores de cada head para backward
    scoresPerHead_.clear();
    scoresPerHead_.reserve(numberOfHeads_);

    for (
        std::size_t h = 0; 
        h < numberOfHeads_; 
        ++h
    ) {
        const std::size_t hOffset = h * headDim;

        // Extrai Q_h, K_h, V_h para esta head
        Tensor qHead({seqLen, headDim});
        Tensor kHead({seqLen, headDim});
        Tensor vHead({seqLen, headDim});

        // Usa kernels GPU para extrair
        // Como extractHead espera cl_mem, precisamos dos dados na GPU
        // Mas nossos Tensor usam CPU... vamos fazer na CPU por enquanto
        // e otimizar depois com Tensor persistente na GPU
        gpu.download(Q);
        gpu.download(K);
        gpu.download(V);

        for (std::size_t s = 0; s < seqLen; ++s) {
            for (std::size_t d = 0; d < headDim; ++d) {
                qHead[s * headDim + d] = Q[s * dimension_ + hOffset + d];
                kHead[s * headDim + d] = K[s * dimension_ + hOffset + d];
                vHead[s * headDim + d] = V[s * dimension_ + hOffset + d];
            }
        }

        gpu.upload(qHead);
        gpu.upload(kHead);
        gpu.upload(vHead);

        // Scores = Q_h @ K_h^T  (na GPU)
        Tensor scores({seqLen, seqLen});
        gpu.attentionScores(qHead.deviceData(), kHead.deviceData(), scores.deviceData(), seqLen, headDim, scale);

        gpu.ensureDevice(scores);

        // Aplica causal mask (na GPU)
        gpu.causalMask(scores.deviceData(), seqLen);

        // Softmax causal (na GPU)
        gpu.softmaxCausal(scores.deviceData(), seqLen);

        // Armazena scores para backward
        scoresPerHead_.push_back(std::move(scores));

        // Output = scores @ V_h  (na GPU)
        Tensor headOut({seqLen, headDim});
        gpu.ensureDevice(headOut);
        gpu.attentionOutput(scores.deviceData(), vHead.deviceData(), headOut.deviceData(), seqLen, headDim);

        gpu.download(headOut);
        gpu.download(attentionOutput);
        // Coloca de volta no attentionOutput
        for (std::size_t s = 0; s < seqLen; ++s) {
            for (std::size_t d = 0; d < headDim; ++d) {
                attentionOutput[s * dimension_ + hOffset + d] = headOut[s * headDim + d];
            }
        }

        gpu.upload(attentionOutput);
    }

    // 3. Output projection (na GPU)
    Tensor output({seqLen, dimension_});
    gpu.ensureDevice(output);
    gpu.gemm(attentionOutput.deviceData(), outputWeights_.deviceData(), output.deviceData(), seqLen, dimension_, dimension_);

    // 4. Dropout (na GPU)
    if (dropoutProbability_ > 0.0f && dropoutProbability_ < 1.0f) {
        static thread_local unsigned int seed = 1000;
        gpu.dropout(output.deviceData(), output.size(), dropoutProbability_, seed++);
    }

    // Armazena estados para backward
    inputState_ = std::move(
        const_cast<Tensor&>(input)
    );

    qState_ = std::move(Q);
    kState_ = std::move(K);
    vState_ = std::move(V);
    attentionOutputState_ = std::move(attentionOutput);

    return output;
}

// ============================================================
// BACKWARD COMPLETO - todas as operações na GPU
// ============================================================
Tensor CausalSelfAttention::backward(const Tensor& gradient)
{
    const std::size_t seqLen = gradient.shape()[0];
    const std::size_t headDim = dimension_ / numberOfHeads_;
    Backend& gpu = Backend::instance();

    // 1. Gradiente dos pesos de output: dW_out = attentionOutput^T @ gradient
    //    GEMM: A=attnOut[seqLen x dim], B=grad[seqLen x dim]
    //    C = A^T @ B  [dim x dim]
    gpu.gemm(
        attentionOutputState_.value().deviceData(),
        gradient.deviceData(),
        outputGradients_.deviceData(),
        dimension_, dimension_, seqLen,
        1.0f, 1.0f,  // accumulate
        true, false
    );

    // 2. Propaga gradiente para attentionOutput: dAttnOut = gradient @ W_out^T
    //    [seqLen x dim] = [seqLen x dim] @ [dim x dim]^T
    Tensor dAttnOut({seqLen, dimension_});
    gpu.gemm(
        gradient.deviceData(),
        outputWeights_.deviceData(),
        dAttnOut.deviceData(),
        seqLen, dimension_, dimension_,
        1.0f, 0.0f,
        false, true
    );

    // 3. Backprop through multi-head attention (cada head)
    Tensor dQ({seqLen, dimension_});
    Tensor dK({seqLen, dimension_});
    Tensor dV({seqLen, dimension_});
    dQ.fill(0.0f);
    dK.fill(0.0f);
    dV.fill(0.0f);

    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));

    for (std::size_t h = 0; h < numberOfHeads_; ++h) {
        const std::size_t hOffset = h * headDim;

        // Extrai dAttnOut_h, Q_h, K_h, V_h para esta head
        Tensor dAttnOut_h({seqLen, headDim});
        Tensor qHead({seqLen, headDim});
        Tensor kHead({seqLen, headDim});
        Tensor vHead({seqLen, headDim});

        for (std::size_t s = 0; s < seqLen; ++s) {
            for (std::size_t d = 0; d < headDim; ++d) {
                dAttnOut_h[s * headDim + d] = dAttnOut[s * dimension_ + hOffset + d];
                qHead[s * headDim + d] = qState_.value()[s * dimension_ + hOffset + d];
                kHead[s * headDim + d] = kState_.value()[s * dimension_ + hOffset + d];
                vHead[s * headDim + d] = vState_.value()[s * dimension_ + hOffset + d];
            }
        }

        const Tensor& scores = scoresPerHead_[h];

        // 3a. dV_h = scores^T @ dAttnOut_h  (na GPU)
        Tensor dV_h({seqLen, headDim});
        gpu.attentionBackwardDV(scores.deviceData(), dAttnOut_h.deviceData(), dV_h.deviceData(), seqLen, headDim);

        // 3b. dScores_h = dAttnOut_h @ V_h^T  (na GPU via GEMM)
        //     [seqLen x seqLen] = [seqLen x headDim] @ [headDim x seqLen]
        Tensor dScores({seqLen, seqLen});
        gpu.gemm(
            dAttnOut_h.deviceData(), vHead.deviceData(), dScores.deviceData(),
            seqLen, seqLen, headDim,
            1.0f, 0.0f,
            false, true
        );

        // 3c. Aplica softmax backward (na GPU)
        Tensor dScoresSoftmax({seqLen, seqLen});
        gpu.softmaxBackward(scores.deviceData(), dScores.deviceData(), dScoresSoftmax.deviceData(), seqLen);

        // 3d. dQ_h = dScores @ K_h  (na GPU)
        Tensor dQ_h({seqLen, headDim});
        gpu.attentionBackwardDQ(dScoresSoftmax.deviceData(), kHead.deviceData(), dQ_h.deviceData(), seqLen, headDim, scale);

        // 3e. dK_h = dScores^T @ Q_h  (na GPU)
        Tensor dK_h({seqLen, headDim});
        gpu.attentionBackwardDK(dScoresSoftmax.deviceData(), qHead.deviceData(), dK_h.deviceData(), seqLen, headDim, scale);

        // 3f. Assemble dQ, dK, dV de volta
        for (std::size_t s = 0; s < seqLen; ++s) {
            for (std::size_t d = 0; d < headDim; ++d) {
                dQ[s * dimension_ + hOffset + d] += dQ_h[s * headDim + d];
                dK[s * dimension_ + hOffset + d] += dK_h[s * headDim + d];
                dV[s * dimension_ + hOffset + d] += dV_h[s * headDim + d];
            }
        }
    }

    // 4. Backprop through Q, K, V projections (na GPU via GEMM)
    // dW_Q = input^T @ dQ
    gpu.gemm(
        inputState_.value().deviceData(), dQ.deviceData(), queryGradients_.deviceData(),
        dimension_, dimension_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    // dW_K = input^T @ dK
    gpu.gemm(
        inputState_.value().deviceData(), dK.deviceData(), keyGradients_.deviceData(),
        dimension_, dimension_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    // dW_V = input^T @ dV
    gpu.gemm(
        inputState_.value().deviceData(), dV.deviceData(), valueGradients_.deviceData(),
        dimension_, dimension_, seqLen,
        1.0f, 1.0f,
        true, false
    );

    // 5. dInput = dQ @ W_Q^T + dK @ W_K^T + dV @ W_V^T
    Tensor dInput({seqLen, dimension_});
    dInput.fill(0.0f);

    Tensor temp({seqLen, dimension_});

    // dQ @ W_Q^T
    gpu.gemm(
        dQ.deviceData(), queryWeights_.deviceData(), temp.deviceData(),
        seqLen, dimension_, dimension_,
        1.0f, 0.0f,
        false, true
    );
    gpu.accumulate(dInput.deviceData(), temp.deviceData(), dInput.size());

    // dK @ W_K^T
    gpu.gemm(
        dK.deviceData(), keyWeights_.deviceData(), temp.deviceData(),
        seqLen, dimension_, dimension_,
        1.0f, 0.0f,
        false, true
    );
    gpu.accumulate(dInput.deviceData(), temp.deviceData(), dInput.size());

    // dV @ W_V^T
    gpu.gemm(
        dV.deviceData(), valueWeights_.deviceData(), temp.deviceData(),
        seqLen, dimension_, dimension_,
        1.0f, 0.0f,
        false, true
    );
    gpu.accumulate(dInput.deviceData(), temp.deviceData(), dInput.size());

    return dInput;
}

std::vector<Tensor*> CausalSelfAttention::parameters() noexcept
{
    return { &queryWeights_, &keyWeights_, &valueWeights_, &outputWeights_ };
}

std::vector<Tensor*> CausalSelfAttention::gradients() noexcept
{
    return { &queryGradients_, &keyGradients_, &valueGradients_, &outputGradients_ };
}