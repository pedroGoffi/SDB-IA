#pragma once

#include "backend/math/Tensor.hpp"
#include <CL/cl.h>
#include <clblast.h>

#include <cstddef>
#include <mutex>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

struct GpuBuffer {
    cl_mem buffer = nullptr;
    std::size_t size = 0;
    std::size_t bytes = 0;

    GpuBuffer() = default;
    GpuBuffer(cl_mem buf, std::size_t sz, std::size_t b)
        : buffer(buf), size(sz), bytes(b) {}
};

class Backend {
public:
    static Backend& instance();

    bool initialize(const std::string& kernelPath = "./src/backend/kernel.cl");
    void shutdown();
    bool isInitialized() const noexcept;

    // --- Buffer Management ---
    GpuBuffer allocate(std::size_t numFloats);
    GpuBuffer allocateInt(std::size_t numInts);
    void release(GpuBuffer& buf);
    void write(const GpuBuffer& buf, const void* data);
    void write(const GpuBuffer& buf, const void* data, std::size_t offset, std::size_t bytes);
    void read(const GpuBuffer& buf, void* data);
    void read(const GpuBuffer& buf, void* data, std::size_t offset, std::size_t bytes);

    // --- CLBlast GEMM ---
    void gemm(
        cl_mem A, cl_mem B, cl_mem C,
        std::size_t M, std::size_t N, std::size_t K,
        float alpha = 1.0f, float beta = 0.0f,
        bool transA = false, bool transB = false
    );

    // --- Activation ---
    void gelu(cl_mem data, std::size_t size);
    void gelu(float* data, std::size_t size);
    void geluDerivative(cl_mem data, std::size_t size);
    void geluDerivative(float* data, std::size_t size);

    // --- Dropout ---
    void dropout(cl_mem data, std::size_t size, float probability, unsigned int seed);
    void dropout(float* data, std::size_t size, float probability, unsigned int seed);

    // --- Softmax ---
    void softmax(cl_mem data, std::size_t rows, std::size_t cols);
    void softmax(float* data, std::size_t rows, std::size_t cols);
    void softmaxCausal(cl_mem data, std::size_t seqLen);
    void softmaxCausal(float* data, std::size_t seqLen);
    void softmaxBackward(cl_mem scores, cl_mem dOutput, cl_mem dScores, std::size_t seqLen);

    // --- LayerNorm ---
    void layerNormForward(
        cl_mem input, cl_mem output,
        cl_mem gamma, cl_mem beta,
        std::size_t rows, std::size_t cols
    );
    void layerNormForward(
        const float* input, float* output,
        const float* gamma, const float* beta,
        std::size_t rows, std::size_t cols
    );
    void layerNormBackward(
        cl_mem input, cl_mem gradOutput, cl_mem gradInput,
        cl_mem gradGamma, cl_mem gradBeta,
        cl_mem gamma,
        std::size_t rows, std::size_t cols
    );
    void layerNormBackward(
        const float* input, const float* gradOutput, float* gradInput,
        float* gradGamma, float* gradBeta,
        const float* gamma,
        std::size_t rows, std::size_t cols
    );

    // --- Embedding ---
    void embeddingLookup(
        cl_mem indices, cl_mem weights, cl_mem output,
        std::size_t seqLen, std::size_t embedDim, std::size_t vocabSize
    );
    void embeddingLookup(
        const std::size_t* indices, const float* weights, float* output,
        std::size_t seqLen, std::size_t embedDim, std::size_t vocabSize
    );
    void embeddingBackward(
        cl_mem indices, cl_mem gradOutput, cl_mem gradWeights,
        std::size_t seqLen, std::size_t embedDim
    );
    void embeddingBackward(
        const std::size_t* indices, const float* gradOutput, float* gradWeights,
        std::size_t seqLen, std::size_t embedDim
    );

    // --- Cross Entropy ---
    void crossEntropyForward(
        cl_mem logits, cl_mem targets, cl_mem losses,
        std::size_t batchSize, std::size_t vocabSize
    );
    float crossEntropyForward(
        const float* logits, const std::size_t* targets,
        std::size_t batchSize, std::size_t vocabSize
    );
    void crossEntropyBackward(
        cl_mem logits, cl_mem targets, cl_mem grad,
        std::size_t batchSize, std::size_t vocabSize
    );
    void crossEntropyBackward(
        const float* logits, const std::size_t* targets, float* grad,
        std::size_t batchSize, std::size_t vocabSize
    );

    // --- AdamW ---
    void adamwStep(
        cl_mem params, cl_mem grads, cl_mem m, cl_mem v,
        std::size_t size,
        float lr, float beta1, float beta2, float eps, float weightDecay,
        std::size_t stepCount
    );
    void adamwStep(
        float* params, const float* grads, float* m, float* v,
        std::size_t size,
        float lr, float beta1, float beta2, float eps, float weightDecay,
        std::size_t stepCount
    );

    // --- Element-wise ---
    void add(cl_mem out, cl_mem a, cl_mem b, std::size_t size);
    void add(float* out, const float* a, const float* b, std::size_t size);
    void accumulate(cl_mem out, cl_mem b, std::size_t size);
    void accumulate(float* out, const float* b, std::size_t size);
    void scale(cl_mem data, float factor, std::size_t size);
    void scale(float* data, float factor, std::size_t size);
    void fill(cl_mem data, float value, std::size_t size);
    void fill(float* data, float value, std::size_t size);
    void copy(cl_mem dst, cl_mem src, std::size_t size);
    void copy(float* dst, const float* src, std::size_t size);
    void elementwiseMul(cl_mem out, cl_mem a, cl_mem b, std::size_t size);
    void elementwiseMul(float* out, const float* a, const float* b, std::size_t size);

    // --- Matmul ---
    void matmul(cl_mem A, cl_mem B, cl_mem C, std::size_t M, std::size_t N, std::size_t K);
    void matmul(const float* A, const float* B, float* C, std::size_t M, std::size_t N, std::size_t K);
    void matmulBias(cl_mem A, cl_mem B, cl_mem bias, cl_mem C, std::size_t M, std::size_t N, std::size_t K);
    void matmulBias(const float* A, const float* B, const float* bias, float* C, std::size_t M, std::size_t N, std::size_t K);

    // --- Attention ---
    void attentionScores(cl_mem Q, cl_mem K, cl_mem scores, std::size_t seqLen, std::size_t headDim, float scale);
    void attentionOutput(cl_mem scores, cl_mem V, cl_mem output, std::size_t seqLen, std::size_t headDim);
    void attentionBackwardDQ(cl_mem dScores, cl_mem K, cl_mem dQ, std::size_t seqLen, std::size_t headDim, float scale);
    void attentionBackwardDK(cl_mem dScores, cl_mem Q, cl_mem dK, std::size_t seqLen, std::size_t headDim, float scale);
    void attentionBackwardDV(cl_mem scores, cl_mem dAttnOut, cl_mem dV, std::size_t seqLen, std::size_t headDim);

    // --- Head extraction/assembly ---
    void extractHead(cl_mem input, cl_mem output, std::size_t seqLen, std::size_t numHeads, std::size_t headDim, std::size_t headIdx);
    void assembleHead(cl_mem input, cl_mem output, std::size_t seqLen, std::size_t numHeads, std::size_t headDim, std::size_t headIdx);

    // --- Causal mask ---
    void causalMask(cl_mem data, std::size_t seqLen);
    void zeroUpperTriangle(cl_mem data, std::size_t seqLen);
    
    void ensureDevice(Tensor& tensor);
    void upload(Tensor& tensor);
    void download(Tensor& tensor);
    // --- Transpose ---
    void transpose(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols);

    // --- Reduce ---
    void reduceMax(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols);
    void reduceSum(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols);

    // --- Sync ---
    void finish();

    // --- Info ---
    void printDeviceInfo();

    std::mutex& lock() noexcept;
private:
    Backend() = default;
    ~Backend();

    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    bool buildProgram(const std::string& sourcePath);
    cl_kernel getKernel(const std::string& name);

    cl_context context_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_device_id device_ = nullptr;
    bool initialized_ = false;

    std::unordered_map<std::string, cl_kernel> kernels_;

    std::vector<GpuBuffer> bufferPool_;
    std::mutex gpuMutex_;
    GpuBuffer getTempBuffer(std::size_t numFloats);
    void returnTempBuffer(GpuBuffer& buf);    
    
};