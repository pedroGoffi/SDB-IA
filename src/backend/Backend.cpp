#include "backend/Backend.hpp"

#include <CL/cl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>
#include <cstring>
#include <stdexcept>

// ============================================================
// Singleton
// ============================================================
Backend& Backend::instance()
{
    static Backend instance;
    return instance;
}

Backend::~Backend()
{
    shutdown();
}

// ============================================================
// Initialize OpenCL
// ============================================================
bool Backend::initialize(const std::string& kernelPath)
{
    if (initialized_) return true;

    cl_int err;

    // 1. Plataforma
    cl_platform_id platform;
    err = clGetPlatformIDs(1, &platform, nullptr);
    if (err != CL_SUCCESS) {
        std::cerr << "[Backend] Failed to get OpenCL platform\n";
        return false;
    }

    // 2. Dispositivo (GPU preferencialmente)
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device_, nullptr);
    if (err != CL_SUCCESS) {
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device_, nullptr);
        if (err != CL_SUCCESS) {
            std::cerr << "[Backend] Failed to get OpenCL device\n";
            return false;
        }
    }

    // 3. Contexto
    context_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) {
        std::cerr << "[Backend] Failed to create OpenCL context\n";
        return false;
    }

    // 4. Fila de comandos (OpenCL 1.2)
    queue_ = clCreateCommandQueue(context_, device_, 0, &err);
    if (err != CL_SUCCESS) {
        std::cerr << "[Backend] Failed to create command queue\n";
        return false;
    }

    // 5. Compilar kernel.cl
    if (!buildProgram(kernelPath)) {
        std::cerr << "[Backend] Failed to build OpenCL program\n";
        return false;
    }

    initialized_ = true;
    std::cout << "[Backend] OpenCL initialized successfully\n";
    printDeviceInfo();
    return true;
}

void Backend::shutdown()
{
    for (auto& [name, kernel] : kernels_) {
        if (kernel) clReleaseKernel(kernel);
    }
    kernels_.clear();

    for (auto& buf : bufferPool_) {
        if (buf.buffer) clReleaseMemObject(buf.buffer);
    }
    bufferPool_.clear();

    if (program_) { clReleaseProgram(program_); program_ = nullptr; }
    if (queue_) { clReleaseCommandQueue(queue_); queue_ = nullptr; }
    if (context_) { clReleaseContext(context_); context_ = nullptr; }

    initialized_ = false;
}

bool Backend::isInitialized() const noexcept
{
    return initialized_;
}

// ============================================================
// Build Program
// ============================================================
bool Backend::buildProgram(const std::string& sourcePath)
{
    std::ifstream file(sourcePath);
    if (!file) {
        std::cerr << "[Backend] Cannot open " << sourcePath << "\n";
        return false;
    }

    std::stringstream ss;
    ss << file.rdbuf();
    std::string source = ss.str();

    const char* src = source.c_str();
    std::size_t len = source.length();

    cl_int err;
    program_ = clCreateProgramWithSource(context_, 1, &src, &len, &err);
    if (err != CL_SUCCESS) return false;

    err = clBuildProgram(program_, 1, &device_, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        std::size_t logSize;
        clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::vector<char> log(logSize);
        clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        std::cerr << "[Backend] Build log:\n" << log.data() << "\n";
        return false;
    }

    return true;
}

cl_kernel Backend::getKernel(const std::string& name)
{
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;

    cl_int err;
    cl_kernel kernel = clCreateKernel(program_, name.c_str(), &err);
    if (err != CL_SUCCESS) {
        std::cerr << "[Backend] Failed to create kernel: " << name << "\n";
        return nullptr;
    }

    kernels_[name] = kernel;
    return kernel;
}

// ============================================================
// Buffer Management
// ============================================================
GpuBuffer Backend::allocate(std::size_t numFloats)
{
    if (numFloats == 0) {
        throw std::invalid_argument(
            "Cannot allocate zero-sized GPU buffer"
        );
    }

    const std::size_t bytes =
        numFloats * sizeof(float);

    cl_int err = CL_SUCCESS;

    cl_mem buffer = clCreateBuffer(
        context_,
        CL_MEM_READ_WRITE,
        bytes,
        nullptr,
        &err
    );

    if (err != CL_SUCCESS || buffer == nullptr) {
        std::cerr
            << "[Backend] clCreateBuffer failed"
            << " | floats=" << numFloats
            << " | bytes=" << bytes
            << " | error=" << err
            << '\n';

        throw std::runtime_error(
            "Failed to allocate GPU buffer"
        );
    }

    return GpuBuffer(
        buffer,
        numFloats,
        bytes
    );
}
GpuBuffer Backend::allocateInt(std::size_t numInts)
{
    cl_int err;
    std::size_t bytes = numInts * sizeof(int);
    cl_mem buf = clCreateBuffer(context_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (err != CL_SUCCESS) {
        std::cerr << "[Backend] Failed to allocate GPU int buffer\n";
        return GpuBuffer();
    }
    return GpuBuffer(buf, numInts, bytes);
}

void Backend::release(GpuBuffer& buf)
{
    if (buf.buffer) {
        clReleaseMemObject(buf.buffer);
        buf.buffer = nullptr;
        buf.size = 0;
        buf.bytes = 0;
    }
}

void Backend::write(const GpuBuffer& buf, const void* data)
{
    if (!buf.buffer) return;
    clEnqueueWriteBuffer(queue_, buf.buffer, CL_TRUE, 0, buf.bytes, data, 0, nullptr, nullptr);
}

void Backend::write(const GpuBuffer& buf, const void* data, std::size_t offset, std::size_t bytes)
{
    if (!buf.buffer) return;
    clEnqueueWriteBuffer(queue_, buf.buffer, CL_TRUE, offset, bytes, data, 0, nullptr, nullptr);
}

void Backend::read(const GpuBuffer& buf, void* data)
{
    if (!buf.buffer) return;
    clEnqueueReadBuffer(queue_, buf.buffer, CL_TRUE, 0, buf.bytes, data, 0, nullptr, nullptr);
}

void Backend::read(const GpuBuffer& buf, void* data, std::size_t offset, std::size_t bytes)
{
    if (!buf.buffer) return;
    clEnqueueReadBuffer(queue_, buf.buffer, CL_TRUE, offset, bytes, data, 0, nullptr, nullptr);
}

// ============================================================
// Temp Buffer Pool
// ============================================================
// ATENCAO: o pool pode devolver um buffer MAIOR que numFloats
// (first-fit por capacidade, nao por tamanho exato). Por isso,
// TODA chamada a write()/read() sobre um GpuBuffer vindo daqui
// deve usar o overload de 4 argumentos (offset, bytes) com o
// tamanho LOGICO exato do dado — nunca o overload de 2 argumentos,
// que usa buf.bytes (a capacidade fisica do buffer) e pode ler/
// escrever memoria de host fora dos limites do vetor de origem.
GpuBuffer Backend::getTempBuffer(std::size_t numFloats)
{
    for(
        auto it = bufferPool_.begin();
        it != bufferPool_.end();
        ++it
    ){
        if(it->size >= numFloats){
            GpuBuffer buf = *it;
            bufferPool_.erase(it);
            return buf;
        }
    }
    //std::size_t bytes = numFloats * sizeof(float);
    //for (auto it = bufferPool_.begin(); it != bufferPool_.end(); ++it) {
    //    if (it->size >= numFloats) {
    //        GpuBuffer buf = *it;
    //        bufferPool_.erase(it);
    //        return buf;
    //    }
    //}
    return allocate(numFloats);
}

void Backend::ensureDevice(Tensor& tensor){
    if(tensor.hasDeviceBuffer()){
        return;
    }

    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateBuffer(
        context_,
        CL_MEM_READ_WRITE,
        tensor.deviceBytes(),
        nullptr,
        &error
    );

    if(error != CL_SUCCESS || buffer == nullptr){
        throw std::runtime_error(
            "Failed to create OpenCL buffer from Tensor"
        );
    }

    tensor.setDeviceData(buffer);
}

void Backend::upload(Tensor& tensor){
    this->ensureDevice(tensor);
    const cl_int error = clEnqueueWriteBuffer(
        queue_,
        tensor.deviceData(),
        CL_TRUE,
        0,
        tensor.deviceBytes(),
        tensor.data(),
        0,
        nullptr,
        nullptr
    );

    if(error != CL_SUCCESS){
        throw std::runtime_error(
            "Failed to upload Tensor to OpenCL device"
        );
    }
}

void Backend::download(Tensor& tensor){
    if(!tensor.hasDeviceBuffer()){
        return;
    }

    const cl_int error = clEnqueueReadBuffer(
        queue_,
        tensor.deviceData(),
        CL_TRUE,
        0,
        tensor.deviceBytes(),
        tensor.data(),
        0,
        nullptr,
        nullptr
    );

    if(error != CL_SUCCESS){
        throw std::runtime_error(
            "Failed to download Tensor from OpenCL device"
        );
    }
}
std::mutex& Backend::lock() noexcept { return gpuMutex_; }

void Backend::returnTempBuffer(GpuBuffer& buf)
{
    if (buf.buffer) {
        bufferPool_.push_back(buf);
        buf.buffer = nullptr;
        buf.size = 0;
        buf.bytes = 0;
    }
}


// ============================================================
// CLBlast GEMM
// ============================================================
void Backend::gemm(
    cl_mem A, cl_mem B, cl_mem C,
    std::size_t M, std::size_t N, std::size_t K,
    float alpha, float beta,
    bool transA, bool transB
)
{
    auto layout = clblast::Layout::kRowMajor;
    auto aT = transA ? clblast::Transpose::kYes : clblast::Transpose::kNo;
    auto bT = transB ? clblast::Transpose::kYes : clblast::Transpose::kNo;

    clblast::Gemm(layout, aT, bT,
                  static_cast<size_t>(M),
                  static_cast<size_t>(N),
                  static_cast<size_t>(K),
                  alpha,
                  A, 0,
                  static_cast<size_t>(transA ? M : N),
                  B, 0,
                  static_cast<size_t>(transB ? K : N),
                  beta,
                  C, 0,
                  static_cast<size_t>(N),
                  &queue_);
}

// ============================================================
// GELU
// ============================================================
void Backend::gelu(cl_mem data, std::size_t size)
{
    cl_kernel k = getKernel("gelu");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 1, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::gelu(float* data, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    gelu(buf.buffer, size);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// GELU Derivative
// ============================================================
void Backend::geluDerivative(cl_mem data, std::size_t size)
{
    cl_kernel k = getKernel("gelu_derivative");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 1, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::geluDerivative(float* data, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    geluDerivative(buf.buffer, size);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// Dropout
// ============================================================
void Backend::dropout(cl_mem data, std::size_t size, float probability, unsigned int seed)
{
    cl_kernel k = getKernel("dropout");
    if (!k) return;

    float scale = (probability >= 1.0f) ? 0.0f : (1.0f / (1.0f - probability));
    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 1, sizeof(cl_int), &sz);
    clSetKernelArg(k, 2, sizeof(float), &probability);
    clSetKernelArg(k, 3, sizeof(float), &scale);
    clSetKernelArg(k, 4, sizeof(unsigned int), &seed);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::dropout(float* data, std::size_t size, float probability, unsigned int seed)
{
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    dropout(buf.buffer, size, probability, seed);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// Softmax
// ============================================================
void Backend::softmax(cl_mem data, std::size_t rows, std::size_t cols)
{
    cl_kernel k = getKernel("softmax");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 1, sizeof(cl_int), &r);
    clSetKernelArg(k, 2, sizeof(cl_int), &c);

    std::size_t global = ((rows + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::softmax(float* data, std::size_t rows, std::size_t cols)
{
    std::size_t size = rows * cols;
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    softmax(buf.buffer, rows, cols);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// Causal Softmax
// ============================================================
void Backend::softmaxCausal(cl_mem data, std::size_t seqLen)
{
    cl_kernel k = getKernel("softmax_causal");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int s = static_cast<cl_int>(seqLen);
    clSetKernelArg(k, 1, sizeof(cl_int), &s);

    std::size_t global = ((seqLen + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::softmaxCausal(float* data, std::size_t seqLen)
{
    std::size_t size = seqLen * seqLen;
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    softmaxCausal(buf.buffer, seqLen);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// LayerNorm Forward
// ============================================================
void Backend::layerNormForward(
    cl_mem input, cl_mem output,
    cl_mem gamma, cl_mem beta,
    std::size_t rows, std::size_t cols
)
{
    cl_kernel k = getKernel("layer_norm_forward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    clSetKernelArg(k, 2, sizeof(cl_mem), &gamma);
    clSetKernelArg(k, 3, sizeof(cl_mem), &beta);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 4, sizeof(cl_int), &r);
    clSetKernelArg(k, 5, sizeof(cl_int), &c);

    std::size_t global = ((rows + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::layerNormForward(
    const float* input, float* output,
    const float* gamma, const float* beta,
    std::size_t rows, std::size_t cols
)
{
    std::size_t inSize = rows * cols;
    std::size_t paramSize = cols;

    const std::size_t inBytes = inSize * sizeof(float);
    const std::size_t paramBytes = paramSize * sizeof(float);

    GpuBuffer dIn = getTempBuffer(inSize);
    GpuBuffer dOut = getTempBuffer(inSize);
    GpuBuffer dGamma = getTempBuffer(paramSize);
    GpuBuffer dBeta = getTempBuffer(paramSize);

    write(dIn, input, 0, inBytes);
    write(dGamma, gamma, 0, paramBytes);
    write(dBeta, beta, 0, paramBytes);

    layerNormForward(dIn.buffer, dOut.buffer, dGamma.buffer, dBeta.buffer, rows, cols);

    read(dOut, output, 0, inBytes);

    returnTempBuffer(dIn);
    returnTempBuffer(dOut);
    returnTempBuffer(dGamma);
    returnTempBuffer(dBeta);
}

// ============================================================
// LayerNorm Backward
// ============================================================
void Backend::layerNormBackward(
    cl_mem input, cl_mem gradOutput, cl_mem gradInput,
    cl_mem gradGamma, cl_mem gradBeta,
    cl_mem gamma,
    std::size_t rows, std::size_t cols
)
{
    cl_kernel k = getKernel("layer_norm_backward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &gradOutput);
    clSetKernelArg(k, 2, sizeof(cl_mem), &gradInput);
    clSetKernelArg(k, 3, sizeof(cl_mem), &gradGamma);
    clSetKernelArg(k, 4, sizeof(cl_mem), &gradBeta);
    clSetKernelArg(k, 5, sizeof(cl_mem), &gamma);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 6, sizeof(cl_int), &r);
    clSetKernelArg(k, 7, sizeof(cl_int), &c);

    std::size_t global = ((rows + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::layerNormBackward(
    const float* input, const float* gradOutput, float* gradInput,
    float* gradGamma, float* gradBeta,
    const float* gamma,
    std::size_t rows, std::size_t cols
)
{
    std::size_t inSize = rows * cols;
    std::size_t paramSize = cols;

    const std::size_t inBytes = inSize * sizeof(float);
    const std::size_t paramBytes = paramSize * sizeof(float);

    GpuBuffer dIn = getTempBuffer(inSize);
    GpuBuffer dGradOut = getTempBuffer(inSize);
    GpuBuffer dGradIn = getTempBuffer(inSize);
    GpuBuffer dGradGamma = getTempBuffer(paramSize);
    GpuBuffer dGradBeta = getTempBuffer(paramSize);
    GpuBuffer dGamma = getTempBuffer(paramSize);

    write(dIn, input, 0, inBytes);
    write(dGradOut, gradOutput, 0, inBytes);
    fill(dGradGamma.buffer, 0.0f, paramSize);
    fill(dGradBeta.buffer, 0.0f, paramSize);
    write(dGamma, gamma, 0, paramBytes);

    layerNormBackward(dIn.buffer, dGradOut.buffer, dGradIn.buffer,
                      dGradGamma.buffer, dGradBeta.buffer, dGamma.buffer, rows, cols);

    read(dGradIn, gradInput, 0, inBytes);
    read(dGradGamma, gradGamma, 0, paramBytes);
    read(dGradBeta, gradBeta, 0, paramBytes);

    returnTempBuffer(dIn);
    returnTempBuffer(dGradOut);
    returnTempBuffer(dGradIn);
    returnTempBuffer(dGradGamma);
    returnTempBuffer(dGradBeta);
    returnTempBuffer(dGamma);
}

// ============================================================
// Embedding Lookup
// ============================================================
void Backend::embeddingLookup(
    cl_mem indices, cl_mem weights, cl_mem output,
    std::size_t seqLen, std::size_t embedDim, std::size_t vocabSize
)
{
    cl_kernel k = getKernel("embedding_lookup");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &indices);
    clSetKernelArg(k, 1, sizeof(cl_mem), &weights);
    clSetKernelArg(k, 2, sizeof(cl_mem), &output);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int ed = static_cast<cl_int>(embedDim);
    cl_int vs = static_cast<cl_int>(vocabSize);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &ed);
    clSetKernelArg(k, 5, sizeof(cl_int), &vs);

    std::size_t global = ((seqLen + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::embeddingLookup(
    const std::size_t* indices, const float* weights, float* output,
    std::size_t seqLen, std::size_t embedDim, std::size_t vocabSize
)
{
    GpuBuffer dIdx = allocateInt(seqLen);
    GpuBuffer dW = getTempBuffer(vocabSize * embedDim);
    GpuBuffer dOut = getTempBuffer(seqLen * embedDim);

    // Convert size_t to int for GPU
    std::vector<int> idxInt(seqLen);
    for (std::size_t i = 0; i < seqLen; i++) idxInt[i] = static_cast<int>(indices[i]);
    write(dIdx, idxInt.data(), 0, seqLen * sizeof(int));
    write(dW, weights, 0, vocabSize * embedDim * sizeof(float));

    embeddingLookup(dIdx.buffer, dW.buffer, dOut.buffer, seqLen, embedDim, vocabSize);

    read(dOut, output, 0, seqLen * embedDim * sizeof(float));

    release(dIdx);
    returnTempBuffer(dW);
    returnTempBuffer(dOut);
}

// ============================================================
// Embedding Backward
// ============================================================
void Backend::embeddingBackward(
    cl_mem indices, cl_mem gradOutput, cl_mem gradWeights,
    std::size_t seqLen, std::size_t embedDim
)
{
    cl_kernel k = getKernel("embedding_backward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &indices);
    clSetKernelArg(k, 1, sizeof(cl_mem), &gradOutput);
    clSetKernelArg(k, 2, sizeof(cl_mem), &gradWeights);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int ed = static_cast<cl_int>(embedDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &ed);

    std::size_t global = ((seqLen + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::embeddingBackward(
    const std::size_t* indices, const float* gradOutput, float* gradWeights,
    std::size_t seqLen, std::size_t embedDim
)
{
    GpuBuffer dIdx = allocateInt(seqLen);
    GpuBuffer dGradOut = getTempBuffer(seqLen * embedDim);
    GpuBuffer dGradW = getTempBuffer(seqLen * embedDim); // temp size, caller manages actual gradWeights size

    const std::size_t gradBytes = seqLen * embedDim * sizeof(float);

    std::vector<int> idxInt(seqLen);
    for (std::size_t i = 0; i < seqLen; i++) idxInt[i] = static_cast<int>(indices[i]);
    write(dIdx, idxInt.data(), 0, seqLen * sizeof(int));
    write(dGradOut, gradOutput, 0, gradBytes);

    embeddingBackward(dIdx.buffer, dGradOut.buffer, dGradW.buffer, seqLen, embedDim);

    read(dGradW, gradWeights, 0, gradBytes);

    release(dIdx);
    returnTempBuffer(dGradOut);
    returnTempBuffer(dGradW);
}

// ============================================================
// Cross Entropy Forward
// ============================================================
void Backend::crossEntropyForward(
    cl_mem logits, cl_mem targets, cl_mem losses,
    std::size_t batchSize, std::size_t vocabSize
)
{
    cl_kernel k = getKernel("cross_entropy_forward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &logits);
    clSetKernelArg(k, 1, sizeof(cl_mem), &targets);
    clSetKernelArg(k, 2, sizeof(cl_mem), &losses);
    cl_int bs = static_cast<cl_int>(batchSize);
    cl_int vs = static_cast<cl_int>(vocabSize);
    clSetKernelArg(k, 3, sizeof(cl_int), &bs);
    clSetKernelArg(k, 4, sizeof(cl_int), &vs);

    std::size_t global = ((batchSize + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

float Backend::crossEntropyForward(
    const float* logits, const std::size_t* targets,
    std::size_t batchSize, std::size_t vocabSize
)
{
    GpuBuffer dLogits = getTempBuffer(batchSize * vocabSize);
    GpuBuffer dTargets = allocateInt(batchSize);
    GpuBuffer dLosses = getTempBuffer(batchSize);

    std::vector<int> tInt(batchSize);
    for (std::size_t i = 0; i < batchSize; i++) tInt[i] = static_cast<int>(targets[i]);
    write(dLogits, logits, 0, batchSize * vocabSize * sizeof(float));
    write(dTargets, tInt.data(), 0, batchSize * sizeof(int));

    crossEntropyForward(dLogits.buffer, dTargets.buffer, dLosses.buffer, batchSize, vocabSize);

    std::vector<float> losses(batchSize);
    read(dLosses, losses.data(), 0, batchSize * sizeof(float));

    float total = 0.0f;
    for (auto l : losses) total += l;

    returnTempBuffer(dLogits);
    release(dTargets);
    returnTempBuffer(dLosses);

    return total / static_cast<float>(batchSize);
}

// ============================================================
// Cross Entropy Backward
// ============================================================
void Backend::crossEntropyBackward(
    cl_mem logits, cl_mem targets, cl_mem grad,
    std::size_t batchSize, std::size_t vocabSize
)
{
    cl_kernel k = getKernel("cross_entropy_backward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &logits);
    clSetKernelArg(k, 1, sizeof(cl_mem), &targets);
    clSetKernelArg(k, 2, sizeof(cl_mem), &grad);
    cl_int bs = static_cast<cl_int>(batchSize);
    cl_int vs = static_cast<cl_int>(vocabSize);
    clSetKernelArg(k, 3, sizeof(cl_int), &bs);
    clSetKernelArg(k, 4, sizeof(cl_int), &vs);

    std::size_t global = ((batchSize + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::crossEntropyBackward(
    const float* logits, const std::size_t* targets, float* grad,
    std::size_t batchSize, std::size_t vocabSize
)
{
    GpuBuffer dLogits = getTempBuffer(batchSize * vocabSize);
    GpuBuffer dTargets = allocateInt(batchSize);
    GpuBuffer dGrad = getTempBuffer(batchSize * vocabSize);

    const std::size_t gradBytes = batchSize * vocabSize * sizeof(float);

    std::vector<int> tInt(batchSize);
    for (std::size_t i = 0; i < batchSize; i++) tInt[i] = static_cast<int>(targets[i]);
    write(dLogits, logits, 0, gradBytes);
    write(dTargets, tInt.data(), 0, batchSize * sizeof(int));

    crossEntropyBackward(dLogits.buffer, dTargets.buffer, dGrad.buffer, batchSize, vocabSize);

    read(dGrad, grad, 0, gradBytes);

    returnTempBuffer(dLogits);
    release(dTargets);
    returnTempBuffer(dGrad);
}

// ============================================================
// AdamW Step
// ============================================================
void Backend::adamwStep(
    cl_mem params, cl_mem grads, cl_mem m, cl_mem v,
    std::size_t size,
    float lr, float beta1, float beta2, float eps, float weightDecay,
    std::size_t stepCount
)
{
    cl_kernel k = getKernel("adamw_step");
    if (!k) return;

    float bc1 = 1.0f - std::pow(beta1, static_cast<float>(stepCount));
    float bc2 = 1.0f - std::pow(beta2, static_cast<float>(stepCount));

    clSetKernelArg(k, 0, sizeof(cl_mem), &params);
    clSetKernelArg(k, 1, sizeof(cl_mem), &grads);
    clSetKernelArg(k, 2, sizeof(cl_mem), &m);
    clSetKernelArg(k, 3, sizeof(cl_mem), &v);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 4, sizeof(cl_int), &sz);
    clSetKernelArg(k, 5, sizeof(float), &lr);
    clSetKernelArg(k, 6, sizeof(float), &beta1);
    clSetKernelArg(k, 7, sizeof(float), &beta2);
    clSetKernelArg(k, 8, sizeof(float), &eps);
    clSetKernelArg(k, 9, sizeof(float), &weightDecay);
    clSetKernelArg(k, 10, sizeof(float), &bc1);
    clSetKernelArg(k, 11, sizeof(float), &bc2);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::adamwStep(
    float* params, const float* grads, float* m, float* v,
    std::size_t size,
    float lr, float beta1, float beta2, float eps, float weightDecay,
    std::size_t stepCount
)
{
    const std::size_t bytes = size * sizeof(float);

    GpuBuffer dP = getTempBuffer(size);
    GpuBuffer dG = getTempBuffer(size);
    GpuBuffer dM = getTempBuffer(size);
    GpuBuffer dV = getTempBuffer(size);

    write(dP, params, 0, bytes);
    write(dG, grads, 0, bytes);
    write(dM, m, 0, bytes);
    write(dV, v, 0, bytes);

    adamwStep(dP.buffer, dG.buffer, dM.buffer, dV.buffer, size,
              lr, beta1, beta2, eps, weightDecay, stepCount);

    read(dP, params, 0, bytes);
    read(dM, m, 0, bytes);
    read(dV, v, 0, bytes);

    returnTempBuffer(dP);
    returnTempBuffer(dG);
    returnTempBuffer(dM);
    returnTempBuffer(dV);
}

// ============================================================
// Element-wise Add
// ============================================================
void Backend::add(cl_mem out, cl_mem a, cl_mem b, std::size_t size)
{
    cl_kernel k = getKernel("elementwise_add");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &out);
    clSetKernelArg(k, 1, sizeof(cl_mem), &a);
    clSetKernelArg(k, 2, sizeof(cl_mem), &b);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 3, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::add(float* out, const float* a, const float* b, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);

    GpuBuffer dOut = getTempBuffer(size);
    GpuBuffer dA = getTempBuffer(size);
    GpuBuffer dB = getTempBuffer(size);

    write(dA, a, 0, bytes);
    write(dB, b, 0, bytes);

    add(dOut.buffer, dA.buffer, dB.buffer, size);

    read(dOut, out, 0, bytes);

    returnTempBuffer(dOut);
    returnTempBuffer(dA);
    returnTempBuffer(dB);
}

// ============================================================
// Accumulate
// ============================================================
void Backend::accumulate(cl_mem out, cl_mem b, std::size_t size)
{
    cl_kernel k = getKernel("accumulate");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &out);
    clSetKernelArg(k, 1, sizeof(cl_mem), &b);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 2, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::accumulate(float* out, const float* b, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);

    GpuBuffer dOut = getTempBuffer(size);
    GpuBuffer dB = getTempBuffer(size);

    write(dOut, out, 0, bytes);
    write(dB, b, 0, bytes);

    accumulate(dOut.buffer, dB.buffer, size);

    read(dOut, out, 0, bytes);

    returnTempBuffer(dOut);
    returnTempBuffer(dB);
}

// ============================================================
// Scale
// ============================================================
void Backend::scale(cl_mem data, float factor, std::size_t size)
{
    cl_kernel k = getKernel("scale");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    clSetKernelArg(k, 1, sizeof(float), &factor);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 2, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::scale(float* data, float factor, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    write(buf, data, 0, bytes);
    scale(buf.buffer, factor, size);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// Fill
// ============================================================
void Backend::fill(cl_mem data, float value, std::size_t size)
{
    cl_kernel k = getKernel("fill");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    clSetKernelArg(k, 1, sizeof(float), &value);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 2, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::fill(float* data, float value, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);
    GpuBuffer buf = getTempBuffer(size);
    fill(buf.buffer, value, size);
    read(buf, data, 0, bytes);
    returnTempBuffer(buf);
}

// ============================================================
// Copy
// ============================================================
void Backend::copy(cl_mem dst, cl_mem src, std::size_t size)
{
    cl_kernel k = getKernel("copy");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &src);
    clSetKernelArg(k, 1, sizeof(cl_mem), &dst);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 2, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::copy(float* dst, const float* src, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);

    GpuBuffer dDst = getTempBuffer(size);
    GpuBuffer dSrc = getTempBuffer(size);

    write(dSrc, src, 0, bytes);
    copy(dDst.buffer, dSrc.buffer, size);
    read(dDst, dst, 0, bytes);

    returnTempBuffer(dDst);
    returnTempBuffer(dSrc);
}

// ============================================================
// Element-wise Mul
// ============================================================
void Backend::elementwiseMul(cl_mem out, cl_mem a, cl_mem b, std::size_t size)
{
    cl_kernel k = getKernel("elementwise_mul");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &out);
    clSetKernelArg(k, 1, sizeof(cl_mem), &a);
    clSetKernelArg(k, 2, sizeof(cl_mem), &b);
    cl_int sz = static_cast<cl_int>(size);
    clSetKernelArg(k, 3, sizeof(cl_int), &sz);

    std::size_t global = ((size + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

void Backend::elementwiseMul(float* out, const float* a, const float* b, std::size_t size)
{
    const std::size_t bytes = size * sizeof(float);

    GpuBuffer dOut = getTempBuffer(size);
    GpuBuffer dA = getTempBuffer(size);
    GpuBuffer dB = getTempBuffer(size);

    write(dA, a, 0, bytes);
    write(dB, b, 0, bytes);

    elementwiseMul(dOut.buffer, dA.buffer, dB.buffer, size);

    read(dOut, out, 0, bytes);

    returnTempBuffer(dOut);
    returnTempBuffer(dA);
    returnTempBuffer(dB);
}

// ============================================================
// Simple Matmul (fallback)
// ============================================================
void Backend::matmul(cl_mem A, cl_mem B, cl_mem C, std::size_t M, std::size_t N, std::size_t K)
{
    cl_kernel k = getKernel("matmul");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    clSetKernelArg(k, 2, sizeof(cl_mem), &C);
    cl_int m = static_cast<cl_int>(M);
    cl_int n = static_cast<cl_int>(N);
    cl_int kk = static_cast<cl_int>(K);
    clSetKernelArg(k, 3, sizeof(cl_int), &m);
    clSetKernelArg(k, 4, sizeof(cl_int), &n);
    clSetKernelArg(k, 5, sizeof(cl_int), &kk);

    std::size_t global[2] = { ((M + 15) / 16) * 16, ((N + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

void Backend::matmul(const float* A, const float* B, float* C, std::size_t M, std::size_t N, std::size_t K)
{
    GpuBuffer dA = getTempBuffer(M * K);
    GpuBuffer dB = getTempBuffer(K * N);
    GpuBuffer dC = getTempBuffer(M * N);

    write(dA, A, 0, M * K * sizeof(float));
    write(dB, B, 0, K * N * sizeof(float));

    matmul(dA.buffer, dB.buffer, dC.buffer, M, N, K);

    read(dC, C, 0, M * N * sizeof(float));

    returnTempBuffer(dA);
    returnTempBuffer(dB);
    returnTempBuffer(dC);
}

// ============================================================
// Matmul with Bias
// ============================================================
void Backend::matmulBias(
    cl_mem A, cl_mem B, cl_mem bias, cl_mem C,
    std::size_t M, std::size_t N, std::size_t K
)
{
    cl_kernel k = getKernel("matmul_bias");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &A);
    clSetKernelArg(k, 1, sizeof(cl_mem), &B);
    clSetKernelArg(k, 2, sizeof(cl_mem), &bias);
    clSetKernelArg(k, 3, sizeof(cl_mem), &C);
    cl_int m = static_cast<cl_int>(M);
    cl_int n = static_cast<cl_int>(N);
    cl_int kk = static_cast<cl_int>(K);
    clSetKernelArg(k, 4, sizeof(cl_int), &m);
    clSetKernelArg(k, 5, sizeof(cl_int), &n);
    clSetKernelArg(k, 6, sizeof(cl_int), &kk);

    std::size_t global[2] = { ((M + 15) / 16) * 16, ((N + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

void Backend::matmulBias(
    const float* A, const float* B, const float* bias, float* C,
    std::size_t M, std::size_t N, std::size_t K
)
{
    GpuBuffer dA = getTempBuffer(M * K);
    GpuBuffer dB = getTempBuffer(K * N);
    GpuBuffer dBias = getTempBuffer(N);
    GpuBuffer dC = getTempBuffer(M * N);

    write(dA, A, 0, M * K * sizeof(float));
    write(dB, B, 0, K * N * sizeof(float));
    write(dBias, bias, 0, N * sizeof(float));

    matmulBias(dA.buffer, dB.buffer, dBias.buffer, dC.buffer, M, N, K);

    read(dC, C, 0, M * N * sizeof(float));

    returnTempBuffer(dA);
    returnTempBuffer(dB);
    returnTempBuffer(dBias);
    returnTempBuffer(dC);
}

// ============================================================
// Attention Scores: Q @ K^T
// ============================================================
void Backend::attentionScores(cl_mem Q, cl_mem K, cl_mem scores, std::size_t seqLen, std::size_t headDim, float scale)
{
    cl_kernel k = getKernel("attention_scores");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &Q);
    clSetKernelArg(k, 1, sizeof(cl_mem), &K);
    clSetKernelArg(k, 2, sizeof(cl_mem), &scores);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int hd = static_cast<cl_int>(headDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);
    clSetKernelArg(k, 5, sizeof(float), &scale);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((seqLen + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Attention Output: scores @ V
// ============================================================
void Backend::attentionOutput(cl_mem scores, cl_mem V, cl_mem output, std::size_t seqLen, std::size_t headDim)
{
    cl_kernel k = getKernel("attention_output");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &scores);
    clSetKernelArg(k, 1, sizeof(cl_mem), &V);
    clSetKernelArg(k, 2, sizeof(cl_mem), &output);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int hd = static_cast<cl_int>(headDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Causal Mask
// ============================================================
void Backend::causalMask(cl_mem data, std::size_t seqLen)
{
    cl_kernel k = getKernel("causal_mask");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int sl = static_cast<cl_int>(seqLen);
    clSetKernelArg(k, 1, sizeof(cl_int), &sl);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((seqLen + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Reduce Max per Row
// ============================================================
void Backend::reduceMax(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols)
{
    cl_kernel k = getKernel("reduce_max");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 2, sizeof(cl_int), &r);
    clSetKernelArg(k, 3, sizeof(cl_int), &c);

    std::size_t global = ((rows + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Reduce Sum per Row
// ============================================================
void Backend::reduceSum(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols)
{
    cl_kernel k = getKernel("reduce_sum");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 2, sizeof(cl_int), &r);
    clSetKernelArg(k, 3, sizeof(cl_int), &c);

    std::size_t global = ((rows + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Sync
// ============================================================
void Backend::finish()
{
    clFinish(queue_);
}

// ============================================================
// Device Info
// ============================================================
void Backend::printDeviceInfo()
{
    char name[256];
    clGetDeviceInfo(device_, CL_DEVICE_NAME, sizeof(name), name, nullptr);

    cl_ulong memSize;
    clGetDeviceInfo(device_, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(memSize), &memSize, nullptr);

    std::cout << "[Backend] Device: " << name << "\n";
    std::cout << "[Backend] Global memory: " << (memSize / (1024 * 1024)) << " MB\n";
}

// ============================================================
// Softmax Backward
// ============================================================
void Backend::softmaxBackward(cl_mem scores, cl_mem dOutput, cl_mem dScores, std::size_t seqLen)
{
    cl_kernel k = getKernel("softmax_backward");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &scores);
    clSetKernelArg(k, 1, sizeof(cl_mem), &dOutput);
    clSetKernelArg(k, 2, sizeof(cl_mem), &dScores);
    cl_int sl = static_cast<cl_int>(seqLen);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);

    std::size_t global = ((seqLen + 255) / 256) * 256;
    clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Attention Backward: dQ
// ============================================================
void Backend::attentionBackwardDQ(cl_mem dScores, cl_mem K, cl_mem dQ, std::size_t seqLen, std::size_t headDim, float scale)
{
    cl_kernel k = getKernel("attention_backward_dq");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &dScores);
    clSetKernelArg(k, 1, sizeof(cl_mem), &K);
    clSetKernelArg(k, 2, sizeof(cl_mem), &dQ);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int hd = static_cast<cl_int>(headDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);
    clSetKernelArg(k, 5, sizeof(float), &scale);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Attention Backward: dK
// ============================================================
void Backend::attentionBackwardDK(cl_mem dScores, cl_mem Q, cl_mem dK, std::size_t seqLen, std::size_t headDim, float scale)
{
    cl_kernel k = getKernel("attention_backward_dk");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &dScores);
    clSetKernelArg(k, 1, sizeof(cl_mem), &Q);
    clSetKernelArg(k, 2, sizeof(cl_mem), &dK);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int hd = static_cast<cl_int>(headDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);
    clSetKernelArg(k, 5, sizeof(float), &scale);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Attention Backward: dV
// ============================================================
void Backend::attentionBackwardDV(cl_mem scores, cl_mem dAttnOut, cl_mem dV, std::size_t seqLen, std::size_t headDim)
{
    cl_kernel k = getKernel("attention_backward_dv");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &scores);
    clSetKernelArg(k, 1, sizeof(cl_mem), &dAttnOut);
    clSetKernelArg(k, 2, sizeof(cl_mem), &dV);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int hd = static_cast<cl_int>(headDim);
    clSetKernelArg(k, 3, sizeof(cl_int), &sl);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Extract Head
// ============================================================
void Backend::extractHead(cl_mem input, cl_mem output, std::size_t seqLen, std::size_t numHeads, std::size_t headDim, std::size_t headIdx)
{
    cl_kernel k = getKernel("extract_head");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int nh = static_cast<cl_int>(numHeads);
    cl_int hd = static_cast<cl_int>(headDim);
    cl_int hi = static_cast<cl_int>(headIdx);
    clSetKernelArg(k, 2, sizeof(cl_int), &sl);
    clSetKernelArg(k, 3, sizeof(cl_int), &nh);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);
    clSetKernelArg(k, 5, sizeof(cl_int), &hi);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Assemble Head
// ============================================================
void Backend::assembleHead(cl_mem input, cl_mem output, std::size_t seqLen, std::size_t numHeads, std::size_t headDim, std::size_t headIdx)
{
    cl_kernel k = getKernel("assemble_head");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    cl_int sl = static_cast<cl_int>(seqLen);
    cl_int nh = static_cast<cl_int>(numHeads);
    cl_int hd = static_cast<cl_int>(headDim);
    cl_int hi = static_cast<cl_int>(headIdx);
    clSetKernelArg(k, 2, sizeof(cl_int), &sl);
    clSetKernelArg(k, 3, sizeof(cl_int), &nh);
    clSetKernelArg(k, 4, sizeof(cl_int), &hd);
    clSetKernelArg(k, 5, sizeof(cl_int), &hi);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((headDim + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Zero Upper Triangle
// ============================================================
void Backend::zeroUpperTriangle(cl_mem data, std::size_t seqLen)
{
    cl_kernel k = getKernel("zero_upper_triangle");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &data);
    cl_int sl = static_cast<cl_int>(seqLen);
    clSetKernelArg(k, 1, sizeof(cl_int), &sl);

    std::size_t global[2] = { ((seqLen + 15) / 16) * 16, ((seqLen + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}

// ============================================================
// Transpose
// ============================================================
void Backend::transpose(cl_mem input, cl_mem output, std::size_t rows, std::size_t cols)
{
    cl_kernel k = getKernel("transpose");
    if (!k) return;

    clSetKernelArg(k, 0, sizeof(cl_mem), &input);
    clSetKernelArg(k, 1, sizeof(cl_mem), &output);
    cl_int r = static_cast<cl_int>(rows);
    cl_int c = static_cast<cl_int>(cols);
    clSetKernelArg(k, 2, sizeof(cl_int), &r);
    clSetKernelArg(k, 3, sizeof(cl_int), &c);

    std::size_t global[2] = { ((rows + 15) / 16) * 16, ((cols + 15) / 16) * 16 };
    clEnqueueNDRangeKernel(queue_, k, 2, nullptr, global, nullptr, 0, nullptr, nullptr);
}