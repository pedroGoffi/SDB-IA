// ============================================================
// SDA Brain - OpenCL Kernels
// Todos os cálculos da rede neural rodam na GPU
// ============================================================

// ---------- 1. GELU Activation ----------
__kernel void gelu(__global float* data, int size) {
    int i = get_global_id(0);
    if (i >= size) return;
    float x = data[i];
    data[i] = x * 0.5f * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// ---------- 2. GELU Derivative ----------
__kernel void gelu_derivative(__global float* data, int size) {
    int i = get_global_id(0);
    if (i >= size) return;
    float x = data[i];
    float cdf = 0.5f * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    float pdf = 0.3989422804f * exp(-0.5f * x * x);
    data[i] = cdf + x * pdf;
}

// ---------- 3. Dropout ----------
__kernel void dropout(
    __global float* data, int size,
    float probability, float scale, unsigned int seed
) {
    int i = get_global_id(0);
    if (i >= size) return;
    unsigned int a = 1664525u;
    unsigned int c = 1013904223u;
    unsigned int rand = seed + (unsigned int)i;
    rand = rand * a + c;
    float r = (float)(rand & 0x7FFFFFFFu) / (float)0x7FFFFFFFu;
    data[i] = (r < probability) ? 0.0f : data[i] * scale;
}

// ---------- 4. Softmax (row-wise) ----------
__kernel void softmax(__global float* data, int rows, int cols) {
    int row = get_global_id(0);
    if (row >= rows) return;

    float max_val = -1e9f;
    for (int i = 0; i < cols; i++) {
        max_val = fmax(max_val, data[row * cols + i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        data[row * cols + i] = exp(data[row * cols + i] - max_val);
        sum += data[row * cols + i];
    }

    for (int i = 0; i < cols; i++) {
        data[row * cols + i] /= sum;
    }
}

// ---------- 5. Causal Softmax (triangular mask) ----------
__kernel void softmax_causal(__global float* data, int seqLen) {
    int row = get_global_id(0);
    if (row >= seqLen) return;

    float max_val = -1e9f;
    for (int j = 0; j <= row; j++) {
        max_val = fmax(max_val, data[row * seqLen + j]);
    }

    float sum = 0.0f;
    for (int j = 0; j <= row; j++) {
        data[row * seqLen + j] = exp(data[row * seqLen + j] - max_val);
        sum += data[row * seqLen + j];
    }

    for (int j = 0; j <= row; j++) {
        data[row * seqLen + j] /= sum;
    }
    for (int j = row + 1; j < seqLen; j++) {
        data[row * seqLen + j] = 0.0f;
    }
}

// ---------- 6. LayerNorm Forward ----------
__kernel void layer_norm_forward(
    __global const float* input,
    __global float* output,
    __global const float* gamma,
    __global const float* beta,
    int rows, int cols
) {
    int row = get_global_id(0);
    if (row >= rows) return;

    float mean = 0.0f;
    for (int i = 0; i < cols; i++) {
        mean += input[row * cols + i];
    }
    mean /= (float)cols;

    float var = 0.0f;
    for (int i = 0; i < cols; i++) {
        float diff = input[row * cols + i] - mean;
        var += diff * diff;
    }
    var /= (float)cols;

    float inv_std = 1.0f / sqrt(var + 1e-5f);

    for (int i = 0; i < cols; i++) {
        float normalized = (input[row * cols + i] - mean) * inv_std;
        output[row * cols + i] = gamma[i] * normalized + beta[i];
    }
}

// ---------- 7. LayerNorm Backward (simplified) ----------
__kernel void layer_norm_backward(
    __global const float* input,
    __global const float* gradOutput,
    __global float* gradInput,
    __global const float* gamma,
    int rows,
    int cols
) {
    int row = get_global_id(0);

    if (row >= rows)
        return;

    float mean = 0.0f;

    for (int i = 0; i < cols; i++) {
        mean += input[row * cols + i];
    }

    mean /= (float)cols;

    float var = 0.0f;

    for (int i = 0; i < cols; i++) {
        float diff =
            input[row * cols + i] - mean;

        var += diff * diff;
    }

    var /= (float)cols;

    float invStd =
        1.0f / sqrt(var + 1e-5f);

    float dnormSum = 0.0f;
    float dnormNormSum = 0.0f;

    for (int i = 0; i < cols; i++) {

        float normalized =
            (input[row * cols + i] - mean) *
            invStd;

        float dnorm =
            gradOutput[row * cols + i] *
            gamma[i];

        dnormSum += dnorm;

        dnormNormSum +=
            dnorm * normalized;
    }

    for (int i = 0; i < cols; i++) {

        float normalized =
            (input[row * cols + i] - mean) *
            invStd;

        float dnorm =
            gradOutput[row * cols + i] *
            gamma[i];

        gradInput[row * cols + i] =
            invStd / (float)cols *
            (
                (float)cols * dnorm
                - dnormSum
                - normalized * dnormNormSum
            );
    }
}

// ---------- 8. Embedding Lookup ----------
__kernel void embedding_lookup(
    __global const int* indices,
    __global const float* weights,
    __global float* output,
    int seqLen, int embedDim, int vocabSize
) {
    int s = get_global_id(0);
    if (s >= seqLen) return;

    int idx = indices[s];
    if (idx < 0) idx = 0;
    if (idx >= vocabSize) idx = vocabSize - 1;

    for (int d = 0; d < embedDim; d++) {
        output[s * embedDim + d] = weights[idx * embedDim + d];
    }
}

// ---------- 9. Embedding Backward (accumulate) ----------
__kernel void embedding_backward(
    __global const int* indices,
    __global const float* gradOutput,
    __global float* gradWeights,
    int seqLen,
    int embedDim,
    int vocabSize
) {
    int vocab = get_global_id(0);
    int dim = get_global_id(1);

    if (vocab >= vocabSize || dim >= embedDim)
        return;

    float gradient = 0.0f;

    for (int s = 0; s < seqLen; s++) {

        int idx = indices[s];

        if (idx == vocab) {
            gradient +=
                gradOutput[s * embedDim + dim];
        }
    }

    gradWeights[vocab * embedDim + dim] =
        gradient;
}

// ---------- 10. Cross Entropy Forward ----------
__kernel void cross_entropy_forward(
    __global const float* logits,
    __global const int* targets,
    __global float* losses,
    int batchSize, int vocabSize
) {
    int b = get_global_id(0);
    if (b >= batchSize) return;

    float max_logit = -1e9f;
    for (int v = 0; v < vocabSize; v++) {
        max_logit = fmax(max_logit, logits[b * vocabSize + v]);
    }

    float sum_exp = 0.0f;
    for (int v = 0; v < vocabSize; v++) {
        sum_exp += exp(logits[b * vocabSize + v] - max_logit);
    }

    int target = targets[b];
    if (target < 0) target = 0;
    if (target >= vocabSize) target = vocabSize - 1;

    losses[b] = -logits[b * vocabSize + target] + max_logit + log(sum_exp);
}

// ---------- 11. Cross Entropy Backward ----------
__kernel void cross_entropy_backward(
    __global const float* logits,
    __global const int* targets,
    __global float* grad,
    int batchSize, int vocabSize
) {
    int b = get_global_id(0);
    if (b >= batchSize) return;

    float max_logit = -1e9f;
    for (int v = 0; v < vocabSize; v++) {
        max_logit = fmax(max_logit, logits[b * vocabSize + v]);
    }

    float sum_exp = 0.0f;
    for (int v = 0; v < vocabSize; v++) {
        sum_exp += exp(logits[b * vocabSize + v] - max_logit);
    }

    int target = targets[b];
    if (target < 0) target = 0;
    if (target >= vocabSize) target = vocabSize - 1;

    for (int v = 0; v < vocabSize; v++) {
        float prob = exp(logits[b * vocabSize + v] - max_logit) / sum_exp;
        grad[b * vocabSize + v] = prob;
    }
    grad[b * vocabSize + target] -= 1.0f;
}

// ---------- 12. AdamW Step ----------
__kernel void adamw_step(
    __global float* params,
    __global const float* grads,
    __global float* m,
    __global float* v,
    int size,
    float lr, float beta1, float beta2, float eps, float weightDecay,
    float biasCorrection1, float biasCorrection2
) {
    int i = get_global_id(0);
    if (i >= size) return;

    float param = params[i];
    float grad = grads[i];

    param = param - lr * weightDecay * param;

    m[i] = beta1 * m[i] + (1.0f - beta1) * grad;
    v[i] = beta2 * v[i] + (1.0f - beta2) * grad * grad;

    float mHat = m[i] / biasCorrection1;
    float vHat = v[i] / biasCorrection2;

    params[i] = param - lr * mHat / (sqrt(vHat) + eps);
}

// ---------- 13. Element-wise Add ----------
__kernel void elementwise_add(
    __global float* out,
    __global const float* a,
    __global const float* b,
    int size
) {
    int i = get_global_id(0);
    if (i >= size) return;
    out[i] = a[i] + b[i];
}

// ---------- 14. Element-wise Accumulate (out += b) ----------
__kernel void accumulate(
    __global float* out,
    __global const float* b,
    int size
) {
    int i = get_global_id(0);
    if (i >= size) return;
    out[i] += b[i];
}

// ---------- 15. Scale ----------
__kernel void scale(__global float* data, float factor, int size) {
    int i = get_global_id(0);
    if (i >= size) return;
    data[i] *= factor;
}

// ---------- 16. Fill ----------
__kernel void fill(__global float* data, float value, int size) {
    int i = get_global_id(0);
    if (i >= size) return;
    data[i] = value;
}

// ---------- 17. Copy ----------
__kernel void copy(
    __global const float* src,
    __global float* dst,
    int size
) {
    int i = get_global_id(0);
    if (i >= size) return;
    dst[i] = src[i];
}

// ---------- 18. Simple Matmul (fallback) ----------
__kernel void matmul(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K
) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// ---------- 19. Matmul with Bias ----------
__kernel void matmul_bias(
    __global const float* A,
    __global const float* B,
    __global const float* bias,
    __global float* C,
    int M, int N, int K
) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row >= M || col >= N) return;

    float sum = bias[col];
    for (int k = 0; k < K; k++) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// ---------- 20. Attention Scores: Q @ K^T ----------
__kernel void attention_scores(
    __global const float* Q,
    __global const float* K,
    __global float* scores,
    int seqLen, int headDim, float scale
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= seqLen || j >= seqLen) return;

    float sum = 0.0f;
    for (int d = 0; d < headDim; d++) {
        sum += Q[i * headDim + d] * K[j * headDim + d];
    }
    scores[i * seqLen + j] = sum * scale;
}

// ---------- 21. Attention Output: scores @ V ----------
__kernel void attention_output(
    __global const float* scores,
    __global const float* V,
    __global float* output,
    int seqLen, int headDim
) {
    int i = get_global_id(0);
    int d = get_global_id(1);
    if (i >= seqLen || d >= headDim) return;

    float sum = 0.0f;
    for (int j = 0; j < seqLen; j++) {
        sum += scores[i * seqLen + j] * V[j * headDim + d];
    }
    output[i * headDim + d] = sum;
}

// ---------- 22. Reduce Max per Row ----------
__kernel void reduce_max(
    __global const float* input,
    __global float* output,
    int rows, int cols
) {
    int row = get_global_id(0);
    if (row >= rows) return;

    float max_val = input[row * cols];
    for (int i = 1; i < cols; i++) {
        max_val = fmax(max_val, input[row * cols + i]);
    }
    output[row] = max_val;
}

// ---------- 23. Reduce Sum per Row ----------
__kernel void reduce_sum(
    __global const float* input,
    __global float* output,
    int rows, int cols
) {
    int row = get_global_id(0);
    if (row >= rows) return;

    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        sum += input[row * cols + i];
    }
    output[row] = sum;
}

// ---------- 24. Element-wise Mul ----------
__kernel void elementwise_mul(
    __global float* out,
    __global const float* a,
    __global const float* b,
    int size
) {
    int i = get_global_id(0);
    if (i >= size) return;
    out[i] = a[i] * b[i];
}

// ---------- 25. Set Lower Triangle to Zero (causal mask helper) ----------
__kernel void causal_mask(
    __global float* data,
    int seqLen
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= seqLen || j >= seqLen) return;
    if (j > i) data[i * seqLen + j] = -1e9f;
}

// ---------- 26. Transpose ----------
__kernel void transpose(
    __global const float* input,
    __global float* output,
    int rows, int cols
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= rows || j >= cols) return;
    output[j * rows + i] = input[i * cols + j];
}

// ---------- 27. Extract Head: extrai uma head de Q/K/V ----------
// input: [seqLen, numHeads * headDim]
// output: [seqLen, headDim] para uma head especifica
__kernel void extract_head(
    __global const float* input,
    __global float* output,
    int seqLen, int numHeads, int headDim, int headIdx
) {
    int s = get_global_id(0);
    int d = get_global_id(1);
    if (s >= seqLen || d >= headDim) return;
    int srcIdx = s * numHeads * headDim + headIdx * headDim + d;
    int dstIdx = s * headDim + d;
    output[dstIdx] = input[srcIdx];
}

// ---------- 28. Assemble Head: coloca uma head de volta ----------
__kernel void assemble_head(
    __global const float* input,
    __global float* output,
    int seqLen, int numHeads, int headDim, int headIdx
) {
    int s = get_global_id(0);
    int d = get_global_id(1);
    if (s >= seqLen || d >= headDim) return;
    int srcIdx = s * headDim + d;
    int dstIdx = s * numHeads * headDim + headIdx * headDim + d;
    output[dstIdx] = input[srcIdx];
}

// ---------- 29. Softmax Backward ----------
// dScores = scores * (dOutput - sum(dOutput * scores))
__kernel void softmax_backward(
    __global const float* scores,
    __global const float* dOutput,
    __global float* dScores,
    int seqLen
) {
    int i = get_global_id(0);
    if (i >= seqLen) return;

    float dot = 0.0f;
    for (int j = 0; j <= i; j++) {
        dot += dOutput[i * seqLen + j] * scores[i * seqLen + j];
    }

    for (int j = 0; j <= i; j++) {
        dScores[i * seqLen + j] = scores[i * seqLen + j] * (dOutput[i * seqLen + j] - dot);
    }
    for (int j = i + 1; j < seqLen; j++) {
        dScores[i * seqLen + j] = 0.0f;
    }
}

// ---------- 30. Attention Backward: dQ = dScores @ K ----------
__kernel void attention_backward_dq(
    __global const float* dScores,
    __global const float* K,
    __global float* dQ,
    int seqLen, int headDim, float scale
) {
    int s = get_global_id(0);
    int d = get_global_id(1);
    if (s >= seqLen || d >= headDim) return;

    float sum = 0.0f;
    for (int j = 0; j < seqLen; j++) {
        sum += dScores[s * seqLen + j] * K[j * headDim + d];
    }
    dQ[s * headDim + d] = sum * scale;
}

// ---------- 31. Attention Backward: dK = dScores^T @ Q ----------
__kernel void attention_backward_dk(
    __global const float* dScores,
    __global const float* Q,
    __global float* dK,
    int seqLen, int headDim, float scale
) {
    int s = get_global_id(0);
    int d = get_global_id(1);
    if (s >= seqLen || d >= headDim) return;

    float sum = 0.0f;
    for (int j = 0; j < seqLen; j++) {
        sum += dScores[j * seqLen + s] * Q[j * headDim + d];
    }
    dK[s * headDim + d] = sum * scale;
}

// ---------- 32. Attention Backward: dV = scores^T @ dAttnOut ----------
__kernel void attention_backward_dv(
    __global const float* scores,
    __global const float* dAttnOut,
    __global float* dV,
    int seqLen, int headDim
) {
    int s = get_global_id(0);
    int d = get_global_id(1);
    if (s >= seqLen || d >= headDim) return;

    float sum = 0.0f;
    for (int j = 0; j < seqLen; j++) {
        sum += scores[j * seqLen + s] * dAttnOut[j * headDim + d];
    }
    dV[s * headDim + d] = sum;
}

// ---------- 33. Zero out upper triangle (causal mask for gradients) ----------
__kernel void zero_upper_triangle(
    __global float* data,
    int seqLen
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    if (i >= seqLen || j >= seqLen) return;
    if (j > i) data[i * seqLen + j] = 0.0f;
}

__kernel void layer_norm_grad_params(
    __global const float* input,
    __global const float* gradOutput,
    __global float* gradGamma,
    __global float* gradBeta,
    int rows,
    int cols
) {
    int col = get_global_id(0);

    if (col >= cols)
        return;

    float gammaGradient = 0.0f;
    float betaGradient = 0.0f;

    for (int row = 0; row < rows; row++) {

        float mean = 0.0f;

        for (int i = 0; i < cols; i++) {
            mean += input[row * cols + i];
        }

        mean /= (float)cols;

        float variance = 0.0f;

        for (int i = 0; i < cols; i++) {
            float diff =
                input[row * cols + i] - mean;

            variance += diff * diff;
        }

        variance /= (float)cols;

        float invStd =
            1.0f / sqrt(variance + 1e-5f);

        float normalized =
            (input[row * cols + col] - mean) *
            invStd;

        float grad =
            gradOutput[row * cols + col];

        gammaGradient +=
            grad * normalized;

        betaGradient +=
            grad;
    }

    gradGamma[col] = gammaGradient;
    gradBeta[col] = betaGradient;
}