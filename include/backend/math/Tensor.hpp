#pragma once

#include "backend/math/Matrix.hpp"

#include <CL/cl.h>

#include <cstddef>
#include <vector>

class Tensor {
public:
    explicit Tensor(
        std::vector<std::size_t> shape
    );

    Tensor(
        std::vector<std::size_t> shape,
        std::vector<float> data
    );

    ~Tensor();

    // Copy
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);

    // Move
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    [[nodiscard]]
    const std::vector<std::size_t>& shape() const noexcept;

    [[nodiscard]]
    const std::vector<std::size_t>& strides() const noexcept;

    [[nodiscard]]
    std::size_t ndim() const noexcept;

    [[nodiscard]]
    std::size_t size() const noexcept;

    [[nodiscard]]
    bool empty() const noexcept;

    void zero();

    [[nodiscard]]
    float* data() noexcept;

    [[nodiscard]]
    const float* data() const noexcept;

    void fill(float value);

    [[nodiscard]]
    float& operator[](
        std::size_t index
    ) noexcept;

    [[nodiscard]]
    const float& operator[](
        std::size_t index
    ) const noexcept;

    [[nodiscard]]
    float& at(
        const std::vector<std::size_t>& indices
    );

    [[nodiscard]]
    const float& at(
        const std::vector<std::size_t>& indices
    ) const;

    void reshape(
        std::vector<std::size_t> shape
    );

    [[nodiscard]]
    Tensor reshapeCopy(
        std::vector<std::size_t> shape
    ) const;

    [[nodiscard]]
    Tensor transpose(
        std::vector<std::size_t> axes
    ) const;

    [[nodiscard]]
    Math::Matrix toMatrix() const;

    static Tensor fromMatrix(
        const Math::Matrix& matrix
    );

    [[nodiscard]]
    bool hasDeviceBuffer() const noexcept;

    [[nodiscard]]
    cl_mem deviceData() noexcept;

    [[nodiscard]]
    cl_mem deviceData() const noexcept;

    void setDeviceData(
        cl_mem buffer
    ) noexcept;

    void releaseDeviceData() noexcept;

    [[nodiscard]]
    std::size_t deviceBytes() const noexcept;

private:
    void validateShape(
        const std::vector<std::size_t>& shape
    ) const;

    void calculateStrides();

    [[nodiscard]]
    std::size_t offset(
        const std::vector<std::size_t>& indices
    ) const;

private:
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::vector<float> data_;

    cl_mem deviceData_ = nullptr;
};