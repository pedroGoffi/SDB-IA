#include "backend/math/Tensor.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

using namespace Math;

Tensor::Tensor(
    std::vector<std::size_t> shape
)
    : shape_(std::move(shape)),
      strides_(),
      data_(),
      deviceData_(nullptr)
{
    this->validateShape(shape_);
    this->calculateStrides();

    data_.resize(this->size());
}
Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)),
      strides_(std::move(other.strides_)),
      data_(std::move(other.data_)),
      deviceData_(other.deviceData_)
{
    other.deviceData_ = nullptr;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept
{
    if (this == &other) {
        return *this;
    }

    this->releaseDeviceData();

    shape_ = std::move(other.shape_);
    strides_ = std::move(other.strides_);
    data_ = std::move(other.data_);

    deviceData_ = other.deviceData_;

    other.deviceData_ = nullptr;

    return *this;
}
Tensor::Tensor(
    const Tensor& other
)
    : shape_(other.shape_),
      strides_(other.strides_),
      data_(other.data_),
      deviceData_(nullptr)
{
}

Tensor::~Tensor()
{
    this->releaseDeviceData();
}

Tensor::Tensor(
    std::vector<std::size_t> shape,
    std::vector<float> data
)
    : shape_(std::move(shape)),
      strides_(),
      data_(std::move(data)),
      deviceData_(nullptr)
{
    this->validateShape(shape_);
    this->calculateStrides();

    if (data_.size() != this->size()) {
        throw std::invalid_argument(
            "Tensor data size does not match shape"
        );
    }
}

const std::vector<std::size_t>& Tensor::shape()
    const noexcept
{
    return this->shape_;
}

const std::vector<std::size_t>& Tensor::strides()
    const noexcept
{
    return this->strides_;
}

std::size_t Tensor::ndim() const noexcept
{
    return this->shape_.size();
}

std::size_t Tensor::size() const noexcept
{
    if (this->shape_.empty()) {
        return 0;
    }

    return std::accumulate(
        this->shape_.begin(),
        this->shape_.end(),
        std::size_t{1},
        std::multiplies<std::size_t>()
    );
}

bool Tensor::empty() const noexcept
{
    return this->data_.empty();
}

void Tensor::zero()
{
    std::fill(
        this->data_.begin(),
        this->data_.end(),
        0.0f
    );
}

float* Tensor::data() noexcept
{
    return this->data_.data();
}

const float* Tensor::data() const noexcept
{
    return this->data_.data();
}

void Tensor::fill(
    float value
)
{
    std::fill(
        this->data_.begin(),
        this->data_.end(),
        value
    );
}
Tensor& Tensor::operator=(const Tensor& other){
    if(this == &other){
        return *this;
    }

    this->releaseDeviceData();
    this->shape_ = other.shape_;
    this->strides_ = other.strides_;
    this->data_ = other.data_;

    this->deviceData_ = nullptr;
    return *this;
}

float& Tensor::operator[](
    std::size_t index
) noexcept
{
    return this->data_[index];
}

const float& Tensor::operator[](
    std::size_t index
) const noexcept
{
    return this->data_[index];
}

float& Tensor::at(
    const std::vector<std::size_t>& indices
)
{
    return this->data_.at(
        this->offset(indices)
    );
}

const float& Tensor::at(
    const std::vector<std::size_t>& indices
) const
{
    return this->data_.at(
        this->offset(indices)
    );
}

void Tensor::reshape(
    std::vector<std::size_t> shape
)
{
    this->validateShape(shape);

    const std::size_t newSize =
        std::accumulate(
            shape.begin(),
            shape.end(),
            std::size_t{1},
            std::multiplies<std::size_t>()
        );

    if (newSize != this->size()) {
        throw std::invalid_argument(
            "Cannot reshape tensor: size mismatch"
        );
    }

    this->shape_ = std::move(shape);

    this->calculateStrides();
}

Tensor Tensor::reshapeCopy(
    std::vector<std::size_t> shape
) const
{
    this->validateShape(shape);

    const std::size_t newSize =
        std::accumulate(
            shape.begin(),
            shape.end(),
            std::size_t{1},
            std::multiplies<std::size_t>()
        );

    if (newSize != this->size()) {
        throw std::invalid_argument(
            "Cannot reshape tensor: size mismatch"
        );
    }

    return Tensor(
        std::move(shape),
        this->data_
    );
}

Tensor Tensor::transpose(
    std::vector<std::size_t> axes
) const
{
    if (axes.size() != this->ndim()) {
        throw std::invalid_argument(
            "Transpose axes count does not match "
            "tensor dimensions"
        );
    }

    std::vector<bool> used(
        this->ndim(),
        false
    );

    for (const std::size_t axis : axes) {

        if (axis >= this->ndim()) {
            throw std::out_of_range(
                "Transpose axis out of range"
            );
        }

        if (used[axis]) {
            throw std::invalid_argument(
                "Transpose axes contain duplicates"
            );
        }

        used[axis] = true;
    }

    std::vector<std::size_t> newShape(
        this->ndim()
    );

    for (std::size_t i = 0;
         i < this->ndim();
         ++i) {

        newShape[i] =
            this->shape_[axes[i]];
    }

    Tensor result(
        std::move(newShape)
    );

    std::vector<std::size_t> indices(
        this->ndim(),
        0
    );

    std::vector<std::size_t> sourceIndices(
        this->ndim(),
        0
    );

    for (std::size_t linearIndex = 0;
         linearIndex < result.size();
         ++linearIndex) {

        std::size_t remainder =
            linearIndex;

        for (std::size_t dimension = 0;
             dimension < result.ndim();
             ++dimension) {

            indices[dimension] =
                remainder /
                result.strides()[dimension];

            remainder %=
                result.strides()[dimension];
        }

        for (std::size_t dimension = 0;
             dimension < this->ndim();
             ++dimension) {

            sourceIndices[axes[dimension]] =
                indices[dimension];
        }

        result[linearIndex] =
            this->at(sourceIndices);
    }

    return result;
}

Matrix Tensor::toMatrix() const
{
    if (this->ndim() != 2) {
        throw std::invalid_argument(
            "Only 2D tensors can be converted to Matrix"
        );
    }

    Matrix matrix(
        this->shape_[0],
        this->shape_[1]
    );

    std::copy(
        this->data_.begin(),
        this->data_.end(),
        matrix.data()
    );

    return matrix;
}

Tensor Tensor::fromMatrix(
    const Matrix& matrix
)
{
    std::vector<std::size_t> shape{
        matrix.rows(),
        matrix.columns()
    };

    std::vector<float> data(
        matrix.data(),
        matrix.data() + matrix.size()
    );

    return Tensor(
        std::move(shape),
        std::move(data)
    );
}

/*
 * ============================================================
 * GPU / OpenCL
 * ============================================================
 */

bool Tensor::hasDeviceBuffer() const noexcept
{
    return this->deviceData_ != nullptr;
}

cl_mem Tensor::deviceData() noexcept
{
    return this->deviceData_;
}

cl_mem Tensor::deviceData() const noexcept
{
    return this->deviceData_;
}

void Tensor::setDeviceData(
    cl_mem buffer
) noexcept
{
    /*
     * Se já existe um buffer diferente,
     * libera o antigo antes de substituir.
     */
    if (this->deviceData_ != nullptr &&
        this->deviceData_ != buffer) {

        clReleaseMemObject(
            this->deviceData_
        );
    }

    this->deviceData_ = buffer;
}

void Tensor::releaseDeviceData() noexcept
{
    if (this->deviceData_ != nullptr) {

        clReleaseMemObject(
            this->deviceData_
        );

        this->deviceData_ = nullptr;
    }
}

std::size_t Tensor::deviceBytes() const noexcept
{
    return this->size() * sizeof(float);
}

/*
 * ============================================================
 * Validation
 * ============================================================
 */

void Tensor::validateShape(
    const std::vector<std::size_t>& shape
) const
{
    if (shape.empty()) {
        throw std::invalid_argument(
            "Tensor shape cannot be empty"
        );
    }

    for (const std::size_t dimension : shape) {

        if (dimension == 0) {
            throw std::invalid_argument(
                "Tensor dimensions must be greater than zero"
            );
        }
    }
}

void Tensor::calculateStrides()
{
    this->strides_.resize(
        this->shape_.size()
    );

    std::size_t stride = 1;

    for (std::size_t i = this->shape_.size();
         i > 0;
         --i) {

        const std::size_t dimension =
            i - 1;

        this->strides_[dimension] =
            stride;

        stride *=
            this->shape_[dimension];
    }
}

std::size_t Tensor::offset(
    const std::vector<std::size_t>& indices
) const
{
    if (indices.size() != this->ndim()) {
        throw std::invalid_argument(
            "Tensor index dimension mismatch"
        );
    }

    std::size_t result = 0;

    for (std::size_t i = 0;
         i < indices.size();
         ++i) {

        if (indices[i] >= this->shape_[i]) {
            throw std::out_of_range(
                "Tensor index out of range"
            );
        }

        result +=
            indices[i] *
            this->strides_[i];
    }

    return result;
}