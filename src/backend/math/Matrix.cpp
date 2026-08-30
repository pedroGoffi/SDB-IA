#include "backend/math/Matrix.hpp"
#include "backend/kernel/CLBlast.hpp"
#include "backend/kernel/OpenCLContext.hpp"

#include <CL/cl.h>
#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace Math {

Matrix::Matrix()
    : rows_(0),
      columns_(0),
      data_()
{
}

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns
)
    : rows_(rows),
      columns_(columns),
      data_(rows * columns, 0.0f)
{
}

Matrix::Matrix(
    std::size_t rows,
    std::size_t columns,
    float value
)
    : rows_(rows),
      columns_(columns),
      data_(rows * columns, value)
{
}

auto Matrix::rows() const noexcept -> std::size_t
{
    return this->rows_;
}

auto Matrix::columns() const noexcept -> std::size_t
{
    return this->columns_;
}

auto Matrix::size() const noexcept -> std::size_t
{
    return this->data_.size();
}

auto Matrix::empty() const noexcept -> bool
{
    return this->data_.empty();
}

auto Matrix::data() noexcept -> float*
{
    return this->data_.data();
}

auto Matrix::data() const noexcept -> const float*
{
    return this->data_.data();
}

auto Matrix::operator()(
    std::size_t row,
    std::size_t column
) -> float&
{
    if (row >= this->rows_ || column >= this->columns_) {
        throw std::out_of_range(
            "Matrix index out of range"
        );
    }

    return this->data_[
        row * this->columns_ + column
    ];
}

auto Matrix::operator()(
    std::size_t row,
    std::size_t column
) const -> const float&
{
    if (row >= this->rows_ || column >= this->columns_) {
        throw std::out_of_range(
            "Matrix index out of range"
        );
    }

    return this->data_[
        row * this->columns_ + column
    ];
}

void Matrix::fill(float value)
{
    std::fill(
        this->data_.begin(),
        this->data_.end(),
        value
    );
}

void Matrix::zero()
{
    this->fill(0.0f);
}

void Matrix::resize(
    std::size_t rows,
    std::size_t columns
)
{
    this->rows_ = rows;
    this->columns_ = columns;

    this->data_.resize(
        rows * columns
    );
}

auto Matrix::transpose() const -> Matrix
{
    Matrix result(
        this->columns_,
        this->rows_
    );

    for (std::size_t row = 0; row < this->rows_; ++row) {
        for (std::size_t column = 0; column < this->columns_; ++column) {
            result(column, row) = (*this)(row, column);
        }
    }

    return result;
}

auto Matrix::operator+(
    const Matrix& other
) const -> Matrix
{
    if (
        this->rows_ != other.rows_ ||
        this->columns_ != other.columns_
    ) {
        throw std::invalid_argument(
            "Matrix dimensions must match"
        );
    }

    Matrix result(
        this->rows_,
        this->columns_
    );

    for (std::size_t i = 0; i < this->size(); ++i) {
        result.data_[i] =
            this->data_[i] + other.data_[i];
    }

    return result;
}

auto Matrix::operator-(
    const Matrix& other
) const -> Matrix
{
    if (
        this->rows_ != other.rows_ ||
        this->columns_ != other.columns_
    ) {
        throw std::invalid_argument(
            "Matrix dimensions must match"
        );
    }

    Matrix result(
        this->rows_,
        this->columns_
    );

    for (std::size_t i = 0; i < this->size(); ++i) {
        result.data_[i] =
            this->data_[i] - other.data_[i];
    }

    return result;
}

auto Matrix::operator*(
    float scalar
) const -> Matrix
{
    Matrix result(
        this->rows_,
        this->columns_
    );

    for (std::size_t i = 0; i < this->size(); ++i) {
        result.data_[i] =
            this->data_[i] * scalar;
    }

    return result;
}

auto Matrix::operator+=(
    const Matrix& other
) -> Matrix&
{
    if (
        this->rows_ != other.rows_ ||
        this->columns_ != other.columns_
    ) {
        throw std::invalid_argument(
            "Matrix dimensions must match"
        );
    }

    for (std::size_t i = 0; i < this->size(); ++i) {
        this->data_[i] += other.data_[i];
    }

    return *this;
}

auto Matrix::operator-=(
    const Matrix& other
) -> Matrix&
{
    if (
        this->rows_ != other.rows_ ||
        this->columns_ != other.columns_
    ) {
        throw std::invalid_argument(
            "Matrix dimensions must match"
        );
    }

    for (std::size_t i = 0; i < this->size(); ++i) {
        this->data_[i] -= other.data_[i];
    }

    return *this;
}

auto Matrix::operator*=(
    float scalar
) -> Matrix&
{
    for (float& value : this->data_) {
        value *= scalar;
    }

    return *this;
}

auto Matrix::multiply(
    const Matrix& a,
    const Matrix& b,
    Kernel::CLBlast& blast
) -> Matrix
{
    if (a.columns_ != b.rows_) {
        throw std::invalid_argument(
            "Invalid matrix multiplication dimensions"
        );
    }

    Matrix result(
        a.rows_,
        b.columns_
    );

    Kernel::OpenCLContext& context =
        blast.context();

    const std::size_t sizeA =
        a.size() * sizeof(float);

    const std::size_t sizeB =
        b.size() * sizeof(float);

    const std::size_t sizeC =
        result.size() * sizeof(float);

    cl_mem deviceA =
        context.createBuffer(sizeA);

    cl_mem deviceB =
        context.createBuffer(sizeB);

    cl_mem deviceC =
        context.createBuffer(sizeC);

    try {
        context.writeBuffer(
            deviceA,
            a.data(),
            sizeA
        );

        context.writeBuffer(
            deviceB,
            b.data(),
            sizeB
        );

        blast.sgemm(
            deviceA,
            deviceB,
            deviceC,
            a.rows(),
            b.columns(),
            a.columns()
        );

        context.readBuffer(
            deviceC,
            result.data(),
            sizeC
        );

        context.releaseBuffer(deviceA);
        context.releaseBuffer(deviceB);
        context.releaseBuffer(deviceC);
    }
    catch (...) {
        context.releaseBuffer(deviceA);
        context.releaseBuffer(deviceB);
        context.releaseBuffer(deviceC);

        throw;
    }

    return result;
}

auto Matrix::triangular(
    std::size_t size
) -> Matrix
{
    Matrix result(size, size);

    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = 0; column <= row; ++column) {
            result(row, column) = 1.0f;
        }
    }

    return result;
}

}