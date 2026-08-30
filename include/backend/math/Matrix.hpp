#pragma once
#include "backend/kernel/CLBlast.hpp"
#include <cstddef>
#include <vector>



namespace Math {

class Matrix {
public:
    Matrix();

    Matrix(
        std::size_t rows,
        std::size_t columns
    );

    Matrix(
        std::size_t rows,
        std::size_t columns,
        float value
    );

    [[nodiscard]]
    auto rows() const noexcept -> std::size_t;

    [[nodiscard]]
    auto columns() const noexcept -> std::size_t;

    [[nodiscard]]
    auto size() const noexcept -> std::size_t;

    [[nodiscard]]
    auto empty() const noexcept -> bool;

    [[nodiscard]]
    auto data() noexcept -> float*;

    [[nodiscard]]
    auto data() const noexcept -> const float*;

    auto operator()(
        std::size_t row,
        std::size_t column
    ) -> float&;

    auto operator()(
        std::size_t row,
        std::size_t column
    ) const -> const float&;

    void fill(float value);

    void zero();

    void resize(
        std::size_t rows,
        std::size_t columns
    );

    [[nodiscard]]
    auto transpose() const -> Matrix;

    [[nodiscard]]
    auto operator+(const Matrix& other) const -> Matrix;

    [[nodiscard]]
    auto operator-(const Matrix& other) const -> Matrix;

    [[nodiscard]]
    auto operator*(float scalar) const -> Matrix;

    auto operator+=(const Matrix& other) -> Matrix&;

    auto operator-=(const Matrix& other) -> Matrix&;

    auto operator*=(float scalar) -> Matrix&;

    [[nodiscard]]
    static auto multiply(
        const Matrix& a,
        const Matrix& b,
        Kernel::CLBlast& blast
    ) -> Matrix;

    [[nodiscard]]
    static auto triangular(
        std::size_t size
    ) -> Matrix;
private:
    std::size_t rows_;
    std::size_t columns_;

    std::vector<float> data_;
};

}