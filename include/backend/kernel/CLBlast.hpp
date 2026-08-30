#pragma once

#include <cstddef>

#include <CL/cl.h>

namespace Kernel {

class OpenCLContext;

class CLBlast {
public:
    explicit CLBlast(OpenCLContext& context);

    CLBlast(const CLBlast&) = delete;
    CLBlast& operator=(const CLBlast&) = delete;

    CLBlast(CLBlast&&) = delete;
    CLBlast& operator=(CLBlast&&) = delete;

    [[nodiscard]]
    OpenCLContext& context() noexcept;

    void sgemm(
        const cl_mem a,
        const cl_mem b,
        cl_mem c,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        float alpha = 1.0f,
        float beta = 0.0f
    );

    void saxpy(
        const cl_mem x,
        cl_mem y,
        std::size_t size,
        float alpha
    );

    void copy(
        const cl_mem source,
        cl_mem destination,
        std::size_t size
    );

    void scal(
        cl_mem x,
        std::size_t size,
        float alpha
    );

    [[nodiscard]]
    float dot(
        const cl_mem x,
        const cl_mem y,
        std::size_t size
    );

private:
    OpenCLContext* context_;
};

}