#include "backend/kernel/CLBlast.hpp"
#include "backend/kernel/OpenCLContext.hpp"

#include <clblast_c.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace Kernel {

CLBlast::CLBlast(OpenCLContext& context)
    : context_(&context)
{}

OpenCLContext& CLBlast::context() noexcept
{
    return *this->context_;
}

void CLBlast::sgemm(
    const cl_mem a,
    const cl_mem b,
    cl_mem c,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    float alpha,
    float beta
)
{
    if (a == nullptr || b == nullptr || c == nullptr) {
        throw std::invalid_argument(
            "CLBlast::sgemm: invalid OpenCL buffer"
        );
    }

    cl_command_queue queue = this->context_->queue();

    const CLBlastStatusCode status = CLBlastSgemm(
        CLBlastLayoutRowMajor,
        CLBlastTransposeNo,
        CLBlastTransposeNo,

        m,
        n,
        k,

        alpha,

        a,
        0,
        k,

        b,
        0,
        n,

        beta,

        c,
        0,
        n,

        &queue,
        nullptr
    );

    if (status != CLBlastSuccess) {
        throw std::runtime_error(
            "CLBlast::sgemm failed: " +
            std::to_string(
                static_cast<int>(status)
            )
        );
    }
}

void CLBlast::saxpy(
    const cl_mem x,
    cl_mem y,
    std::size_t size,
    float alpha
)
{
    if (x == nullptr || y == nullptr) {
        throw std::invalid_argument(
            "CLBlast::saxpy: invalid OpenCL buffer"
        );
    }

    cl_command_queue queue = this->context_->queue();

    const CLBlastStatusCode status = CLBlastSaxpy(
        size,
        alpha,

        x,
        0,
        1,

        y,
        0,
        1,

        &queue,
        nullptr
    );

    if (status != CLBlastSuccess) {
        throw std::runtime_error(
            "CLBlast::saxpy failed: " +
            std::to_string(
                static_cast<int>(status)
            )
        );
    }
}

void CLBlast::copy(
    const cl_mem source,
    cl_mem destination,
    std::size_t size
)
{
    if (source == nullptr || destination == nullptr) {
        throw std::invalid_argument(
            "CLBlast::copy: invalid OpenCL buffer"
        );
    }

    cl_command_queue queue = this->context_->queue();

    const CLBlastStatusCode status = CLBlastScopy(
        size,

        source,
        0,
        1,

        destination,
        0,
        1,

        &queue,
        nullptr
    );

    if (status != CLBlastSuccess) {
        throw std::runtime_error(
            "CLBlast::copy failed: " +
            std::to_string(
                static_cast<int>(status)
            )
        );
    }
}

void CLBlast::scal(
    cl_mem x,
    std::size_t size,
    float alpha
)
{
    if (x == nullptr) {
        throw std::invalid_argument(
            "CLBlast::scal: invalid OpenCL buffer"
        );
    }

    cl_command_queue queue = this->context_->queue();

    const CLBlastStatusCode status = CLBlastSscal(
        size,
        alpha,

        x,
        0,
        1,

        &queue,
        nullptr
    );

    if (status != CLBlastSuccess) {
        throw std::runtime_error(
            "CLBlast::scal failed: " +
            std::to_string(
                static_cast<int>(status)
            )
        );
    }
}

float CLBlast::dot(
    const cl_mem x,
    const cl_mem y,
    std::size_t size
)
{
    if (x == nullptr || y == nullptr) {
        throw std::invalid_argument(
            "CLBlast::dot: invalid OpenCL buffer"
        );
    }

    cl_int status = CL_SUCCESS;

    cl_context openclContext =
        this->context_->context();

    cl_mem result = clCreateBuffer(
        openclContext,
        CL_MEM_READ_WRITE,
        sizeof(float),
        nullptr,
        &status
    );

    if (status != CL_SUCCESS || result == nullptr) {
        throw std::runtime_error(
            "CLBlast::dot: failed to allocate result buffer: " +
            std::to_string(status)
        );
    }

    cl_command_queue queue = this->context_->queue();

    const CLBlastStatusCode blastStatus = CLBlastSdot(
        size,

        result,
        0,

        x,
        0,
        1,

        y,
        0,
        1,

        &queue,
        nullptr
    );

    if (blastStatus != CLBlastSuccess) {
        clReleaseMemObject(result);

        throw std::runtime_error(
            "CLBlast::dot failed: " +
            std::to_string(
                static_cast<int>(blastStatus)
            )
        );
    }

    status = clFinish(queue);

    if (status != CL_SUCCESS) {
        clReleaseMemObject(result);

        throw std::runtime_error(
            "CLBlast::dot: failed to finish queue: " +
            std::to_string(status)
        );
    }

    float value = 0.0f;

    status = clEnqueueReadBuffer(
        queue,
        result,
        CL_TRUE,
        0,
        sizeof(float),
        &value,
        0,
        nullptr,
        nullptr
    );

    clReleaseMemObject(result);

    if (status != CL_SUCCESS) {
        throw std::runtime_error(
            "CLBlast::dot: failed to read result: " +
            std::to_string(status)
        );
    }

    return value;
}

}