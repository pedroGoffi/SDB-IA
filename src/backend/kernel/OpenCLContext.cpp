#include "backend/kernel/OpenCLContext.hpp"

#include <stdexcept>
#include <string>

namespace Kernel {

namespace {

void checkError(
    cl_int error,
    const char* operation
)
{
    if (error != CL_SUCCESS) {
        throw std::runtime_error(
            std::string(operation) +
            " failed with OpenCL error: " +
            std::to_string(error)
        );
    }
}

}

OpenCLContext::OpenCLContext()
    : context_(nullptr),
      queue_(nullptr),
      device_(nullptr)
{
    cl_int error = CL_SUCCESS;

    cl_uint platformCount = 0;

    error = clGetPlatformIDs(
        0,
        nullptr,
        &platformCount
    );

    checkError(
        error,
        "clGetPlatformIDs"
    );

    if (platformCount == 0) {
        throw std::runtime_error(
            "No OpenCL platform found"
        );
    }

    cl_platform_id* platforms =
        new cl_platform_id[platformCount];

    try {
        error = clGetPlatformIDs(
            platformCount,
            platforms,
            nullptr
        );

        checkError(
            error,
            "clGetPlatformIDs"
        );

        cl_platform_id selectedPlatform = nullptr;

        for (cl_uint i = 0; i < platformCount; ++i) {
            cl_uint deviceCount = 0;

            error = clGetDeviceIDs(
                platforms[i],
                CL_DEVICE_TYPE_GPU,
                0,
                nullptr,
                &deviceCount
            );

            if (
                error == CL_SUCCESS &&
                deviceCount > 0
            ) {
                selectedPlatform = platforms[i];
                break;
            }
        }

        if (selectedPlatform == nullptr) {
            for (cl_uint i = 0; i < platformCount; ++i) {
                cl_uint deviceCount = 0;

                error = clGetDeviceIDs(
                    platforms[i],
                    CL_DEVICE_TYPE_CPU,
                    0,
                    nullptr,
                    &deviceCount
                );

                if (
                    error == CL_SUCCESS &&
                    deviceCount > 0
                ) {
                    selectedPlatform = platforms[i];
                    break;
                }
            }
        }

        if (selectedPlatform == nullptr) {
            delete[] platforms;

            throw std::runtime_error(
                "No OpenCL GPU or CPU device found"
            );
        }

        cl_uint deviceCount = 0;

        error = clGetDeviceIDs(
            selectedPlatform,
            CL_DEVICE_TYPE_ALL,
            0,
            nullptr,
            &deviceCount
        );

        checkError(
            error,
            "clGetDeviceIDs"
        );

        cl_device_id* devices =
            new cl_device_id[deviceCount];

        error = clGetDeviceIDs(
            selectedPlatform,
            CL_DEVICE_TYPE_ALL,
            deviceCount,
            devices,
            nullptr
        );

        if (error != CL_SUCCESS) {
            delete[] devices;
            delete[] platforms;

            checkError(
                error,
                "clGetDeviceIDs"
            );
        }

        this->device_ = devices[0];

        delete[] devices;
        delete[] platforms;

        this->context_ = clCreateContext(
            nullptr,
            1,
            &this->device_,
            nullptr,
            nullptr,
            &error
        );

        checkError(
            error,
            "clCreateContext"
        );

        this->queue_ = clCreateCommandQueue(
            this->context_,
            this->device_,
            0,
            &error
        );

        checkError(
            error,
            "clCreateCommandQueue"
        );
    }
    catch (...) {
        delete[] platforms;

        if (this->queue_ != nullptr) {
            clReleaseCommandQueue(
                this->queue_
            );

            this->queue_ = nullptr;
        }

        if (this->context_ != nullptr) {
            clReleaseContext(
                this->context_
            );

            this->context_ = nullptr;
        }

        this->device_ = nullptr;

        throw;
    }
}

OpenCLContext::~OpenCLContext()
{
    if (this->queue_ != nullptr) {
        clReleaseCommandQueue(
            this->queue_
        );

        this->queue_ = nullptr;
    }

    if (this->context_ != nullptr) {
        clReleaseContext(
            this->context_
        );

        this->context_ = nullptr;
    }

    this->device_ = nullptr;
}

cl_context OpenCLContext::context() const noexcept
{
    return this->context_;
}

cl_command_queue OpenCLContext::queue() const noexcept
{
    return this->queue_;
}

cl_device_id OpenCLContext::device() const noexcept
{
    return this->device_;
}

cl_mem OpenCLContext::createBuffer(
    std::size_t size,
    cl_mem_flags flags
) const
{
    if (size == 0) {
        throw std::invalid_argument(
            "OpenCL buffer size cannot be zero"
        );
    }

    cl_int error = CL_SUCCESS;

    cl_mem buffer = clCreateBuffer(
        this->context_,
        flags,
        size,
        nullptr,
        &error
    );

    checkError(
        error,
        "clCreateBuffer"
    );

    return buffer;
}

void OpenCLContext::writeBuffer(
    cl_mem buffer,
    const void* data,
    std::size_t size
) const
{
    if (buffer == nullptr) {
        throw std::invalid_argument(
            "OpenCL buffer cannot be null"
        );
    }

    if (data == nullptr) {
        throw std::invalid_argument(
            "Source data cannot be null"
        );
    }

    if (size == 0) {
        return;
    }

    const cl_int error =
        clEnqueueWriteBuffer(
            this->queue_,
            buffer,
            CL_TRUE,
            0,
            size,
            data,
            0,
            nullptr,
            nullptr
        );

    checkError(
        error,
        "clEnqueueWriteBuffer"
    );
}

void OpenCLContext::readBuffer(
    cl_mem buffer,
    void* data,
    std::size_t size
) const
{
    if (buffer == nullptr) {
        throw std::invalid_argument(
            "OpenCL buffer cannot be null"
        );
    }

    if (data == nullptr) {
        throw std::invalid_argument(
            "Destination data cannot be null"
        );
    }

    if (size == 0) {
        return;
    }

    const cl_int error =
        clEnqueueReadBuffer(
            this->queue_,
            buffer,
            CL_TRUE,
            0,
            size,
            data,
            0,
            nullptr,
            nullptr
        );

    checkError(
        error,
        "clEnqueueReadBuffer"
    );
}

void OpenCLContext::releaseBuffer(
    cl_mem buffer
) const
{
    if (buffer == nullptr) {
        return;
    }

    const cl_int error =
        clReleaseMemObject(buffer);

    checkError(
        error,
        "clReleaseMemObject"
    );
}

}