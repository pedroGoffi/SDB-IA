#pragma once

#include <cstddef>

#include <CL/cl.h>

namespace Kernel {

class OpenCLContext {
public:
    OpenCLContext();

    ~OpenCLContext();

    OpenCLContext(const OpenCLContext&) = delete;
    OpenCLContext& operator=(const OpenCLContext&) = delete;

    OpenCLContext(OpenCLContext&&) = delete;
    OpenCLContext& operator=(OpenCLContext&&) = delete;

    [[nodiscard]]
    cl_context context() const noexcept;

    [[nodiscard]]
    cl_command_queue queue() const noexcept;

    [[nodiscard]]
    cl_device_id device() const noexcept;

    [[nodiscard]]
    cl_mem createBuffer(
        std::size_t size,
        cl_mem_flags flags = CL_MEM_READ_WRITE
    ) const;

    void writeBuffer(
        cl_mem buffer,
        const void* data,
        std::size_t size
    ) const;

    void readBuffer(
        cl_mem buffer,
        void* data,
        std::size_t size
    ) const;

    void releaseBuffer(
        cl_mem buffer
    ) const;

private:
    cl_context context_;
    cl_command_queue queue_;
    cl_device_id device_;
};

}