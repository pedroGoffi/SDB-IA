#pragma once
#include <atomic>
#include <cstdint>
#include <random>

inline std::mt19937 makeGenerator() noexcept
{
    static std::atomic<std::uint64_t> counter{42};
    return std::mt19937(static_cast<std::mt19937::result_type>(counter.fetch_add(1)));
}