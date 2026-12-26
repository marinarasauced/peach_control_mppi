// =================================================================================================
// launch.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains helpers for CUDA kernel launch dimensions.
//
// =================================================================================================

#pragma once

#include <cstdint>


namespace peach::control::mppi::cuda {

    /**
     * @brief Returns the number of blocks that cover a number of threads.
     *
     * @param threads Number of threads.
     * @param block Threads per block.
     *
     * @return Smallest number of blocks of `block` threads that has `threads` threads.
     */
    __host__ __device__ constexpr std::uint32_t blocks(
        std::uint64_t threads,
        std::uint32_t block
    )
    {
        return static_cast<std::uint32_t>((threads + block - 1) / block);
    }

} // namespace peach::control::mppi::cuda
