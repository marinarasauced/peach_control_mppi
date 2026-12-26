// =================================================================================================
// reductions.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains warp and block reductions (sum and minimum) for CUDA device code.
//
// =================================================================================================

#pragma once

#include <cstdint>

#include <cuda/std/limits>


namespace peach::control::mppi::cuda {

    /// Sum of two values.
    struct Sum {

        __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
    };


    /// Smaller of two values.
    struct Min {

        __device__ __forceinline__ float operator()(float a, float b) const { return fminf(a, b); }
    };


    /**
     * @brief Reduces values across a warp.
     * 
     * @details
     * Uses warp shuffle instructions to perform a reduction.
     * The result is available in lane 0.
     * 
     * @tparam Op Binary operator type.
     * 
     * @param v Value contributed by the calling warp lane.
     * @param op Binary operator of the reduction.
     * 
     * @return Reduction of all warp lane values.
     */
    template <typename Op>
    __device__ __forceinline__ float warp_reduce(
        float v,
        Op op
    )
    {
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1) {
            v = op(v, __shfl_down_sync(0xffffffffu, v, i));
        }
        return v;
    }


    /**
     * @brief Reduces values across a block.
     * 
     * @details
     * Each warp writes its result to `shared`, then warp 0 reduces the warp results and broadcasts the result.
     * The block size must be a multiple of 32 and at most 1024.
     * All threads of the block must call it, and `shared` can be used again after the call.
     * 
     * @tparam Op Binary operator type.
     * 
     * @param v Value contributed by the calling thread.
     * @param shared Shared memory array of 32 floats.
     * @param op Binary operator of the reduction.
     * @param identity Identity value of `op`.
     * 
     * @return Reduction of all thread values, in all threads.
     */
    template <typename Op>
    __device__ __forceinline__ float block_reduce(
        float v,
        float* shared,
        Op op,
        float identity
    )
    {
        const std::uint32_t warps = blockDim.x / 32u;

        v = warp_reduce(v, op);
        if (threadIdx.x % 32u == 0) {
            shared[threadIdx.x / 32u] = v;
        }

        __syncthreads();

        if (threadIdx.x < 32u) {
            const float w = threadIdx.x < warps ? shared[threadIdx.x] : identity;
            const float total = warp_reduce(w, op);
            if (threadIdx.x == 0) {
                shared[0] = total;
            }
        }

        __syncthreads();

        const float result = shared[0];

        __syncthreads();

        return result;
    }


    /**
     * @brief Computes the sum of values across a warp, available in lane 0.
     */
    __device__ __forceinline__ float warp_sum(float v) { return warp_reduce(v, Sum{}); }


    /**
     * @brief Computes the minimum value across a warp, available in lane 0.
     */
    __device__ __forceinline__ float warp_min(float v) { return warp_reduce(v, Min{}); }


    /**
     * @brief Computes the sum of values across a block, in all threads ; see `block_reduce`.
     */
    __device__ __forceinline__ float block_sum(float v, float* shared) { return block_reduce(v, shared, Sum{}, 0.0f); }


    /**
     * @brief Computes the minimum value across a block, in all threads ; see `block_reduce`.
     */
    __device__ __forceinline__ float block_min(float v, float* shared) { return block_reduce(v, shared, Min{}, ::cuda::std::numeric_limits<float>::infinity()); }

} // namespace peach::control::mppi::cuda
