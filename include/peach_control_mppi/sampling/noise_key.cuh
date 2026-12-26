// =================================================================================================
// noise_key.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the key of the knot noise at one optimization iteration.
//
// =================================================================================================

#pragma once

#include <cstdint>

#include <cuda/std/array>


namespace peach::control::mppi::sampling {

    /**
     * @brief Key of the knot noise at one optimization iteration.
     */
    struct Key {

        ::cuda::std::array<std::uint32_t, 2> philox;
        std::uint32_t iteration;

        /**
         * @brief Makes the key of an iteration from a seed.
         * 
         * @param seed Seed of the MPPI optimizer.
         * @param iteration Index of the optimization iteration.
         * 
         * @return Key for this seed and iteration.
         */
        __host__ __device__ static constexpr Key from_seed(
            std::uint64_t seed,
            std::uint32_t iteration
        )
        {
            return Key{{{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)}}, iteration};
        }


        /**
         * @brief Compares the equivalence of two keys.
         * 
         * @param a First key.
         * @param b Second key.
         * 
         * @return True if the keys are equivalent, false otherwise.
         */
        __host__ __device__ friend constexpr bool operator==(
            const Key& a,
            const Key& b
        )
        {
            return a.philox == b.philox && a.iteration == b.iteration;
        }
    };

} // namespace peach::control::mppi::sampling
