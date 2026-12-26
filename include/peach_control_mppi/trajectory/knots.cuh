// =================================================================================================
// knots.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains fixed-size trajectory knots and their packing into flat arrays.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include <cuda/std/array>


namespace peach::control::mppi::trajectory {

    /**
     * @brief Fixed-size representation of a trajectory knot.
     * 
     * @details
     * Stores position, velocity and acceleration according to `ND`.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <std::size_t NU, std::size_t ND>
    using Knot = ::cuda::std::array<::cuda::std::array<float, NU>, ND>;


    namespace knots {

        /**
         * @brief Counts the number of knots in a sequence of `len` floats.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param len Number of `floats` in a flat knot array.
         * 
         * @return Number of knots.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ constexpr std::size_t count(
            std::size_t len
        )
        {
            return len / (ND * NU);
        }


        /**
         * @brief Extracts a knot from a flat array of knot values.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param knots Pointer to the beginning of the flat knot array.
         * @param i Index of the knot to extract.
         * 
         * @return The requested knot as an ND-by-NU array of floats.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ Knot<NU, ND> knot(
            const float* knots,
            std::size_t i
        )
        {
            static_assert(1 <= ND && ND <= 3);

            Knot<NU, ND> values{};
            const std::size_t offset = i * ND * NU;

            #pragma unroll
            for (std::size_t d = 0; d < ND; ++d) {

                #pragma unroll
                for (std::size_t u = 0; u < NU; ++u) {

                    values[d][u] = knots[offset + d * NU + u];
                }
            }

            return values;
        }


        /**
         * @brief Writes a knot into a flat array of knot values.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param[out] knots Pointer to the beginning of the flat knot array.
         * @param i Index of the knot to write.
         * @param values Values of the knot.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ void set_knot(
            float* knots,
            std::size_t i,
            const Knot<NU, ND>& values
        )
        {
            static_assert(1 <= ND && ND <= 3);

            const std::size_t offset = i * ND * NU;

            #pragma unroll
            for (std::size_t d = 0; d < ND; ++d) {

                #pragma unroll
                for (std::size_t u = 0; u < NU; ++u) {

                    knots[offset + d * NU + u] = values[d][u];
                }
            }
        }


        /**
         * @brief Counts the knots needed for the horizon.
         * 
         * @details
         * The phase is at most `m - 1`, so the last step of the horizon is at most `horizon + m - 2` steps after knot 0.
         * The knots are 0 to `ceil((horizon + m - 2) / m)`.
         * 
         * @param horizon Number of steps in the horizon.
         * @param m Number of steps per spline segment.
         * 
         * @return Number of knots.
         */
        __host__ __device__ constexpr std::size_t count_for_horizon(
            std::size_t horizon,
            std::size_t m
        )
        {
            return (horizon + 2 * m - 3) / m + 1;
        }

    } // namespace knots

} // namespace peach::control::mppi::trajectory
