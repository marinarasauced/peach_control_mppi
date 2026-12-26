// =================================================================================================
// plan.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the sampling of the planned spline at a clock time and the constant plan.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"


namespace peach::control::mppi::trajectory::plan {

    /**
     * @brief Returns the time elapsed since the left knot of the plan.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     * 
     * @param params Parameters of the MPPI optimizer.
     * @param phase Number of steps since the left knot of the plan.
     * @param anchor Clock time of knot 0 in seconds.
     * @param t Current time in seconds.
     * 
     * @return Time elapsed since the left knot of the plan in seconds.
     */
    template <std::size_t NU, std::size_t ND>
    inline float elapsed(
        const Parameters<NU, ND>& params,
        std::uint32_t phase,
        double anchor,
        double t
    )
    {
        return static_cast<float>(phase) * params.dt + static_cast<float>(t - anchor);
    }


    /**
     * @brief Holds constant input to `knots`.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     * 
     * @param knots Pointer to the beginning of the flat knot array.
     * @param len Number of floats in `knots`.
     * @param input Control input to hold at all knots.
     */
    template <std::size_t NU, std::size_t ND>
    __host__ __device__ __forceinline__ void hold(
        float* knots,
        std::size_t len,
        const ::cuda::std::array<float, NU>& input
    )
    {
        for (std::size_t k = 0; k + ND * NU <= len; k += ND * NU) {
            for (std::size_t i = 0; i < ND * NU; ++i) {
                knots[k + i] = i < NU ? input[i] : 0.0f;
            }
        }
    }


    /**
     * @brief Samples the planned spline at time `t`.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     * 
     * @param params Parameters of the MPPI optimizer.
     * @param knots Pointer to the beginning of the flat knot array.
     * @param len Number of floats in `knots`.
     * @param t Time since the left knot of the plan in seconds.
     * 
     * @return The spline sample.
     */
    template <std::size_t NU, std::size_t ND>
    __host__ __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, NU>, 3> sample(
        const Parameters<NU, ND>& params,
        const float* knots,
        std::size_t len,
        float t
    )
    {
        return spline::sample<NU, ND>(params.spline, knots, len, t, params.h());
    }

} // namespace peach::control::mppi::trajectory::plan
