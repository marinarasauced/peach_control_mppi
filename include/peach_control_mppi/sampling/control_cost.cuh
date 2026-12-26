// =================================================================================================
// control_cost.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the control cost of one sampled knot.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include "peach_control_mppi/config.cuh"


namespace peach::control::mppi::sampling {

    /**
     * @brief Returns the control cost of one sampled knot.
     * 
     * @details
     * The control cost is the likelihood ratio between the sampling and the natural distributions of the knot.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     * 
     * @param params Parameters of the MPPI optimizer.
     * @param mean Knot of the mean plan.
     * @param du Noise of the knot.
     * 
     * @return Control cost of the knot.
     */
    template <std::size_t NU, std::size_t ND>
    __device__ __forceinline__ float control_cost(
        const Parameters<NU, ND>& params,
        const trajectory::Knot<NU, ND>& mean,
        const trajectory::Knot<NU, ND>& du
    )
    {
        float c = 0.0f;

        #pragma unroll
        for (int d = 0; d < ND; ++d) {

            #pragma unroll
            for (int u = 0; u < NU; ++u) {
                const float r = params.control_cost[d][u];
                const float input = mean[d][u];
                const float n = du[d][u];
                c += r * (input * n + 0.5f * input * input);
            }
        }

        return c;
    }

} // namespace peach::control::mppi::sampling
