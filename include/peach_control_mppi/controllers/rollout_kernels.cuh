// =================================================================================================
// rollout_kernels.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the CUDA kernel that computes the total cost of each rollout, with one
// thread per rollout.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include "peach_control_mppi/rollout.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"


namespace peach::control::mppi::controllers {

    /// Default threads per block of the rollout kernel.
    inline constexpr std::uint32_t ROLLOUT_BLOCK = 64;

    /// Largest threads per block of the rollout kernel.
    inline constexpr std::uint32_t ROLLOUT_MAX_BLOCK = 256;


    /**
     * @brief Writes the total cost of each rollout using one thread per rollout.
     *
     * @tparam A Type of the arguments that is an `Args`.
     *
     * @param args Arguments of the iteration, in device memory.
     * @param knots Knots of the mean plan.
     * @param len Number of floats in `knots`.
     * @param[out] costs Total cost of each rollout.
     * @param n Number of rollouts.
     */
    template <typename A>
    __global__ void __launch_bounds__(ROLLOUT_MAX_BLOCK) rollout_costs(
        const A* args,
        const float* knots,
        std::size_t len,
        float* costs,
        std::uint32_t n
    )
    {
        const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;

        if (k < n) {
            const A& a = *args;
            const std::uint32_t count = static_cast<std::uint32_t>(trajectory::knots::count<A::NU, A::ND>(len));
            const rollout::Batch<A::NU, A::ND> r{
                .params = &a.params,
                .knots = knots,
                .count = count,
                .phase = a.phase,
                .noise = a.noise,
                .noise_samples = a.noise_samples
            };
            costs[k] = rollout::cost_to_go(r, a.dynamics, a.cost, a.field, a.x0, a.horizon, k);
        }
    }

} // namespace peach::control::mppi::controllers
