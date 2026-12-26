#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

#include "peach_control_mppi/update/weighting.cuh"


/// Host reference of the weighting kernels.
namespace support::weighting {

    namespace impl {

        /**
         * @brief Returns the smallest finite cost.
         * 
         * @param costs Total cost of each rollout.
         * @param n Number of rollouts.
         * 
         * @return Smallest cost or infinity.
         */
        inline float cost_min(
            const float* costs,
            std::size_t n
        )
        {
            float min = std::numeric_limits<float>::infinity();
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(costs[i])) {
                    min = std::fmin(min, costs[i]);
                }
            }

            return min;
        }

    } // namespace impl


    /**
     * @brief Returns the effective sample size of the weights.
     * 
     * @param costs Total cost of each rollout.
     * @param n Number of rollouts.
     * @param temperature Temperature of the path integral weights.
     * 
     * @return Effective sample size.
     */
    inline float effective_sample_size(
        const float* costs,
        std::size_t n,
        float temperature
    )
    {
        const float min = impl::cost_min(costs, n);
        if (!std::isfinite(min)) { return 0.0f; }

        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            const float w = peach::control::mppi::weighting::weight(costs[i], min, temperature);
            sum += w;
            sum_sq += w * w;
        }

        return peach::control::mppi::weighting::effective_sample_size(sum, sum_sq);
    }


    /**
     * @brief Returns the effective temperature scaled by the spread of the costs.
     * 
     * @details
     * The `temperature` is scaled by the standard deviation of the finite costs measured from the smallest cost.
     * With this scaled temperature, the weights do not depend on the scale of the cost.
     * 
     * @param temperature Relative temperature.
     * @param costs Total cost of each rollout.
     * @param n Number of rollouts.
     * 
     * @return Temperature in cost units.
     */
    inline float effective_temperature(
        float temperature,
        const float* costs,
        std::size_t n
    )
    {
        const float min = impl::cost_min(costs, n);
        if (!std::isfinite(min)) { return temperature; }

        float count = 0.0f;
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(costs[i])) {
                const float d = costs[i] - min;
                count += 1.0f;
                sum += d;
                sum_sq += d * d;
            }
        }

        return peach::control::mppi::weighting::temperature_from_spread(temperature, count, sum, sum_sq);
    }

} // namespace support::weighting
