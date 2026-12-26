// =================================================================================================
// weighting.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the path integral weights of the rollouts, the temperature scaling, and the
// effective sample size.
//
// References :
// - Williams et al., Information-Theoretic Model Predictive Control: Theory and Applications
//   to Autonomous Driving (2018).
//
// =================================================================================================

#pragma once

#include <cmath>


namespace peach::control::mppi::weighting {

    /**
     * @brief Returns the unnormalized path integral weight of a rollout.
     * 
     * @param cost Total cost of the rollout.
     * @param cost_min Smallest cost to go of all rollouts.
     * @param temperature Temperature of the path integral weights.
     * 
     * @return Weight in [0, 1].
     */
    __host__ __device__ __forceinline__ float weight(
        float cost,
        float cost_min,
        float temperature
    )
    {
        using std::isfinite;
        if (!(isfinite(cost) && isfinite(cost_min))) { return 0.0f; }
        return expf((cost_min - cost) / temperature);
    }


    /**
     * @brief Returns the temperature scaled by the spread of the costs.
     * 
     * @details
     * The spread is the standard deviation of the finite costs measured from the smallest cost.
     * 
     * @param temperature Relative temperature.
     * @param count Number of finite costs.
     * @param sum Sum of the finite costs minus the smallest cost.
     * @param sum_sq Sum of the squares of the finite costs minus the smallest cost.
     * 
     * @return Temperature in cost units.
     */
    __host__ __device__ __forceinline__ float temperature_from_spread(
        float temperature,
        float count,
        float sum,
        float sum_sq
    )
    {
        using std::isfinite;
        if (!(count > 0.0f)) { return temperature; }
        const float mean = sum / count;
        const float var = sum_sq / count - mean * mean;
        const float spread = isfinite(var) && var > 0.0f ? sqrtf(var) : 0.0f;

        return temperature * fmaxf(spread, 1.0e-12f);
    }


    /**
     * @brief Returns the effective sample size from the sums of the weights.
     * 
     * @param sum Sum of the weights.
     * @param sum_sq Sum of the squared weights.
     * 
     * @return Effective sample size, or zero if `sum_sq` is not greater than zero.
     */
    __host__ __device__ __forceinline__ float effective_sample_size(
        float sum,
        float sum_sq
    )
    {
        return sum_sq > 0.0f ? sum * sum / sum_sq : 0.0f;
    }

} // namespace peach::control::mppi::weighting
