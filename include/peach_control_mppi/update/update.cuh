// =================================================================================================
// update.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the update of the mean value of one knot element.
//
// =================================================================================================

#pragma once


namespace peach::control::mppi {

    /**
     * @brief Returns the updated mean value of one knot element.
     * 
     * @param mean Mean value to be updated.
     * @param weighted_noise_sum Sum over the rollouts of weight times noise.
     * @param weight_sum Sum of the weights.
     * 
     * @return Updated mean value.
     */
    __host__ __device__ __forceinline__ float update(
        float mean,
        float weighted_noise_sum,
        float weight_sum
    )
    {
        return weight_sum > 0.0f ? mean + weighted_noise_sum / weight_sum : mean;
    }

} // namespace peach::control::mppi
