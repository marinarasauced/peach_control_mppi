// =================================================================================================
// covariance.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains diagonal covariance adaptation of the sampling noise, with a wide-tail
// exploration mixture.
//
// References :
// - Hansen, The CMA Evolution Strategy: A Tutorial (2016).
//
// =================================================================================================

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"


namespace peach::control::mppi::sampling {

    namespace impl {

        /**
         * @brief Returns the index of the first knot that receives noise.
         * 
         * @details
         * Smooth splines clamp knot 0 for continuity at the anchor.
         * A zero-order hold has no continuity across knot boundaries, so knot 0 is also sampled.
         */
        __host__ __device__ __forceinline__ std::uint32_t first_free_knot(
            trajectory::Spline kind
        )
        {
            return kind == trajectory::Spline::Zero ? 0u : 1u;
        }

    } // namespace impl


    /// Result of the wide-tail rollouts in one iteration.
    enum class WideTail : std::uint8_t {
        None,                                           ///< The wide-tail rollouts are not competitive.
        Competitive,                                    ///< The wide-tail rollouts have at least half of their expected weight.
        Won                                             ///< A wide-tail rollout has the smallest cost.
    };


    /**
     * @brief Parameters of diagonal covariance matrix adaptation with a wide-tail exploration mixture.
     * 
     * @details
     * When `enabled` is true, a fraction `wide_fraction` of rollouts always samples at the baseline `noise_std`, while the remaining rollouts sample at an adapted per-channel multiplier in `[min_multiplier, max_multiplier]`.
     * After each optimization, the squared multipliers update via an asymmetric exponential moving average toward the weighted second moment of the perturbations.
     */
    struct CovarianceParameters {

        bool enabled = false;
        float beta_down = 0.20f;
        float beta_up = 0.50f;
        float min_multiplier = 0.05f;
        float max_multiplier = 1.50f;
        float wide_fraction = 0.128f;
        float path_rate = 0.25f;
        float path_gain = 6.0f;


        /**
         * @brief Checks that all covariance adaptation parameters are finite and in range.
         * 
         * @return True if disabled or valid.
         */
        bool valid(
        ) const
        {
            if (!enabled) { return true; }

            const bool rates = std::isfinite(beta_down) && beta_down > 0.0f && beta_down <= 1.0f && std::isfinite(beta_up) && beta_up > 0.0f && beta_up <= 1.0f;
            const bool bounds = std::isfinite(min_multiplier) && min_multiplier > 0.0f && std::isfinite(max_multiplier) && max_multiplier >= min_multiplier;
            const bool mixture = std::isfinite(wide_fraction) && wide_fraction >= 0.0f && wide_fraction < 1.0f;
            const bool path = std::isfinite(path_rate) && path_rate > 0.0f && path_rate <= 1.0f && std::isfinite(path_gain) && path_gain > 0.0f;

            return rates && bounds && mixture && path;
        }
    };


    /**
     * @brief Adaptive per-order and per-channel `noise_std` multipliers with a wide-tail exploration mixture.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <std::size_t NU, std::size_t ND>
    struct CovarianceAdapter {

        bool enabled = false;
        ::cuda::std::array<::cuda::std::array<float, NU>, ND> std_multiplier{};
        std::uint32_t wide_count = 0;


        /**
         * @brief Resets all adaptive multipliers to 1.
         * 
         * @param params Covariance adapation parameters.
         * @param samples Number of rollouts per iteration.
         */
        void reset(
            const CovarianceParameters& params,
            std::uint32_t samples
        )
        {
            enabled = params.enabled;
            for (std::size_t d = 0; d < ND; ++d) {
                for (std::size_t u = 0; u < NU; ++u) {
                    std_multiplier[d][u] = 1.0f;
                }
            }
            wide_count = params.enabled ? static_cast<std::uint32_t>(std::round(params.wide_fraction * static_cast<float>(samples))) : 0u;
        }


        /**
         * @brief Returns the `noise_std` multiplier for rollout `k` or order `d` and channel `u`.
         * 
         * @param k Index of the rollout.
         * @param d Derivative order.
         * @param u Control input channel index.
         * 
         * @return 1 when disabled or for wide-tail rollouts, otherwise the adapted multiplier.
         */
        __host__ __device__ __forceinline__ float multiplier(
            std::uint32_t k,
            std::size_t d,
            std::size_t u
        ) const
        {
            return (!enabled || k < wide_count) ? 1.0f : std_multiplier[d][u];
        }


        /**
         * @brief Updates the adaptive multipliers on the host from the weighted second moments of the cycle.
         * 
         * @param cma Covariance matrix adaptation parameters.
         * @param params MPPI optimizer parameters supplying the baseline `noise_std`.
         * @param second_moments Weighted second moment `E_w[du^2]` per order and channel.
         */
        void update(
            const CovarianceParameters& cma,
            const Parameters<NU, ND>& params,
            const float* second_moments
        )
        {
            if (!cma.enabled) { return; }

            const float min_sq = cma.min_multiplier * cma.min_multiplier;
            const float max_sq = cma.max_multiplier * cma.max_multiplier;

            for (std::size_t d = 0; d < ND; ++d) {
                for (std::size_t u = 0; u < NU; ++u) {
                    const float base_std = params.noise_std[d][u];
                    if (!(base_std > 0.0f)) { continue; }

                    const float ratio = second_moments[d * NU + u] / (base_std * base_std);
                    if (!std::isfinite(ratio)) { continue; }

                    const float current_sq = std_multiplier[d][u] * std_multiplier[d][u];
                    const float beta = ratio > current_sq ? cma.beta_up : cma.beta_down;
                    const float next_sq = std::clamp((1.0f - beta) * current_sq + beta * ratio, min_sq, max_sq);
                    std_multiplier[d][u] = std::sqrt(next_sq);
                }
            }
        }


        /**
         * @brief Updates the adaptive multipliers using a per-knot evolution path gated by the wide-tail scouts.
         * 
         * @param cma Covariance matrix adaptation parameters.
         * @param params MPPI optimizer parameters supplying the baseline `noise_std`.
         * @param second_moments Weighted second moment `E_w[du^2]` per order and channel.
         * @param wide Result of the wide-tail rollouts.
         * @param knots_before Mean knots before the optimization update.
         * @param knots_after Mean knots after the optimization update.
         * @param knot_count Number of knots in the plan.
         * @param[out] evolution_path Per-knot signed EMA buffer of length `knot_count * ND * NU`.
         */
        void update(
            const CovarianceParameters& cma,
            const Parameters<NU, ND>& params,
            const float* second_moments,
            WideTail wide,
            const float* knots_before,
            const float* knots_after,
            std::size_t knot_count,
            float* evolution_path
        )
        {
            if (!cma.enabled) { return; }

            const bool wide_won = wide == WideTail::Won;
            const bool wide_competitive = wide != WideTail::None;
            const std::size_t first = impl::first_free_knot(params.spline);
            const float inv_knots = knot_count > first ? 1.0f / static_cast<float>(knot_count - first) : 0.0f;
            const float cp = cma.path_rate;
            const float gain_sq = cma.path_gain * cma.path_gain;
            float target[ND * NU] = {};

            for (std::size_t i = first; i < knot_count; ++i) {
                for (std::size_t d = 0; d < ND; ++d) {
                    for (std::size_t u = 0; u < NU; ++u) {
                        const std::size_t idx = (i * ND + d) * NU + u;
                        const float step = knots_after[idx] - knots_before[idx];
                        const float ep = (1.0f - cp) * evolution_path[idx] + cp * step;
                        evolution_path[idx] = ep;
                        target[d * NU + u] += ep * ep;
                    }
                }
            }

            for (std::size_t d = 0; d < ND; ++d) {
                for (std::size_t u = 0; u < NU; ++u) {
                    const std::size_t ch = d * NU + u;
                    const float path_moment = target[ch] * inv_knots * gain_sq;
                    const float base_var = params.noise_std[d][u] * params.noise_std[d][u];

                    if (wide_won) {
                        target[ch] = std::max(path_moment, std::max(second_moments[ch], base_var));
                    } else if (wide_competitive) {
                        target[ch] = std::max(path_moment, second_moments[ch]);
                    } else {
                        target[ch] = path_moment;
                    }
                }
            }

            update(cma, params, target);
        }
    };

} // namespace peach::control::mppi::sampling
