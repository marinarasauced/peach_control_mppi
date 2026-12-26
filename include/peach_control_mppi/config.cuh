// =================================================================================================
// config.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the parameters and the error handling for the mppi controller(s).
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"


namespace peach::control::mppi {

    namespace impl {

        /**
         * @brief Tells if all values of a knot satisfy a predicate.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * @tparam F Type of the predicate.
         * 
         * @param knot Values to check.
         * @param predicate Predicate on one value.
         * 
         * @return True if `predicate` is true for all values.
         */
        template <std::size_t NU, std::size_t ND, typename F>
        inline bool all(
            const trajectory::Knot<NU, ND>& knot,
            F predicate
        )
        {
            for (std::size_t d = 0; d < ND; ++d) {
                for (std::size_t u = 0; u < NU; ++u) {
                    if (!predicate(knot[d][u])) {
                        return false;
                    }
                }
            }

            return true;
        }


        /**
         * @brief Tells if a value is finite and not negative.
         * 
         * @param v Value to check.
         * 
         * @return True if `v` is finite and greater than or equal to zero.
         */
        inline bool finite_non_negative(
            float v
        )
        {
            return std::isfinite(v) && v >= 0.0f;
        }

    } // namespace impl


    /**
     * @brief Parameter errors.
     * 
     * @details
     * The value is `None` if the parameters are accepted.
     */
    enum class ParametersError : std::uint8_t {
        None,
        Cost,
        Covariance,
        Dt,
        Horizon,
        Knot,
        NoiseStd,
        Samples,
        StepsPerSplineSegment,
        Spline,
        Structure,
        Temperature,
        Threads
    };


    /**
     * @brief Parameter error messages.
     * 
     * @param e Parameter error.
     * 
     * @return Null-terminated text that explains the error.
     */
    inline const char* message(
        ParametersError e
    )
    {
        switch (e) {
            case ParametersError::None: { return "ok"; }
            case ParametersError::Cost: { return "control_cost must be finite and greater than or equal to zero"; }
            case ParametersError::Covariance: { return "the covariance adaptation parameters are out of range"; }
            case ParametersError::Dt: { return "dt must be finite and greater than 0"; }
            case ParametersError::Horizon: { return "horizon must be in [1, 4294967295]"; }
            case ParametersError::Knot: { return "the knot sequence length must match the controller"; }
            case ParametersError::NoiseStd: { return "noise_std must be finite and greater than or equal to 0"; }
            case ParametersError::Samples: { return "samples must be in [1, 4294967295]"; }
            case ParametersError::StepsPerSplineSegment: { return "steps_per_spline_segment must be greater than zero"; }
            case ParametersError::Spline: { return "spline derivative count must equal ND"; }
            case ParametersError::Structure: { return "dt, steps_per_spline_segment, and spline cannot change"; }
            case ParametersError::Temperature: { return "temperature must be finite and greater than 0"; }
            case ParametersError::Threads: { return "rollout threads must be in [0, 256]"; }
        }

        return "unknown error";
    }


    /**
     * @brief Parameters of one MPPI optimizer.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <std::size_t NU, std::size_t ND = 1>
    struct Parameters {
        
        ::cuda::std::array<::cuda::std::array<float, NU>, ND> control_cost;
        float dt;
        ::cuda::std::array<::cuda::std::array<float, NU>, ND> noise_std;
        float noise_correlation_time = 0.0f;
        std::uint32_t steps_per_spline_segment;
        trajectory::Spline spline;
        float temperature;


        /**
         * @brief Checks that all parameters are finite and in range.
         * 
         * @return Parameters error or none.
         */
        ParametersError check(
        ) const
        {
            if (!impl::all<NU, ND>(control_cost, impl::finite_non_negative)) {
                return ParametersError::Cost;
            }

            if (!(std::isfinite(dt) && dt > 0.0f)) {
                return ParametersError::Dt;
            }

            if (!impl::all<NU, ND>(noise_std, impl::finite_non_negative)) {
                return ParametersError::NoiseStd;
            }
            if (!(std::isfinite(noise_correlation_time) && noise_correlation_time >= 0.0f)) {
                return ParametersError::NoiseStd;
            }

            if (steps_per_spline_segment == 0) {
                return ParametersError::StepsPerSplineSegment;
            }

            if (trajectory::spline::derivative_count(spline) != ND) {
                return ParametersError::Spline;
            }

            if (!(std::isfinite(temperature) && temperature > 0.0f)) {
                return ParametersError::Temperature;
            }

            return ParametersError::None;
        }


        /**
         * @brief Checks that all parameters are consistent with an MPPI optimizer.
         * 
         * @details
         * The horizon and rollout counts must fit in 32 bits because they index the noise counter.
         * 
         * @param horizon Number of steps in the horizon.
         * @param samples Number of rollouts.
         * 
         * @return Parameters error or none.
         */
        ParametersError check_size(
            std::size_t horizon,
            std::size_t samples
        ) const
        {
            constexpr std::size_t MAX_UINT32 = std::numeric_limits<std::uint32_t>::max();

            if (const ParametersError e = check(); e != ParametersError::None) {
                return e;
            }

            const std::size_t knot_count = trajectory::knots::count_for_horizon(horizon, steps_per_spline_segment);
            if (horizon == 0 || horizon > MAX_UINT32 || knot_count > MAX_UINT32) {
                return ParametersError::Horizon;
            }
            if (samples == 0 || samples > MAX_UINT32) {
                return ParametersError::Samples;
            }

            return ParametersError::None;
        }


        /**
         * @brief Checks that all parameters are consistent with a running MPPI optimizer.
         * 
         * @param params New parameters to replace the running ones.
         * 
         * @return Parameters error or none.
         */
        ParametersError check_compatible(
            const Parameters& params
        ) const
        {
            if (params.dt != dt || params.steps_per_spline_segment != steps_per_spline_segment || params.spline != spline) {
                return ParametersError::Structure;
            }

            return ParametersError::None;
        }


        /**
         * @brief Computes the duration of a spline segment.
         * 
         * @return Duration of the segment in seconds.
         */
        __host__ __device__ __forceinline__ float h(
        ) const
        {
            return static_cast<float>(steps_per_spline_segment) * dt;
        }


        /**
         * @brief Creates parameters with the same noise standard deviation and control cost for all control input.
         * 
         * @param control_cost Diagonal of control cost matrix per order and channel.
         * @param dt Control period and integration step size in seconds.
         * @param noise_std Standard deviation of the knot noise per derivative component.
         * @param steps_per_spline_segment Control steps between two knots.
         * @param spline Interpolation method between knots.
         * @param temperature Temperature of the path integral weights.
         * 
         * @return The parameters.
         * 
         * @note The parameters are not checked.
         */
        static Parameters uniform(
            ::cuda::std::array<float, ND> control_cost,
            float dt,
            ::cuda::std::array<float, ND> noise_std,
            std::uint32_t steps_per_spline_segment,
            trajectory::Spline spline,
            float temperature
        )
        {
            Parameters params{};

            params.dt = dt;
            for (std::size_t d = 0; d < ND; ++d) {
                for (std::size_t u = 0; u < NU; ++u) {
                    params.noise_std[d][u] = noise_std[d];
                    params.control_cost[d][u] = control_cost[d];
                }
            }
            params.steps_per_spline_segment = steps_per_spline_segment;
            params.spline = spline;
            params.temperature = temperature;

            return params;
        }
    };

} // namespace peach::control::mppi
