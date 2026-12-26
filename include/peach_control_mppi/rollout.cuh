// =================================================================================================
// rollout.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the batch of rollouts of one iteration and the walker over the steps of one
// rollout.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda/std/array>
#include <cuda/std/limits>
#include <cuda/std/utility>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/control_cost.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"


namespace peach::control::mppi::rollout {

    /**
     * @brief Batch of rollouts for one optimization iteration.
     * 
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <std::size_t NU, std::size_t ND>
    struct Batch {

        const Parameters<NU, ND>* params;
        const float* knots;
        std::uint32_t count;
        std::uint32_t phase;
        /// Noise of the iteration in device memory, or null.
        const float* noise = nullptr;
        /// Number of rollouts in `noise`.
        std::uint32_t noise_samples = 0;
    };


    template <std::size_t NU, std::size_t ND>
    __device__ __forceinline__ ::cuda::std::pair<trajectory::Knot<NU, ND>, float> knot(
        const Batch<NU, ND>& rollouts,
        std::uint32_t k,
        std::uint32_t i
    )
    {
        const Parameters<NU, ND>& params = *rollouts.params;
        const trajectory::Knot<NU, ND> mean = trajectory::knots::knot<NU, ND>(rollouts.knots, i);
        const trajectory::Knot<NU, ND> du = sampling::noise(params, rollouts.noise, rollouts.noise_samples, k, i);
        trajectory::Knot<NU, ND> values = mean;

        #pragma unroll
        for (std::size_t d = 0; d < ND; ++d) {

            #pragma unroll
            for (std::size_t u = 0; u < NU; ++u) {

                values[d][u] += du[d][u];
            }
        }

        return {values, sampling::control_cost(params, mean, du)};
    }


    namespace impl {

        /**
         * @brief Walker over the steps of one rollout.
         * 
         * @details
         * Holds the knots of the current segment and draws each knot once.
         * The last knot is held after the end of the knots.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         */
        template <std::size_t NU, std::size_t ND>
        struct Walker {

            const Batch<NU, ND>* rollouts;
            std::uint32_t k;
            trajectory::Knot<NU, ND> knot_left;
            trajectory::Knot<NU, ND> knot_right;
            std::uint32_t i;
            std::uint32_t r;
            std::uint32_t next;
            float control_cost;


            /**
             * @brief Starts a walk at the first step of the horizon.
             * 
             * @param rollouts Rollouts of the iteration.
             * @param k Index of the rollout.
             * 
             * @return Walker with knot 0 drawn.
             */
            __device__ __forceinline__ static Walker start(
                const Batch<NU, ND>& rollouts,
                std::uint32_t k
            )
            {
                const std::uint32_t m = rollouts.params->steps_per_spline_segment;
                const std::uint32_t raw_i = rollouts.phase / m;
                const std::uint32_t i = raw_i < rollouts.count ? raw_i : rollouts.count - 1;
                const std::uint32_t r = rollouts.phase % m;

                float control_cost = 0.0f;
                trajectory::Knot<NU, ND> current{};
                for (std::uint32_t idx = 0; idx <= i; ++idx) {
                    const ::cuda::std::pair<trajectory::Knot<NU, ND>, float> s = knot(rollouts, k, idx);
                    current = s.first;
                    control_cost += s.second;
                }

                return {&rollouts, k, current, current, i, r, i + 1, control_cost};
            }


            /**
             * @brief Returns the control input of the current step.
             * 
             * @return Control input value and its derivatives.
             */
            __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, NU>, 3> input(
            )
            {
                if (next <= i + 1 && next < rollouts->count) {
                    draw();
                }

                if (i >= rollouts->count - 1) {
                    ::cuda::std::array<::cuda::std::array<float, NU>, 3> held{};

                    #pragma unroll
                    for (std::size_t d = 0; d < ND; ++d) {
                        held[d] = knot_left[d];
                    }

                    return held;
                }

                const Parameters<NU, ND>& params = *rollouts->params;

                return trajectory::spline::evaluate<NU, ND>(params.spline, knot_left, knot_right, r, params.steps_per_spline_segment, params.h());
            }


            /**
             * @brief Moves to the next step.
             */
            __device__ __forceinline__ void advance(
            )
            {
                r += 1;
                if (r == rollouts->params->steps_per_spline_segment) {
                    r = 0;
                    i += 1;
                    knot_left = knot_right;
                }
            }


            /**
             * @brief Draws the knots that the walk did not reach, for their control cost.
             */
            __device__ __forceinline__ void finish(
            )
            {
                while (next < rollouts->count) {
                    control_cost += knot(*rollouts, k, next).second;
                    next += 1;
                }
            }


            /**
             * @brief Draws the next knot as the right knot.
             */
            __device__ __forceinline__ void draw(
            )
            {
                const ::cuda::std::pair<trajectory::Knot<NU, ND>, float> s = knot(*rollouts, k, next);
                knot_right = s.first;
                control_cost += s.second;
                next += 1;
            }
        };

    } // namespace impl


    /**
     * @brief Returns the total cost to go of rollout `k` over the horizon.
     * 
     * @tparam D Dynamics type that must satisfy `Dynamics`.
     * @tparam C Cost type that must satisfy `Cost`.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     * 
     * @param rollouts Rollouts of the iteration.
     * @param dynamics Dynamics of the task.
     * @param cost Cost of the task.
     * @param field Additional data required by the dynamics and/or cost.
     * @param x0 State at the start of the horizon.
     * @param horizon Number of steps in the horizon.
     * @param k Index of the rollout.
     * 
     * @return Total cost or infinity.
     */
    template <typename D, typename C, std::size_t NX, std::size_t NU, std::size_t ND>
    requires Dynamics<D, NX, NU> && Cost<C, NX, typename D::Info>
    __device__ __forceinline__ float cost_to_go(
        const Batch<NU, ND>& rollouts,
        const D& dynamics,
        const C& cost,
        dynamics::Field field,
        const ::cuda::std::array<float, NX>& x0,
        std::uint32_t horizon,
        std::uint32_t k
    )
    {
        const Parameters<NU, ND>& params = *rollouts.params;
        impl::Walker<NU, ND> walker = impl::Walker<NU, ND>::start(rollouts, k);
        ::cuda::std::array<float, NX> x = x0;
        float sum_state = 0.0f;

        for (std::uint32_t t = 0; t < horizon; ++t) {
            const auto stepped = dynamics::step_with_field(dynamics, x, walker.input(), params.dt, field);
            x = stepped.first;

            sum_state += cost::running_cost_with_field(cost, x, stepped.second, field) * params.dt;
            walker.advance();
        }
        sum_state += cost::terminal_cost_with_field(cost, x, field);
        walker.finish();

        const float total = sum_state + walker.control_cost * params.h();

        return isnan(total) ? ::cuda::std::numeric_limits<float>::infinity() : total;
    }

} // namespace peach::control::mppi::rollout
