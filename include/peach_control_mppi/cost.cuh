// =================================================================================================
// cost.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the concept of the task cost: the running cost and the terminal cost.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include <cuda/std/array>
#include <cuda/std/concepts>
#include <cuda/std/type_traits>

#include "peach_control_mppi/dynamics.cuh"


namespace peach::control::mppi {

    namespace cost {

        /**
         * @brief Returns the terminal cost of the state at the end of the horizon.
         * 
         * @tparam C Cost type that must satisfy `Cost`.
         * @tparam NX Number of state dimensions.
         * 
         * @param cost Cost of the task.
         * @param x Final state of the rollout.
         * 
         * @return Terminal cost.
         */
        template <typename C, std::size_t NX>
        __host__ __device__ __forceinline__ float terminal_cost(
            const C& cost,
            const ::cuda::std::array<float, NX>& x
        )
        {
            if constexpr (requires { cost.terminal_cost(x); }) {
                return cost.terminal_cost(x);
            } else {
                return 0.0f;
            }
        }


        /**
         * @brief Returns the terminal cost of the state at the end of the horizon using data in `field` if the cost requires it.
         * 
         * @tparam C Cost type that must satisfy `Cost`.
         * @tparam NX Number of state dimensions.
         * 
         * @param cost Cost of the task.
         * @param x Final state of the rollout.
         * @param field Additional data required by the cost.
         * 
         * @return Terminal cost.
         */
        template <typename C, std::size_t NX>
        __host__ __device__ __forceinline__ float terminal_cost_with_field(
            const C& cost,
            const ::cuda::std::array<float, NX>& x,
            dynamics::Field field
        )
        {
            if constexpr (requires { cost.terminal_cost_with_field(x, field); }) {
                return cost.terminal_cost_with_field(x, field);
            } else {
                return terminal_cost(cost, x);
            }
        }


        /**
         * @brief Returns the running cost of one step using the data in `field` if the cost requires it.
         * 
         * @tparam C Cost type that must satisfy `Cost`.
         * @tparam NX Number of state dimensions.
         * @tparam Info Type of the step info or `NoInfo`.
         * 
         * @param cost Cost of the task.
         * @param x State after the step.
         * @param info Step info from the dynamics.
         * @param field Additional data required by the cost.
         * 
         * @return Running cost per second.
         */
        template <typename C, std::size_t NX, typename Info>
        __host__ __device__ __forceinline__ float running_cost_with_field(
            const C& cost,
            const ::cuda::std::array<float, NX>& x,
            const Info& info,
            dynamics::Field field
        )
        {
            if constexpr (requires { cost.running_cost_with_field(x, info, field); }) {
                return cost.running_cost_with_field(x, info, field);
            } else {
                return cost.running_cost(x, info);
            }
        }

    } // namespace cost


    /**
     * @brief Requirements on the cost of the task.
     * 
     * @tparam C Type to check.
     * @tparam NX Number of state dimensions.
     * @tparam Info Type of the step info or `NoInfo`.
     */
    template <typename C, std::size_t NX, typename Info>
    concept Cost =
        ::cuda::std::is_trivially_copyable_v<C>
     && requires(
            const C& cost,
            const ::cuda::std::array<float, NX>& x,
            const Info& info
        )
        {
            { cost.running_cost(x, info) } -> ::cuda::std::convertible_to<float>;
        };

} // namespace peach::control::mppi
