// =================================================================================================
// dynamics.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the concept of the task dynamics, the step data, and the step result.
//
// =================================================================================================

#pragma once

#include <cstddef>

#include <cuda/std/array>
#include <cuda/std/concepts>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/std/variant>


namespace peach::control::mppi {

    namespace dynamics {

        /**
         * @brief Data that the dynamics and the cost read at each step.
         * 
         * @details
         * The read-only floats in device memory necessary for the dynamics and cost.
         * Example: the height map of the terrain.
         */
        using Field = ::cuda::std::span<const float>;
        
        
        inline constexpr Field NoField{};                   ///< Empty step data.
        using NoInfo = ::cuda::std::monostate;              ///< Empty step info.


        /**
         * @brief Results of one dynamics step.
         * 
         * @details
         * Pairs the integration of the dynamics with info that the running cost needs.
         * `first` is the state after the step.
         * `second` is the step info required by the running cost.
         * 
         * @tparam NX Number of state dimensions.
         * @tparam Info Type of the step info or `NoInfo`.
         */
        template <std::size_t NX, typename Info>
        using Step = ::cuda::std::pair<::cuda::std::array<float, NX>, Info>;


        /**
         * @brief Advances the state by one step using data in `field` if the dynamics requires it.
         * 
         * @tparam D Dynamics type that must satisfy `Dynamics`.
         * @tparam NX Number of state dimensions.
         * @tparam NU Number of control input dimensions.
         * 
         * @param dynamics Dynamics of the task.
         * @param x Current state.
         * @param u Control input.
         * @param dt Duration of the step in seconds.
         * @param field Additional data required by the dynamics.
         * 
         * @return The state after the step and its info.
         */
        template <typename D, std::size_t NX, std::size_t NU>
        __host__ __device__ __forceinline__ auto step_with_field(
            const D& dynamics,
            const ::cuda::std::array<float, NX>& x,
            const ::cuda::std::array<::cuda::std::array<float, NU>, 3>& u,
            float dt,
            Field field
        )
        {
            if constexpr (requires { dynamics.step_with_field(x, u, dt, field); }) {
                return dynamics.step_with_field(x, u, dt, field);
            } else {
                return dynamics.step(x, u, dt);
            }
        }

    } // namespace dynamics


    /**
     * @brief Requirements on the dynamics of the task.
     * 
     * @tparam D Type to check.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     */
    template <typename D, std::size_t NX, std::size_t NU>
    concept Dynamics =
        ::cuda::std::is_trivially_copyable_v<D>
     && requires { typename D::Info; }
     && ::cuda::std::is_trivially_copyable_v<typename D::Info>
     && ::cuda::std::default_initializable<typename D::Info>
     && requires(
            const D& dynamics,
            const ::cuda::std::array<float, NX>& x,
            const ::cuda::std::array<::cuda::std::array<float, NU>, 3>& u,
            float dt
        )
        {
            { dynamics.step(x, u, dt) } -> ::cuda::std::same_as<dynamics::Step<NX, typename D::Info>>;
        };

} // namespace peach::control::mppi
