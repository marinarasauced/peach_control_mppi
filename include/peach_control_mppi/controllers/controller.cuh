// =================================================================================================
// controller.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the concept that an MPPI controller must satisfy.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>
#include <cuda/std/concepts>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/status.cuh"


namespace peach::control::mppi {

    /**
     * @brief Requirements on an MPPI controller.
     * 
     * @details
     * A controller optimizes a plan of knots from a state.
     * The plan can be sampled, moved in time and held.
     * Controller specific methods, such as `set_cost`, are not part of the concept.
     * 
     * @tparam T Type to check.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <typename T, std::size_t NX, std::size_t NU, std::size_t ND>
    concept Controller =
        requires(
            T& controller,
            const T& view,
            const ::cuda::std::array<float, NX>& x0,
            const ::cuda::std::array<float, NU>& value,
            const Parameters<NU, ND>& params,
            const float* in,
            float* out,
            std::size_t n,
            std::size_t keep,
            double t
        )
        {
            { controller.optimize(x0) } -> ::cuda::std::same_as<Status>;
            { controller.set_params(params) } -> ::cuda::std::same_as<Status>;
            { controller.set_field(in, n) } -> ::cuda::std::same_as<Status>;
            { controller.set_knots(in, n) } -> ::cuda::std::same_as<Status>;
            { controller.reanchor(t, keep) } -> ::cuda::std::same_as<Status>;
            { controller.hold(value, t) } -> ::cuda::std::same_as<Status>;
            { view.knots() } -> ::cuda::std::convertible_to<const float*>;
            { view.knots_length() } -> ::cuda::std::convertible_to<std::size_t>;
            { view.phase() } -> ::cuda::std::convertible_to<std::uint32_t>;
            { view.samples() } -> ::cuda::std::convertible_to<std::size_t>;
            { view.costs(out, n) } -> ::cuda::std::same_as<Status>;
            { view.effective_sample_size() } -> ::cuda::std::convertible_to<float>;
            { view.noise_key() } -> ::cuda::std::same_as<sampling::Key>;
            { view.params() } -> ::cuda::std::convertible_to<const Parameters<NU, ND>&>;
            { view.anchor() } -> ::cuda::std::convertible_to<double>;
            { view.sample(t) } -> ::cuda::std::same_as<::cuda::std::array<::cuda::std::array<float, NU>, 3>>;
        };

} // namespace peach::control::mppi
