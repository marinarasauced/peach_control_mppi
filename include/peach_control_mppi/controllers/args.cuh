// =================================================================================================
// args.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the per-cycle values that one MPPI optimization iteration passes to the
// rollout kernels.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/covariance.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"


namespace peach::control::mppi::controllers {

    /**
     * @brief Values of one optimization iteration that change per cycle.
     *
     * @details
     * The controller copies it to the device before the kernels run.
     * The kernels read it through a pointer, so a CUDA graph keeps fixed kernel arguments.
     *
     * @tparam D Dynamics type.
     * @tparam C Cost type.
     * @tparam NX_ Number of state dimensions.
     * @tparam NU_ Number of control input dimensions.
     * @tparam ND_ Number of derivative components.
     */
    template <typename D, typename C, std::size_t NX_, std::size_t NU_, std::size_t ND_>
    struct Args {

        static constexpr std::size_t NX = NX_;
        static constexpr std::size_t NU = NU_;
        static constexpr std::size_t ND = ND_;

        /// Dynamics of the task.
        D dynamics;
        /// Cost of the task.
        C cost;
        /// Step data of the task, in device memory.
        dynamics::Field field;
        /// Parameters of the MPPI optimizer.
        Parameters<NU_, ND_> params;
        /// Noise key of the iteration.
        sampling::Key key;
        /// State at the start of the horizon.
        ::cuda::std::array<float, NX_> x0;
        /// Number of steps from knot 0 to the first step of the horizon.
        std::uint32_t phase;
        /// Number of steps in the horizon.
        std::uint32_t horizon;
        /// Adaptive `noise_std` multipliers for diagonal covariance matrix adaptation.
        sampling::CovarianceAdapter<NU_, ND_> covariance{};
        /// Noise of the iteration in device memory, or null.
        const float* noise = nullptr;
        /// Number of rollouts in `noise`.
        std::uint32_t noise_samples = 0;
    };

} // namespace peach::control::mppi::controllers
