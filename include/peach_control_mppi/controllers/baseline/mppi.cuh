// =================================================================================================
// mppi.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the baseline MPPI controller on the GPU, with one rollout per thread.
//
// References :
// - Williams et al., Information-Theoretic Model Predictive Control: Theory and Applications
//   to Autonomous Driving (2018).
//
// =================================================================================================

#pragma once

#include <cstddef>

#include "peach_control_mppi/controllers/rollout_mppi.cuh"
#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/dynamics.cuh"


namespace peach::control::mppi::controllers::baseline {

    /**
     * @brief MPPI controller on the GPU with one rollout per thread.
     *
     * @details
     * The plan is a spline of control input knots.
     * Each cycle optimizes the plan from the current state.
     *
     * @tparam D Dynamics type that satisfies `Dynamics`.
     * @tparam C Cost type that satisfies `Cost`.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <typename D, typename C, std::size_t NX, std::size_t NU, std::size_t ND = 1>
    requires Dynamics<D, NX, NU> && Cost<C, NX, typename D::Info>
    class BaselineMPPI : public RolloutMPPI<BaselineMPPI<D, C, NX, NU, ND>, D, C, NX, NU, ND> {
    };

} // namespace peach::control::mppi::controllers::baseline
