// =================================================================================================
// parameters.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the runtime parameters of the planner, the commander, and the delay, their
// errors, and their checks.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>


namespace peach::control::mppi::runtime {

    /**
     * @brief Runtime parameter errors.
     * 
     * @details
     * The value is `None` if the parameters are accepted.
     */
    enum class RuntimeParametersError : std::uint8_t {
        None,
        CommandPeriod,
        DataTimeout,
        DelayMargin,
        DelayMax,
        DelayMin,
        DelayWindow,
        Iterations,
        KeepOrders,
        PlanPeriod,
        PlanTimeout
    };


    /**
     * @brief Runtime parameter error messages.
     * 
     * @param e Runtime parameter error.
     * 
     * @return Null-terminated text that explains the error.
     */
    inline const char* message(
        RuntimeParametersError e
    )
    {
        switch (e) {
            case RuntimeParametersError::None: { return "ok"; }
            case RuntimeParametersError::CommandPeriod: { return "command_period must be finite and greater than 0"; }
            case RuntimeParametersError::DataTimeout: { return "data_timeout must be finite and greater than 0"; }
            case RuntimeParametersError::DelayMargin: { return "delay.margin must be finite and greater than or equal to 0"; }
            case RuntimeParametersError::DelayMax: { return "delay.max must be finite, at least delay.min, and less than plan_period"; }
            case RuntimeParametersError::DelayMin: { return "delay.min must be finite and greater than or equal to 0"; }
            case RuntimeParametersError::DelayWindow: { return "delay.window must be at least 1"; }
            case RuntimeParametersError::Iterations: { return "iterations must be at least 1"; }
            case RuntimeParametersError::KeepOrders: { return "keep_orders must be at most the derivative orders of the controller"; }
            case RuntimeParametersError::PlanPeriod: { return "plan_period must be finite and at least command_period"; }
            case RuntimeParametersError::PlanTimeout: { return "plan_timeout must be finite and greater than plan_period"; }
        }

        return "unknown error";
    }


    /**
     * @brief Parameters of the delay from the start of a plan cycle to the anchor time of its plan.
     */
    struct DelayParameters {

        double min;             ///< Smallest delay in seconds.
        double max;             ///< Largest delay in seconds, which the first cycle uses.
        double margin;          ///< Margin over the longest recent cycle in seconds.
        std::size_t window;     ///< Number of recent cycles that the delay and the real-time factor use.


        /**
         * @brief Checks that the delay parameters are finite and in range.
         * 
         * @return Runtime parameter error or none.
         */
        RuntimeParametersError check(
        ) const
        {
            if (!(std::isfinite(min) && min >= 0.0)) { return RuntimeParametersError::DelayMin; }
            if (!(std::isfinite(max) && max >= min)) { return RuntimeParametersError::DelayMax; }
            if (!(std::isfinite(margin) && margin >= 0.0)) { return RuntimeParametersError::DelayMargin; }
            if (window == 0) { return RuntimeParametersError::DelayWindow; }

            return RuntimeParametersError::None;
        }
    };


    /**
     * @brief Parameters of the planner and the commander.
     */
    struct RuntimeParameters {

        double data_timeout;        ///< Largest age of the estimate and of the input in seconds before the planner stops the robot.
        std::size_t keep_orders;    ///< Derivative orders of the plan that move to the anchor time.
        std::size_t iterations;     ///< Optimization iterations per plan cycle.
        double command_period;      ///< Command period in seconds.
        double plan_period;         ///< Plan period in seconds.
        double plan_timeout;        ///< Time without a new plan in seconds before the commander sends the stop command.
        DelayParameters delay;      ///< Delay from the start of a plan cycle to the anchor time of its plan.


        /**
         * @brief Checks that all parameters are finite and in range.
         * 
         * @return Runtime parameter error or none.
         */
        RuntimeParametersError check(
        ) const
        {
            if (!(std::isfinite(data_timeout) && data_timeout > 0.0)) { return RuntimeParametersError::DataTimeout; }
            if (iterations == 0) { return RuntimeParametersError::Iterations; }
            if (!(std::isfinite(command_period) && command_period > 0.0)) { return RuntimeParametersError::CommandPeriod; }
            if (!(std::isfinite(plan_period) && plan_period >= command_period)) { return RuntimeParametersError::PlanPeriod; }
            if (!(std::isfinite(plan_timeout) && plan_timeout > plan_period)) { return RuntimeParametersError::PlanTimeout; }
            if (const RuntimeParametersError e = delay.check(); e != RuntimeParametersError::None) { return e; }
            if (delay.max >= plan_period) { return RuntimeParametersError::DelayMax; }

            return RuntimeParametersError::None;
        }


        /**
         * @brief Checks the parameters and that a controller can keep `keep_orders`.
         * 
         * @param orders Derivative orders per knot of the controller.
         * 
         * @return Runtime parameter error or none.
         */
        RuntimeParametersError check_orders(
            std::size_t orders
        ) const
        {
            if (const RuntimeParametersError e = check(); e != RuntimeParametersError::None) { return e; }

            return keep_orders > orders ? RuntimeParametersError::KeepOrders : RuntimeParametersError::None;
        }
    };

} // namespace peach::control::mppi::runtime
