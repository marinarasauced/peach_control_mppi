// =================================================================================================
// task.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the concepts of a task and its converter, and stamped values.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <vector>

#include <cuda/std/array>
#include <cuda/std/concepts>


namespace peach::control::mppi::runtime {

    /**
     * @brief Value with the clock time in seconds at which it is valid.
     * 
     * @tparam T Value type.
     */
    template <typename T>
    struct Stamped {

        T value;
        double stamp;
    };


    /// State of the robot at a clock time.
    template <std::size_t NX>
    using Estimate = Stamped<::cuda::std::array<float, NX>>;


    /**
     * @brief Requirements on the part of a task that converts the plan into commands.
     * 
     * @details
     * The commander keeps its own copy, so it should be small and copyable.
     * The `command` method gets the plan sample at a clock time.
     * The `stop` method is the command when there is no valid plan.
     * 
     * @tparam C Type to check.
     * @tparam NU Number of control input dimensions.
     */
    template <typename C, std::size_t NU>
    concept Converter = 
        requires {
            typename C::Command;
        }
     && ::cuda::std::copyable<C>
     && requires(
            C& converter,
            const C& view,
            double t,
            const ::cuda::std::array<::cuda::std::array<float, NU>, 3>& u
        )
        {
            { converter.command(t, u) } -> ::cuda::std::same_as<typename C::Command>;
            { view.stop() } -> ::cuda::std::same_as<typename C::Command>;
        };


    /**
     * @brief Requirements on a task that serves as the link between the robot and the controller.
     * 
     * @details
     * The `update` method makes the cost of a plan cycle from the input and the initial state.
     * The `predict` method moves a state from one clock time to another with the plan that the robot runs.
     * The plan is checked as a function pointer, but any callable that gives the plan sample at a clock time works.
     * The `rest` method is the control input that holds the robot where the state is.
     * The `converter` method gives the part of the task that the commander uses.
     * 
     * @tparam T Type to check.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     */
    template <typename T, std::size_t NX, std::size_t NU>
    concept Task = 
        requires {
            typename T::Converter;
            typename T::Cost;
            typename T::Input;
        }
     && Converter<typename T::Converter, NU>
     && requires(
            T& task,
            const T& view,
            const typename T::Input& input,
            const ::cuda::std::array<float, NX>& x,
            std::vector<float>& field,
            double t,
            ::cuda::std::array<::cuda::std::array<float, NU>, 3> (*plan)(double)
        )
        {
            { task.update(input, x, field) } -> ::cuda::std::same_as<typename T::Cost>;
            { task.predict(x, t, t, plan) } -> ::cuda::std::same_as<::cuda::std::array<float, NX>>;
            { view.rest(x) } -> ::cuda::std::same_as<::cuda::std::array<float, NU>>;
            { view.converter() } -> ::cuda::std::convertible_to<typename T::Converter>;
        };

} // namespace peach::control::mppi::runtime
