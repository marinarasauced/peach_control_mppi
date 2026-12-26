// =================================================================================================
// planner.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the planner, which runs the plan cycles of a controller for a task, and its
// cycle reports.
//
// =================================================================================================

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/controllers/controller.cuh"
#include "peach_control_mppi/runtime/anchored.cuh"
#include "peach_control_mppi/runtime/commander.cuh"
#include "peach_control_mppi/runtime/delay.cuh"
#include "peach_control_mppi/runtime/parameters.cuh"
#include "peach_control_mppi/runtime/task.cuh"
#include "peach_control_mppi/status.cuh"


namespace peach::control::mppi::runtime {

    /**
     * @brief Report of a plan cycle that made a plan.
     *
     * @details
     * The `anchor` is the clock time from which the new plan runs in seconds, the `delay` is the time from the start of the cycle to the anchor time in seconds, the `effective_sample_size` is the effective sample size of the last iteration, and `seconds` is the wall-clock duration of the cycle in seconds.
     */
    struct Cycle {

        double anchor;
        double delay;
        float effective_sample_size;
        double seconds;
    };


    /**
     * @brief Reasons for the stop command.
     *
     * @details
     * The reason is `Empty` if the estimate or the input is missing and `Stale` if the estimate or the input is older than `data_timeout`.
     */
    enum class Stop : std::uint8_t {
        Empty,
        Stale
    };


    /**
     * @brief Report of a plan cycle that did not run the controller.
     *
     * @details
     * The `command` is the stop command and the `reason` is the reason for it.
     *
     * @tparam C Command type.
     */
    template <typename C>
    struct Stopped {

        C command;
        Stop reason;
    };


    /// Result of a plan cycle that did not fail: a plan or the stop command.
    template <typename C>
    using Output = std::variant<Cycle, Stopped<C>>;


    /**
     * @brief Runs the plan cycles of a controller for a task on a clock that the caller owns.
     *
     * @tparam T Task type that satisfies `Task`.
     * @tparam K Controller type that satisfies `Controller` and has `set_cost` for the cost of the task.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <typename T, typename K, std::size_t NX, std::size_t NU, std::size_t ND>
    requires Task<T, NX, NU>
          && Controller<K, NX, NU, ND>
          && requires(K& controller, const typename T::Cost& cost) { controller.set_cost(cost); }
    class Planner {
    public:

        using Converter = typename T::Converter;
        using Command = typename Converter::Command;


        /**
         * @brief Makes a planner of a task and a controller.
         *
         * @details
         * Check the `error` method before the first cycle.
         *
         * @param task Task.
         * @param controller Controller prepared with `init`.
         * @param params Runtime parameters.
         */
        Planner(
            T task,
            K&& controller,
            const RuntimeParameters& params
        ) :
            task_(std::move(task)),
            controller_(std::move(controller)),
            params_(params),
            error_(params.check_orders(ND)),
            delay_(params.delay, params.command_period),
            origin_(std::chrono::steady_clock::now()),
            buffer_(std::make_shared<AnchoredBuffer>(controller_.knots_length()))
        {
        }


        /**
         * @brief Returns the reason why the runtime parameters do not fit.
         *
         * @return Runtime parameter error or none.
         */
        RuntimeParametersError error(
        ) const
        {
            return error_;
        }


        /**
         * @brief Runs one plan cycle.
         *
         * @details
         * The caller calls the `cycle` method at the plan period.
         * The plan of a cycle runs from its anchor time, which is the start of the cycle plus a delay on a multiple of the command period.
         * The task predicts the estimate to the anchor time with the plan of the last cycle, the plan moves to the anchor time, and the controller optimizes from the predicted state.
         * The first cycle after a start or a stop and a cycle whose anchor time is before the plan start a plan that holds the rest control of the estimate and use the estimate as it is.
         *
         * @param now Clock time in seconds.
         * @param estimate Newest estimate or null.
         * @param input Newest input of the task or null.
         *
         * @return The cycle report, the stop command, or the status of a controller error.
         */
        Result<Output<Command>> cycle(
            double now,
            const Estimate<NX>* estimate,
            const Stamped<typename T::Input>* input
        )
        {
            if (estimate == nullptr || input == nullptr) {
                return stopped(Stop::Empty);
            }
            if (now - estimate->stamp > params_.data_timeout || now - input->stamp > params_.data_timeout) {
                return stopped(Stop::Stale);
            }

            const auto started = std::chrono::steady_clock::now();
            delay_.observe(now, std::chrono::duration<double>(started - origin_).count());
            const double anchor = delay_.anchor(now);

            ::cuda::std::array<float, NX> x = estimate->value;

            if (running_ && anchor >= controller_.anchor()) {
                const K& controller = controller_;
                x = task_.predict(estimate->value, estimate->stamp, anchor, [&controller](double t) { return controller.sample(t); });
                if (const Status s = controller_.reanchor(anchor, params_.keep_orders); !s.ok()) {
                    return ::cuda::std::unexpected(s);
                }
            } else if (const Status s = controller_.hold(task_.rest(estimate->value), anchor); !s.ok()) {
                return ::cuda::std::unexpected(s);
            }

            controller_.set_cost(task_.update(input->value, x, field_));
            if (const Status s = controller_.set_field(field_.data(), field_.size()); !s.ok()) {
                return ::cuda::std::unexpected(s);
            }
            start_ = x;
            for (std::size_t i = 0; i < params_.iterations; ++i) {
                if (const Status s = controller_.optimize(x); !s.ok()) {
                    return ::cuda::std::unexpected(s);
                }
            }

            running_ = true;
            buffer_->publish(controller_.knots(), controller_.knots_length(), anchor, controller_.anchor(), estimate->stamp);

            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            delay_.record(seconds);

            return Output<Command>{Cycle{anchor, anchor - now, controller_.effective_sample_size(), seconds}};
        }


        /**
         * @brief Returns a commander of the plans of this planner.
         *
         * @details
         * The caller calls the `command` method of the commander at the command period.
         * The commander has its own copy of the converter of the task.
         *
         * @return Commander.
         */
        Commander<Converter, NU, ND> commander(
        ) const
        {
            return {buffer_, controller_.params(), task_.converter(), params_.plan_timeout};
        }


        /**
         * @brief Returns the stop command and marks the plan to start again at the next cycle.
         *
         * @return Stop command of the task.
         */
        Command stop(
        )
        {
            running_ = false;

            return task_.converter().stop();
        }


        const RuntimeParameters& params() const { return params_; }
        const T& task() const { return task_; }
        T& task() { return task_; }
        const K& controller() const { return controller_; }
        K& controller() { return controller_; }


        /**
         * @brief Returns the state that the last plan was optimized from.
         *
         * @return State.
         */
        const ::cuda::std::array<float, NX>& start(
        ) const
        {
            return start_;
        }

    private:

        /**
         * @brief Returns the stop output of a cycle.
         *
         * @param reason Reason for the stop.
         *
         * @return Stop command and reason.
         */
        Output<Command> stopped(
            Stop reason
        )
        {
            return Stopped<Command>{stop(), reason};
        }

        T task_;
        K controller_;
        RuntimeParameters params_;
        RuntimeParametersError error_;
        Delay delay_;
        std::chrono::steady_clock::time_point origin_;
        std::shared_ptr<AnchoredBuffer> buffer_;
        std::vector<float> field_;
        ::cuda::std::array<float, NX> start_{};
        bool running_ = false;
    };

} // namespace peach::control::mppi::runtime
