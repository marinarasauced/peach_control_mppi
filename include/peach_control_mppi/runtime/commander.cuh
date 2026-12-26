// =================================================================================================
// commander.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the commander, which turns the plans of a planner into commands at the
// command period.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/runtime/anchored.cuh"
#include "peach_control_mppi/runtime/delay.cuh"
#include "peach_control_mppi/runtime/task.cuh"
#include "peach_control_mppi/trajectory/plan.cuh"


namespace peach::control::mppi::runtime {

    /**
     * @brief Faults that the commander counted.
     */
    struct Faults {

        std::uint64_t late_plans = 0;
        std::uint64_t stale_commands = 0;
    };


    /**
     * @brief Turns the plans of a planner into commands at the command period.
     * 
     * @tparam C Converter type that satisfies `Converter`.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <typename C, std::size_t NU, std::size_t ND>
    requires Converter<C, NU>
    class Commander {
    public:

        /**
         * @brief Makes a commander of the plans in a buffer.
         * 
         * @param buffer Buffer that the planner writes.
         * @param params Parameters of the MPPI optimizer which place the knots in time.
         * @param converter Converter of the task.
         * @param plan_timeout Time without a new plan in seconds before the stop command.
         */
        Commander(
            std::shared_ptr<const AnchoredBuffer> buffer,
            const Parameters<NU, ND>& params,
            C converter,
            double plan_timeout
        ) :
            buffer_(std::move(buffer)),
            params_(params),
            converter_(std::move(converter)),
            plan_timeout_(plan_timeout),
            current_(AnchoredKnots::zero(buffer_->len())),
            next_(AnchoredKnots::zero(buffer_->len())),
            incoming_(AnchoredKnots::zero(buffer_->len()))
        {
        }


        /**
         * @brief Returns the command at a clock time.
         * 
         * @param t Clock time in seconds.
         * 
         * @return Command of the plan or the stop command.
         */
        typename C::Command command(
            double t
        )
        {
            if (const std::uint64_t version = buffer_->read(seen_, incoming_); version != 0) {
                seen_ = version;
                std::swap(next_, incoming_);
                has_next_ = true;
                const double tol = impl::tolerance(t, next_.anchor);
                if (t > next_.anchor + tol) {
                    faults_.late_plans += 1;
                }
            }

            if (has_next_ && t + impl::tolerance(t, next_.anchor) >= next_.anchor) {
                std::swap(current_, next_);
                has_current_ = true;
                has_next_ = false;
            }

            if (!has_current_ || t - current_.measured > plan_timeout_) {
                faults_.stale_commands += 1;

                return converter_.stop();
            }

            const auto u = trajectory::plan::sample<NU, ND>(params_, current_.knots.data(), current_.knots.size(), static_cast<float>(t - current_.origin));

            return converter_.command(t, u);
        }


        /**
         * @brief Returns the faults counted.
         * 
         * @return Faults.
         */
        Faults faults(
        ) const
        {
            return faults_;
        }

    private:

        std::shared_ptr<const AnchoredBuffer> buffer_;
        Parameters<NU, ND> params_;
        C converter_;
        double plan_timeout_;
        std::uint64_t seen_ = 0;
        AnchoredKnots current_;
        AnchoredKnots next_;
        AnchoredKnots incoming_;
        bool has_current_ = false;
        bool has_next_ = false;
        Faults faults_;
    };

} // namespace peach::control::mppi::runtime
