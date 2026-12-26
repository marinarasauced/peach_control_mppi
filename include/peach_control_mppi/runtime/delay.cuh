// =================================================================================================
// delay.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the estimate of the plan cycle delay and the real-time clock factor, which
// place plan anchors on the command period.
//
// =================================================================================================

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "peach_control_mppi/runtime/parameters.cuh"


namespace peach::control::mppi::runtime {

    namespace impl {

        /**
         * @brief Fixed-size ring of the most recent values.
         * 
         * @tparam T Value type.
         */
        template <typename T>
        class Ring {
        public:

            explicit Ring(std::size_t capacity) : values_(capacity) {}


            /**
             * @brief Adds a value and drops the oldest value if the ring is full.
             * 
             * @param value Value to add.
             */
            void push(
                const T& value
            )
            {
                values_[pushed_ % values_.size()] = value;
                pushed_ += 1;
            }


            std::size_t size() const { return std::min(pushed_, values_.size()); }
            const T& oldest() const { return values_[pushed_ > values_.size() ? pushed_ % values_.size() : 0]; }
            T largest() const { return *std::max_element(values_.begin(), values_.begin() + size()); }

        private:

            std::vector<T> values_;
            std::size_t pushed_ = 0;
        };


        /// Smallest time tolerance in seconds.
        inline constexpr double EPS = 1e-9;


        /**
         * @brief Returns the tolerance of a comparison of two clock times.
         * 
         * @param a First clock time in seconds.
         * @param b Second clock time in seconds.
         * 
         * @return Tolerance in seconds: 16 machine epsilons of the larger magnitude, at least 1 ns.
         */
        inline double tolerance(
            double a,
            double b
        )
        {
            return std::max(EPS, 16.0 * std::numeric_limits<double>::epsilon() * std::max(std::abs(a), std::abs(b)));
        }

    } // namespace impl


    /**
     * @brief Estimates the planning cycle delay and real-time clock factor to align plan anchors with the command period.
     */
    class Delay {
    public:

        /**
         * @brief Makes a delay with no cycles and no clock readings.
         * 
         * @param params Delay parameters.
         * @param command_period Command period in seconds.
         */
        Delay(
            const DelayParameters& params,
            double command_period
        ) :
            params_(params),
            command_period_(command_period),
            cycles_(params.window),
            clock_(params.window + 1),
            factors_(params.window)
        {
        }


        /**
         * @brief Adds a clock reading and an estimate of the real-time factor.
         * 
         * @details
         * The estimate is the clock time over the wall-clock time between the oldest and the newest reading of the window.
         * A pair of readings that does not advance both clocks gives no estimate.
         * 
         * @param clock Clock time in seconds.
         * @param wall Wall-clock time in seconds.
         */
        void observe(
            double clock,
            double wall
        )
        {
            clock_.push({clock, wall});

            const auto [clock0, wall0] = clock_.oldest();
            const double elapsed_clock = clock - clock0;
            const double elapsed_wall = wall - wall0;

            if (clock_.size() >= 2 && elapsed_clock > 0.0 && elapsed_wall > impl::EPS) {
                factors_.push(elapsed_clock / elapsed_wall);
            }
        }


        /**
         * @brief Adds the duration of a cycle.
         * 
         * @param seconds Duration in wall-clock seconds.
         */
        void record(
            double seconds
        )
        {
            cycles_.push(seconds);
        }


        /**
         * @brief Returns the real-time factor.
         * 
         * @return The largest of the recent estimates or 1 before the first estimate.
         */
        double factor(
        ) const
        {
            return factors_.size() == 0 ? 1.0 : factors_.largest();
        }


        /**
         * @brief Returns the delay of the next cycle.
         * 
         * @details
         * The delay is the longest recent cycle times the factor plus a margin.
         * It is rounded up to a multiple of the command period.
         * 
         * @return Delay in seconds or `max` before the first cycle.
         */
        double delay(
        ) const
        {
            if (cycles_.size() == 0) {
                return params_.max;
            }

            const double d = std::ceil((cycles_.largest() * factor() + params_.margin) / command_period_ - impl::EPS) * command_period_;

            return std::clamp(d, params_.min, params_.max);
        }


        /**
         * @brief Returns the anchor time of a cycle.
         * 
         * @param now Clock time of the start of the cycle in seconds.
         * 
         * @return Time `now` plus the delay in seconds, rounded up to a multiple of the command period.
         */
        double anchor(
            double now
        ) const
        {
            const double q = (now + delay()) / command_period_;

            return std::ceil(q - impl::tolerance(q, q)) * command_period_;
        }

    private:

        DelayParameters params_;
        double command_period_;

        impl::Ring<double> cycles_;
        impl::Ring<std::pair<double, double>> clock_;
        impl::Ring<double> factors_;
    };

} // namespace peach::control::mppi::runtime
