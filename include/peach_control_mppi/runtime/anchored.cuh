// =================================================================================================
// anchored.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains plan knots with their anchor times and the buffer that the planner and the
// commander share.
//
// =================================================================================================

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "peach_control_mppi/runtime/seqlock.cuh"


namespace peach::control::mppi::runtime {

    /**
     * @brief Plan knots with the clock times that place them.
     * 
     * @details
     * The `knots` are the mean knots, the `anchor` is the clock time from which the plan runs in seconds, the `origin` is the clock time of knot 0 in seconds, and `measured` is the clock time of the estimate that the plan was made from in seconds.
     */
    struct AnchoredKnots {

        std::vector<float> knots;
        double anchor;
        double origin;
        double measured;


        /**
         * @brief Returns anchored knots with all values at zero.
         * 
         * @param len Number of knot values.
         * 
         * @return The anchored knots.
         */
        static AnchoredKnots zero(
            std::size_t len
        )
        {
            return {std::vector<float>(len, 0.0f), 0.0, 0.0, 0.0};
        }
    };


    /**
     * @brief Anchored knots shared by the planner and the commander.
     */
    class AnchoredBuffer {
    public:

        explicit AnchoredBuffer(std::size_t len) : lock_(HEADER + len) {}


        /**
         * @brief Returns the number of knot values.
         * 
         * @return Number of knot values.
         */
        std::size_t len() const { return lock_.words() - HEADER; }


        /**
         * @brief Writes anchored knots.
         * 
         * @param knots Mean knots.
         * @param len Number of knot values.
         * @param anchor Clock time from which the plan runs in seconds.
         * @param origin Clock time of knot 0 in seconds.
         * @param measured Clock time of the estimate that the plan was made from in seconds.
         */
        void publish(
            const float* knots,
            std::size_t len,
            double anchor,
            double origin,
            double measured
        )
        {
            const std::uint64_t token = lock_.begin_write();
            const std::size_t n = std::min(len, lock_.words() - HEADER);

            lock_.store(0, anchor);
            lock_.store(2, origin);
            lock_.store(4, measured);
            for (std::size_t i = 0; i < n; ++i) {
                lock_.store(HEADER + i, knots[i]);
            }
            lock_.end_write(token);
        }


        /**
         * @brief Reads the anchored knots if there are complete knots newer than a version.
         * 
         * @details
         * If the read fails, the `plan` is not valid.
         * 
         * @param seen Version that the reader has already seen.
         * @param[out] plan Anchored knots.
         * 
         * @return Version of the knots that were read or 0 if there is nothing new.
         */
        std::uint64_t read(
            std::uint64_t seen,
            AnchoredKnots& plan
        ) const
        {
            std::uint64_t version = 0;

            if (!lock_.begin_read(seen, version)) {
                return 0;
            }

            const std::size_t n = std::min(plan.knots.size(), len());

            plan.anchor = lock_.load_double(0);
            plan.origin = lock_.load_double(2);
            plan.measured = lock_.load_double(4);
            for (std::size_t i = 0; i < n; ++i) {
                plan.knots[i] = lock_.load_float(HEADER + i);
            }

            return lock_.validate(version) ? version : 0;
        }

    private:

        static constexpr std::size_t HEADER = 6;

        Seqlock lock_;
    };

} // namespace peach::control::mppi::runtime
