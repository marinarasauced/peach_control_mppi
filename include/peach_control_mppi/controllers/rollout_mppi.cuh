// =================================================================================================
// rollout_mppi.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the base of the MPPI controllers with one rollout per thread.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/args.cuh"
#include "peach_control_mppi/controllers/engine.cuh"
#include "peach_control_mppi/controllers/rollout_kernels.cuh"
#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/cuda/launch.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/status.cuh"


namespace peach::control::mppi::controllers {

    /**
     * @brief Base of the MPPI controllers with one rollout per thread.
     * 
     * @details
     * Holds the dynamics, the cost, and the rollout kernel launch.
     * The derived class can give `before_optimize(x0)`, which runs at the start of each `optimize`.
     * 
     * @tparam Derived Type of the controller.
     * @tparam D Dynamics type that satisfies `Dynamics`.
     * @tparam C Cost type that satisfies `Cost`.
     * @tparam NX Number of state dimensions.
     * @tparam NU Number of control input dimensions.
     * @tparam ND Number of derivative components.
     */
    template <typename Derived, typename D, typename C, std::size_t NX, std::size_t NU, std::size_t ND>
    requires Dynamics<D, NX, NU> && Cost<C, NX, typename D::Info>
    class RolloutMPPI : public Engine<Derived, Args<D, C, NX, NU, ND>> {
    protected:

        using EngineT = Engine<Derived, Args<D, C, NX, NU, ND>>;
        friend EngineT;

        using EngineT::b_;
        using EngineT::elements_;
        using EngineT::graph_enabled_;
        using EngineT::horizon_;
        using EngineT::params_;
        using EngineT::phase_;
        using EngineT::samples_;
        using EngineT::stream_;

    public:

        using ArgsT = Args<D, C, NX, NU, ND>;
        using Cost = C;


        /**
         * @brief Prepares the controller with the plan at zero at clock time 0.
         *
         * @param dynamics Dynamics of the task.
         * @param cost Cost of the task.
         * @param params Parameters of the MPPI optimizer.
         * @param horizon Number of steps in the horizon.
         * @param samples Number of rollouts.
         * @param seed Seed of the noise.
         *
         * @return Success or the error of the check or of the allocation.
         */
        Status init(
            const D& dynamics,
            const C& cost,
            const Parameters<NU, ND>& params,
            std::size_t horizon,
            std::size_t samples,
            std::uint64_t seed
        )
        {
            if (const Status s = this->init_engine(params, horizon, samples, seed); !s.ok()) {
                return s;
            }

            dynamics_ = dynamics;
            cost_ = cost;

            return {};
        }


        /**
         * @brief Runs one optimization iteration without moving the plan and waits for the GPU.
         *
         * @param x0 State at the start of the horizon.
         *
         * @return Status of the iteration.
         */
        Status optimize(
            const ::cuda::std::array<float, NX>& x0
        )
        {
            derived().before_optimize(x0);

            const sampling::Key key = this->next_key();

            return this->run(ArgsT{dynamics_, cost_, this->field(), params_, key, x0, phase_, horizon_, this->covariance(), b_->noise.data(), samples_});
        }


        /**
         * @brief Sets the threads per block of the rollout kernel and captures a graph again if it is enabled.
         *
         * @param threads Threads per block in [0, `ROLLOUT_MAX_BLOCK`], where 0 keeps `ROLLOUT_BLOCK`.
         *
         * @return `ParametersError::Threads` if `threads` is too large, the status of the new capture if the graph is enabled, and success otherwise.
         */
        Status set_rollouts_threads(
            std::uint32_t threads
        )
        {
            if (threads > ROLLOUT_MAX_BLOCK) {
                return Status::from(ParametersError::Threads);
            }
            rollouts_threads_ = threads;

            return graph_enabled_ ? this->enable_graph() : Status{};
        }


        /**
         * @brief Replaces the cost for the next launch.
         *
         * @param cost New cost of the task.
         */
        void set_cost(
            const C& cost
        )
        {
            cost_ = cost;
        }


        /**
         * @brief Replaces the dynamics for the next launch.
         *
         * @param dynamics New dynamics of the task.
         */
        void set_dynamics(
            const D& dynamics
        )
        {
            dynamics_ = dynamics;
        }


    protected:

        RolloutMPPI() = default;
        RolloutMPPI(RolloutMPPI&&) = default;
        RolloutMPPI& operator=(RolloutMPPI&&) = default;


        /**
         * @brief Runs at the start of each `optimize`.
         * 
         * @details
         * Does nothing by default.
         *
         * @param x0 State at the start of the horizon.
         */
        void before_optimize(
            const ::cuda::std::array<float, NX>&
        )
        {
        }


        D dynamics_{};
        C cost_{};


    private:

        std::uint32_t rollouts_threads_ = 0;


        /**
         * @brief Queues the work of one iteration.
         *
         * @details
         * The pointers and sizes are fixed so a CUDA graph can capture it.
         *
         * @return Status of the copies and the launches.
         */
        Status enqueue(
        )
        {
            cudaStream_t stream = stream_->get();

            if (const Status s = this->upload(stream); !s.ok()) {
                return s;
            }

            rollout_noise<ArgsT><<<cuda::blocks(samples_, BLOCK), BLOCK, 0, stream>>>(b_->args_device.data(), b_->noise.data(), samples_, static_cast<std::uint32_t>(this->knot_count_));

            const std::uint32_t threads = rollouts_threads_ != 0 ? rollouts_threads_ : ROLLOUT_BLOCK;
            rollout_costs<ArgsT><<<cuda::blocks(samples_, threads), threads, 0, stream>>>(b_->args_device.data(), b_->knots.data(), elements_, b_->costs.data(), samples_);

            return this->finish(stream);
        }


        Derived& derived() { return static_cast<Derived&>(*this); }
    };

} // namespace peach::control::mppi::controllers
