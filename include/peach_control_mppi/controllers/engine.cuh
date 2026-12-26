// =================================================================================================
// engine.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the base of the GPU controllers: device buffers, the CUDA graph, the plan
// knots, the optimization loop, and covariance adaptation.
//
// =================================================================================================

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/kernels.cuh"
#include "peach_control_mppi/cuda/graph.cuh"
#include "peach_control_mppi/cuda/launch.cuh"
#include "peach_control_mppi/cuda/memory.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/sampling/covariance.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/status.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/trajectory/plan.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "peach_control_mppi/update/weighting.cuh"


namespace peach::control::mppi::controllers {

    /**
     * @brief Base of the GPU controllers.
     * 
     * @details
     * Holds what the controllers have in common: the stream, the buffers of one iteration, the host copy of the plan, the plan operations, the weights, the weighted noise sums, the knot update, the CUDA graph, and the accessors.
     * The derived class gives `optimize(x0)` and `enqueue()`.
     * 
     * @tparam Derived Type of the controller.
     * @tparam ArgsT Device struct of the values that change per cycle.
     */
    template <typename Derived, typename ArgsT>
    class Engine {
    public:

        static constexpr std::size_t NX = ArgsT::NX;
        static constexpr std::size_t NU = ArgsT::NU;
        static constexpr std::size_t ND = ArgsT::ND;


        /**
         * @brief Returns the clock time of knot 0.
         * 
         * @return Time in seconds.
         */
        double anchor() const { return anchor_; }


        /**
         * @brief Moves knot 0 to a clock time.
         * 
         * @details
         * The knots after knot 0 keep only the derivative orders below `keep`.
         * 
         * @param t New clock time of knot 0 in seconds.
         * @param keep Number of derivative orders that the later knots keep.
         * 
         * @return Success.
         */
        Status reanchor(
            double t,
            std::size_t keep
        )
        {
            const float shift = trajectory::plan::elapsed<NU, ND>(params_, phase_, anchor_, t);
            float* host = b_->host_knots.data();
            trajectory::spline::reanchor<NU, ND>(params_.spline, host, elements_, shift, params_.h(), keep, scratch_.data());
            copy_plan(host, scratch_.data());
            phase_ = 0;
            anchor_ = t;
            derived().on_new_cycle();

            return {};
        }


        /**
         * @brief Samples the plan at a clock time.
         * 
         * @param t Clock time in seconds.
         * 
         * @return Control input value and its derivatives at time `t`.
         */
        ::cuda::std::array<::cuda::std::array<float, NU>, 3> sample(
            double t
        ) const
        {
            return trajectory::plan::sample<NU, ND>(params_, b_->host_knots.data(), elements_, static_cast<float>(t - anchor_));
        }


        /**
         * @brief Sets a constant plan.
         * 
         * @param value Control input of every knot.
         * @param t Clock time of knot 0 in seconds.
         * 
         * @return Success.
         */
        Status hold(
            const ::cuda::std::array<float, NU>& value,
            double t
        )
        {
            trajectory::plan::hold<NU, ND>(b_->host_knots.data(), elements_, value);
            phase_ = 0;
            anchor_ = t;
            derived().on_new_cycle();

            return {};
        }


        /**
         * @brief Returns the mean knots on the host.
         * 
         * @return Pointer to the first float of the knot sequence.
         */
        const float* knots() const { return b_->host_knots.data(); }


        /**
         * @brief Returns the number of floats in the knot sequence.
         * 
         * @return Number of floats.
         */
        std::size_t knots_length() const { return elements_; }


        /**
         * @brief Replaces the mean knots.
         * 
         * @param knots New knots.
         * @param n Number of floats in `knots` that must equal `knots_length()`.
         * 
         * @return Success, or `ParametersError::Knot` if `n` has the wrong length.
         */
        Status set_knots(
            const float* knots,
            std::size_t n
        )
        {
            if (n != elements_) {
                return Status::from(ParametersError::Knot);
            }
            copy_plan(b_->host_knots.data(), knots);

            return {};
        }


        /**
         * @brief Returns the number of steps from knot 0 to the first step of the horizon.
         * 
         * @return Phase of the plan.
         */
        std::uint32_t phase() const { return phase_; }


        /**
         * @brief Returns the number of rollouts.
         * 
         * @return Number of rollouts.
         */
        std::size_t samples() const { return samples_; }


        /**
         * @brief Returns the parameters of the optimizer.
         * 
         * @return Parameters.
         */
        const Parameters<NU, ND>& params() const { return params_; }


        /**
         * @brief Replaces the parameters.
         * 
         * @details
         * `dt`, `steps_per_spline_segment` and `spline` must not change.
         * 
         * @param params New parameters.
         * 
         * @return Success, or the error of the parameter check.
         */
        Status set_params(
            const Parameters<NU, ND>& params
        )
        {
            if (const Status s = Status::from(params_.check_compatible(params)); !s.ok()) {
                return s;
            }
            if (const Status s = Status::from(params.check()); !s.ok()) {
                return s;
            }
            params_ = params;

            return {};
        }


        /**
         * @brief Returns the configured covariance matrix adaptation parameters.
         * 
         * @return Covariance adaptation parameters.
         */
        const sampling::CovarianceParameters& covariance_params() const { return covariance_params_; }


        /**
         * @brief Returns the current diagonal CMA adapter state.
         * 
         * @return Covariance matrix adapter.
         */
        const sampling::CovarianceAdapter<NU, ND>& covariance() const { return covariance_; }


        /**
         * @brief Configures diagonal covariance matrix adaptation with a wide-tail exploration mixture.
         * 
         * @details
         * Captures the graph again if it is enabled, because the adaptation changes the work of an iteration.
         * 
         * @param params Covariance matrix adaptation parameters.
         * 
         * @return Success, `ParametersError::Covariance`, or the status of the capture.
         */
        Status set_covariance(
            const sampling::CovarianceParameters& params
        )
        {
            if (!params.valid()) {
                return Status::from(ParametersError::Covariance);
            }
            covariance_params_ = params;
            covariance_.reset(params, samples_);
            evolution_path_.assign(elements_, 0.0f);

            return graph_enabled_ ? enable_graph() : Status{};
        }


        /**
         * @brief Returns the noise key of the last iteration.
         * 
         * @return Noise key.
         */
        sampling::Key noise_key() const { return sampling::Key::from_seed(seed_, iteration_ > 0u ? iteration_ - 1u : 0u); }


        /**
         * @brief Copies the total cost of each rollout of the last iteration to the host.
         * 
         * @param[out] out Array for the costs.
         * @param n Number of floats in `out` that must equal `samples()`.
         * 
         * @return Status of the copy, or `ParametersError::Samples` if `n` has the wrong size.
         */
        Status costs(
            float* out,
            std::size_t n
        ) const
        {
            if (n != samples_) {
                return Status::from(ParametersError::Samples);
            }
            return cuda::copy(stream_->get(), out, b_->costs.data(), n, cudaMemcpyDeviceToHost);
        }


        /**
         * @brief Returns the effective sample size of the last iteration.
         * 
         * @details
         * Computed from the sums of the weights on the GPU.
         * 
         * @return Effective sample size.
         */
        float effective_sample_size(
        ) const
        {
            const float* stats = b_->host_stats.data();

            return weighting::effective_sample_size(stats[1], stats[2]);
        }


        /**
         * @brief Replaces the step data that the dynamics and the cost read.
         * 
         * @details
         * The next launch sees the new data.
         * An empty field keeps the old one.
         * 
         * @param field New step data on the host.
         * @param n Number of floats in `field`.
         * 
         * @return Status of the allocation and the copy.
         */
        Status set_field(
            const float* field,
            std::size_t n
        )
        {
            if (n == 0) {
                return {};
            }
            if (n != b_->field.size()) {
                if (const Status s = sync(); !s.ok()) {
                    return s;
                }
                const Status s = cuda::guarded([&] {
                    b_->field = cuda::make_zeroed<float>(*stream_, n);
                    b_->host_field = cuda::make_pinned<float>(*stream_, n);

                    return Status{};
                });
                if (!s.ok()) {
                    return s;
                }
            }

            std::memcpy(b_->host_field.data(), field, n * sizeof(float));
            if (const Status s = cuda::copy_async(stream_->get(), b_->field.data(), b_->host_field.data(), n, cudaMemcpyHostToDevice); !s.ok()) {
                return s;
            }
            derived().on_field(field, n);

            return {};
        }


        /**
         * @brief Captures the work of one iteration as a CUDA graph.
         * 
         * @details
         * The next iterations launch the graph.
         * The graph has the launch shape of the moment of the capture.
         * Call it again after a change of the shape.
         * 
         * @return Status of the capture.
         */
        Status enable_graph(
        )
        {
            graph_enabled_ = false;
            if (const Status s = graph_.capture(stream_->get(), [this] { return derived().enqueue(); }); !s.ok()) {
                return s;
            }
            graph_enabled_ = true;

            return {};
        }


        /**
         * @brief Waits until the GPU finishes.
         * 
         * @return Status of the wait.
         */
        Status sync() const { return Status::from(cudaStreamSynchronize(stream_->get())); }


        /**
         * @brief Returns the CUDA stream of every launch and copy.
         * 
         * @return Stream.
         */
        const ::cuda::stream& stream() const { return *stream_; }


    protected:

        Engine() = default;
        Engine(Engine&&) = default;
        Engine& operator=(Engine&&) = default;


        /**
         * @brief Checks the parameters and the problem size, and creates the stream and the buffers.
         * 
         * @details
         * Starts the plan at zero at clock time 0.
         * Waits for the GPU.
         * 
         * @param params Parameters of the optimizer.
         * @param horizon Number of steps in the horizon.
         * @param samples Number of rollouts.
         * @param seed Seed of the noise.
         * 
         * @return Success, or the error of the check or of the allocation.
         */
        Status init_engine(
            const Parameters<NU, ND>& params,
            std::size_t horizon,
            std::size_t samples,
            std::uint64_t seed
        )
        {
            if (const Status s = Status::from(params.check_size(horizon, samples)); !s.ok()) {
                return s;
            }

            const std::size_t knot_count = trajectory::knots::count_for_horizon(horizon, params.steps_per_spline_segment);
            const std::size_t elements = knot_count * ND * NU;
            const std::uint32_t chunks = cuda::blocks(samples, SPAN);
            constexpr std::uint64_t MAX_UINT32 = std::numeric_limits<std::uint32_t>::max();

            if (static_cast<std::uint64_t>(knot_count) * chunks * WARP > MAX_UINT32) {
                return Status::from(ParametersError::Samples);
            }
            if (static_cast<std::uint64_t>(elements) * WARP > MAX_UINT32) {
                return Status::from(ParametersError::Horizon);
            }

            params_ = params;
            seed_ = seed;
            iteration_ = 0;
            horizon_ = static_cast<std::uint32_t>(horizon);
            phase_ = 0;
            samples_ = static_cast<std::uint32_t>(samples);
            chunks_ = chunks;
            knot_count_ = knot_count;
            elements_ = elements;
            graph_ = cuda::Graph{};
            graph_enabled_ = false;
            anchor_ = 0.0;
            scratch_.assign(elements, 0.0f);

            const Status s = cuda::guarded([&] {
                b_.reset();
                stream_.emplace(::cuda::device_ref{0});
                const ::cuda::stream_ref stream = *stream_;
                b_.emplace(Buffers{
                    .field = cuda::make_zeroed<float>(stream, 1),
                    .host_field = cuda::make_pinned<float>(stream, 1),
                    .knots = cuda::make_zeroed<float>(stream, elements),
                    .costs = cuda::make_zeroed<float>(stream, samples),
                    .weights = cuda::make_zeroed<float>(stream, samples),
                    .stats = cuda::make_zeroed<float>(stream, 3),
                    .host_stats = cuda::make_pinned<float>(stream, 3),
                    .partials = cuda::make_zeroed<trajectory::Knot<NU, ND>>(stream, knot_count * chunks),
                    .args_device = cuda::make_zeroed<ArgsT>(stream, 1),
                    .args_host = cuda::make_pinned<ArgsT>(stream, 1),
                    .host_knots = cuda::make_pinned<float>(stream, elements),
                    .noise = cuda::make_zeroed<float>(stream, elements * samples),
                    .covariance_moments = cuda::make_zeroed<float>(stream, ND * NU + 1),
                    .covariance_moments_host = cuda::make_pinned<float>(stream, ND * NU + 1)
                });

                return Status{};
            });
            if (!s.ok()) {
                return s;
            }

            covariance_params_ = {};
            covariance_.reset(covariance_params_, samples_);
            evolution_path_.assign(elements, 0.0f);

            return sync();
        }


        /**
         * @brief Returns the noise key of the next iteration and counts the iteration.
         * 
         * @details
         * The iteration counter wraps after 2^32 iterations.
         * 
         * @return Noise key.
         */
        sampling::Key next_key(
        )
        {
            const sampling::Key key = sampling::Key::from_seed(seed_, iteration_);
            iteration_ += 1u;

            return key;
        }


        /**
         * @brief Copies a whole plan.
         * 
         * @param[out] dst Destination of `knots_length()` floats.
         * @param src Source of `knots_length()` floats.
         */
        void copy_plan(
            float* dst,
            const float* src
        ) const
        {
            std::memcpy(dst, src, elements_ * sizeof(float));
        }


        /**
         * @brief Returns a mutable pointer to the mean knots on the host.
         * 
         * @return Pointer to the first float of the knot sequence.
         */
        float* host_knots() { return b_->host_knots.data(); }


        /**
         * @brief Returns the step data on the device, as the kernels read it.
         * 
         * @return View of the step data.
         */
        dynamics::Field field() const { return dynamics::Field{b_->field.data(), b_->field.size()}; }


        /**
         * @brief Runs one iteration and waits for the GPU.
         * 
         * @details
         * Launches the CUDA graph if it is captured.
         * Otherwise it runs the launches of `enqueue()`.
         * 
         * @param args Values of this cycle.
         * 
         * @return Status of the iteration.
         */
        Status run(
            const ArgsT& args
        )
        {
            if (covariance_params_.enabled) {
                copy_plan(scratch_.data(), b_->host_knots.data());
            }

            b_->args_host.data()[0] = args;
            if (graph_enabled_ && graph_.captured()) {
                if (const Status s = graph_.launch(stream_->get()); !s.ok()) {
                    return s;
                }
            } else if (const Status s = derived().enqueue(); !s.ok()) {
                return s;
            }
            if (const Status s = sync(); !s.ok()) {
                return s;
            }
            if (covariance_params_.enabled) {
                const float* raw = b_->covariance_moments_host.data();
                const float raw_wide = raw[ND * NU];
                const sampling::WideTail wide = raw_wide == static_cast<float>(sampling::WideTail::Won)
                    ? sampling::WideTail::Won
                    : (raw_wide == static_cast<float>(sampling::WideTail::Competitive) ? sampling::WideTail::Competitive : sampling::WideTail::None);
                covariance_.update(covariance_params_, params_, raw, wide, scratch_.data(), b_->host_knots.data(), knot_count_, evolution_path_.data());
            }

            return {};
        }


        /**
         * @brief Queues the first work of an iteration: the values of the cycle and the plan to the device.
         * 
         * @param stream Stream of the work.
         * 
         * @return Status of the copies.
         */
        Status upload(
            cudaStream_t stream
        )
        {
            if (const Status s = cuda::copy_async(stream, b_->args_device.data(), b_->args_host.data(), 1, cudaMemcpyHostToDevice); !s.ok()) {
                return s;
            }

            return cuda::copy_async(stream, b_->knots.data(), b_->host_knots.data(), elements_, cudaMemcpyHostToDevice);
        }


        /**
         * @brief Queues the last work of an iteration.
         * 
         * @details
         * Runs after the kernels that fill `b_->costs`.
         * It computes the weights, the weighted noise sums and the update of the knots in place, and copies the plan to the host.
         * 
         * @param stream Stream of the work.
         * 
         * @return Status of the launches and the copy.
         */
        Status finish(
            cudaStream_t stream
        )
        {
            const ArgsT* args = b_->args_device.data();

            rollout_weights<ArgsT><<<1, NORMALIZER_BLOCK, 0, stream>>>(args, b_->costs.data(), samples_, b_->weights.data(), b_->stats.data());

            const std::uint32_t partial_count = static_cast<std::uint32_t>(knot_count_) * chunks_;
            const std::uint64_t noise_threads = static_cast<std::uint64_t>(partial_count) * WARP;
            rollout_noise_sums<ArgsT><<<cuda::blocks(noise_threads, BLOCK), BLOCK, 0, stream>>>(args, b_->weights.data(), samples_, chunks_, partial_count, b_->partials.data());

            const std::uint64_t combine_threads = static_cast<std::uint64_t>(elements_) * WARP;
            combine<ArgsT><<<cuda::blocks(combine_threads, BLOCK), BLOCK, 0, stream>>>(b_->partials.data(), chunks_, b_->stats.data(), b_->knots.data(), elements_, b_->knots.data(), sampling::impl::first_free_knot(params_.spline));

            if (covariance_params_.enabled) {
                moments<ArgsT><<<static_cast<std::uint32_t>(ND * NU + 1), BLOCK, 0, stream>>>(args, b_->costs.data(), b_->weights.data(), b_->stats.data(), samples_, static_cast<std::uint32_t>(knot_count_), b_->covariance_moments.data());
            }

            if (const Status s = Status::from(cudaGetLastError()); !s.ok()) {
                return s;
            }

            if (covariance_params_.enabled) {
                if (const Status s = cuda::copy_async(stream, b_->covariance_moments_host.data(), b_->covariance_moments.data(), ND * NU + 1, cudaMemcpyDeviceToHost); !s.ok()) {
                    return s;
                }
            }
            if (const Status s = cuda::copy_async(stream, b_->host_stats.data(), b_->stats.data(), 3, cudaMemcpyDeviceToHost); !s.ok()) {
                return s;
            }

            return cuda::copy_async(stream, b_->host_knots.data(), b_->knots.data(), elements_, cudaMemcpyDeviceToHost);
        }


        /**
         * @brief Runs when a new plan cycle starts after a successful `reanchor` or `hold`.
         */
        void on_new_cycle(
        )
        {
        }


        /**
         * @brief Runs after `set_field` copies a non-empty field to the device.
         * 
         * @param field New step data on the host.
         * @param n Number of floats in `field`.
         */
        void on_field(
            const float*,
            std::size_t
        )
        {
        }


        /// Device and pinned host buffers of the engine.
        struct Buffers {

            cuda::DeviceBuffer<float> field;
            cuda::PinnedBuffer<float> host_field;
            cuda::DeviceBuffer<float> knots;
            cuda::DeviceBuffer<float> costs;
            cuda::DeviceBuffer<float> weights;
            /// Smallest cost, sum of the weights and sum of the squared weights.
            cuda::DeviceBuffer<float> stats;
            cuda::PinnedBuffer<float> host_stats;
            /// Weighted noise sum of each knot and chunk.
            cuda::DeviceBuffer<trajectory::Knot<NU, ND>> partials;
            cuda::DeviceBuffer<ArgsT> args_device;
            cuda::PinnedBuffer<ArgsT> args_host;
            /// The mean knots on the host are the plan.
            cuda::PinnedBuffer<float> host_knots;
            /// Noise of one iteration, written once by `rollout_noise` and read by the rollout and update kernels.
            cuda::DeviceBuffer<float> noise;
            /// Weighted second moments for diagonal covariance matrix adaptation.
            cuda::DeviceBuffer<float> covariance_moments;
            cuda::PinnedBuffer<float> covariance_moments_host;
        };


        Parameters<NU, ND> params_{};
        sampling::CovarianceParameters covariance_params_{};
        sampling::CovarianceAdapter<NU, ND> covariance_{};
        std::uint64_t seed_ = 0;
        std::uint32_t iteration_ = 0;
        std::uint32_t horizon_ = 0;
        std::uint32_t phase_ = 0;
        std::uint32_t samples_ = 0;
        std::uint32_t chunks_ = 0;
        std::size_t knot_count_ = 0;
        std::size_t elements_ = 0;
        bool graph_enabled_ = false;
        double anchor_ = 0.0;
        std::vector<float> scratch_;
        std::vector<float> evolution_path_;

        // The stream comes first, so it is destroyed last.
        std::optional<::cuda::stream> stream_;
        std::optional<Buffers> b_;
        cuda::Graph graph_;


    private:

        Derived& derived() { return static_cast<Derived&>(*this); }
    };

} // namespace peach::control::mppi::controllers
