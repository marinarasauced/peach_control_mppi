// =================================================================================================
// noise.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the sampling noise of the knots : independent and autoregressive-correlated 
// noise, and the noise buffer layout.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_random/normal.cuh"
#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/sampling/covariance.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"


namespace peach::control::mppi::sampling {

    namespace impl {

        /**
         * @brief Writes up to 4 noise channels of one derivative order.
         * 
         * @tparam NU Number of control input dimensions.
         * 
         * @param[out] du Noise of one derivative order.
         * @param du_std Standard deviation of each channel of this order.
         * @param philox Philox key.
         * @param counter Philox counter.
         * @param word Index of the first counter word of this order.
         * @param g Index of the group of 4 channels, less than `(NU + 3) / 4`.
         */
        template <std::size_t NU>
        __device__ __forceinline__ void noise_group(
            ::cuda::std::array<float, NU>& du,
            const ::cuda::std::array<float, NU>& du_std,
            ::cuda::std::array<std::uint32_t, 2> philox,
            ::cuda::std::array<std::uint32_t, 4> counter,
            int word,
            int g
        )
        {
            const ::cuda::std::array<float, 4> z = peach::random::normal4f({{counter[0], counter[1], counter[2], static_cast<std::uint32_t>(word + g)}}, philox);

            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int u = 4 * g + l;
                if (u < NU) {
                    du[u] = du_std[u] * z[l];
                }
            }
        }


        /**
         * @brief Writes the noise of one derivative order of a knot.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param[out] du Noise of the knot.
         * @param params Parameters of the MPPI optimizer.
         * @param key Noise key of the iteration.
         * @param counter Philox counter.
         * @param d Derivative order, less than `ND`.
         */
        template <std::size_t NU, std::size_t ND>
        __device__ __forceinline__ void noise_order(
            trajectory::Knot<NU, ND>& du,
            const Parameters<NU, ND>& params,
            Key key,
            ::cuda::std::array<std::uint32_t, 4> counter,
            int d
        )
        {
            constexpr int GROUPS = (NU + 3) / 4;
            const int word = d * GROUPS;

            #pragma unroll
            for (int g = 0; g < GROUPS; ++g) {

                bool group_sampled = false;

                #pragma unroll
                for (int l = 0; l < 4; ++l) {

                    const int u = 4 * g + l;
                    if (u < static_cast<int>(NU)) {
                        group_sampled |= params.noise_std[d][u] != 0.0f;
                    }
                }

                if (group_sampled) {
                    noise_group<NU>(du[d], params.noise_std[d], key.philox, counter, word, g);
                }
            }
        }


        /**
         * @brief Returns the independent noise of knot `i` in rollout `k`.
         */
        template <std::size_t NU, std::size_t ND>
        __device__ __forceinline__ trajectory::Knot<NU, ND> white_noise(
            const Parameters<NU, ND>& params,
            Key key,
            std::uint32_t k,
            std::uint32_t i
        )
        {
            static_assert(1 <= ND && ND <= 3);

            trajectory::Knot<NU, ND> du{};

            if (i < first_free_knot(params.spline)) {
                return du;
            }
            const ::cuda::std::array<std::uint32_t, 4> counter{{key.iteration, k, i, 0u}};

            #pragma unroll
            for (int d = 0; d < ND; ++d) {

                noise_order<NU, ND>(du, params, key, counter, d);
            }

            return du;
        }


        /**
         * @brief Returns the AR(1) correlation of adjacent knots, `exp(-h / noise_correlation_time)`.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ float correlation(
            const Parameters<NU, ND>& params
        )
        {
            return expf(-params.h() / params.noise_correlation_time);
        }


        /**
         * @brief Moves the AR(1) noise `e` one knot forward with the white noise `z`.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ void correlate(
            trajectory::Knot<NU, ND>& e,
            const trajectory::Knot<NU, ND>& z,
            float rho,
            float gain
        )
        {
            #pragma unroll
            for (std::size_t d = 0; d < ND; ++d) {

                #pragma unroll
                for (std::size_t u = 0; u < NU; ++u) {

                    e[d][u] = rho * e[d][u] + gain * z[d][u];
                }
            }
        }


        /**
         * @brief Returns the index of one value in a noise buffer ; the rollout index varies fastest, so a warp reads and writes contiguous memory.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ std::size_t noise_index(
            std::uint32_t samples,
            std::uint32_t k,
            std::uint32_t i,
            std::size_t d,
            std::size_t u
        )
        {
            return ((static_cast<std::size_t>(i) * ND + d) * NU + u) * samples + k;
        }


    } // namespace impl


    /**
     * @brief Returns the noise of knot `i` in rollout `k`, read from `buffer` if it is not null.
     * 
     * @details
     * `buffer` holds the noise of one iteration in the layout of `impl::noise_index`, as `sample_noise` writes it.
     * When `buffer` is null or `i` precedes the first free knot, it returns zero noise.
     * 
     * @param params Parameters of the MPPI optimizer.
     * @param buffer Noise of the iteration in device memory, or null.
     * @param samples Number of rollouts in `buffer`.
     * @param k Index of the rollout.
     * @param i Index of the knot.
     * 
     * @return Noise for each derivative order of the knot and channel.
     */
    template <std::size_t NU, std::size_t ND>
    __device__ __forceinline__ trajectory::Knot<NU, ND> noise(
        const Parameters<NU, ND>& params,
        const float* buffer,
        std::uint32_t samples,
        std::uint32_t k,
        std::uint32_t i
    )
    {
        trajectory::Knot<NU, ND> du{};
        if (buffer == nullptr || i < impl::first_free_knot(params.spline)) {
            return du;
        }

        #pragma unroll
        for (std::size_t d = 0; d < ND; ++d) {

            #pragma unroll
            for (std::size_t u = 0; u < NU; ++u) {

                du[d][u] = buffer[impl::noise_index<NU, ND>(samples, k, i, d, u)];
            }
        }

        return du;
    }


    /**
     * @brief Writes the noise of every knot of rollout `k` to `buffer`, drawing each knot once.
     * 
     * @details
     * Knot 0 has no noise for smooth splines and is skipped ; for `Spline::Zero`, knot 0 is also sampled.
     * Each value is scaled by the covariance multiplier of rollout `k`, so the readers use the buffer as it is.
     * 
     * @param params Parameters of the MPPI optimizer.
     * @param key Noise key of the iteration.
     * @param covariance Adaptive `noise_std` multipliers.
     * @param[out] buffer Noise of the iteration in device memory.
     * @param samples Number of rollouts in `buffer`.
     * @param knot_count Number of knots.
     * @param k Index of the rollout.
     */
    template <std::size_t NU, std::size_t ND>
    __device__ __forceinline__ void sample_noise(
        const Parameters<NU, ND>& params,
        Key key,
        const CovarianceAdapter<NU, ND>& covariance,
        float* buffer,
        std::uint32_t samples,
        std::uint32_t knot_count,
        std::uint32_t k
    )
    {
        const std::uint32_t first = impl::first_free_knot(params.spline);
        const bool correlated = params.noise_correlation_time > 0.0f;
        const float rho = correlated ? impl::correlation(params) : 0.0f;
        const float gain = sqrtf(fmaxf(1.0f - rho * rho, 0.0f));
        trajectory::Knot<NU, ND> e{};

        for (std::uint32_t i = first; i < knot_count; ++i) {
            const trajectory::Knot<NU, ND> z = impl::white_noise<NU, ND>(params, key, k, i);
            if (correlated && i > first) {
                impl::correlate<NU, ND>(e, z, rho, gain);
            } else {
                e = z;
            }

            #pragma unroll
            for (std::size_t d = 0; d < ND; ++d) {

                #pragma unroll
                for (std::size_t u = 0; u < NU; ++u) {

                    buffer[impl::noise_index<NU, ND>(samples, k, i, d, u)] = e[d][u] * covariance.multiplier(k, d, u);
                }
            }
        }
    }

} // namespace peach::control::mppi::sampling
