// =================================================================================================
// kernels.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the CUDA kernels of one MPPI iteration: noise, rollout weights, weighted
// noise sums, and the mean update.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/limits>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/cuda/reductions.cuh"
#include "peach_control_mppi/sampling/noise.cuh"
#include "peach_control_mppi/sampling/noise_key.cuh"
#include "peach_control_mppi/trajectory/knots.cuh"
#include "peach_control_mppi/update/update.cuh"
#include "peach_control_mppi/update/weighting.cuh"


namespace peach::control::mppi::controllers {

    /// Threads per block of the weighted noise and combine kernels. A multiple of `WARP`.
    inline constexpr std::uint32_t BLOCK = 256;

    /// Threads of the single block of the normalizer kernel. At most `32 * WARP`.
    inline constexpr std::uint32_t NORMALIZER_BLOCK = 1024;

    /// Threads per warp.
    inline constexpr std::uint32_t WARP = 32;

    /// Rollouts per warp of the weighted noise kernel.
    inline constexpr std::uint32_t SPAN = 128;


    /**
     * @brief Writes the weight of each rollout and the sums of the weights using one block.
     * 
     * @details
     * The temperature is `params.temperature` times the standard deviation of the finite costs, measured from the smallest cost.
     * 
     * @tparam A Type of the arguments that is an `Args`.
     * 
     * @param args Arguments of the iteration, in device memory.
     * @param costs Total cost of each rollout.
     * @param n Number of rollouts.
     * @param[out] weights_out Weight of each rollout.
     * @param[out] stats_out Smallest cost, sum of the weights and sum of the squared weights.
     */
    template <typename A>
    __global__ void __launch_bounds__(NORMALIZER_BLOCK) rollout_weights(
        const A* args,
        const float* costs,
        std::uint32_t n,
        float* weights_out,
        float* stats_out
    )
    {
        __shared__ float partials[32];

        const Parameters<A::NU, A::ND>& params = args->params;
        const std::uint32_t threads = blockDim.x;
        const std::uint32_t tid = threadIdx.x;

        float min = ::cuda::std::numeric_limits<float>::infinity();
        for (std::uint32_t k = tid; k < n; k += threads) {
            const float c = costs[k];
            if (isfinite(c)) {
                min = fminf(min, costs[k]);
            }
        }
        min = cuda::block_min(min, partials);

        float count = 0.0f;
        float sum_d = 0.0f;
        float sum_d_sq = 0.0f;
        for (std::uint32_t k = tid; k < n; k += threads) {
            const float c = costs[k];
            if (isfinite(c)) {
                const float d = c - min;
                count += 1.0f;
                sum_d += d;
                sum_d_sq += d * d;
            }
        }
        count = cuda::block_sum(count, partials);
        sum_d = cuda::block_sum(sum_d, partials);
        sum_d_sq = cuda::block_sum(sum_d_sq, partials);
        const float temperature = weighting::temperature_from_spread(params.temperature, count, sum_d, sum_d_sq);

        float sum = 0.0f;
        float square = 0.0f;
        for (std::uint32_t k = tid; k < n; k += threads) {
            const float w = weighting::weight(costs[k], min, temperature);
            weights_out[k] = w;
            sum += w;
            square += w * w;
        }
        sum = cuda::block_sum(sum, partials);
        square = cuda::block_sum(square, partials);

        if (tid == 0) {
            stats_out[0] = min;
            stats_out[1] = sum;
            stats_out[2] = square;
        }
    }


    /**
     * @brief Writes the noise of the iteration once, using one thread per rollout.
     * 
     * @details
     * Does nothing when `noise_out` is null.
     * 
     * @tparam A Iteration arguments type.
     * 
     * @param args Arguments of the iteration, in device memory.
     * @param[out] noise_out Noise of the iteration.
     * @param n Number of rollouts.
     * @param knot_count Number of knots.
     */
    template <typename A>
    __global__ void __launch_bounds__(BLOCK) rollout_noise(
        const A* args,
        float* noise_out,
        std::uint32_t n,
        std::uint32_t knot_count
    )
    {
        const std::uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n || noise_out == nullptr) {
            return;
        }

        sampling::sample_noise<A::NU, A::ND>(args->params, args->key, args->covariance, noise_out, n, knot_count, k);
    }


    /**
     * @brief Writes the weighted noise sum of each knot and chunk of rollouts using one warp per entry.
     * 
     * @details
     * A chunk has `SPAN` rollouts.
     * The number of entries is the number of knots times `chunks`.
     * 
     * @tparam A Type of the arguments that is an `Args`.
     * 
     * @param args Arguments of the iteration, in device memory.
     * @param weights Weight of each rollout.
     * @param n Number of rollouts.
     * @param chunks Number of chunks of rollouts.
     * @param partial_count Number of entries in `partials_out`.
     * @param[out] partials_out Weighted noise sum of each knot and chunk.
     */
    template <typename A>
    __global__ void __launch_bounds__(BLOCK) rollout_noise_sums(
        const A* args,
        const float* weights,
        std::uint32_t n,
        std::uint32_t chunks,
        std::uint32_t partial_count,
        trajectory::Knot<A::NU, A::ND>* partials_out
    )
    {
        constexpr std::size_t NU = A::NU;
        constexpr std::size_t ND = A::ND;

        const std::uint32_t global = blockIdx.x * blockDim.x + threadIdx.x;
        const std::uint32_t g = global / WARP;
        if (g >= partial_count) {
            return;
        }

        const std::uint32_t i = g / chunks;
        const std::uint32_t lane = global % WARP;
        if (i < sampling::impl::first_free_knot(args->params.spline)) {
            if (lane == 0) {
                partials_out[g] = {};
            }
            return;
        }

        const Parameters<NU, ND>& params = args->params;
        const std::uint32_t c = g % chunks;
        const std::uint64_t chunk_start = static_cast<std::uint64_t>(c) * SPAN;
        const std::uint64_t end = chunk_start + SPAN < n ? chunk_start + SPAN : n;

        trajectory::Knot<NU, ND> sums{};
        for (std::uint64_t k = chunk_start + lane; k < end; k += WARP) {
            const float w = weights[k];
            if (w > 0.0f) {
                const std::uint32_t rollout_idx = static_cast<std::uint32_t>(k);
                const trajectory::Knot<NU, ND> du = sampling::noise(params, args->noise, args->noise_samples, rollout_idx, i);

                #pragma unroll
                for (std::size_t d = 0; d < ND; ++d) {

                    #pragma unroll
                    for (std::size_t u = 0; u < NU; ++u) {

                        sums[d][u] += w * du[d][u];
                    }
                }
            }
        }

        #pragma unroll
        for (std::size_t d = 0; d < ND; ++d) {

            #pragma unroll
            for (std::size_t u = 0; u < NU; ++u) {

                sums[d][u] = cuda::warp_sum(sums[d][u]);
            }
        }

        if (lane == 0) {
            partials_out[g] = sums;
        }
    }


    /**
     * @brief Writes the updated mean of each knot element using one warp per element.
     * 
     * @details
     * `knots` and `knots_out` can be the same memory.
     * Each element is read and written by one warp.
     * 
     * @tparam A Type of the arguments that is an `Args`.
     * 
     * @param partials Weighted noise sum of each knot and chunk.
     * @param chunks Number of chunks of rollouts.
     * @param stats Smallest cost, sum of the weights and sum of the squared weights.
     * @param knots Knots of the mean plan.
     * @param len Number of floats in `knots`.
     * @param[out] knots_out Updated knots.
     * @param first_knot First knot index updated from weighted noise.
     */
    template <typename A>
    __global__ void __launch_bounds__(BLOCK) combine(
        const trajectory::Knot<A::NU, A::ND>* partials,
        std::uint32_t chunks,
        const float* stats,
        const float* knots,
        std::size_t len,
        float* knots_out,
        std::uint32_t first_knot = 1u
    )
    {
        constexpr std::size_t NU = A::NU;
        constexpr std::size_t ND = A::ND;

        const std::uint32_t global = blockIdx.x * blockDim.x + threadIdx.x;
        const std::size_t e = global / WARP;
        if (e >= len) {
            return;
        }

        const std::size_t i = e / (ND * NU);
        const std::uint32_t lane = global % WARP;
        if (i < first_knot) {
            if (lane == 0) {
                knots_out[e] = knots[e];
            }
            return;
        }

        const std::size_t d = e / NU % ND;
        const std::size_t u = e % NU;

        float sum = 0.0f;
        for (std::uint32_t c = lane; c < chunks; c += WARP) {
            sum += partials[i * chunks + c][d][u];
        }
        sum = cuda::warp_sum(sum);

        if (lane == 0) {
            knots_out[e] = update(knots[e], sum, stats[1]);
        }
    }


    /**
     * @brief Computes the weighted second moment `E_w[du^2]` per order and channel averages over knots `[1, knot_count - 1]`.
     * 
     * @tparam A Type of the arguments that is an `Args` with a `covariance` field.
     * 
     * @param args Arguments of the iteration.
     * @param costs Total cost of each rollout.
     * @param weights Weights of each rollout.
     * @param stats Smallest cost, sum of the weights, and sum of the squared weights.
     * @param n Number of rollouts.
     * @param knot_count Number of knots in the plan.
     * @param[out] moments_out Weighted second moment per order and channel, then the `sampling::WideTail` result as a float.
     */
    template <typename A>
    __global__ void __launch_bounds__(BLOCK) moments(
        const A* args,
        const float* costs,
        const float* weights,
        const float* stats,
        std::uint32_t n,
        std::uint32_t knot_count,
        float* moments_out
    )
    {
        constexpr std::size_t NU = A::NU;
        constexpr std::size_t ND = A::ND;

        const std::size_t idx = blockIdx.x;
        const std::uint32_t tid = threadIdx.x;
        if (idx > ND * NU) { return; }

        __shared__ float partials[32];
        const float weight_sum = stats[1];

        if (idx == ND * NU) {
            const std::uint32_t wide = args->covariance.wide_count;
            float min_wide = ::cuda::std::numeric_limits<float>::infinity();
            float min_narrow = ::cuda::std::numeric_limits<float>::infinity();
            float wide_weight = 0.0f;

            for (std::uint32_t k = tid; k < wide && k < n; k += BLOCK) {
                const float c = costs[k];
                if (isfinite(c)) {
                    min_wide = fminf(min_wide, c);
                }
                wide_weight += weights[k];
            }
            for (std::uint32_t k = wide + tid; k < n; k += BLOCK) {
                const float c = costs[k];
                if (isfinite(c)) {
                    min_narrow = fminf(min_narrow, c);
                }
            }
            min_wide = cuda::block_min(min_wide, partials);
            min_narrow = cuda::block_min(min_narrow, partials);
            wide_weight = cuda::block_sum(wide_weight, partials);

            if (tid == 0) {
                const float wide_share = weight_sum > 0.0f ? (wide_weight / weight_sum) : 0.0f;
                const float wide_expected = n > 0u ? static_cast<float>(wide) / static_cast<float>(n) : 0.0f;
                const bool wide_won = wide > 0u && min_wide < min_narrow;
                const bool wide_competitive = wide > 0u && wide_share >= 0.5f * wide_expected;
                const sampling::WideTail result = wide_won ? sampling::WideTail::Won : (wide_competitive ? sampling::WideTail::Competitive : sampling::WideTail::None);
                moments_out[idx] = static_cast<float>(result);
            }
            return;
        }

        const std::uint32_t first = sampling::impl::first_free_knot(args->params.spline);
        const float* noise = args->noise;
        if (!(weight_sum > 0.0f) || knot_count <= first || noise == nullptr) {
            if (tid == 0) {
                moments_out[idx] = 0.0f;
            }
            return;
        }

        const std::size_t d = idx / NU;
        const std::size_t u = idx % NU;
        const std::uint32_t noise_samples = args->noise_samples;

        float total_sum_sq = 0.0f;
        for (std::uint32_t k = tid; k < n; k += BLOCK) {
            const float w = weights[k];
            if (w > 0.0f) {
                float k_sq = 0.0f;
                const std::size_t stride = ND * NU * static_cast<std::size_t>(noise_samples);
                std::size_t off = sampling::impl::noise_index<NU, ND>(noise_samples, k, first, d, u);
                for (std::uint32_t i = first; i < knot_count; ++i, off += stride) {
                    const float sample = noise[off];
                    k_sq += sample * sample;
                }
                total_sum_sq += w * k_sq;
            }
        }

        const float total = cuda::block_sum(total_sum_sq, partials);
        if (tid == 0) {
            moments_out[idx] = (total / weight_sum) / static_cast<float>(knot_count - first);
        }
    }

} // namespace peach::control::mppi::controllers
