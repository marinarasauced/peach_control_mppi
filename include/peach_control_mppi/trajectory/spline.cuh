// =================================================================================================
// spline.cuh
//
// Date : 2026-11-16
// Created by : Marina NELSON
//
// This file contains the spline types between trajectory knots, their basis derivatives, and
// their evaluation.
//
// =================================================================================================

#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda/std/array>

#include "peach_control_mppi/trajectory/knots.cuh"


namespace peach::control::mppi::trajectory {

    /**
     * @brief Interpolation method used between successive trajectory knots.
     * 
     * @details
     * Determines the continuity and number of derivatives required at each knot.
     * The zero-order hold uses only the knot value.
     */
    enum class Spline : std::uint8_t {
        Zero,                                           ///< Zero-order hold with no continuity.
        Linear,                                         ///< Linear spline with C0 continuity.
        Hermite3,                                       ///< Cubic Hermite spline with C1 continuity.
        Hermite5                                        ///< Quintic Hermite spline with C2 continuity.
    };


    namespace spline {

        /**
         * @brief Returns the derivative components of a spline.
         * 
         * @param kind Spline interpolation method.
         * 
         * @return Number of derivative components of the spline.
         */
        __host__ __device__ constexpr int derivative_count(
            Spline kind
        )
        {
            switch (kind) {
                case Spline::Zero:
                case Spline::Linear: { return 1; }
                case Spline::Hermite3: { return 2; }
                case Spline::Hermite5: { return 3; }
                default: { return 0; }
            }
        }


        namespace impl {

            /**
             * @brief Evaluates a basis derivative at the left knot.
             * 
             * @details
             * Computes the derivative of order `e` with respect to the normalized segment time `s` of the basis function associated with derivative component `d` at the left knot.
             * 
             * @tparam ND Number of derivative components.
             * 
             * @param d Derivative component of the knot; i.e., 0 for position, 1 for velocity, 2 for acceleration.
             * @param e Derivative order of the basis function being evaluated.
             * @param s Normalized segment time in [0, 1].
             * 
             * @return Evaluated basis derivative.
             * 
             * @note Derivatives are with respect to normalized time.
             */
            template <std::size_t ND>
            __host__ __device__ __forceinline__ float basis_derivative_left(
                int d,
                int e,
                float s
            )
            {
                static_assert(1 <= ND && ND <= 3);

                const float t = 1.0f - s;

                if constexpr (ND == 1) {
                    switch (e) {
                        case 0: { return t; }
                        case 1: { return -1.0f; }
                        default: { return 0.0f; }
                    }
                } else if constexpr (ND == 2) {
                    if (d == 0) {
                        switch (e) {
                            case 0: { return t * t * (1.0f + 2.0f * s); }
                            case 1: { return -6.0f * s * t; }
                            default: { return 12.0f * s - 6.0f; }
                        }
                    }
                    switch (e) {
                        case 0: { return s * t * t; }
                        case 1: { return t * (1.0f - 3.0f * s); }
                        default: { return 6.0f * s - 4.0f; }
                    }
                } else {
                    if (d == 0) {
                        switch (e) {
                            case 0: { return t * t * t * (1.0f + 3.0f * s + 6.0f * s * s); }
                            case 1: { return -30.0f * s * s * t * t; }
                            default: { return -60.0f * s * t * (1.0f - 2.0f * s); }
                        }
                    }
                    if (d == 1) {
                        switch (e) {
                            case 0: { return s * t * t * t * (1.0f + 3.0f * s); }
                            case 1: { return t * t * (1.0f + 2.0f * s - 15.0f * s * s); }
                            default: { return -12.0f * s * t * (3.0f - 5.0f * s); }
                        }
                    }
                    switch (e) {
                        case 0: { return 0.5f * s * s * t * t * t; }
                        case 1: { return 0.5f * s * t * t * (2.0f - 5.0f * s); }
                        default: { return t * (1.0f - 8.0f * s + 10.0f * s * s); }
                    }
                }
            }

        } // namespace impl


        /**
         * @brief Computes the spline basis derivatives for the left and right knots of a segment.
         * 
         * @details
         * Returns the basis weights associated with the left and right knots of a segment evaluated at the normalized segment time `s`.
         * The zero-order hold gives the weight 1 to the value of the left knot and 0 to all other values and derivatives.
         * 
         * The first array dimension selects the knot; i.e., 0 for the left knot and 1 for the right knot.
         * The second array dimension selects the derivative component of that knot.
         * 
         * @tparam ND Number of derivative components.
         * 
         * @param kind Spline interpolation method.
         * @param s Normalized segment time in [0, 1].
         * @param e Derivative order of the basis function being evaluated.
         * 
         * @return Basis weights for both knots.
         */
        template <std::size_t ND>
        __host__ __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, ND>, 2> basis_derivative(
            Spline kind,
            float s,
            int e
        )
        {
            static_assert(1 <= ND && ND <= 3);

            ::cuda::std::array<::cuda::std::array<float, ND>, 2> weights{};

            if (kind == Spline::Zero) {
                weights[0][0] = e == 0 ? 1.0f : 0.0f;

                return weights;
            }

            const float mirror = e == 1 ? -1.0f : 1.0f;

            #pragma unroll
            for (std::size_t d = 0; d < ND; ++d) {

                const float sign = d == 1 ? -1.0f : 1.0f;
                weights[0][d] = impl::basis_derivative_left<ND>(static_cast<int>(d), e, s);
                weights[1][d] = sign * mirror * impl::basis_derivative_left<ND>(static_cast<int>(d), e, 1.0f - s);
            }

            return weights;
        }


        /**
         * @brief Evaluates the value of a segment and its derivatives at the normalized time `s` between `knot_left` and `knot_right`.
         * 
         * @details
         * The derivatives of the zero-order hold are zero.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param kind Spline interpolation method.
         * @param knot_left Knot at the left end of the segment.
         * @param knot_right Knot at the right end of the segment.
         * @param s Normalized segment time in [0, 1].
         * @param h Duration of the segment in seconds.
         * 
         * @return Value and its derivatives.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, NU>, 3> evaluate(
            Spline kind,
            const Knot<NU, ND>& knot_left,
            const Knot<NU, ND>& knot_right,
            float s,
            float h
        )
        {
            const float inv_h = 1.0f / h;
            const float inv_h_power[3] = {1.0f, inv_h, inv_h * inv_h};
            const float h_power[3] = {1.0f, h, h * h};
            ::cuda::std::array<::cuda::std::array<float, NU>, 3> derivatives{};

            #pragma unroll
            for (std::size_t e = 0; e < 3; ++e) {

                const ::cuda::std::array<::cuda::std::array<float, ND>, 2> weights = basis_derivative<ND>(kind, s, static_cast<int>(e));

                #pragma unroll
                for (std::size_t d = 0; d < ND; ++d) {
    
                    const float scale = d == e ? 1.0f : h_power[d] * inv_h_power[e];

                    #pragma unroll
                    for (std::size_t u = 0; u < NU; ++u) {
    
                        derivatives[e][u] += scale * (weights[0][d] * knot_left[d][u] + weights[1][d] * knot_right[d][u]);
                    }
                }
            }

            return derivatives;
        }


        /**
         * @brief Evaluates the value of a segment and its derivatives at step `r` between `knot_left` and `knot_right`.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param kind Spline interpolation method.
         * @param knot_left Knot at the left end of the segment.
         * @param knot_right Knot at the right end of the segment.
         * @param r Steps since the left knot.
         * @param m Steps in the segment.
         * @param h Duration of the segment in seconds.
         * 
         * @return Value and its derivatives.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, NU>, 3> evaluate(
            Spline kind,
            const Knot<NU, ND>& knot_left,
            const Knot<NU, ND>& knot_right,
            std::uint32_t r,
            std::uint32_t m,
            float h
        )
        {
            return evaluate<NU, ND>(kind, knot_left, knot_right, static_cast<float>(r) / static_cast<float>(m), h);
        }


        /**
         * @brief Samples a trajectory and its derivatives.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param kind Spline interpolation method.
         * @param knots Pointer to the beginning of the flat knot array.
         * @param len Number of `floats` in `knots`.
         * @param t Time since the left knot in seconds.
         * @param h Duration of the segment in seconds.
         * 
         * @return Control input value and its derivatives at time `t`.
         */
        template <std::size_t NU, std::size_t ND>
        __host__ __device__ __forceinline__ ::cuda::std::array<::cuda::std::array<float, NU>, 3> sample(
            Spline kind,
            const float* knots,
            std::size_t len,
            float t,
            float h
        )
        {
            const std::size_t count = knots::count<NU, ND>(len);
            const float x = t > 0.0f ? t / h : 0.0f;

            if (!(x < static_cast<float>(count - 1))) {
                const Knot<NU, ND> knot_right = knots::knot<NU, ND>(knots, count - 1);
                ::cuda::std::array<::cuda::std::array<float, NU>, 3> derivatives{};

                #pragma unroll
                for (std::size_t d = 0; d < ND; ++d) {

                    derivatives[d] = knot_right[d];
                }

                return derivatives;
            }

            const std::size_t i = static_cast<std::size_t>(x);
            const Knot<NU, ND> knot_left = knots::knot<NU, ND>(knots, i);
            const Knot<NU, ND> knot_right = knots::knot<NU, ND>(knots, i + 1);
            
            return evaluate<NU, ND>(kind, knot_left, knot_right, x - static_cast<float>(i), h);
        }


        /**
         * @brief Reanchors a knot sequence by shifting its time origin forward.
         * 
         * @details
         * Resamples the input knot sequence at times `shift + k * h`, where `k` is the index of the output knot.
         * The corresponding derivatives are stored in the output whose size matches the input.
         * 
         * Output knots whose sampling times exceed the end of the original sequence are initialized as zero.
         * 
         * @tparam NU Number of control input dimensions.
         * @tparam ND Number of derivative components.
         * 
         * @param kind Spline interpolation method.
         * @param knots_in Pointer to the beginning of the flat input knot array.
         * @param len Number of `floats` in `knots_in`.
         * @param shift Forward time shift in seconds.
         * @param h Duration of the segment in seconds.
         * @param keep Number of derivative orders that the later knots keep.
         * @param[out] knots_out Pointer to the beginning of the flat output knot array.
         */
        template <std::size_t NU, std::size_t ND>
        inline void reanchor(
            Spline kind,
            const float* knots_in,
            std::size_t len,
            float shift,
            float h,
            std::size_t keep,
            float* knots_out
        )
        {
            const std::size_t count = knots::count<NU, ND>(len);
            const float end = static_cast<float>(count - 1) * h;

            for (std::size_t k = 0; k < count; ++k) {
                const float t = shift + static_cast<float>(k) * h;
                ::cuda::std::array<::cuda::std::array<float, NU>, 3> derivatives{};
                if (t <= end) {
                    derivatives = sample<NU, ND>(kind, knots_in, len, t, h);
                }

                const std::size_t kept = k == 0 ? ND : (keep < ND ? keep : ND);

                for (std::size_t d = 0; d < ND; ++d) {
                    for (std::size_t u = 0; u < NU; ++u) {
                        knots_out[(k * ND + d) * NU + u] = d < kept ? derivatives[d][u] : 0.0f;
                    }
                }
            }
        }

    } // namespace spline

} // namespace peach::control::mppi::trajectory
