#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/cost.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"


namespace support {

    /**
     * @brief Single integrator with the running cost `(x - target)^2`.
     * 
     * @details
     * The type is the dynamics and the cost of the controller tests.
     */
    struct Integrator {

        using Info = peach::control::mppi::dynamics::NoInfo;

        /// State with zero running cost.
        float target = 0.0f;


        __host__ __device__ peach::control::mppi::dynamics::Step<1, peach::control::mppi::dynamics::NoInfo> step(
            const ::cuda::std::array<float, 1>& x,
            const ::cuda::std::array<::cuda::std::array<float, 1>, 3>& u,
            float dt
        ) const
        {
            return {{{x[0] + u[0][0] * dt}}, {}};
        }


        __host__ __device__ float running_cost(
            const ::cuda::std::array<float, 1>& x,
            const peach::control::mppi::dynamics::NoInfo&
        ) const
        {
            return (x[0] - target) * (x[0] - target);
        }
    };


    /**
     * @brief Integrator with costs that read the field.
     * 
     * @details
     * The running cost is `field[0] * x^2`.
     * The terminal cost is `field[1] * x`.
     * The field must have two values.
     */
    struct FieldCost : Integrator {

        __host__ __device__ float running_cost_with_field(
            const ::cuda::std::array<float, 1>& x,
            const peach::control::mppi::dynamics::NoInfo&,
            peach::control::mppi::dynamics::Field field
        ) const
        {
            return field[0] * x[0] * x[0];
        }


        __host__ __device__ float terminal_cost_with_field(
            const ::cuda::std::array<float, 1>& x,
            peach::control::mppi::dynamics::Field field
        ) const
        {
            return field[1] * x[0];
        }
    };


    static_assert(peach::control::mppi::Dynamics<Integrator, 1, 1>);
    static_assert(peach::control::mppi::Cost<Integrator, 1, peach::control::mppi::dynamics::NoInfo>);
    static_assert(peach::control::mppi::Cost<FieldCost, 1, peach::control::mppi::dynamics::NoInfo>);


    /// Number of derivative orders `N` as a type, for typed tests.
    template <std::size_t N>
    using Order = std::integral_constant<std::size_t, N>;

    /// The derivative orders of the splines: 1, 2 and 3.
    using Orders = ::testing::Types<Order<1>, Order<2>, Order<3>>;


    /**
     * @brief Returns the smooth spline of a number of derivative components.
     * 
     * @param nd Number of derivative components, 1, 2 or 3.
     * 
     * @return Linear for 1, Hermite3 for 2, Hermite5 for 3.
     */
    constexpr peach::control::mppi::trajectory::Spline smooth_spline(
        std::size_t nd
    )
    {
        return nd == 1 ? peach::control::mppi::trajectory::Spline::Linear : nd == 2 ? peach::control::mppi::trajectory::Spline::Hermite3 : peach::control::mppi::trajectory::Spline::Hermite5;
    }


    /**
     * @brief Returns an array with one value.
     * 
     * @param x Value.
     * 
     * @return Array that holds `x`.
     */
    __host__ __device__ inline ::cuda::std::array<float, 1> array1(
        float x
    )
    {
        return ::cuda::std::array<float, 1>{{x}};
    }


    /**
     * @brief Returns an array with the same value in each element.
     * 
     * @tparam N Number of elements.
     * 
     * @param x Value.
     * 
     * @return Array of `N` copies of `x`.
     */
    template <std::size_t N>
    ::cuda::std::array<float, N> filled(
        float x
    )
    {
        ::cuda::std::array<float, N> a{};
        a.fill(x);

        return a;
    }


    /**
     * @brief Returns uniform parameters for `NU = 1` with the smooth spline of `ND`.
     * 
     * @tparam ND Number of derivative components.
     * 
     * @param weight Control cost weight for all orders.
     * @param dt Step duration in seconds.
     * @param noise_std Noise standard deviation for all orders.
     * @param m Steps per spline segment.
     * 
     * @return Uniform parameters with temperature 1.
     */
    template <std::size_t ND>
    peach::control::mppi::Parameters<1, ND> uniform(
        float weight,
        float dt,
        float noise_std,
        std::uint32_t m
    )
    {
        return peach::control::mppi::Parameters<1, ND>::uniform(filled<ND>(weight), dt, filled<ND>(noise_std), m, smooth_spline(ND), 1.0f);
    }


    /**
     * @brief Copies the mean knots of a controller.
     * 
     * @tparam T Controller type.
     * 
     * @param c Controller.
     * 
     * @return Knots of the plan.
     */
    template <typename T>
    std::vector<float> knots_of(
        const T& c
    )
    {
        return std::vector<float>(c.knots(), c.knots() + c.knots_length());
    }


    /// Problem of the controller tests of `Integrator`.
    namespace controller {

        /// Number of steps in the horizon.
        inline constexpr std::size_t HORIZON = 20;

        /// Number of rollouts.
        inline constexpr std::size_t SAMPLES = 512;

        /// Duration of a step in seconds.
        inline constexpr float DT = 0.02f;


        /**
         * @brief Returns the parameters of the controller tests.
         * 
         * @tparam ND Number of derivative components.
         * 
         * @param spline Spline of the plan.
         * @param m Number of steps per spline segment.
         * 
         * @return Parameters with a zero control cost and a noise of 0.5 on the value and 0.25 on the derivatives.
         */
        template <std::size_t ND>
        peach::control::mppi::Parameters<1, ND> params(
            peach::control::mppi::trajectory::Spline spline,
            std::uint32_t m = 5
        )
        {
            ::cuda::std::array<float, ND> noise_std = filled<ND>(0.25f);
            noise_std[0] = 0.5f;

            return peach::control::mppi::Parameters<1, ND>::uniform(filled<ND>(0.0f), DT, noise_std, m, spline, 1.0f);
        }


        /**
         * @brief Runs a controller in closed loop on the single integrator.
         * 
         * @tparam C Controller type.
         * 
         * @param c Controller.
         * @param x Initial state.
         * @param steps Number of steps.
         * @param keep Number of derivative orders kept on reanchor.
         * 
         * @return Final state.
         */
        template <typename C>
        float drive(
            C& c,
            float x,
            int steps,
            std::size_t keep
        )
        {
            for (int i = 0; i < steps; ++i) {
                const double t = static_cast<double>(i) * static_cast<double>(DT);
                if (i > 0) {
                    EXPECT_TRUE(c.reanchor(t, keep).ok());
                }
                EXPECT_TRUE(c.optimize({{x}}).ok());
                x += c.sample(t)[0][0] * DT;
            }

            return x;
        }


        /**
         * @brief Runs two controllers in lock step and asserts identical sampled controls.
         * 
         * @tparam A First controller type.
         * @tparam B Second controller type.
         * 
         * @param a First controller.
         * @param b Second controller.
         * @param steps Number of steps.
         * @param keep Number of derivative orders kept on reanchor.
         */
        template <typename A, typename B>
        void lockstep(
            A& a,
            B& b,
            int steps,
            std::size_t keep
        )
        {
            for (int i = 0; i < steps; ++i) {
                const double t = static_cast<double>(i) * static_cast<double>(DT);
                if (i > 0) {
                    ASSERT_TRUE(a.reanchor(t, keep).ok());
                    ASSERT_TRUE(b.reanchor(t, keep).ok());
                }
                ASSERT_TRUE(a.optimize({{1.0f}}).ok());
                ASSERT_TRUE(b.optimize({{1.0f}}).ok());
                EXPECT_EQ(a.sample(t)[0][0], b.sample(t)[0][0]) << "step " << i;
            }
        }

    } // namespace controller


    /**
     * @brief Returns the cost of a constant plan for `Integrator` with no noise and no control cost.
     * 
     * @param x0 Initial state.
     * @param value Control of every step.
     * @param dt Duration of a step, in seconds.
     * @param horizon Number of steps.
     * 
     * @return Sum of the squared states after each step times `dt`.
     */
    inline float constant_plan_cost(
        float x0,
        float value,
        float dt,
        std::uint32_t horizon
    )
    {
        float x = x0;
        float cost = 0.0f;

        for (std::uint32_t t = 0; t < horizon; ++t) {
            x += value * dt;
            cost += x * x * dt;
        }

        return cost;
    }


    /**
     * @brief Returns rollout costs that are spread over [0, 5) with no order.
     * 
     * @param n Number of rollouts.
     * 
     * @return Cost `fmod(7.3 k, 5)` of each rollout `k`.
     */
    inline std::vector<float> uneven_costs(
        std::size_t n
    )
    {
        std::vector<float> costs(n);

        for (std::size_t k = 0; k < n; ++k) {
            costs[k] = std::fmod(static_cast<float>(k) * 7.3f, 5.0f);
        }

        return costs;
    }


    /**
     * @brief Returns a tolerance relative to a value, with a floor of `scale`.
     * 
     * @param value Expected value.
     * @param scale Relative tolerance.
     * 
     * @return `scale` times the larger of `|value|` and one.
     */
    inline float relative(
        float value,
        float scale = 1e-4f
    )
    {
        return scale * std::max(std::abs(value), 1.0f);
    }

} // namespace support
