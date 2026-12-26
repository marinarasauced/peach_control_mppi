#pragma once

#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/baseline/mppi.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/runtime/planner.cuh"
#include "peach_control_mppi/runtime/task.cuh"
#include "support/fixtures.cuh"
#include "support/runtime_params.cuh"


namespace support::runtime {

    using Sample = ::cuda::std::array<::cuda::std::array<float, 1>, 3>;
    using State = ::cuda::std::array<float, 1>;


    /**
     * @brief Integrator cost `w x^2`, where `w` is the first value of the field if there is one.
     */
    struct Weighted : Integrator {

        float w = 1.0f;


        __host__ __device__ float running_cost(
            const State& x,
            const peach::control::mppi::dynamics::NoInfo&
        ) const
        {
            return w * x[0] * x[0];
        }


        __host__ __device__ float running_cost_with_field(
            const State& x,
            const peach::control::mppi::dynamics::NoInfo&,
            peach::control::mppi::dynamics::Field field
        ) const
        {
            return (field.size() > 0 ? field[0] : w) * x[0] * x[0];
        }
    };


    /// Input of a task with no data.
    struct Unit {};


    /**
     * @brief Converter that commands the speed of the integrator.
     */
    struct Speed {

        using Command = float;


        float command(double, const Sample& u) { return u[0][0]; }
        float stop() const { return 0.0f; }
    };


    /**
     * @brief Task that drives the integrator to the origin and records what the planner gives it.
     * 
     * @details
     * The `weight` is the cost weight that the task writes to the field, `predicts` is true if the `predict` method moves the state with the plan, and `rests_at_state` is true if the `rest` method gives the position of the estimate instead of zero.
     * The `updates` is the number of calls of the `update` method, and `last_x` is the state that it saw last.
     * The `span_from` and `span_to` are the start and end times that the `predict` method saw last, and `last_plan_at_anchor` is the plan of the last cycle at the anchor time as it saw it.
     * 
     * @tparam A Converter type.
     */
    template <typename A>
    struct Regulator {

        using Input = Unit;
        using Cost = Weighted;
        using Converter = A;

        float weight = 1.0f;
        bool predicts = false;
        bool rests_at_state = false;
        std::size_t updates = 0;
        State last_x{{std::nanf("")}};
        double span_from = std::nan("");
        double span_to = std::nan("");
        float last_plan_at_anchor = std::nanf("");


        Weighted update(
            const Unit&,
            const State& x,
            std::vector<float>& field
        )
        {
            updates += 1;
            last_x = x;
            field.assign(1, weight);

            return Weighted{};
        }


        template <typename P>
        State predict(
            const State& x,
            double from,
            double to,
            const P& plan
        )
        {
            span_from = from;
            span_to = to;
            last_plan_at_anchor = plan(to)[0][0];

            return predicts ? State{{x[0] + plan(from)[0][0] * static_cast<float>(to - from)}} : x;
        }


        State rest(const State& x) const { return rests_at_state ? x : State{{0.0f}}; }
        A converter() const { return A{}; }
    };


    static_assert(peach::control::mppi::runtime::Task<Regulator<Speed>, 1, 1>);


    using Controller = peach::control::mppi::controllers::baseline::BaselineMPPI<Integrator, Weighted, 1, 1, 1>;

    template <typename A>
    using Planner = peach::control::mppi::runtime::Planner<Regulator<A>, Controller, 1, 1, 1>;


    /**
     * @brief Returns a controller of the integrator, prepared with `init`.
     * 
     * @tparam C Controller type.
     * @tparam Extra Extra arguments forwarded to `init`.
     * 
     * @param control_cost Control cost of the knot values.
     * @param spline Spline of the plan.
     * @param m Steps per spline segment.
     * @param horizon Number of steps in the horizon.
     * @param extra Extra arguments forwarded to `init`.
     * 
     * @return Controller.
     */
    template <typename C = Controller, typename... Extra>
    C make_controller(
        float control_cost,
        peach::control::mppi::trajectory::Spline spline = peach::control::mppi::trajectory::Spline::Linear,
        std::uint32_t m = 1,
        std::size_t horizon = 10,
        Extra&&... extra
    )
    {
        const auto params = peach::control::mppi::Parameters<1, 1>::uniform({{control_cost}}, DT, {{1.0f}}, m, spline, 0.1f);
        C c;

        EXPECT_TRUE(c.init(Integrator{}, Weighted{}, params, horizon, 256, 3, std::forward<Extra>(extra)...).ok());

        return c;
    }


    /**
     * @brief Returns a planner of a regulator.
     * 
     * @tparam A Converter type.
     * 
     * @param task Task.
     * @param params Runtime parameters.
     * @param control_cost Control cost of the knot values.
     * 
     * @return Planner.
     */
    template <typename A = Speed>
    std::unique_ptr<Planner<A>> make_planner(
        Regulator<A> task = {},
        const peach::control::mppi::runtime::RuntimeParameters& params = runtime_params(),
        float control_cost = 0.01f
    )
    {
        return std::make_unique<Planner<A>>(task, make_controller(control_cost), params);
    }


    inline peach::control::mppi::runtime::Estimate<1> estimate(float x, double t) { return {{{x}}, t}; }
    inline peach::control::mppi::runtime::Stamped<Unit> input(double t) { return {Unit{}, t}; }


    /**
     * @brief Returns the cycle report of a cycle that made a plan.
     * 
     * @param out Result of the cycle.
     * 
     * @return Cycle report.
     */
    inline peach::control::mppi::runtime::Cycle cycle_of(
        const peach::control::mppi::Result<peach::control::mppi::runtime::Output<float>>& out
    )
    {
        EXPECT_TRUE(out.has_value());
        EXPECT_TRUE(std::holds_alternative<peach::control::mppi::runtime::Cycle>(*out));

        return std::get<peach::control::mppi::runtime::Cycle>(*out);
    }


    /**
     * @brief Runs a plan cycle with an estimate and an input stamped at the clock time.
     * 
     * @tparam A Converter type.
     * 
     * @param planner Planner.
     * @param now Clock time in seconds.
     * @param x Position of the estimate.
     * @param stamp Clock time of the estimate and of the input in seconds.
     * 
     * @return Result of the cycle.
     */
    template <typename P>
    peach::control::mppi::Result<peach::control::mppi::runtime::Output<float>> run(
        P& planner,
        double now,
        float x,
        double stamp
    )
    {
        const auto e = estimate(x, stamp);
        const auto i = input(stamp);

        return planner.cycle(now, &e, &i);
    }


    /**
     * @brief Runs a planner in closed loop on the single integrator.
     * 
     * @tparam P Planner type.
     * 
     * @param planner Planner.
     * @param x Initial state.
     * @param cycles Number of plan cycles.
     * 
     * @return Final state.
     */
    template <typename P>
    float closed_loop(
        P& planner,
        float x,
        int cycles
    )
    {
        for (int k = 0; k < cycles; ++k) {
            const double now = static_cast<double>(DT) * k;
            const auto out = run(planner, now, x, now);
            EXPECT_TRUE(out.has_value()) << "cycle " << k;
            const auto c = cycle_of(out);
            x += planner.controller().sample(c.anchor)[0][0] * DT;
        }

        return x;
    }


    /**
     * @brief Tells if a cycle sent the stop command for a reason.
     * 
     * @param out Result of the cycle.
     * @param reason Expected reason.
     * 
     * @return True if the cycle stopped with the stop command 0 for `reason`.
     */
    inline bool stopped_for(
        const peach::control::mppi::Result<peach::control::mppi::runtime::Output<float>>& out,
        peach::control::mppi::runtime::Stop reason
    )
    {
        if (!out.has_value() || !std::holds_alternative<peach::control::mppi::runtime::Stopped<float>>(*out)) {
            return false;
        }

        const auto& s = std::get<peach::control::mppi::runtime::Stopped<float>>(*out);

        return s.command == 0.0f && s.reason == reason;
    }

} // namespace support::runtime
