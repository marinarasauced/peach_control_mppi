
#include <gtest/gtest.h>

#include <cmath>
#include <variant>
#include <vector>

#include "peach_control_mppi/runtime/planner.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/runtime.cuh"


namespace {

using namespace support::runtime;
using peach::control::mppi::runtime::Cycle;
using peach::control::mppi::runtime::RuntimeParametersError;
using peach::control::mppi::runtime::Stop;

} // namespace


TEST(Planner, MissingEstimateOrInputSendsTheStopCommand)
{
    auto planner = make_planner();
    const auto e = estimate(1.0f, 1.0);
    const auto i = input(1.0);

    EXPECT_TRUE(stopped_for(planner->cycle(1.0, nullptr, &i), Stop::Empty));
    EXPECT_TRUE(stopped_for(planner->cycle(1.0, &e, nullptr), Stop::Empty));
    EXPECT_EQ(planner->task().updates, 0u);
}

TEST(Planner, OldEstimateOrOldInputSendsTheStopCommand)
{
    auto planner = make_planner();
    auto e = estimate(1.0f, 4.0);
    auto i = input(5.0);

    EXPECT_TRUE(stopped_for(planner->cycle(5.0, &e, &i), Stop::Stale));
    e = estimate(1.0f, 5.0);
    i = input(4.0);
    EXPECT_TRUE(stopped_for(planner->cycle(5.0, &e, &i), Stop::Stale));
    EXPECT_EQ(planner->task().updates, 0u);
}

TEST(Planner, FirstCycleIsAnchoredAtTheLargestDelay)
{
    auto planner = make_planner();
    const Cycle c = cycle_of(run(*planner, 1.0, 1.0f, 1.0));

    EXPECT_NEAR(c.anchor, 1.05, 1e-9);
    EXPECT_NEAR(c.delay, 0.05, 1e-9);
    EXPECT_EQ(planner->controller().anchor(), c.anchor);
    EXPECT_GT(c.seconds, 0.0);
    EXPECT_GE(c.effective_sample_size, 1.0f);
}

TEST(Planner, LaterCyclesAreAnchoredOnMultiplesOfTheCommandPeriodWithinTheDelayRange)
{
    auto planner = make_planner();
    const auto params = runtime_params();

    for (int k = 0; k < 20; ++k) {
        const double now = 0.1 * k;
        const Cycle c = cycle_of(run(*planner, now, 1.0f, now));
        const double periods = c.anchor / params.command_period;

        EXPECT_NEAR(periods, std::round(periods), 1e-6) << "anchor " << c.anchor;
        EXPECT_GE(c.delay, params.delay.min - 1e-9);
        EXPECT_LE(c.delay, params.delay.max + params.command_period + 1e-9);
        EXPECT_EQ(planner->controller().anchor(), c.anchor);
    }
}

TEST(Planner, EstimateReachesTheTaskUnchangedWithoutAModel)
{
    auto planner = make_planner();

    run(*planner, 1.0, 0.8125f, 0.8);
    run(*planner, 1.1, 0.8125f, 0.9);

    EXPECT_EQ(planner->task().last_x[0], 0.8125f);
}

TEST(Planner, TaskPredictsTheEstimateToTheAnchorTime)
{
    Regulator<Speed> task;
    task.predicts = true;
    auto planner = make_planner(task);

    run(*planner, 1.0, 1.0f, 1.0);
    EXPECT_TRUE(std::isnan(planner->task().span_from)) << "no prediction at the first cycle";
    EXPECT_EQ(planner->task().last_x[0], 1.0f);

    const double stamp = 1.1;
    const float u = planner->controller().sample(stamp)[0][0];
    const Cycle c = cycle_of(run(*planner, 1.1, 0.5f, stamp));

    EXPECT_EQ(planner->task().span_from, stamp);
    EXPECT_EQ(planner->task().span_to, c.anchor);
    EXPECT_NEAR(planner->task().last_x[0], 0.5f + u * static_cast<float>(c.anchor - stamp), 1e-5f);
}

TEST(Planner, ClosedLoopDrivesTheIntegratorToTheOrigin)
{
    auto planner = make_planner();
    const float x = closed_loop(*planner, 1.0f, 100);

    EXPECT_LT(std::abs(x), 0.15f) << "position after 10 s";
    EXPECT_EQ(planner->task().updates, 100u);
}

TEST(Planner, StartsAgainAfterAStopAndAfterTheClockGoesBack)
{
    auto planner = make_planner();

    EXPECT_TRUE(std::holds_alternative<Cycle>(*run(*planner, 1.0, 1.0f, 1.0)));
    EXPECT_TRUE(std::holds_alternative<Cycle>(*run(*planner, 1.1, 1.0f, 1.1)));
    EXPECT_TRUE(stopped_for(run(*planner, 9.0, 1.0f, 1.1), Stop::Stale));

    Cycle c = cycle_of(run(*planner, 9.1, 1.0f, 9.1));
    EXPECT_EQ(planner->controller().anchor(), c.anchor) << "the plan starts again after a stop";
    c = cycle_of(run(*planner, 0.5, 1.0f, 0.5));
    EXPECT_EQ(planner->controller().anchor(), c.anchor) << "the plan starts again after the clock goes back";
    EXPECT_LT(c.anchor, 1.0);
}

TEST(Planner, PlanStartsWithTheRestControlOfTheEstimate)
{
    Regulator<Speed> task;
    task.rests_at_state = true;
    auto planner = make_planner(task);

    // Knot 0 has no noise, so the first plan is the estimate at its anchor time.
    Cycle c = cycle_of(run(*planner, 1.0, 0.75f, 1.0));
    EXPECT_EQ(planner->controller().sample(c.anchor)[0][0], 0.75f);

    c = cycle_of(run(*planner, 1.1, -0.5f, 1.1));
    EXPECT_GT(std::abs(planner->controller().sample(c.anchor)[0][0] + 0.5f), 0.1f) << "a running plan does not start again";

    EXPECT_TRUE(stopped_for(run(*planner, 9.0, 0.0f, 1.1), Stop::Stale));
    c = cycle_of(run(*planner, 9.1, 0.3f, 9.1));
    EXPECT_EQ(planner->controller().sample(c.anchor)[0][0], 0.3f) << "after a stop";

    c = cycle_of(run(*planner, 0.5, -0.25f, 0.5));
    EXPECT_EQ(planner->controller().sample(c.anchor)[0][0], -0.25f) << "after the clock goes back";
}

TEST(Planner, RunsTheIterationsOfEachCycle)
{
    auto params = runtime_params();
    params.iterations = 3;
    auto planner = make_planner(Regulator<Speed>{}, params);

    run(*planner, 1.0, 1.0f, 1.0);

    EXPECT_EQ(planner->controller().noise_key().iteration, 2u);
    EXPECT_EQ(planner->task().updates, 1u);
}

TEST(Planner, FieldOfTheTaskReachesTheController)
{
    const auto costs = [](float weight) {
        Regulator<Speed> task;
        task.weight = weight;
        auto planner = make_planner(task, runtime_params(), 0.0f);
        std::vector<float> c(planner->controller().samples());

        run(*planner, 0.0, 1.0f, 0.0);
        EXPECT_TRUE(planner->controller().costs(c.data(), c.size()).ok());

        return c;
    };
    const std::vector<float> one = costs(1.0f);
    const std::vector<float> three = costs(3.0f);

    for (std::size_t k = 0; k < one.size(); ++k) {
        EXPECT_NEAR(three[k], 3.0f * one[k], support::relative(three[k])) << "rollout " << k;
    }
}

struct FailingController : Controller {
    peach::control::mppi::Status optimize(const State&) { return peach::control::mppi::Status::from(peach::control::mppi::ParametersError::Cost); }
};

TEST(Planner, ControllerErrorIsAnErrorOfTheCycle)
{
    peach::control::mppi::runtime::Planner<Regulator<Speed>, FailingController, 1, 1, 1> planner(
        Regulator<Speed>{}, FailingController{make_controller(0.01f)}, runtime_params());
    const auto e = estimate(1.0f, 1.0);
    const auto i = input(1.0);

    EXPECT_FALSE(planner.cycle(1.0, &e, &i).has_value());
}

TEST(Planner, RejectsParametersThatDoNotFitTheController)
{
    auto params = runtime_params();
    params.keep_orders = 2;
    Planner<Speed> planner(Regulator<Speed>{}, make_controller(0.01f), params);

    EXPECT_EQ(planner.error(), RuntimeParametersError::KeepOrders);
}

TEST(Planner, CycleReportsTheDelayAndTheEffectiveSampleSize)
{
    auto planner = make_planner();

    const Cycle c = cycle_of(run(*planner, 1.0, 1.0f, 1.0));

    EXPECT_NEAR(c.delay, c.anchor - 1.0, 1e-12);
    EXPECT_GT(c.effective_sample_size, 0.0f);
    EXPECT_LE(c.effective_sample_size, static_cast<float>(planner->controller().samples()));
    EXPECT_GE(c.seconds, 0.0);
}

TEST(Planner, StartIsTheStateThatTheLastPlanWasOptimizedFrom)
{
    Regulator<Speed> task;
    task.predicts = true;
    auto planner = make_planner(task);

    run(*planner, 1.0, 0.5f, 1.0);
    EXPECT_EQ(planner->start()[0], 0.5f) << "the first cycle uses the estimate";

    run(*planner, 1.1, 0.5f, 1.05);
    EXPECT_EQ(planner->start()[0], planner->task().last_x[0]) << "a later cycle uses the predicted state";
}

TEST(Planner, StopGivesTheStopCommandAndStartsThePlanAgain)
{
    Regulator<Speed> task;
    task.rests_at_state = true;
    auto planner = make_planner(task);

    run(*planner, 1.0, 0.75f, 1.0);

    EXPECT_EQ(planner->stop(), 0.0f);

    const Cycle c = cycle_of(run(*planner, 1.1, -0.25f, 1.1));
    EXPECT_EQ(planner->controller().sample(c.anchor)[0][0], -0.25f) << "the plan holds the rest control of the new estimate";
}

TEST(Planner, DrivesTheIntegratorWithAZeroOrderHold)
{
    auto controller = make_controller(0.01f, peach::control::mppi::trajectory::Spline::Zero, 4, 12);
    Regulator<Speed> task;
    task.predicts = true;
    Planner<Speed> planner(task, std::move(controller), runtime_params());
    ASSERT_EQ(planner.error(), RuntimeParametersError::None);

    const float x = closed_loop(planner, 1.0f, 25);

    EXPECT_LT(std::abs(x), 0.25f);
}
