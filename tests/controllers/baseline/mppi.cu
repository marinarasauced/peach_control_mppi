
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda/std/array>

#include "peach_control_mppi/config.cuh"
#include "peach_control_mppi/controllers/baseline/mppi.cuh"
#include "peach_control_mppi/controllers/controller.cuh"
#include "peach_control_mppi/dynamics.cuh"
#include "peach_control_mppi/trajectory/plan.cuh"
#include "peach_control_mppi/trajectory/spline.cuh"
#include "support/fixtures.cuh"


namespace {

using peach::control::mppi::trajectory::Spline;
using support::Integrator;

template <std::size_t ND>
using Controller = peach::control::mppi::controllers::baseline::BaselineMPPI<Integrator, Integrator, 1, 1, ND>;

using support::controller::DT;
using support::controller::HORIZON;
using support::controller::SAMPLES;
using support::controller::params;


template <std::size_t ND>
std::unique_ptr<Controller<ND>> make(
    const peach::control::mppi::Parameters<1, ND>& p,
    float target = 0.0f,
    std::uint64_t seed = 3
)
{
    auto c = std::make_unique<Controller<ND>>();
    EXPECT_TRUE(c->init(Integrator{target}, Integrator{target}, p, HORIZON, SAMPLES, seed).ok());

    return c;
}


} // namespace


static_assert(peach::control::mppi::Controller<Controller<1>, 1, 1, 1>);
static_assert(peach::control::mppi::Controller<Controller<2>, 1, 1, 2>);


TEST(Baseline, InitRejectsInvalidSettings)
{
    Controller<1> c;
    auto bad = params<1>(Spline::Linear);
    bad.dt = 0.0f;

    EXPECT_EQ(c.init(Integrator{}, Integrator{}, bad, HORIZON, SAMPLES, 1).config, peach::control::mppi::ParametersError::Dt);
    EXPECT_EQ(c.init(Integrator{}, Integrator{}, params<1>(Spline::Linear), HORIZON, 0, 1).config, peach::control::mppi::ParametersError::Samples);
    EXPECT_EQ(c.init(Integrator{}, Integrator{}, params<1>(Spline::Linear), 0, SAMPLES, 1).config, peach::control::mppi::ParametersError::Horizon);
}

TEST(Baseline, ControlDrivesTheIntegratorToTheTarget)
{
    auto c = make<1>(params<1>(Spline::Linear));

    EXPECT_NEAR(support::controller::drive(*c, 1.0f, 60, 1), 0.0f, 0.05f);
}

TEST(Baseline, ControlDrivesTheIntegratorWithAZeroOrderHold)
{
    auto c = make<1>(params<1>(Spline::Zero));

    EXPECT_NEAR(support::controller::drive(*c, 1.0f, 60, 1), 0.0f, 0.1f);
}

TEST(Baseline, ControlDrivesTheIntegratorWithAHermitePlan)
{
    auto c = make<2>(params<2>(Spline::Hermite3));

    EXPECT_NEAR(support::controller::drive(*c, 1.0f, 60, 2), 0.0f, 0.1f);
}

TEST(Baseline, SetCostChangesTheGoal)
{
    auto c = make<1>(params<1>(Spline::Linear));
    c->set_cost(Integrator{2.0f});

    EXPECT_NEAR(support::controller::drive(*c, 0.0f, 80, 1), 2.0f, 0.1f);
}

TEST(Baseline, OptimizeIsReproducibleWithTheSameSeed)
{
    auto a = make<1>(params<1>(Spline::Linear), 0.0f, 7);
    auto b = make<1>(params<1>(Spline::Linear), 0.0f, 7);

    support::controller::lockstep(*a, *b, 10, 1);
}

TEST(Baseline, PlanDiffersWithAnotherSeed)
{
    auto a = make<1>(params<1>(Spline::Linear), 0.0f, 7);
    auto b = make<1>(params<1>(Spline::Linear), 0.0f, 8);
    ASSERT_TRUE(a->optimize({{1.0f}}).ok());
    ASSERT_TRUE(b->optimize({{1.0f}}).ok());

    EXPECT_NE(support::knots_of(*a), support::knots_of(*b));
}

TEST(Baseline, HoldSetsAConstantPlanAtTheClockTime)
{
    auto c = make<2>(params<2>(Spline::Hermite3));
    ASSERT_TRUE(c->hold({{0.7f}}, 2.0).ok());

    EXPECT_EQ(c->anchor(), 2.0);
    const auto s = c->sample(2.0);
    EXPECT_EQ(s[0][0], 0.7f);
    EXPECT_EQ(s[1][0], 0.0f);
    EXPECT_NEAR(c->sample(2.3)[0][0], 0.7f, 1e-6f) << "between the knots";
}

TEST(Baseline, ReanchorMovesTheAnchorAndKeepsTheValueAtTheNewAnchor)
{
    auto c = make<2>(params<2>(Spline::Hermite3));
    ASSERT_TRUE(c->hold({{0.7f}}, 2.0).ok());
    ASSERT_TRUE(c->reanchor(2.25, 2).ok());

    EXPECT_EQ(c->anchor(), 2.25);
    EXPECT_EQ(c->phase(), 0u);
    EXPECT_NEAR(c->sample(2.25)[0][0], 0.7f, 1e-6f);
    EXPECT_NEAR(c->sample(2.25)[1][0], 0.0f, 1e-6f);
}

TEST(Baseline, ReanchorAndOptimizeWorkForAZeroOrderHold)
{
    auto c = make<1>(params<1>(Spline::Zero));
    ASSERT_TRUE(c->hold({{0.7f}}, 2.0).ok());
    ASSERT_TRUE(c->reanchor(2.25, 1).ok());

    EXPECT_EQ(c->anchor(), 2.25);
    EXPECT_EQ(c->phase(), 0u);
    EXPECT_NEAR(c->sample(2.25)[0][0], 0.7f, 1e-6f);

    const float before = c->knots()[0];
    ASSERT_TRUE(c->optimize({{1.0f}}).ok());
    EXPECT_NE(c->knots()[0], before) << "zero-order hold optimizes knot 0";
}

TEST(Baseline, TheNumberOfRolloutThreadsDoesNotChangeTheCosts)
{
    auto a = make<1>(params<1>(Spline::Linear));
    auto b = make<1>(params<1>(Spline::Linear));
    ASSERT_TRUE(b->set_rollouts_threads(32).ok());
    ASSERT_TRUE(a->optimize({{1.0f}}).ok());
    ASSERT_TRUE(b->optimize({{1.0f}}).ok());
    std::vector<float> costs_a(SAMPLES);
    std::vector<float> costs_b(SAMPLES);
    ASSERT_TRUE(a->costs(costs_a.data(), SAMPLES).ok());
    ASSERT_TRUE(b->costs(costs_b.data(), SAMPLES).ok());

    EXPECT_EQ(costs_a, costs_b);
}

TEST(Baseline, SetRolloutsThreadsCapturesTheGraphAgainWhenItIsEnabled)
{
    auto c = make<1>(params<1>(Spline::Linear));
    ASSERT_TRUE(c->enable_graph().ok());

    EXPECT_TRUE(c->set_rollouts_threads(128).ok());
    EXPECT_TRUE(c->optimize({{1.0f}}).ok());
}

TEST(Baseline, SetRolloutsThreadsRejectsMoreThanTheLaunchBound)
{
    auto c = make<1>(params<1>(Spline::Linear));

    EXPECT_EQ(c->set_rollouts_threads(peach::control::mppi::controllers::ROLLOUT_MAX_BLOCK + 1).config, peach::control::mppi::ParametersError::Threads);
    EXPECT_TRUE(c->set_rollouts_threads(peach::control::mppi::controllers::ROLLOUT_MAX_BLOCK).ok());
    EXPECT_TRUE(c->optimize({{1.0f}}).ok()) << "the largest block launches";
}

TEST(Baseline, SetCovarianceAfterTheGraphGivesTheSamePlan)
{
    auto a = make<1>(params<1>(Spline::Linear));
    auto b = make<1>(params<1>(Spline::Linear));
    peach::control::mppi::sampling::CovarianceParameters covariance{};
    covariance.enabled = true;

    ASSERT_TRUE(a->set_covariance(covariance).ok());
    ASSERT_TRUE(b->enable_graph().ok());
    ASSERT_TRUE(b->set_covariance(covariance).ok());
    support::controller::lockstep(*a, *b, 20, 1);

    EXPECT_EQ(a->covariance().std_multiplier, b->covariance().std_multiplier);
}

TEST(Baseline, SetCovarianceRejectsInvalidParameters)
{
    auto c = make<1>(params<1>(Spline::Linear));
    peach::control::mppi::sampling::CovarianceParameters covariance{};
    covariance.enabled = true;
    covariance.wide_fraction = 3.0f;

    EXPECT_EQ(c->set_covariance(covariance).config, peach::control::mppi::ParametersError::Covariance);
    EXPECT_FALSE(c->covariance_params().enabled);
}
